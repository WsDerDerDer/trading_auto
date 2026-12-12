# -*- coding: utf-8 -*-
"""OKX 适配器（现货 / 真借币现货杠杆 / 永续及交割合约）。"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Tuple

from ..models import (
    ZERO,
    Balance,
    Fill,
    FundingRate,
    InterestRecord,
    MarginInfo,
    MarginMode,
    MarketPrecision,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Side,
    Ticker,
    calc_notional_quote,
    to_decimal,
)
from .base import (
    ExchangeAdapter,
    GridExchangeError,
    GridNotSupported,
    GridOrderNotFoundError,
    GridOrderRejected,
    GridRateLimitError,
    Secrets,
)
from .common import (
    BoundedOrderCache,
    _CcxtSecretLogScrubber,
    _attach_secret_log_guard,
    coerce_int_ts,
    decimal_str,
    derive_fallback_client_id,
    ensure_okx_response_ok,
    first_present,
    floor_to_step,
    format_decimal,
    is_contract_symbol,
    is_inverse_contract_symbol,
    is_post_only_rejection,
    parse_fill,
    parse_order_result,
    quantize_order,
    resolve_default_symbol,
    resolve_leverage,
    resolve_margin_mode,
    scrub_secrets,
    split_symbol,
    translate_error,
    validate_client_id,
)

if TYPE_CHECKING:
    from ..config import ExchangeConfig

__all__ = ["OkxAdapter", "_CcxtSecretLogScrubber", "_attach_secret_log_guard"]

_LOG = logging.getLogger(__name__)

#: OKX ``precisionMode``（实测 4 == ``ccxt.TICK_SIZE``）。
_OKX_PRECISION_MODE = 4  # ccxt.TICK_SIZE

_DEFAULT_AMOUNT_STEP = Decimal("0.00000001")
_DEFAULT_PRICE_TICK = Decimal("0.00000001")

_POST_ONLY_RECHECK_ATTEMPTS = 3
_POST_ONLY_RECHECK_DELAY = 0.12

#: AUD-EX-P0-02: OKX 异步撤单终态确认短退避轮询间隔（秒）。
_CANCEL_CONFIRM_DELAYS: Tuple[float, ...] = (0.1, 0.2, 0.3)

#: ``prepare_margin`` 判定"已经处于目标状态"的精确消息片段（AUD-EX-P1-06：移除过宽的 "already"/"same"）。
_ALREADY_SET_HINTS = (
    "no need to change",
    "no need to modify",
    "not modified",
    "already set",
    "already in",
    "same leverage",
    "same margin",
    "same position mode",
    "same posmode",
    "已设置",
    "无需修改",
    "无需更改",
    "无需调整",
)

#: AUD-EX-P1-06: 明确禁止被 ``_is_already_set`` 吞掉的持仓/挂单/参数冲突错误码与短语。
_CONFLICT_ERROR_CODES = (
    "59000",
    "59001",
    "59100",
    "51023",
    "51000",
    "51020",
    "51016",
)
_CONFLICT_ERROR_PHRASES = (
    "open order",
    "existing position",
    "have position",
    "have open",
    "cannot be changed",
    "position exists",
    "doesn't exist",
    "does not exist",
    "posside",
    "parameter",
)

#: OKX 订单 / 条件单 / 算法单不存在或已终结错误码（ccxt 映射到 ``OrderNotFound``，这里再用文本兜底）。
#: 51400=订单不存在/已成交/已撤，51401=已撤单，51402=已完成，51410=条件/算法单撤单失败（不存在或已撤），51603=订单/算法单不存在。
_ORDER_NOT_FOUND_CODES = ("51400", "51401", "51402", "51410", "51603")


def _is_endpoint_gone_text(text: str) -> bool:
    """判定错误文本是否表示"端点在服务端不存在"（HTTP 404 / Not Found）。"""
    lowered = str(text or "").lower()
    return "404" in lowered and "not found" in lowered


def _is_endpoint_gone(exc: BaseException) -> bool:
    """``_is_endpoint_gone_text`` 的异常版本（``fetch_borrow_interest`` 用）。"""
    if exc.__class__.__name__ in ("RateLimitExceeded", "Timeout", "NetworkError",
                                  "ExchangeNotAvailable", "RequestTimeout"):
        return False
    return _is_endpoint_gone_text(f"{getattr(exc, 'message', '')} {exc}")


def _strip_pos_side_from_set_leverage(client: Any) -> None:
    """在传输层把 set-leverage 请求体里非 long/short 的 ``posSide`` 剥掉（P11-2）。"""
    original = getattr(client, "privatePostAccountSetLeverage", None)
    if original is None:  # pragma: no cover - ccxt 总是有该端点
        return

    async def without_pos_side(request):
        cleaned = {
            key: value
            for key, value in request.items()
            if not (str(key) == "posSide" and str(value).lower() not in ("long", "short"))
        }
        return await original(cleaned)

    client.privatePostAccountSetLeverage = without_pos_side


class OkxAdapter(ExchangeAdapter):
    """OKX 现货 / 杠杆现货 / 合约适配器。"""

    id = "okx"

    def __init__(self, exchange_cfg: "ExchangeConfig", secrets: Secrets,
                 sandbox: bool = False) -> None:
        super().__init__(exchange_cfg, secrets, sandbox)
        self._margin_mode: MarginMode = resolve_margin_mode(exchange_cfg)
        self._symbol: str = resolve_default_symbol(exchange_cfg)
        self._leverage: int = resolve_leverage(exchange_cfg, 1)
        self._fallback: str = self._resolve_fallback(exchange_cfg)
        raw_default_type = getattr(exchange_cfg, "default_type", None)
        explicit_type = (
            str(raw_default_type).strip().lower()
            if isinstance(raw_default_type, str) and raw_default_type.strip()
            else None
        )
        if explicit_type is not None:
            resolved_type = explicit_type
        elif is_contract_symbol(self._symbol):
            resolved_type = "swap"
        elif self._margin_mode is MarginMode.SPOT:
            resolved_type = "spot"
        else:
            resolved_type = "margin"

        self._default_type: str = resolved_type
        self._is_contract: bool = (
            resolved_type in ("future", "delivery", "swap")
            or is_contract_symbol(self._symbol)
        )
        # P2-03: 废弃全局 OKX_ALLOW_POSITION_MODE_SWITCH，统一读取实例配置/AccountProfile
        self._allow_position_mode_switch: bool = bool(
            getattr(exchange_cfg, "allow_position_mode_switch", False)
        )
        # AUD-EX-P0-04: 跟踪 OKX 持仓模式（False=net_mode，True=long_short_mode）
        self._hedge_mode: bool = bool(
            getattr(exchange_cfg, "hedge_mode", False)
        )
        self._strict_precision: bool = bool(
            getattr(exchange_cfg, "strict_precision", True)
        )
        recv_window = int(getattr(exchange_cfg, "recv_window_ms", 5000) or 5000)
        timeout_ms = int(getattr(exchange_cfg, "timeout_ms", 10000) or 10000)

        options: Dict[str, Any] = {
            "defaultType": resolved_type,
            "fetchBalance": resolved_type,
            "adjustForTimeDifference": True,
            "recvWindow": recv_window,
        }
        config: Dict[str, Any] = {
            "apiKey": secrets.api_key,
            "secret": secrets.secret,
            "enableRateLimit": True,
            "timeout": timeout_ms,
            "options": options,
        }
        if secrets.password:
            config["password"] = secrets.password

        self._ex, ws_supported = self._new_client(config)
        # P2-03: 仅设置实例属性，禁止污染 OkxAdapter 类属性
        self.supports_ws_flag = ws_supported
        # P0-11: 确保 client.logger 也挂载统一脱敏过滤器
        _attach_secret_log_guard(self._ex, self._secrets)
        _strip_pos_side_from_set_leverage(self._ex)
        # P1-01: 有界 LRU 订单缓存（上限 2000）
        self._order_cache: BoundedOrderCache = BoundedOrderCache(maxsize=2000)
        if self.sandbox:
            self._ex.set_sandbox_mode(True)

    # -- 构造辅助 ---------------------------------------------------------- #

    @staticmethod
    def _new_client(config: Dict[str, Any]) -> Tuple[Any, bool]:
        """优先 ``ccxt.pro.okx``（REST + WS 同一实例），不可用时退回 async。"""
        try:  # pragma: no cover - import 分支在正常环境走 pro
            import ccxt.pro as ccxtpro

            return ccxtpro.okx(config), True
        except Exception:  # noqa: BLE001 - pro 缺失/初始化失败都退回 REST
            import ccxt.async_support as ccxtasync

            return ccxtasync.okx(config), False

    @staticmethod
    def _resolve_fallback(exchange_cfg: Any) -> str:
        order = getattr(exchange_cfg, "order", None)
        raw = getattr(order, "fallback", None) if order is not None else None
        text = str(raw).strip().lower() if isinstance(raw, str) else "limit"
        return text if text in ("limit", "none") else "limit"

    @property
    def margin_mode(self) -> MarginMode:
        return self._margin_mode

    # -- 内部工具 ---------------------------------------------------------- #

    def _rate_limit_market_type(self) -> str:
        if self._is_contract:
            return "swap"
        return "margin" if self._margin_mode.is_margin else "spot"

    def _trigger_rate_limit_breaker(self, exc: BaseException, translated: GridExchangeError) -> None:
        limiter = getattr(self, "_rate_limiter", None)
        trigger_fn = getattr(limiter, "trigger_circuit_breaker", None) if limiter is not None else None
        if not callable(trigger_fn):
            return
        cooldown_sec = 5.0
        headers = getattr(self._ex, "last_response_headers", None) if self._ex is not None else None
        if isinstance(headers, Mapping):
            for k, v in headers.items():
                if str(k).strip().lower() == "retry-after":
                    try:
                        cooldown_sec = max(1.0, float(str(v).strip()))
                    except (TypeError, ValueError):
                        pass
                    break
        egress_ip = str(getattr(self, "egress_ip", "default") or "default")
        trigger_fn(self.id, cooldown_sec=cooldown_sec, egress_ip=egress_ip, reason=str(translated))

    def _fail(self, operation: str, exc: BaseException, *,
              post_only: bool = False) -> GridExchangeError:
        translated = translate_error(exc, self.id, operation,
                                     secrets=self._secrets, post_only=post_only)
        if isinstance(translated, GridRateLimitError):
            self._trigger_rate_limit_breaker(exc, translated)
        return translated

    @staticmethod
    def _is_timestamp_error(exc: BaseException) -> bool:
        text = f"{type(exc).__name__} {exc}".lower()
        return (
            "50102" in text
            or "timestamp request expired" in text
            or ("timestamp" in text and "expired" in text)
        )

    async def _sync_time_difference(self) -> bool:
        load_td = getattr(self._ex, "load_time_difference", None)
        if not callable(load_td):
            return False
        try:
            await load_td()
            return True
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("okx.load_time_difference 重试校准失败: %s", exc)
            return False

    async def _call_read_with_time_sync(self, operation: str, fn: Callable[[], Any]) -> Any:
        """P1-06: 捕获 OKX 50102/时间戳过期错误时自动调用 load_time_difference() 并对幂等读操作重试一次。"""
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            if self._is_timestamp_error(exc):
                _LOG.warning("okx.%s 捕获时间戳过期错误，尝试 load_time_difference 后重试一次", operation)
                if await self._sync_time_difference():
                    return await fn()
            raise

    async def _acquire_limit(
        self,
        *,
        is_order: bool = False,
        weight: int = 1,
        priority_reduce_only: bool = False,
    ) -> None:
        """若挂载了 ``DualLayerRateLimiter``，在 REST 请求/下单前扣减令牌（P1-06 支持减仓优先）。"""
        limiter = getattr(self, "_rate_limiter", None)
        if limiter is None:
            return
        egress_ip = str(getattr(self, "egress_ip", "default") or "default")
        market_type = self._rate_limit_market_type()
        if is_order:
            try:
                await limiter.acquire_order(
                    self.account_id,
                    self.id,
                    egress_ip=egress_ip,
                    weight=float(weight),
                    market_type=market_type,
                    priority_reduce_only=priority_reduce_only,
                )
            except TypeError:
                await limiter.acquire_order(
                    self.account_id,
                    self.id,
                    egress_ip=egress_ip,
                    weight=float(weight),
                )
        else:
            try:
                await limiter.acquire_weight(
                    self.id,
                    egress_ip=egress_ip,
                    weight=float(weight),
                    market_type=market_type,
                    priority_reduce_only=priority_reduce_only,
                )
            except TypeError:
                await limiter.acquire_weight(
                    self.id,
                    egress_ip=egress_ip,
                    weight=float(weight),
                )

    def _report_rate_headers(self) -> None:
        """OKX 响应头权重回馈钩子（当前 OKX 无 1M 权重头，保留与 Binance 一致契约）。"""
        return None

    def _is_contract_market(self, symbol: Optional[str] = None) -> bool:
        target = symbol or self._symbol
        if target and is_contract_symbol(target):
            return True
        if self._markets_loaded and target:
            try:
                market = self._ex.market(target)
                if isinstance(market, Mapping):
                    return bool(market.get("contract") or market.get("swap") or market.get("future"))
            except Exception:  # noqa: BLE001
                pass
        if symbol is not None and "/" in symbol and ":" not in symbol:
            return False
        return self._is_contract

    def _is_inverse_market(self, symbol: Optional[str] = None) -> bool:
        target = symbol or self._symbol
        if target and is_inverse_contract_symbol(target):
            return True
        if self._markets_loaded and target:
            try:
                market = self._ex.market(target)
                if isinstance(market, Mapping) and market.get("inverse"):
                    return True
            except Exception:  # noqa: BLE001
                pass
        return False

    def _contract_balance_type(self, symbol: Optional[str] = None) -> str:
        target = symbol or self._symbol
        if self._markets_loaded and target:
            try:
                market = self._ex.market(target)
                if isinstance(market, Mapping) and market.get("future") and not market.get("swap"):
                    return "future"
            except Exception:  # noqa: BLE001
                pass
        return "swap"

    def _require_markets(self, operation: str) -> None:
        if not self._markets_loaded:
            raise GridExchangeError(
                self.id, operation,
                "尚未 load_markets()：为满足离线 check，适配器不会偷偷联网加载市场；"
                "请先 await adapter.load_markets()",
            )

    def _market(self, symbol: str, operation: str) -> Mapping[str, Any]:
        self._require_markets(operation)
        try:
            market = self._ex.market(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(operation, exc) from exc
        if not isinstance(market, Mapping):  # pragma: no cover - 防御性
            raise GridExchangeError(self.id, operation, f"未知交易对 {symbol!r}")
        return market

    def _market_id(self, symbol: Optional[str], operation: str) -> Tuple[str, str]:
        unified = symbol or self._symbol
        if not unified:
            raise GridExchangeError(
                self.id, operation,
                "缺少 symbol：quick-margin 端点需要 instId，且配置里没有默认标的",
            )
        market = self._market(unified, operation)
        market_id = market.get("id")
        if not market_id:
            raise GridExchangeError(
                self.id, operation, f"交易对 {unified!r} 缺少交易所 id（instId）"
            )
        return str(unified), str(market_id)

    def _currency_precision(self, code: str, amount: Decimal) -> str:
        try:
            return str(self._ex.currency_to_precision(code, amount))
        except Exception:  # noqa: BLE001
            return format_decimal(amount)

    def _cache_order(self, order: OrderResult) -> OrderResult:
        if order.id:
            self._order_cache.put(str(order.id), order)
        return order

    def _order_from_payload(self, payload: Mapping[str, Any], *,
                            operation: str, fallback_symbol: Optional[str] = None,
                            fallback_side: Optional[Side] = None,
                            fallback_price: Optional[Decimal] = None,
                            fallback_amount: Optional[Decimal] = None) -> OrderResult:
        try:
            return parse_order_result(
                payload,
                exchange=self.id,
                operation=operation,
                fallback_symbol=fallback_symbol,
                fallback_side=fallback_side,
                fallback_price=fallback_price,
                fallback_amount=fallback_amount,
            )
        except (ValueError, TypeError) as exc:
            raise GridExchangeError(
                self.id, operation, f"无法解析交易所订单结构: {exc}",
                payload={"payload_keys": sorted(str(k) for k in payload.keys())},
            ) from exc

    # -- 生命周期 ---------------------------------------------------------- #

    async def load_markets(self) -> None:
        if self._markets_loaded:
            return
        await self._acquire_limit()
        try:
            await self._ex.load_markets()
        except Exception as exc:  # noqa: BLE001
            raise self._fail("load_markets", exc) from exc
        finally:
            self._report_rate_headers()
        load_td = getattr(self._ex, "load_time_difference", None)
        if callable(load_td):
            try:
                res = load_td()
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("okx.load_time_difference 失败（忽略）: %s", exc)
        self._markets_loaded = True
        self._precision_cache.clear()

    async def close(self) -> None:
        """关闭底层连接；幂等、不抛异常并清空缓存（P1-04 / base.py:190 契约）。"""
        client = self._ex
        try:
            if client is not None and hasattr(client, "close"):
                await client.close()
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("okx.close 清理异常（已吞并）: %s", exc)
        finally:
            self._markets_loaded = False
            self._order_cache.clear()
            self._precision_cache.clear()

    # -- 元数据 ------------------------------------------------------------ #

    async def market_precision(
        self,
        symbol: str,
        *,
        strict_precision: Optional[bool] = None,
    ) -> MarketPrecision:
        """返回归一化精度；默认 fail-closed 拒绝缺失步长（P2-01）。"""
        if not self._markets_loaded:
            self._require_markets("market_precision")
        cached = self._precision_cache.get(symbol)
        if cached is not None:
            return cached
        market = self._market(symbol, "market_precision")
        if int(getattr(self._ex, "precisionMode", _OKX_PRECISION_MODE)) != _OKX_PRECISION_MODE:
            raise GridNotSupported(
                self.id, "market_precision",
                "OKX 的 precisionMode 不是 TICK_SIZE，无法把 precision 直接当作 "
                "step/tick；拒绝用猜测的精度下单",
                payload={"precisionMode": getattr(self._ex, "precisionMode", None)},
            )
        strict = self._strict_precision if strict_precision is None else bool(strict_precision)
        precision = market.get("precision") or {}
        amount_step = decimal_str(precision.get("amount"))
        price_tick = decimal_str(precision.get("price"))
        if amount_step is None or amount_step <= ZERO:
            if strict:
                raise GridExchangeError(
                    self.id, "market_precision",
                    f"交易对 {symbol!r} 缺失合法 amount_step（fail-closed）",
                    payload={"symbol": symbol, "precision": dict(precision)},
                )
            amount_step = _DEFAULT_AMOUNT_STEP
        if price_tick is None or price_tick <= ZERO:
            if strict:
                raise GridExchangeError(
                    self.id, "market_precision",
                    f"交易对 {symbol!r} 缺失合法 price_tick（fail-closed）",
                    payload={"symbol": symbol, "precision": dict(precision)},
                )
            price_tick = _DEFAULT_PRICE_TICK

        limits = market.get("limits") or {}
        cost_limit = (limits.get("cost") or {}).get("min")
        min_notional = decimal_str(cost_limit)
        min_amount = decimal_str((limits.get("amount") or {}).get("min"))
        contract_size = decimal_str(market.get("contractSize")) or Decimal("1")
        result = MarketPrecision(
            amount_step=amount_step,
            price_tick=price_tick,
            min_notional=min_notional,
            contract_size=contract_size,
            min_amount=min_amount,
        )
        self._precision_cache[symbol] = result
        return result

    def min_order_amount(self, symbol: str) -> Optional[Decimal]:
        market = self._market(symbol, "min_order_amount")
        limits = market.get("limits") or {}
        return decimal_str((limits.get("amount") or {}).get("min"))

    # -- 行情与账户 -------------------------------------------------------- #

    @staticmethod
    def _ticker_from_ccxt(data: Mapping[str, Any], symbol: str) -> Ticker:
        return Ticker(
            symbol=str(data.get("symbol") or symbol),
            last=decimal_str(data.get("last")),
            bid=decimal_str(data.get("bid")),
            ask=decimal_str(data.get("ask")),
            timestamp=coerce_int_ts(data.get("timestamp")),
            raw=dict(data) if isinstance(data, Mapping) else {},
        )

    async def fetch_ticker(self, symbol: str) -> Ticker:
        self._require_markets("fetch_ticker")
        await self._acquire_limit()
        try:
            data = await self._call_read_with_time_sync(
                "fetch_ticker", lambda: self._ex.fetch_ticker(symbol)
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_ticker", exc) from exc
        finally:
            self._report_rate_headers()
        if not isinstance(data, Mapping):
            raise GridExchangeError(self.id, "fetch_ticker", f"{symbol} 行情响应不是对象")
        return self._ticker_from_ccxt(data, symbol)

    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        self._require_markets("fetch_balance")
        if self._is_contract_market(self._symbol):
            params = {"type": self._contract_balance_type(self._symbol)}
        elif self._margin_mode.is_margin:
            params = {"type": "margin"}
        else:
            params = {"type": "trading"}
        await self._acquire_limit(weight=5)
        try:
            raw = await self._call_read_with_time_sync(
                "fetch_balance", lambda: self._ex.fetch_balance(params)
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_balance", exc) from exc
        finally:
            self._report_rate_headers()
        return self._balances_from_ccxt(raw, currency)

    @staticmethod
    def _balances_from_ccxt(raw: Any, currency: Optional[str]) -> Dict[str, Balance]:
        info = raw.get("info") if isinstance(raw, Mapping) else None
        details: List[Mapping[str, Any]] = []
        if isinstance(info, Mapping):
            data = info.get("data")
            if isinstance(data, list) and data and isinstance(data[0], Mapping):
                entries = data[0].get("details")
                if isinstance(entries, list):
                    details = [e for e in entries if isinstance(e, Mapping)]
        debt_by_ccy: Dict[str, Decimal] = {}
        for entry in details:
            ccy = str(entry.get("ccy") or "").strip().upper()
            if not ccy:
                continue
            cross = decimal_str(entry.get("liab"))
            isolated = decimal_str(entry.get("isoLiab"))
            if cross is not None or isolated is not None:
                debt_by_ccy[ccy] = (cross or ZERO) + (isolated or ZERO)
            else:
                fallback = decimal_str(entry.get("crossLiab"))
                if fallback is not None:
                    debt_by_ccy[ccy] = fallback

        balances: Dict[str, Balance] = {}
        if isinstance(raw, Mapping):
            for code, account in raw.items():
                if code in ("info", "timestamp", "datetime", "free", "used", "total", "debt"):
                    continue
                if not isinstance(account, Mapping):
                    continue
                code_text = str(code)
                balances[code_text] = Balance(
                    currency=code_text,
                    free=to_decimal(account.get("free")) or ZERO,
                    used=to_decimal(account.get("used")) or ZERO,
                    total=to_decimal(account.get("total")) or ZERO,
                    debt=debt_by_ccy.get(code_text.upper(), ZERO),
                )
        if currency is not None:
            needle = str(currency).upper()
            return {code: bal for code, bal in balances.items() if code.upper() == needle}
        return balances

    # -- 订单 -------------------------------------------------------------- #

    def _effective_fallback(self, req: OrderRequest) -> str:
        return req.fallback if req.fallback in ("limit", "none") else self._fallback

    def _apply_position_mode_params(
        self,
        params: Dict[str, Any],
        *,
        is_contract: bool,
        side: Optional[Any],
        reduce_only: bool,
        position_side: Optional[str],
        operation: str = "create_order",
    ) -> None:
        """AUD-EX-P0-04: 统一处理 OKX ``net_mode`` 与 ``long_short_mode`` 的 ``posSide`` / ``reduceOnly`` 契约。"""
        if not is_contract:
            params.pop("posSide", None)
            params.pop("reduceOnly", None)
            return
        if not self._hedge_mode:
            # net_mode：严禁透传 posSide；仅在 reduce_only=True 时保留 reduceOnly=True
            params.pop("posSide", None)
            if reduce_only:
                params["reduceOnly"] = True
            else:
                params.pop("reduceOnly", None)
            return
        # long_short_mode：OKX 双向持仓通过 posSide 表达方向，严禁同时传 reduceOnly
        params.pop("reduceOnly", None)
        ps = str(position_side).strip().lower() if position_side is not None else ""
        if ps in ("long", "short"):
            params["posSide"] = ps
            return
        if ps not in ("", "both", "net"):
            raise GridOrderRejected(
                self.id,
                operation,
                f"long_short_mode 不支持的 position_side: {position_side!r}（仅支持 long/short）",
                payload={"position_side": position_side, "reduce_only": reduce_only},
            )
        norm_side: Optional[Side] = None
        if isinstance(side, Side):
            norm_side = side
        elif side is not None:
            try:
                norm_side = Side.from_value(side)
            except ValueError:
                norm_side = None
        if norm_side is None:
            raise GridOrderRejected(
                self.id,
                operation,
                f"long_short_mode 缺少有效 posSide 且无法从 side={side!r} 推导持仓方向",
                payload={
                    "position_side": position_side,
                    "side": str(side) if side is not None else None,
                    "reduce_only": reduce_only,
                },
            )
        if reduce_only:
            params["posSide"] = "long" if norm_side is Side.SELL else "short"
        else:
            params["posSide"] = "long" if norm_side is Side.BUY else "short"

    def _order_params(self, req: OrderRequest, *, post_only: bool) -> Dict[str, Any]:
        is_contract = self._is_contract_market(req.symbol)
        if is_contract:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id, "create_order",
                    f"合约标的 {req.symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                    payload={"margin_mode": str(self._margin_mode), "symbol": req.symbol},
                )
            td_mode = str(self._margin_mode)
        elif req.margin:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id, "create_order",
                    "请求要求杠杆下单（margin=True），但适配器配置的是 spot 模式",
                    payload={"margin_mode": str(self._margin_mode)},
                )
            td_mode = str(self._margin_mode)
        else:
            td_mode = "cash"
        params: Dict[str, Any] = {"tdMode": td_mode}
        if post_only:
            params["ordType"] = "post_only"
        elif req.time_in_force:
            # P1-04: 尊重 req.time_in_force（IOC / FOK / GTX 映射为 OKX ordType）
            tif = req.time_in_force.upper()
            if tif == "IOC":
                params["ordType"] = "ioc"
            elif tif == "FOK":
                params["ordType"] = "fok"
            elif tif == "GTX":
                params["ordType"] = "post_only"
        cid = validate_client_id(req.client_id, exchange=self.id, operation="create_order")
        params["clientOrderId"] = cid
        # AUD-EX-P0-04: 合约市场统一按 net_mode / long_short_mode 处理 posSide 与 reduceOnly
        self._apply_position_mode_params(
            params,
            is_contract=is_contract,
            side=req.side,
            reduce_only=bool(req.reduce_only),
            position_side=req.position_side,
            operation="create_order",
        )
        return params

    async def _resolve_market_reference_price(self, symbol: str, side: Side) -> Optional[Decimal]:
        """在非 reduce_only 市价开仓做 min_notional 预检时尝试读取行情参考价。"""
        if not callable(getattr(self._ex, "fetch_ticker", None)):
            return None
        try:
            ticker = await self.fetch_ticker(symbol)
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("okx._resolve_market_reference_price(%s) 获取行情失败（跳过预检）: %s", symbol, exc)
            return None
        preferred = (
            (ticker.ask, ticker.last, ticker.bid)
            if side is Side.BUY
            else (ticker.bid, ticker.last, ticker.ask)
        )
        for px in preferred:
            if px is not None and px > ZERO:
                return px
        return None

    async def _check_min_notional_precheck(
        self,
        *,
        operation: str,
        symbol: str,
        side: Side,
        qty: Decimal,
        precision: MarketPrecision,
        reduce_only: bool,
        close_position: bool = False,
        price: Optional[Decimal] = None,
        fetch_ticker_fallback: bool = False,
    ) -> None:
        """AUD-EX-P2-05: 非平仓路径统一执行 min_notional 预检；reduce_only / closePosition 绝不拦截。"""
        if reduce_only or close_position:
            return
        if precision.min_notional is None or precision.min_notional <= ZERO:
            return
        is_inverse = self._is_inverse_market(symbol)
        if is_inverse:
            notional = calc_notional_quote(
                Decimal("1"),
                qty,
                contract_size=precision.contract_size,
                is_inverse=True,
            )
        else:
            ref_price = price if (price is not None and price > ZERO) else None
            if ref_price is None and fetch_ticker_fallback:
                ref_price = await self._resolve_market_reference_price(symbol, side)
            if ref_price is None or ref_price <= ZERO:
                return
            notional = calc_notional_quote(
                ref_price,
                qty,
                contract_size=precision.contract_size,
                is_inverse=False,
            )
        if notional < precision.min_notional:
            raise GridOrderRejected(
                self.id,
                operation,
                f"名义金额 {notional} 小于最小名义金额 {precision.min_notional}",
                payload={
                    "notional": format_decimal(notional),
                    "min_notional": format_decimal(precision.min_notional),
                    "symbol": symbol,
                },
            )

    async def _place(self, req: OrderRequest, *, post_only: bool) -> OrderResult:
        validate_client_id(req.client_id, exchange=self.id, operation="create_order")
        precision = await self.market_precision(req.symbol)
        price, qty = quantize_order(req.price, req.qty, precision, side=req.side)

        min_amount = self.min_order_amount(req.symbol)
        # P0-06: reduce_only=True 放行本地 < min_amount 拦截以允许平掉残余粉尘仓位（qty <= 0 仍拦截）
        if not req.reduce_only and min_amount is not None and qty < min_amount:
            raise GridOrderRejected(
                self.id, "create_order",
                f"数量 {qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(qty), "min_amount": str(min_amount),
                         "symbol": req.symbol},
            )
        # P0-04: 统一使用 calc_notional_quote（纳入 contract_size 与 is_inverse）
        notional = calc_notional_quote(
            price,
            qty,
            contract_size=precision.contract_size,
            is_inverse=self._is_inverse_market(req.symbol),
        )
        if not req.reduce_only and precision.min_notional is not None and notional < precision.min_notional:
            raise GridOrderRejected(
                self.id, "create_order",
                f"名义金额 {notional} 小于最小名义金额 {precision.min_notional}",
                payload={"notional": str(notional),
                         "min_notional": str(precision.min_notional),
                         "symbol": req.symbol},
            )

        params = self._order_params(req, post_only=post_only)
        await self._acquire_limit(is_order=True, priority_reduce_only=bool(req.reduce_only))
        try:
            payload = await self._ex.create_order(
                req.symbol,
                "limit",
                str(req.side),
                format_decimal(qty),
                format_decimal(price),
                params,
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_order", exc, post_only=post_only) from exc
        finally:
            self._report_rate_headers()
        if not isinstance(payload, Mapping):
            raise GridExchangeError(
                self.id, "create_order", f"下单响应不是对象: {type(payload).__name__}",
            )
        result = self._order_from_payload(
            payload,
            operation="create_order",
            fallback_symbol=req.symbol,
            fallback_side=req.side,
            fallback_price=price,
            fallback_amount=qty,
        )
        return self._cache_order(result)

    @staticmethod
    def _fallback_request(req: OrderRequest) -> OrderRequest:
        """构造 Post-Only 回退普通限价单请求，派生不重复的新 ``client_id``（P0-06，防撞 51016）。"""
        new_cid = derive_fallback_client_id(req.client_id)
        return replace(req, post_only=False, client_id=new_cid)

    async def create_order(self, req: OrderRequest) -> OrderResult:
        if not isinstance(req, OrderRequest):  # pragma: no cover - 防御性
            raise TypeError(f"create_order 需要 OrderRequest，收到 {type(req).__name__}")
        effective_fallback = self._effective_fallback(req)
        try:
            result = await self._place(req, post_only=bool(req.post_only))
        except GridOrderRejected as exc:
            if not (req.post_only and is_post_only_rejection(exc)):
                raise
            if effective_fallback == "none":
                raise
            return await self._place(self._fallback_request(req), post_only=False)
        result = await self._confirm_post_only_canceled(req, result)
        if self._is_post_only_placed_then_canceled(req, result):
            return await self._place(self._fallback_request(req), post_only=False)
        return result

    async def create_stop_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        margin: bool = False,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        """提交 OKX 原生 Stop-Market 条件止损单；仅合约市场传递 ``reduceOnly``（P0-05/P0-06/P0-09）。"""
        cid = validate_client_id(client_id, exchange=self.id, operation="create_stop_market_order")
        precision = await self.market_precision(symbol)
        q_stop, q_qty = quantize_order(stop_price, qty, precision)
        if q_stop <= ZERO:
            raise GridOrderRejected(
                self.id,
                "create_stop_market_order",
                f"无效止损触发价: {q_stop}",
                payload={"stop_price": str(q_stop), "symbol": symbol},
            )
        min_amount = self.min_order_amount(symbol)
        if not reduce_only and min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_stop_market_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        is_contract = self._is_contract_market(symbol)
        if is_contract:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_stop_market_order",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                    payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
                )
            td_mode = str(self._margin_mode)
        elif margin:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_stop_market_order",
                    "请求要求杠杆下单（margin=True），但适配器配置的是 spot 模式",
                    payload={"margin_mode": str(self._margin_mode)},
                )
            td_mode = str(self._margin_mode)
        else:
            td_mode = "cash"
        params: Dict[str, Any] = {"tdMode": td_mode}
        await self._check_min_notional_precheck(
            operation="create_stop_market_order",
            symbol=symbol,
            side=side,
            qty=q_qty,
            precision=precision,
            reduce_only=bool(reduce_only),
            close_position=bool(params.get("closePosition")),
            price=q_stop,
        )
        if reduce_only and is_contract:
            # OKX V5 实测：ordType='trigger' + reduceOnly=True 会报 51205；
            # 合约止损平仓必须走 ordType='conditional'（stopLossPrice + slOrdPx='-1'）
            params["stopLossPrice"] = format_decimal(q_stop)
            params["slOrdPx"] = "-1"
        else:
            params["triggerPrice"] = format_decimal(q_stop)
        self._apply_position_mode_params(
            params,
            is_contract=is_contract,
            side=side,
            reduce_only=bool(reduce_only),
            position_side=position_side,
            operation="create_stop_market_order",
        )
        params["algoClOrdId"] = cid
        params["clientOrderId"] = cid
        await self._acquire_limit(is_order=True, priority_reduce_only=bool(reduce_only))
        try:
            payload = await self._ex.create_order(
                symbol, "market", str(side), format_decimal(q_qty), None, params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_stop_market_order", exc) from exc
        finally:
            self._report_rate_headers()
        if not isinstance(payload, Mapping):
            raise GridExchangeError(
                self.id,
                "create_stop_market_order",
                f"条件单响应不是对象: {type(payload).__name__}",
            )
        result = self._order_from_payload(
            payload,
            operation="create_stop_market_order",
            fallback_symbol=symbol,
            fallback_side=side,
            fallback_price=q_stop,
            fallback_amount=q_qty,
        )
        return self._cache_order(result)

    async def create_stop_limit_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        price: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        margin: bool = False,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        """提交 OKX 原生 Stop-Limit 条件止损限价单；仅合约市场传递 ``reduceOnly``（P0-05/P0-06/P0-09）。"""
        cid = validate_client_id(client_id, exchange=self.id, operation="create_stop_limit_order")
        precision = await self.market_precision(symbol)
        q_price, q_qty = quantize_order(price, qty, precision, side=side)
        q_stop, _ = quantize_order(stop_price, qty, precision)
        if q_price <= ZERO:
            raise GridOrderRejected(
                self.id,
                "create_stop_limit_order",
                f"无效止损限价: {q_price}",
                payload={"price": str(q_price), "symbol": symbol},
            )
        if q_stop <= ZERO:
            raise GridOrderRejected(
                self.id,
                "create_stop_limit_order",
                f"无效止损触发价: {q_stop}",
                payload={"stop_price": str(q_stop), "symbol": symbol},
            )
        min_amount = self.min_order_amount(symbol)
        if not reduce_only and min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_stop_limit_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        is_contract = self._is_contract_market(symbol)
        if is_contract:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_stop_limit_order",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                    payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
                )
            td_mode = str(self._margin_mode)
        elif margin:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_stop_limit_order",
                    "请求要求杠杆下单（margin=True），但适配器配置的是 spot 模式",
                    payload={"margin_mode": str(self._margin_mode)},
                )
            td_mode = str(self._margin_mode)
        else:
            td_mode = "cash"
        params: Dict[str, Any] = {"tdMode": td_mode}
        await self._check_min_notional_precheck(
            operation="create_stop_limit_order",
            symbol=symbol,
            side=side,
            qty=q_qty,
            precision=precision,
            reduce_only=bool(reduce_only),
            close_position=bool(params.get("closePosition")),
            price=q_price,
        )
        if reduce_only and is_contract:
            # OKX V5 实测：ordType='trigger' + reduceOnly=True 会报 51205；
            # 合约止损限价单走 ordType='conditional'（stopLossPrice + slOrdPx）
            params["stopLossPrice"] = format_decimal(q_stop)
            params["slOrdPx"] = format_decimal(q_price)
        else:
            params["triggerPrice"] = format_decimal(q_stop)
        self._apply_position_mode_params(
            params,
            is_contract=is_contract,
            side=side,
            reduce_only=bool(reduce_only),
            position_side=position_side,
            operation="create_stop_limit_order",
        )
        params["algoClOrdId"] = cid
        params["clientOrderId"] = cid
        await self._acquire_limit(is_order=True, priority_reduce_only=bool(reduce_only))
        try:
            payload = await self._ex.create_order(
                symbol,
                "limit",
                str(side),
                format_decimal(q_qty),
                format_decimal(q_price),
                params,
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_stop_limit_order", exc) from exc
        finally:
            self._report_rate_headers()
        if not isinstance(payload, Mapping):
            raise GridExchangeError(
                self.id,
                "create_stop_limit_order",
                f"条件限价单响应不是对象: {type(payload).__name__}",
            )
        result = self._order_from_payload(
            payload,
            operation="create_stop_limit_order",
            fallback_symbol=symbol,
            fallback_side=side,
            fallback_price=q_price,
            fallback_amount=q_qty,
        )
        return self._cache_order(result)

    async def _confirm_post_only_canceled(self, req: OrderRequest,
                                          result: OrderResult) -> OrderResult:
        effective_fallback = self._effective_fallback(req)
        if not req.post_only or effective_fallback == "none" or not result.id:
            return result
        if result.status not in (OrderStatus.OPEN, OrderStatus.UNKNOWN):
            return result
        if result.filled > ZERO:
            return result
        latest = result
        for _ in range(_POST_ONLY_RECHECK_ATTEMPTS):
            await asyncio.sleep(_POST_ONLY_RECHECK_DELAY)
            try:
                latest = await self.fetch_order(str(result.id), req.symbol)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("post-only 复查失败（交给对账兜底）: %s", exc)
                return latest
            if latest.filled > ZERO:
                return latest
            if latest.status not in (OrderStatus.OPEN, OrderStatus.UNKNOWN):
                return latest
        return latest

    def _is_post_only_placed_then_canceled(self, req: OrderRequest,
                                           result: OrderResult) -> bool:
        return (
            req.post_only
            and self._effective_fallback(req) != "none"
            and result.status is OrderStatus.CANCELED
            and result.filled <= ZERO
        )

    async def create_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        reduce_only: bool = True,
        margin: Optional[bool] = None,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
        reference_price: Optional[Decimal] = None,
    ) -> OrderResult:
        """提交市价单；支持现货杠杆 ``tdMode``（P0-05/P0-06/P0-09），仅合约市场传 ``reduceOnly``。"""
        cid = validate_client_id(client_id, exchange=self.id, operation="create_market_order")
        precision = await self.market_precision(symbol)
        q_qty = floor_to_step(qty, precision.amount_step)
        if q_qty <= ZERO:
            raise GridOrderRejected(
                self.id,
                "create_market_order",
                f"无效市价单数量: {q_qty}",
                payload={"qty": str(qty), "symbol": symbol},
            )
        min_amount = self.min_order_amount(symbol)
        is_dust_reduce_only = bool(reduce_only and min_amount is not None and q_qty < min_amount)
        # P0-06: reduce_only=True 放行本地 < min_amount 拦截以允许清理粉尘仓位（保留 q_qty <= 0 拦截）
        if not reduce_only and min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_market_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        is_contract = self._is_contract_market(symbol)
        if is_contract:
            if not self._margin_mode.is_margin:
                raise GridOrderRejected(
                    self.id,
                    "create_market_order",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                    payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
                )
            td_mode = str(self._margin_mode)
        else:
            use_margin = self._margin_mode.is_margin if margin is None else bool(margin)
            if use_margin:
                if not self._margin_mode.is_margin:
                    raise GridOrderRejected(
                        self.id,
                        "create_market_order",
                        "请求要求杠杆下单（margin=True），但适配器配置的是 spot 模式",
                        payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
                    )
                td_mode = str(self._margin_mode)
            else:
                td_mode = "cash"
        params: Dict[str, Any] = {"tdMode": td_mode}
        ref_px = to_decimal(reference_price) if reference_price is not None else None
        await self._check_min_notional_precheck(
            operation="create_market_order",
            symbol=symbol,
            side=side,
            qty=q_qty,
            precision=precision,
            reduce_only=bool(reduce_only),
            close_position=bool(params.get("closePosition")),
            price=ref_px,
            fetch_ticker_fallback=True,
        )
        self._apply_position_mode_params(
            params,
            is_contract=is_contract,
            side=side,
            reduce_only=bool(reduce_only),
            position_side=position_side,
            operation="create_market_order",
        )
        params["clientOrderId"] = cid
        await self._acquire_limit(is_order=True, priority_reduce_only=bool(reduce_only))
        try:
            payload = await self._ex.create_order(
                symbol, "market", str(side), format_decimal(q_qty), None, params
            )
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("create_market_order", exc)
            close_pos_fn = getattr(self._ex, "privatePostTradeClosePosition", None)
            if (
                is_dust_reduce_only
                and is_contract
                and isinstance(translated, GridOrderRejected)
                and callable(close_pos_fn)
            ):
                _LOG.warning(
                    "okx.create_market_order(%s) 粉尘平仓 qty=%s 被拒，改走 /api/v5/trade/close-position 兜底: %s",
                    symbol,
                    q_qty,
                    translated,
                )
                _, inst_id = self._market_id(symbol, "create_market_order")
                cp_req: Dict[str, Any] = {
                    "instId": inst_id,
                    "mgnMode": td_mode,
                    "clOrdId": cid,
                }
                if params.get("posSide"):
                    cp_req["posSide"] = params["posSide"]
                await self._acquire_limit(is_order=True, priority_reduce_only=True)
                try:
                    cp_resp = await close_pos_fn(cp_req)
                except Exception as cp_exc:  # noqa: BLE001
                    raise self._fail("create_market_order", cp_exc) from cp_exc
                finally:
                    self._report_rate_headers()
                ensure_okx_response_ok(cp_resp, operation="create_market_order", symbol=symbol)
                return self._cache_order(
                    OrderResult(
                        id=cid,
                        client_id=cid,
                        status=OrderStatus.CLOSED,
                        side=side,
                        price=None,
                        amount=q_qty,
                        filled=q_qty,
                        remaining=ZERO,
                        symbol=symbol,
                        order_type="market",
                        reduce_only=True,
                        raw={"close_position_fallback": True, "response": dict(cp_resp)},
                    )
                )
            raise translated from exc
        finally:
            self._report_rate_headers()
        if not isinstance(payload, Mapping):
            raise GridExchangeError(
                self.id,
                "create_market_order",
                f"市价单响应不是对象: {type(payload).__name__}",
            )
        result = self._order_from_payload(
            payload,
            operation="create_market_order",
            fallback_symbol=symbol,
            fallback_side=side,
            fallback_amount=q_qty,
        )
        return self._cache_order(result)

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        """撤单（P0-05）。

        * 正常返回优先解析交易所最新快照，不用旧缓存覆盖真实成交/终态；
        * 遇 ``OrderNotFound`` 必须先调 ``fetch_order`` 核实终态再决定返回；
        * ``_cancelled_from`` 完整保留 ``stop_price`` 等字段。
        """
        self._require_markets("cancel_order")
        not_found = False
        payload: Any = {}
        await self._acquire_limit(priority_reduce_only=True)
        try:
            payload = await self._ex.cancel_order(order_id, symbol)
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("cancel_order", exc)
            if self._is_order_not_found(exc, translated):
                not_found = True
                payload = {}
            else:
                raise translated from exc
        finally:
            self._report_rate_headers()
        if not_found:
            await self._acquire_limit(priority_reduce_only=True)
            try:
                payload = await self._ex.cancel_order(order_id, symbol, {"trigger": True})
                not_found = False
            except Exception as trigger_exc:  # noqa: BLE001
                trigger_translated = self._fail("cancel_order", trigger_exc)
                if not self._is_order_not_found(trigger_exc, trigger_translated):
                    raise trigger_translated from trigger_exc
            finally:
                self._report_rate_headers()

        cached = self._order_cache.get(str(order_id))
        if not_found:
            # P0-05 / AUD-EX-P0-02: 遇 OrderNotFound 必须先查 fetch_order 核实真实终态；
            # 反查无结果且本地无终态快照时严禁伪造 CANCELED(filled=0)，上抛 GridOrderNotFoundError 由调用方按持仓对账。
            snapshot = await self._fetch_order_quiet(order_id, symbol)
            if snapshot is not None:
                return self._cache_order(snapshot)
            if cached is not None and cached.is_terminal:
                return cached
            raise GridOrderNotFoundError(
                self.id,
                "cancel_order",
                f"撤单遇 OrderNotFound 且反查未找到订单 {order_id}，无法确认终态，请按持仓对账",
                payload={"order_id": str(order_id), "symbol": symbol, "reason": "order_not_found"},
            )

        if isinstance(payload, Mapping):
            candidate: Optional[OrderResult] = None
            try:
                candidate = self._order_from_payload(
                    payload,
                    operation="cancel_order",
                    fallback_symbol=symbol,
                    fallback_side=(cached.side if cached else None),
                    fallback_price=(cached.price if cached else None),
                    fallback_amount=(cached.amount if cached else None),
                )
            except GridExchangeError:
                candidate = None
            # 若交易所直接给出了权威终态（如 CLOSED 或带真实 filled 的 CANCELED），原样返回
            if candidate is not None and candidate.status is not OrderStatus.UNKNOWN:
                if candidate.is_terminal or candidate.filled > ZERO:
                    return self._cache_order(candidate)
        # AUD-EX-P0-02: OKX 撤单响应常仅含 ordId/clOrdId/sCode，查最新快照并在仍为 OPEN 时短退避轮询确认终态；
        # 轮询后仍未进入终态时抛出 GridExchangeError，绝不伪造 CANCELED。
        snapshot = await self._fetch_order_quiet(order_id, symbol)
        if snapshot is not None:
            if snapshot.is_terminal:
                return self._cache_order(snapshot)
            for delay in _CANCEL_CONFIRM_DELAYS:
                await asyncio.sleep(delay)
                polled = await self._fetch_order_quiet(order_id, symbol)
                if polled is None:
                    snapshot = None
                    break
                snapshot = polled
                if snapshot.is_terminal:
                    return self._cache_order(snapshot)
            if snapshot is not None and not snapshot.is_terminal:
                raise GridExchangeError(
                    self.id,
                    "cancel_order",
                    f"撤单后短退避轮询 {len(_CANCEL_CONFIRM_DELAYS)} 次订单 {order_id} 仍处于非终态 ({snapshot.status})，无法确认已撤单",
                    payload={
                        "order_id": str(order_id),
                        "symbol": symbol,
                        "status": str(snapshot.status),
                        "filled": str(snapshot.filled),
                        "reason": "cancel_non_terminal",
                    },
                )
        if cached is not None and cached.is_terminal:
            return cached
        raise GridOrderNotFoundError(
            self.id,
            "cancel_order",
            f"撤单后反查未找到订单 {order_id}，无法确认终态，请按持仓对账",
            payload={"order_id": str(order_id), "symbol": symbol, "reason": "order_not_found"},
        )

    @staticmethod
    def _cancelled_from(order: OrderResult, *, order_id: Optional[str]) -> OrderResult:
        """把订单快照改写为 ``CANCELED``（P0-05：补全 ``stop_price`` 与全部扩展字段拷贝）。"""
        return OrderResult(
            id=order_id if order_id is not None else order.id,
            client_id=order.client_id,
            status=OrderStatus.CANCELED,
            side=order.side,
            price=order.price,
            amount=order.amount,
            filled=order.filled,
            remaining=order.remaining,
            avg_price=order.avg_price,
            stop_price=order.stop_price,
            fee_cost=order.fee_cost,
            fee_currency=order.fee_currency,
            timestamp=order.timestamp,
            symbol=order.symbol,
            order_type=order.order_type,
            time_in_force=order.time_in_force,
            reduce_only=order.reduce_only,
            raw=dict(order.raw),
        )

    @staticmethod
    def _synthesized_cancelled(order_id: str, *, symbol: Optional[str] = None) -> OrderResult:
        return OrderResult(
            id=str(order_id),
            client_id=None,
            status=OrderStatus.CANCELED,
            side=Side.BUY,
            price=None,
            amount=ZERO,
            filled=ZERO,
            remaining=ZERO,
            timestamp=None,
            symbol=symbol,
            raw={"synthesized": True, "not_found": True},
        )

    async def _fetch_order_quiet(self, order_id: str, symbol: str) -> Optional[OrderResult]:
        try:
            return await self.fetch_order(order_id, symbol)
        except GridOrderNotFoundError:
            return None

    @staticmethod
    def _is_order_not_found(exc: BaseException, translated: GridExchangeError) -> bool:
        if isinstance(translated, GridOrderNotFoundError):
            return True
        try:
            import ccxt

            if isinstance(exc, ccxt.OrderNotFound):
                return True
        except Exception:  # pragma: no cover
            pass
        text = (
            f"{translated.payload.get('code', '')} "
            f"{translated.payload.get('sCode', '')} "
            f"{translated.payload.get('detail', '')} "
            f"{translated.message}"
        ).lower()
        return any(code in text for code in _ORDER_NOT_FOUND_CODES) or (
            "does not exist" in text or "order not found" in text
        )

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        self._require_markets("fetch_order")
        await self._acquire_limit()
        try:
            payload = await self._ex.fetch_order(order_id, symbol)
        except Exception as exc:  # noqa: BLE001
            self._report_rate_headers()
            translated = self._fail("fetch_order", exc)
            if not self._is_order_not_found(exc, translated):
                raise translated from exc
            await self._acquire_limit()
            try:
                payload = await self._ex.fetch_order(order_id, symbol, {"trigger": True})
            except Exception as trigger_exc:  # noqa: BLE001
                trigger_translated = self._fail("fetch_order", trigger_exc)
                if not self._is_order_not_found(trigger_exc, trigger_translated):
                    raise trigger_translated from trigger_exc
                raise translated from trigger_exc
            finally:
                self._report_rate_headers()
        else:
            self._report_rate_headers()
        if not isinstance(payload, Mapping):
            raise GridExchangeError(self.id, "fetch_order", "订单查询响应不是对象")
        result = self._order_from_payload(payload, operation="fetch_order",
                                          fallback_symbol=symbol)
        return self._cache_order(result)

    async def fetch_order_by_client_id(
        self,
        client_id: str,
        symbol: str,
    ) -> Optional[OrderResult]:
        """按 ``clOrdId`` / ``algoClOrdId`` 反查普通单与条件单（P0-06）；不存在返回 ``None``。"""
        self._require_markets("fetch_order_by_client_id")
        cid = str(client_id or "").strip()
        if not cid:
            return None
        await self._acquire_limit()
        try:
            payload = await self._ex.fetch_order(
                None, symbol, {"clientOrderId": cid, "clOrdId": cid}
            )
        except Exception as exc:  # noqa: BLE001
            self._report_rate_headers()
            translated = self._fail("fetch_order_by_client_id", exc)
            if not self._is_order_not_found(exc, translated):
                raise translated from exc
            await self._acquire_limit()
            try:
                raw_algo_fn = getattr(self._ex, "privateGetTradeOrderAlgo", None)
                if callable(raw_algo_fn):
                    raw_resp = await raw_algo_fn({"algoClOrdId": cid})
                    ensure_okx_response_ok(
                        scrub_secrets(raw_resp, self._secrets) if isinstance(raw_resp, Mapping) else raw_resp,
                        operation="fetch_order_by_client_id",
                        symbol=symbol,
                    )
                    data_rows = raw_resp.get("data") if isinstance(raw_resp, Mapping) else None
                    if isinstance(data_rows, list) and data_rows:
                        parse_fn = getattr(self._ex, "parse_order", None)
                        market = (getattr(self._ex, "markets", None) or {}).get(symbol)
                        payload = parse_fn(data_rows[0], market) if callable(parse_fn) else data_rows[0]
                    else:
                        return None
                else:
                    payload = await self._ex.fetch_order(
                        None, symbol, {"trigger": True, "algoClOrdId": cid, "clientOrderId": cid}
                    )
            except GridExchangeError as trigger_err:
                if self._is_order_not_found(trigger_err, trigger_err):
                    return None
                raise
            except Exception as trigger_exc:  # noqa: BLE001
                trigger_translated = self._fail("fetch_order_by_client_id", trigger_exc)
                if self._is_order_not_found(trigger_exc, trigger_translated):
                    return None
                raise trigger_translated from trigger_exc
            finally:
                self._report_rate_headers()
        else:
            self._report_rate_headers()
        if not isinstance(payload, Mapping):
            raise GridExchangeError(self.id, "fetch_order_by_client_id", "订单查询响应不是对象")
        result = self._order_from_payload(payload, operation="fetch_order_by_client_id",
                                          fallback_symbol=symbol)
        return self._cache_order(result)

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        self._require_markets("fetch_open_orders")
        await self._acquire_limit()
        try:
            payload = await self._call_read_with_time_sync(
                "fetch_open_orders", lambda: self._ex.fetch_open_orders(symbol)
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_open_orders", exc) from exc
        finally:
            self._report_rate_headers()
        if payload is None:
            payload = []
        if not isinstance(payload, (list, tuple)):
            raise GridExchangeError(self.id, "fetch_open_orders", "挂单列表响应不是数组")
        entries: List[Any] = list(payload)
        for algo_params in ({"trigger": True}, {"trigger": True, "ordType": "conditional"}):
            await self._acquire_limit()
            try:
                algo_payload = await self._ex.fetch_open_orders(symbol, None, None, algo_params)
            except Exception as exc:  # noqa: BLE001
                _LOG.error("okx.fetch_open_orders 查询 Algo 条件单(%s)失败: %s", algo_params, exc)
                raise self._fail("fetch_open_orders", exc) from exc
            finally:
                self._report_rate_headers()
            if isinstance(algo_payload, (list, tuple)):
                entries.extend(algo_payload)
        results: List[OrderResult] = []
        seen_ids: set[str] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            order = self._order_from_payload(entry, operation="fetch_open_orders",
                                             fallback_symbol=symbol)
            if order.client_id is None:
                info = entry.get("info") if isinstance(entry.get("info"), Mapping) else None
                algo_cid = (info or {}).get("algoClOrdId")
                if algo_cid:
                    order.client_id = str(algo_cid)
            # P1-04: 按 order.id 去重
            if order.id and order.id in seen_ids:
                continue
            if order.id:
                seen_ids.add(order.id)
            results.append(self._cache_order(order))
        return results

    async def fetch_my_trades(
        self,
        symbol: str,
        since: Optional[int] = None,
        limit: Optional[int] = None,
        *,
        max_pages: int = 10,
    ) -> List[Fill]:
        self._require_markets("fetch_my_trades")
        cur_since = coerce_int_ts(since)
        page_limit = int(limit) if limit is not None and int(limit) > 0 else None
        effective_page_size = page_limit if page_limit is not None else 100
        pages_cap = max(1, int(max_pages))
        fills: List[Fill] = []
        seen_ids: set[str] = set()

        for _ in range(pages_cap):
            await self._acquire_limit(weight=5)
            try:
                payload = await self._call_read_with_time_sync(
                    "fetch_my_trades",
                    lambda cs=cur_since: self._ex.fetch_my_trades(
                        symbol, since=cs, limit=page_limit
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                raise self._fail("fetch_my_trades", exc) from exc
            finally:
                self._report_rate_headers()
            if not payload:
                break
            raw_count = 0
            added_this_page = 0
            max_ts_this_page: Optional[int] = None
            for trade in payload:
                if not isinstance(trade, Mapping):
                    continue
                raw_count += 1
                try:
                    parsed = parse_fill(
                        trade,
                        exchange=self.id,
                        operation="fetch_my_trades",
                        fallback_symbol=symbol,
                    )
                except ValueError as exc:
                    raise GridExchangeError(
                        self.id, "fetch_my_trades",
                        f"交易所返回的成交记录无法解析: {exc}",
                    ) from exc
                if parsed.trade_id not in seen_ids:
                    seen_ids.add(parsed.trade_id)
                    fills.append(parsed)
                    added_this_page += 1
                if parsed.timestamp is not None:
                    if max_ts_this_page is None or parsed.timestamp > max_ts_this_page:
                        max_ts_this_page = parsed.timestamp
            if raw_count < effective_page_size or added_this_page == 0 or max_ts_this_page is None:
                break
            next_since = max_ts_this_page + 1
            if cur_since is not None and next_since <= cur_since:
                break
            cur_since = next_since
        return fills

    # -- 借贷（isolated 走 quick-margin，cross 走 spot-manual-borrow-repay） -- #

    async def _borrow_or_repay(self, operation: str, currency: str,
                               amount: Decimal, side: str,
                               symbol: Optional[str]) -> None:
        if self._is_contract_market(symbol):
            raise GridNotSupported(
                self.id, operation,
                "永续/交割合约不需要借贷（直接以保证金开仓）",
            )
        if amount is None:
            return
        dec_amount = to_decimal(amount)
        if dec_amount is None or dec_amount <= ZERO:
            return
        ccy = str(currency or "").strip().upper()
        if not ccy:
            raise GridExchangeError(self.id, operation, "借贷币种不能为空")
        if self._margin_mode is MarginMode.CROSS:
            await self._manual_borrow_repay(operation, ccy, dec_amount, side)
        else:
            try:
                await self._quick_margin(operation, ccy, dec_amount, side, symbol)
            except GridExchangeError as exc:
                if not _is_endpoint_gone_text(f"{exc.payload.get('detail', '')} {exc.message}"):
                    raise
                _LOG.debug("quick-margin-borrow-repay 已下线（404），降级到统一借还端点: %s", exc)
                await self._unified_borrow_repay(operation, ccy, dec_amount, side, symbol)

    async def _quick_margin(self, operation: str, ccy: str, amount: Decimal,
                            side: str, symbol: Optional[str]) -> None:
        unified, market_id = self._market_id(symbol, operation)
        request = {
            "instId": market_id,
            "ccy": ccy,
            "side": side,
            "amt": self._currency_precision(ccy, amount),
        }
        await self._acquire_limit()
        try:
            response = await self._ex.private_post_account_quick_margin_borrow_repay(request)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(operation, exc) from exc
        finally:
            self._report_rate_headers()
        ensure_okx_response_ok(
            scrub_secrets(response, self._secrets) if isinstance(response, Mapping) else response,
            operation=operation, symbol=unified,
        )

    async def _unified_borrow_repay(self, operation: str, ccy: str,
                                    amount: Decimal, side: str,
                                    symbol: Optional[str]) -> None:
        unified, market_id = self._market_id(symbol, operation)
        request = {
            "instId": market_id,
            "ccy": ccy,
            "side": side,
            "amt": self._currency_precision(ccy, amount),
        }
        method = getattr(self._ex, "private_post_account_borrow_repay", None)
        if method is None:  # pragma: no cover
            raise GridNotSupported(
                self.id, operation,
                "当前 ccxt 版本没有 borrow-repay 端点，逐仓借贷不可用",
            )
        await self._acquire_limit()
        try:
            response = await method(request)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(operation, exc) from exc
        finally:
            self._report_rate_headers()
        ensure_okx_response_ok(
            scrub_secrets(response, self._secrets) if isinstance(response, Mapping) else response,
            operation=operation, symbol=unified,
        )

    async def _manual_borrow_repay(self, operation: str, ccy: str,
                                   amount: Decimal, side: str) -> None:
        method = getattr(self._ex, "private_post_account_spot_manual_borrow_repay", None)
        if method is None:  # pragma: no cover
            raise GridNotSupported(
                self.id, operation,
                "当前 ccxt 版本没有 spot-manual-borrow-repay 端点，"
                "cross 模式无法手动借/还",
            )
        request = {
            "ccy": ccy,
            "side": side,
            "amt": self._currency_precision(ccy, amount),
        }
        await self._acquire_limit()
        try:
            response = await method(request)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(operation, exc) from exc
        finally:
            self._report_rate_headers()
        ensure_okx_response_ok(
            scrub_secrets(response, self._secrets) if isinstance(response, Mapping) else response,
            operation=operation, symbol=self._symbol,
        )

    async def margin_borrow(self, currency: str, amount: Decimal,
                            symbol: Optional[str] = None) -> None:
        await self._borrow_or_repay("margin_borrow", currency, amount, "borrow", symbol)

    async def margin_repay(self, currency: str, amount: Decimal,
                           symbol: Optional[str] = None) -> None:
        await self._borrow_or_repay("margin_repay", currency, amount, "repay", symbol)

    async def fetch_margin_info(self, symbol: str) -> MarginInfo:
        self._require_markets("fetch_margin_info")
        base, quote = split_symbol(symbol)
        is_contract = self._is_contract_market(symbol)
        if is_contract:
            params = {"type": self._contract_balance_type(symbol)}
        elif self._margin_mode.is_margin:
            params = {"type": "margin"}
        else:
            params = {"type": "trading"}
        await self._acquire_limit()
        try:
            raw = await self._ex.fetch_balance(params)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_margin_info", exc) from exc
        finally:
            self._report_rate_headers()
        info = raw.get("info") if isinstance(raw, Mapping) else None
        first: Mapping[str, Any] = {}
        details: List[Mapping[str, Any]] = []
        if isinstance(info, Mapping):
            data = info.get("data")
            if isinstance(data, list) and data and isinstance(data[0], Mapping):
                first = data[0]
                entries = first.get("details")
                if isinstance(entries, list):
                    details = [e for e in entries if isinstance(e, Mapping)]

        if is_contract:
            debt_base = ZERO
            debt_quote = ZERO
        else:
            debt_base = self._debt_of(details, base)
            debt_quote = self._debt_of(details, quote)
        equity = self._usd_equity(first, quote)
        margin_ratio = self._ratio_to_pct(first_present(first, "mgnRatio"))
        liquidation = self._liquidation_price(first, details)

        positions: List[Position] = []
        positions_fetched = False
        degraded = False
        if is_contract and hasattr(self._ex, "fetch_positions"):
            try:
                positions = await self.fetch_positions(symbol)
                positions_fetched = True
                for pos in positions:
                    if pos.liquidation_price is not None and liquidation is None:
                        liquidation = pos.liquidation_price
                    if pos.margin_ratio is not None and margin_ratio is None:
                        margin_ratio = pos.margin_ratio
            except GridExchangeError as exc:
                # P0-01: 严禁静默吞错伪造 999999，记录日志并保持 margin_ratio=None (fail-closed)
                _LOG.warning(
                    "okx.fetch_margin_info(%s) 查询持仓失败，保持 margin_ratio=None (fail-closed): %s",
                    symbol,
                    exc,
                )
                degraded = True
        if (
            is_contract
            and positions_fetched
            and margin_ratio is None
            and equity is not None
            and equity > ZERO
            and not any(p.contracts != ZERO for p in positions)
        ):
            margin_ratio = Decimal("999999")

        return MarginInfo(
            symbol=symbol,
            margin_mode=self._margin_mode,
            margin_ratio=margin_ratio,
            liquidation_price=liquidation,
            equity=equity,
            debt_base=debt_base,
            debt_quote=debt_quote,
            raw=dict(info) if isinstance(info, Mapping) else {},
            degraded=degraded,
        )

    _USD_PEGGED_QUOTES = frozenset({"USD", "USDT", "USDC", "BUSD", "DAI"})

    @staticmethod
    def _ratio_to_pct(value: Any) -> Optional[Decimal]:
        ratio = decimal_str(value)
        if ratio is None:
            return None
        return ratio * Decimal("100")

    @classmethod
    def _usd_equity(cls, first: Mapping[str, Any], quote: str) -> Optional[Decimal]:
        if quote.upper() not in cls._USD_PEGGED_QUOTES:
            return None
        return decimal_str(first_present(first, "totalEq", "adjEq"))

    @staticmethod
    def _debt_of(details: List[Mapping[str, Any]], currency: str) -> Optional[Decimal]:
        if not currency:
            return None
        needle = currency.upper()
        for entry in details:
            if str(entry.get("ccy") or "").strip().upper() != needle:
                continue
            cross = decimal_str(entry.get("liab"))
            isolated = decimal_str(entry.get("isoLiab"))
            if cross is not None or isolated is not None:
                return (cross or ZERO) + (isolated or ZERO)
            return decimal_str(entry.get("crossLiab"))
        return None

    @staticmethod
    def _liquidation_price(first: Mapping[str, Any],
                           details: List[Mapping[str, Any]]) -> Optional[Decimal]:
        direct = decimal_str(first_present(first, "liqPx", "liqPrice"))
        if direct is not None:
            return direct
        for entry in details:
            value = decimal_str(first_present(entry, "liqPx", "liqPrice"))
            if value is not None:
                return value
        return None

    async def fetch_borrow_interest(self, symbol: str) -> List[InterestRecord]:
        self._require_markets("fetch_borrow_interest")
        if self._is_contract_market(symbol):
            return []
        base, quote = split_symbol(symbol)
        _, market_id = self._market_id(symbol, "fetch_borrow_interest")

        records: List[InterestRecord] = []
        seen = set()
        history_available = True
        for ccy in (base, quote):
            if not ccy or not history_available:
                continue
            request = {"instId": market_id, "ccy": ccy.upper()}
            await self._acquire_limit()
            try:
                response = await self._ex.private_get_account_quick_margin_borrow_repay_history(request)
            except Exception as exc:  # noqa: BLE001
                if _is_endpoint_gone(exc):
                    _LOG.debug("quick-margin-borrow-repay-history 不可用，降级到 interest-accrued: %s", exc)
                    history_available = False
                    break
                raise self._fail("fetch_borrow_interest", exc) from exc
            finally:
                self._report_rate_headers()
            for row in self._rows(response):
                record = self._interest_from_row(row, fallback_ccy=ccy)
                if record is None:
                    continue
                key = (record.currency, record.timestamp, str(record.amount))
                if key in seen:
                    continue
                seen.add(key)
                records.append(record)
        if records:
            return records

        # 回退：OKX 的已计利息接口（ccxt 封装）
        for ccy in (base, quote):
            if not ccy:
                continue
            await self._acquire_limit()
            try:
                payload = await self._ex.fetch_borrow_interest(
                    ccy, symbol, None, None, {"marginMode": str(self._margin_mode)}
                )
            except Exception as exc:  # noqa: BLE001
                # P1-04: 正确捕获 ccxt.NotSupported（翻译为 GridNotSupported）并跳过
                translated = self._fail("fetch_borrow_interest", exc)
                if isinstance(translated, GridNotSupported):
                    continue
                raise translated from exc
            finally:
                self._report_rate_headers()
            for entry in payload or []:
                if not isinstance(entry, Mapping):
                    continue
                amount = decimal_str(first_present(entry, "interest"))
                if amount is None:
                    continue
                currency = str(first_present(entry, "currency") or ccy)
                rate = decimal_str(first_present(entry, "interestRate"))
                ts = coerce_int_ts(first_present(entry, "timestamp"))
                key = (currency.upper(), ts, str(amount))
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    InterestRecord(
                        currency=currency.upper(),
                        amount=amount,
                        rate=rate,
                        timestamp=ts,
                        raw=dict(entry.get("info") or entry),
                    )
                )
        return records

    @staticmethod
    def _rows(response: Any) -> List[Mapping[str, Any]]:
        if not isinstance(response, Mapping):
            return []
        data = response.get("data")
        if isinstance(data, list):
            return [row for row in data if isinstance(row, Mapping)]
        return []

    @staticmethod
    def _interest_from_row(row: Mapping[str, Any], *, fallback_ccy: str) -> Optional[InterestRecord]:
        amount = decimal_str(
            first_present(row, "interest", "intAmt", "interestAmt", "accruedInterest", "charge")
        )
        if amount is None:
            return None
        currency = str(first_present(row, "ccy", "currency") or fallback_ccy).upper()
        return InterestRecord(
            currency=currency,
            amount=amount,
            rate=decimal_str(first_present(row, "interestRate", "intRate", "rate")),
            timestamp=coerce_int_ts(first_present(row, "ts", "timestamp", "uTime", "cTime")),
            raw=dict(row),
        )

    # -- 保证金准备 -------------------------------------------------------- #

    async def prepare_margin(self, symbol: str, mode: MarginMode,
                             leverage: int) -> None:
        resolved = MarginMode.from_value(mode)
        if self._is_contract_market(symbol):
            if resolved is MarginMode.SPOT:
                raise GridNotSupported(
                    self.id, "prepare_margin",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                )
            await self._ensure_net_position_mode(symbol)
        elif resolved is MarginMode.SPOT:
            return
        self._require_markets("prepare_margin")
        params = {"marginMode": str(resolved), "lever": int(leverage)}
        await self._acquire_limit()
        try:
            await self._ex.set_leverage(int(leverage), symbol, params)
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("prepare_margin", exc)
            if self._is_already_set(translated):
                return
            raise translated from exc
        finally:
            self._report_rate_headers()

    async def _ensure_net_position_mode(self, symbol: str) -> None:
        """确保合约账户持仓模式与 ``self._hedge_mode`` 一致（AUD-EX-P0-04 / P2-03）。"""
        self._require_markets("prepare_margin")
        target_hedged = bool(self._hedge_mode)
        target_mode = "long_short_mode" if target_hedged else "net_mode"
        current = await self._fetch_position_mode()
        if current == target_mode:
            return
        if not self._allow_position_mode_switch:
            raise GridExchangeError(
                self.id,
                "prepare_margin",
                f"账户持仓模式为 {current!r}，执行层要求 {target_mode}；"
                "请在 OKX 手动切换，或显式配置 allow_position_mode_switch=True 允许自动切换",
                payload={"pos_mode": current, "expected_pos_mode": target_mode},
            )
        set_mode = getattr(self._ex, "set_position_mode", None)
        if not callable(set_mode):
            raise GridExchangeError(
                self.id, "prepare_margin", "ccxt 实例不支持 set_position_mode"
            )
        await self._acquire_limit()
        try:
            await set_mode(target_hedged, symbol)
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("prepare_margin", exc)
            if not self._is_already_set(translated):
                raise translated from exc
        finally:
            self._report_rate_headers()

    async def _fetch_position_mode(self) -> Optional[str]:
        getter = getattr(self._ex, "privateGetAccountConfig", None)
        if not callable(getter):
            return None
        await self._acquire_limit()
        try:
            resp = await getter({})
        except Exception as exc:  # noqa: BLE001
            raise self._fail("prepare_margin", exc) from exc
        finally:
            self._report_rate_headers()
        data = resp.get("data") if isinstance(resp, Mapping) else None
        if isinstance(data, (list, tuple)) and data:
            first = data[0]
            if isinstance(first, Mapping):
                mode = first.get("posMode")
                if mode:
                    return str(mode)
        return None

    @staticmethod
    def _is_already_set(exc: GridExchangeError) -> bool:
        code = str(exc.payload.get("code") or "")
        scode = str(exc.payload.get("sCode") or "")
        text = f"{code} {scode} {exc.message} {exc.payload.get('detail', '')}".lower()
        # AUD-EX-P1-06: 明确排除持仓/挂单/参数冲突错误码与短语，严禁吞掉真实冲突
        if any(c in text for c in _CONFLICT_ERROR_CODES):
            return False
        if any(phrase in text for phrase in _CONFLICT_ERROR_PHRASES):
            return False
        return any(hint in text for hint in _ALREADY_SET_HINTS)

    # -- 合约扩展（永续 / 交割）-------------------------------------------- #

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        self._require_markets("fetch_positions")
        if not hasattr(self._ex, "fetch_positions"):
            raise GridNotSupported(self.id, "fetch_positions", "底层 ccxt 实例不支持 fetch_positions")
        symbols = [symbol] if symbol else None
        await self._acquire_limit(weight=5)
        try:
            payload = await self._call_read_with_time_sync(
                "fetch_positions", lambda: self._ex.fetch_positions(symbols)
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_positions", exc) from exc
        finally:
            self._report_rate_headers()
        if payload is None:
            return []
        if not isinstance(payload, (list, tuple)):
            raise GridExchangeError(self.id, "fetch_positions", "持仓响应不是数组")
        positions: List[Position] = []
        for entry in payload:
            if not isinstance(entry, Mapping):
                continue
            pos_symbol = str(entry.get("symbol") or symbol or "")
            if symbol and pos_symbol and pos_symbol != symbol:
                continue
            info = entry.get("info") if isinstance(entry.get("info"), Mapping) else {}
            contracts = decimal_str(first_present(entry, "contracts"))
            if contracts is None:
                contracts = decimal_str(first_present(info, "pos")) or ZERO
            contract_size = decimal_str(first_present(entry, "contractSize")) or Decimal("1")
            raw_mode = first_present(entry, "marginMode") or first_present(info, "mgnMode")
            margin_mode: Optional[MarginMode] = None
            if raw_mode:
                try:
                    margin_mode = MarginMode.from_value(raw_mode)
                except ValueError:
                    margin_mode = None
            raw_mgn_ratio = first_present(entry, "marginRatio")
            if raw_mgn_ratio is None and info:
                raw_mgn_ratio = first_present(info, "mgnRatio")
            margin_ratio = self._ratio_to_pct(raw_mgn_ratio)
            liq_px = decimal_str(first_present(entry, "liquidationPrice"))
            if liq_px is None and info:
                liq_px = decimal_str(first_present(info, "liqPx"))
            notional = decimal_str(first_present(entry, "notional"))
            if notional is None:
                notional = decimal_str(first_present(info, "notionalUsd"))
            entry_price = decimal_str(first_present(entry, "entryPrice"))
            if entry_price is None:
                entry_price = decimal_str(first_present(info, "avgPx"))
            mark_price = decimal_str(first_present(entry, "markPrice"))
            if mark_price is None:
                mark_price = decimal_str(first_present(info, "markPx"))
            unrealized_pnl = decimal_str(first_present(entry, "unrealizedPnl"))
            if unrealized_pnl is None:
                unrealized_pnl = decimal_str(first_present(info, "upl"))
            pos_leverage = decimal_str(first_present(entry, "leverage"))
            if pos_leverage is None:
                pos_leverage = decimal_str(first_present(info, "lever"))
            positions.append(
                Position(
                    symbol=pos_symbol,
                    side=str(first_present(entry, "side") or first_present(info, "posSide") or "net"),
                    contracts=contracts,
                    contract_size=contract_size,
                    notional=notional,
                    entry_price=entry_price,
                    mark_price=mark_price,
                    liquidation_price=liq_px,
                    unrealized_pnl=unrealized_pnl,
                    leverage=pos_leverage,
                    margin_mode=margin_mode,
                    margin_ratio=margin_ratio,
                    raw=dict(entry),
                )
            )
        return positions

    async def fetch_funding_rate(self, symbol: str) -> FundingRate:
        self._require_markets("fetch_funding_rate")
        if not hasattr(self._ex, "fetch_funding_rate"):
            raise GridNotSupported(self.id, "fetch_funding_rate", "底层 ccxt 实例不支持 fetch_funding_rate")
        await self._acquire_limit()
        try:
            data = await self._ex.fetch_funding_rate(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_funding_rate", exc) from exc
        finally:
            self._report_rate_headers()
        if not isinstance(data, Mapping):
            raise GridExchangeError(self.id, "fetch_funding_rate", "资金费率响应不是对象")
        info = data.get("info") if isinstance(data.get("info"), Mapping) else {}
        funding_rate = decimal_str(first_present(data, "fundingRate"))
        if funding_rate is None:
            funding_rate = decimal_str(first_present(info, "fundingRate"))
        next_funding_rate = decimal_str(first_present(data, "nextFundingRate"))
        if next_funding_rate is None:
            next_funding_rate = decimal_str(first_present(info, "nextFundingRate"))
        return FundingRate(
            symbol=str(data.get("symbol") or symbol),
            funding_rate=funding_rate,
            next_funding_rate=next_funding_rate,
            funding_timestamp=coerce_int_ts(
                first_present(data, "fundingTimestamp") or first_present(info, "fundingTime")
            ),
            mark_price=decimal_str(first_present(data, "markPrice")),
            index_price=decimal_str(first_present(data, "indexPrice")),
            raw=dict(data),
        )

    async def fetch_funding_rate_history(
        self,
        symbol: str,
        *,
        limit: int = 30,
    ) -> List[FundingRate]:
        """查询 OKX 永续合约历史资金费率序列，不可用时回退单点查询。"""
        self._require_markets("fetch_funding_rate_history")
        if not hasattr(self._ex, "fetch_funding_rate_history"):
            return [await self.fetch_funding_rate(symbol)]
        await self._acquire_limit()
        try:
            rows = await self._ex.fetch_funding_rate_history(symbol, limit=max(1, int(limit)))
        except Exception:  # noqa: BLE001
            return [await self.fetch_funding_rate(symbol)]
        finally:
            self._report_rate_headers()
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
            return [await self.fetch_funding_rate(symbol)]
        out: List[FundingRate] = []
        for item in rows:
            if not isinstance(item, Mapping):
                continue
            info = item.get("info") if isinstance(item.get("info"), Mapping) else {}
            fr = decimal_str(first_present(item, "fundingRate"))
            if fr is None:
                fr = decimal_str(first_present(info, "fundingRate"))
            out.append(
                FundingRate(
                    symbol=str(item.get("symbol") or symbol),
                    funding_rate=fr,
                    next_funding_rate=None,
                    funding_timestamp=coerce_int_ts(
                        first_present(item, "timestamp")
                        or first_present(info, "fundingTime")
                    ),
                    mark_price=None,
                    index_price=None,
                    raw=dict(item),
                )
            )
        return out or [await self.fetch_funding_rate(symbol)]

    def _normalize_funding_symbol(self, inst_id: Any, *, ccy: str = "") -> str:
        raw_id = str(inst_id or "").strip()
        if not raw_id:
            return ""
        if "/" in raw_id:
            return raw_id
        safe_symbol = getattr(self._ex, "safe_symbol", None)
        if callable(safe_symbol):
            for args in ((raw_id, None, None, "swap"), (raw_id,)):
                try:
                    resolved = safe_symbol(*args)
                    if isinstance(resolved, str) and "/" in resolved:
                        return resolved
                except TypeError:
                    continue
                except Exception:  # noqa: BLE001
                    break
        markets_by_id = getattr(self._ex, "markets_by_id", None)
        if isinstance(markets_by_id, Mapping) and raw_id in markets_by_id:
            entry = markets_by_id[raw_id]
            if isinstance(entry, (list, tuple)):
                for m in entry:
                    if isinstance(m, Mapping) and (m.get("swap") or m.get("contract") or m.get("future")) and m.get("symbol"):
                        return str(m["symbol"])
                for m in entry:
                    if isinstance(m, Mapping) and m.get("symbol"):
                        return str(m["symbol"])
            elif isinstance(entry, Mapping) and entry.get("symbol"):
                return str(entry["symbol"])
        parts = raw_id.split("-")
        if len(parts) >= 3 and parts[2].upper() == "SWAP":
            base, quote = parts[0].upper(), parts[1].upper()
            ccy_up = str(ccy or "").strip().upper()
            settle = ccy_up if ccy_up in (base, quote) else quote
            return f"{base}/{quote}:{settle}"
        if len(parts) == 2:
            return f"{parts[0].upper()}/{parts[1].upper()}"
        return raw_id

    async def fetch_funding_payments(
        self,
        symbol: Optional[str] = None,
        *,
        since_ms: Optional[int] = None,
        limit: int = 100,
        max_pages: int = 10,
        inst_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """拉取 OKX 永续合约资金费率实际结算流水（P1-06：>7 天自动切 Archive、过滤 instType、权重 30、自动分页）。"""
        self._require_markets("fetch_funding_payments")
        begin_ts = coerce_int_ts(since_ms) if since_ms is not None else None
        now_ms = int(time.time() * 1000)
        seven_days_ms = 7 * 86_400_000
        use_archive = begin_ts is not None and (now_ms - begin_ts) > seven_days_ms

        bills_fn = None
        if use_archive:
            bills_fn = getattr(self._ex, "privateGetAccountBillsArchive", None)
            if not callable(bills_fn):
                _LOG.warning(
                    "okx.fetch_funding_payments: 底层 ccxt 实例不支持 privateGetAccountBillsArchive，回退 privateGetAccountBills"
                )
        if not callable(bills_fn):
            bills_fn = getattr(self._ex, "privateGetAccountBills", None)
        if not callable(bills_fn):
            _LOG.warning("okx.fetch_funding_payments: 底层 ccxt 实例不支持 privateGetAccountBills，返回空列表")
            return []

        resolved_inst_type = str(inst_type or "").strip().upper()
        if not resolved_inst_type:
            if symbol:
                try:
                    market = self._ex.market(symbol)
                    if isinstance(market, Mapping):
                        if market.get("swap"):
                            resolved_inst_type = "SWAP"
                        elif market.get("future"):
                            resolved_inst_type = "FUTURES"
                except Exception as exc:  # noqa: BLE001
                    _LOG.debug("okx.fetch_funding_payments 解析 instType 失败: %s", exc)
            if not resolved_inst_type and self._is_contract:
                resolved_inst_type = "SWAP"

        page_limit = min(max(1, int(limit)), 100)
        base_params: Dict[str, Any] = {
            "type": "8",
            "limit": str(page_limit),
        }
        if resolved_inst_type:
            base_params["instType"] = resolved_inst_type
        if begin_ts is not None:
            base_params["begin"] = str(begin_ts)

        target_symbols = set()
        target_inst_ids = set()
        if symbol:
            target_symbols.add(str(symbol).strip())
            try:
                market = self._ex.market(symbol)
                if isinstance(market, Mapping):
                    if market.get("symbol"):
                        target_symbols.add(str(market["symbol"]).strip())
                    if market.get("id"):
                        target_inst_ids.add(str(market["id"]).strip())
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("okx.fetch_funding_payments 解析 symbol 市场失败: %s", exc)

        pages_cap = max(1, int(max_pages))
        results: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        cursor_after: Optional[str] = None

        for _ in range(pages_cap):
            params = dict(base_params)
            if cursor_after:
                params["after"] = cursor_after
            await self._acquire_limit(weight=30)
            try:
                response = await self._call_read_with_time_sync(
                    "fetch_funding_payments",
                    lambda p=params: bills_fn(p),
                )
            except Exception as exc:  # noqa: BLE001
                if _is_endpoint_gone(exc):
                    _LOG.warning("okx.fetch_funding_payments 端点不可用（返回空列表）: %s", exc)
                    return results
                translated = self._fail("fetch_funding_payments", exc)
                if isinstance(translated, GridNotSupported) or self.sandbox:
                    _LOG.warning("okx.fetch_funding_payments 不可用（返回空列表）: %s", translated)
                    return results
                raise translated from exc
            finally:
                self._report_rate_headers()
            if isinstance(response, Mapping) and "code" in response:
                try:
                    ensure_okx_response_ok(
                        scrub_secrets(response, self._secrets),
                        operation="fetch_funding_payments",
                        symbol=symbol,
                    )
                except GridExchangeError as exc:
                    if isinstance(exc, GridRateLimitError):
                        self._trigger_rate_limit_breaker(exc, exc)
                    if self.sandbox:
                        _LOG.warning("okx.fetch_funding_payments 沙箱返回异常（返回空列表）: %s", exc)
                        return results
                    raise
            rows = self._rows(response)
            if not rows:
                break
            raw_count = len(rows)
            added_this_page = 0
            last_bill_id: Optional[str] = None
            for row in rows:
                bill_type = first_present(row, "type")
                if bill_type is not None and str(bill_type).strip() != "8":
                    continue
                if resolved_inst_type:
                    row_it = first_present(row, "instType")
                    if row_it is not None and str(row_it).strip().upper() != resolved_inst_type:
                        continue
                raw_bill_id = first_present(row, "billId", "id")
                if raw_bill_id is not None:
                    last_bill_id = str(raw_bill_id).strip()
                ts_ms = coerce_int_ts(first_present(row, "ts", "timestamp"))
                if ts_ms is None:
                    continue
                pnl_dec = decimal_str(first_present(row, "pnl"))
                bal_chg_dec = decimal_str(first_present(row, "balChg"))
                if pnl_dec is not None and (pnl_dec != ZERO or bal_chg_dec is None):
                    payment_dec = pnl_dec
                else:
                    payment_dec = bal_chg_dec
                if payment_dec is None:
                    continue
                payment_quote = str(payment_dec)
                currency = str(first_present(row, "ccy", "currency") or "USDT").strip().upper()
                raw_inst_id = str(first_present(row, "instId") or "").strip()
                norm_symbol = self._normalize_funding_symbol(raw_inst_id, ccy=currency)
                if symbol:
                    if norm_symbol not in target_symbols and (
                        not target_inst_ids or raw_inst_id not in target_inst_ids
                    ):
                        continue
                exchange_bill_id = (
                    last_bill_id
                    if last_bill_id
                    else f"{norm_symbol}:{ts_ms}:{payment_quote}"
                )
                if exchange_bill_id in seen_ids:
                    continue
                seen_ids.add(exchange_bill_id)
                fr_dec = decimal_str(first_present(row, "fundingRate"))
                notional_dec = decimal_str(first_present(row, "positionNotional", "notional"))
                results.append(
                    {
                        "exchange_bill_id": exchange_bill_id,
                        "ts_ms": ts_ms,
                        "symbol": norm_symbol,
                        "funding_rate": str(fr_dec) if fr_dec is not None else None,
                        "position_notional": str(notional_dec) if notional_dec is not None else None,
                        "payment_quote": payment_quote,
                        "currency": currency,
                        "source": "exchange_bill",
                        "raw": dict(row),
                    }
                )
                added_this_page += 1
            if raw_count < page_limit or added_this_page == 0 or not last_bill_id or last_bill_id == cursor_after:
                break
            cursor_after = last_bill_id
        return results

    # -- WebSocket --------------------------------------------------------- #

    def supports_ws(self) -> bool:
        if not bool(self.supports_ws_flag):
            return False
        try:
            import ccxt.pro as ccxtpro

            return isinstance(self._ex, ccxtpro.Exchange)
        except Exception:  # pragma: no cover
            return False

    @staticmethod
    def _is_not_supported_error(exc: BaseException) -> bool:
        return isinstance(exc, NotImplementedError) or type(exc).__name__ == "NotSupported"

    @staticmethod
    def _extract_book_ticker_entry(payload: Any, symbol: str) -> Optional[Mapping[str, Any]]:
        if not isinstance(payload, Mapping):
            return None
        direct = payload.get(symbol)
        if isinstance(direct, Mapping):
            return direct
        if any(k in payload for k in ("bid", "ask", "bidPx", "askPx", "bidPrice", "askPrice")):
            return payload
        if len(payload) == 1:
            sole = next(iter(payload.values()))
            if isinstance(sole, Mapping):
                return sole
        return None

    @staticmethod
    def _book_ticker_from_ccxt(data: Mapping[str, Any], symbol: str) -> Ticker:
        info = data.get("info") if isinstance(data.get("info"), Mapping) else {}
        bid = decimal_str(first_present(data, "bid", "bidPx", "bidPrice"))
        if bid is None and info:
            bid = decimal_str(first_present(info, "bidPx", "bid", "bidPrice"))
        ask = decimal_str(first_present(data, "ask", "askPx", "askPrice"))
        if ask is None and info:
            ask = decimal_str(first_present(info, "askPx", "ask", "askPrice"))
        bid_size = decimal_str(first_present(data, "bidVolume", "bid_size", "bidSz"))
        if bid_size is None and info:
            bid_size = decimal_str(first_present(info, "bidSz", "bidVolume", "bidSize"))
        ask_size = decimal_str(first_present(data, "askVolume", "ask_size", "askSz"))
        if ask_size is None and info:
            ask_size = decimal_str(first_present(info, "askSz", "askVolume", "askSize"))
        last = decimal_str(first_present(data, "last", "close"))
        if (last is None or last <= ZERO) and (
            bid is not None and bid > ZERO and ask is not None and ask > ZERO
        ):
            last = (bid + ask) / Decimal("2")
        ts = coerce_int_ts(
            first_present(data, "timestamp", "ts")
            or (first_present(info, "ts", "timestamp") if info else None)
        )
        raw_dict = dict(data) if isinstance(data, Mapping) else {}
        if bid_size is not None:
            raw_dict["bid_size"] = bid_size
            raw_dict.setdefault("bidVolume", bid_size)
        if ask_size is not None:
            raw_dict["ask_size"] = ask_size
            raw_dict.setdefault("askVolume", ask_size)
        return Ticker(
            symbol=str(data.get("symbol") or symbol),
            last=last,
            bid=bid,
            ask=ask,
            timestamp=ts,
            raw=raw_dict,
        )

    @staticmethod
    def _book_ticker_from_orderbook(ob: Mapping[str, Any], symbol: str) -> Ticker:
        bids = ob.get("bids") or ()
        asks = ob.get("asks") or ()
        bid: Optional[Decimal] = None
        bid_size: Optional[Decimal] = None
        ask: Optional[Decimal] = None
        ask_size: Optional[Decimal] = None
        if isinstance(bids, (list, tuple)) and bids:
            top_bid = bids[0]
            if isinstance(top_bid, (list, tuple)) and len(top_bid) >= 1:
                bid = decimal_str(top_bid[0])
                if len(top_bid) >= 2:
                    bid_size = decimal_str(top_bid[1])
        if isinstance(asks, (list, tuple)) and asks:
            top_ask = asks[0]
            if isinstance(top_ask, (list, tuple)) and len(top_ask) >= 1:
                ask = decimal_str(top_ask[0])
                if len(top_ask) >= 2:
                    ask_size = decimal_str(top_ask[1])
        last: Optional[Decimal] = None
        if bid is not None and bid > ZERO and ask is not None and ask > ZERO:
            last = (bid + ask) / Decimal("2")
        elif bid is not None and bid > ZERO:
            last = bid
        elif ask is not None and ask > ZERO:
            last = ask
        ts = coerce_int_ts(first_present(ob, "timestamp", "ts"))
        raw_dict = dict(ob)
        if bid_size is not None:
            raw_dict["bid_size"] = bid_size
            raw_dict.setdefault("bidVolume", bid_size)
        if ask_size is not None:
            raw_dict["ask_size"] = ask_size
            raw_dict.setdefault("askVolume", ask_size)
        return Ticker(
            symbol=str(ob.get("symbol") or symbol),
            last=last,
            bid=bid,
            ask=ask,
            timestamp=ts,
            raw=raw_dict,
        )

    async def watch_ticker(self, symbol: str) -> Ticker:
        if not self.supports_ws():
            raise GridNotSupported(self.id, "watch_ticker", "当前实例不支持 WebSocket")
        self._require_markets("watch_ticker")
        try:
            data = await self._ex.watch_ticker(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("watch_ticker", exc) from exc
        if not isinstance(data, Mapping):
            raise GridExchangeError(self.id, "watch_ticker", "WS 行情响应不是对象")
        return self._ticker_from_ccxt(data, symbol)

    async def watch_book_ticker(self, symbol: str) -> Ticker:
        if not self.supports_ws():
            raise GridNotSupported(self.id, "watch_book_ticker", "当前实例不支持 WebSocket")
        self._require_markets("watch_book_ticker")
        has_map = getattr(self._ex, "has", None)

        # 1. 优先 watch_bids_asks([symbol])
        watch_ba = getattr(self._ex, "watch_bids_asks", None)
        if callable(watch_ba) and not (
            isinstance(has_map, Mapping) and has_map.get("watchBidsAsks") is False
        ):
            try:
                raw = await watch_ba([symbol])
                entry = self._extract_book_ticker_entry(raw, symbol)
                if entry is not None:
                    return self._book_ticker_from_ccxt(entry, symbol)
            except Exception as exc:  # noqa: BLE001
                if not self._is_not_supported_error(exc):
                    raise self._fail("watch_book_ticker", exc) from exc

        # 2. 次选 watch_order_book(symbol, limit=1)
        watch_ob = getattr(self._ex, "watch_order_book", None)
        if callable(watch_ob) and not (
            isinstance(has_map, Mapping) and has_map.get("watchOrderBook") is False
        ):
            try:
                try:
                    ob = await watch_ob(symbol, limit=1)
                except TypeError:
                    ob = await watch_ob(symbol, 1)
                if isinstance(ob, Mapping):
                    return self._book_ticker_from_orderbook(ob, symbol)
            except Exception as exc:  # noqa: BLE001
                if not self._is_not_supported_error(exc):
                    raise self._fail("watch_book_ticker", exc) from exc

        # 3. 兜底 watch_ticker(symbol)
        watch_tk = getattr(self._ex, "watch_ticker", None)
        if callable(watch_tk):
            try:
                data = await watch_tk(symbol)
            except Exception as exc:  # noqa: BLE001
                if self._is_not_supported_error(exc):
                    raise GridNotSupported(
                        self.id, "watch_book_ticker", f"底层不支持 watch_book_ticker: {exc}"
                    ) from exc
                raise self._fail("watch_book_ticker", exc) from exc
            if not isinstance(data, Mapping):
                raise GridExchangeError(self.id, "watch_book_ticker", "WS 行情响应不是对象")
            return self._book_ticker_from_ccxt(data, symbol)

        raise GridNotSupported(
            self.id,
            "watch_book_ticker",
            "底层 ccxt.pro 实例不支持 watch_bids_asks / watch_order_book / watch_ticker",
        )

    async def watch_orders(self, symbol: str) -> List[OrderResult]:
        if not self.supports_ws():
            raise GridNotSupported(self.id, "watch_orders", "当前实例不支持 WebSocket")
        self._require_markets("watch_orders")
        try:
            payload = await self._ex.watch_orders(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("watch_orders", exc) from exc
        if payload is None:
            return []
        if not isinstance(payload, (list, tuple)):
            raise GridExchangeError(self.id, "watch_orders", "WS 订单响应不是数组")
        results: List[OrderResult] = []
        for entry in payload:
            if not isinstance(entry, Mapping):
                continue
            # P1-04: 缺 side 时查本地缓存，绝不盲目默认 Side.BUY
            raw_id = first_present(entry, "id")
            cached = self._order_cache.get(str(raw_id)) if raw_id is not None else None
            results.append(
                self._cache_order(
                    self._order_from_payload(
                        entry,
                        operation="watch_orders",
                        fallback_symbol=symbol,
                        fallback_side=(cached.side if cached is not None else None),
                        fallback_amount=Decimal("0"),
                    )
                )
            )
        return results

    async def watch_my_trades(self, symbol: str) -> List[Fill]:
        if not self.supports_ws():
            raise GridNotSupported(self.id, "watch_my_trades", "当前实例不支持 WebSocket")
        self._require_markets("watch_my_trades")
        has_map = getattr(self._ex, "has", None)
        watch_fn = getattr(self._ex, "watch_my_trades", None)
        if not callable(watch_fn) or (
            isinstance(has_map, Mapping) and has_map.get("watchMyTrades") is False
        ):
            raise GridNotSupported(
                self.id, "watch_my_trades", "底层 ccxt.pro 实例不支持 watch_my_trades"
            )
        try:
            payload = await watch_fn(symbol)
        except Exception as exc:  # noqa: BLE001
            if self._is_not_supported_error(exc):
                raise GridNotSupported(
                    self.id, "watch_my_trades", f"底层不支持 watch_my_trades: {exc}"
                ) from exc
            raise self._fail("watch_my_trades", exc) from exc
        if payload is None:
            return []
        if not isinstance(payload, (list, tuple)):
            raise GridExchangeError(self.id, "watch_my_trades", "WS 成交响应不是数组")
        fills: List[Fill] = []
        seen_ids: set[str] = set()
        for entry in payload:
            if not isinstance(entry, Mapping):
                continue
            try:
                parsed = parse_fill(
                    entry,
                    exchange=self.id,
                    operation="watch_my_trades",
                    fallback_symbol=symbol,
                )
            except ValueError as exc:
                raise GridExchangeError(
                    self.id, "watch_my_trades", f"WS 成交记录无法解析: {exc}"
                ) from exc
            if parsed.trade_id not in seen_ids:
                seen_ids.add(parsed.trade_id)
                fills.append(parsed)
        return fills
