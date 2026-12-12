# -*- coding: utf-8 -*-
"""Binance 适配器（现货 / 真借币现货杠杆 / 永续及交割合约）。"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from decimal import Decimal
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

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
    AccountMarginGovernanceSnapshot,
    DEFAULT_BINANCE_LEVERAGE_TIERS,
    LeverageBracketTier,
    compute_account_margin_governance,
    compute_tiered_maint_margin,
    normalize_leverage_tiers,
    BoundedOrderCache,
    _attach_secret_log_guard,
    coerce_int_ts,
    decimal_str,
    derive_fallback_client_id,
    first_present,
    floor_to_step,
    format_decimal,
    is_contract_symbol,
    is_inverse_contract_symbol,
    is_post_only_rejection,
    parse_fill,
    parse_order_result,
    quantize_order,
    quantize_to_step,
    resolve_default_symbol,
    resolve_leverage,
    resolve_margin_mode,
    split_symbol,
    translate_error,
    validate_client_id,
)

if TYPE_CHECKING:
    from ..config import ExchangeConfig

__all__ = ["BinanceAdapter"]

_LOG = logging.getLogger(__name__)

#: Binance ``precisionMode``（实测 4 == ``ccxt.TICK_SIZE``）。
_BINANCE_PRECISION_MODE = 4  # ccxt.TICK_SIZE

_DEFAULT_AMOUNT_STEP = Decimal("0.00000001")
_DEFAULT_PRICE_TICK = Decimal("0.00000001")

#: ``prepare_margin`` 判定"已经处于目标状态"的消息片段（P0-02：已彻底移除
#: ``"margin type cannot be changed"``，严禁吞掉有持仓时的 ``-4048`` 错误）。
_ALREADY_SET_HINTS = (
    "no need",
    "no need to change",
    "no need to change margin type",
    "-4046",
    "already",
    "not modified",
    "same margin",
    "无需",
    "已设置",
)


class BinanceAdapter(ExchangeAdapter):
    """Binance 现货 / 杠杆现货 / 合约适配器。"""

    id = "binance"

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
            resolved_type = "delivery" if is_inverse_contract_symbol(self._symbol) else "future"
        elif self._margin_mode is MarginMode.SPOT:
            resolved_type = "spot"
        else:
            resolved_type = "margin"

        self._default_type: str = resolved_type
        self._is_contract: bool = (
            resolved_type in ("future", "delivery", "swap")
            or is_contract_symbol(self._symbol)
        )
        self._allow_position_mode_switch: bool = bool(
            getattr(exchange_cfg, "allow_position_mode_switch", False)
        )
        self._hedge_mode: bool = bool(
            getattr(exchange_cfg, "hedge_mode", False)
        )
        self._strict_precision: bool = bool(
            getattr(exchange_cfg, "strict_precision", True)
        )
        raw_retry_delay = getattr(exchange_cfg, "retry_algo_delay", None)
        self.retry_algo_delay: float = max(
            0.0, float(0.5 if raw_retry_delay is None else raw_retry_delay)
        )
        raw_cancel_delay = getattr(exchange_cfg, "cancel_retry_algo_delay", None)
        self._cancel_retry_algo_delay: float = max(
            0.0, float(0.15 if raw_cancel_delay is None else raw_cancel_delay)
        )
        recv_window = int(getattr(exchange_cfg, "recv_window_ms", 5000) or 5000)
        timeout_ms = int(getattr(exchange_cfg, "timeout_ms", 10000) or 10000)

        options: Dict[str, Any] = {
            "defaultType": resolved_type,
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
        self._ex, ws_supported = self._new_client(config)
        # P2-03: 仅设置实例属性，禁止污染 BinanceAdapter 类属性
        self.supports_ws_flag = ws_supported
        # P0-11: 确保 client.logger 也挂载统一脱敏过滤器
        _attach_secret_log_guard(self._ex, self._secrets)
        # P1-01: 有界 LRU 订单缓存（上限 2000）
        self._order_cache: BoundedOrderCache = BoundedOrderCache(maxsize=2000)
        # P2-07A: 盘中分层 MMR 缓存（symbol -> Tuple[LeverageBracketTier, ...]）
        self._leverage_tiers_cache: Dict[str, Tuple[LeverageBracketTier, ...]] = {}
        self._leverage_tiers_cache_ts: Dict[str, float] = {}
        self._leverage_tiers_ttl_sec: float = max(
            60.0, float(getattr(exchange_cfg, "leverage_tiers_ttl_sec", 3600.0) or 3600.0)
        )
        raw_fallback_brackets = getattr(exchange_cfg, "leverage_brackets_fallback", None)
        self._leverage_brackets_fallback: Dict[str, Tuple[LeverageBracketTier, ...]] = {}
        if isinstance(raw_fallback_brackets, Mapping):
            for fb_sym, fb_tiers in raw_fallback_brackets.items():
                norm_fb = normalize_leverage_tiers(fb_tiers)
                if norm_fb:
                    self._leverage_brackets_fallback[str(fb_sym)] = norm_fb
        if self.sandbox:
            if hasattr(self._ex, "enable_demo_trading"):
                self._ex.enable_demo_trading(True)
            else:  # pragma: no cover - 旧版 ccxt 兜底
                self._ex.set_sandbox_mode(True)

    # -- 构造辅助 ---------------------------------------------------------- #

    @staticmethod
    def _new_client(config: Dict[str, Any]) -> Tuple[Any, bool]:
        try:  # pragma: no cover - 正常环境走 pro
            import ccxt.pro as ccxtpro

            return ccxtpro.binance(config), True
        except Exception:  # noqa: BLE001 - pro 缺失时退回 REST
            import ccxt.async_support as ccxtasync

            return ccxtasync.binance(config), False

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
        if self._default_type in ("future", "swap", "delivery", "linear", "inverse"):
            return self._default_type
        if self._is_contract:
            return "delivery" if self._is_inverse_market(self._symbol) else "future"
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
        msg = f"{exc} {translated}".lower()
        if "418" in msg:
            cooldown_sec = max(cooldown_sec, 60.0)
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
            "-1021" in text
            or "timestamp for this request" in text
            or "outside of the recvwindow" in text
            or "ahead of the server" in text
        )

    async def _sync_time_difference(self) -> bool:
        load_td = getattr(self._ex, "load_time_difference", None)
        if not callable(load_td):
            return False
        try:
            await load_td()
            return True
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("binance.load_time_difference 重试校准失败: %s", exc)
            return False

    async def _call_read_with_time_sync(self, operation: str, fn: Callable[[], Any]) -> Any:
        """P1-06: 捕获 Binance -1021 时自动调用 load_time_difference() 并对幂等读操作重试一次。"""
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            if self._is_timestamp_error(exc):
                _LOG.warning("binance.%s 捕获 -1021 时间戳偏移，尝试 load_time_difference 后重试一次", operation)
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
        """若挂载了 ``DualLayerRateLimiter``，在 REST 请求/下单前扣减令牌（P1-06 支持市场权重与减仓优先）。"""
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
        """把 Binance 响应头 ``X-MBX-USED-WEIGHT-1M`` 与 ``X-MBX-ORDER-COUNT-10S/1M`` 回馈给限流器（P1-06）。"""
        limiter = getattr(self, "_rate_limiter", None)
        if limiter is None or self._ex is None:
            return
        headers = getattr(self._ex, "last_response_headers", None)
        if not isinstance(headers, Mapping):
            return
        egress_ip = str(getattr(self, "egress_ip", "default") or "default")
        market_type = self._rate_limit_market_type()
        used_weight: Optional[int] = None
        count_10s: Optional[int] = None
        count_1m: Optional[int] = None
        for key, val in headers.items():
            k = str(key).strip().lower()
            if k == "x-mbx-used-weight-1m":
                try:
                    used_weight = int(str(val).strip())
                except (TypeError, ValueError):
                    pass
            elif k == "x-mbx-order-count-10s":
                try:
                    count_10s = int(str(val).strip())
                except (TypeError, ValueError):
                    pass
            elif k == "x-mbx-order-count-1m":
                try:
                    count_1m = int(str(val).strip())
                except (TypeError, ValueError):
                    pass
        if used_weight is not None:
            try:
                limiter.report_used_weight(
                    self.id, used_weight, egress_ip=egress_ip, market_type=market_type
                )
            except TypeError:
                limiter.report_used_weight(self.id, used_weight, egress_ip=egress_ip)
        if count_10s is not None or count_1m is not None:
            report_ord = getattr(limiter, "report_order_counts", None)
            if callable(report_ord):
                report_ord(self.account_id, count_10s=count_10s, count_1m=count_1m)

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

    def _contract_type(self, symbol: Optional[str] = None) -> str:
        return "delivery" if self._is_inverse_market(symbol) else "future"

    def _margin_params(self, *, require_price: bool = False,
                       symbol: Optional[str] = None) -> Dict[str, Any]:
        """杠杆相关下单参数（合约市场不传 ``marginMode``）。"""
        if self._is_contract_market(symbol):
            return {}
        if self._margin_mode is MarginMode.ISOLATED:
            return {"marginMode": "isolated"}
        if self._margin_mode is MarginMode.CROSS:
            return {"marginMode": "cross"}
        return {}

    def _cache_order(self, order: OrderResult) -> OrderResult:
        if order.id:
            self._order_cache.put(str(order.id), order)
        return order

    def _order_from_payload(self, payload: Mapping[str, Any], *,
                            operation: str,
                            fallback_symbol: Optional[str] = None,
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
        # P1-04: 校准时间偏移（若底层客户端支持）
        load_td = getattr(self._ex, "load_time_difference", None)
        if callable(load_td):
            try:
                res = load_td()
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:  # noqa: BLE001 - 时间校准失败不阻断市场加载
                _LOG.debug("binance.load_time_difference 失败（忽略）: %s", exc)
        self._markets_loaded = True
        self._precision_cache.clear()

    async def close(self) -> None:
        """关闭底层连接；幂等、不抛异常并清空缓存（P1-04 / base.py:190 契约）。"""
        client = self._ex
        try:
            if client is not None and hasattr(client, "close"):
                await client.close()
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("binance.close 清理异常（已吞并）: %s", exc)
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
        if int(getattr(self._ex, "precisionMode", _BINANCE_PRECISION_MODE)) != _BINANCE_PRECISION_MODE:
            raise GridNotSupported(
                self.id, "market_precision",
                "Binance 的 precisionMode 不是 TICK_SIZE，无法把 precision 直接当作 "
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
        min_notional = decimal_str((limits.get("cost") or {}).get("min"))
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
        """``limits.amount.min``；拿不到返回 ``None``。"""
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

    @staticmethod
    def _extract_book_ticker_entry(payload: Any, symbol: str) -> Optional[Mapping[str, Any]]:
        if not isinstance(payload, Mapping):
            return None
        direct = payload.get(symbol)
        if isinstance(direct, Mapping):
            return direct
        if any(k in payload for k in ("bid", "ask", "bidPrice", "askPrice", "b", "a")):
            return payload
        if len(payload) == 1:
            sole = next(iter(payload.values()))
            if isinstance(sole, Mapping):
                return sole
        return None

    @staticmethod
    def _book_ticker_from_ccxt(data: Mapping[str, Any], symbol: str) -> Ticker:
        info = data.get("info") if isinstance(data.get("info"), Mapping) else {}
        bid = decimal_str(first_present(data, "bid", "bidPrice", "b"))
        if bid is None and info:
            bid = decimal_str(first_present(info, "b", "bidPrice", "bid"))
        ask = decimal_str(first_present(data, "ask", "askPrice", "a"))
        if ask is None and info:
            ask = decimal_str(first_present(info, "a", "askPrice", "ask"))
        bid_size = decimal_str(first_present(data, "bidVolume", "bid_size", "bidQty", "B"))
        if bid_size is None and info:
            bid_size = decimal_str(first_present(info, "B", "bidQty", "bidSize"))
        ask_size = decimal_str(first_present(data, "askVolume", "ask_size", "askQty", "A"))
        if ask_size is None and info:
            ask_size = decimal_str(first_present(info, "A", "askQty", "askSize"))
        last = decimal_str(first_present(data, "last", "close"))
        if (last is None or last <= ZERO) and (
            bid is not None and bid > ZERO and ask is not None and ask > ZERO
        ):
            last = (bid + ask) / Decimal("2")
        ts = coerce_int_ts(
            first_present(data, "timestamp", "E", "T")
            or (first_present(info, "E", "T", "ts", "timestamp") if info else None)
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

    async def _fetch_book_ticker_supplement(self, symbol: str) -> Optional[Ticker]:
        """当 Binance 24h ticker 缺失 bid/ask 时，尝试通过 bookTicker 补齐真实 L1 BBO。"""
        has_map = getattr(self._ex, "has", None)
        fetch_ba = getattr(self._ex, "fetch_bids_asks", None)
        if callable(fetch_ba) and not (
            isinstance(has_map, Mapping) and has_map.get("fetchBidsAsks") is False
        ):
            try:
                await self._acquire_limit()
                try:
                    raw = await self._call_read_with_time_sync(
                        "fetch_bids_asks", lambda: fetch_ba([symbol])
                    )
                finally:
                    self._report_rate_headers()
                entry = self._extract_book_ticker_entry(raw, symbol)
                if entry is not None:
                    return self._book_ticker_from_ccxt(entry, symbol)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("binance.fetch_ticker(%s) fetch_bids_asks 补齐失败（忽略）: %s", symbol, exc)

        market_id: Optional[str] = None
        try:
            market = self._ex.market(symbol)
            if isinstance(market, Mapping) and market.get("id"):
                market_id = str(market["id"])
        except Exception:  # noqa: BLE001
            market_id = None
        if not market_id:
            return None

        bt_fn = (
            getattr(self._ex, "fapiPublicGetTickerBookTicker", None)
            if self._is_contract_market(symbol)
            else getattr(self._ex, "publicGetTickerBookTicker", None)
        )
        if callable(bt_fn):
            try:
                await self._acquire_limit()
                try:
                    raw = await self._call_read_with_time_sync(
                        "fetch_book_ticker", lambda: bt_fn({"symbol": market_id})
                    )
                finally:
                    self._report_rate_headers()
                entry = self._extract_book_ticker_entry(raw, symbol)
                if entry is not None:
                    return self._book_ticker_from_ccxt(entry, symbol)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("binance.fetch_ticker(%s) bookTicker 端点补齐失败（忽略）: %s", symbol, exc)
        return None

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
        ticker = self._ticker_from_ccxt(data, symbol)
        if (
            ticker.bid is None
            or ticker.bid <= ZERO
            or ticker.ask is None
            or ticker.ask <= ZERO
        ):
            bt = await self._fetch_book_ticker_supplement(symbol)
            if bt is not None:
                merged_bid = bt.bid if (bt.bid is not None and bt.bid > ZERO) else ticker.bid
                merged_ask = bt.ask if (bt.ask is not None and bt.ask > ZERO) else ticker.ask
                merged_last = ticker.last
                if (merged_last is None or merged_last <= ZERO) and (
                    merged_bid is not None
                    and merged_bid > ZERO
                    and merged_ask is not None
                    and merged_ask > ZERO
                ):
                    merged_last = (merged_bid + merged_ask) / Decimal("2")
                merged_raw = dict(ticker.raw)
                if "bid_size" in bt.raw:
                    merged_raw["bid_size"] = bt.raw["bid_size"]
                    merged_raw.setdefault("bidVolume", bt.raw["bid_size"])
                if "ask_size" in bt.raw:
                    merged_raw["ask_size"] = bt.raw["ask_size"]
                    merged_raw.setdefault("askVolume", bt.raw["ask_size"])
                ticker = replace(
                    ticker,
                    last=merged_last,
                    bid=merged_bid,
                    ask=merged_ask,
                    timestamp=ticker.timestamp or bt.timestamp,
                    raw=merged_raw,
                )
        return ticker

    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        self._require_markets("fetch_balance")
        if self._is_contract_market(self._symbol):
            params: Dict[str, Any] = {"type": self._contract_type(self._symbol)}
        elif self._margin_mode is MarginMode.SPOT:
            params = {"type": "spot"}
        elif self._margin_mode is MarginMode.ISOLATED:
            params = {"type": "margin", "marginMode": "isolated"}
            if self._symbol:
                params["symbols"] = [self._symbol]
        else:
            params = {"type": "margin"}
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
                    debt=to_decimal(account.get("debt")) or ZERO,
                )
        if currency is not None:
            needle = str(currency).upper()
            return {code: bal for code, bal in balances.items() if code.upper() == needle}
        return balances

    # -- 订单 -------------------------------------------------------------- #

    def _apply_position_mode_params(
        self,
        params: Dict[str, Any],
        *,
        is_contract: bool,
        reduce_only: bool,
        position_side: Optional[str],
        side: Optional[Any] = None,
        operation: str = "create_order",
    ) -> None:
        if not is_contract:
            return
        if self._hedge_mode:
            # Binance 双向持仓（Hedge Mode）严禁同时传 reduceOnly（否则报 -1106）
            params.pop("reduceOnly", None)
            ps = str(position_side).strip().upper() if position_side is not None else ""
            if ps in ("LONG", "SHORT"):
                params["positionSide"] = ps
                return
            if ps not in ("", "BOTH"):
                raise GridOrderRejected(
                    self.id,
                    operation,
                    f"Hedge Mode 不支持的 position_side: {position_side!r}（仅支持 LONG/SHORT）",
                    payload={"position_side": position_side, "reduce_only": reduce_only},
                )
            # AUD-EX-P0-05: Hedge Mode 缺失或传入 BOTH 时，按 (side, reduce_only) 确定性推导 LONG/SHORT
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
                    f"Hedge Mode 缺少有效 positionSide 且无法从 side={side!r} 推导持仓方向",
                    payload={
                        "position_side": position_side,
                        "side": str(side) if side is not None else None,
                        "reduce_only": reduce_only,
                    },
                )
            if reduce_only:
                params["positionSide"] = "LONG" if norm_side is Side.SELL else "SHORT"
            else:
                params["positionSide"] = "LONG" if norm_side is Side.BUY else "SHORT"
            return
        # D4: 单向持仓（One-Way Mode）严禁透传 LONG/SHORT positionSide（否则 Binance 返回 -4061）
        params.pop("positionSide", None)
        if reduce_only:
            params["reduceOnly"] = True

    def _order_params(self, req: OrderRequest, *, post_only: bool) -> Dict[str, Any]:
        is_contract = self._is_contract_market(req.symbol)
        if is_contract and not self._margin_mode.is_margin:
            raise GridOrderRejected(
                self.id, "create_order",
                f"合约标的 {req.symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                payload={"margin_mode": str(self._margin_mode), "symbol": req.symbol},
            )
        params = self._margin_params(symbol=req.symbol)
        if post_only:
            if is_contract:
                params["timeInForce"] = "GTX"
            else:
                params["postOnly"] = True
        else:
            params["timeInForce"] = req.time_in_force or "GTC"
        cid = validate_client_id(req.client_id, exchange=self.id, operation="create_order")
        params["clientOrderId"] = cid
        params["newClientOrderId"] = cid
        # P0-09: 合约市场按单/双向持仓模式传递 positionSide 或 reduceOnly
        self._apply_position_mode_params(
            params,
            is_contract=is_contract,
            reduce_only=bool(req.reduce_only),
            position_side=req.position_side,
            side=req.side,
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
            _LOG.debug("binance._resolve_market_reference_price(%s) 获取行情失败（跳过预检）: %s", symbol, exc)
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
        # P0-06: reduce_only=True 放行本地 < min_amount 拦截以允许清理残余粉尘仓位（qty <= 0 仍由 quantize_order 拦截）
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
                self.id, "create_order", f"下单响应不是对象: {type(payload).__name__}"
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
        """构造 Post-Only 回退普通限价单请求，派生不重复的新 ``client_id``（AUD-EX-P1-05）。"""
        new_cid = derive_fallback_client_id(req.client_id)
        return replace(req, post_only=False, client_id=new_cid)

    async def create_order(self, req: OrderRequest) -> OrderResult:
        if not isinstance(req, OrderRequest):  # pragma: no cover - 防御性
            raise TypeError(f"create_order 需要 OrderRequest，收到 {type(req).__name__}")
        try:
            return await self._place(req, post_only=bool(req.post_only))
        except GridOrderRejected as exc:
            if not (req.post_only and is_post_only_rejection(exc)):
                raise
            effective_fallback = req.fallback if req.fallback in ("limit", "none") else self._fallback
            if effective_fallback == "none":
                raise
            return await self._place(self._fallback_request(req), post_only=False)

    def _resolve_working_type(
        self,
        working_type: Optional[str],
        *,
        operation: str,
    ) -> str:
        """P0-06: Binance 合约条件单默认使用 MARK_PRICE 防插针，支持显式覆写 CONTRACT_PRICE。"""
        if working_type is None:
            return "MARK_PRICE"
        wt = str(working_type).strip().upper()
        if wt not in ("MARK_PRICE", "CONTRACT_PRICE"):
            raise GridOrderRejected(
                self.id,
                operation,
                f"不支持的 working_type: {working_type!r}（仅支持 MARK_PRICE / CONTRACT_PRICE）",
                payload={"working_type": working_type},
            )
        return wt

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
        working_type: Optional[str] = None,
        close_position: bool = False,
    ) -> OrderResult:
        """提交 Binance 原生 Stop-Market 条件止损单（仅合约支持 ``STOP_MARKET``，现货抛 ``GridNotSupported``，P0-05/P0-06/P0-09）。"""
        is_contract = self._is_contract_market(symbol)
        if not is_contract:
            raise GridNotSupported(
                self.id,
                "create_stop_market_order",
                f"Binance 现货/现货杠杆不支持 STOP_MARKET 条件单（symbol={symbol!r}），"
                "请改用 create_stop_limit_order（STOP_LOSS_LIMIT）",
                payload={"symbol": symbol},
            )
        cid = validate_client_id(client_id, exchange=self.id, operation="create_stop_market_order")
        precision = await self.market_precision(symbol)
        if close_position:
            q_stop = quantize_to_step(stop_price, precision.price_tick)
            q_qty = floor_to_step(qty, precision.amount_step) if (qty is not None and to_decimal(qty) > ZERO) else ZERO
        else:
            q_stop, q_qty = quantize_order(stop_price, qty, precision)
        if q_stop <= ZERO:
            raise GridOrderRejected(
                self.id,
                "create_stop_market_order",
                f"无效止损触发价: {q_stop}",
                payload={"stop_price": str(q_stop), "symbol": symbol},
            )
        min_amount = self.min_order_amount(symbol)
        if not reduce_only and not close_position and min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_stop_market_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        if not self._margin_mode.is_margin:
            raise GridOrderRejected(
                self.id,
                "create_stop_market_order",
                f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
            )
        params = self._margin_params(symbol=symbol)
        params["workingType"] = self._resolve_working_type(
            working_type, operation="create_stop_market_order"
        )
        await self._check_min_notional_precheck(
            operation="create_stop_market_order",
            symbol=symbol,
            side=side,
            qty=q_qty,
            precision=precision,
            reduce_only=bool(reduce_only),
            close_position=bool(close_position or params.get("closePosition")),
            price=q_stop,
        )
        params["stopPrice"] = format_decimal(q_stop)
        self._apply_position_mode_params(
            params,
            is_contract=is_contract,
            reduce_only=bool(reduce_only or close_position),
            position_side=position_side,
            side=side,
            operation="create_stop_market_order",
        )
        if close_position:
            # P0-06: Binance closePosition=True 与 reduceOnly 严格互斥
            params.pop("reduceOnly", None)
            params["closePosition"] = True
        params["clientOrderId"] = cid
        params["newClientOrderId"] = cid
        params["clientAlgoId"] = cid
        order_amount = None if close_position else format_decimal(q_qty)
        await self._acquire_limit(is_order=True, priority_reduce_only=bool(reduce_only or close_position))
        try:
            payload = await self._ex.create_order(
                symbol, "STOP_MARKET", str(side), order_amount, None, params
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
        working_type: Optional[str] = None,
        close_position: bool = False,
    ) -> OrderResult:
        """提交 Binance 原生 Stop-Limit 条件止损限价单（合约 ``STOP`` / 现货 ``STOP_LOSS_LIMIT``）。"""
        cid = validate_client_id(client_id, exchange=self.id, operation="create_stop_limit_order")
        precision = await self.market_precision(symbol)
        if close_position:
            q_price = quantize_to_step(price, precision.price_tick)
            q_stop = quantize_to_step(stop_price, precision.price_tick)
            q_qty = floor_to_step(qty, precision.amount_step) if (qty is not None and to_decimal(qty) > ZERO) else ZERO
        else:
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
        if not reduce_only and not close_position and min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_stop_limit_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        is_contract = self._is_contract_market(symbol)
        if is_contract and not self._margin_mode.is_margin:
            raise GridOrderRejected(
                self.id,
                "create_stop_limit_order",
                f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
            )
        if not is_contract and margin and not self._margin_mode.is_margin:
            raise GridOrderRejected(
                self.id,
                "create_stop_limit_order",
                "请求要求杠杆下单（margin=True），但适配器配置的是 spot 模式",
                payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
            )
        params = self._margin_params(symbol=symbol)
        if is_contract:
            params["workingType"] = self._resolve_working_type(
                working_type, operation="create_stop_limit_order"
            )
        await self._check_min_notional_precheck(
            operation="create_stop_limit_order",
            symbol=symbol,
            side=side,
            qty=q_qty,
            precision=precision,
            reduce_only=bool(reduce_only),
            close_position=bool(close_position or params.get("closePosition")),
            price=q_price,
        )
        params["stopPrice"] = format_decimal(q_stop)
        params["timeInForce"] = "GTC"
        # P0-09: 合约市场按单/双向持仓模式传递 positionSide 或 reduceOnly
        self._apply_position_mode_params(
            params,
            is_contract=is_contract,
            reduce_only=bool(reduce_only or close_position),
            position_side=position_side,
            side=side,
            operation="create_stop_limit_order",
        )
        if is_contract and close_position:
            # P0-06: Binance closePosition=True 与 reduceOnly 严格互斥
            params.pop("reduceOnly", None)
            params["closePosition"] = True
        params["clientOrderId"] = cid
        params["newClientOrderId"] = cid
        if is_contract:
            params["clientAlgoId"] = cid
        ccxt_type = "STOP" if is_contract else "STOP_LOSS_LIMIT"
        order_amount = None if (is_contract and close_position) else format_decimal(q_qty)
        await self._acquire_limit(is_order=True, priority_reduce_only=bool(reduce_only or close_position))
        try:
            payload = await self._ex.create_order(
                symbol,
                ccxt_type,
                str(side),
                order_amount,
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

    async def create_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
        reference_price: Optional[Decimal] = None,
    ) -> OrderResult:
        """提交市价单（用于紧急平仓）；仅合约市场传递 ``reduceOnly``（P0-05/P0-06/P0-09）。"""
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
        if is_contract and not self._margin_mode.is_margin:
            raise GridOrderRejected(
                self.id,
                "create_market_order",
                f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
            )
        params = self._margin_params(symbol=symbol)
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
            reduce_only=bool(reduce_only),
            position_side=position_side,
            side=side,
            operation="create_market_order",
        )
        params["clientOrderId"] = cid
        params["newClientOrderId"] = cid
        used_close_position_fallback = False
        await self._acquire_limit(is_order=True, priority_reduce_only=bool(reduce_only))
        try:
            payload = await self._ex.create_order(
                symbol, "market", str(side), format_decimal(q_qty), None, params
            )
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("create_market_order", exc)
            err_lower = str(translated).lower()
            is_dust_err = any(
                marker in err_lower
                for marker in (
                    "-4164",
                    "min_notional",
                    "min notional",
                    "lot_size",
                    "notional must be no smaller",
                    "less than the minimum",
                )
            )
            if (
                reduce_only
                and is_contract
                and isinstance(translated, GridOrderRejected)
                and (is_dust_reduce_only or is_dust_err)
            ):
                _LOG.warning(
                    "binance.create_market_order(%s) 粉尘平仓 qty=%s 被拒，改走 closePosition=True 兜底: %s",
                    symbol,
                    q_qty,
                    translated,
                )
                cp_params = dict(params)
                cp_params.pop("reduceOnly", None)
                cp_params.pop("quantity", None)
                cp_params["closePosition"] = True
                cp_cid = derive_fallback_client_id(cid, suffix="cp") or cid
                cp_params["clientOrderId"] = cp_cid
                cp_params["newClientOrderId"] = cp_cid
                await self._acquire_limit(is_order=True, priority_reduce_only=True)
                try:
                    payload = await self._ex.create_order(
                        symbol, "market", str(side), None, None, cp_params
                    )
                except Exception as cp_exc:  # noqa: BLE001
                    raise self._fail("create_market_order", cp_exc) from cp_exc
                finally:
                    self._report_rate_headers()
                used_close_position_fallback = True
            else:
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
        if used_close_position_fallback:
            raw_copy = dict(result.raw) if isinstance(result.raw, Mapping) else {}
            raw_copy["closePosition"] = True
            raw_copy["close_position"] = True
            raw_copy["close_position_fallback"] = True
            result.raw = raw_copy
        return self._cache_order(result)

    async def _fetch_order_quiet(
        self,
        order_id: str,
        symbol: str,
        *,
        retry_algo_delay: Optional[float] = None,
    ) -> Optional[OrderResult]:
        try:
            return await self.fetch_order(
                order_id,
                symbol,
                retry_algo_delay=retry_algo_delay,
            )
        except GridOrderNotFoundError:
            return None

    async def cancel_order(
        self,
        order_id: str,
        symbol: str,
        *,
        retry_algo_delay: Optional[float] = None,
    ) -> OrderResult:
        """撤单（P0-05 / P1-04）。

        * 正常返回时直接解析交易所最新快照，保留真实 ``status``（如 ``CLOSED``）
          与 ``filled``/``avg_price``，绝不用旧缓存覆盖或把 ``CLOSED`` 强改回 ``CANCELED``；
        * 遇 ``OrderNotFound`` 时先调用 ``fetch_order`` 核实终态再决定返回。
        """
        self._require_markets("cancel_order")
        is_contract = self._is_contract_market(symbol)
        params = self._margin_params(symbol=symbol)
        not_found = False
        payload: Any = None
        await self._acquire_limit(priority_reduce_only=True)
        try:
            payload = await self._ex.cancel_order(order_id, symbol, params)
        except Exception as exc:  # noqa: BLE001
            self._report_rate_headers()
            translated = self._fail("cancel_order", exc)
            if self._is_order_not_found(exc, translated):
                if is_contract:
                    await self._acquire_limit(priority_reduce_only=True)
                    try:
                        payload = await self._ex.cancel_order(
                            order_id, symbol, {**params, "trigger": True}
                        )
                    except Exception as trigger_exc:  # noqa: BLE001
                        trigger_translated = self._fail("cancel_order", trigger_exc)
                        if self._is_order_not_found(trigger_exc, trigger_translated):
                            not_found = True
                        else:
                            raise trigger_translated from trigger_exc
                    finally:
                        self._report_rate_headers()
                else:
                    not_found = True
            else:
                raise translated from exc
        else:
            self._report_rate_headers()

        cached = self._order_cache.get(str(order_id))
        if not_found:
            # P0-05 / AUD-EX-P0-02: 撤单遇 OrderNotFound 时，必须先查 fetch_order 核实真实终态；
            # 反查无结果且本地无终态快照时严禁伪造 CANCELED(filled=0)，上抛 GridOrderNotFoundError 由调用方按持仓对账。
            cancel_delay = (
                min(self.retry_algo_delay, self._cancel_retry_algo_delay)
                if retry_algo_delay is None
                else max(0.0, float(retry_algo_delay))
            )
            snapshot = await self._fetch_order_quiet(
                order_id, symbol, retry_algo_delay=cancel_delay
            )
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

        if not isinstance(payload, Mapping):
            raise GridExchangeError(self.id, "cancel_order", "撤单响应不是对象")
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
        if candidate is not None and candidate.status is not OrderStatus.UNKNOWN:
            # 保留交易所返回的真实终态（例如 CLOSED / CANCELED）与真实 filled；
            # 若撤单响应状态为 UNKNOWN，绝不伪造 CANCELED，回落到 _fetch_order_quiet 核实终态（AUD-EX-P0-02）。
            return self._cache_order(candidate)
        cancel_delay = (
            min(self.retry_algo_delay, self._cancel_retry_algo_delay)
            if retry_algo_delay is None
            else max(0.0, float(retry_algo_delay))
        )
        snapshot = await self._fetch_order_quiet(
            order_id, symbol, retry_algo_delay=cancel_delay
        )
        if snapshot is not None:
            return self._cache_order(snapshot)
        if cached is not None and cached.is_terminal:
            return cached
        raise GridOrderNotFoundError(
            self.id,
            "cancel_order",
            f"撤单响应未确认终态且反查未找到订单 {order_id}，无法确认终态，请按持仓对账",
            payload={"order_id": str(order_id), "symbol": symbol, "reason": "order_not_found"},
        )

    @staticmethod
    def _cancelled_from(order: OrderResult) -> OrderResult:
        return OrderResult(
            id=order.id,
            client_id=order.client_id,
            status=OrderStatus.CANCELED,
            side=order.side,
            price=order.price,
            amount=order.amount,
            filled=order.filled,
            remaining=max(order.remaining, ZERO),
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
        """交易所已无此单、本地也无快照时的最小返回。"""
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
        text = f"{translated.payload.get('detail', '')} {translated.message}".lower()
        return (
            "-2011" in text
            or "-2013" in text
            or "does not exist" in text
            or "unknown order" in text
            or "order not found" in text
        )

    async def fetch_order(
        self,
        order_id: str,
        symbol: str,
        *,
        retry_algo_delay: Optional[float] = None,
        _visited: frozenset[str] = frozenset(),
    ) -> OrderResult:
        self._require_markets("fetch_order")
        is_contract = self._is_contract_market(symbol)
        params = self._margin_params(symbol=symbol)
        effective_delay = (
            self.retry_algo_delay
            if retry_algo_delay is None
            else max(0.0, float(retry_algo_delay))
        )
        await self._acquire_limit()
        try:
            payload = await self._ex.fetch_order(order_id, symbol, params)
        except Exception as exc:  # noqa: BLE001
            self._report_rate_headers()
            translated = self._fail("fetch_order", exc)
            if is_contract and self._is_order_not_found(exc, translated):
                await self._acquire_limit()
                try:
                    payload = await self._ex.fetch_order(
                        order_id, symbol, {**params, "trigger": True}
                    )
                except Exception as trigger_exc:  # noqa: BLE001
                    self._report_rate_headers()
                    trigger_translated = self._fail("fetch_order", trigger_exc)
                    if self._is_order_not_found(trigger_exc, trigger_translated):
                        if effective_delay > 0:
                            await asyncio.sleep(effective_delay)
                        await self._acquire_limit()
                        try:
                            payload = await self._ex.fetch_order(
                                order_id, symbol, {**params, "trigger": True}
                            )
                        except Exception as retry_exc:  # noqa: BLE001
                            raise self._fail("fetch_order", retry_exc) from retry_exc
                        finally:
                            self._report_rate_headers()
                    else:
                        raise trigger_translated from trigger_exc
                else:
                    self._report_rate_headers()
            else:
                raise translated from exc
        else:
            self._report_rate_headers()
        if not isinstance(payload, Mapping):
            raise GridExchangeError(self.id, "fetch_order", "订单查询响应不是对象")
        result = self._cache_order(
            self._order_from_payload(payload, operation="fetch_order",
                                     fallback_symbol=symbol)
        )
        return await self._maybe_penetrate_algo_order(
            result,
            symbol,
            retry_algo_delay=effective_delay,
            _visited=_visited,
        )

    async def _maybe_penetrate_algo_order(
        self,
        result: OrderResult,
        symbol: str,
        *,
        retry_algo_delay: Optional[float] = None,
        _visited: frozenset[str] = frozenset(),
    ) -> OrderResult:
        """AUD-EX-P0-06: Binance Algo 条件单触发后自动穿透查询真实子单（actualOrderId）。"""
        if result.filled > ZERO:
            return result
        raw = result.raw if isinstance(result.raw, Mapping) else {}
        info = raw.get("info") if isinstance(raw.get("info"), Mapping) else {}
        algo_status = str(
            first_present(info, "algoStatus")
            or first_present(raw, "algoStatus")
            or ""
        ).strip().upper()
        if algo_status not in ("TRIGGERED", "FINISHED"):
            return result
        actual_order_id = (
            first_present(info, "actualOrderId")
            or first_present(raw, "actualOrderId")
        )
        if actual_order_id is None:
            return result
        child_id = str(actual_order_id).strip()
        parent_id = str(result.id or "").strip()
        if not child_id or child_id == "0" or child_id == parent_id:
            return result
        if child_id in _visited:
            return result
        next_visited = _visited | ({parent_id, child_id} if parent_id else {child_id})
        try:
            child = await self.fetch_order(
                child_id,
                symbol,
                retry_algo_delay=retry_algo_delay,
                _visited=next_visited,
            )
        except GridOrderNotFoundError:
            _LOG.warning(
                "binance.fetch_order(%s): Algo 条件单(%s)已触发但子单 actualOrderId=%s 暂未查到，保留原结果",
                result.id,
                algo_status,
                child_id,
            )
            return result
        child_raw = dict(child.raw) if isinstance(child.raw, Mapping) else {}
        child_raw.setdefault("parent_algo_id", result.id)
        child_raw.setdefault("algoStatus", algo_status)
        if raw.get("closePosition") is True or raw.get("close_position") is True:
            child_raw["closePosition"] = True
            child_raw["close_position"] = True
        child.raw = child_raw
        return self._cache_order(child)

    async def fetch_order_by_client_id(
        self,
        client_id: str,
        symbol: str,
    ) -> Optional[OrderResult]:
        """按 ``origClientOrderId`` 反查订单（P0-06）；不存在返回 ``None``。"""
        self._require_markets("fetch_order_by_client_id")
        cid = str(client_id or "").strip()
        if not cid:
            return None
        is_contract = self._is_contract_market(symbol)
        params = {
            **self._margin_params(symbol=symbol),
            "origClientOrderId": cid,
            "clientOrderId": cid,
        }
        await self._acquire_limit()
        try:
            payload = await self._ex.fetch_order(None, symbol, params)
        except Exception as exc:  # noqa: BLE001
            self._report_rate_headers()
            translated = self._fail("fetch_order_by_client_id", exc)
            if self._is_order_not_found(exc, translated):
                if is_contract:
                    await self._acquire_limit()
                    try:
                        payload = await self._ex.fetch_order(
                            None, symbol, {**params, "trigger": True, "clientAlgoId": cid}
                        )
                    except Exception as trigger_exc:  # noqa: BLE001
                        trigger_translated = self._fail("fetch_order_by_client_id", trigger_exc)
                        if self._is_order_not_found(trigger_exc, trigger_translated):
                            return None
                        raise trigger_translated from trigger_exc
                    finally:
                        self._report_rate_headers()
                else:
                    return None
            else:
                raise translated from exc
        else:
            self._report_rate_headers()
        if not isinstance(payload, Mapping):
            raise GridExchangeError(self.id, "fetch_order_by_client_id", "订单查询响应不是对象")
        result = self._cache_order(
            self._order_from_payload(payload, operation="fetch_order_by_client_id",
                                     fallback_symbol=symbol)
        )
        return await self._maybe_penetrate_algo_order(result, symbol)

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        self._require_markets("fetch_open_orders")
        is_contract = self._is_contract_market(symbol)
        params = self._margin_params(symbol=symbol)
        await self._acquire_limit()
        try:
            payload = await self._call_read_with_time_sync(
                "fetch_open_orders", lambda: self._ex.fetch_open_orders(symbol, None, None, params)
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_open_orders", exc) from exc
        finally:
            self._report_rate_headers()
        entries: List[Any] = list(payload) if isinstance(payload, (list, tuple)) else []
        if payload is not None and not isinstance(payload, (list, tuple)):
            raise GridExchangeError(self.id, "fetch_open_orders", "挂单列表响应不是数组")
        if is_contract:
            # P0-09: 查合约 Algo 条件单失败绝不静默 pass，记错误日志并上抛 GridExchangeError
            await self._acquire_limit()
            try:
                algo_payload = await self._ex.fetch_open_orders(
                    symbol, None, None, {**params, "trigger": True}
                )
            except Exception as exc:  # noqa: BLE001
                _LOG.error("binance.fetch_open_orders 查询合约 Algo 条件单失败: %s", exc)
                raise self._fail("fetch_open_orders", exc) from exc
            finally:
                self._report_rate_headers()
            if isinstance(algo_payload, (list, tuple)):
                entries.extend(algo_payload)
        results: List[OrderResult] = []
        seen_ids: set[str] = set()
        seen_client_ids: set[str] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            parsed = self._order_from_payload(
                entry,
                operation="fetch_open_orders",
                fallback_symbol=symbol,
            )
            info = entry.get("info") if isinstance(entry.get("info"), Mapping) else {}
            raw_actual_id = (
                first_present(info, "actualOrderId")
                or first_present(entry, "actualOrderId")
            )
            actual_id = str(raw_actual_id).strip() if raw_actual_id is not None else ""
            if actual_id == "0":
                actual_id = ""
            cid = parsed.client_id
            if not cid and info:
                raw_cid = first_present(
                    info, "clientAlgoId", "algoClOrdId", "clientOrderId", "origClientOrderId"
                )
                if raw_cid is not None:
                    cid = str(raw_cid).strip() or None

            # AUD-EX-P2-02: 普通挂单与 Algo 条件单按 (order_id, actualOrderId, client_order_id) 母子单去重
            if parsed.id and parsed.id in seen_ids:
                continue
            if actual_id and actual_id in seen_ids:
                continue
            if cid and cid in seen_client_ids:
                continue

            if parsed.id:
                seen_ids.add(parsed.id)
            if actual_id:
                seen_ids.add(actual_id)
            if cid:
                seen_client_ids.add(cid)
            results.append(self._cache_order(parsed))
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
        params = self._margin_params(symbol=symbol)
        cur_since = coerce_int_ts(since)
        page_limit = int(limit) if limit is not None and int(limit) > 0 else None
        effective_page_size = page_limit if page_limit is not None else 500
        pages_cap = max(1, int(max_pages))
        fills: List[Fill] = []
        seen_ids: set[str] = set()

        for _ in range(pages_cap):
            await self._acquire_limit(weight=5)
            try:
                payload = await self._call_read_with_time_sync(
                    "fetch_my_trades",
                    lambda cs=cur_since: self._ex.fetch_my_trades(
                        symbol, since=cs, limit=page_limit, params=params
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

    # -- 借贷 -------------------------------------------------------------- #

    async def _borrow_or_repay(self, operation: str, currency: str,
                               amount: Decimal, symbol: Optional[str],
                               isolated_call: Callable[[str, str, float], Any],
                               cross_call: Callable[[str, float], Any]) -> None:
        if self._is_contract_market(symbol):
            raise GridNotSupported(
                self.id, operation,
                "永续/交割合约不需要借贷（直接以保证金开仓）",
            )
        if self._margin_mode is MarginMode.SPOT:
            raise GridNotSupported(
                self.id, operation,
                "现货模式没有借贷能力；请在配置里把 market.margin_mode 设为 "
                "isolated 或 cross",
            )
        dec_amount = to_decimal(amount)
        if dec_amount is None or dec_amount <= ZERO:
            return
        ccy = str(currency or "").strip().upper()
        if not ccy:
            raise GridExchangeError(self.id, operation, "借贷币种不能为空")
        try:
            if self._margin_mode is MarginMode.ISOLATED:
                target = symbol or self._symbol
                if not target:
                    raise GridExchangeError(
                        self.id, operation,
                        "逐仓借贷必须提供 symbol（ccxt 的 borrow_isolated_margin "
                        "签名要求它，且配置里没有默认标的）",
                    )
                await self._acquire_limit()
                try:
                    await isolated_call(target, ccy, format_decimal(dec_amount))
                finally:
                    self._report_rate_headers()
            else:
                await self._acquire_limit()
                try:
                    await cross_call(ccy, format_decimal(dec_amount))
                finally:
                    self._report_rate_headers()
        except GridExchangeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self._fail(operation, exc) from exc

    async def margin_borrow(self, currency: str, amount: Decimal,
                            symbol: Optional[str] = None) -> None:
        if self._is_contract_market(symbol):
            raise GridNotSupported(
                self.id, "margin_borrow",
                "永续/交割合约不需要借贷（直接以保证金开仓）",
            )
        await self._borrow_or_repay(
            "margin_borrow", currency, amount, symbol,
            self._ex.borrow_isolated_margin,
            self._ex.borrow_cross_margin,
        )

    async def margin_repay(self, currency: str, amount: Decimal,
                           symbol: Optional[str] = None) -> None:
        if self._is_contract_market(symbol):
            raise GridNotSupported(
                self.id, "margin_repay",
                "永续/交割合约不需要借贷（直接以保证金开仓）",
            )
        await self._borrow_or_repay(
            "margin_repay", currency, amount, symbol,
            self._ex.repay_isolated_margin,
            self._ex.repay_cross_margin,
        )

    async def fetch_margin_info(self, symbol: str) -> MarginInfo:
        self._require_markets("fetch_margin_info")
        base, quote = split_symbol(symbol)
        if self._is_contract_market(symbol):
            return await self._fetch_contract_margin_info(symbol)
        if self._margin_mode is MarginMode.SPOT:
            params: Dict[str, Any] = {"type": "spot"}
        elif self._margin_mode is MarginMode.ISOLATED:
            params = {"type": "margin", "marginMode": "isolated",
                      "symbols": [symbol]}
        else:
            params = {"type": "margin"}
        await self._acquire_limit()
        try:
            raw = await self._ex.fetch_balance(params)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_margin_info", exc) from exc
        finally:
            self._report_rate_headers()
        info = raw.get("info") if isinstance(raw, Mapping) else None

        margin_ratio: Optional[Decimal] = None
        liquidation: Optional[Decimal] = None
        equity: Optional[Decimal] = None
        debt_base: Optional[Decimal] = None
        debt_quote: Optional[Decimal] = None

        if isinstance(info, Mapping):
            if "assets" in info:
                entry = self._isolated_asset(info, symbol)
                if entry is not None:
                    margin_ratio = self._ratio_to_pct(entry.get("marginLevel"))
                    liquidation = decimal_str(first_present(entry, "liquidatePrice",
                                                            "liqPrice"))
                    debt_base = self._iso_debt(entry, "baseAsset", base)
                    debt_quote = self._iso_debt(entry, "quoteAsset", quote)
                    equity = self._isolated_equity(entry.get("baseAsset"),
                                                   entry.get("quoteAsset"))
            else:
                margin_ratio = self._ratio_to_pct(first_present(info, "marginLevel"))
                liquidation = decimal_str(first_present(info, "liquidatePrice", "liqPrice"))

        if isinstance(raw, Mapping):
            if debt_base is None:
                debt_base = self._balance_debt(raw, base)
            if debt_quote is None:
                debt_quote = self._balance_debt(raw, quote)

        return MarginInfo(
            symbol=symbol,
            margin_mode=self._margin_mode,
            margin_ratio=margin_ratio,
            liquidation_price=liquidation,
            equity=equity,
            debt_base=debt_base,
            debt_quote=debt_quote,
            raw=dict(info) if isinstance(info, Mapping) else {},
        )

    @staticmethod
    def _ratio_to_pct(value: Any) -> Optional[Decimal]:
        ratio = decimal_str(value)
        if ratio is None:
            return None
        return ratio * Decimal("100")

    @staticmethod
    def _isolated_asset(info: Mapping[str, Any], symbol: str) -> Optional[Mapping[str, Any]]:
        assets = info.get("assets")
        if not isinstance(assets, list):
            return None
        base, quote = split_symbol(symbol)
        want = f"{base}{quote}".upper()
        entries = [e for e in assets if isinstance(e, Mapping)]
        for entry in entries:
            raw_symbol = str(entry.get("symbol") or "").replace("_", "").upper()
            if raw_symbol and raw_symbol == want:
                return entry
        return entries[0] if len(entries) == 1 else None

    @staticmethod
    def _iso_debt(entry: Mapping[str, Any], key: str, currency: str) -> Optional[Decimal]:
        side = entry.get(key)
        if not isinstance(side, Mapping):
            return None
        raw_ccy = str(side.get("asset") or "").upper()
        if currency and raw_ccy and raw_ccy != currency.upper():
            return None
        borrowed = decimal_str(side.get("borrowed")) or ZERO
        interest = decimal_str(side.get("interest")) or ZERO
        return borrowed + interest

    @staticmethod
    def _isolated_equity(base_entry: Any, quote_entry: Any) -> Optional[Decimal]:
        if not isinstance(quote_entry, Mapping):
            return None
        quote_net = decimal_str(quote_entry.get("netAsset"))
        if quote_net is None:
            return None
        base_net: Optional[Decimal] = None
        if isinstance(base_entry, Mapping):
            base_net = decimal_str(base_entry.get("netAsset"))
        if base_net is None or base_net == ZERO:
            return quote_net
        return None

    @staticmethod
    def _balance_debt(raw: Mapping[str, Any], currency: str) -> Optional[Decimal]:
        if not currency:
            return None
        needle = currency.upper()
        for code, account in raw.items():
            if not isinstance(account, Mapping):
                continue
            if str(code).upper() != needle:
                continue
            value = to_decimal(account.get("debt"))
            return value if value is not None else ZERO
        return None

    async def fetch_borrow_interest(self, symbol: str) -> List[InterestRecord]:
        self._require_markets("fetch_borrow_interest")
        if self._is_contract_market(symbol):
            return []
        base, quote = split_symbol(symbol)
        params: Dict[str, Any] = {}
        if self._margin_mode is MarginMode.ISOLATED:
            params["marginMode"] = "isolated"
        fetch_symbol = symbol if self._margin_mode is MarginMode.ISOLATED else None
        records: List[InterestRecord] = []
        seen = set()
        for ccy in (base, quote):
            if not ccy:
                continue
            await self._acquire_limit()
            try:
                payload = await self._ex.fetch_borrow_interest(
                    ccy, fetch_symbol, None, None, dict(params)
                )
            except Exception as exc:  # noqa: BLE001
                raise self._fail("fetch_borrow_interest", exc) from exc
            finally:
                self._report_rate_headers()
            for entry in payload or []:
                if not isinstance(entry, Mapping):
                    continue
                amount = decimal_str(first_present(entry, "interest"))
                if amount is None:
                    continue
                currency = str(first_present(entry, "currency") or ccy).upper()
                rate = decimal_str(first_present(entry, "interestRate"))
                ts = coerce_int_ts(first_present(entry, "timestamp"))
                key = (currency, ts, str(amount))
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    InterestRecord(
                        currency=currency,
                        amount=amount,
                        rate=rate,
                        timestamp=ts,
                        raw=dict(entry.get("info") or entry),
                    )
                )
        return records

    # -- 保证金准备（P0-02）------------------------------------------------- #

    async def _fetch_position_mode(self, symbol: str) -> Optional[bool]:
        """读取账户当前 ``dualSidePosition``（``True``=双向持仓，``False``=单向持仓，``None``=未提供）。"""
        fetch_pm = getattr(self._ex, "fetch_position_mode", None)
        if callable(fetch_pm):
            await self._acquire_limit()
            try:
                resp = await fetch_pm(symbol)
            except Exception as exc:  # noqa: BLE001
                raise self._fail("prepare_margin", exc) from exc
            finally:
                self._report_rate_headers()
            if isinstance(resp, Mapping):
                if "hedged" in resp and resp["hedged"] is not None:
                    return bool(resp["hedged"])
                info = resp.get("info")
                if isinstance(info, Mapping) and "dualSidePosition" in info:
                    val = info["dualSidePosition"]
                    return val if isinstance(val, bool) else str(val).strip().lower() == "true"
        raw_method_name = (
            "dapiPrivateGetPositionSideDual"
            if self._is_inverse_market(symbol)
            else "fapiPrivateGetPositionSideDual"
        )
        raw_getter = getattr(self._ex, raw_method_name, None)
        if callable(raw_getter):
            await self._acquire_limit()
            try:
                resp = await raw_getter({})
            except Exception as exc:  # noqa: BLE001
                raise self._fail("prepare_margin", exc) from exc
            finally:
                self._report_rate_headers()
            if isinstance(resp, Mapping) and "dualSidePosition" in resp:
                val = resp["dualSidePosition"]
                return val if isinstance(val, bool) else str(val).strip().lower() == "true"
        return None

    async def _fetch_position_risk_margin_leverage(
        self, symbol: str
    ) -> Tuple[Optional[str], Optional[int]]:
        """读取标的当前保证金模式与杠杆 ``(margin_type, leverage)``（AUD-EX-P1-01）。

        * 币本位（COIN-M / inverse）走 ``dapiPrivateGetPositionRisk``；
        * USDT 本位走 ``fapiPrivateV2GetPositionRisk`` / ``fapiPrivateGetPositionRisk``；
        * 归一化 ``"crossed"`` -> ``"cross"``；
        * 查询异常干净上抛，绝不静默吞错为 ``None`` 后盲目调用 ``set_margin_mode``。
        """
        is_inverse = self._is_inverse_market(symbol)
        if is_inverse:
            raw = getattr(self._ex, "dapiPrivateGetPositionRisk", None) or getattr(
                self._ex, "dapiPrivateV2GetPositionRisk", None
            )
        else:
            # V2 端点显式优先：ccxt 4.5.x 的 fapiPrivateGetPositionRisk 可能映射到别的
            # 版本前缀，实测会返回 404 页面。
            raw = getattr(self._ex, "fapiPrivateV2GetPositionRisk", None) or getattr(
                self._ex, "fapiPrivateGetPositionRisk", None
            )
        if not callable(raw):
            return None, None
        try:
            market = self._ex.market(symbol)
            native = market.get("id") or symbol
        except Exception:  # noqa: BLE001
            native = symbol
        if is_inverse:
            pair = str(native).split("_", 1)[0]
            if "/" in pair:
                base_ccy, quote_ccy = split_symbol(symbol)
                pair = f"{base_ccy}{quote_ccy}".upper()
            req_params: Dict[str, Any] = {"pair": pair}
        else:
            req_params = {"symbol": native}
        await self._acquire_limit()
        try:
            rows = await raw(req_params)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("prepare_margin", exc) from exc
        finally:
            self._report_rate_headers()
        matched_row: Optional[Mapping[str, Any]] = None
        fallback_row: Optional[Mapping[str, Any]] = None
        native_upper = str(native).strip().upper()
        for row in rows or []:
            if not isinstance(row, Mapping):
                continue
            if fallback_row is None:
                fallback_row = row
            row_sym = str(row.get("symbol") or "").strip().upper()
            if row_sym and row_sym == native_upper:
                matched_row = row
                break
        target_row = matched_row or fallback_row
        if target_row is None:
            return None, None
        margin_type: Optional[str] = None
        mt = target_row.get("marginType")
        if mt:
            norm_mt = str(mt).strip().lower()
            margin_type = "cross" if norm_mt == "crossed" else norm_mt
        current_leverage: Optional[int] = None
        lev_dec = decimal_str(target_row.get("leverage"))
        if lev_dec is not None and lev_dec > ZERO:
            current_leverage = int(lev_dec)
        return margin_type, current_leverage

    async def _fetch_margin_type(self, symbol: str) -> Optional[str]:
        """读取标的当前保证金模式（``cross`` / ``isolated``），已归一化 ``crossed`` -> ``cross``。"""
        margin_type, _ = await self._fetch_position_risk_margin_leverage(symbol)
        return margin_type

    async def _ensure_net_position_mode(self, symbol: str) -> None:
        """校验（或在显式授权下切换）Binance 合约账户持仓模式与 ``self._hedge_mode`` 一致。"""
        self._require_markets("prepare_margin")
        target_hedged = bool(self._hedge_mode)
        hedged = await self._fetch_position_mode(symbol)
        if hedged is target_hedged:
            return
        if hedged is None and not self._allow_position_mode_switch:
            # 底层未提供持仓模式查询接口（如轻量 mock），绝不盲目强切账户级设置
            return
        if not self._allow_position_mode_switch:
            if target_hedged:
                msg = (
                    "账户持仓模式为单向持仓（dualSidePosition=False），但配置要求双向持仓（hedge_mode=True）；"
                    "请在 Binance 手动切换为双向持仓，或显式配置 allow_position_mode_switch=True"
                )
            else:
                msg = (
                    "账户持仓模式为双向持仓（dualSidePosition=True），执行层要求单向持仓；"
                    "请在 Binance 手动切换，或显式配置 allow_position_mode_switch=True"
                )
            raise GridExchangeError(
                self.id,
                "prepare_margin",
                msg,
                payload={
                    "dual_side_position": bool(hedged),
                    "expected_hedge_mode": target_hedged,
                    "symbol": symbol,
                },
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

    async def prepare_margin(self, symbol: str, mode: MarginMode,
                             leverage: int) -> None:
        resolved = MarginMode.from_value(mode)
        if self._is_contract_market(symbol):
            if resolved is MarginMode.SPOT:
                raise GridNotSupported(
                    self.id, "prepare_margin",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                )
            self._require_markets("prepare_margin")
            await self._ensure_net_position_mode(symbol)
            calls = []
            current_margin, current_leverage = await self._fetch_position_risk_margin_leverage(symbol)
            if current_margin != str(resolved).strip().lower():
                # 只在确实需要时改保证金模式。Binance 在「已有挂单」时对
                # set_margin_mode 返回 -4067（position side cannot be changed），
                # 即使目标模式与当前一致也会被拒 —— 先读后写消除这条噪声与漏扫。
                calls.append(lambda: self._ex.set_margin_mode(str(resolved), symbol))
            if current_leverage != int(leverage):
                calls.append(lambda: self._ex.set_leverage(int(leverage), symbol))
            for call in calls:
                await self._acquire_limit()
                try:
                    await call()
                except Exception as exc:  # noqa: BLE001
                    translated = self._fail("prepare_margin", exc)
                    if self._is_already_set(translated):
                        continue
                    raise translated from exc
                finally:
                    self._report_rate_headers()
            return
        if resolved is MarginMode.SPOT:
            return
        self._require_markets("prepare_margin")
        if self.sandbox:
            raise GridNotSupported(
                self.id, "prepare_margin",
                "Binance 测试网没有 sapi 杠杆端点：沙盒下逐仓/全仓的余额查询、"
                "下单、借/还币全部不可用。sandbox + margin_mode=%s 无法运行（请改用 margin_mode=spot 或正式网）。"
                % str(resolved.value),
                payload={"sandbox": True, "margin_mode": str(resolved.value),
                         "symbol": symbol},
            )

        warned_not_supported = 0
        for call, _label in (
            (lambda: self._ex.set_margin_mode(str(resolved), symbol), "set_margin_mode"),
            (lambda: self._ex.set_leverage(int(leverage), symbol,
                                          {"marginMode": str(resolved)}), "set_leverage"),
        ):
            await self._acquire_limit()
            try:
                await call()
            except Exception as exc:  # noqa: BLE001
                translated = self._fail("prepare_margin", exc)
                if self._is_already_set(translated):
                    continue
                if isinstance(translated, GridNotSupported):
                    warned_not_supported += 1
                    continue
                raise translated from exc
            finally:
                self._report_rate_headers()

        if warned_not_supported:
            params = ({"type": "margin", "marginMode": "isolated"}
                      if resolved is MarginMode.ISOLATED else {"type": "margin"})
            await self._acquire_limit()
            try:
                await self._ex.fetch_balance(params)
            except Exception as exc:  # noqa: BLE001
                raise self._fail("prepare_margin", exc) from exc
            finally:
                self._report_rate_headers()

    @staticmethod
    def _is_already_set(exc: GridExchangeError) -> bool:
        text = f"{exc.message} {exc.payload.get('detail', '')}".lower()
        # 显式禁止吞掉 -4048（有持仓时不允许改保证金模式）
        if "-4048" in text or "if there exists position" in text:
            return False
        return any(hint in text for hint in _ALREADY_SET_HINTS)

    # -- 合约扩展（永续 / 交割）-------------------------------------------- #

    async def _fetch_contract_margin_info(self, symbol: str) -> MarginInfo:
        contract_type = self._contract_type(symbol)
        await self._acquire_limit()
        try:
            raw = await self._ex.fetch_balance({"type": contract_type})
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_margin_info", exc) from exc
        finally:
            self._report_rate_headers()
        info = raw.get("info") if isinstance(raw, Mapping) else {}
        if not isinstance(info, Mapping):
            info = {}
        equity = decimal_str(first_present(info, "totalMarginBalance", "totalWalletBalance"))
        maint_margin = decimal_str(first_present(info, "totalMaintMargin"))
        if equity is None and isinstance(info.get("assets"), list):
            settle = symbol.split(":", 1)[1].split("-", 1)[0].strip().upper() if ":" in symbol else ""
            for asset_entry in info["assets"]:
                if not isinstance(asset_entry, Mapping):
                    continue
                if settle and str(asset_entry.get("asset") or "").strip().upper() != settle:
                    continue
                equity = decimal_str(first_present(asset_entry, "marginBalance", "walletBalance"))
                maint_margin = decimal_str(first_present(asset_entry, "maintMargin"))
                break
        margin_ratio: Optional[Decimal] = None
        if equity is not None and maint_margin is not None and maint_margin > ZERO:
            margin_ratio = (equity / maint_margin) * Decimal("100")

        liquidation: Optional[Decimal] = None
        positions: List[Position] = []
        positions_fetched = False
        degraded = False
        if hasattr(self._ex, "fetch_positions"):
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
                    "binance.fetch_margin_info(%s) 查询持仓失败，保持 margin_ratio=None (fail-closed): %s",
                    symbol,
                    exc,
                )
                degraded = True
        if (
            positions_fetched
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
            debt_base=ZERO,
            debt_quote=ZERO,
            raw=dict(info),
            degraded=degraded,
        )

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        """查询 Binance 合约持仓。"""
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
                contracts = decimal_str(first_present(info, "positionAmt")) or ZERO
            contract_size = decimal_str(first_present(entry, "contractSize")) or Decimal("1")
            raw_mode = first_present(entry, "marginMode") or first_present(info, "marginType")
            margin_mode: Optional[MarginMode] = None
            if raw_mode:
                normalized_mode = "cross" if str(raw_mode).strip().lower() == "crossed" else str(raw_mode)
                try:
                    margin_mode = MarginMode.from_value(normalized_mode)
                except ValueError:
                    margin_mode = None
            collateral = decimal_str(first_present(entry, "collateral"))
            pos_maint = decimal_str(first_present(entry, "maintenanceMargin"))
            if collateral is not None and pos_maint is not None and pos_maint > ZERO:
                margin_ratio = (collateral / pos_maint) * Decimal("100")
            else:
                raw_margin_ratio = decimal_str(first_present(entry, "marginRatio"))
                if raw_margin_ratio is not None and raw_margin_ratio > ZERO:
                    margin_ratio = (
                        Decimal("100") / raw_margin_ratio
                        if raw_margin_ratio <= Decimal("10")
                        else raw_margin_ratio
                    )
                else:
                    margin_ratio = None
            entry_price = decimal_str(first_present(entry, "entryPrice"))
            if entry_price is None:
                entry_price = decimal_str(first_present(info, "entryPrice"))
            mark_price = decimal_str(first_present(entry, "markPrice"))
            if mark_price is None:
                mark_price = decimal_str(first_present(info, "markPrice"))
            liq_px = decimal_str(first_present(entry, "liquidationPrice"))
            if liq_px is None:
                liq_px = decimal_str(first_present(info, "liquidationPrice"))
            unrealized_pnl = decimal_str(first_present(entry, "unrealizedPnl"))
            if unrealized_pnl is None:
                unrealized_pnl = decimal_str(first_present(info, "unRealizedProfit"))
            pos_leverage = decimal_str(first_present(entry, "leverage"))
            if pos_leverage is None:
                pos_leverage = decimal_str(first_present(info, "leverage"))
            raw_side = first_present(entry, "side")
            if raw_side is None:
                pos_side_info = first_present(info, "positionSide")
                if pos_side_info is not None:
                    ps_norm = str(pos_side_info).strip().lower()
                    if ps_norm in ("long", "short"):
                        raw_side = ps_norm
                    elif ps_norm == "both":
                        if contracts == ZERO:
                            raw_side = "net"
                        else:
                            raw_amt = decimal_str(first_present(info, "positionAmt"))
                            if raw_amt is not None and raw_amt < ZERO:
                                raw_side = "short"
                            elif raw_amt is not None and raw_amt > ZERO:
                                raw_side = "long"
                            else:
                                raw_side = "net"
                    else:
                        raw_side = ps_norm
            side_norm = str(raw_side or "net").strip().lower()
            if side_norm not in ("long", "short", "net"):
                side_norm = "net"
            positions.append(
                Position(
                    symbol=pos_symbol,
                    side=side_norm,
                    contracts=contracts,
                    contract_size=contract_size,
                    notional=decimal_str(first_present(entry, "notional")),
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
        """查询 Binance 永续合约资金费率。"""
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
            funding_rate = decimal_str(first_present(info, "lastFundingRate"))
        mark_price = decimal_str(first_present(data, "markPrice"))
        if mark_price is None:
            mark_price = decimal_str(first_present(info, "markPrice"))
        index_price = decimal_str(first_present(data, "indexPrice"))
        if index_price is None:
            index_price = decimal_str(first_present(info, "indexPrice"))
        return FundingRate(
            symbol=str(data.get("symbol") or symbol),
            funding_rate=funding_rate,
            next_funding_rate=decimal_str(first_present(data, "nextFundingRate")),
            funding_timestamp=coerce_int_ts(
                first_present(data, "fundingTimestamp") or first_present(info, "nextFundingTime")
            ),
            mark_price=mark_price,
            index_price=index_price,
            raw=dict(data),
        )

    async def fetch_funding_rate_history(
        self,
        symbol: str,
        *,
        limit: int = 30,
    ) -> List[FundingRate]:
        """查询 Binance 永续合约历史资金费率序列，不可用时回退单点查询。"""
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
        if not isinstance(rows, Sequence) or not rows:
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
                    mark_price=decimal_str(first_present(info, "markPrice")),
                    index_price=None,
                    raw=dict(item),
                )
            )
        return out or [await self.fetch_funding_rate(symbol)]

    def _normalize_funding_symbol(
        self,
        raw_symbol: Any,
        *,
        fallback_symbol: Optional[str] = None,
        asset: str = "",
    ) -> str:
        text = str(raw_symbol or "").strip()
        if not text:
            return str(fallback_symbol or "")
        if "/" in text:
            return text
        safe_symbol = getattr(self._ex, "safe_symbol", None)
        if callable(safe_symbol):
            for args in ((text, None, None, "swap"), (text,)):
                try:
                    resolved = safe_symbol(*args)
                    if isinstance(resolved, str) and "/" in resolved:
                        return resolved
                except TypeError:
                    continue
                except Exception:  # noqa: BLE001
                    break
        markets_by_id = getattr(self._ex, "markets_by_id", None)
        if isinstance(markets_by_id, Mapping) and text in markets_by_id:
            entry = markets_by_id[text]
            if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
                for m in entry:
                    if isinstance(m, Mapping) and (m.get("swap") or m.get("contract") or m.get("future")) and m.get("symbol"):
                        return str(m["symbol"])
                for m in entry:
                    if isinstance(m, Mapping) and m.get("symbol"):
                        return str(m["symbol"])
            elif isinstance(entry, Mapping) and entry.get("symbol"):
                return str(entry["symbol"])
        if fallback_symbol:
            fb_id = str(fallback_symbol).replace("/", "").split(":")[0].upper()
            if fb_id == text.upper():
                return str(fallback_symbol)
        asset_up = str(asset or "").strip().upper()
        if asset_up and text.upper().endswith(asset_up) and len(text) > len(asset_up):
            base = text[: -len(asset_up)].upper()
            return f"{base}/{asset_up}:{asset_up}"
        return text

    async def fetch_funding_payments(
        self,
        symbol: Optional[str] = None,
        *,
        since_ms: Optional[int] = None,
        limit: int = 100,
        max_pages: int = 10,
    ) -> List[Dict[str, Any]]:
        """拉取 Binance 永续合约资金费率实际结算流水（P1-06：区分 fapi/dapi、权重 30、自动分页）。"""
        self._require_markets("fetch_funding_payments")
        is_inverse = self._is_inverse_market(symbol) or (
            symbol is None and self._default_type == "delivery"
        )
        endpoint_name = "dapiPrivateGetIncome" if is_inverse else "fapiPrivateGetIncome"
        income_fn = getattr(self._ex, endpoint_name, None)
        if not callable(income_fn):
            _LOG.warning("binance.fetch_funding_payments: 底层 ccxt 实例不支持 %s，返回空列表", endpoint_name)
            return []
        page_limit = min(max(1, int(limit)), 1000)
        base_params: Dict[str, Any] = {
            "incomeType": "FUNDING_FEE",
            "limit": page_limit,
        }
        if symbol:
            market_id: Optional[str] = None
            market_id_fn = getattr(self._ex, "market_id", None)
            if callable(market_id_fn):
                try:
                    market_id = str(market_id_fn(symbol))
                except Exception:  # noqa: BLE001
                    market_id = None
            if not market_id:
                try:
                    market = self._ex.market(symbol)
                    if isinstance(market, Mapping) and market.get("id"):
                        market_id = str(market["id"])
                except Exception:  # noqa: BLE001
                    market_id = None
            if not market_id:
                market_id = str(symbol).replace("/", "").split(":")[0]
            base_params["symbol"] = market_id

        cur_start = coerce_int_ts(since_ms) if since_ms is not None else None
        pages_cap = max(1, int(max_pages))
        results: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        for _ in range(pages_cap):
            params = dict(base_params)
            if cur_start is not None:
                params["startTime"] = cur_start
            await self._acquire_limit(weight=30)
            try:
                rows = await self._call_read_with_time_sync(
                    "fetch_funding_payments",
                    lambda p=params: income_fn(p),
                )
            except Exception as exc:  # noqa: BLE001
                translated = self._fail("fetch_funding_payments", exc)
                if isinstance(translated, GridNotSupported) or self.sandbox:
                    _LOG.warning("binance.fetch_funding_payments 不可用（返回空列表）: %s", translated)
                    return results
                raise translated from exc
            finally:
                self._report_rate_headers()
            if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
                break
            raw_count = 0
            added_this_page = 0
            max_ts_this_page: Optional[int] = None
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                raw_count += 1
                income_type = first_present(row, "incomeType")
                if income_type is not None and str(income_type).strip().upper() != "FUNDING_FEE":
                    continue
                ts_ms = coerce_int_ts(first_present(row, "time", "timestamp"))
                if ts_ms is None:
                    continue
                if max_ts_this_page is None or ts_ms > max_ts_this_page:
                    max_ts_this_page = ts_ms
                payment_dec = decimal_str(first_present(row, "income"))
                if payment_dec is None:
                    continue
                payment_quote = str(payment_dec)
                currency = str(first_present(row, "asset", "currency") or "USDT").strip().upper()
                norm_symbol = self._normalize_funding_symbol(
                    row.get("symbol"),
                    fallback_symbol=symbol,
                    asset=currency,
                )
                raw_tran_id = first_present(row, "tranId", "id")
                exchange_bill_id = (
                    str(raw_tran_id).strip()
                    if raw_tran_id is not None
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
            if raw_count < page_limit or added_this_page == 0 or max_ts_this_page is None:
                break
            next_start = max_ts_this_page + 1
            if cur_start is not None and next_start <= cur_start:
                break
            cur_start = next_start
        return results

    def _assert_contract_market_for_ohlcv(
        self,
        symbol: str,
        *,
        operation: str,
    ) -> Mapping[str, Any]:
        """P0-07: 当 forbid_spot_fallback=True 时强制验证标的属于合约市场。"""
        market = self._market(symbol, operation)
        if market.get("contract") is not True:
            raise GridExchangeError(
                self.id,
                operation,
                f"spot_ohlcv_fallback_forbidden: {symbol!r} 非合约市场（contract={market.get('contract')!r}）",
                payload={
                    "reason": "spot_ohlcv_fallback_forbidden",
                    "symbol": symbol,
                    "contract": market.get("contract"),
                    "market_type": market.get("type"),
                },
            )
        return market

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "4h",
        limit: int = 200,
        *,
        since: Optional[int] = None,
        forbid_spot_fallback: bool = False,
    ) -> List[List[Any]]:
        """拉取标准 OHLCV K 线；``forbid_spot_fallback=True`` 时强制校验合约市场（P0-07）。"""
        self._require_markets("fetch_ohlcv")
        if forbid_spot_fallback:
            self._assert_contract_market_for_ohlcv(symbol, operation="fetch_ohlcv")
        lim = max(1, int(limit))
        ex_fetch = getattr(self._ex, "fetch_ohlcv", None)
        if not callable(ex_fetch):
            raise GridNotSupported(self.id, "fetch_ohlcv", "底层 ccxt 实例不支持 fetch_ohlcv")
        await self._acquire_limit()
        try:
            if since is not None:
                rows = await ex_fetch(symbol, timeframe=timeframe, since=coerce_int_ts(since), limit=lim)
            else:
                rows = await ex_fetch(symbol, timeframe=timeframe, limit=lim)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_ohlcv", exc) from exc
        finally:
            self._report_rate_headers()
        return [list(r) for r in (rows or ())]

    async def fetch_ohlcv_extended(
        self,
        symbol: str,
        timeframe: str = "4h",
        limit: int = 200,
        *,
        forbid_spot_fallback: bool = False,
        require_tbv: bool = False,
    ) -> List[List[Any]]:
        """拉取含第 7 列 taker_buy_base_asset_volume 的扩展 K 线（USDT-M 合约原生 1 weight，P0-07）。

        * ``forbid_spot_fallback=True`` 时，拉取前必须验证 ``market.get("contract") is True``，
          否则抛出 ``GridExchangeError("spot_ohlcv_fallback_forbidden")``；
        * ``fapiPublicGetKlines`` 失败时严禁静默 ``pass``：记录 ``WARNING``/``ERROR`` 日志，
          且在 ``require_tbv=True`` 或 ``forbid_spot_fallback=True`` 时显式抛出 ``GridExchangeError``。
        """
        self._require_markets("fetch_ohlcv_extended")
        if forbid_spot_fallback:
            self._assert_contract_market_for_ohlcv(symbol, operation="fetch_ohlcv_extended")
        lim = max(1, int(limit))
        strict_tbv = bool(require_tbv or forbid_spot_fallback)
        fapi_fn = getattr(self._ex, "fapiPublicGetKlines", None)
        if callable(fapi_fn):
            try:
                market_id = (
                    self._ex.market_id(symbol)
                    if callable(getattr(self._ex, "market_id", None))
                    else symbol.replace("/", "").split(":")[0]
                )
                tf_map = getattr(self._ex, "timeframes", None) or {}
                interval = tf_map.get(timeframe, timeframe)
                await self._acquire_limit()
                try:
                    raw_rows = await fapi_fn(
                        {"symbol": market_id, "interval": interval, "limit": lim}
                    )
                finally:
                    self._report_rate_headers()
                if isinstance(raw_rows, Sequence) and not isinstance(raw_rows, (str, bytes)) and raw_rows:
                    out: List[List[Any]] = []
                    for r in raw_rows:
                        if not isinstance(r, Sequence) or isinstance(r, (str, bytes)) or len(r) < 10:
                            continue
                        out.append(
                            [
                                int(r[0]),
                                float(r[1]),
                                float(r[2]),
                                float(r[3]),
                                float(r[4]),
                                float(r[5]),
                                float(r[9]),
                            ]
                        )
                    if out:
                        return out
                if strict_tbv:
                    _LOG.error(
                        "binance.fetch_ohlcv_extended(%s, %s) fapiPublicGetKlines 返回空或缺少 TBV 列，禁止静默降级",
                        symbol,
                        timeframe,
                    )
                    raise GridExchangeError(
                        self.id,
                        "fetch_ohlcv_extended",
                        f"fapiPublicGetKlines 返回空或缺少 TBV 列（symbol={symbol!r}）",
                        payload={
                            "reason": "tbv_unavailable",
                            "symbol": symbol,
                            "timeframe": timeframe,
                        },
                    )
                _LOG.warning(
                    "binance.fetch_ohlcv_extended(%s, %s) fapiPublicGetKlines 返回空，回退标准 fetch_ohlcv",
                    symbol,
                    timeframe,
                )
            except GridExchangeError:
                raise
            except Exception as exc:  # noqa: BLE001
                translated = self._fail("fetch_ohlcv_extended", exc)
                if strict_tbv:
                    _LOG.error(
                        "binance.fetch_ohlcv_extended(%s, %s) fapiPublicGetKlines 失败（strict 模式禁止降级）: %s",
                        symbol,
                        timeframe,
                        translated,
                    )
                    raise translated from exc
                _LOG.warning(
                    "binance.fetch_ohlcv_extended(%s, %s) fapiPublicGetKlines 失败，回退标准 fetch_ohlcv: %s",
                    symbol,
                    timeframe,
                    translated,
                )
        elif require_tbv:
            _LOG.error(
                "binance.fetch_ohlcv_extended(%s, %s) 缺少 fapiPublicGetKlines 且 require_tbv=True",
                symbol,
                timeframe,
            )
            raise GridExchangeError(
                self.id,
                "fetch_ohlcv_extended",
                f"fapiPublicGetKlines 不可用，无法获取原生 TBV（symbol={symbol!r}）",
                payload={
                    "reason": "tbv_unavailable",
                    "symbol": symbol,
                    "timeframe": timeframe,
                },
            )

        ex_fetch = getattr(self._ex, "fetch_ohlcv", None)
        if not callable(ex_fetch):
            raise GridNotSupported(self.id, "fetch_ohlcv_extended", "底层 ccxt 实例不支持 fetch_ohlcv")
        await self._acquire_limit()
        try:
            rows = await ex_fetch(symbol, timeframe=timeframe, limit=lim)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_ohlcv_extended", exc) from exc
        finally:
            self._report_rate_headers()
        return [list(r) for r in (rows or ())]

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
        watch_ba = getattr(self._ex, "watch_bids_asks", None)
        use_ba = callable(watch_ba) and not (
            isinstance(has_map, Mapping) and has_map.get("watchBidsAsks") is False
        )
        data: Any = None
        if use_ba:
            try:
                raw = await watch_ba([symbol])
                data = self._extract_book_ticker_entry(raw, symbol)
            except Exception as exc:  # noqa: BLE001
                if not self._is_not_supported_error(exc):
                    raise self._fail("watch_book_ticker", exc) from exc
                use_ba = False
        if data is None and not use_ba:
            watch_tk = getattr(self._ex, "watch_ticker", None)
            if not callable(watch_tk):
                raise GridNotSupported(
                    self.id,
                    "watch_book_ticker",
                    "底层 ccxt.pro 实例不支持 watch_bids_asks / watch_ticker(bookTicker)",
                )
            try:
                data = await watch_tk(symbol, {"name": "bookTicker"})
            except Exception as exc:  # noqa: BLE001
                if self._is_not_supported_error(exc):
                    raise GridNotSupported(
                        self.id, "watch_book_ticker", f"底层不支持 bookTicker: {exc}"
                    ) from exc
                raise self._fail("watch_book_ticker", exc) from exc
        if not isinstance(data, Mapping):
            raise GridExchangeError(self.id, "watch_book_ticker", "WS bookTicker 响应不是对象")
        return self._book_ticker_from_ccxt(data, symbol)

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
                        fallback_amount=ZERO,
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

    # -- P2-07A: 盘中分层 MMR / Leverage Bracket 缓存 ----------------------- #

    def _fallback_leverage_tiers(
        self,
        symbol: Optional[str] = None,
    ) -> Dict[str, Tuple[LeverageBracketTier, ...]]:
        """无密钥或权限不足时降级返回配置/默认保守分层维持保证金表（全 Decimal）。"""
        combined: Dict[str, Tuple[LeverageBracketTier, ...]] = dict(DEFAULT_BINANCE_LEVERAGE_TIERS)
        combined.update(self._leverage_brackets_fallback)
        if symbol is None:
            return {k: v for k, v in combined.items() if k != "DEFAULT"}
        if symbol in combined:
            return {symbol: combined[symbol]}
        compact = symbol.replace("/", "").split(":", 1)[0].upper()
        for k, v in combined.items():
            if k == "DEFAULT":
                continue
            if k.replace("/", "").split(":", 1)[0].upper() == compact:
                return {symbol: v}
        return {symbol: combined["DEFAULT"]}

    def _resolve_ccxt_symbol_from_market_id(self, raw_sym: str) -> str:
        """将 Binance 原始市场 ID（如 ``BTCUSDT``）映射回统一合约符号（如 ``BTC/USDT:USDT``）。"""
        markets_by_id = getattr(self._ex, "markets_by_id", None) or {}
        if raw_sym in markets_by_id:
            entry = markets_by_id[raw_sym]
            if isinstance(entry, list) and entry:
                for m in entry:
                    if isinstance(m, Mapping) and m.get("contract") and m.get("symbol"):
                        return str(m["symbol"])
                if isinstance(entry[0], Mapping) and entry[0].get("symbol"):
                    return str(entry[0]["symbol"])
            elif isinstance(entry, Mapping) and entry.get("symbol"):
                return str(entry["symbol"])
        if raw_sym.endswith("USDT") and "/" not in raw_sym:
            return f"{raw_sym[:-4]}/USDT:USDT"
        return raw_sym

    async def fetch_leverage_brackets(
        self,
        symbol: Optional[str] = None,
        *,
        force_refresh: bool = False,
    ) -> Dict[str, Tuple[LeverageBracketTier, ...]]:
        """获取并缓存 Binance 合约分层维持保证金（P2-07A）。

        优先调用官方认证端点 ``/fapi/v1/leverageBracket``（``fapiPrivateGetLeverageBracket`` /
        ``fetch_leverage_tiers``）；无密钥或权限不足时明确记录 ``WARNING`` 并降级为配置/公开保守分层表。
        """
        now_mono = time.monotonic()
        if not force_refresh:
            if symbol is not None:
                cached = self._leverage_tiers_cache.get(symbol)
                ts = self._leverage_tiers_cache_ts.get(symbol, 0.0)
                if cached and (now_mono - ts) < self._leverage_tiers_ttl_sec:
                    return {symbol: cached}
            elif self._leverage_tiers_cache:
                oldest = min(self._leverage_tiers_cache_ts.values(), default=0.0)
                if (now_mono - oldest) < self._leverage_tiers_ttl_sec:
                    return dict(self._leverage_tiers_cache)

        has_keys = bool(
            (self._secrets.api_key or "").strip() and (self._secrets.secret or "").strip()
        )
        parsed: Dict[str, Tuple[LeverageBracketTier, ...]] = {}
        fallback_reason: Optional[str] = None

        if not has_keys:
            fallback_reason = "missing_api_credentials"
        else:
            params: Dict[str, Any] = {}
            if symbol is not None:
                market = (getattr(self._ex, "markets", None) or {}).get(symbol)
                if isinstance(market, Mapping) and market.get("id"):
                    params["symbol"] = str(market["id"])
                else:
                    params["symbol"] = symbol.replace("/", "").split(":", 1)[0].upper()

            fapi_fn = getattr(self._ex, "fapiPrivateGetLeverageBracket", None)
            ccxt_tiers_fn = getattr(self._ex, "fetch_leverage_tiers", None)
            try:
                if callable(fapi_fn):
                    await self._acquire_limit()
                    try:
                        raw = await fapi_fn(params)
                    finally:
                        self._report_rate_headers()
                    items = [raw] if isinstance(raw, Mapping) else list(raw or ())
                    for entry in items:
                        if not isinstance(entry, Mapping):
                            continue
                        raw_s = str(entry.get("symbol") or "").strip()
                        brackets = entry.get("brackets") or ()
                        norm = normalize_leverage_tiers(brackets)
                        if not norm:
                            continue
                        key_sym = (
                            symbol
                            if (symbol is not None and len(items) == 1)
                            else self._resolve_ccxt_symbol_from_market_id(raw_s)
                        )
                        parsed[key_sym] = norm
                elif callable(ccxt_tiers_fn):
                    await self._acquire_limit()
                    try:
                        raw = await ccxt_tiers_fn([symbol] if symbol is not None else None)
                    finally:
                        self._report_rate_headers()
                    if isinstance(raw, Mapping):
                        for k_sym, raw_list in raw.items():
                            norm = normalize_leverage_tiers(raw_list or ())
                            if norm:
                                parsed[str(k_sym)] = norm
                else:
                    fallback_reason = "leverageBracket_endpoint_unavailable"
            except Exception as exc:  # noqa: BLE001
                fallback_reason = f"{type(exc).__name__}: {exc}"

        if not parsed:
            _LOG.warning(
                "binance.fetch_leverage_brackets(%s) 无法调用官方 /fapi/v1/leverageBracket（原因: %s），"
                "已降级使用保守分层维持保证金表",
                symbol or "ALL",
                fallback_reason or "empty_response",
            )
            parsed = self._fallback_leverage_tiers(symbol)

        for k_sym, tiers in parsed.items():
            self._leverage_tiers_cache[k_sym] = tiers
            self._leverage_tiers_cache_ts[k_sym] = now_mono

        if symbol is not None and symbol in parsed:
            return {symbol: parsed[symbol]}
        return parsed

    def get_cached_leverage_tiers(
        self,
        symbol: Optional[str] = None,
    ) -> Dict[str, Tuple[LeverageBracketTier, ...]]:
        """返回当前缓存的 ``leverage_tiers``（不触发网络调用）。"""
        if symbol is not None:
            tiers = self._leverage_tiers_cache.get(symbol)
            return {symbol: tiers} if tiers else {}
        return dict(self._leverage_tiers_cache)
