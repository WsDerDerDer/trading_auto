# -*- coding: utf-8 -*-
"""Binance 适配器（现货 / 真借币现货杠杆）。

ccxt 能力实测结论（ccxt 4.5.93）：

* ``binance.borrow_isolated_margin(symbol, code, amount)`` /
  ``repay_isolated_margin(symbol, code, amount, params={})`` 由 ``binance`` 类
  自身实现（**不是**基类桩），走 ``sapiPostMarginBorrowRepay``，内部固定
  ``isIsolated='TRUE'`` 且 **必须传 symbol**（实测请求体
  ``{'asset': 'USDT', 'amount': '10', 'symbol': 'BTCUSDT', 'isIsolated': 'TRUE', 'type': 'BORROW'}``）。
* ``borrow_cross_margin(code, amount)`` / ``repay_cross_margin(code, amount)``
  是**跨全仓**版本，签名里没有 symbol（实测 ``isIsolated='FALSE'``）。
* ``set_sandbox_mode(True)`` 对 Binance 会切换 ``api`` 到
  ``https://testnet.binance.vision/api/v3``（实测）；**测试网没有杠杆借贷接口**。
* ``-5022`` 被 ccxt 映射为 ``OrderNotFillable``（post-only 会吃单）；
  ``"Order would immediately match and take."`` 映射为 ``OrderImmediatelyFillable``。
* 实测 ``binance.set_margin_mode`` / ``set_leverage`` 只支持 **linear/inverse
  合约**，对现货交易对直接 ``raise NotSupported('setMarginType() supports linear
  and inverse contracts only')``。现货杠杆的"逐仓/全仓"是**下单参数**
  （``isIsolated`` / ``marginMode``）而不是可切换的账户状态，因此
  :meth:`BinanceAdapter.prepare_margin` 不调用这两个方法（见其 docstring）。

关于 post-only
--------------
契约要求 ``params={'timeInForce': 'GTX'}``。实测该参数一路透传到请求体
（``{"type": "LIMIT", "timeInForce": "GTX", ...}``）；同时 ccxt 只会把
``postOnly=True`` 翻译成 ``type=LIMIT_MAKER``，所以这里**显式**先传
``timeInForce='GTX'``，被拒后回退 ``timeInForce='GTC'`` 的普通限价单。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional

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
    to_decimal,
)
from .base import (
    ExchangeAdapter,
    GridExchangeError,
    GridNotSupported,
    GridOrderRejected,
    Secrets,
)
from .common import (
    coerce_int_ts,
    decimal_str,
    first_present,
    is_contract_symbol,
    is_inverse_contract_symbol,
    is_post_only_rejection,
    parse_fill,
    parse_order_result,
    quantize_order,
    floor_to_step,
    resolve_default_symbol,
    resolve_leverage,
    resolve_margin_mode,
    split_symbol,
    translate_error,
)

if TYPE_CHECKING:
    from ..config import ExchangeConfig

__all__ = ["BinanceAdapter"]

#: Binance ``precisionMode``（实测 4 == ``ccxt.TICK_SIZE``）。
_BINANCE_PRECISION_MODE = 4  # ccxt.TICK_SIZE

_DEFAULT_AMOUNT_STEP = Decimal("0.00000001")
_DEFAULT_PRICE_TICK = Decimal("0.00000001")

#: ``prepare_margin`` 判定"已经处于目标状态"的消息片段。
_ALREADY_SET_HINTS = (
    "no need",
    "no need to change",
    "already",
    "not modified",
    "same margin",
    "margin type cannot be changed",
    "无需",
    "已设置",
)


class BinanceAdapter(ExchangeAdapter):
    """Binance 现货 / 杠杆现货适配器。

    构造要求（**不得联网**）：

    1. ``margin_mode == SPOT`` -> ``defaultType='spot'``；
       ``ISOLATED``/``CROSS`` -> ``defaultType='margin'``；
    2. ``sandbox=True`` -> ``set_sandbox_mode(True)``（切 testnet URL）。
       注意 Binance **测试网没有杠杆借贷接口**（sapi 端点整体缺失），联调
       借贷只能上真网小额度；这一点必须写进文档，不要假装 demo 能测通借贷。
       因此 ``sandbox + margin_mode=isolated/cross`` 会在
       :meth:`prepare_margin` 里被明确拒绝（live 启动阶段立即报错并给出
       出路），而不是走到半路再抛一条像网络故障的 ``NotSupported``。

    实测精度（``BTC/USDT`` 现货，2026-11-20）：``amount_step=1e-05``、
    ``price_tick=0.01``、``min_notional=5.0``（``NOTIONAL.minNotional``），
    且 ``MAX_NUM_ORDERS=200``——网格格数 + 在途单不应逼近该上限。

    post-only 回退：``create_order`` 在 maker 被拒时抛
    :class:`GridOrderRejected`（``payload["reason"] == "post_only"``）；若
    ``order.fallback != "none"``，适配器会自己再以普通限价（``timeInForce='GTC'``）
    重试一次，两次都失败才上抛。理由同 OKX 适配器：网格的价值在于该价位成交。
    """

    id = "binance"

    def __init__(self, exchange_cfg: "ExchangeConfig", secrets: Secrets,
                 sandbox: bool = False) -> None:
        super().__init__(exchange_cfg, secrets, sandbox)
        self._margin_mode: MarginMode = resolve_margin_mode(exchange_cfg)
        self._symbol: str = resolve_default_symbol(exchange_cfg)
        self._leverage: int = resolve_leverage(exchange_cfg, 1)
        self._fallback: str = self._resolve_fallback(exchange_cfg)
        self._is_contract: bool = is_contract_symbol(self._symbol)

        if self._is_contract:
            default_type = "delivery" if is_inverse_contract_symbol(self._symbol) else "future"
        elif self._margin_mode is MarginMode.SPOT:
            default_type = "spot"
        else:
            default_type = "margin"

        options: Dict[str, Any] = {
            "defaultType": default_type,
        }
        config: Dict[str, Any] = {
            "apiKey": secrets.api_key,
            "secret": secrets.secret,
            "enableRateLimit": True,
            "options": options,
        }
        self._ex = self._new_client(config)
        self._order_cache: Dict[str, OrderResult] = {}
        if self.sandbox:
            if hasattr(self._ex, "enable_demo_trading"):
                self._ex.enable_demo_trading(True)
            else:  # pragma: no cover - 旧版 ccxt 兜底
                self._ex.set_sandbox_mode(True)

    # -- 构造辅助 ---------------------------------------------------------- #

    @staticmethod
    def _new_client(config: Dict[str, Any]) -> Any:
        try:  # pragma: no cover - 正常环境走 pro
            import ccxt.pro as ccxtpro

            client = ccxtpro.binance(config)
            BinanceAdapter.supports_ws_flag = True
            return client
        except Exception:  # noqa: BLE001 - pro 缺失时退回 REST
            import ccxt.async_support as ccxtasync

            BinanceAdapter.supports_ws_flag = False
            return ccxtasync.binance(config)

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

    def _fail(self, operation: str, exc: BaseException, *,
              post_only: bool = False) -> GridExchangeError:
        return translate_error(exc, self.id, operation,
                               secrets=self._secrets, post_only=post_only)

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
        return self._is_contract

    def _contract_type(self, symbol: Optional[str] = None) -> str:
        target = symbol or self._symbol
        if target and is_inverse_contract_symbol(target):
            return "delivery"
        if self._markets_loaded and target:
            try:
                market = self._ex.market(target)
                if isinstance(market, Mapping) and market.get("inverse"):
                    return "delivery"
            except Exception:  # noqa: BLE001
                pass
        return "future"

    def _margin_params(self, *, require_price: bool = False,
                       symbol: Optional[str] = None) -> Dict[str, Any]:
        """杠杆相关下单参数（``marginMode`` 让 ccxt 走 ``sapiPostMarginOrder``）。
        合约市场不传 ``marginMode``，否则 ccxt 会误路由到现货杠杆。
        """
        if self._is_contract_market(symbol):
            return {}
        if self._margin_mode is MarginMode.ISOLATED:
            return {"marginMode": "isolated"}
        if self._margin_mode is MarginMode.CROSS:
            return {"marginMode": "cross"}
        return {}

    def _cache_order(self, order: OrderResult) -> OrderResult:
        if order.id:
            self._order_cache[str(order.id)] = order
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
        try:
            await self._ex.load_markets()
        except Exception as exc:  # noqa: BLE001
            raise self._fail("load_markets", exc) from exc
        self._markets_loaded = True
        self._precision_cache.clear()

    async def close(self) -> None:
        client = self._ex
        if client is None:
            return
        try:
            await client.close()
        except Exception as exc:  # noqa: BLE001
            raise self._fail("close", exc) from exc
        finally:
            self._markets_loaded = False

    # -- 元数据 ------------------------------------------------------------ #

    async def market_precision(self, symbol: str) -> MarketPrecision:
        """返回归一化精度；``limits.cost.min`` 实测可用（``5.0``）。

        与 OKX 的差别：Binance 的 ``limits.cost.min`` 就来自
        ``NOTIONAL.minNotional``，**直接采用**；缺失时才留 ``None``（不编造）。
        ``limits.amount.min``（``LOT_SIZE.minQty``）填进 ``min_amount``。
        """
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
        precision = market.get("precision") or {}
        amount_step = decimal_str(precision.get("amount")) or _DEFAULT_AMOUNT_STEP
        price_tick = decimal_str(precision.get("price")) or _DEFAULT_PRICE_TICK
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

    async def fetch_ticker(self, symbol: str) -> Ticker:
        self._require_markets("fetch_ticker")
        try:
            data = await self._ex.fetch_ticker(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_ticker", exc) from exc
        if not isinstance(data, Mapping):
            raise GridExchangeError(self.id, "fetch_ticker", f"{symbol} 行情响应不是对象")
        return self._ticker_from_ccxt(data, symbol)

    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        """``cross -> params={'type': 'margin'}``；``isolated -> 追加 marginMode``。

        ccxt 的 ``parse_balance_custom`` 已经把 ``borrowed + interest`` 填进
        ``debt``（实测：cross 与 isolated 两条分支都一样），这里只需透传。

        isolated **必须按交易对范围查询**（``params={'symbols': [symbol]}``）：
        ``sapiGetMarginIsolatedAccount`` 不带 ``symbols`` 时返回**全部**逐仓对，
        而 ccxt 的 ``merge_balance_account`` 会把同一币种在多个逐仓对之间
        **相加**（实测：BTCUSDT 自有 1 BTC/借 0.00101、BTCUSDC 自有 2 BTC/
        借 0.50001 时，BTC 的 free/total/debt 被聚合成 3.0/3.0/0.50102）。
        那样本交易对的可用量与负债就被其它逐仓对污染——借币缺口
        （``runner.py`` 的 ``qty - free``）、可还负债（``min(debt, fill.amount)``）、
        short_only 方向判定（``debt > 0``）全部算错。范围符号取配置里的
        默认标的（``self._symbol``，与 :meth:`fetch_margin_info` 的
        ``symbols=[symbol]`` 同一口径）；配置缺失时无从确定范围，退回
        全量查询（保持旧行为，污染风险见上）。
        """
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
        try:
            raw = await self._ex.fetch_balance(params)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_balance", exc) from exc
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

    def _order_params(self, req: OrderRequest, *, post_only: bool) -> Dict[str, Any]:
        if self._is_contract_market(req.symbol) and not self._margin_mode.is_margin:
            raise GridOrderRejected(
                self.id, "create_order",
                f"合约标的 {req.symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                payload={"margin_mode": str(self._margin_mode), "symbol": req.symbol},
            )
        params = self._margin_params(symbol=req.symbol)
        if post_only:
            if self._is_contract_market(req.symbol):
                # 合约（USD-M / COIN-M）post-only 用 timeInForce='GTX'。
                params["timeInForce"] = "GTX"
            else:
                # 现货 / 现货杠杆不支持 timeInForce='GTX'（会报 -1115 Invalid timeInForce），
                # 必须传 postOnly=True，由 ccxt 映射为 type='LIMIT_MAKER'（不带 timeInForce）。
                params["postOnly"] = True
        else:
            params["timeInForce"] = req.time_in_force or "GTC"
        if req.client_id:
            params["clientOrderId"] = req.client_id
        if req.reduce_only:
            params["reduceOnly"] = True
        return params

    async def _place(self, req: OrderRequest, *, post_only: bool) -> OrderResult:
        precision = await self.market_precision(req.symbol)
        price, qty = quantize_order(req.price, req.qty, precision)

        min_amount = self.min_order_amount(req.symbol)
        if min_amount is not None and qty < min_amount:
            raise GridOrderRejected(
                self.id, "create_order",
                f"数量 {qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(qty), "min_amount": str(min_amount),
                         "symbol": req.symbol},
            )
        if not req.reduce_only and precision.min_notional is not None and price * qty < precision.min_notional:
            raise GridOrderRejected(
                self.id, "create_order",
                f"名义金额 {price * qty} 小于最小名义金额 {precision.min_notional}",
                payload={"notional": str(price * qty),
                         "min_notional": str(precision.min_notional),
                         "symbol": req.symbol},
            )

        params = self._order_params(req, post_only=post_only)
        try:
            payload = await self._ex.create_order(
                req.symbol, "limit", str(req.side), str(qty), str(price), params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_order", exc, post_only=post_only) from exc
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

    async def create_order(self, req: OrderRequest) -> OrderResult:
        """下 limit 单。

        ``post_only`` -> ``params={'timeInForce': 'GTX'}``；被拒（``-5022`` /
        ``OrderImmediatelyFillable`` / "Order would immediately match and take."）
        时抛 :class:`GridOrderRejected`（``payload["reason"] == "post_only"``）；
        若 ``order.fallback != "none"``，先由适配器以 ``GTC`` 普通限价重试一次。
        """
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
            return await self._place(req, post_only=False)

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
    ) -> OrderResult:
        """提交 Binance 原生 Stop-Market 条件止损单（``STOP_MARKET`` + ``stopPrice``）。"""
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
        if min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_stop_market_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        if self._is_contract_market(symbol) and not self._margin_mode.is_margin:
            raise GridOrderRejected(
                self.id,
                "create_stop_market_order",
                f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
            )
        params = self._margin_params(symbol=symbol)
        params["stopPrice"] = str(q_stop)
        if reduce_only:
            params["reduceOnly"] = True
        if client_id:
            params["clientOrderId"] = client_id
        try:
            payload = await self._ex.create_order(
                symbol, "STOP_MARKET", str(side), str(q_qty), None, params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_stop_market_order", exc) from exc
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
    ) -> OrderResult:
        """提交 Binance 原生 Stop-Limit 条件止损限价单（合约 ``STOP`` / 现货 ``STOP_LOSS_LIMIT`` + ``stopPrice``）。"""
        precision = await self.market_precision(symbol)
        q_price, q_qty = quantize_order(price, qty, precision)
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
        if min_amount is not None and q_qty < min_amount:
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
        params = self._margin_params(symbol=symbol)
        params["stopPrice"] = str(q_stop)
        params["timeInForce"] = "GTC"
        if reduce_only:
            params["reduceOnly"] = True
        if client_id:
            params["clientOrderId"] = client_id
        ccxt_type = "STOP" if is_contract else "STOP_LOSS_LIMIT"
        try:
            payload = await self._ex.create_order(
                symbol, ccxt_type, str(side), str(q_qty), str(q_price), params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_stop_limit_order", exc) from exc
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
    ) -> OrderResult:
        """提交市价单（用于紧急 reduce-only 平仓）。"""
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
        if min_amount is not None and q_qty < min_amount:
            raise GridOrderRejected(
                self.id,
                "create_market_order",
                f"数量 {q_qty} 小于交易所最小下单量 {min_amount}",
                payload={"qty": str(q_qty), "min_amount": str(min_amount), "symbol": symbol},
            )
        if self._is_contract_market(symbol) and not self._margin_mode.is_margin:
            raise GridOrderRejected(
                self.id,
                "create_market_order",
                f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                payload={"margin_mode": str(self._margin_mode), "symbol": symbol},
            )
        params = self._margin_params(symbol=symbol)
        if reduce_only:
            params["reduceOnly"] = True
        if client_id:
            params["clientOrderId"] = client_id
        try:
            payload = await self._ex.create_order(
                symbol, "market", str(side), str(q_qty), None, params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("create_market_order", exc) from exc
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
        """撤单；订单已不存在时**幂等成功**。

        isolated 撤单必须带 ``marginMode``（ccxt 会补 ``isIsolated=True``，
        实测请求体 ``{'symbol': 'BTCUSDT', 'orderId': '1', 'isIsolated': True}``）。
        """
        self._require_markets("cancel_order")
        params = self._margin_params(symbol=symbol)
        try:
            payload = await self._ex.cancel_order(order_id, symbol, params)
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("cancel_order", exc)
            if self._is_order_not_found(exc, translated):
                if self._is_contract:
                    try:
                        payload = await self._ex.cancel_order(
                            order_id, symbol, {**params, "trigger": True}
                        )
                    except Exception as trigger_exc:  # noqa: BLE001
                        trigger_translated = self._fail("cancel_order", trigger_exc)
                        if self._is_order_not_found(trigger_exc, trigger_translated):
                            cached = self._order_cache.get(str(order_id))
                            if cached is not None:
                                return self._cancelled_from(cached)
                            return self._synthesized_cancelled(order_id)
                        raise trigger_translated from trigger_exc
                else:
                    cached = self._order_cache.get(str(order_id))
                    if cached is not None:
                        return self._cancelled_from(cached)
                    return self._synthesized_cancelled(order_id)
            else:
                raise translated from exc
        if not isinstance(payload, Mapping):
            raise GridExchangeError(self.id, "cancel_order", "撤单响应不是对象")
        cached = self._order_cache.get(str(order_id))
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
        if candidate is not None:
            return self._cache_order(self._cancelled_from(candidate))
        if cached is not None:
            return self._cancelled_from(cached)
        return self._synthesized_cancelled(order_id)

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
        )

    @staticmethod
    def _synthesized_cancelled(order_id: str) -> OrderResult:
        """交易所已无此单、本地也无快照时的最小返回（见 :meth:`cancel_order`）。"""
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
        )

    @staticmethod
    def _is_order_not_found(exc: BaseException, translated: GridExchangeError) -> bool:
        try:
            import ccxt

            if isinstance(exc, ccxt.OrderNotFound):
                return True
        except Exception:  # pragma: no cover
            pass
        text = f"{translated.payload.get('detail', '')} {translated.message}".lower()
        return (
            "-2011" in text
            or "does not exist" in text
            or "unknown order" in text
            or "order not found" in text
        )

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        self._require_markets("fetch_order")
        params = self._margin_params(symbol=symbol)
        try:
            payload = await self._ex.fetch_order(order_id, symbol, params)
        except Exception as exc:  # noqa: BLE001
            translated = self._fail("fetch_order", exc)
            if self._is_contract and self._is_order_not_found(exc, translated):
                try:
                    payload = await self._ex.fetch_order(
                        order_id, symbol, {**params, "trigger": True}
                    )
                except Exception as trigger_exc:  # noqa: BLE001
                    trigger_translated = self._fail("fetch_order", trigger_exc)
                    if self._is_order_not_found(trigger_exc, trigger_translated):
                        # 币安 Algo 条件单刚创建后约有 200-500ms 索引延迟，退避重查一次
                        await asyncio.sleep(0.5)
                        try:
                            payload = await self._ex.fetch_order(
                                order_id, symbol, {**params, "trigger": True}
                            )
                        except Exception as retry_exc:  # noqa: BLE001
                            raise self._fail("fetch_order", retry_exc) from retry_exc
                    else:
                        raise trigger_translated from trigger_exc
            else:
                raise translated from exc
        if not isinstance(payload, Mapping):
            raise GridExchangeError(self.id, "fetch_order", "订单查询响应不是对象")
        return self._cache_order(
            self._order_from_payload(payload, operation="fetch_order",
                                     fallback_symbol=symbol)
        )

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        self._require_markets("fetch_open_orders")
        params = self._margin_params(symbol=symbol)
        try:
            payload = await self._ex.fetch_open_orders(symbol, None, None, params)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_open_orders", exc) from exc
        entries: List[Any] = list(payload) if isinstance(payload, (list, tuple)) else []
        if payload is not None and not isinstance(payload, (list, tuple)):
            raise GridExchangeError(self.id, "fetch_open_orders", "挂单列表响应不是数组")
        if self._is_contract:
            try:
                algo_payload = await self._ex.fetch_open_orders(
                    symbol, None, None, {**params, "trigger": True}
                )
                if isinstance(algo_payload, (list, tuple)):
                    entries.extend(algo_payload)
            except Exception:  # noqa: BLE001 - 兼容未实现 trigger 列表或 mock 客户端
                pass
        results: List[OrderResult] = []
        seen_ids: set[str] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            parsed = self._cache_order(
                self._order_from_payload(entry, operation="fetch_open_orders",
                                         fallback_symbol=symbol)
            )
            if parsed.id and parsed.id in seen_ids:
                continue
            if parsed.id:
                seen_ids.add(parsed.id)
            results.append(parsed)
        return results

    async def fetch_my_trades(self, symbol: str,
                              since: Optional[int] = None) -> List[Fill]:
        """成交流水；isolated 需 ``params={'marginMode': 'isolated'}``。"""
        self._require_markets("fetch_my_trades")
        params = self._margin_params(symbol=symbol)
        try:
            payload = await self._ex.fetch_my_trades(
                symbol, coerce_int_ts(since), None, params
            )
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_my_trades", exc) from exc
        if payload is None:
            return []
        fills: List[Fill] = []
        for trade in payload:
            if not isinstance(trade, Mapping):
                continue
            try:
                fills.append(parse_fill(trade, exchange=self.id,
                                        operation="fetch_my_trades",
                                        fallback_symbol=symbol))
            except ValueError as exc:
                raise GridExchangeError(
                    self.id, "fetch_my_trades",
                    f"交易所返回的成交记录无法解析: {exc}",
                ) from exc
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
            return  # 幂等 no-op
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
                await isolated_call(target, ccy, float(dec_amount))
            else:
                await cross_call(ccy, float(dec_amount))
        except GridExchangeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self._fail(operation, exc) from exc

    async def margin_borrow(self, currency: str, amount: Decimal,
                            symbol: Optional[str] = None) -> None:
        """分派：

        * ``ISOLATED``：**必须**有 ``symbol`` ——
          ``borrow_isolated_margin(symbol, code, float(amount))``；
        * ``CROSS``：``borrow_cross_margin(code, float(amount))``；
        * ``SPOT`` / 合约：抛 :class:`GridNotSupported`（现货/永续合约没有借贷）。

        ``float(amount)`` 只发生在这一行（ccxt 签名要求），对外一律 ``Decimal``。
        """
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
        """分派同 :meth:`margin_borrow`（isolated -> ``repay_isolated_margin``，
        cross -> ``repay_cross_margin``）。"""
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
        """杠杆账户风险快照。

        * cross：``marginLevel`` 是**比率**（``2.5`` == 250%），这里 ×100 归一化
          成"百分比数值"；``totalAssetOfBtc - totalLiabilityOfBtc`` 折算成权益；
        * isolated：取 ``assets[]`` 里对应 symbol 的 ``marginLevel``（同样是比率，
          ×100）；``liquidatePrice`` 只有交易所真的给了才用，否则 ``None``；
        * 两币种负债取 ``borrowed + interest``。
        """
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
        try:
            raw = await self._ex.fetch_balance(params)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_margin_info", exc) from exc
        info = raw.get("info") if isinstance(raw, Mapping) else None

        margin_ratio: Optional[Decimal] = None
        liquidation: Optional[Decimal] = None
        equity: Optional[Decimal] = None
        debt_base: Optional[Decimal] = None
        debt_quote: Optional[Decimal] = None

        if isinstance(info, Mapping):
            if "assets" in info:  # isolated
                entry = self._isolated_asset(info, symbol)
                if entry is not None:
                    margin_ratio = self._ratio_to_pct(entry.get("marginLevel"))
                    liquidation = decimal_str(first_present(entry, "liquidatePrice",
                                                            "liqPrice"))
                    debt_base = self._iso_debt(entry, "baseAsset", base)
                    debt_quote = self._iso_debt(entry, "quoteAsset", quote)
                    equity = self._isolated_equity(entry.get("baseAsset"),
                                                   entry.get("quoteAsset"))
            else:  # cross
                margin_ratio = self._ratio_to_pct(first_present(info, "marginLevel"))
                liquidation = decimal_str(first_present(info, "liquidatePrice", "liqPrice"))
                # cross 的 totalAssetOfBtc 是 BTC 计量，不能填进 equity（见 _cross_equity）。

        # 余额层面的负债是最后的兜底（cross 的 userAssets 更细，但 ccxt 已聚合）
        if isinstance(raw, Mapping):
            if debt_base is None:
                debt_base = self._balance_debt(raw, base)
            if debt_quote is None:
                debt_quote = self._balance_debt(raw, quote)
        # 注意：**不**用"计价币净资产"兜底 equity。
        # 那只是两个币种里的一条腿（base 腿的价值被丢掉），拿它与 used_quote
        # 相除算保证金占用率会系统性高估占用。留 None，让 risk.py 用 ctx.price
        # 从 balances 把两腿都折算进去——那条路径本来就实现了。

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
        """Binance 的 ``marginLevel`` 是比率；统一成百分比数值（``2.5 -> 250``）。"""
        ratio = decimal_str(value)
        if ratio is None:
            return None
        return ratio * Decimal("100")

    @staticmethod
    def _isolated_asset(info: Mapping[str, Any], symbol: str) -> Optional[Mapping[str, Any]]:
        """从 ``assets[]`` 里挑出本交易对的条目；只有一个条目时才无条件采用。"""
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
        """逐仓权益（**计价币计量**）；无法可靠折算时返回 ``None``。

        为什么不做 base 腿折算
        ----------------------
        ``MarginInfo.equity`` 在 ``engine/risk.py`` 里与 ``used_quote`` 相除算
        保证金占用率（``risk.py:505``），因此**必须是计价币计量**。Binance 的
        ``baseAsset.netAsset`` 以 base 计、``quoteAsset.netAsset`` 以 quote 计。

        * base 腿为 0（纯计价币敞口）时，quote 腿就是权益——直接返回；
        * base 腿非 0 时必须有一个**当前标记价**才能折算。强平价
          ``liquidatePrice`` 不是标记价，用它会把权益算成幻觉数值，所以这里
          返回 ``None``：``risk.py`` 会退回到"用 ``ctx.price`` 从 balances
          折算"，那条路径是正确的，且它本来就持有当前价。

        代价是"逐仓且有 base 敞口"时 ``MarginInfo.equity`` 为 ``None``——
        宁可留空让上层用自己的价折算，也不给一个单位错误或价格错误的数。
        """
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
        """历史已计利息（ccxt ``fetch_borrow_interest(code, symbol)``）。

        逐币种拉取（base 与 quote）：

        * isolated：带 ``params={'marginMode': 'isolated'}`` 并**传 symbol**
          —— ccxt 会据此补 ``isolatedSymbol``，把利息 scope 到本逐仓对；
        * cross（与 spot）：**绝不能传 symbol** —— ccxt 的
          ``binance.fetch_borrow_interest`` 在 ``symbol is not None`` 时
          无条件写 ``requestUntil['isolatedSymbol'] = market['id']``，而
          Binance 的 Get Interest History 明确：**不传 isolatedSymbol 才返回
          全仓数据**（"If isolatedSymbol is not sent, crossed margin data
          will be returned"）。传了 symbol 会把 cross 利息查成逐仓桶
          （实测请求 query 出现 ``isolatedSymbol=BTCUSDT``），累计利息在
          cross 模式下算错或恒为 0。

        累计利息必须累加 ``amount``，不要用 ``rate`` 反推。
        """
        self._require_markets("fetch_borrow_interest")
        if self._is_contract_market(symbol):
            return []
        base, quote = split_symbol(symbol)
        params: Dict[str, Any] = {}
        if self._margin_mode is MarginMode.ISOLATED:
            params["marginMode"] = "isolated"
        # ccxt 对 symbol is not None 无条件补 isolatedSymbol：只有 isolated
        # 需要按对 scope；cross/spot 必须传 None 才能拿到全仓口径的利息。
        fetch_symbol = symbol if self._margin_mode is MarginMode.ISOLATED else None
        records: List[InterestRecord] = []
        seen = set()
        for ccy in (base, quote):
            if not ccy:
                continue
            try:
                payload = await self._ex.fetch_borrow_interest(
                    ccy, fetch_symbol, None, None, dict(params)
                )
            except Exception as exc:  # noqa: BLE001
                raise self._fail("fetch_borrow_interest", exc) from exc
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

    # -- 保证金准备 -------------------------------------------------------- #

    async def prepare_margin(self, symbol: str, mode: MarginMode,
                             leverage: int) -> None:
        """``SPOT`` 直接返回；否则确认杠杆账户可用并设置杠杆。

        **沙盒（testnet）+ 杠杆模式在进入任何端点尝试前直接拒绝**
        ------------------------------------------------------------
        Binance 测试网（``testnet.binance.vision``）只有现货 ``/api/v3``，
        **没有 sapi 杠杆端点**——实测 ``set_sandbox_mode(True)`` 后
        ``self._ex.urls['sapi']`` 为 ``None``，任何 sapi 调用（杠杆余额、
        ``/sapi/v1/margin/order`` 下单、借/还币）一律
        ``NotSupported: binance does not have a testnet/sandbox URL for sapi
        endpoints``。因此 ``sandbox + margin_mode=isolated/cross`` 是无法
        运行的组合：与其让它走进下面的降级 ``fetch_balance``、被包装成一条
        看起来像网络故障的 :class:`GridExchangeError`，不如在这里就抛出
        带原因与出路（真网小额度，或改 ``margin_mode=spot``）的明确拒绝。
        ``validate_config`` 不拦截这个组合（配置层无此校验），适配器边界
        就是最后一道闸。

        **为什么不是逐字调用 ``set_margin_mode`` + ``set_leverage``**
        ---------------------------------------------------------
        实测（ccxt 4.5.93）：``binance.set_margin_mode`` 与
        ``binance.set_leverage`` 都只支持 linear/inverse 合约，对现货交易对
        直接 ``raise NotSupported('setMarginType() supports linear and inverse
        contracts only')``。对**现货杠杆**来说：

        * 逐仓/全仓是**下单参数**（``isIsolated`` / ``marginMode``），不是可
          切换的账户状态——见 :meth:`_margin_params`；
        * 杠杆倍数由 Binance 按风险档位自动决定，没有"设置杠杆"的公开接口。

        因此本方法按契约要求**先尝试** ``set_margin_mode`` + ``set_leverage``
        （在合约市场上它们是有意义的），把"已是目标模式"类错误吞掉；遇到
        上述 ``NotSupported``（现货杠杆的正常路径）时降级为一次只读校验：
        ``fetch_balance`` 确认杠杆账户可访问（权限/密钥问题会在这里暴露），
        然后返回。任何**其它**错误照抛。
        """
        resolved = MarginMode.from_value(mode)
        if self._is_contract_market(symbol):
            if resolved is MarginMode.SPOT:
                raise GridNotSupported(
                    self.id, "prepare_margin",
                    f"合约标的 {symbol!r} 不支持 spot 模式，请配置 isolated 或 cross",
                )
            self._require_markets("prepare_margin")
            calls = [
                lambda: self._ex.set_margin_mode(str(resolved), symbol),
                lambda: self._ex.set_leverage(int(leverage), symbol),
            ]
            if hasattr(self._ex, "set_position_mode"):
                calls.append(lambda: self._ex.set_position_mode(False, symbol))
            for call in calls:
                try:
                    await call()
                except Exception as exc:  # noqa: BLE001
                    translated = self._fail("prepare_margin", exc)
                    if self._is_already_set(translated):
                        continue
                    raise translated from exc
            return
        if resolved is MarginMode.SPOT:
            return
        self._require_markets("prepare_margin")
        if self.sandbox:
            raise GridNotSupported(
                self.id, "prepare_margin",
                "Binance 测试网没有 sapi 杠杆端点：沙盒下逐仓/全仓的余额查询、"
                "下单、借/还币全部不可用（ccxt 实测：does not have a "
                "testnet/sandbox URL for sapi endpoints）。sandbox + "
                "margin_mode=%s 无法运行——请改用 exchange.sandbox=False 的"
                "真网小额度联调，或把 market.margin_mode 设为 spot。"
                % str(resolved.value),
                payload={"sandbox": True, "margin_mode": str(resolved.value),
                         "symbol": symbol},
            )

        warned_not_supported = 0
        for call, label in (
            (lambda: self._ex.set_margin_mode(str(resolved), symbol), "set_margin_mode"),
            (lambda: self._ex.set_leverage(int(leverage), symbol,
                                          {"marginMode": str(resolved)}), "set_leverage"),
        ):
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

        if warned_not_supported:
            # 现货杠杆的正常路径：用一次只读调用确认账户可用。
            params = ({"type": "margin", "marginMode": "isolated"}
                      if resolved is MarginMode.ISOLATED else {"type": "margin"})
            try:
                await self._ex.fetch_balance(params)
            except Exception as exc:  # noqa: BLE001
                raise self._fail("prepare_margin", exc) from exc

    @staticmethod
    def _is_already_set(exc: GridExchangeError) -> bool:
        text = f"{exc.message} {exc.payload.get('detail', '')}".lower()
        return any(hint in text for hint in _ALREADY_SET_HINTS)

    # -- 合约扩展（永续 / 交割）-------------------------------------------- #

    async def _fetch_contract_margin_info(self, symbol: str) -> MarginInfo:
        contract_type = self._contract_type(symbol)
        try:
            raw = await self._ex.fetch_balance({"type": contract_type})
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_margin_info", exc) from exc
        info = raw.get("info") if isinstance(raw, Mapping) else {}
        if not isinstance(info, Mapping):
            info = {}
        equity = decimal_str(first_present(info, "totalMarginBalance", "totalWalletBalance"))
        maint_margin = decimal_str(first_present(info, "totalMaintMargin"))
        if equity is None and isinstance(info.get("assets"), list):
            # COIN-M (dapi/v1/account) 按结算币种把余额/维持保证金放在 assets[] 里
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
        if hasattr(self._ex, "fetch_positions"):
            try:
                positions = await self.fetch_positions(symbol)
                for pos in positions:
                    if pos.liquidation_price is not None and liquidation is None:
                        liquidation = pos.liquidation_price
                    if pos.margin_ratio is not None and margin_ratio is None:
                        margin_ratio = pos.margin_ratio
            except GridExchangeError:
                pass
        if (
            margin_ratio is None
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
        )

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        """查询 Binance 合约持仓。"""
        self._require_markets("fetch_positions")
        if not hasattr(self._ex, "fetch_positions"):
            raise GridNotSupported(self.id, "fetch_positions", "底层 ccxt 实例不支持 fetch_positions")
        symbols = [symbol] if symbol else None
        try:
            payload = await self._ex.fetch_positions(symbols)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_positions", exc) from exc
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
            # ccxt binance 的 marginRatio 是 maintMargin / collateral（0..1，1.0 = 强平），
            # 而 exexec 契约的 margin_ratio 是 equity / maint_margin * 100（100 = 强平）。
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
            positions.append(
                Position(
                    symbol=pos_symbol,
                    side=str(first_present(entry, "side") or first_present(info, "positionSide") or "net"),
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
        try:
            data = await self._ex.fetch_funding_rate(symbol)
        except Exception as exc:  # noqa: BLE001
            raise self._fail("fetch_funding_rate", exc) from exc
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

    # -- WebSocket --------------------------------------------------------- #

    def supports_ws(self) -> bool:
        if not bool(self.supports_ws_flag):
            return False
        try:
            import ccxt.pro as ccxtpro

            return isinstance(self._ex, ccxtpro.Exchange)
        except Exception:  # pragma: no cover
            return False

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
            results.append(
                self._cache_order(
                    self._order_from_payload(entry, operation="watch_orders",
                                             fallback_symbol=symbol,
                                             fallback_side=Side.BUY,
                                             fallback_amount=ZERO)
                )
            )
        return results
