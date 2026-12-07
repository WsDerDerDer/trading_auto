# -*- coding: utf-8 -*-
"""``exexec.ExchangeAdapter`` 的回测适配器实现。

使任何基于 ``exexec.ExchangeAdapter`` 编写的策略（如网格、马丁等）无需修改
业务代码即可在回测引擎上运行，保证回测、Paper 与实盘的接口与契约完全一致。
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional

from exexec.exchanges.base import (
    ExchangeAdapter,
    GridExchangeError,
    GridNotSupported,
    Secrets,
)
from exexec.models import (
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
    Position,
    Side,
    Ticker,
)

from .broker import SimulatedBroker

__all__ = ["BacktestExchangeAdapter"]


class _DummyExchangeCfg:
    """当调用方未传入 ExchangeConfig 时的最小配置占位。"""

    def __init__(self, name: str = "backtest", margin_mode: MarginMode = MarginMode.SPOT) -> None:
        self.name = name
        self.margin_mode = margin_mode
        self.sandbox = True


class BacktestExchangeAdapter(ExchangeAdapter):
    """基于 :class:`SimulatedBroker` 的 ``ExchangeAdapter`` 实现。"""

    id: str = "backtest"
    supports_ws_flag: bool = False

    def __init__(
        self,
        broker: SimulatedBroker,
        *,
        exchange_cfg: Any = None,
        secrets: Optional[Secrets] = None,
        margin_mode: Optional[MarginMode] = None,
    ) -> None:
        first_inst = next(iter(broker.instruments.values()))
        eff_mode = margin_mode or first_inst.margin_mode
        cfg = exchange_cfg or _DummyExchangeCfg(name=first_inst.exchange, margin_mode=eff_mode)
        sec = secrets or Secrets(api_key="", secret="", sandbox=True)
        super().__init__(cfg, sec, sandbox=True)
        self.id = first_inst.exchange
        self._margin_mode = eff_mode
        self._broker = broker
        self._markets_loaded = False

    @property
    def margin_mode(self) -> MarginMode:
        return self._margin_mode

    @property
    def broker(self) -> SimulatedBroker:
        return self._broker

    # -- 生命周期 ---------------------------------------------------------- #

    async def load_markets(self) -> None:
        if self._markets_loaded:
            return
        for sym, inst in self._broker.instruments.items():
            self._precision_cache[sym] = inst.precision
        self._markets_loaded = True

    async def close(self) -> None:
        return None

    # -- 元数据 ------------------------------------------------------------ #

    async def market_precision(self, symbol: str) -> MarketPrecision:
        if not self._markets_loaded:
            raise GridExchangeError(self.id, "market_precision", "尚未调用 load_markets()")
        if symbol not in self._precision_cache:
            raise GridExchangeError(self.id, "market_precision", f"未知标的: {symbol}")
        return self._precision_cache[symbol]

    # -- 行情与账户 -------------------------------------------------------- #

    async def fetch_ticker(self, symbol: str) -> Ticker:
        px = self._broker.last_prices.get(symbol)
        if px is None:
            raise GridExchangeError(self.id, "fetch_ticker", f"尚无 {symbol} 行情数据")
        bid, ask = self._broker._bbo(px)
        return Ticker(
            symbol=symbol,
            last=px,
            bid=bid,
            ask=ask,
            timestamp=self._broker.now_ts,
        )

    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        if currency is not None:
            bal = self._broker._balance(currency)
            return {
                currency: Balance(
                    currency=bal.currency,
                    free=bal.free,
                    used=bal.used,
                    total=bal.total,
                    debt=bal.debt,
                )
            }
        return {
            ccy: Balance(
                currency=b.currency,
                free=b.free,
                used=b.used,
                total=b.total,
                debt=b.debt,
            )
            for ccy, b in self._broker.balances.items()
        }

    # -- 订单 -------------------------------------------------------------- #

    async def create_order(self, req: OrderRequest) -> OrderResult:
        return self._broker.submit_order(req)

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
        return self._broker.submit_stop_market_order(
            symbol,
            side,
            qty,
            stop_price,
            reduce_only=reduce_only,
            client_id=client_id,
        )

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
        """Stop-Limit 条件单（触发后按限价委托）。

        ``ExecutionRunner`` 默认用 ``stop_limit`` 挂止损；回测必须实现它才能
        端到端验证实盘执行路径（审计 P1-3）。
        """
        return self._broker.submit_stop_limit_order(
            symbol,
            side,
            qty,
            price,
            stop_price,
            reduce_only=reduce_only,
            client_id=client_id,
        )

    async def create_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        """市价单（紧急平仓路径）。"""
        return self._broker.submit_market_order(
            symbol,
            side,
            qty,
            reduce_only=reduce_only,
            client_id=client_id,
        )

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        return self._broker.cancel_order(order_id, symbol)

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        order = self._broker.orders.get(order_id)
        if order is None or order.symbol != symbol:
            raise GridExchangeError(self.id, "fetch_order", f"订单不存在: {order_id}")
        return self._broker._to_order_result(order)

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        return self._broker.get_open_orders(symbol)

    async def fetch_my_trades(
        self,
        symbol: str,
        since: Optional[int] = None,
    ) -> List[Fill]:
        return [
            f for f in self._broker.fills
            if f.symbol == symbol and (since is None or (f.timestamp or 0) >= since)
        ]

    # -- 借贷 -------------------------------------------------------------- #

    async def margin_borrow(
        self,
        currency: str,
        amount: Decimal,
        symbol: Optional[str] = None,
    ) -> None:
        if amount <= ZERO:
            return
        bal = self._broker._balance(currency)
        bal.free += amount
        bal.total += amount
        bal.debt += amount

    async def margin_repay(
        self,
        currency: str,
        amount: Decimal,
        symbol: Optional[str] = None,
    ) -> None:
        if amount <= ZERO:
            return
        bal = self._broker._balance(currency)
        repay = min(amount, bal.debt, bal.free)
        bal.free -= repay
        bal.total -= repay
        bal.debt -= repay

    async def fetch_margin_info(self, symbol: str) -> MarginInfo:
        return self._broker.get_margin_info(symbol)

    async def fetch_borrow_interest(self, symbol: str) -> List[InterestRecord]:
        inst = self._broker._inst(symbol)
        ccys = {c for c in (inst.base_currency, inst.quote_currency, inst.settle_currency) if c}
        return [r for r in self._broker.interest_records if r.currency in ccys]

    async def prepare_margin(self, symbol: str, mode: MarginMode, leverage: int) -> None:
        if mode is MarginMode.SPOT:
            return
        inst = self._broker._inst(symbol)
        inst.margin_mode = mode
        inst.leverage = Decimal(leverage)

    # -- 合约扩展 ---------------------------------------------------------- #

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        out: List[Position] = []
        for sym, inst in self._broker.instruments.items():
            if not inst.is_futures:
                continue
            if symbol is not None and sym != symbol:
                continue
            pos = self._broker.get_position(sym)
            if pos is not None:
                out.append(pos)
        return out

    async def fetch_funding_rate(self, symbol: str) -> FundingRate:
        inst = self._broker._inst(symbol)
        if not inst.is_futures:
            raise GridNotSupported(self.id, "fetch_funding_rate", "现货无资金费率")
        return self._broker.get_funding_rate(symbol)

    # -- WebSocket --------------------------------------------------------- #

    async def watch_ticker(self, symbol: str) -> Ticker:
        raise GridNotSupported(self.id, "watch_ticker", "回测适配器不支持 WebSocket")

    async def watch_orders(self, symbol: str) -> List[OrderResult]:
        raise GridNotSupported(self.id, "watch_orders", "回测适配器不支持 WebSocket")
