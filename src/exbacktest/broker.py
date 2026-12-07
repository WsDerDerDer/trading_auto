# -*- coding: utf-8 -*-
"""仿真交易所撮合与账务核心（SimulatedBroker）。

设计目标：
1. 纯 ``Decimal`` 账务，精确对齐 ``exexec`` 的精度量化、最小下单量/名义额、
   ``post_only`` 拒单与 ``OrderStatus`` 状态机；
2. 严谨的现货资金冻结/解冻、线性/反向永续合约保证金、未实现盈亏、
   资金费率结算（尊重 ``funding_interval_hours``）与强平判定；
3. 支持 ``TOUCH`` / ``STRICT_CROSS`` 限价撮合、K 线内部路径、成交量参与率上限、
   价差与滑点模拟、以及 FIFO 完整回合（RoundTrip）归因。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Deque, Dict, List, Optional, Tuple

from exexec.exchanges.base import GridOrderRejected
from exexec.exchanges.common import (
    check_min_amount,
    check_min_notional,
    floor_to_step,
    quantize_order,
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
    OrderStatus,
    Position,
    Side,
)

from .models import (
    BacktestConfig,
    Bar,
    FundingEvent,
    InstrumentConfig,
    IntraBarPath,
    LimitFillMode,
    LiquidationEvent,
    MarketFillTiming,
    RoundTrip,
)

__all__ = ["SimulatedBroker"]

ONE = Decimal("1")
BPS_DIVISOR = Decimal("10000")


@dataclass
class _SimOrder:
    order_id: str
    client_id: Optional[str]
    symbol: str
    side: Side
    order_type: str  # "limit" | "market" | "market_capped" | "stop_market" | "stop_limit"
    price: Decimal
    amount: Decimal
    filled: Decimal
    remaining: Decimal
    post_only: bool
    reduce_only: bool
    status: OrderStatus
    created_ts: int
    updated_ts: int
    avg_price: Optional[Decimal] = None
    fee_cost: Decimal = ZERO
    fee_currency: str = "USDT"
    reserved_currency: Optional[str] = None
    reserved_amount: Decimal = ZERO
    stop_price: Optional[Decimal] = None


@dataclass
class _PositionState:
    symbol: str
    signed_contracts: Decimal = ZERO  # >0 多, <0 空
    entry_price: Decimal = ZERO
    realized_pnl: Decimal = ZERO


@dataclass
class _Lot:
    ts: int
    side: Side
    price: Decimal
    qty: Decimal
    fee_per_unit: Decimal


class SimulatedBroker:
    """单/多标的通用回测撮合与账务引擎。"""

    def __init__(
        self,
        instruments: Dict[str, InstrumentConfig],
        config: Optional[BacktestConfig] = None,
        funding_events: Optional[Dict[str, List[FundingEvent]]] = None,
    ) -> None:
        if not instruments:
            raise ValueError("instruments 不能为空")
        self.instruments: Dict[str, InstrumentConfig] = dict(instruments)
        self.config: BacktestConfig = config or BacktestConfig()
        self.funding_events: Dict[str, List[FundingEvent]] = {
            sym: sorted(evts, key=lambda e: e.ts)
            for sym, evts in (funding_events or {}).items()
        }
        self._funding_cursor: Dict[str, int] = {sym: 0 for sym in self.instruments}

        self.now_ts: int = 0
        self.last_bars: Dict[str, Bar] = {}
        self.last_prices: Dict[str, Decimal] = {}

        # 账户余额（按币种）
        self.balances: Dict[str, Balance] = {}
        if self.config.initial_balances:
            for ccy, amt in self.config.initial_balances.items():
                self.balances[ccy] = Balance(currency=ccy, free=amt, used=ZERO, total=amt)
        else:
            q = self.config.quote_currency
            self.balances[q] = Balance(
                currency=q,
                free=self.config.initial_cash,
                used=ZERO,
                total=self.config.initial_cash,
            )

        # 合约持仓
        self.positions: Dict[str, _PositionState] = {
            sym: _PositionState(symbol=sym)
            for sym, inst in self.instruments.items()
            if inst.is_futures
        }

        # 订单与成交
        self._order_seq: int = 0
        self._trade_seq: int = 0
        self.orders: Dict[str, _SimOrder] = {}
        self._pending_market_orders: List[str] = []
        self.fills: List[Fill] = []
        self.round_trips: List[RoundTrip] = []
        self.liquidations: List[LiquidationEvent] = []
        self.interest_records: List[InterestRecord] = []
        self._last_interest_ts: int = 0
        self._lots: Dict[str, Deque[_Lot]] = {sym: deque() for sym in self.instruments}

        # 统计累计
        self.total_fees_quote: Decimal = ZERO
        self.total_funding_quote: Decimal = ZERO
        self.total_slippage_quote: Decimal = ZERO
        self.turnover_quote: Decimal = ZERO
        self.realized_pnl_total: Decimal = ZERO

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #

    def _inst(self, symbol: str) -> InstrumentConfig:
        if symbol not in self.instruments:
            raise KeyError(f"未知回测标的: {symbol!r}")
        return self.instruments[symbol]

    def _balance(self, currency: str) -> Balance:
        if currency not in self.balances:
            self.balances[currency] = Balance(currency=currency)
        return self.balances[currency]

    def _next_order_id(self) -> str:
        self._order_seq += 1
        return f"bt_ord_{self._order_seq}"

    def _next_trade_id(self) -> str:
        self._trade_seq += 1
        return f"bt_trd_{self._trade_seq}"

    def _notional(self, contracts: Decimal, price: Decimal, inst: InstrumentConfig) -> Decimal:
        if price <= ZERO or contracts == ZERO:
            return ZERO
        qty = abs(contracts) * inst.precision.contract_size
        if inst.is_inverse:
            return qty / price
        return qty * price

    def _unrealized_pnl(
        self,
        signed_contracts: Decimal,
        entry_price: Decimal,
        mark_price: Decimal,
        inst: InstrumentConfig,
    ) -> Decimal:
        if signed_contracts == ZERO or entry_price <= ZERO or mark_price <= ZERO:
            return ZERO
        qty = signed_contracts * inst.precision.contract_size
        if inst.is_inverse:
            return qty * (ONE / entry_price - ONE / mark_price)
        return qty * (mark_price - entry_price)

    def _bbo(self, ref_price: Decimal) -> Tuple[Decimal, Decimal]:
        half_spread = self.config.fill_config.spread_bp / (Decimal("2") * BPS_DIVISOR)
        bid = ref_price * (ONE - half_spread)
        ask = ref_price * (ONE + half_spread)
        return bid, ask

    def _taker_exec_price(self, side: Side, ref_price: Decimal) -> Decimal:
        bid, ask = self._bbo(ref_price)
        slip = self.config.fill_config.taker_slippage_bp / BPS_DIVISOR
        if side is Side.BUY:
            return ask * (ONE + slip)
        return bid * (ONE - slip)

    def _max_fee_rate(self) -> Decimal:
        return max(self.config.fee_schedule.maker_rate, self.config.fee_schedule.taker_rate, ZERO)

    def _to_order_result(self, o: _SimOrder) -> OrderResult:
        return OrderResult(
            id=o.order_id,
            client_id=o.client_id,
            status=o.status,
            side=o.side,
            price=o.price,
            amount=o.amount,
            filled=o.filled,
            remaining=o.remaining,
            avg_price=o.avg_price,
            stop_price=o.stop_price,
            fee_cost=o.fee_cost if o.filled > ZERO else None,
            fee_currency=o.fee_currency if o.filled > ZERO else None,
            timestamp=o.updated_ts,
        )

    # ------------------------------------------------------------------ #
    # 下单与撤单
    # ------------------------------------------------------------------ #

    def submit_order(self, req: OrderRequest) -> OrderResult:
        """提交限价单（完全对齐 ``ExchangeAdapter.create_order`` 契约）。"""
        inst = self._inst(req.symbol)
        # 检查 client_id 幂等冲突（同 OPEN 订单不可重复）
        if req.client_id:
            for existing in self.orders.values():
                if existing.client_id == req.client_id and existing.status is OrderStatus.OPEN:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"重复的 client_id={req.client_id}",
                        payload={"reason": "duplicate_client_id"},
                    )

        q_price, q_qty = quantize_order(req.price, req.qty, inst.precision)
        if not check_min_amount(q_qty, inst.precision.min_amount):
            raise GridOrderRejected(
                inst.exchange,
                "create_order",
                f"数量 {q_qty} 低于最小下单量 {inst.precision.min_amount}",
                payload={"reason": "min_amount"},
            )
        if not inst.is_futures:
            if not check_min_notional(q_price, q_qty, inst.precision.min_notional):
                raise GridOrderRejected(
                    inst.exchange,
                    "create_order",
                    f"名义金额 {q_price * q_qty} 低于最小名义额 {inst.precision.min_notional}",
                    payload={"reason": "min_notional"},
                )
        elif inst.precision.min_notional is not None:
            actual_notional = (
                q_qty * inst.precision.contract_size
                if inst.is_inverse
                else q_qty * inst.precision.contract_size * q_price
            )
            if actual_notional < inst.precision.min_notional:
                raise GridOrderRejected(
                    inst.exchange,
                    "create_order",
                    f"名义金额 {actual_notional} 低于最小名义额 {inst.precision.min_notional}",
                    payload={"reason": "min_notional"},
                )

        ref_price = self.last_prices.get(req.symbol)
        if ref_price is not None and ref_price > ZERO:
            bid, ask = self._bbo(ref_price)
            crosses = (req.side is Side.BUY and q_price >= ask) or (
                req.side is Side.SELL and q_price <= bid
            )
            if req.post_only and crosses:
                raise GridOrderRejected(
                    inst.exchange,
                    "create_order",
                    f"post_only 订单会立即吃单: side={req.side.value}, price={q_price}, ref={ref_price}",
                    payload={"reason": "post_only"},
                )

        # 资金 / 保证金预检与冻结
        reserved_ccy: Optional[str] = None
        reserved_amt = ZERO
        if not inst.is_futures:
            if req.side is Side.BUY:
                reserved_ccy = inst.quote_currency or self.config.quote_currency
                reserved_amt = q_price * q_qty * (ONE + self._max_fee_rate())
                bal = self._balance(reserved_ccy)
                if bal.free < reserved_amt:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"可用 {reserved_ccy} 不足: need={reserved_amt}, free={bal.free}",
                        payload={"reason": "insufficient_funds"},
                    )
                bal.free -= reserved_amt
                bal.used += reserved_amt
            else:
                reserved_ccy = inst.base_currency or "BASE"
                reserved_amt = q_qty
                bal = self._balance(reserved_ccy)
                if bal.free < reserved_amt:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"可用 {reserved_ccy} 不足: need={reserved_amt}, free={bal.free}",
                        payload={"reason": "insufficient_funds"},
                    )
                bal.free -= reserved_amt
                bal.used += reserved_amt
        else:
            pos = self.positions[req.symbol]
            if req.reduce_only:
                if pos.signed_contracts == ZERO:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        "reduce_only 订单在空仓时被拒绝",
                        payload={"reason": "reduce_only"},
                    )
                if (pos.signed_contracts > ZERO and req.side is Side.BUY) or (
                    pos.signed_contracts < ZERO and req.side is Side.SELL
                ):
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        "reduce_only 订单方向与当前持仓同向",
                        payload={"reason": "reduce_only"},
                    )
            else:
                settle = inst.settle_currency or self.config.quote_currency
                avail = self._futures_available_margin(settle)
                notional = self._notional(q_qty, q_price, inst)
                req_im = notional / inst.leverage + notional * self._max_fee_rate()
                if avail < req_im:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"可用保证金不足: need={req_im}, avail={avail}",
                        payload={"reason": "insufficient_funds"},
                    )

        oid = self._next_order_id()
        order = _SimOrder(
            order_id=oid,
            client_id=req.client_id,
            symbol=req.symbol,
            side=req.side,
            order_type="limit",
            price=q_price,
            amount=q_qty,
            filled=ZERO,
            remaining=q_qty,
            post_only=req.post_only,
            reduce_only=req.reduce_only,
            status=OrderStatus.OPEN,
            created_ts=self.now_ts,
            updated_ts=self.now_ts,
            fee_currency=inst.settle_currency or self.config.quote_currency,
            reserved_currency=reserved_ccy,
            reserved_amount=reserved_amt,
        )
        self.orders[oid] = order

        # 若非 post_only 且在当前参考价上可立即吃单（Taker）
        if (
            not req.post_only
            and ref_price is not None
            and ref_price > ZERO
        ):
            bid, ask = self._bbo(ref_price)
            crosses = (req.side is Side.BUY and q_price >= ask) or (
                req.side is Side.SELL and q_price <= bid
            )
            if crosses:
                if self.config.fill_config.market_fill_timing is MarketFillTiming.CURRENT_CLOSE:
                    exec_px = self._taker_exec_price(req.side, ref_price)
                    # 限价单不得比限价更差成交
                    if req.side is Side.BUY:
                        exec_px = min(exec_px, q_price)
                    else:
                        exec_px = max(exec_px, q_price)
                    self._execute_fill(
                        order,
                        fill_qty=order.remaining,
                        fill_price=exec_px,
                        fee_rate=self.config.fee_schedule.taker_rate,
                        ts=self.now_ts,
                        slippage_ref=ref_price,
                    )
                else:
                    # 标记为待下一根开盘撮合
                    order.order_type = "market_capped"
                    self._pending_market_orders.append(oid)

        return self._to_order_result(order)

    def submit_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        reduce_only: bool = False,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        """提交市价单。"""
        inst = self._inst(symbol)
        if client_id:
            for existing in self.orders.values():
                if existing.client_id == client_id and existing.status is OrderStatus.OPEN:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"重复的 client_id={client_id}",
                        payload={"reason": "duplicate_client_id"},
                    )
        ref_price = self.last_prices.get(symbol)
        if ref_price is None or ref_price <= ZERO:
            raise GridOrderRejected(
                inst.exchange,
                "create_order",
                "尚无行情参考价，无法下市价单",
                payload={"reason": "no_market_price"},
            )
        _, q_qty = quantize_order(ref_price, qty, inst.precision)
        if not check_min_amount(q_qty, inst.precision.min_amount):
            raise GridOrderRejected(
                inst.exchange,
                "create_order",
                f"数量 {q_qty} 低于最小下单量 {inst.precision.min_amount}",
                payload={"reason": "min_amount"},
            )

        reserved_ccy: Optional[str] = None
        reserved_amt = ZERO
        est_px = self._taker_exec_price(side, ref_price)
        if not inst.is_futures:
            if side is Side.BUY:
                reserved_ccy = inst.quote_currency or self.config.quote_currency
                reserved_amt = est_px * q_qty * (ONE + self._max_fee_rate())
                bal = self._balance(reserved_ccy)
                if bal.free < reserved_amt:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"可用 {reserved_ccy} 不足: need={reserved_amt}, free={bal.free}",
                        payload={"reason": "insufficient_funds"},
                    )
                bal.free -= reserved_amt
                bal.used += reserved_amt
            else:
                reserved_ccy = inst.base_currency or "BASE"
                reserved_amt = q_qty
                bal = self._balance(reserved_ccy)
                if bal.free < reserved_amt:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"可用 {reserved_ccy} 不足: need={reserved_amt}, free={bal.free}",
                        payload={"reason": "insufficient_funds"},
                    )
                bal.free -= reserved_amt
                bal.used += reserved_amt
        else:
            pos = self.positions[symbol]
            if reduce_only:
                if pos.signed_contracts == ZERO or (
                    (pos.signed_contracts > ZERO and side is Side.BUY)
                    or (pos.signed_contracts < ZERO and side is Side.SELL)
                ):
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        "reduce_only 市价单无效",
                        payload={"reason": "reduce_only"},
                    )
            else:
                settle = inst.settle_currency or self.config.quote_currency
                avail = self._futures_available_margin(settle)
                notional = self._notional(q_qty, est_px, inst)
                req_im = notional / inst.leverage + notional * self._max_fee_rate()
                if avail < req_im:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"可用保证金不足: need={req_im}, avail={avail}",
                        payload={"reason": "insufficient_funds"},
                    )

        oid = self._next_order_id()
        order = _SimOrder(
            order_id=oid,
            client_id=client_id,
            symbol=symbol,
            side=side,
            order_type="market",
            price=est_px,
            amount=q_qty,
            filled=ZERO,
            remaining=q_qty,
            post_only=False,
            reduce_only=reduce_only,
            status=OrderStatus.OPEN,
            created_ts=self.now_ts,
            updated_ts=self.now_ts,
            fee_currency=inst.settle_currency or self.config.quote_currency,
            reserved_currency=reserved_ccy,
            reserved_amount=reserved_amt,
        )
        self.orders[oid] = order

        if self.config.fill_config.market_fill_timing is MarketFillTiming.CURRENT_CLOSE:
            self._execute_fill(
                order,
                fill_qty=order.remaining,
                fill_price=est_px,
                fee_rate=self.config.fee_schedule.taker_rate,
                ts=self.now_ts,
                slippage_ref=ref_price,
            )
        else:
            self._pending_market_orders.append(oid)

        return self._to_order_result(order)

    def submit_stop_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        """提交交易所原生 Stop-Market 条件单（触发后按市价成交）。"""
        inst = self._inst(symbol)
        if client_id:
            for existing in self.orders.values():
                if existing.client_id == client_id and existing.status is OrderStatus.OPEN:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"重复的 client_id={client_id}",
                        payload={"reason": "duplicate_client_id"},
                    )
        q_stop, q_qty = quantize_order(stop_price, qty, inst.precision)
        if q_stop <= ZERO:
            raise GridOrderRejected(
                inst.exchange,
                "create_order",
                f"无效止损触发价: {q_stop}",
                payload={"reason": "invalid_stop_price"},
            )
        if not check_min_amount(q_qty, inst.precision.min_amount):
            raise GridOrderRejected(
                inst.exchange,
                "create_order",
                f"数量 {q_qty} 低于最小下单量 {inst.precision.min_amount}",
                payload={"reason": "min_amount"},
            )
        if inst.is_futures and reduce_only:
            pos = self.positions[symbol]
            if pos.signed_contracts == ZERO or (
                (pos.signed_contracts > ZERO and side is Side.BUY)
                or (pos.signed_contracts < ZERO and side is Side.SELL)
            ):
                raise GridOrderRejected(
                    inst.exchange,
                    "create_order",
                    "reduce_only 止损单无效",
                    payload={"reason": "reduce_only"},
                )

        oid = self._next_order_id()
        order = _SimOrder(
            order_id=oid,
            client_id=client_id,
            symbol=symbol,
            side=side,
            order_type="stop_market",
            price=q_stop,
            amount=q_qty,
            filled=ZERO,
            remaining=q_qty,
            post_only=False,
            reduce_only=reduce_only,
            status=OrderStatus.OPEN,
            created_ts=self.now_ts,
            updated_ts=self.now_ts,
            fee_currency=inst.settle_currency or self.config.quote_currency,
        )
        self.orders[oid] = order
        return self._to_order_result(order)

    def submit_stop_limit_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        price: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        """提交交易所原生 Stop-Limit 条件单（触发后按限价委托）。

        触发前不参与撮合；触发后转为同价位的普通限价单（``order_type`` 改为
        ``limit``），后续撮合逻辑与限价单一致。
        """
        inst = self._inst(symbol)
        if client_id:
            for existing in self.orders.values():
                if existing.client_id == client_id and existing.status is OrderStatus.OPEN:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"重复的 client_id={client_id}",
                        payload={"reason": "duplicate_client_id"},
                    )
        q_price, q_qty = quantize_order(price, qty, inst.precision)
        q_stop, _ = quantize_order(stop_price, qty, inst.precision)
        if q_price <= ZERO:
            raise GridOrderRejected(
                inst.exchange,
                "create_order",
                f"无效止损限价: {q_price}",
                payload={"reason": "invalid_price"},
            )
        if q_stop <= ZERO:
            raise GridOrderRejected(
                inst.exchange,
                "create_order",
                f"无效止损触发价: {q_stop}",
                payload={"reason": "invalid_stop_price"},
            )
        if not check_min_amount(q_qty, inst.precision.min_amount):
            raise GridOrderRejected(
                inst.exchange,
                "create_order",
                f"数量 {q_qty} 低于最小下单量 {inst.precision.min_amount}",
                payload={"reason": "min_amount"},
            )
        if inst.is_futures and reduce_only:
            pos = self.positions[symbol]
            if pos.signed_contracts == ZERO or (
                (pos.signed_contracts > ZERO and side is Side.BUY)
                or (pos.signed_contracts < ZERO and side is Side.SELL)
            ):
                raise GridOrderRejected(
                    inst.exchange,
                    "create_order",
                    "reduce_only 止损单无效",
                    payload={"reason": "reduce_only"},
                )

        oid = self._next_order_id()
        order = _SimOrder(
            order_id=oid,
            client_id=client_id,
            symbol=symbol,
            side=side,
            order_type="stop_limit",
            price=q_price,
            amount=q_qty,
            filled=ZERO,
            remaining=q_qty,
            post_only=False,
            reduce_only=reduce_only,
            status=OrderStatus.OPEN,
            created_ts=self.now_ts,
            updated_ts=self.now_ts,
            stop_price=q_stop,
            fee_currency=inst.settle_currency or self.config.quote_currency,
        )
        self.orders[oid] = order
        return self._to_order_result(order)

    def _trigger_stop_limits(self, sym: str, p_start: Decimal, p_end: Decimal) -> bool:
        """把区间 ``[p_start, p_end]`` 内被触发的 Stop-Limit 转为限价单。

        返回是否有订单被触发。判定口径与 :meth:`submit_stop_market_order` 一致：

        * SELL 止损：价格**触及或跌破**触发价即触发（``lo <= stop_px``），
          含跳空低开；
        * BUY 止损：价格**触及或涨破**触发价即触发（``hi >= stop_px``），
          含跳空高开。

        注意不能用无方向的 ``lo <= stop_px <= hi``：SELL 止损会在上行穿越时
        误触发，止损单挂出后第一根 bar 就会被市价平掉。
        """
        triggered_any = False
        lo, hi = (p_end, p_start) if p_end <= p_start else (p_start, p_end)
        for o in sorted(
            (
                o
                for o in self.orders.values()
                if o.symbol == sym
                and o.status is OrderStatus.OPEN
                and o.order_type == "stop_limit"
            ),
            key=lambda o: o.created_ts,
        ):
            stop_px = o.stop_price if o.stop_price is not None else o.price
            if stop_px is None or stop_px <= ZERO:
                continue
            hit = lo <= stop_px if o.side is Side.SELL else hi >= stop_px
            if not hit:
                continue
            o.order_type = "limit"
            o.updated_ts = self.now_ts
            triggered_any = True
        return triggered_any

    def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        """幂等撤单。"""
        order = self.orders.get(order_id)
        if order is None or order.symbol != symbol:
            return OrderResult(
                id=order_id,
                client_id=None,
                status=OrderStatus.CANCELED,
                side=Side.BUY,
                price=None,
                amount=ZERO,
                filled=ZERO,
                remaining=ZERO,
                timestamp=self.now_ts,
            )
        if order.status is OrderStatus.OPEN:
            self._release_reservation(order)
            order.status = OrderStatus.CANCELED
            order.updated_ts = self.now_ts
        return self._to_order_result(order)

    def cancel_all(self, symbol: Optional[str] = None) -> List[OrderResult]:
        results: List[OrderResult] = []
        for order in list(self.orders.values()):
            if order.status is OrderStatus.OPEN and (symbol is None or order.symbol == symbol):
                results.append(self.cancel_order(order.order_id, order.symbol))
        return results

    def _release_reservation(self, order: _SimOrder) -> None:
        if order.reserved_currency and order.reserved_amount > ZERO:
            bal = self._balance(order.reserved_currency)
            rel = min(bal.used, order.reserved_amount)
            bal.used -= rel
            bal.free = bal.total - bal.used
            order.reserved_amount = ZERO

    # ------------------------------------------------------------------ #
    # 撮合与 K 线推进
    # ------------------------------------------------------------------ #

    def step_bar(self, bar: Bar) -> List[Fill]:
        """推进单根已收盘 K 线：借币计息 -> 资金费率 -> 市价/跳空/限价撮合 -> 强平检查 -> 更新参考价。"""
        sym = bar.symbol
        inst = self._inst(sym)
        prev_ts = self.now_ts
        self.now_ts = bar.ts

        new_fills: List[Fill] = []

        # 0. 现货杠杆借币计息
        if self.config.borrow_rate_hourly > ZERO and prev_ts > 0 and bar.ts > prev_ts:
            self._accrue_borrow_interest(bar.ts, prev_ts)

        # 1. 资金费率结算（在 bar 时间点前到期的全部结算事件）
        if inst.is_futures:
            self._process_funding(sym, bar)

        # 2. 处理 next_open 排队的市价单
        if self._pending_market_orders:
            remaining_pending: List[str] = []
            for oid in self._pending_market_orders:
                ord_obj = self.orders.get(oid)
                if ord_obj is None or ord_obj.status is not OrderStatus.OPEN:
                    continue
                if ord_obj.symbol != sym:
                    remaining_pending.append(oid)
                    continue
                exec_px = self._taker_exec_price(ord_obj.side, bar.open)
                if ord_obj.order_type == "market_capped":
                    if ord_obj.side is Side.BUY and exec_px > ord_obj.price:
                        # 价格跳高超过限价，转为普通挂单等待后续路径
                        ord_obj.order_type = "limit"
                        continue
                    if ord_obj.side is Side.SELL and exec_px < ord_obj.price:
                        ord_obj.order_type = "limit"
                        continue
                f = self._execute_fill(
                    ord_obj,
                    fill_qty=ord_obj.remaining,
                    fill_price=exec_px,
                    fee_rate=self.config.fee_schedule.taker_rate,
                    ts=bar.ts,
                    slippage_ref=bar.open,
                )
                if f is not None:
                    new_fills.append(f)
            self._pending_market_orders = remaining_pending

        # 3. 限价挂单撮合（仅在 bar 推进之前就已经处于 OPEN 的挂单）
        bar_filled_qty = ZERO
        vol_cap: Optional[Decimal] = None
        if self.config.fill_config.volume_participation_cap is not None:
            vol_cap = bar.volume * self.config.fill_config.volume_participation_cap

        # 3a. 先处理开盘跳空已穿过的限价单与 Stop-Market 条件单（按 bar.open 成交）
        self._trigger_stop_limits(sym, bar.open, bar.open)
        open_stop_orders = [
            o for o in self.orders.values()
            if o.symbol == sym and o.status is OrderStatus.OPEN and o.order_type == "stop_market"
        ]
        for o in sorted(open_stop_orders, key=lambda o: o.created_ts):
            gap_hit = (
                (o.side is Side.SELL and bar.open <= o.price)
                or (o.side is Side.BUY and bar.open >= o.price)
            )
            if gap_hit:
                exec_px = self._taker_exec_price(o.side, bar.open)
                f = self._execute_fill(
                    o,
                    fill_qty=o.remaining,
                    fill_price=exec_px,
                    fee_rate=self.config.fee_schedule.taker_rate,
                    ts=bar.ts,
                    slippage_ref=bar.open,
                )
                if f is not None:
                    new_fills.append(f)

        strict = self.config.fill_config.limit_fill_mode is LimitFillMode.STRICT_CROSS
        open_limit_orders = [
            o for o in self.orders.values()
            if o.symbol == sym and o.status is OrderStatus.OPEN and o.order_type == "limit"
        ]
        gap_buys = sorted(
            (
                o for o in open_limit_orders
                if o.side is Side.BUY and (o.price > bar.open if strict else o.price >= bar.open)
            ),
            key=lambda o: (-o.price, o.created_ts),
        )
        for o in gap_buys:
            qty_to_fill = o.remaining
            if vol_cap is not None:
                avail_vol = max(ZERO, vol_cap - bar_filled_qty)
                if avail_vol <= ZERO:
                    break
                qty_to_fill = min(qty_to_fill, avail_vol)
            f = self._execute_fill(
                o,
                fill_qty=qty_to_fill,
                fill_price=bar.open,
                fee_rate=self.config.fee_schedule.maker_rate,
                ts=bar.ts,
            )
            if f is not None:
                new_fills.append(f)
                bar_filled_qty += f.amount

        gap_sells = sorted(
            (
                o for o in open_limit_orders
                if o.side is Side.SELL and (o.price < bar.open if strict else o.price <= bar.open)
            ),
            key=lambda o: (o.price, o.created_ts),
        )
        for o in gap_sells:
            qty_to_fill = o.remaining
            if vol_cap is not None:
                avail_vol = max(ZERO, vol_cap - bar_filled_qty)
                if avail_vol <= ZERO:
                    break
                qty_to_fill = min(qty_to_fill, avail_vol)
            f = self._execute_fill(
                o,
                fill_qty=qty_to_fill,
                fill_price=bar.open,
                fee_rate=self.config.fee_schedule.maker_rate,
                ts=bar.ts,
            )
            if f is not None:
                new_fills.append(f)
                bar_filled_qty += f.amount

        segments = self._bar_segments(bar)
        for p_start, p_end in segments:
            # Stop-Limit 触发后转为限价单，与本段限价撮合一起处理。
            self._trigger_stop_limits(sym, p_start, p_end)
            open_orders = [
                o for o in self.orders.values()
                if o.symbol == sym and o.status is OrderStatus.OPEN and o.order_type == "limit"
            ]
            open_stops = [
                o for o in self.orders.values()
                if o.symbol == sym and o.status is OrderStatus.OPEN and o.order_type == "stop_market"
            ]
            has_pending_stop_limits = any(
                o.symbol == sym
                and o.status is OrderStatus.OPEN
                and o.order_type == "stop_limit"
                for o in self.orders.values()
            )
            # 未触发的 Stop-Limit 也必须让循环继续：否则后续段里的触发判定
            # 永远得不到执行（早期 break 会漏掉止损）。
            if not open_orders and not open_stops and not has_pending_stop_limits:
                break
            if p_end <= p_start:
                # 下行段：先检查卖出 Stop-Market 止损，再撮合高价买单
                for o in sorted(
                    (o for o in open_stops if o.side is Side.SELL),
                    key=lambda o: (-o.price, o.created_ts),
                ):
                    if p_start <= o.price or p_end <= o.price:
                        trig_px = min(o.price, p_start)
                        exec_px = self._taker_exec_price(Side.SELL, trig_px)
                        f = self._execute_fill(
                            o,
                            fill_qty=o.remaining,
                            fill_price=exec_px,
                            fee_rate=self.config.fee_schedule.taker_rate,
                            ts=bar.ts,
                            slippage_ref=trig_px,
                        )
                        if f is not None:
                            new_fills.append(f)
                # 下行段：先撮合高价买单
                buy_candidates = sorted(
                    (o for o in open_orders if o.side is Side.BUY),
                    key=lambda o: (-o.price, o.created_ts),
                )
                for o in buy_candidates:
                    if not self._limit_triggered(o.side, o.price, p_start, p_end):
                        continue
                    qty_to_fill = o.remaining
                    if vol_cap is not None:
                        avail_vol = max(ZERO, vol_cap - bar_filled_qty)
                        if avail_vol <= ZERO:
                            break
                        qty_to_fill = min(qty_to_fill, avail_vol)
                    fill_px = min(o.price, p_start)  # 跳空低开按更优开盘/起点价成交
                    f = self._execute_fill(
                        o,
                        fill_qty=qty_to_fill,
                        fill_price=fill_px,
                        fee_rate=self.config.fee_schedule.maker_rate,
                        ts=bar.ts,
                    )
                    if f is not None:
                        new_fills.append(f)
                        bar_filled_qty += f.amount
            if p_end >= p_start:
                # 上行段：先检查买入 Stop-Market 止损，再撮合低价卖单
                for o in sorted(
                    (o for o in open_stops if o.side is Side.BUY),
                    key=lambda o: (o.price, o.created_ts),
                ):
                    if p_start >= o.price or p_end >= o.price:
                        trig_px = max(o.price, p_start)
                        exec_px = self._taker_exec_price(Side.BUY, trig_px)
                        f = self._execute_fill(
                            o,
                            fill_qty=o.remaining,
                            fill_price=exec_px,
                            fee_rate=self.config.fee_schedule.taker_rate,
                            ts=bar.ts,
                            slippage_ref=trig_px,
                        )
                        if f is not None:
                            new_fills.append(f)
                # 上行段：先撮合低价卖单
                sell_candidates = sorted(
                    (o for o in open_orders if o.side is Side.SELL),
                    key=lambda o: (o.price, o.created_ts),
                )
                for o in sell_candidates:
                    if not self._limit_triggered(o.side, o.price, p_start, p_end):
                        continue
                    qty_to_fill = o.remaining
                    if vol_cap is not None:
                        avail_vol = max(ZERO, vol_cap - bar_filled_qty)
                        if avail_vol <= ZERO:
                            break
                        qty_to_fill = min(qty_to_fill, avail_vol)
                    fill_px = max(o.price, p_start)  # 跳空高开按更优起点价成交
                    f = self._execute_fill(
                        o,
                        fill_qty=qty_to_fill,
                        fill_price=fill_px,
                        fee_rate=self.config.fee_schedule.maker_rate,
                        ts=bar.ts,
                    )
                    if f is not None:
                        new_fills.append(f)
                        bar_filled_qty += f.amount

        # 4. 强平检查（合约）
        if inst.is_futures and self.config.check_liquidation:
            self._check_liquidation(sym, bar)

        # 5. 更新最新行情
        self.last_bars[sym] = bar
        self.last_prices[sym] = bar.close
        return new_fills

    def _bar_segments(self, bar: Bar) -> List[Tuple[Decimal, Decimal]]:
        path = self.config.fill_config.intra_bar_path
        o, h, l, c = bar.open, bar.high, bar.low, bar.close
        if path is IntraBarPath.OHLC:
            return [(o, h), (h, l), (l, c)]
        if path is IntraBarPath.OLHC:
            return [(o, l), (l, h), (h, c)]
        if path is IntraBarPath.PESSIMISTIC:
            pos = self.positions.get(bar.symbol)
            if pos is not None and pos.signed_contracts < ZERO:
                return [(o, h), (h, l), (l, c)]
            return [(o, l), (l, h), (h, c)]
        # HEURISTIC
        if c >= o:
            return [(o, l), (l, h), (h, c)]
        return [(o, h), (h, l), (l, c)]

    def _limit_triggered(
        self,
        side: Side,
        limit_price: Decimal,
        p_start: Decimal,
        p_end: Decimal,
    ) -> bool:
        strict = self.config.fill_config.limit_fill_mode is LimitFillMode.STRICT_CROSS
        if side is Side.BUY:
            if p_start < limit_price:
                return True  # 跳空已穿过
            return (p_end < limit_price) if strict else (p_end <= limit_price)
        else:
            if p_start > limit_price:
                return True
            return (p_end > limit_price) if strict else (p_end >= limit_price)

    # ------------------------------------------------------------------ #
    # 成交记账与 FIFO 回合归因
    # ------------------------------------------------------------------ #

    def _execute_fill(
        self,
        order: _SimOrder,
        *,
        fill_qty: Decimal,
        fill_price: Decimal,
        fee_rate: Decimal,
        ts: int,
        slippage_ref: Optional[Decimal] = None,
    ) -> Optional[Fill]:
        if fill_qty <= ZERO or order.remaining <= ZERO:
            return None
        fill_qty = min(fill_qty, order.remaining)
        inst = self._inst(order.symbol)

        # reduce_only 保护：不允许超仓
        if inst.is_futures and order.reduce_only:
            pos = self.positions[order.symbol]
            if pos.signed_contracts == ZERO:
                self.cancel_order(order.order_id, order.symbol)
                return None
            fill_qty = min(fill_qty, abs(pos.signed_contracts))

        # 纯现货买单跳空高开保护：实际扣款不得超过可用+本单冻结资金
        if not inst.is_futures and order.side is Side.BUY and inst.margin_mode is MarginMode.SPOT:
            quote_ccy = inst.quote_currency or self.config.quote_currency
            q_bal = self._balance(quote_ccy)
            rel_est = (
                order.reserved_amount
                if order.remaining == fill_qty
                else min(order.reserved_amount, order.reserved_amount * (fill_qty / order.remaining))
            )
            max_spendable = q_bal.free + min(rel_est, q_bal.used)
            unit_cost = fill_price * (ONE + fee_rate)
            if unit_cost > ZERO and fill_qty * unit_cost > max_spendable:
                capped_qty = floor_to_step(max_spendable / unit_cost, inst.precision.amount_step)
                if capped_qty <= ZERO:
                    self.cancel_order(order.order_id, order.symbol)
                    return None
                fill_qty = min(fill_qty, capped_qty)

        notional = self._notional(fill_qty, fill_price, inst)
        fee = notional * fee_rate
        fee_ccy = inst.settle_currency or self.config.quote_currency

        if slippage_ref is not None and slippage_ref > ZERO:
            slip_cost = abs(fill_price - slippage_ref) * fill_qty * inst.precision.contract_size
            if inst.is_inverse:
                slip_cost = abs(ONE / fill_price - ONE / slippage_ref) * fill_qty * inst.precision.contract_size
            self.total_slippage_quote += slip_cost

        self.total_fees_quote += fee
        self.turnover_quote += notional

        if not inst.is_futures:
            self._apply_spot_fill(order, fill_qty, fill_price, fee, inst, ts)
        else:
            self._apply_futures_fill(order, fill_qty, fill_price, fee, inst, ts)

        # 更新订单状态
        prev_filled = order.filled
        order.filled += fill_qty
        order.remaining -= fill_qty
        if order.avg_price is None:
            order.avg_price = fill_price
        else:
            order.avg_price = (order.avg_price * prev_filled + fill_price * fill_qty) / order.filled
        order.fee_cost += fee
        order.updated_ts = ts
        if order.remaining <= ZERO:
            order.remaining = ZERO
            order.status = OrderStatus.CLOSED
            self._release_reservation(order)

        fill = Fill(
            trade_id=self._next_trade_id(),
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            price=fill_price,
            amount=fill_qty,
            fee_cost=fee,
            fee_currency=fee_ccy,
            timestamp=ts,
        )
        self.fills.append(fill)
        return fill

    def _apply_spot_fill(
        self,
        order: _SimOrder,
        fill_qty: Decimal,
        fill_price: Decimal,
        fee: Decimal,
        inst: InstrumentConfig,
        ts: int,
    ) -> None:
        base_ccy = inst.base_currency or "BASE"
        quote_ccy = inst.quote_currency or self.config.quote_currency
        b_bal = self._balance(base_ccy)
        q_bal = self._balance(quote_ccy)

        if order.side is Side.BUY:
            cost = fill_qty * fill_price + fee
            # 按比例释放冻结资金
            if order.remaining == fill_qty:
                rel = order.reserved_amount
            else:
                rel = min(
                    order.reserved_amount,
                    order.reserved_amount * (fill_qty / order.remaining),
                )
            rel = min(rel, q_bal.used)
            order.reserved_amount -= rel
            q_bal.used -= rel
            q_bal.total -= cost
            q_bal.free = q_bal.total - q_bal.used

            b_bal.free += fill_qty
            b_bal.total += fill_qty
            self._record_spot_lot(order.symbol, Side.BUY, fill_qty, fill_price, fee, ts)
        else:
            proceeds = fill_qty * fill_price - fee
            rel = min(fill_qty, order.reserved_amount, b_bal.used)
            order.reserved_amount -= rel
            b_bal.used -= rel
            b_bal.total -= fill_qty
            b_bal.free = b_bal.total - b_bal.used

            q_bal.free += proceeds
            q_bal.total += proceeds
            self._record_spot_lot(order.symbol, Side.SELL, fill_qty, fill_price, fee, ts)

    def _record_spot_lot(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        price: Decimal,
        fee: Decimal,
        ts: int,
    ) -> None:
        lots = self._lots[symbol]
        fee_per_unit = fee / qty if qty > ZERO else ZERO
        if side is Side.BUY:
            lots.append(_Lot(ts=ts, side=Side.BUY, price=price, qty=qty, fee_per_unit=fee_per_unit))
            return
        rem = qty
        while rem > ZERO and lots:
            lot = lots[0]
            matched = min(rem, lot.qty)
            gross = (price - lot.price) * matched
            fees = (lot.fee_per_unit + fee_per_unit) * matched
            net = gross - fees
            self.realized_pnl_total += net
            self.round_trips.append(
                RoundTrip(
                    symbol=symbol,
                    side=Side.BUY,
                    entry_ts=lot.ts,
                    exit_ts=ts,
                    entry_price=lot.price,
                    exit_price=price,
                    qty=matched,
                    gross_pnl=gross,
                    fees=fees,
                    net_pnl=net,
                )
            )
            lot.qty -= matched
            rem -= matched
            if lot.qty <= ZERO:
                lots.popleft()

    def _apply_futures_fill(
        self,
        order: _SimOrder,
        fill_qty: Decimal,
        fill_price: Decimal,
        fee: Decimal,
        inst: InstrumentConfig,
        ts: int,
    ) -> None:
        pos = self.positions[order.symbol]
        settle = inst.settle_currency or self.config.quote_currency
        bal = self._balance(settle)

        # 先扣手续费
        bal.total -= fee
        bal.free = bal.total - bal.used

        signed_delta = fill_qty if order.side is Side.BUY else -fill_qty
        fee_per_unit = fee / fill_qty if fill_qty > ZERO else ZERO
        lots = self._lots[order.symbol]

        if pos.signed_contracts == ZERO or (pos.signed_contracts * signed_delta > ZERO):
            # 新开或加仓
            old_abs = abs(pos.signed_contracts)
            new_abs = old_abs + fill_qty
            if old_abs == ZERO:
                pos.entry_price = fill_price
            elif inst.is_inverse:
                denom = (old_abs / pos.entry_price) + (fill_qty / fill_price)
                pos.entry_price = new_abs / denom
            else:
                pos.entry_price = (old_abs * pos.entry_price + fill_qty * fill_price) / new_abs
            pos.signed_contracts += signed_delta
            lots.append(_Lot(ts=ts, side=order.side, price=fill_price, qty=fill_qty, fee_per_unit=fee_per_unit))
        else:
            # 减仓 / 平仓 / 反手
            close_qty = min(abs(pos.signed_contracts), fill_qty)
            closed_signed = close_qty if pos.signed_contracts > ZERO else -close_qty
            realized = self._unrealized_pnl(closed_signed, pos.entry_price, fill_price, inst)
            pos.realized_pnl += realized
            self.realized_pnl_total += realized
            bal.total += realized
            bal.free = bal.total - bal.used

            # FIFO RoundTrip
            rem = close_qty
            while rem > ZERO and lots:
                lot = lots[0]
                matched = min(rem, lot.qty)
                lot_signed = matched if lot.side is Side.BUY else -matched
                gross = self._unrealized_pnl(lot_signed, lot.price, fill_price, inst)
                fees = (lot.fee_per_unit + fee_per_unit) * matched
                self.round_trips.append(
                    RoundTrip(
                        symbol=order.symbol,
                        side=lot.side,
                        entry_ts=lot.ts,
                        exit_ts=ts,
                        entry_price=lot.price,
                        exit_price=fill_price,
                        qty=matched,
                        gross_pnl=gross,
                        fees=fees,
                        net_pnl=gross - fees,
                    )
                )
                lot.qty -= matched
                rem -= matched
                if lot.qty <= ZERO:
                    lots.popleft()

            open_qty = fill_qty - close_qty
            if open_qty > ZERO:
                pos.signed_contracts = open_qty if signed_delta > ZERO else -open_qty
                pos.entry_price = fill_price
                lots.append(_Lot(ts=ts, side=order.side, price=fill_price, qty=open_qty, fee_per_unit=fee_per_unit))
            else:
                pos.signed_contracts += signed_delta
                if pos.signed_contracts == ZERO:
                    pos.entry_price = ZERO

    # ------------------------------------------------------------------ #
    # 资金费率与强平
    # ------------------------------------------------------------------ #

    def _accrue_borrow_interest(self, cur_ts: int, prev_ts: int) -> None:
        if cur_ts <= self._last_interest_ts:
            return
        ref_prev = max(prev_ts, self._last_interest_ts)
        hours = Decimal(cur_ts - ref_prev) / Decimal("3600000")
        if hours <= ZERO:
            return
        rate = self.config.borrow_rate_hourly
        for ccy, bal in self.balances.items():
            if bal.debt > ZERO:
                interest = bal.debt * rate * hours
                if interest > ZERO:
                    bal.debt += interest
                    self.interest_records.append(
                        InterestRecord(
                            currency=ccy,
                            amount=interest,
                            rate=rate,
                            timestamp=cur_ts,
                        )
                    )
        self._last_interest_ts = cur_ts

    def _process_funding(self, symbol: str, bar: Bar) -> None:
        events = self.funding_events.get(symbol)
        if not events:
            return
        idx = self._funding_cursor[symbol]
        pos = self.positions[symbol]
        inst = self._inst(symbol)
        settle = inst.settle_currency or self.config.quote_currency
        bal = self._balance(settle)

        while idx < len(events) and events[idx].ts <= bar.ts:
            evt = events[idx]
            idx += 1
            if pos.signed_contracts == ZERO:
                continue
            mark_px = bar.close if evt.ts == bar.ts else bar.open
            notional = self._notional(pos.signed_contracts, mark_px, inst)
            direction = ONE if pos.signed_contracts > ZERO else -ONE
            payment = direction * notional * evt.rate
            bal.total -= payment
            bal.free = bal.total - bal.used
            self.total_funding_quote += payment
        self._funding_cursor[symbol] = idx

    def _check_liquidation(self, symbol: str, bar: Bar) -> None:
        pos = self.positions.get(symbol)
        if pos is None or pos.signed_contracts == ZERO:
            return
        inst = self._inst(symbol)
        settle = inst.settle_currency or self.config.quote_currency
        worst_px = bar.low if pos.signed_contracts > ZERO else bar.high

        wallet = self._balance(settle).total
        other_upnl = ZERO
        for other_sym, other_pos in self.positions.items():
            if other_sym == symbol or other_pos.signed_contracts == ZERO:
                continue
            other_inst = self._inst(other_sym)
            if (other_inst.settle_currency or self.config.quote_currency) != settle:
                continue
            px = self.last_prices.get(other_sym)
            if px is not None:
                other_upnl += self._unrealized_pnl(other_pos.signed_contracts, other_pos.entry_price, px, other_inst)

        worst_upnl = self._unrealized_pnl(pos.signed_contracts, pos.entry_price, worst_px, inst)
        notional_worst = self._notional(pos.signed_contracts, worst_px, inst)
        mmr = inst.mmr_for_notional(notional_worst)
        maint_margin = notional_worst * mmr

        if inst.margin_mode is MarginMode.ISOLATED:
            pos_im = self._notional(pos.signed_contracts, pos.entry_price, inst) / inst.leverage
            worst_equity = pos_im + worst_upnl
            equity_before = pos_im
        else:
            worst_equity = wallet + other_upnl + worst_upnl
            equity_before = wallet + other_upnl

        if worst_equity <= maint_margin:
            # 强平：撤掉该标的全部挂单，按最坏价强平
            self.cancel_all(symbol)
            close_side = Side.SELL if pos.signed_contracts > ZERO else Side.BUY
            qty = abs(pos.signed_contracts)
            fee = notional_worst * self.config.fee_schedule.taker_rate
            realized = worst_upnl
            bal = self._balance(settle)

            if inst.margin_mode is MarginMode.ISOLATED:
                # 逐仓模式最大亏损不超过该仓位分配的初始保证金（当账户余额大于 IM 时）
                pos_im = self._notional(pos.signed_contracts, pos.entry_price, inst) / inst.leverage
                net_loss = -(realized - fee)
                if bal.total > pos_im and net_loss > pos_im:
                    bal.total -= pos_im
                else:
                    bal.total = max(ZERO, bal.total + realized - fee)
            else:
                bal.total = bal.total + realized - fee
            bal.free = bal.total - bal.used

            self.total_fees_quote += fee
            self.realized_pnl_total += realized
            pos.realized_pnl += realized
            pos.signed_contracts = ZERO
            pos.entry_price = ZERO
            self._lots[symbol].clear()

            self.liquidations.append(
                LiquidationEvent(
                    ts=bar.ts,
                    symbol=symbol,
                    side="long" if close_side is Side.SELL else "short",
                    contracts=qty,
                    liquidation_price=worst_px,
                    equity_before=equity_before,
                    maintenance_margin=maint_margin,
                    loss=abs(realized) + fee,
                )
            )

    # ------------------------------------------------------------------ #
    # 账户查询与净值计算
    # ------------------------------------------------------------------ #

    def _futures_available_margin(self, settle: str) -> Decimal:
        bal = self._balance(settle)
        equity = bal.total
        used_im = ZERO
        for sym, pos in self.positions.items():
            inst = self._inst(sym)
            if (inst.settle_currency or self.config.quote_currency) != settle:
                continue
            px = self.last_prices.get(sym) or pos.entry_price
            if pos.signed_contracts != ZERO and px > ZERO:
                equity += self._unrealized_pnl(pos.signed_contracts, pos.entry_price, px, inst)
                used_im += self._notional(pos.signed_contracts, px, inst) / inst.leverage
        for o in self.orders.values():
            if o.status is OrderStatus.OPEN and not o.reduce_only:
                inst = self._inst(o.symbol)
                if inst.is_futures and (inst.settle_currency or self.config.quote_currency) == settle:
                    used_im += self._notional(o.remaining, o.price, inst) / inst.leverage
        return equity - used_im

    def total_equity(self, currency: Optional[str] = None) -> Decimal:
        """计算账户总净值（默认按 ``config.quote_currency`` 计价，已扣除借币负债）。"""
        q = currency or self.config.quote_currency
        eq = self._balance(q).net

        # 现货持仓市值（净持仓 = total - debt）
        for sym, inst in self.instruments.items():
            if inst.is_futures:
                continue
            if (inst.quote_currency or self.config.quote_currency) != q:
                continue
            base = inst.base_currency or ""
            b_bal = self.balances.get(base)
            px = self.last_prices.get(sym)
            if b_bal is not None and b_bal.net != ZERO and px is not None:
                eq += b_bal.net * px

        # 合约未实现盈亏
        for sym, pos in self.positions.items():
            if pos.signed_contracts == ZERO:
                continue
            inst = self._inst(sym)
            if (inst.settle_currency or self.config.quote_currency) != q:
                continue
            px = self.last_prices.get(sym)
            if px is not None:
                eq += self._unrealized_pnl(pos.signed_contracts, pos.entry_price, px, inst)
        return eq

    def total_unrealized_pnl(self, currency: Optional[str] = None) -> Decimal:
        q = currency or self.config.quote_currency
        upnl = ZERO
        for sym, pos in self.positions.items():
            if pos.signed_contracts == ZERO:
                continue
            inst = self._inst(sym)
            if (inst.settle_currency or self.config.quote_currency) != q:
                continue
            px = self.last_prices.get(sym)
            if px is not None:
                upnl += self._unrealized_pnl(pos.signed_contracts, pos.entry_price, px, inst)
        return upnl

    def get_position(self, symbol: str) -> Optional[Position]:
        inst = self._inst(symbol)
        if not inst.is_futures:
            return None
        pos = self.positions[symbol]
        px = self.last_prices.get(symbol)
        if pos.signed_contracts == ZERO:
            return Position(
                symbol=symbol,
                side="net",
                contracts=ZERO,
                contract_size=inst.precision.contract_size,
                leverage=inst.leverage,
                margin_mode=inst.margin_mode,
            )
        notional = self._notional(pos.signed_contracts, px, inst) if px else None
        upnl = self._unrealized_pnl(pos.signed_contracts, pos.entry_price, px, inst) if px else None
        return Position(
            symbol=symbol,
            side="long" if pos.signed_contracts > ZERO else "short",
            contracts=abs(pos.signed_contracts),
            contract_size=inst.precision.contract_size,
            notional=notional,
            entry_price=pos.entry_price,
            mark_price=px,
            unrealized_pnl=upnl,
            leverage=inst.leverage,
            margin_mode=inst.margin_mode,
        )

    def get_open_orders(self, symbol: Optional[str] = None) -> List[OrderResult]:
        return [
            self._to_order_result(o)
            for o in self.orders.values()
            if o.status is OrderStatus.OPEN and (symbol is None or o.symbol == symbol)
        ]

    def get_funding_rate(self, symbol: str) -> FundingRate:
        inst = self._inst(symbol)
        events = self.funding_events.get(symbol) or []
        latest: Optional[FundingEvent] = None
        for evt in events:
            if evt.ts <= self.now_ts:
                latest = evt
            else:
                break
        return FundingRate(
            symbol=symbol,
            funding_rate=latest.rate if latest else ZERO,
            funding_timestamp=latest.ts if latest else None,
            mark_price=self.last_prices.get(symbol),
        )

    def get_margin_info(self, symbol: str) -> MarginInfo:
        inst = self._inst(symbol)
        settle = inst.settle_currency or self.config.quote_currency
        equity = self.total_equity(settle)
        ratio: Optional[Decimal] = None
        if inst.is_futures and symbol in self.positions:
            pos = self.positions[symbol]
            px = self.last_prices.get(symbol)
            if pos.signed_contracts != ZERO and px is not None:
                notional = self._notional(pos.signed_contracts, px, inst)
                mm = notional * inst.mmr_for_notional(notional)
                if mm > ZERO:
                    ratio = (equity / mm) * Decimal("100")
        base_ccy = inst.base_currency or ""
        quote_ccy = inst.quote_currency or self.config.quote_currency
        base_debt = self.balances[base_ccy].debt if base_ccy in self.balances else ZERO
        quote_debt = self.balances[quote_ccy].debt if quote_ccy in self.balances else ZERO
        return MarginInfo(
            symbol=symbol,
            margin_mode=inst.margin_mode,
            margin_ratio=ratio,
            equity=equity,
            debt_base=base_debt,
            debt_quote=quote_debt,
        )
