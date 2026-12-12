# -*- coding: utf-8 -*-
"""仿真交易所撮合与账务核心（SimulatedBroker）。

设计目标：
1. 纯 ``Decimal`` 账务，精确对齐 ``exexec`` 的精度量化、最小下单量/名义额、
   ``post_only`` / ``fallback`` / ``IOC`` / ``FOK`` 与 ``OrderStatus`` 状态机；
2. 严谨的现货资金冻结/解冻、线性/反向永续合约保证金、未实现盈亏、
   资金费率结算（``evt.ts == bar.ts`` 取 ``bar.open`` 无前视）与 K 线子段内强平判定；
3. 支持 ``TOUCH`` / ``STRICT_CROSS`` 限价撮合、K 线内部路径、成交量参与率上限、
   价差与滑点模拟、双向持仓（Hedge Mode）、策略/账号虚拟账本归因及 FIFO 回合统计。
"""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass
from decimal import Decimal
import logging
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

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
    StrategyAttribution,
)

__all__ = ["SimulatedBroker"]

ONE = Decimal("1")
BPS_DIVISOR = Decimal("10000")
logger = logging.getLogger(__name__)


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
    time_in_force: str = "GTC"
    position_side: Optional[str] = None  # None (net) | "long" | "short"
    strategy_id: Optional[str] = None
    account_id: str = "default"


@dataclass
class _PositionState:
    symbol: str
    signed_contracts: Decimal = ZERO  # >0 多, <0 空
    entry_price: Decimal = ZERO
    realized_pnl: Decimal = ZERO
    position_side: Optional[str] = None  # None (net) | "long" | "short"


@dataclass
class _Lot:
    ts: int
    side: Side
    price: Decimal
    qty: Decimal
    fee_per_unit: Decimal
    strategy_id: Optional[str] = None
    account_id: str = "default"
    position_side: Optional[str] = None


class SimulatedBroker:
    """单/多标的通用回测撮合与账务引擎（支持 Net/Hedge Mode 与策略/账号标签）。"""

    def __init__(
        self,
        instruments: Dict[str, InstrumentConfig],
        config: Optional[BacktestConfig] = None,
        funding_events: Optional[Dict[str, List[FundingEvent]]] = None,
        *,
        hedge_mode: Optional[bool] = None,
        account_id: Optional[str] = None,
    ) -> None:
        if not instruments:
            raise ValueError("instruments 不能为空")
        self.instruments: Dict[str, InstrumentConfig] = dict(instruments)
        self.config: BacktestConfig = config or BacktestConfig()
        self.hedge_mode: bool = self.config.hedge_mode if hedge_mode is None else bool(hedge_mode)
        self.account_id: str = account_id or self.config.account_id
        self.funding_events: Dict[str, List[FundingEvent]] = {
            sym: sorted(evts, key=lambda e: e.ts)
            for sym, evts in (funding_events or {}).items()
        }
        self._funding_cursor: Dict[str, int] = {sym: 0 for sym in self.instruments}
        self.funding_unverified_symbols: List[str] = []
        for sym, inst in self.instruments.items():
            if inst.is_futures and not self.funding_events.get(sym):
                self.funding_unverified_symbols.append(sym)
                logger.warning(
                    "永续/合约标的 %s 回测未提供 funding_events，资金费率未校验 (funding_unverified=True)",
                    sym,
                )
        self.funding_unverified: bool = bool(self.funding_unverified_symbols)
        self.metadata: Dict[str, Any] = {
            "funding_unverified": self.funding_unverified,
            "funding_unverified_symbols": list(self.funding_unverified_symbols),
        }
        self._bar_flat_limit_entries: Dict[Tuple[str, Optional[str]], Side] = {}

        self.now_ts: int = 0
        self.last_bars: Dict[str, Bar] = {}
        self.last_prices: Dict[str, Decimal] = {}
        self._bar_history: Dict[str, List[Bar]] = {sym: [] for sym in self.instruments}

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

        # 合约持仓（净额 + 双向）
        self.positions: Dict[str, _PositionState] = {
            sym: _PositionState(symbol=sym)
            for sym, inst in self.instruments.items()
            if inst.is_futures
        }
        self.hedge_positions: Dict[Tuple[str, str], _PositionState] = {}
        self._hedge_lots: Dict[Tuple[str, str], Deque[_Lot]] = {}
        for sym, inst in self.instruments.items():
            if inst.is_futures:
                self.hedge_positions[(sym, "long")] = _PositionState(symbol=sym, position_side="long")
                self.hedge_positions[(sym, "short")] = _PositionState(symbol=sym, position_side="short")
                self._hedge_lots[(sym, "long")] = deque()
                self._hedge_lots[(sym, "short")] = deque()

        # 订单与成交
        self._order_seq: int = 0
        self._trade_seq: int = 0
        self.orders: Dict[str, _SimOrder] = {}
        self._pending_market_orders: List[str] = []
        self.fills: List[Fill] = []
        self._fills_by_symbol: Dict[str, List[Fill]] = {}
        self._fill_ts_by_symbol: Dict[str, List[int]] = {}
        self._fills_by_order_id: Dict[str, List[Fill]] = {}
        self.fill_metadata: Dict[str, Dict[str, Optional[str]]] = {}
        self.round_trips: List[RoundTrip] = []
        self.liquidations: List[LiquidationEvent] = []
        self.interest_records: List[InterestRecord] = []
        self._last_interest_ts: int = 0
        self._lots: Dict[str, Deque[_Lot]] = {sym: deque() for sym in self.instruments}

        # 统计累计（拆分 quote/base 及按币种记录，避免正向/反向合约混加）
        self.total_fees_quote: Decimal = ZERO
        self.total_funding_quote: Decimal = ZERO
        self.total_fees_base: Decimal = ZERO
        self.total_funding_base: Decimal = ZERO
        self.total_fees_by_currency: Dict[str, Decimal] = {}
        self.total_funding_by_currency: Dict[str, Decimal] = {}
        self.total_slippage_quote: Decimal = ZERO
        self.turnover_quote: Decimal = ZERO
        self.realized_pnl_total: Decimal = ZERO
        self.bankruptcy_deficit: Decimal = ZERO
        self.bankruptcy_deficit_by_currency: Dict[str, Decimal] = {}

        # 按策略虚拟账本归因
        self._strategy_fills: Dict[str, List[Fill]] = {}
        self._strategy_round_trips: Dict[str, List[RoundTrip]] = {}
        self._strategy_fees: Dict[str, Decimal] = {}
        self._strategy_realized_pnl: Dict[str, Decimal] = {}
        self._strategy_turnover: Dict[str, Decimal] = {}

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

    def _resolve_position_side(
        self,
        inst: InstrumentConfig,
        side: Side,
        reduce_only: bool,
        position_side: Optional[str],
    ) -> Optional[str]:
        if not inst.is_futures or not self.hedge_mode:
            return None
        if position_side is not None:
            ps = str(position_side).strip().lower()
            if ps in ("long", "short"):
                return ps
            if ps not in ("", "net"):
                raise GridOrderRejected(
                    inst.exchange,
                    "create_order",
                    f"无效的 position_side: {position_side!r}",
                    payload={"reason": "invalid_position_side"},
                )
        if reduce_only:
            return "short" if side is Side.BUY else "long"
        return "long" if side is Side.BUY else "short"

    def _is_closing_direction(
        self,
        inst: InstrumentConfig,
        side: Side,
        reduce_only: bool,
        position_side: Optional[str],
    ) -> bool:
        if not inst.is_futures:
            return False
        if self.hedge_mode and position_side in ("long", "short"):
            return (position_side == "long" and side is Side.SELL) or (
                position_side == "short" and side is Side.BUY
            )
        return reduce_only

    def _get_pos_state(self, symbol: str, position_side: Optional[str] = None) -> _PositionState:
        if self.hedge_mode and position_side in ("long", "short"):
            return self.hedge_positions[(symbol, position_side)]
        return self.positions[symbol]

    def _get_lots(self, symbol: str, position_side: Optional[str] = None) -> Deque[_Lot]:
        if self.hedge_mode and position_side in ("long", "short"):
            return self._hedge_lots[(symbol, position_side)]
        return self._lots[symbol]

    def _sync_net_position(self, symbol: str) -> None:
        if not self.hedge_mode or symbol not in self.positions:
            return
        lp = self.hedge_positions[(symbol, "long")]
        sp = self.hedge_positions[(symbol, "short")]
        net = self.positions[symbol]
        net.signed_contracts = lp.signed_contracts + sp.signed_contracts
        net.realized_pnl = lp.realized_pnl + sp.realized_pnl
        if net.signed_contracts > ZERO:
            net.entry_price = lp.entry_price
        elif net.signed_contracts < ZERO:
            net.entry_price = sp.entry_price
        else:
            net.entry_price = ZERO

    def _iter_futures_positions(
        self,
        symbol: Optional[str] = None,
    ) -> List[Tuple[str, Optional[str], _PositionState]]:
        out: List[Tuple[str, Optional[str], _PositionState]] = []
        if self.hedge_mode:
            for sym, inst in self.instruments.items():
                if not inst.is_futures:
                    continue
                if symbol is not None and sym != symbol:
                    continue
                out.append((sym, "long", self.hedge_positions[(sym, "long")]))
                out.append((sym, "short", self.hedge_positions[(sym, "short")]))
        else:
            for sym, pos in self.positions.items():
                if symbol is not None and sym != symbol:
                    continue
                out.append((sym, None, pos))
        return out

    def _record_fee_stats(self, fee: Decimal, fee_ccy: str, inst: InstrumentConfig) -> None:
        self.total_fees_by_currency[fee_ccy] = self.total_fees_by_currency.get(fee_ccy, ZERO) + fee
        if fee_ccy == self.config.quote_currency:
            self.total_fees_quote += fee
        if inst.is_inverse:
            self.total_fees_base += fee

    def _record_funding_stats(self, payment: Decimal, settle: str, inst: InstrumentConfig) -> None:
        self.total_funding_by_currency[settle] = self.total_funding_by_currency.get(settle, ZERO) + payment
        if settle == self.config.quote_currency:
            self.total_funding_quote += payment
        if inst.is_inverse:
            self.total_funding_base += payment

    def _index_fill(
        self,
        fill: Fill,
        *,
        strategy_id: Optional[str] = None,
        account_id: Optional[str] = None,
        position_side: Optional[str] = None,
        notional: Decimal = ZERO,
    ) -> None:
        self.fills.append(fill)
        sym_list = self._fills_by_symbol.setdefault(fill.symbol, [])
        ts_list = self._fill_ts_by_symbol.setdefault(fill.symbol, [])
        sym_list.append(fill)
        ts_list.append(fill.timestamp or 0)
        if fill.order_id:
            self._fills_by_order_id.setdefault(fill.order_id, []).append(fill)
        eff_acc = account_id or self.account_id
        self.fill_metadata[fill.trade_id] = {
            "strategy_id": strategy_id,
            "account_id": eff_acc,
            "position_side": position_side,
        }
        if strategy_id:
            self._strategy_fills.setdefault(strategy_id, []).append(fill)
            self._strategy_fees[strategy_id] = self._strategy_fees.get(strategy_id, ZERO) + (fill.fee_cost or ZERO)
            self._strategy_turnover[strategy_id] = self._strategy_turnover.get(strategy_id, ZERO) + notional

    def _record_round_trip(self, rt: RoundTrip) -> None:
        self.round_trips.append(rt)
        if rt.strategy_id:
            self._strategy_round_trips.setdefault(rt.strategy_id, []).append(rt)
            self._strategy_realized_pnl[rt.strategy_id] = (
                self._strategy_realized_pnl.get(rt.strategy_id, ZERO) + rt.gross_pnl
            )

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

    def _check_min_notional(self, inst: InstrumentConfig, price: Decimal, q_qty: Decimal) -> None:
        if not inst.is_futures:
            if not check_min_notional(price, q_qty, inst.precision.min_notional):
                raise GridOrderRejected(
                    inst.exchange,
                    "create_order",
                    f"名义金额 {price * q_qty} 低于最小名义额 {inst.precision.min_notional}",
                    payload={"reason": "min_notional"},
                )
        elif inst.precision.min_notional is not None:
            actual_notional = (
                q_qty * inst.precision.contract_size
                if inst.is_inverse
                else q_qty * inst.precision.contract_size * price
            )
            if actual_notional < inst.precision.min_notional:
                raise GridOrderRejected(
                    inst.exchange,
                    "create_order",
                    f"名义金额 {actual_notional} 低于最小名义额 {inst.precision.min_notional}",
                    payload={"reason": "min_notional"},
                )

    def _check_funds_or_margin(
        self,
        inst: InstrumentConfig,
        side: Side,
        q_qty: Decimal,
        ref_px: Decimal,
        *,
        reduce_only: bool,
        position_side: Optional[str],
        reserve_spot: bool = False,
    ) -> Tuple[Optional[str], Decimal]:
        """校验现货资金或合约保证金；必要时冻结现货余额。"""
        reserved_ccy: Optional[str] = None
        reserved_amt = ZERO
        if not inst.is_futures:
            if side is Side.BUY:
                reserved_ccy = inst.quote_currency or self.config.quote_currency
                reserved_amt = ref_px * q_qty * (ONE + self._max_fee_rate())
                bal = self._balance(reserved_ccy)
                if bal.free < reserved_amt:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"可用 {reserved_ccy} 不足: need={reserved_amt}, free={bal.free}",
                        payload={"reason": "insufficient_funds"},
                    )
                if reserve_spot:
                    bal.free -= reserved_amt
                    bal.used += reserved_amt
                else:
                    reserved_ccy = None
                    reserved_amt = ZERO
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
                if reserve_spot:
                    bal.free -= reserved_amt
                    bal.used += reserved_amt
                else:
                    reserved_ccy = None
                    reserved_amt = ZERO
        else:
            pos = self._get_pos_state(inst.symbol, position_side)
            closing = self._is_closing_direction(inst, side, reduce_only, position_side)
            if closing:
                if pos.signed_contracts == ZERO:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        "reduce_only 订单在空仓时被拒绝",
                        payload={"reason": "reduce_only"},
                    )
                if (pos.signed_contracts > ZERO and side is Side.BUY) or (
                    pos.signed_contracts < ZERO and side is Side.SELL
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
                notional = self._notional(q_qty, ref_px, inst)
                req_im = notional / inst.leverage + notional * self._max_fee_rate()
                if avail < req_im:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"可用保证金不足: need={req_im}, avail={avail}",
                        payload={"reason": "insufficient_funds"},
                    )
        return reserved_ccy, reserved_amt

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

    def submit_order(
        self,
        req: OrderRequest,
        *,
        position_side: Optional[str] = None,
        strategy_id: Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> OrderResult:
        """提交限价单（完全对齐 ``ExchangeAdapter.create_order`` 契约，含 IOC/FOK/fallback）。"""
        inst = self._inst(req.symbol)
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
        self._check_min_notional(inst, q_price, q_qty)

        eff_tif = (req.time_in_force or "GTC").strip().upper()
        is_post_only = bool(req.post_only or eff_tif == "GTX")
        ref_price = self.last_prices.get(req.symbol)
        crosses = False
        if ref_price is not None and ref_price > ZERO:
            bid, ask = self._bbo(ref_price)
            crosses = (req.side is Side.BUY and q_price >= ask) or (
                req.side is Side.SELL and q_price <= bid
            )
            if is_post_only and crosses:
                fb = (req.fallback or "").strip().lower()
                if fb and fb not in ("none", "reject"):
                    # post-only 降级为普通限价单（或指定 TIF）
                    is_post_only = False
                    if fb in ("ioc", "fok", "gtc"):
                        eff_tif = fb.upper()
                    elif eff_tif == "GTX":
                        eff_tif = "GTC"
                else:
                    raise GridOrderRejected(
                        inst.exchange,
                        "create_order",
                        f"post_only 订单会立即吃单: side={req.side.value}, price={q_price}, ref={ref_price}",
                        payload={"reason": "post_only"},
                    )

        ps = self._resolve_position_side(inst, req.side, req.reduce_only, position_side)
        eff_reduce_only = self._is_closing_direction(inst, req.side, req.reduce_only, ps)

        # FOK 预检：不可立即全部成交时直接拒单
        if eff_tif == "FOK":
            can_fill_all = (not is_post_only) and (ref_price is not None and ref_price > ZERO) and crosses
            if can_fill_all and inst.is_futures and eff_reduce_only:
                pos = self._get_pos_state(req.symbol, ps)
                if abs(pos.signed_contracts) < q_qty:
                    can_fill_all = False
            if can_fill_all and self.config.fill_config.volume_participation_cap is not None:
                last_bar = self.last_bars.get(req.symbol)
                if last_bar is not None:
                    cap_qty = last_bar.volume * self.config.fill_config.volume_participation_cap
                    if cap_qty < q_qty:
                        can_fill_all = False
            if not can_fill_all:
                raise GridOrderRejected(
                    inst.exchange,
                    "create_order",
                    f"FOK 订单无法立即全部成交: side={req.side.value}, price={q_price}, qty={q_qty}",
                    payload={"reason": "fok_unfillable"},
                )

        # 资金 / 保证金预检与冻结
        reserved_ccy, reserved_amt = self._check_funds_or_margin(
            inst,
            req.side,
            q_qty,
            q_price,
            reduce_only=req.reduce_only,
            position_side=ps,
            reserve_spot=True,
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
            post_only=is_post_only,
            reduce_only=eff_reduce_only,
            status=OrderStatus.OPEN,
            created_ts=self.now_ts,
            updated_ts=self.now_ts,
            fee_currency=inst.settle_currency or self.config.quote_currency,
            reserved_currency=reserved_ccy,
            reserved_amount=reserved_amt,
            time_in_force=eff_tif,
            position_side=ps,
            strategy_id=strategy_id,
            account_id=account_id or self.account_id,
        )
        self.orders[oid] = order

        # 若非 post_only 且在当前参考价上可立即吃单（Taker）
        if not is_post_only and ref_price is not None and ref_price > ZERO and crosses:
            if self.config.fill_config.market_fill_timing is MarketFillTiming.CURRENT_CLOSE:
                exec_px = self._taker_exec_price(req.side, ref_price)
                if req.side is Side.BUY:
                    exec_px = min(exec_px, q_price)
                else:
                    exec_px = max(exec_px, q_price)
                qty_to_fill = order.remaining
                if eff_tif == "IOC" and self.config.fill_config.volume_participation_cap is not None:
                    last_bar = self.last_bars.get(req.symbol)
                    if last_bar is not None:
                        cap_qty = last_bar.volume * self.config.fill_config.volume_participation_cap
                        qty_to_fill = min(qty_to_fill, cap_qty)
                self._execute_fill(
                    order,
                    fill_qty=qty_to_fill,
                    fill_price=exec_px,
                    fee_rate=self.config.fee_schedule.taker_rate,
                    ts=self.now_ts,
                    slippage_ref=ref_price,
                )
                if eff_tif == "IOC" and order.status is OrderStatus.OPEN and order.remaining > ZERO:
                    self._release_reservation(order)
                    order.status = OrderStatus.CANCELED
                    order.updated_ts = self.now_ts
            else:
                order.order_type = "market_capped"
                self._pending_market_orders.append(oid)
        elif eff_tif == "IOC":
            # 未能立即吃单的 IOC 订单立即撤单（不得留作 GTC 挂单）
            self._release_reservation(order)
            order.status = OrderStatus.CANCELED
            order.updated_ts = self.now_ts

        return self._to_order_result(order)

    def submit_market_order(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        reduce_only: bool = False,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
        strategy_id: Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> OrderResult:
        """提交市价单（含 min_amount 与 min_notional 校验）。"""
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

        est_px = self._taker_exec_price(side, ref_price)
        ps = self._resolve_position_side(inst, side, reduce_only, position_side)
        eff_reduce_only = self._is_closing_direction(inst, side, reduce_only, ps)

        if not eff_reduce_only:
            self._check_min_notional(inst, est_px, q_qty)

        reserved_ccy, reserved_amt = self._check_funds_or_margin(
            inst,
            side,
            q_qty,
            est_px,
            reduce_only=reduce_only,
            position_side=ps,
            reserve_spot=True,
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
            reduce_only=eff_reduce_only,
            status=OrderStatus.OPEN,
            created_ts=self.now_ts,
            updated_ts=self.now_ts,
            fee_currency=inst.settle_currency or self.config.quote_currency,
            reserved_currency=reserved_ccy,
            reserved_amount=reserved_amt,
            time_in_force="IOC",
            position_side=ps,
            strategy_id=strategy_id,
            account_id=account_id or self.account_id,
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
        position_side: Optional[str] = None,
        strategy_id: Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> OrderResult:
        """提交交易所原生 Stop-Market 条件单（触发后按市价成交；非 reduce_only 补齐资金/保证金预检）。"""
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

        ps = self._resolve_position_side(inst, side, reduce_only, position_side)
        eff_reduce_only = self._is_closing_direction(inst, side, reduce_only, ps)
        self._check_funds_or_margin(
            inst,
            side,
            q_qty,
            q_stop,
            reduce_only=reduce_only,
            position_side=ps,
            reserve_spot=False,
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
            reduce_only=eff_reduce_only,
            status=OrderStatus.OPEN,
            created_ts=self.now_ts,
            updated_ts=self.now_ts,
            stop_price=q_stop,
            fee_currency=inst.settle_currency or self.config.quote_currency,
            position_side=ps,
            strategy_id=strategy_id,
            account_id=account_id or self.account_id,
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
        position_side: Optional[str] = None,
        strategy_id: Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> OrderResult:
        """提交交易所原生 Stop-Limit 条件单（触发后按限价委托；非 reduce_only 补齐资金/保证金预检）。"""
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

        ps = self._resolve_position_side(inst, side, reduce_only, position_side)
        eff_reduce_only = self._is_closing_direction(inst, side, reduce_only, ps)
        self._check_funds_or_margin(
            inst,
            side,
            q_qty,
            q_price,
            reduce_only=reduce_only,
            position_side=ps,
            reserve_spot=False,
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
            reduce_only=eff_reduce_only,
            status=OrderStatus.OPEN,
            created_ts=self.now_ts,
            updated_ts=self.now_ts,
            stop_price=q_stop,
            fee_currency=inst.settle_currency or self.config.quote_currency,
            position_side=ps,
            strategy_id=strategy_id,
            account_id=account_id or self.account_id,
        )
        self.orders[oid] = order
        return self._to_order_result(order)

    def _trigger_stop_limits(
        self,
        sym: str,
        p_start: Decimal,
        p_end: Decimal,
        bar_ts: int,
        vol_cap: Optional[Decimal] = None,
        bar_filled_qty: Decimal = ZERO,
        *,
        side_filter: Optional[Side] = None,
        stop_gt: Optional[Decimal] = None,
        stop_lt: Optional[Decimal] = None,
    ) -> Tuple[List[Fill], Decimal]:
        """在区间 ``[p_start, p_end]`` 内触发 Stop-Limit，并在当前子段检查是否可立即 Taker 吃单。

        * SELL 止损：``lo <= stop_px`` 触发，触发价 ``trig_px = min(stop_px, p_start)``；
          若 ``limit <= trig_px``，立即按 Taker 费率 + 滑点（不劣于限价）成交。
        * BUY 止损：``hi >= stop_px`` 触发，触发价 ``trig_px = max(stop_px, p_start)``；
          若 ``limit >= trig_px``，立即按 Taker 费率 + 滑点（不劣于限价）成交。
        * 未能立即吃单（如跳空越过限价）或部分成交后，转普通限价单等待后续子段。
        """
        fills: List[Fill] = []
        lo, hi = (p_end, p_start) if p_end <= p_start else (p_start, p_end)
        candidates = [
            o
            for o in self.orders.values()
            if o.symbol == sym
            and o.status is OrderStatus.OPEN
            and o.order_type == "stop_limit"
            and (side_filter is None or o.side is side_filter)
        ]
        # 按触发先后排序：SELL 高触发价先触发，BUY 低触发价先触发
        if side_filter is Side.SELL:
            candidates.sort(key=lambda o: (-(o.stop_price or o.price), o.created_ts))
        elif side_filter is Side.BUY:
            candidates.sort(key=lambda o: ((o.stop_price or o.price), o.created_ts))
        else:
            candidates.sort(key=lambda o: o.created_ts)

        for o in candidates:
            stop_px = o.stop_price if o.stop_price is not None else o.price
            if stop_px is None or stop_px <= ZERO:
                continue
            if stop_gt is not None and not (stop_px > stop_gt):
                continue
            if stop_lt is not None and not (stop_px < stop_lt):
                continue
            hit = lo <= stop_px if o.side is Side.SELL else hi >= stop_px
            if not hit:
                continue
            o.order_type = "limit"
            o.updated_ts = bar_ts

            trig_px = min(stop_px, p_start) if o.side is Side.SELL else max(stop_px, p_start)
            can_cross = (o.side is Side.SELL and o.price <= trig_px) or (
                o.side is Side.BUY and o.price >= trig_px
            )
            if can_cross:
                qty_to_fill = o.remaining
                if vol_cap is not None:
                    avail_vol = max(ZERO, vol_cap - bar_filled_qty)
                    if avail_vol <= ZERO:
                        continue
                    qty_to_fill = min(qty_to_fill, avail_vol)
                exec_px = self._taker_exec_price(o.side, trig_px)
                if o.side is Side.SELL:
                    exec_px = max(exec_px, o.price)
                else:
                    exec_px = min(exec_px, o.price)
                f = self._execute_fill(
                    o,
                    fill_qty=qty_to_fill,
                    fill_price=exec_px,
                    fee_rate=self.config.fee_schedule.taker_rate,
                    ts=bar_ts,
                    slippage_ref=trig_px,
                )
                if f is not None:
                    fills.append(f)
                    bar_filled_qty += f.amount
        return fills, bar_filled_qty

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

    def cancel_all(
        self,
        symbol: Optional[str] = None,
        *,
        position_side: Optional[str] = None,
    ) -> List[OrderResult]:
        results: List[OrderResult] = []
        for order in list(self.orders.values()):
            if order.status is OrderStatus.OPEN and (symbol is None or order.symbol == symbol):
                if position_side is not None and order.position_side != position_side:
                    continue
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

    def _is_position_flat(self, sym: str, position_side: Optional[str]) -> bool:
        inst = self._inst(sym)
        if inst.is_futures:
            return self._get_pos_state(sym, position_side).signed_contracts == ZERO
        base_ccy = inst.base_currency or "BASE"
        b_bal = self.balances.get(base_ccy)
        return b_bal is None or b_bal.total == ZERO

    def _is_blocked_same_bar_limit_tp(self, order: _SimOrder) -> bool:
        if self.config.fill_config.allow_same_bar_limit_tp:
            return False
        entry_side = self._bar_flat_limit_entries.get((order.symbol, order.position_side))
        if entry_side is None:
            return False
        # 空仓限价开仓后，禁止在同一根 bar 内直接触发反向限价止盈成交
        return order.side is not entry_side

    def _record_flat_limit_entry(self, order: _SimOrder, was_flat: bool) -> None:
        if not was_flat:
            return
        key = (order.symbol, order.position_side)
        if key not in self._bar_flat_limit_entries:
            self._bar_flat_limit_entries[key] = order.side

    def _pessimistic_bar_price(self, bar: Bar) -> Decimal:
        """返回该标的在本 bar 内对当前持仓最不利的价格极值（仅用 open/high/low，绝不用 close）。"""
        inst = self._inst(bar.symbol)
        if not inst.is_futures:
            return bar.open
        positions = [
            pos for _, _, pos in self._iter_futures_positions(bar.symbol)
            if pos.signed_contracts != ZERO
        ]
        if not positions:
            return bar.open
        upnl_at_low = sum(
            (self._unrealized_pnl(p.signed_contracts, p.entry_price, bar.low, inst) for p in positions),
            ZERO,
        )
        upnl_at_high = sum(
            (self._unrealized_pnl(p.signed_contracts, p.entry_price, bar.high, inst) for p in positions),
            ZERO,
        )
        return bar.low if upnl_at_low <= upnl_at_high else bar.high

    def _step_bar_open_phase(
        self,
        bar: Bar,
        *,
        check_liquidation_here: bool = True,
    ) -> Tuple[List[Fill], Decimal, Optional[Decimal]]:
        """单标的开盘阶段：资金费 -> next_open 市价单 -> 开盘跳空条件/限价单 ->（可选）开盘强平。"""
        sym = bar.symbol
        inst = self._inst(sym)
        new_fills: List[Fill] = []

        # 1. 资金费率结算（在 bar 时间点前及当前开盘到期的全部结算事件，取 bar.open 无前视）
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
                    missed_limit = (ord_obj.side is Side.BUY and exec_px > ord_obj.price) or (
                        ord_obj.side is Side.SELL and exec_px < ord_obj.price
                    )
                    if missed_limit:
                        if ord_obj.time_in_force in ("IOC", "FOK"):
                            self._release_reservation(ord_obj)
                            ord_obj.status = OrderStatus.CANCELED
                            ord_obj.updated_ts = bar.ts
                        else:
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
                if ord_obj.time_in_force == "IOC" and ord_obj.status is OrderStatus.OPEN and ord_obj.remaining > ZERO:
                    self._release_reservation(ord_obj)
                    ord_obj.status = OrderStatus.CANCELED
                    ord_obj.updated_ts = bar.ts
            self._pending_market_orders = remaining_pending

        # 3. 限价/条件挂单撮合（仅在 bar 推进之前就已经处于 OPEN 的挂单）
        bar_filled_qty = ZERO
        vol_cap: Optional[Decimal] = None
        if self.config.fill_config.volume_participation_cap is not None:
            vol_cap = bar.volume * self.config.fill_config.volume_participation_cap

        # 3a. 开盘跳空处理：Stop-Limit -> Stop-Market -> 跳空限价单 -> 开盘强平检查
        sl_fills, bar_filled_qty = self._trigger_stop_limits(
            sym, bar.open, bar.open, bar.ts, vol_cap, bar_filled_qty
        )
        new_fills.extend(sl_fills)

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
            if self._is_blocked_same_bar_limit_tp(o):
                continue
            qty_to_fill = o.remaining
            if vol_cap is not None:
                avail_vol = max(ZERO, vol_cap - bar_filled_qty)
                if avail_vol <= ZERO:
                    break
                qty_to_fill = min(qty_to_fill, avail_vol)
            was_flat = self._is_position_flat(sym, o.position_side)
            f = self._execute_fill(
                o,
                fill_qty=qty_to_fill,
                fill_price=bar.open,
                fee_rate=self.config.fee_schedule.maker_rate,
                ts=bar.ts,
            )
            if f is not None:
                self._record_flat_limit_entry(o, was_flat)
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
            if self._is_blocked_same_bar_limit_tp(o):
                continue
            qty_to_fill = o.remaining
            if vol_cap is not None:
                avail_vol = max(ZERO, vol_cap - bar_filled_qty)
                if avail_vol <= ZERO:
                    break
                qty_to_fill = min(qty_to_fill, avail_vol)
            was_flat = self._is_position_flat(sym, o.position_side)
            f = self._execute_fill(
                o,
                fill_qty=qty_to_fill,
                fill_price=bar.open,
                fee_rate=self.config.fee_schedule.maker_rate,
                ts=bar.ts,
            )
            if f is not None:
                self._record_flat_limit_entry(o, was_flat)
                new_fills.append(f)
                bar_filled_qty += f.amount

        if check_liquidation_here and inst.is_futures and self.config.check_liquidation:
            liq_fills = self._check_liquidation_segment(sym, bar.open, bar.open, bar.ts)
            new_fills.extend(liq_fills)

        return new_fills, bar_filled_qty, vol_cap

    def _step_bar_intraday_segments(
        self,
        bar: Bar,
        vol_cap: Optional[Decimal],
        bar_filled_qty: Decimal,
    ) -> List[Fill]:
        """单标的盘中价格子段撮合与强平判定。"""
        sym = bar.symbol
        inst = self._inst(sym)
        new_fills: List[Fill] = []
        segments = self._bar_segments(bar)
        for p_start, p_end in segments:
            has_open = any(
                o.symbol == sym and o.status is OrderStatus.OPEN
                for o in self.orders.values()
            )
            has_fut_pos = inst.is_futures and self.config.check_liquidation and any(
                p.signed_contracts != ZERO for _, _, p in self._iter_futures_positions(sym)
            )
            if not has_open and not has_fut_pos:
                break

            if p_end < p_start:
                long_liq_px = self._estimate_liquidation_price_for_direction(sym, is_long=True) if has_fut_pos else None
                if long_liq_px is not None and p_end <= long_liq_px:
                    sl_pre, bar_filled_qty = self._trigger_stop_limits(
                        sym, p_start, p_end, bar.ts, vol_cap, bar_filled_qty,
                        side_filter=Side.SELL, stop_gt=long_liq_px,
                    )
                    new_fills.extend(sl_pre)
                    new_fills.extend(
                        self._fill_stop_markets_down(sym, p_start, p_end, bar.ts, stop_gt=long_liq_px)
                    )
                    new_fills.extend(
                        self._check_liquidation_segment(sym, p_start, p_end, bar.ts, direction="long")
                    )

                sl_f, bar_filled_qty = self._trigger_stop_limits(
                    sym, p_start, p_end, bar.ts, vol_cap, bar_filled_qty,
                )
                new_fills.extend(sl_f)
                new_fills.extend(self._fill_stop_markets_down(sym, p_start, p_end, bar.ts))
                lim_f, bar_filled_qty = self._fill_limit_buys(sym, p_start, p_end, bar.ts, vol_cap, bar_filled_qty)
                new_fills.extend(lim_f)

                if inst.is_futures and self.config.check_liquidation:
                    new_fills.extend(self._check_liquidation_segment(sym, p_start, p_end, bar.ts))

            elif p_end > p_start:
                short_liq_px = self._estimate_liquidation_price_for_direction(sym, is_long=False) if has_fut_pos else None
                if short_liq_px is not None and p_end >= short_liq_px:
                    sl_pre, bar_filled_qty = self._trigger_stop_limits(
                        sym, p_start, p_end, bar.ts, vol_cap, bar_filled_qty,
                        side_filter=Side.BUY, stop_lt=short_liq_px,
                    )
                    new_fills.extend(sl_pre)
                    new_fills.extend(
                        self._fill_stop_markets_up(sym, p_start, p_end, bar.ts, stop_lt=short_liq_px)
                    )
                    new_fills.extend(
                        self._check_liquidation_segment(sym, p_start, p_end, bar.ts, direction="short")
                    )

                sl_f, bar_filled_qty = self._trigger_stop_limits(
                    sym, p_start, p_end, bar.ts, vol_cap, bar_filled_qty,
                )
                new_fills.extend(sl_f)
                new_fills.extend(self._fill_stop_markets_up(sym, p_start, p_end, bar.ts))
                lim_f, bar_filled_qty = self._fill_limit_sells(sym, p_start, p_end, bar.ts, vol_cap, bar_filled_qty)
                new_fills.extend(lim_f)

                if inst.is_futures and self.config.check_liquidation:
                    new_fills.extend(self._check_liquidation_segment(sym, p_start, p_end, bar.ts))

            else:
                sl_f, bar_filled_qty = self._trigger_stop_limits(
                    sym, p_start, p_end, bar.ts, vol_cap, bar_filled_qty,
                )
                new_fills.extend(sl_f)
                new_fills.extend(self._fill_stop_markets_down(sym, p_start, p_end, bar.ts))
                new_fills.extend(self._fill_stop_markets_up(sym, p_start, p_end, bar.ts))
                lim_b, bar_filled_qty = self._fill_limit_buys(sym, p_start, p_end, bar.ts, vol_cap, bar_filled_qty)
                new_fills.extend(lim_b)
                lim_s, bar_filled_qty = self._fill_limit_sells(sym, p_start, p_end, bar.ts, vol_cap, bar_filled_qty)
                new_fills.extend(lim_s)
                if inst.is_futures and self.config.check_liquidation:
                    new_fills.extend(self._check_liquidation_segment(sym, p_start, p_end, bar.ts))
        return new_fills

    def _run_joint_liquidation_pass(
        self,
        bars: Sequence[Bar],
        price_by_symbol: Dict[str, Decimal],
    ) -> List[Fill]:
        """在同步估值快照下对本批次全部全仓/合约标的执行联合强平检查，消除字典序与前视偏差。"""
        if not self.config.check_liquidation:
            return []
        for sym, px in price_by_symbol.items():
            self.last_prices[sym] = px

        liq_fills: List[Fill] = []
        # 迭代直至收敛：某品种强平会改变全仓余额与维持保证金需求
        for _ in range(len(bars) + 1):
            round_fills: List[Fill] = []
            for b in bars:
                inst = self._inst(b.symbol)
                if not inst.is_futures:
                    continue
                px = price_by_symbol[b.symbol]
                round_fills.extend(self._check_liquidation_segment(b.symbol, px, px, b.ts))
            if not round_fills:
                break
            liq_fills.extend(round_fills)
        return liq_fills

    def step_bars(self, bars: Sequence[Bar]) -> List[Fill]:
        """推进同一时间戳批次的多标的 K 线（P2-01 全品种同步分段估值与联合强平，彻底消除 b.close 前视）。

        1. 开盘同步阶段：全品种更新为 ``bar.open``，处理计息/资金费/next_open 市价与跳空挂单，并执行全品种开盘联合强平；
        2. 盘中同步阶段：在无 ``b.close`` 前视下执行各标的盘中子段撮合，随后同步切换为各标的悲观极值执行跨品种联合强平；
        3. 收盘结算阶段：统一推进所有标的至 ``bar.close`` 并写入已收盘历史。
        """
        if not bars:
            return []
        if len(bars) == 1:
            return self.step_bar(bars[0])

        for b in bars:
            self._inst(b.symbol)

        prev_ts = self.now_ts
        batch_ts = bars[0].ts
        self.now_ts = batch_ts
        all_fills: List[Fill] = []
        self._bar_flat_limit_entries = {}

        try:
            # 阶段 0：全品种同步设为开盘价（严禁用 b.close 预写 last_prices）
            open_prices: Dict[str, Decimal] = {}
            for b in bars:
                open_prices[b.symbol] = b.open
                self.last_prices[b.symbol] = b.open

            # 现货杠杆借币计息（同时间戳批次只计一次）
            if self.config.borrow_rate_hourly > ZERO and prev_ts > 0 and batch_ts > prev_ts:
                self._accrue_borrow_interest(batch_ts, prev_ts)

            # 阶段 1：各品种开盘撮合 + 全品种开盘联合强平
            bar_state: Dict[str, Tuple[Decimal, Optional[Decimal]]] = {}
            for b in bars:
                fills_open, filled_qty, vol_cap = self._step_bar_open_phase(
                    b, check_liquidation_here=False
                )
                all_fills.extend(fills_open)
                bar_state[b.symbol] = (filled_qty, vol_cap)

            all_fills.extend(self._run_joint_liquidation_pass(bars, open_prices))

            # 阶段 2a：盘中子段撮合（其他品种维持开盘价，绝无收盘价前视）
            for b in bars:
                filled_qty, vol_cap = bar_state[b.symbol]
                all_fills.extend(
                    self._step_bar_intraday_segments(b, vol_cap, filled_qty)
                )

            # 阶段 2b：全品种同步悲观极值跨品种联合强平检查
            pessimistic_prices = {b.symbol: self._pessimistic_bar_price(b) for b in bars}
            all_fills.extend(self._run_joint_liquidation_pass(bars, pessimistic_prices))

            # 阶段 3：收盘同步结算
            for b in bars:
                self.last_bars[b.symbol] = b
                self.last_prices[b.symbol] = b.close
                self._bar_history.setdefault(b.symbol, []).append(b)
        finally:
            self._bar_flat_limit_entries = {}

        return all_fills

    def step_bar(self, bar: Bar) -> List[Fill]:
        """推进单根已收盘 K 线：借币计息 -> 资金费率 -> 市价/跳空/子段撮合与强平 -> 更新参考价。"""
        sym = bar.symbol
        self._inst(sym)
        prev_ts = self.now_ts
        self.now_ts = bar.ts

        new_fills: List[Fill] = []
        self._bar_flat_limit_entries = {}
        try:
            # 0. 现货杠杆借币计息
            if self.config.borrow_rate_hourly > ZERO and prev_ts > 0 and bar.ts > prev_ts:
                self._accrue_borrow_interest(bar.ts, prev_ts)

            # 1-3a. 开盘阶段
            open_fills, bar_filled_qty, vol_cap = self._step_bar_open_phase(
                bar, check_liquidation_here=True
            )
            new_fills.extend(open_fills)

            # 3b. 盘中价格子段撮合与强平判定
            new_fills.extend(
                self._step_bar_intraday_segments(bar, vol_cap, bar_filled_qty)
            )

            # 4. 更新最新行情与已收盘历史（严格无前视）
            self.last_bars[sym] = bar
            self.last_prices[sym] = bar.close
            self._bar_history.setdefault(sym, []).append(bar)
        finally:
            self._bar_flat_limit_entries = {}
        return new_fills

    def _fill_stop_markets_down(
        self,
        sym: str,
        p_start: Decimal,
        p_end: Decimal,
        bar_ts: int,
        *,
        stop_gt: Optional[Decimal] = None,
    ) -> List[Fill]:
        fills: List[Fill] = []
        open_stops = [
            o for o in self.orders.values()
            if o.symbol == sym and o.status is OrderStatus.OPEN and o.order_type == "stop_market" and o.side is Side.SELL
        ]
        for o in sorted(open_stops, key=lambda o: (-o.price, o.created_ts)):
            if stop_gt is not None and not (o.price > stop_gt):
                continue
            if p_start <= o.price or p_end <= o.price:
                trig_px = min(o.price, p_start)
                exec_px = self._taker_exec_price(Side.SELL, trig_px)
                f = self._execute_fill(
                    o,
                    fill_qty=o.remaining,
                    fill_price=exec_px,
                    fee_rate=self.config.fee_schedule.taker_rate,
                    ts=bar_ts,
                    slippage_ref=trig_px,
                )
                if f is not None:
                    fills.append(f)
        return fills

    def _fill_stop_markets_up(
        self,
        sym: str,
        p_start: Decimal,
        p_end: Decimal,
        bar_ts: int,
        *,
        stop_lt: Optional[Decimal] = None,
    ) -> List[Fill]:
        fills: List[Fill] = []
        open_stops = [
            o for o in self.orders.values()
            if o.symbol == sym and o.status is OrderStatus.OPEN and o.order_type == "stop_market" and o.side is Side.BUY
        ]
        for o in sorted(open_stops, key=lambda o: (o.price, o.created_ts)):
            if stop_lt is not None and not (o.price < stop_lt):
                continue
            if p_start >= o.price or p_end >= o.price:
                trig_px = max(o.price, p_start)
                exec_px = self._taker_exec_price(Side.BUY, trig_px)
                f = self._execute_fill(
                    o,
                    fill_qty=o.remaining,
                    fill_price=exec_px,
                    fee_rate=self.config.fee_schedule.taker_rate,
                    ts=bar_ts,
                    slippage_ref=trig_px,
                )
                if f is not None:
                    fills.append(f)
        return fills

    def _fill_limit_buys(
        self,
        sym: str,
        p_start: Decimal,
        p_end: Decimal,
        bar_ts: int,
        vol_cap: Optional[Decimal],
        bar_filled_qty: Decimal,
    ) -> Tuple[List[Fill], Decimal]:
        fills: List[Fill] = []
        buy_candidates = sorted(
            (
                o for o in self.orders.values()
                if o.symbol == sym
                and o.status is OrderStatus.OPEN
                and o.order_type == "limit"
                and o.side is Side.BUY
            ),
            key=lambda o: (-o.price, o.created_ts),
        )
        for o in buy_candidates:
            if self._is_blocked_same_bar_limit_tp(o):
                continue
            if not self._limit_triggered(o.side, o.price, p_start, p_end):
                continue
            qty_to_fill = o.remaining
            if vol_cap is not None:
                avail_vol = max(ZERO, vol_cap - bar_filled_qty)
                if avail_vol <= ZERO:
                    break
                qty_to_fill = min(qty_to_fill, avail_vol)
            was_flat = self._is_position_flat(sym, o.position_side)
            fill_px = min(o.price, p_start)
            f = self._execute_fill(
                o,
                fill_qty=qty_to_fill,
                fill_price=fill_px,
                fee_rate=self.config.fee_schedule.maker_rate,
                ts=bar_ts,
            )
            if f is not None:
                self._record_flat_limit_entry(o, was_flat)
                fills.append(f)
                bar_filled_qty += f.amount
        return fills, bar_filled_qty

    def _fill_limit_sells(
        self,
        sym: str,
        p_start: Decimal,
        p_end: Decimal,
        bar_ts: int,
        vol_cap: Optional[Decimal],
        bar_filled_qty: Decimal,
    ) -> Tuple[List[Fill], Decimal]:
        fills: List[Fill] = []
        sell_candidates = sorted(
            (
                o for o in self.orders.values()
                if o.symbol == sym
                and o.status is OrderStatus.OPEN
                and o.order_type == "limit"
                and o.side is Side.SELL
            ),
            key=lambda o: (o.price, o.created_ts),
        )
        for o in sell_candidates:
            if self._is_blocked_same_bar_limit_tp(o):
                continue
            if not self._limit_triggered(o.side, o.price, p_start, p_end):
                continue
            qty_to_fill = o.remaining
            if vol_cap is not None:
                avail_vol = max(ZERO, vol_cap - bar_filled_qty)
                if avail_vol <= ZERO:
                    break
                qty_to_fill = min(qty_to_fill, avail_vol)
            was_flat = self._is_position_flat(sym, o.position_side)
            fill_px = max(o.price, p_start)
            f = self._execute_fill(
                o,
                fill_qty=qty_to_fill,
                fill_price=fill_px,
                fee_rate=self.config.fee_schedule.maker_rate,
                ts=bar_ts,
            )
            if f is not None:
                self._record_flat_limit_entry(o, was_flat)
                fills.append(f)
                bar_filled_qty += f.amount
        return fills, bar_filled_qty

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
                return True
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
        truncated_reduce_only = False

        # reduce_only / 双向平仓保护：不允许超仓
        if inst.is_futures and order.reduce_only:
            pos = self._get_pos_state(order.symbol, order.position_side)
            if pos.signed_contracts == ZERO:
                self.cancel_order(order.order_id, order.symbol)
                return None
            if (pos.signed_contracts > ZERO and order.side is Side.BUY) or (
                pos.signed_contracts < ZERO and order.side is Side.SELL
            ):
                self.cancel_order(order.order_id, order.symbol)
                return None
            avail_pos = abs(pos.signed_contracts)
            if order.remaining > avail_pos:
                truncated_reduce_only = True
            fill_qty = min(fill_qty, avail_pos)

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
            if fee_ccy == self.config.quote_currency:
                self.total_slippage_quote += slip_cost

        self._record_fee_stats(fee, fee_ccy, inst)
        if fee_ccy == self.config.quote_currency:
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
        elif truncated_reduce_only:
            # P1-08: reduce_only 被持仓量截断成交后，立即撤销剩余挂单
            self._release_reservation(order)
            order.status = OrderStatus.CANCELED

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
        self._index_fill(
            fill,
            strategy_id=order.strategy_id,
            account_id=order.account_id,
            position_side=order.position_side,
            notional=notional,
        )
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
            self._record_spot_lot(order, Side.BUY, fill_qty, fill_price, fee, ts)
        else:
            proceeds = fill_qty * fill_price - fee
            rel = min(fill_qty, order.reserved_amount, b_bal.used)
            order.reserved_amount -= rel
            b_bal.used -= rel
            b_bal.total -= fill_qty
            b_bal.free = b_bal.total - b_bal.used

            q_bal.free += proceeds
            q_bal.total += proceeds
            self._record_spot_lot(order, Side.SELL, fill_qty, fill_price, fee, ts)

    def _record_spot_lot(
        self,
        order: _SimOrder,
        side: Side,
        qty: Decimal,
        price: Decimal,
        fee: Decimal,
        ts: int,
    ) -> None:
        lots = self._lots[order.symbol]
        fee_per_unit = fee / qty if qty > ZERO else ZERO
        if side is Side.BUY:
            lots.append(
                _Lot(
                    ts=ts,
                    side=Side.BUY,
                    price=price,
                    qty=qty,
                    fee_per_unit=fee_per_unit,
                    strategy_id=order.strategy_id,
                    account_id=order.account_id,
                )
            )
            return
        rem = qty
        while rem > ZERO and lots:
            lot = lots[0]
            matched = min(rem, lot.qty)
            gross = (price - lot.price) * matched
            fees = (lot.fee_per_unit + fee_per_unit) * matched
            net = gross - fees
            self.realized_pnl_total += net
            self._record_round_trip(
                RoundTrip(
                    symbol=order.symbol,
                    side=Side.BUY,
                    entry_ts=lot.ts,
                    exit_ts=ts,
                    entry_price=lot.price,
                    exit_price=price,
                    qty=matched,
                    gross_pnl=gross,
                    fees=fees,
                    net_pnl=net,
                    strategy_id=order.strategy_id or lot.strategy_id,
                    account_id=order.account_id or lot.account_id,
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
        pos = self._get_pos_state(order.symbol, order.position_side)
        settle = inst.settle_currency or self.config.quote_currency
        bal = self._balance(settle)

        # 先扣手续费
        bal.total -= fee
        bal.free = bal.total - bal.used

        signed_delta = fill_qty if order.side is Side.BUY else -fill_qty
        fee_per_unit = fee / fill_qty if fill_qty > ZERO else ZERO
        lots = self._get_lots(order.symbol, order.position_side)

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
            lots.append(
                _Lot(
                    ts=ts,
                    side=order.side,
                    price=fill_price,
                    qty=fill_qty,
                    fee_per_unit=fee_per_unit,
                    strategy_id=order.strategy_id,
                    account_id=order.account_id,
                    position_side=order.position_side,
                )
            )
        else:
            # 减仓 / 平仓 / 反手（双向持仓下已在 _execute_fill 限制不可超仓反手）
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
                self._record_round_trip(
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
                        strategy_id=order.strategy_id or lot.strategy_id,
                        account_id=order.account_id or lot.account_id,
                        position_side=order.position_side or lot.position_side,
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
                lots.append(
                    _Lot(
                        ts=ts,
                        side=order.side,
                        price=fill_price,
                        qty=open_qty,
                        fee_per_unit=fee_per_unit,
                        strategy_id=order.strategy_id,
                        account_id=order.account_id,
                        position_side=order.position_side,
                    )
                )
            else:
                pos.signed_contracts += signed_delta
                if pos.signed_contracts == ZERO:
                    pos.entry_price = ZERO

        if self.hedge_mode:
            self._sync_net_position(order.symbol)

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
        inst = self._inst(symbol)
        settle = inst.settle_currency or self.config.quote_currency
        bal = self._balance(settle)

        while idx < len(events) and events[idx].ts <= bar.ts:
            evt = events[idx]
            idx += 1
            # P0-13: evt.ts == bar.ts 时使用 bar.open 消除 1 根 K 线前视偏差
            mark_px = bar.open
            for _, _, pos in self._iter_futures_positions(symbol):
                if pos.signed_contracts == ZERO:
                    continue
                notional = self._notional(pos.signed_contracts, mark_px, inst)
                direction = ONE if pos.signed_contracts > ZERO else -ONE
                payment = direction * notional * evt.rate
                bal.total -= payment
                bal.free = bal.total - bal.used
                self._record_funding_stats(payment, settle, inst)
        self._funding_cursor[symbol] = idx

    def _estimate_liquidation_price_for_direction(self, symbol: str, *, is_long: bool) -> Optional[Decimal]:
        """估算多/空持仓的理论强平触发价，用于子段内判定止损单与强平的先后顺序。"""
        inst = self._inst(symbol)
        settle = inst.settle_currency or self.config.quote_currency
        wallet = self._balance(settle).total
        best_px: Optional[Decimal] = None

        for _, ps, pos in self._iter_futures_positions(symbol):
            if pos.signed_contracts == ZERO:
                continue
            if is_long and pos.signed_contracts < ZERO:
                continue
            if (not is_long) and pos.signed_contracts > ZERO:
                continue
            qty = abs(pos.signed_contracts) * inst.precision.contract_size
            if qty <= ZERO or pos.entry_price <= ZERO:
                continue

            if inst.margin_mode is MarginMode.ISOLATED:
                eq_before = self._notional(pos.signed_contracts, pos.entry_price, inst) / inst.leverage
            else:
                other_upnl = self._other_positions_upnl(symbol, ps, settle)
                other_mm = self._other_positions_maint_margin(symbol, ps, settle)
                eq_before = wallet + other_upnl - other_mm

            notional_entry = self._notional(pos.signed_contracts, pos.entry_price, inst)
            mmr = inst.mmr_for_notional(notional_entry)
            if inst.is_inverse:
                # 反向合约：eq_before + signed_qty * (1/entry - 1/P) <= (qty/P) * mmr
                if is_long:
                    denom = eq_before + qty / pos.entry_price
                    if denom <= ZERO:
                        liq_px = Decimal("Infinity")
                    else:
                        liq_px = qty * (ONE + mmr) / denom
                else:
                    denom = qty / pos.entry_price - eq_before
                    if denom <= ZERO:
                        continue
                    liq_px = qty * (ONE - mmr) / denom
            else:
                # 线性合约：eq_before + signed_qty * (P - entry) <= qty * P * mmr
                if is_long:
                    denom = qty * (ONE - mmr)
                    if denom <= ZERO:
                        continue
                    liq_px = (qty * pos.entry_price - eq_before) / denom
                else:
                    denom = qty * (ONE + mmr)
                    if denom <= ZERO:
                        continue
                    liq_px = (qty * pos.entry_price + eq_before) / denom

            if liq_px > ZERO:
                if best_px is None:
                    best_px = liq_px
                elif is_long:
                    best_px = max(best_px, liq_px)
                else:
                    best_px = min(best_px, liq_px)
        return best_px

    def _other_positions_upnl(
        self,
        exclude_symbol: str,
        exclude_ps: Optional[str],
        settle: str,
    ) -> Decimal:
        other_upnl = ZERO
        for other_sym, other_ps, other_pos in self._iter_futures_positions():
            if other_sym == exclude_symbol and other_ps == exclude_ps:
                continue
            if other_pos.signed_contracts == ZERO:
                continue
            other_inst = self._inst(other_sym)
            if (other_inst.settle_currency or self.config.quote_currency) != settle:
                continue
            px = self.last_prices.get(other_sym)
            if px is not None:
                other_upnl += self._unrealized_pnl(other_pos.signed_contracts, other_pos.entry_price, px, other_inst)
        return other_upnl

    def _other_positions_maint_margin(
        self,
        exclude_symbol: str,
        exclude_ps: Optional[str],
        settle: str,
    ) -> Decimal:
        """累加全仓账户下除当前仓位外所有其他活跃合约持仓的维持保证金 (P2-01)。"""
        other_mm = ZERO
        for other_sym, other_ps, other_pos in self._iter_futures_positions():
            if other_sym == exclude_symbol and other_ps == exclude_ps:
                continue
            if other_pos.signed_contracts == ZERO:
                continue
            other_inst = self._inst(other_sym)
            if other_inst.margin_mode is MarginMode.ISOLATED:
                continue
            if (other_inst.settle_currency or self.config.quote_currency) != settle:
                continue
            px = self.last_prices.get(other_sym)
            if px is None:
                px = other_pos.entry_price
            if px > ZERO:
                other_notional = self._notional(other_pos.signed_contracts, px, other_inst)
                other_mmr = other_inst.mmr_for_notional(other_notional)
                other_mm += other_notional * other_mmr
        return other_mm

    def _check_liquidation_segment(
        self,
        symbol: str,
        p_start: Decimal,
        p_end: Decimal,
        bar_ts: int,
        *,
        direction: Optional[str] = None,
    ) -> List[Fill]:
        """在价格子段 ``(p_start, p_end)`` 内检查强平，生成正式 Fill/RoundTrip 并处理全仓穿仓负债。"""
        inst = self._inst(symbol)
        settle = inst.settle_currency or self.config.quote_currency
        lo, hi = (p_end, p_start) if p_end <= p_start else (p_start, p_end)
        liq_fills: List[Fill] = []

        for _, ps, pos in self._iter_futures_positions(symbol):
            if pos.signed_contracts == ZERO:
                continue
            is_long = pos.signed_contracts > ZERO
            if direction == "long" and not is_long:
                continue
            if direction == "short" and is_long:
                continue

            worst_px = lo if is_long else hi
            wallet = self._balance(settle).total
            other_upnl = self._other_positions_upnl(symbol, ps, settle)

            worst_upnl = self._unrealized_pnl(pos.signed_contracts, pos.entry_price, worst_px, inst)
            notional_worst = self._notional(pos.signed_contracts, worst_px, inst)
            mmr = inst.mmr_for_notional(notional_worst)

            if inst.margin_mode is MarginMode.ISOLATED:
                maint_margin = notional_worst * mmr
                pos_im = self._notional(pos.signed_contracts, pos.entry_price, inst) / inst.leverage
                worst_equity = pos_im + worst_upnl
                equity_before = pos_im
            else:
                other_mm = self._other_positions_maint_margin(symbol, ps, settle)
                maint_margin = notional_worst * mmr + other_mm
                worst_equity = wallet + other_upnl + worst_upnl
                equity_before = wallet + other_upnl

            if worst_equity <= maint_margin:
                # 强平：撤掉该标的（双向模式下对应方向）全部挂单，按最坏价强平
                self.cancel_all(symbol, position_side=ps if self.hedge_mode else None)
                close_side = Side.SELL if is_long else Side.BUY
                qty = abs(pos.signed_contracts)
                fee = notional_worst * self.config.fee_schedule.taker_rate
                realized = worst_upnl
                bal = self._balance(settle)
                deficit = ZERO

                if inst.margin_mode is MarginMode.ISOLATED:
                    pos_im = self._notional(pos.signed_contracts, pos.entry_price, inst) / inst.leverage
                    net_loss = -(realized - fee)
                    if bal.total > pos_im and net_loss > pos_im:
                        bal.total -= pos_im
                    else:
                        bal.total = max(ZERO, bal.total + realized - fee)
                else:
                    new_total = bal.total + realized - fee
                    if new_total < ZERO:
                        deficit = -new_total
                        self.bankruptcy_deficit += deficit
                        self.bankruptcy_deficit_by_currency[settle] = (
                            self.bankruptcy_deficit_by_currency.get(settle, ZERO) + deficit
                        )
                        bal.total = ZERO
                    else:
                        bal.total = new_total
                bal.used = min(bal.used, bal.total)
                bal.free = max(ZERO, bal.total - bal.used)

                self._record_fee_stats(fee, settle, inst)
                if settle == self.config.quote_currency:
                    self.turnover_quote += notional_worst
                self.realized_pnl_total += realized
                pos.realized_pnl += realized

                # 生成正式 FIFO RoundTrip（使 metrics 胜率/盈亏比/平均亏损包含爆仓）
                lots = self._get_lots(symbol, ps)
                fee_per_unit = fee / qty if qty > ZERO else ZERO
                first_strat_id: Optional[str] = None
                rem = qty
                while rem > ZERO and lots:
                    lot = lots[0]
                    if first_strat_id is None and lot.strategy_id:
                        first_strat_id = lot.strategy_id
                    matched = min(rem, lot.qty)
                    lot_signed = matched if lot.side is Side.BUY else -matched
                    gross = self._unrealized_pnl(lot_signed, lot.price, worst_px, inst)
                    rt_fees = (lot.fee_per_unit + fee_per_unit) * matched
                    self._record_round_trip(
                        RoundTrip(
                            symbol=symbol,
                            side=lot.side,
                            entry_ts=lot.ts,
                            exit_ts=bar_ts,
                            entry_price=lot.price,
                            exit_price=worst_px,
                            qty=matched,
                            gross_pnl=gross,
                            fees=rt_fees,
                            net_pnl=gross - rt_fees,
                            strategy_id=lot.strategy_id,
                            account_id=lot.account_id or self.account_id,
                            position_side=ps or lot.position_side,
                        )
                    )
                    lot.qty -= matched
                    rem -= matched
                    if lot.qty <= ZERO:
                        lots.popleft()
                lots.clear()

                # 生成正式强平 Fill，供引擎触发 on_fill 回调
                liq_oid = self._next_order_id()
                liq_fill = Fill(
                    trade_id=self._next_trade_id(),
                    order_id=liq_oid,
                    symbol=symbol,
                    side=close_side,
                    price=worst_px,
                    amount=qty,
                    fee_cost=fee,
                    fee_currency=settle,
                    timestamp=bar_ts,
                )
                self._index_fill(
                    liq_fill,
                    strategy_id=first_strat_id,
                    account_id=self.account_id,
                    position_side=ps,
                    notional=notional_worst,
                )
                liq_fills.append(liq_fill)

                pos.signed_contracts = ZERO
                pos.entry_price = ZERO
                if self.hedge_mode:
                    self._sync_net_position(symbol)

                self.liquidations.append(
                    LiquidationEvent(
                        ts=bar_ts,
                        symbol=symbol,
                        side="long" if close_side is Side.SELL else "short",
                        contracts=qty,
                        liquidation_price=worst_px,
                        equity_before=equity_before,
                        maintenance_margin=maint_margin,
                        loss=abs(realized) + fee,
                        bankruptcy_deficit=deficit,
                        position_side=ps,
                        strategy_id=first_strat_id,
                        account_id=self.account_id,
                    )
                )
        return liq_fills

    def _check_liquidation(self, symbol: str, bar: Bar) -> List[Fill]:
        """兼容保留的整根 bar 强平入口（委托给子段强平判定）。"""
        return self._check_liquidation_segment(symbol, bar.high, bar.low, bar.ts)

    # ------------------------------------------------------------------ #
    # 账户查询、净值计算与虚拟账本归因
    # ------------------------------------------------------------------ #

    def _futures_used_margin(self, settle: str) -> Decimal:
        """计算某结算币种下合约持仓与活动非减仓挂单占用的初始保证金总和。"""
        used_im = ZERO
        for sym, _, pos in self._iter_futures_positions():
            inst = self._inst(sym)
            if (inst.settle_currency or self.config.quote_currency) != settle:
                continue
            px = self.last_prices.get(sym) or pos.entry_price
            if pos.signed_contracts != ZERO and px > ZERO:
                used_im += self._notional(pos.signed_contracts, px, inst) / inst.leverage
        for o in self.orders.values():
            if o.status is OrderStatus.OPEN and not o.reduce_only:
                inst = self._inst(o.symbol)
                if inst.is_futures and (inst.settle_currency or self.config.quote_currency) == settle:
                    used_im += self._notional(o.remaining, o.price, inst) / inst.leverage
        return used_im

    def _futures_available_margin(self, settle: str) -> Decimal:
        bal = self._balance(settle)
        equity = bal.total
        for sym, _, pos in self._iter_futures_positions():
            inst = self._inst(sym)
            if (inst.settle_currency or self.config.quote_currency) != settle:
                continue
            px = self.last_prices.get(sym) or pos.entry_price
            if pos.signed_contracts != ZERO and px > ZERO:
                equity += self._unrealized_pnl(pos.signed_contracts, pos.entry_price, px, inst)
        used_im = self._futures_used_margin(settle)
        return equity - used_im

    def get_balance_snapshot(self, currency: str) -> Balance:
        """返回包含合约冻结保证金 ``used`` 与可用 ``free`` 的实时余额快照（P1-08）。"""
        bal = self._balance(currency)
        futures_im = self._futures_used_margin(currency)
        total_used = bal.used + futures_im
        if bal.total > ZERO:
            total_used = min(bal.total, total_used)
            free_amt = max(ZERO, bal.total - total_used)
        else:
            total_used = ZERO
            free_amt = ZERO
        return Balance(
            currency=bal.currency,
            free=free_amt,
            used=total_used,
            total=bal.total,
            debt=bal.debt,
        )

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
        for sym, _, pos in self._iter_futures_positions():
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
        for sym, _, pos in self._iter_futures_positions():
            if pos.signed_contracts == ZERO:
                continue
            inst = self._inst(sym)
            if (inst.settle_currency or self.config.quote_currency) != q:
                continue
            px = self.last_prices.get(sym)
            if px is not None:
                upnl += self._unrealized_pnl(pos.signed_contracts, pos.entry_price, px, inst)
        return upnl

    def _build_position_obj(self, symbol: str, pos: _PositionState, inst: InstrumentConfig) -> Position:
        px = self.last_prices.get(symbol)
        if pos.signed_contracts == ZERO:
            return Position(
                symbol=symbol,
                side=pos.position_side or "net",
                contracts=ZERO,
                contract_size=inst.precision.contract_size,
                leverage=inst.leverage,
                margin_mode=inst.margin_mode,
            )
        notional = self._notional(pos.signed_contracts, px, inst) if px else None
        upnl = self._unrealized_pnl(pos.signed_contracts, pos.entry_price, px, inst) if px else None
        side_str = pos.position_side or ("long" if pos.signed_contracts > ZERO else "short")
        return Position(
            symbol=symbol,
            side=side_str,
            contracts=abs(pos.signed_contracts),
            contract_size=inst.precision.contract_size,
            notional=notional,
            entry_price=pos.entry_price,
            mark_price=px,
            unrealized_pnl=upnl,
            leverage=inst.leverage,
            margin_mode=inst.margin_mode,
        )

    def get_position(self, symbol: str, *, position_side: Optional[str] = None) -> Optional[Position]:
        inst = self._inst(symbol)
        if not inst.is_futures:
            return None
        pos = self._get_pos_state(symbol, position_side)
        return self._build_position_obj(symbol, pos, inst)

    def get_positions(
        self,
        symbol: Optional[str] = None,
        *,
        include_zero: bool = False,
    ) -> List[Position]:
        """查询合约持仓列表（双向模式下分别返回 long/short；默认过滤零持仓对齐实盘）。"""
        out: List[Position] = []
        for sym, _, pos in self._iter_futures_positions(symbol):
            inst = self._inst(sym)
            p_obj = self._build_position_obj(sym, pos, inst)
            if include_zero or p_obj.contracts > ZERO:
                out.append(p_obj)
        return out

    def get_bar_history(
        self,
        symbol: str,
        *,
        since: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> List[Bar]:
        """返回截至当前 ``now_ts`` 的已收盘历史 K 线（严格无前视）。"""
        self._inst(symbol)
        bars = self._bar_history.get(symbol, [])
        if since is not None:
            ts_list = [b.ts for b in bars]
            start = bisect.bisect_left(ts_list, since)
            sliced = bars[start:]
            if limit is not None:
                return [] if limit <= 0 else sliced[:limit]
            return list(sliced)
        if limit is not None:
            return [] if limit <= 0 else list(bars[-limit:])
        return list(bars)

    def get_fills_indexed(
        self,
        symbol: str,
        *,
        since: Optional[int] = None,
        order_id: Optional[str] = None,
    ) -> List[Fill]:
        """按 ``order_id`` / ``symbol`` 索引与二分时间戳查询成交，消除 O(N^2) 扫描。"""
        if order_id is not None:
            fills = self._fills_by_order_id.get(order_id, [])
            return [
                f for f in fills
                if f.symbol == symbol and (since is None or (f.timestamp or 0) >= since)
            ]
        fills = self._fills_by_symbol.get(symbol, [])
        if not fills:
            return []
        if since is None:
            return list(fills)
        ts_list = self._fill_ts_by_symbol.get(symbol, [])
        idx = bisect.bisect_left(ts_list, since)
        return list(fills[idx:])

    def get_open_orders(self, symbol: Optional[str] = None) -> List[OrderResult]:
        return [
            self._to_order_result(o)
            for o in self.orders.values()
            if o.status is OrderStatus.OPEN and (symbol is None or o.symbol == symbol)
        ]

    def get_funding_rate(self, symbol: str) -> FundingRate:
        self._inst(symbol)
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
        if inst.is_futures:
            px = self.last_prices.get(symbol)
            if px is not None:
                total_mm = ZERO
                for _, _, pos in self._iter_futures_positions(symbol):
                    if pos.signed_contracts != ZERO:
                        notional = self._notional(pos.signed_contracts, px, inst)
                        total_mm += notional * inst.mmr_for_notional(notional)
                if total_mm > ZERO:
                    ratio = (equity / total_mm) * Decimal("100")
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

    def strategy_attribution(self) -> Dict[str, StrategyAttribution]:
        """按 ``strategy_id`` 汇总虚拟账本绩效归因（P2-08）。"""
        sids = sorted(
            set(self._strategy_fills.keys())
            | set(self._strategy_round_trips.keys())
            | set(self._strategy_fees.keys())
        )
        out: Dict[str, StrategyAttribution] = {}
        for sid in sids:
            fills = self._strategy_fills.get(sid, [])
            rts = self._strategy_round_trips.get(sid, [])
            fees = self._strategy_fees.get(sid, ZERO)
            realized_gross = self._strategy_realized_pnl.get(sid, ZERO)
            turnover = self._strategy_turnover.get(sid, ZERO)
            wins = [rt.net_pnl for rt in rts if rt.net_pnl > ZERO]
            losses = [rt.net_pnl for rt in rts if rt.net_pnl < ZERO]
            win_rate: Optional[Decimal] = None
            profit_factor: Optional[Decimal] = None
            if rts:
                win_rate = Decimal(len(wins)) / Decimal(len(rts))
                loss_abs = abs(sum(losses, ZERO))
                if loss_abs > ZERO:
                    profit_factor = sum(wins, ZERO) / loss_abs
            out[sid] = StrategyAttribution(
                strategy_id=sid,
                account_id=self.account_id,
                total_fills=len(fills),
                total_round_trips=len(rts),
                realized_pnl=realized_gross,
                fees_paid=fees,
                net_pnl=realized_gross - fees,
                turnover_quote=turnover,
                win_rate=win_rate,
                profit_factor=profit_factor,
            )
        return out
