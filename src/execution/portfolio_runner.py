# -*- coding: utf-8 -*-
"""Unified Single-Margin-Pool Portfolio Runner (v3.1).

Drives RBOT (1h), DMRR (30m), and BBSS (30m) on a single 30m master clock sharing
ONE UnifiedMarginLedger, with:
- Strict Gate G5 non-intrusive DRAINING: when a router disables a strategy,
  only ``allow_new_entries=False`` is enforced; open positions continue to be
  managed by their native strategy software TP/SL with ZERO forced closes,
  ZERO SL/TP rewrites, and ZERO ``external_regime_override=True``.
- Dual execution modes:
    * ``CONTINUOUS_PERP``: CURRENT_CLOSE + gap-past-SL clamped to hard_sl +/- 10bp.
    * ``STRICT_EQUITY_GAP``: NEXT_OPEN + gap-past-SL filled at raw bar.open.
- Cost stress multiplier (``cost_multiplier=1.0`` or ``2.0``) scaling fees & slippage.
- 8h UTC funding settlement (00:00 / 08:00 / 16:00 UTC) and 30m account-level MMR check.
- Precomputable independent 1x Shadow Equity Streams for CAUSAL_INV_VOL weighting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from exbacktest.models import (
    BacktestConfig,
    Bar,
    FeeSchedule,
    FillConfig,
    InstrumentConfig,
    IntraBarPath,
    MarketFillTiming,
)
from exexec.models import ZERO, Fill, MarginMode, MarketPrecision, Side
from routing.types import (
    ALL_STRATEGY_IDS,
    STRATEGY_ID_TO_NAME,
    AllocationDecision,
    FundingProfile,
    RegimeState,
    StrategyLifecycle,
    WeightMode,
)
from routing.dynamic_leverage import (
    DrawdownBrakeTier,
    DynamicLeverageController,
    DynamicLeverageDecision,
)
from routing.strategy_registry import DEFAULT_STRATEGY_REGISTRY
from routing.weight_allocator import WeightAllocator
from strategies.soxl_data import (
    SYMBOL,
    TF_MS,
    CausalMarketFeed,
    EvalWindow,
    InstrumentSpec,
    SOXLSnapshot,
)
from strategies.soxl_paradigms import STRATEGY_REGISTRY

from .decision_engine import (
    AccountState,
    MarketSnapshot,
    OrderIntent,
    OrderIntentType,
    StrategyDecisionEngine,
)
from .margin_ledger import UnifiedMarginLedger

ONE = Decimal("1")
EIGHT_HOURS_MS = 8 * 3_600_000


@dataclass
class _VirtualPosView:
    symbol: str
    side: str
    contracts: Decimal
    entry_price: Decimal


@dataclass
class _QueuedOrder:
    id: str
    symbol: str
    side: Side
    qty: Decimal
    reduce_only: bool


class _VirtualSubBroker:
    """Minimal broker facade exposing InstrumentConfig & shared margin pool to SOXLBaseStrategy."""

    def __init__(
        self,
        ledger: UnifiedMarginLedger,
        inst: InstrumentConfig,
        config: BacktestConfig,
    ) -> None:
        self._ledger = ledger
        self._instrument = inst
        self.symbol = inst.symbol
        self.config = config
        self.last_prices: Dict[str, Decimal] = {self.symbol: Decimal("0")}

    def _inst(self, symbol: str) -> InstrumentConfig:
        return self._instrument

    def _futures_available_margin(self, settle_currency: str) -> Decimal:
        px = float(self.last_prices.get(self.symbol, ZERO))
        avail = self._ledger.available_margin(px) if px > 0 else self._ledger.cash
        return Decimal(f"{max(0.0, avail):.6f}")

    def _max_fee_rate(self) -> Decimal:
        return Decimal(f"{self._ledger.taker_fee_rate:.8f}")


class _VirtualStrategyContext:
    """Per-strategy BacktestContext backed by UnifiedMarginLedger with Gate G5 enforcement."""

    def __init__(
        self,
        strategy_id: str,
        ledger: UnifiedMarginLedger,
        broker: _VirtualSubBroker,
        *,
        continuous_perp: bool,
        spread_bp: Union[Decimal, float, str] = Decimal("2.0"),
        taker_slippage_bp: Union[Decimal, float, str] = Decimal("3.0"),
        cost_multiplier: Union[Decimal, float, str] = Decimal("1.0"),
        decision_engine: Optional[StrategyDecisionEngine] = None,
        reject_legacy_stubs: bool = False,
    ) -> None:
        self.strategy_id = strategy_id
        self.ledger = ledger
        self.broker = broker
        self.continuous_perp = bool(continuous_perp)
        self.adverse_slip_frac: Decimal = (
            (Decimal(str(spread_bp)) / Decimal("2") + Decimal(str(taker_slippage_bp)))
            * Decimal(str(cost_multiplier))
            / Decimal("10000")
        )
        self.decision_engine: Optional[StrategyDecisionEngine] = decision_engine
        self.reject_legacy_stubs: bool = bool(reject_legacy_stubs)
        self.emitted_intents: List[OrderIntent] = []

        self.now_ts: int = 0
        self.current_mark: Decimal = ZERO
        self.allocated_equity_quote: float = ledger.initial_cash
        self.allow_new_entries: bool = True
        self.blocked_new_entries: int = 0
        self.leverage_blocked_entries: int = 0
        self.leverage_blocked_by_reason: Dict[str, int] = {}
        self.tp_collapsed_count: int = 0
        self.leverage_controller: Optional[DynamicLeverageController] = None
        self.current_lev_decision: Optional[DynamicLeverageDecision] = None
        self._strategy_ref: Optional[Any] = None
        self._on_entry_notional_cb: Optional[Callable[[float], None]] = None
        self._same_dir_notional_fn: Optional[Callable[[Side], float]] = None

        # Override fill price for gap-past-SL exits (clamped in CONTINUOUS_PERP, bar.open in STRICT_EQUITY_GAP)
        self.gap_exit_price_override: Optional[float] = None
        self.gap_exit_apply_slip: bool = True

        self._queued_orders: List[_QueuedOrder] = []
        self._order_seq: int = 0
        self._bars_history: List[Bar] = []

    def update_clock(
        self,
        bar: Bar,
        *,
        allocated_equity: float,
        allow_new_entries: bool,
    ) -> None:
        self.now_ts = bar.ts
        self.current_mark = bar.close
        self.broker.last_prices[self.broker.symbol] = bar.close
        self.allocated_equity_quote = max(0.0, float(allocated_equity))
        self.allow_new_entries = bool(allow_new_entries)
        self._bars_history.append(bar)
        if len(self._bars_history) > 256:
            self._bars_history = self._bars_history[-256:]

    def equity(self, currency: Optional[str] = None) -> Decimal:
        return Decimal(f"{self.allocated_equity_quote:.6f}")

    def price(self, symbol: str) -> Optional[Decimal]:
        return self.current_mark if self.current_mark > ZERO else None

    def current_bar(self, symbol: str) -> Optional[Bar]:
        return self._bars_history[-1] if self._bars_history else None

    def history(self, symbol: str, limit: Optional[int] = None) -> List[Bar]:
        if limit is None:
            return list(self._bars_history)
        return self._bars_history[-int(limit) :]

    def position(self, symbol: str, *, position_side: Optional[str] = None) -> Optional[_VirtualPosView]:
        pos = self.ledger.get_position(self.strategy_id)
        if not pos.is_open:
            return None
        return _VirtualPosView(
            symbol=symbol,
            side="long" if pos.qty > 0 else "short",
            contracts=Decimal(f"{abs(pos.qty):.8f}"),
            entry_price=Decimal(f"{pos.entry_price:.6f}"),
        )

    def positions(self, symbol: Optional[str] = None, *, include_zero: bool = False) -> List[_VirtualPosView]:
        p = self.position(symbol or self.broker.symbol)
        return [p] if p is not None else []

    def open_orders(self, symbol: Optional[str] = None) -> List[_QueuedOrder]:
        return list(self._queued_orders)

    def cancel_order(self, order_id: str, symbol: Optional[str] = None) -> bool:
        before = len(self._queued_orders)
        self._queued_orders = [o for o in self._queued_orders if o.id != order_id]
        return len(self._queued_orders) < before

    def cancel_all(self, symbol: Optional[str] = None) -> int:
        n = len(self._queued_orders)
        self._queued_orders.clear()
        return n

    def _fill_price_with_slip(self, base_px: Union[Decimal, float, str], side: Side) -> Decimal:
        px = base_px if isinstance(base_px, Decimal) else Decimal(str(base_px))
        one = Decimal("1")
        min_px = Decimal("0.000001")
        if side is Side.BUY:
            return px * (one + self.adverse_slip_frac)
        return max(min_px, px * (one - self.adverse_slip_frac))

    def _execute_immediately(
        self,
        side: Side,
        qty: Decimal,
        base_px: Union[Decimal, float, str],
        *,
        ts: int,
        reduce_only: bool,
        apply_slip: bool = True,
    ) -> Optional[Fill]:
        pos = self.ledger.get_position(self.strategy_id)
        q_dec = qty if isinstance(qty, Decimal) else Decimal(str(qty))
        if reduce_only:
            if not pos.is_open:
                return None
            pos_abs_dec = Decimal(str(abs(pos.qty)))
            q_dec = min(q_dec, pos_abs_dec)
            if q_dec <= Decimal("1e-12"):
                return None
        signed_q_dec = q_dec if side is Side.BUY else -q_dec
        px_dec = base_px if isinstance(base_px, Decimal) else Decimal(str(base_px))
        exec_px_dec = (
            self._fill_price_with_slip(px_dec, side)
            if apply_slip
            else max(Decimal("0.000001"), px_dec)
        )
        vf = self.ledger.execute_trade(
            self.strategy_id,
            float(signed_q_dec),
            float(exec_px_dec),
            ts=ts,
            is_maker=False,
        )
        self._order_seq += 1
        oid = f"{self.strategy_id}_ord_{self._order_seq}"
        fill_price_dec = Decimal(str(vf.price)).quantize(Decimal("0.000001"))
        fill_amt_dec = abs(Decimal(str(vf.signed_qty))).quantize(Decimal("0.00000001"))
        fill_fee_dec = Decimal(str(vf.fee)).quantize(Decimal("0.000001"))
        return Fill(
            trade_id=f"{oid}_fill",
            order_id=oid,
            symbol=self.broker.symbol,
            side=side,
            price=fill_price_dec,
            amount=fill_amt_dec,
            fee_cost=fill_fee_dec,
            fee_currency="USDT",
            timestamp=int(ts),
        )

    def _submit_market(self, symbol: str, side: Side, qty: Decimal, reduce_only: bool = False) -> None:
        # Gate G5: block new entries when strategy is DRAINING or OFF, NEVER block reduce_only exits
        if not reduce_only and not self.allow_new_entries:
            self.blocked_new_entries += 1
            return

        if qty <= ZERO:
            return

        # v3.2 Dynamic Leverage & Small-Cap Sizing Cap (strictly on new entries only; never touches exits)
        if (
            not reduce_only
            and self.leverage_controller is not None
            and self.current_lev_decision is not None
        ):
            plan = getattr(self._strategy_ref, "_pending_entry_plan", None)
            if plan is not None:
                same_dir_open = (
                    self._same_dir_notional_fn(side)
                    if self._same_dir_notional_fn is not None
                    else sum(
                        abs(p.qty) * float(self.current_mark)
                        for p in self.ledger.positions.values()
                        if p.is_open
                        and ((side is Side.BUY and p.qty > 0.0) or (side is Side.SELL and p.qty < 0.0))
                    )
                )
                adj = self.leverage_controller.cap_entry_sizing(
                    decision=self.current_lev_decision,
                    side=side,
                    entry_price=plan.sizing.ref_entry,
                    hard_sl=plan.hard_sl,
                    allocated_equity=Decimal(f"{self.allocated_equity_quote:.6f}"),
                    requested_leverage=plan.sizing.target_leverage,
                    precision=self.broker._inst(symbol).precision,
                    tp1_price=plan.tp1_price,
                    tp2_price=plan.tp2_price,
                    tp1_frac=plan.tp1_frac,
                    same_dir_notional_open=same_dir_open,
                )
                if not adj.accepted:
                    self.blocked_new_entries += 1
                    self.leverage_blocked_entries += 1
                    rkey = adj.reject_reason or "unknown"
                    self.leverage_blocked_by_reason[rkey] = (
                        self.leverage_blocked_by_reason.get(rkey, 0) + 1
                    )
                    self._strategy_ref._pending_entry_plan = None
                    return
                qty = adj.qty
                if adj.collapse_tp_to_single_leg:
                    plan.tp1_price = adj.tp1_price
                    plan.tp2_price = adj.tp2_price
                    plan.tp1_frac = adj.tp1_frac
                    self.tp_collapsed_count += 1
                if self._on_entry_notional_cb is not None:
                    self._on_entry_notional_cb(float(adj.notional))

        # Immediate execution if CONTINUOUS_PERP or if gap_exit_price_override is active
        if self.gap_exit_price_override is not None and reduce_only:
            self._execute_immediately(
                side,
                qty,
                self.gap_exit_price_override,
                ts=self.now_ts,
                reduce_only=True,
                apply_slip=self.gap_exit_apply_slip,
            )
            return

        if self.continuous_perp:
            base_px = float(self.current_mark)
            self._execute_immediately(side, qty, base_px, ts=self.now_ts, reduce_only=reduce_only)
            return

        # STRICT_EQUITY_GAP (NEXT_OPEN): queue market order to fill at next bar open
        self._order_seq += 1
        self._queued_orders.append(
            _QueuedOrder(
                id=f"{self.strategy_id}_q_{self._order_seq}",
                symbol=symbol,
                side=side,
                qty=qty,
                reduce_only=reduce_only,
            )
        )

    def process_queued_orders_at_open(self, bar: Bar) -> List[Fill]:
        """Fill any queued NEXT_OPEN market orders at bar.open (STRICT_EQUITY_GAP mode)."""
        if not self._queued_orders:
            return []
        pending = list(self._queued_orders)
        self._queued_orders.clear()
        fills: List[Fill] = []
        open_px = float(bar.open)
        for order in pending:
            if not order.reduce_only and not self.allow_new_entries:
                self.blocked_new_entries += 1
                continue
            f = self._execute_immediately(
                order.side,
                order.qty,
                open_px,
                ts=bar.ts,
                reduce_only=order.reduce_only,
            )
            if f is not None:
                fills.append(f)
        return fills

    def buy_market(self, symbol: str, amount: Decimal, *, reduce_only: bool = False, **kwargs: Any) -> None:
        self._submit_market(symbol, Side.BUY, amount, reduce_only=reduce_only)

    def sell_market(self, symbol: str, amount: Decimal, *, reduce_only: bool = False, **kwargs: Any) -> None:
        self._submit_market(symbol, Side.SELL, amount, reduce_only=reduce_only)

    def _emit_declarative_intent(
        self,
        *,
        side: Side,
        order_type: OrderIntentType,
        symbol: str,
        amount: Decimal,
        price: Optional[Decimal] = None,
        trigger_price: Optional[Decimal] = None,
        reduce_only: bool = False,
        reason: str = "",
    ) -> OrderIntent:
        self._order_seq += 1
        qty_dec = amount if isinstance(amount, Decimal) else Decimal(str(amount))
        if qty_dec <= ZERO:
            raise ValueError(f"Declarative OrderIntent qty 必须 > 0，当前 {qty_dec}")
        intent = OrderIntent(
            intent_id=f"{self.strategy_id}_{order_type.value}_{self._order_seq}",
            strategy_id=self.strategy_id,
            symbol=str(symbol or self.broker.symbol or SYMBOL),
            side="buy" if side is Side.BUY else "sell",
            order_type=order_type,
            qty=qty_dec,
            price=price,
            trigger_price=trigger_price,
            reduce_only=bool(reduce_only),
            signal_ts_ms=int(self.now_ts),
            reason=reason,
        )
        self.emitted_intents.append(intent)
        return intent

    def evaluate_decision_engine(
        self,
        bar: Bar,
        *,
        atr: Optional[Decimal] = None,
    ) -> List[OrderIntent]:
        """使用统一 :class:`StrategyDecisionEngine` 契约评估当前 K 线并返回声明式 ``OrderIntent``（P2-06）。"""
        if self.decision_engine is None:
            return []
        pos = self.ledger.get_position(self.strategy_id)
        pos_qty = abs(Decimal(str(pos.qty))) if pos.is_open else ZERO
        pos_side = ("long" if pos.qty > 0 else "short") if pos.is_open else None
        snap = MarketSnapshot(
            symbol=self.broker.symbol,
            timeframe="4h",
            ts_ms=int(bar.ts),
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            volume=getattr(bar, "volume", ZERO),
            atr=atr,
            mark_price=bar.close,
            bars=tuple(self.history(self.broker.symbol)),
        )
        acc = AccountState(
            account_id=self.strategy_id,
            equity=self.equity(),
            available_margin=self.broker._futures_available_margin("USDT"),
            open_position_qty=pos_qty,
            open_position_side=pos_side,
            avg_entry_price=Decimal(str(pos.entry_price)) if pos.is_open else None,
        )
        intents = self.decision_engine.evaluate(snap, acc)
        self.emitted_intents.extend(intents)
        return intents

    def buy_limit(
        self,
        symbol: str = SYMBOL,
        amount: Decimal = ZERO,
        price: Optional[Decimal] = None,
        *,
        reduce_only: bool = False,
        **kwargs: Any,
    ) -> OrderIntent:
        if self.reject_legacy_stubs:
            raise NotImplementedError(
                "buy_limit 空壳存根已废除（P2-06），请通过 StrategyDecisionEngine 产出声明式 OrderIntent"
            )
        return self._emit_declarative_intent(
            side=Side.BUY,
            order_type=OrderIntentType.LIMIT,
            symbol=symbol,
            amount=amount,
            price=price,
            reduce_only=reduce_only,
            reason=str(kwargs.get("reason", "limit_order")),
        )

    def sell_limit(
        self,
        symbol: str = SYMBOL,
        amount: Decimal = ZERO,
        price: Optional[Decimal] = None,
        *,
        reduce_only: bool = False,
        **kwargs: Any,
    ) -> OrderIntent:
        if self.reject_legacy_stubs:
            raise NotImplementedError(
                "sell_limit 空壳存根已废除（P2-06），请通过 StrategyDecisionEngine 产出声明式 OrderIntent"
            )
        return self._emit_declarative_intent(
            side=Side.SELL,
            order_type=OrderIntentType.LIMIT,
            symbol=symbol,
            amount=amount,
            price=price,
            reduce_only=reduce_only,
            reason=str(kwargs.get("reason", "limit_order")),
        )

    def buy_stop_market(
        self,
        symbol: str = SYMBOL,
        amount: Decimal = ZERO,
        stop_price: Optional[Decimal] = None,
        *,
        reduce_only: bool = True,
        **kwargs: Any,
    ) -> OrderIntent:
        if self.reject_legacy_stubs:
            raise NotImplementedError(
                "buy_stop_market 空壳存根已废除（P2-06），请通过 StrategyDecisionEngine 产出声明式 OrderIntent"
            )
        return self._emit_declarative_intent(
            side=Side.BUY,
            order_type=OrderIntentType.STOP_MARKET,
            symbol=symbol,
            amount=amount,
            trigger_price=stop_price,
            reduce_only=reduce_only,
            reason=str(kwargs.get("reason", "stop_market")),
        )

    def sell_stop_market(
        self,
        symbol: str = SYMBOL,
        amount: Decimal = ZERO,
        stop_price: Optional[Decimal] = None,
        *,
        reduce_only: bool = True,
        **kwargs: Any,
    ) -> OrderIntent:
        if self.reject_legacy_stubs:
            raise NotImplementedError(
                "sell_stop_market 空壳存根已废除（P2-06），请通过 StrategyDecisionEngine 产出声明式 OrderIntent"
            )
        return self._emit_declarative_intent(
            side=Side.SELL,
            order_type=OrderIntentType.STOP_MARKET,
            symbol=symbol,
            amount=amount,
            trigger_price=stop_price,
            reduce_only=reduce_only,
            reason=str(kwargs.get("reason", "stop_market")),
        )


@dataclass
class PortfolioRunResult:
    """Comprehensive v3.1 portfolio backtest summary and diagnostics."""

    label: str
    execution_mode: str  # "CONTINUOUS_PERP" | "STRICT_EQUITY_GAP"
    funding_profile: str
    cost_multiplier: float
    initial_equity: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    max_drawdown_pct: float
    calmar_ratio: float
    log_ret_over_dd: float
    sharpe_ratio: float
    profit_factor: float
    win_rate_pct: float
    total_round_trips: int
    liquidation_count: int
    total_fees: float
    total_funding_pnl: float
    turnover_quote: float
    regime_switches: int
    regime_occupancy_pct: Dict[str, float]
    per_strategy_trades: Dict[str, int]
    gap_clamped_exits: Dict[str, int]
    blocked_new_entries: Dict[str, int]
    yearly_breakdown: Dict[str, Dict[str, Any]]
    daily_equity_series: List[Tuple[date, float]] = field(default_factory=list, repr=False)
    dynamic_leverage_stats: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "execution_mode": self.execution_mode,
            "funding_profile": self.funding_profile,
            "cost_multiplier": self.cost_multiplier,
            "initial_equity": round(self.initial_equity, 2),
            "final_equity": round(self.final_equity, 2),
            "total_return_pct": round(self.total_return_pct, 2),
            "cagr_pct": round(self.cagr_pct, 2),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "calmar_ratio": round(self.calmar_ratio, 3),
            "log_ret_over_dd": round(self.log_ret_over_dd, 3),
            "sharpe_ratio": round(self.sharpe_ratio, 3),
            "profit_factor": round(self.profit_factor, 3),
            "win_rate_pct": round(self.win_rate_pct, 2),
            "total_round_trips": self.total_round_trips,
            "liquidation_count": self.liquidation_count,
            "total_fees": round(self.total_fees, 2),
            "total_funding_pnl": round(self.total_funding_pnl, 2),
            "turnover_quote": round(self.turnover_quote, 2),
            "regime_switches": self.regime_switches,
            "regime_occupancy_pct": {k: round(v, 2) for k, v in self.regime_occupancy_pct.items()},
            "per_strategy_trades": dict(self.per_strategy_trades),
            "gap_clamped_exits": dict(self.gap_clamped_exits),
            "blocked_new_entries": dict(self.blocked_new_entries),
            "yearly_breakdown": self.yearly_breakdown,
            **({"dynamic_leverage_stats": self.dynamic_leverage_stats} if self.dynamic_leverage_stats else {}),
        }


def _build_inst_and_cfg(
    *,
    initial_cash: float,
    continuous_perp: bool,
    cost_multiplier: float,
    account_leverage: float = 5.0,
    instrument_spec: Optional[InstrumentSpec] = None,
) -> Tuple[InstrumentConfig, BacktestConfig]:
    if instrument_spec is not None:
        inst = instrument_spec.to_instrument_config(leverage=account_leverage)
    else:
        inst = InstrumentConfig(
            symbol=SYMBOL,
            exchange="binance",
            market_type="futures",
            precision=MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                contract_size=Decimal("1"),
                min_amount=Decimal("0.01"),
            ),
            is_inverse=False,
            leverage=Decimal(str(account_leverage)),
            margin_mode=MarginMode.CROSS,
            maintenance_margin_rate=Decimal("0.025"),
            funding_interval_hours=Decimal("8"),
            base_currency="SOXL",
            quote_currency="USDT",
            settle_currency="USDT",
        )
    cfg = BacktestConfig(
        initial_cash=Decimal(f"{initial_cash:.2f}"),
        quote_currency="USDT",
        fee_schedule=FeeSchedule(
            maker_rate=Decimal(str(0.0002 * cost_multiplier)),
            taker_rate=Decimal(str(0.0005 * cost_multiplier)),
        ),
        fill_config=FillConfig(
            intra_bar_path=IntraBarPath.PESSIMISTIC,
            market_fill_timing=(
                MarketFillTiming.CURRENT_CLOSE
                if continuous_perp
                else MarketFillTiming.NEXT_OPEN
            ),
            spread_bp=Decimal(str(2.0 * cost_multiplier)),
            taker_slippage_bp=Decimal(str(3.0 * cost_multiplier)),
        ),
    )
    return inst, cfg


def _compute_sharpe_from_daily(
    daily_eq: Sequence[Tuple[date, float]],
    *,
    trading_days_per_year: int = 252,
) -> float:
    if len(daily_eq) < 3:
        return 0.0
    rets: List[float] = []
    for i in range(1, len(daily_eq)):
        prev_e = daily_eq[i - 1][1]
        cur_e = daily_eq[i][1]
        if prev_e > 1e-9:
            rets.append(cur_e / prev_e - 1.0)
    if len(rets) < 2:
        return 0.0
    mean_r = sum(rets) / len(rets)
    var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
    std_r = math.sqrt(max(var_r, 0.0))
    if std_r <= 1e-12:
        return 0.0
    ann_days = max(1.0, float(trading_days_per_year))
    return (mean_r / std_r) * math.sqrt(ann_days)


class PortfolioRunner:
    """Runs v3.1 multi-strategy routing backtests on UnifiedMarginLedger."""

    def __init__(
        self,
        snapshot: SOXLSnapshot,
        feed: CausalMarketFeed,
        window: EvalWindow,
        *,
        initial_cash: float = 10_000.0,
        account_leverage: float = 5.0,
        mmr: float = 0.025,
        liq_fee_rate: float = 0.005,
        continuous_perp: bool = True,
        cost_multiplier: float = 1.0,
        funding_profile: FundingProfile = FundingProfile.STANDARD,
        gap_slippage_bp: float = 10.0,
        market_bear_fn: Optional[Callable[[int], bool]] = None,
        instrument_spec: Optional[InstrumentSpec] = None,
        asset_profile: Optional[Any] = None,
        trading_days_per_year: Optional[int] = None,
    ) -> None:
        self.snapshot = snapshot
        self.feed = feed
        self.window = window
        self.initial_cash = float(initial_cash)
        self.account_leverage = float(account_leverage)
        self.mmr = float(mmr)
        self.liq_fee_rate = float(liq_fee_rate)
        self.continuous_perp = bool(continuous_perp)
        self.cost_multiplier = float(cost_multiplier)
        self.funding_profile = funding_profile
        self.gap_slippage_frac = float(gap_slippage_bp) * float(cost_multiplier) / 10_000.0
        self.market_bear_fn = market_bear_fn
        self.asset_profile = asset_profile
        if instrument_spec is not None:
            self.instrument_spec: Optional[InstrumentSpec] = instrument_spec
        elif asset_profile is not None:
            self.instrument_spec = InstrumentSpec.from_asset_profile(asset_profile)
        else:
            self.instrument_spec = None
        self.symbol: str = (
            self.instrument_spec.symbol
            if self.instrument_spec is not None
            else SYMBOL
        )
        if trading_days_per_year is not None:
            self.trading_days_per_year = int(trading_days_per_year)
        elif asset_profile is not None:
            self.trading_days_per_year = int(getattr(asset_profile, "trading_days_per_year", 252) or 252)
        elif self.instrument_spec is not None:
            self.trading_days_per_year = int(self.instrument_spec.trading_days_per_year)
        else:
            self.trading_days_per_year = 252

    def run(
        self,
        *,
        router_fn: Callable[[int], AllocationDecision],
        weight_allocator: Optional[WeightAllocator] = None,
        enabled_strategies: Sequence[str] = ALL_STRATEGY_IDS,
        label: str = "portfolio",
        enable_funding: bool = True,
        leverage_controller: Optional[DynamicLeverageController] = None,
    ) -> PortfolioRunResult:
        """Execute full simulation over ``self.window`` on a unified 30m master clock."""
        strat_ids = tuple(enabled_strategies)
        ledger = UnifiedMarginLedger(
            initial_cash=self.initial_cash,
            account_leverage=self.account_leverage,
            mmr=self.mmr,
            liq_fee_rate=self.liq_fee_rate,
            taker_fee_rate=0.0005 * self.cost_multiplier,
            maker_fee_rate=0.0002 * self.cost_multiplier,
            funding_profile=self.funding_profile,
            strategy_ids=strat_ids,
        )
        inst, cfg = _build_inst_and_cfg(
            initial_cash=self.initial_cash,
            continuous_perp=self.continuous_perp,
            cost_multiplier=self.cost_multiplier,
            account_leverage=self.account_leverage,
            instrument_spec=self.instrument_spec,
        )
        sub_broker = _VirtualSubBroker(ledger, inst, cfg)

        # Build strategies & bar maps
        strategies: Dict[str, Any] = {}
        contexts: Dict[str, _VirtualStrategyContext] = {}
        bar_maps: Dict[str, Dict[int, Bar]] = {}
        gap_clamped_exits: Dict[str, int] = {sid: 0 for sid in strat_ids}

        for sid in strat_ids:
            sname = STRATEGY_ID_TO_NAME.get(sid) or DEFAULT_STRATEGY_REGISTRY.name_for(sid)
            info = STRATEGY_REGISTRY[sname]
            exec_tf = str(info["exec_timeframe"])
            extra_kwargs: Dict[str, Any] = {"exchange_stop_loss": False}
            if sname == "Dual_Mode_Regime_Router":
                # Gate G5: strictly forbid external_regime_override=True
                extra_kwargs["external_regime_override"] = False
            if self.asset_profile is not None:
                extra_kwargs["asset_profile"] = self.asset_profile
            strat = info["factory"](
                self.feed,
                symbol=self.symbol,
                eval_start_ts=self.window.eval_start_ts,
                eval_end_decision_ts=self.window.eval_end_decision_ts,
                pessimistic_sl_first=True,
                **extra_kwargs,
            )
            ctx = _VirtualStrategyContext(
                sid,
                ledger,
                sub_broker,
                continuous_perp=self.continuous_perp,
                spread_bp=2.0,
                taker_slippage_bp=3.0,
                cost_multiplier=self.cost_multiplier,
            )
            ctx._strategy_ref = strat
            ctx.leverage_controller = leverage_controller
            strat.on_start(ctx)
            strategies[sid] = strat
            contexts[sid] = ctx

            win_bars, _ = self.window.filter_bars(self.snapshot.bars_by_tf[exec_tf], exec_tf)
            tf_ms = TF_MS[exec_tf]
            bar_maps[sid] = {b.ts + tf_ms: b for b in win_bars}

        # 30m master clock bars
        bars_30m, _ = self.window.filter_bars(self.snapshot.bars_by_tf["30m"], "30m")
        tf_30m_ms = TF_MS["30m"]

        peak_eq = self.initial_cash
        max_dd_pct = 0.0
        prev_close_ts: Optional[int] = None
        prev_regime: Optional[RegimeState] = None
        regime_switches = 0
        regime_counts: Dict[str, int] = {}
        eval_ticks = 0
        dyn_mult_sum = 0.0
        dyn_eval_ticks = 0
        dd_tier_ticks: Dict[str, int] = {t.value: 0 for t in DrawdownBrakeTier}
        mtm_gross_lev_max = 0.0
        entry_gross_lev_max = 0.0

        # Track daily equity for Sharpe & yearly breakdown
        daily_eq_map: Dict[date, float] = {}
        yearly_eq_points: Dict[int, List[float]] = {}
        yearly_regime_counts: Dict[int, Dict[str, int]] = {}
        yearly_liq_counts: Dict[int, int] = {}

        for b30 in bars_30m:
            close_ts = b30.ts + tf_30m_ms
            mark_px = float(b30.close)
            in_eval = b30.ts >= self.window.eval_start_ts

            # 0. STRICT_EQUITY_GAP (NEXT_OPEN): fill queued orders at bar.open BEFORE close_ts routing update
            #    Uses strictly prior bar's allow_new_entries (zero lookahead from close_ts).
            if not self.continuous_perp:
                for sid in strat_ids:
                    s_bar = bar_maps[sid].get(close_ts)
                    if s_bar is None:
                        continue
                    ctx = contexts[sid]
                    strat = strategies[sid]
                    blocked_before = ctx.blocked_new_entries
                    open_fills = ctx.process_queued_orders_at_open(s_bar)
                    for fl in open_fills:
                        strat.on_fill(ctx, fl)
                    if ctx.blocked_new_entries > blocked_before:
                        if getattr(strat, "_pending_entry_plan", None) is not None:
                            strat._pending_entry_plan = None

            # 1. Evaluate causal router & weight allocator at close_ts
            dec = router_fn(close_ts)
            if weight_allocator is not None:
                weights = weight_allocator.allocate(dec.active_strategies, close_ts)
            else:
                weights = dict(dec.weights)

            active_set = {s for s in dec.active_strategies if s in strategies}

            lev_dec: Optional[DynamicLeverageDecision] = None
            if leverage_controller is not None:
                cur_eq_tick = ledger.total_equity(mark_px)
                gross_open_tick = sum(
                    abs(p.qty) * mark_px
                    for p in ledger.positions.values()
                    if p.is_open
                )
                lev_dec = leverage_controller.evaluate(
                    close_ts,
                    total_equity=cur_eq_tick,
                    gross_notional_open=gross_open_tick,
                )
                if in_eval:
                    dyn_eval_ticks += 1
                    dyn_mult_sum += lev_dec.leverage_multiplier
                    dd_tier_ticks[lev_dec.dd_tier.value] = (
                        dd_tier_ticks.get(lev_dec.dd_tier.value, 0) + 1
                    )
                    if cur_eq_tick > 1e-9:
                        g_lev = gross_open_tick / cur_eq_tick
                        if g_lev > mtm_gross_lev_max:
                            mtm_gross_lev_max = g_lev
                if lev_dec.soft_halt:
                    # Gate G5: smoothly move all strategies to DRAINING (zero forced closes / zero TP/SL rewrites)
                    active_set = set()

                def _consume_gross_headroom(added_notional: float) -> None:
                    nonlocal lev_dec, entry_gross_lev_max
                    if lev_dec is None:
                        return
                    new_gross = lev_dec.gross_notional_open + max(0.0, float(added_notional))
                    if in_eval and lev_dec.current_equity > 1e-9:
                        ent_lev = new_gross / lev_dec.current_equity
                        if ent_lev > entry_gross_lev_max:
                            entry_gross_lev_max = ent_lev
                    new_rem = max(0.0, lev_dec.current_equity * lev_dec.max_gross_leverage - new_gross)
                    lev_dec = DynamicLeverageDecision(
                        as_of_ts=lev_dec.as_of_ts,
                        realized_annual_vol=lev_dec.realized_annual_vol,
                        vol_multiplier=lev_dec.vol_multiplier,
                        peak_equity=lev_dec.peak_equity,
                        current_equity=lev_dec.current_equity,
                        drawdown_pct=lev_dec.drawdown_pct,
                        dd_tier=lev_dec.dd_tier,
                        dd_multiplier=lev_dec.dd_multiplier,
                        leverage_multiplier=lev_dec.leverage_multiplier,
                        soft_halt=lev_dec.soft_halt,
                        max_strategy_leverage=lev_dec.max_strategy_leverage,
                        max_gross_leverage=lev_dec.max_gross_leverage,
                        gross_notional_open=new_gross,
                        remaining_gross_notional=new_rem,
                        survival_leverage_cap=lev_dec.survival_leverage_cap,
                        reason=lev_dec.reason,
                    )
                    for _c in contexts.values():
                        _c.current_lev_decision = lev_dec

                def _same_dir_open_notional(entry_side: Side, _mpx: float = mark_px) -> float:
                    total = sum(
                        abs(p.qty) * _mpx
                        for p in ledger.positions.values()
                        if p.is_open
                        and (
                            (entry_side is Side.BUY and p.qty > 0.0)
                            or (entry_side is Side.SELL and p.qty < 0.0)
                        )
                    )
                    if not self.continuous_perp:
                        for _qc in contexts.values():
                            for _qo in _qc._queued_orders:
                                if not _qo.reduce_only and _qo.side is entry_side:
                                    total += float(_qo.qty) * _mpx
                    return total

                for _c in contexts.values():
                    _c.current_lev_decision = lev_dec
                    _c._on_entry_notional_cb = _consume_gross_headroom
                    _c._same_dir_notional_fn = _same_dir_open_notional

            # Update strategy lifecycles (strictly non-intrusive DRAINING)
            for sid in strat_ids:
                pos = ledger.get_position(sid)
                if sid in active_set:
                    ledger.set_lifecycle(sid, StrategyLifecycle.ACTIVE)
                elif pos.is_open:
                    ledger.set_lifecycle(sid, StrategyLifecycle.DRAINING)
                else:
                    ledger.set_lifecycle(sid, StrategyLifecycle.OFF)

            if in_eval:
                eval_ticks += 1
                r_key = dec.regime.value
                regime_counts[r_key] = regime_counts.get(r_key, 0) + 1
                if prev_regime is not None and dec.regime != prev_regime:
                    regime_switches += 1
                prev_regime = dec.regime

            # 2. Compute E_avail = max(0, E_t - E_drain) for ACTIVE sizing
            e_avail = ledger.available_equity_for_active(mark_px)

            # 3. Step each strategy whose native timeframe closes at close_ts
            for sid in strat_ids:
                s_bar = bar_maps[sid].get(close_ts)
                if s_bar is None:
                    continue
                strat = strategies[sid]
                ctx = contexts[sid]
                allow_new = sid in active_set
                w_sid = float(weights.get(sid, 0.0)) if allow_new else 0.0
                alloc_eq = e_avail * w_sid if allow_new else 0.0

                ctx.update_clock(
                    s_bar,
                    allocated_equity=alloc_eq,
                    allow_new_entries=allow_new,
                )

                # Check overnight gap past hard_sl on open position
                pos = ledger.get_position(sid)
                hard_sl: Optional[Decimal] = getattr(strat, "hard_sl", None)
                if pos.is_open and hard_sl is not None and hard_sl > ZERO:
                    is_long = pos.qty > 0
                    gapped_sl = (s_bar.open < hard_sl) if is_long else (s_bar.open > hard_sl)
                    if gapped_sl:
                        if self.continuous_perp:
                            # Clamp gap exit to hard_sl +/- 10bp (scaled by cost_multiplier)
                            clamped_px_f = (
                                float(hard_sl) * (1.0 - self.gap_slippage_frac)
                                if is_long
                                else float(hard_sl) * (1.0 + self.gap_slippage_frac)
                            )
                            clamped_px = Decimal(f"{max(0.01, clamped_px_f):.2f}")
                            clamped_bar = Bar(
                                ts=s_bar.ts,
                                open=clamped_px,
                                high=max(clamped_px, s_bar.high) if not is_long else max(clamped_px, hard_sl),
                                low=min(clamped_px, s_bar.low) if is_long else min(clamped_px, hard_sl),
                                close=clamped_px,
                                volume=s_bar.volume,
                                symbol=s_bar.symbol,
                                timeframe=s_bar.timeframe,
                                closed=True,
                                quote_volume=s_bar.quote_volume,
                            )
                            ctx.gap_exit_price_override = float(clamped_px)
                            ctx.gap_exit_apply_slip = False
                            ctx.current_mark = clamped_px
                            sub_broker.last_prices[self.symbol] = clamped_px
                            try:
                                strat.on_bar(ctx, clamped_bar)
                            finally:
                                ctx.gap_exit_price_override = None
                                ctx.gap_exit_apply_slip = True
                                ctx.current_mark = s_bar.close
                                sub_broker.last_prices[self.symbol] = s_bar.close
                            gap_clamped_exits[sid] += 1
                            continue
                        else:
                            # STRICT_EQUITY_GAP: fill gap-past-SL immediately at raw bar.open
                            ctx.gap_exit_price_override = float(s_bar.open)
                            try:
                                strat.on_bar(ctx, s_bar)
                            finally:
                                ctx.gap_exit_price_override = None
                            continue

                # Normal bar processing (never rewrites hard_sl/tp1/tp2)
                strat.on_bar(ctx, s_bar)
                # If new entry was blocked while flat, clear any pending entry plan
                if not allow_new and not ledger.get_position(sid).is_open:
                    if getattr(strat, "_pending_entry_plan", None) is not None:
                        strat._pending_entry_plan = None

            # 4. Settle 8h UTC funding boundaries crossed in (prev_close_ts, close_ts]
            if enable_funding and in_eval and prev_close_ts is not None:
                first_boundary = ((prev_close_ts // EIGHT_HOURS_MS) + 1) * EIGHT_HOURS_MS
                f_ts = first_boundary
                while f_ts <= close_ts:
                    is_bear_mkt = (
                        bool(self.market_bear_fn(f_ts))
                        if self.market_bear_fn is not None
                        else (dec.regime == RegimeState.BEAR_CRASH)
                    )
                    ledger.settle_funding(f_ts, mark_px, is_bear=is_bear_mkt)
                    f_ts += EIGHT_HOURS_MS

            # 5. Account-level 30m maintenance margin check
            if in_eval:
                liquidated = ledger.check_and_liquidate(close_ts, mark_px)
                if liquidated:
                    yr = datetime.fromtimestamp(close_ts / 1000.0, tz=timezone.utc).year
                    yearly_liq_counts[yr] = yearly_liq_counts.get(yr, 0) + 1
                    for sid in strat_ids:
                        strategies[sid]._reset_position_state()
                        contexts[sid].cancel_all(self.symbol)

                # 6. Record portfolio equity & drawdown
                eq = ledger.total_equity(mark_px)
                if eq >= peak_eq:
                    peak_eq = eq
                elif peak_eq > 1e-9:
                    dd_pct = (peak_eq - eq) / peak_eq * 100.0
                    if dd_pct > max_dd_pct:
                        max_dd_pct = dd_pct

                dt_utc = datetime.fromtimestamp(close_ts / 1000.0, tz=timezone.utc)
                daily_eq_map[dt_utc.date()] = eq
                yr = dt_utc.year
                yearly_eq_points.setdefault(yr, []).append(eq)
                yrc = yearly_regime_counts.setdefault(yr, {})
                yrc[dec.regime.value] = yrc.get(dec.regime.value, 0) + 1

            prev_close_ts = close_ts

        # Finalize strategies
        for sid in strat_ids:
            strategies[sid].on_stop(contexts[sid])

        final_mark = float(bars_30m[-1].close) if bars_30m else 0.0
        final_eq = ledger.total_equity(final_mark) if bars_30m else ledger.cash

        dur_days = max(
            1.0,
            (self.window.eval_end_decision_ts - self.window.eval_start_ts) / 86_400_000.0,
        )
        ret_pct = (final_eq / self.initial_cash - 1.0) * 100.0 if self.initial_cash > 0 else 0.0
        cagr_pct = (
            ((max(1e-9, final_eq / self.initial_cash) ** (365.0 / dur_days)) - 1.0) * 100.0
            if self.initial_cash > 0
            else 0.0
        )
        calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 1e-6 else 0.0
        log_ret_dd = (
            math.log(max(1e-9, final_eq / self.initial_cash)) / (max_dd_pct / 100.0)
            if max_dd_pct > 1e-6
            else 0.0
        )

        daily_eq_series = sorted(daily_eq_map.items(), key=lambda x: x[0])
        sharpe = _compute_sharpe_from_daily(
            daily_eq_series, trading_days_per_year=self.trading_days_per_year
        )

        gross_profit = sum(rt.net_pnl for rt in ledger.round_trips if rt.net_pnl > 0.0)
        gross_loss = sum(-rt.net_pnl for rt in ledger.round_trips if rt.net_pnl < 0.0)
        pf = (gross_profit / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_profit > 0 else 0.0)
        wins = sum(1 for rt in ledger.round_trips if rt.net_pnl > 0.0)
        win_rate = (wins / len(ledger.round_trips) * 100.0) if ledger.round_trips else 0.0

        per_strat_trades: Dict[str, int] = {sid: 0 for sid in strat_ids}
        yearly_rt_counts: Dict[int, int] = {}
        for rt in ledger.round_trips:
            per_strat_trades[rt.strategy_id] = per_strat_trades.get(rt.strategy_id, 0) + 1
            yr = datetime.fromtimestamp(rt.exit_ts / 1000.0, tz=timezone.utc).year
            yearly_rt_counts[yr] = yearly_rt_counts.get(yr, 0) + 1

        regime_occ = {
            k: (v / max(1, eval_ticks) * 100.0) for k, v in regime_counts.items()
        }

        # Yearly breakdown
        yearly_breakdown: Dict[str, Dict[str, Any]] = {}
        prev_year_end_eq = self.initial_cash
        for yr in sorted(yearly_eq_points.keys()):
            pts = yearly_eq_points[yr]
            if not pts:
                continue
            start_e = prev_year_end_eq
            end_e = pts[-1]
            y_ret = (end_e / start_e - 1.0) * 100.0 if start_e > 1e-9 else 0.0
            y_peak = start_e
            y_mdd = 0.0
            for e in pts:
                if e >= y_peak:
                    y_peak = e
                elif y_peak > 1e-9:
                    dd = (y_peak - e) / y_peak * 100.0
                    if dd > y_mdd:
                        y_mdd = dd
            y_rc = yearly_regime_counts.get(yr, {})
            y_tot = max(1, sum(y_rc.values()))
            yearly_breakdown[str(yr)] = {
                "ret_pct": round(y_ret, 2),
                "max_dd_pct": round(y_mdd, 2),
                "round_trips": yearly_rt_counts.get(yr, 0),
                "liquidations": yearly_liq_counts.get(yr, 0),
                "regime_occupancy_pct": {
                    k: round(v / y_tot * 100.0, 1) for k, v in y_rc.items()
                },
            }
            prev_year_end_eq = end_e

        return PortfolioRunResult(
            label=label,
            execution_mode="CONTINUOUS_PERP" if self.continuous_perp else "STRICT_EQUITY_GAP",
            funding_profile=self.funding_profile.value,
            cost_multiplier=self.cost_multiplier,
            initial_equity=self.initial_cash,
            final_equity=final_eq,
            total_return_pct=ret_pct,
            cagr_pct=cagr_pct,
            max_drawdown_pct=max_dd_pct,
            calmar_ratio=calmar,
            log_ret_over_dd=log_ret_dd,
            sharpe_ratio=sharpe,
            profit_factor=pf,
            win_rate_pct=win_rate,
            total_round_trips=len(ledger.round_trips),
            liquidation_count=ledger.liquidation_count,
            total_fees=ledger.total_fees,
            total_funding_pnl=ledger.total_funding_pnl,
            turnover_quote=ledger.turnover_quote,
            regime_switches=regime_switches,
            regime_occupancy_pct=regime_occ,
            per_strategy_trades=per_strat_trades,
            gap_clamped_exits=gap_clamped_exits,
            blocked_new_entries={sid: contexts[sid].blocked_new_entries for sid in strat_ids},
            yearly_breakdown=yearly_breakdown,
            daily_equity_series=daily_eq_series,
            dynamic_leverage_stats=(
                {
                    "avg_leverage_multiplier": round(dyn_mult_sum / max(1, dyn_eval_ticks), 4),
                    "entry_gross_leverage_max": round(entry_gross_lev_max, 4),
                    "mtm_gross_leverage_max": round(mtm_gross_lev_max, 4),
                    "max_gross_leverage_observed": round(mtm_gross_lev_max, 4),
                    "dd_tier_occupancy_pct": {
                        k: round(v / max(1, dyn_eval_ticks) * 100.0, 2)
                        for k, v in dd_tier_ticks.items()
                    },
                    "soft_halt_ticks": dd_tier_ticks.get(DrawdownBrakeTier.SOFT_HALT.value, 0),
                    "leverage_blocked_entries": {
                        sid: contexts[sid].leverage_blocked_entries for sid in strat_ids
                    },
                    "leverage_blocked_by_reason": {
                        sid: dict(contexts[sid].leverage_blocked_by_reason) for sid in strat_ids
                    },
                    "tp_collapsed_count": {
                        sid: contexts[sid].tp_collapsed_count for sid in strat_ids
                    },
                }
                if leverage_controller is not None
                else {}
            ),
        )


def compute_shadow_daily_returns(
    snapshot: SOXLSnapshot,
    feed: CausalMarketFeed,
    window: EvalWindow,
    *,
    continuous_perp: bool = True,
    cost_multiplier: float = 1.0,
    funding_profile: FundingProfile = FundingProfile.STANDARD,
    market_bear_fn: Optional[Callable[[int], bool]] = None,
) -> Dict[str, List[Tuple[date, float]]]:
    """Precompute independent 1x Shadow Equity Stream daily returns for each strategy.

    Each strategy runs standalone at 1.0x equity (completely independent of any router),
    producing strictly causal daily close-to-close return series for CAUSAL_INV_VOL.
    """
    runner = PortfolioRunner(
        snapshot,
        feed,
        window,
        initial_cash=10_000.0,
        continuous_perp=continuous_perp,
        cost_multiplier=cost_multiplier,
        funding_profile=funding_profile,
        market_bear_fn=market_bear_fn,
    )
    out: Dict[str, List[Tuple[date, float]]] = {}
    for sid in ALL_STRATEGY_IDS:
        def _always_on(ts: int, _sid: str = sid) -> AllocationDecision:
            return AllocationDecision(
                as_of_ts=ts,
                regime=RegimeState.NORMAL,
                active_strategies=(_sid,),
                weights={s: (1.0 if s == _sid else 0.0) for s in ALL_STRATEGY_IDS},
            )

        res = runner.run(
            router_fn=_always_on,
            enabled_strategies=(sid,),
            label=f"shadow_{sid}",
        )
        eq_ser = res.daily_equity_series
        rets: List[Tuple[date, float]] = []
        for i in range(1, len(eq_ser)):
            d_i, e_i = eq_ser[i]
            _, e_prev = eq_ser[i - 1]
            r = (e_i / e_prev - 1.0) if e_prev > 1e-9 else 0.0
            rets.append((d_i, r))
        out[sid] = rets
    return out


__all__ = [
    "PortfolioRunResult",
    "PortfolioRunner",
    "compute_shadow_daily_returns",
]
