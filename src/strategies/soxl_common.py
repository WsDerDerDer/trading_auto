# -*- coding: utf-8 -*-
"""M2: Shared risk, dynamic 1x-3x sizing, lifecycle helpers, and baseline RangeStrategy."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import Decimal
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from exbacktest.engine import BacktestContext, BacktestEngine, BacktestStrategy
from exbacktest.metrics import BacktestResult
from exbacktest.models import (
    BacktestConfig,
    Bar,
    FeeSchedule,
    FillConfig,
    FundingEvent,
    InstrumentConfig,
    MarketFillTiming,
)
from exbot.guards import ExecutionGuard
from exexec.exchanges.common import floor_to_step, quantize_to_step
from exexec.models import ZERO, Fill, MarginMode, MarketPrecision, Side

from .soxl_data import (
    SYMBOL,
    TF_MS,
    CausalMarketFeed,
    CausalSnapshot,
    EvalWindow,
    SOXLSnapshot,
    build_instrument_config,
)

ONE = Decimal("1")
DEFAULT_MAKER_RATE = Decimal("0.0002")
DEFAULT_TAKER_RATE = Decimal("0.0005")


def ceil_to_step(value: Decimal, step: Decimal) -> Decimal:
    """Round ``value`` up to the nearest multiple of ``step``."""
    if step <= ZERO:
        return value
    q = floor_to_step(value, step)
    if q < value:
        return q + step
    return q


def build_soxl_instrument_and_config(
    snapshot: Optional[Any] = None,
    *,
    fill_config: Optional[FillConfig] = None,
    initial_cash: Decimal = Decimal("10000"),
    leverage: Decimal = Decimal("5"),
    margin_mode: MarginMode = MarginMode.CROSS,
    maker_rate: Decimal = DEFAULT_MAKER_RATE,
    taker_rate: Decimal = DEFAULT_TAKER_RATE,
) -> Tuple[InstrumentConfig, BacktestConfig]:
    """Construct unified SOXL/USDT:USDT cross-margin InstrumentConfig and BacktestConfig.

    Uses ``margin_mode=MarginMode.CROSS`` and ``leverage=Decimal("5")`` (with
    real Binance MMR tiers preserved) so strategies can dynamically size
    ``1.0x–3.0x`` notional without hitting isolated-margin or IM rejection traps
    (SPEC §3.1).
    """
    if snapshot is not None:
        inst = build_instrument_config(
            snapshot, leverage=leverage, margin_mode=margin_mode
        )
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
            leverage=leverage,
            margin_mode=margin_mode,
            maintenance_margin_rate=Decimal("0.01"),
            funding_interval_hours=Decimal("8"),
            base_currency="SOXL",
            quote_currency="USDT",
            settle_currency="USDT",
        )

    cfg = BacktestConfig(
        initial_cash=initial_cash,
        quote_currency="USDT",
        fee_schedule=FeeSchedule(maker_rate=maker_rate, taker_rate=taker_rate),
        fill_config=fill_config if fill_config is not None else FillConfig.realistic(),
    )
    return inst, cfg


# ---------------------------------------------------------------------------
# Unified 1x-3x Dynamic Leverage & Stop-Loss Sizing Engine (SPEC §5.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskBudget:
    """Stop-width coupled dynamic 1x-3x leverage & crowding brake parameters."""

    min_leverage: Decimal = Decimal("1.00")
    tier2_leverage: Decimal = Decimal("1.85")
    tier3_leverage: Decimal = Decimal("2.85")
    max_leverage: Decimal = Decimal("3.00")
    tier1_max_stop_pct: Decimal = Decimal("0.14")
    tier2_max_stop_pct: Decimal = Decimal("0.10")
    tier3_max_stop_pct: Decimal = Decimal("0.085")
    crowding_brake_ratio: float = 5.0
    crowding_brake_cap: Decimal = Decimal("1.75")
    fee_buffer: Decimal = Decimal("0.995")
    floor_buffer: Decimal = Decimal("1.001")
    smooth_leverage: bool = False


SMALL_CAP_AGGRESSIVE_BUDGET = RiskBudget(
    min_leverage=Decimal("1.50"),
    tier2_leverage=Decimal("2.25"),
    tier3_leverage=Decimal("2.90"),
    max_leverage=Decimal("3.00"),
    tier1_max_stop_pct=Decimal("0.14"),
    tier2_max_stop_pct=Decimal("0.10"),
    tier3_max_stop_pct=Decimal("0.085"),
    crowding_brake_ratio=5.0,
    crowding_brake_cap=Decimal("1.75"),
    smooth_leverage=False,
)


@dataclass(frozen=True)
class SizingDecision:
    """Outcome of stop geometry validation, leverage tiering & quantization."""

    accepted: bool
    reject_reason: str
    side: Side
    ref_entry: Decimal
    hard_sl: Decimal
    stop_dist_pct: Optional[Decimal]
    requested_leverage: Decimal
    target_leverage: Decimal
    actual_entry_leverage: Decimal
    qty: Decimal
    notional: Decimal
    conviction_score: float
    conviction_reasons: Tuple[str, ...]
    brake_applied: bool = False


def validate_stop_geometry(
    side: Side, ref_entry: Decimal, hard_sl: Decimal
) -> Tuple[bool, Optional[Decimal], str]:
    """Validate directional stop-loss placement before any sizing math (lessons C2)."""
    if ref_entry <= ZERO or hard_sl <= ZERO:
        return False, None, "non_positive_price"
    if side is Side.BUY:
        if not (ZERO < hard_sl < ref_entry):
            return False, None, "invalid_long_stop_geometry"
    elif side is Side.SELL:
        if not (hard_sl > ref_entry > ZERO):
            return False, None, "invalid_short_stop_geometry"
    else:
        return False, None, f"unsupported_side:{side}"
    stop_dist_pct = abs(ref_entry - hard_sl) / ref_entry
    return True, stop_dist_pct, ""


def compute_dynamic_sizing(
    *,
    side: Side,
    ref_entry: Decimal,
    hard_sl: Decimal,
    equity: Decimal,
    precision: MarketPrecision,
    target_leverage: Optional[Decimal] = None,
    conviction_score: float = 1.0,
    conviction_reasons: Sequence[str] = (),
    global_account_ratio: Optional[float] = None,
    budget: RiskBudget = RiskBudget(),
) -> SizingDecision:
    """Validate stop geometry, couple stop-width to leverage tier, apply crowding brake, and quantize."""
    reasons_tuple = tuple(str(r) for r in conviction_reasons)

    if target_leverage is not None:
        req_lev = max(budget.min_leverage, min(budget.max_leverage, target_leverage))
    elif budget.smooth_leverage:
        # Smooth linear scaling from conviction_score in [1.0, 2.8] -> [min_leverage, max_leverage]
        t_conv = max(0.0, min(1.0, (float(conviction_score) - 1.0) / 1.8))
        span = budget.max_leverage - budget.min_leverage
        req_lev = (budget.min_leverage + span * Decimal(f"{t_conv:.4f}")).quantize(Decimal("0.01"))
    else:
        if conviction_score >= 2.5:
            req_lev = budget.tier3_leverage
        elif conviction_score >= 1.5:
            req_lev = budget.tier2_leverage
        else:
            req_lev = budget.min_leverage

    if equity <= ZERO:
        return SizingDecision(
            accepted=False,
            reject_reason="non_positive_equity",
            side=side,
            ref_entry=ref_entry,
            hard_sl=hard_sl,
            stop_dist_pct=None,
            requested_leverage=req_lev,
            target_leverage=ZERO,
            actual_entry_leverage=ZERO,
            qty=ZERO,
            notional=ZERO,
            conviction_score=conviction_score,
            conviction_reasons=reasons_tuple,
        )

    ok_geom, stop_dist_pct, geom_err = validate_stop_geometry(side, ref_entry, hard_sl)
    if not ok_geom or stop_dist_pct is None:
        return SizingDecision(
            accepted=False,
            reject_reason=geom_err,
            side=side,
            ref_entry=ref_entry,
            hard_sl=hard_sl,
            stop_dist_pct=stop_dist_pct,
            requested_leverage=req_lev,
            target_leverage=ZERO,
            actual_entry_leverage=ZERO,
            qty=ZERO,
            notional=ZERO,
            conviction_score=conviction_score,
            conviction_reasons=reasons_tuple,
        )

    # Tier 1 maximum stop width gate: skip rather than under-sizing < 1.0x
    if stop_dist_pct > budget.tier1_max_stop_pct:
        return SizingDecision(
            accepted=False,
            reject_reason="stop_too_wide",
            side=side,
            ref_entry=ref_entry,
            hard_sl=hard_sl,
            stop_dist_pct=stop_dist_pct,
            requested_leverage=req_lev,
            target_leverage=ZERO,
            actual_entry_leverage=ZERO,
            qty=ZERO,
            notional=ZERO,
            conviction_score=conviction_score,
            conviction_reasons=reasons_tuple,
        )

    eff_lev = req_lev
    brake_applied = False

    # Retail crowding brake (lessons H3 & SPEC §5.1)
    if global_account_ratio is not None and math.isfinite(global_account_ratio):
        same_side_crowded = (
            side is Side.BUY and global_account_ratio > budget.crowding_brake_ratio
        ) or (
            side is Side.SELL
            and global_account_ratio > 0.0
            and (1.0 / global_account_ratio) > budget.crowding_brake_ratio
        )
        if same_side_crowded and eff_lev > budget.crowding_brake_cap:
            eff_lev = min(eff_lev, budget.crowding_brake_cap)
            brake_applied = True
            reasons_tuple = reasons_tuple + ("crowding_brake_cap",)

    # Couple stop-width admissibility directly to leverage tier (or smooth curve)
    if budget.smooth_leverage and stop_dist_pct > budget.tier3_max_stop_pct:
        if stop_dist_pct >= budget.tier1_max_stop_pct:
            eff_lev = budget.min_leverage
        else:
            t_stop = (budget.tier1_max_stop_pct - stop_dist_pct) / (
                budget.tier1_max_stop_pct - budget.tier3_max_stop_pct
            )
            stop_cap = (
                budget.min_leverage + (budget.max_leverage - budget.min_leverage) * t_stop
            ).quantize(Decimal("0.01"))
            eff_lev = min(eff_lev, max(budget.min_leverage, stop_cap))
    else:
        if eff_lev > Decimal("2.00") and stop_dist_pct > budget.tier3_max_stop_pct:
            eff_lev = min(eff_lev, Decimal("2.00"))
        if eff_lev > budget.min_leverage and stop_dist_pct > budget.tier2_max_stop_pct:
            eff_lev = budget.min_leverage

    step = precision.amount_step
    max_cap_notional = equity * budget.max_leverage * budget.fee_buffer
    raw_notional = min(eff_lev * equity * budget.fee_buffer, max_cap_notional)
    q_qty = floor_to_step(raw_notional / ref_entry, step)
    notional = q_qty * ref_entry
    actual_lev = notional / equity

    # Ensure strictly >= budget.min_leverage after step quantization (SPEC §5.1)
    if actual_lev < budget.min_leverage:
        floor_qty = ceil_to_step(
            (equity * budget.min_leverage * budget.floor_buffer) / ref_entry, step
        )
        floor_notional = floor_qty * ref_entry
        if floor_notional / equity <= budget.max_leverage:
            q_qty = floor_qty
            notional = floor_notional
            actual_lev = notional / equity

    if actual_lev > budget.max_leverage:
        q_qty = floor_to_step(max_cap_notional / ref_entry, step)
        notional = q_qty * ref_entry
        actual_lev = notional / equity

    if precision.min_amount is not None and q_qty < precision.min_amount:
        return SizingDecision(
            accepted=False,
            reject_reason="below_min_amount",
            side=side,
            ref_entry=ref_entry,
            hard_sl=hard_sl,
            stop_dist_pct=stop_dist_pct,
            requested_leverage=req_lev,
            target_leverage=eff_lev,
            actual_entry_leverage=actual_lev,
            qty=q_qty,
            notional=notional,
            conviction_score=conviction_score,
            conviction_reasons=reasons_tuple,
            brake_applied=brake_applied,
        )

    if precision.min_notional is not None and notional < precision.min_notional:
        return SizingDecision(
            accepted=False,
            reject_reason="below_min_notional",
            side=side,
            ref_entry=ref_entry,
            hard_sl=hard_sl,
            stop_dist_pct=stop_dist_pct,
            requested_leverage=req_lev,
            target_leverage=eff_lev,
            actual_entry_leverage=actual_lev,
            qty=q_qty,
            notional=notional,
            conviction_score=conviction_score,
            conviction_reasons=reasons_tuple,
            brake_applied=brake_applied,
        )

    if not (budget.min_leverage <= actual_lev <= budget.max_leverage):
        return SizingDecision(
            accepted=False,
            reject_reason="leverage_out_of_bounds",
            side=side,
            ref_entry=ref_entry,
            hard_sl=hard_sl,
            stop_dist_pct=stop_dist_pct,
            requested_leverage=req_lev,
            target_leverage=eff_lev,
            actual_entry_leverage=actual_lev,
            qty=q_qty,
            notional=notional,
            conviction_score=conviction_score,
            conviction_reasons=reasons_tuple,
            brake_applied=brake_applied,
        )

    return SizingDecision(
        accepted=True,
        reject_reason="",
        side=side,
        ref_entry=ref_entry,
        hard_sl=hard_sl,
        stop_dist_pct=stop_dist_pct,
        requested_leverage=req_lev,
        target_leverage=eff_lev,
        actual_entry_leverage=actual_lev,
        qty=q_qty,
        notional=notional,
        conviction_score=conviction_score,
        conviction_reasons=reasons_tuple,
        brake_applied=brake_applied,
    )


# ---------------------------------------------------------------------------
# Mandatory Trade Audit Log (SPEC §5.1)
# ---------------------------------------------------------------------------


@dataclass
class TradeAuditRecord:
    """Audit record emitted for every executed trade."""

    entry_ts: int
    exit_ts: Optional[int]
    side: str  # "long" | "short"
    leverage_at_entry: Decimal
    actual_entry_leverage: Decimal
    conviction_score: float
    conviction_reasons: Tuple[str, ...]
    entry_price: Decimal
    hard_sl: Decimal
    sl_hit: bool = False
    tp_hit: bool = False
    exit_reason: str = ""
    net_pnl: Decimal = ZERO
    qty: Decimal = ZERO
    stop_dist_pct: Optional[Decimal] = None
    exit_price: Optional[Decimal] = None
    brake_applied: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_ts": self.entry_ts,
            "exit_ts": self.exit_ts,
            "side": self.side,
            "leverage_at_entry": str(self.leverage_at_entry),
            "actual_entry_leverage": str(self.actual_entry_leverage),
            "conviction_score": self.conviction_score,
            "conviction_reasons": list(self.conviction_reasons),
            "entry_price": str(self.entry_price),
            "hard_sl": str(self.hard_sl),
            "sl_hit": self.sl_hit,
            "tp_hit": self.tp_hit,
            "exit_reason": self.exit_reason,
            "net_pnl": str(self.net_pnl),
            "qty": str(self.qty),
            "stop_dist_pct": (
                str(self.stop_dist_pct) if self.stop_dist_pct is not None else None
            ),
            "exit_price": str(self.exit_price) if self.exit_price is not None else None,
            "brake_applied": self.brake_applied,
        }


@dataclass
class _EntryPlan:
    side: Side
    hard_sl: Decimal
    tp1_price: Optional[Decimal]
    tp2_price: Optional[Decimal]
    tp1_frac: Decimal
    sizing: SizingDecision
    equity_before: Decimal
    meta: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Open-Position Lifecycle Action Protocol (P0-1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PositionAction:
    """Action returned by ``evaluate_open_position(ctx, bar, snap, pos)``."""

    action: str  # "HOLD" | "EXIT" | "REVERSE" | "UPDATE_SL"
    reason: str = ""
    new_stop_loss: Optional[Decimal] = None
    reverse_plan: Optional["_EntryPlan"] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        act = str(self.action or "HOLD").strip().upper()
        if act not in ("HOLD", "EXIT", "REVERSE", "UPDATE_SL"):
            raise ValueError(f"Unsupported PositionAction.action: {self.action!r}")
        object.__setattr__(self, "action", act)


# ---------------------------------------------------------------------------
# Shared Strategy Lifecycle Base (Engine Quirks & Audit Enforcement)
# ---------------------------------------------------------------------------


class SOXLBaseStrategy(BacktestStrategy):
    """Shared lifecycle base handling BacktestEngine quirks and TradeAuditRecord.

    Handles:
      - Price warmup gate (``bar.ts < eval_start_ts``).
      - End-of-window force-close (``CURRENT_CLOSE`` final bar vs ``NEXT_OPEN``
        penultimate bar) so ``round_trips`` and ``final_equity`` reconcile cleanly.
      - Flat-before-reverse (never submits a single ``2*qty`` reversal order).
      - ``NEXT_OPEN`` safe TP limit placement (via ``on_fill`` or subsequent ``on_bar``
        only when ``pos.contracts > ZERO``).
      - ``pessimistic_sl_first=True`` mode (disables resting TP limit orders and
        evaluates intra-bar SL strictly BEFORE TP inside ``on_bar``).
    """

    exec_timeframe: str = "1h"
    asset_profile: Optional[Any] = None

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = SYMBOL,
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        pessimistic_sl_first: bool = False,
        risk_budget: RiskBudget = RiskBudget(),
        execution_guard: Optional[ExecutionGuard] = None,
        exchange_stop_loss: bool = False,
        asset_profile: Optional[Any] = None,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = int(eval_start_ts)
        self.eval_end_decision_ts = (
            int(eval_end_decision_ts) if eval_end_decision_ts is not None else None
        )
        self.pessimistic_sl_first = bool(pessimistic_sl_first)
        self.risk_budget = risk_budget
        self.execution_guard = execution_guard
        self.exchange_stop_loss = bool(exchange_stop_loss)
        self.asset_profile = asset_profile

        self.audit_log: List[TradeAuditRecord] = []
        self._active_audit: Optional[TradeAuditRecord] = None
        self._active_plan: Optional[_EntryPlan] = None
        self._pending_entry_plan: Optional[_EntryPlan] = None
        self._pending_exit_info: Optional[Tuple[str, bool, bool]] = None
        self._pending_reverse_plan: Optional[_EntryPlan] = None

        self.hard_sl: Optional[Decimal] = None
        self.initial_hard_sl: Optional[Decimal] = None
        self.tp1_price: Optional[Decimal] = None
        self.tp2_price: Optional[Decimal] = None
        self.tp1_frac: Decimal = Decimal("0.5")
        self.tp1_done: bool = False
        self.tp_orders_placed: bool = False
        self.entry_ts: Optional[int] = None
        self.entry_price: Optional[Decimal] = None
        self.pos_side: Optional[Side] = None
        self.pos_meta: Dict[str, Any] = {}
        self._equity_before_entry: Decimal = ZERO
        self._last_exit_bar_ts: Optional[int] = None

        self._inst_precision: Optional[MarketPrecision] = None
        self._is_next_open: bool = False
        self._sl_order_id: Optional[str] = None
        self._sl_order_price: Optional[Decimal] = None
        self._sl_order_qty: Decimal = ZERO

    def on_start(self, ctx: BacktestContext) -> None:
        inst = ctx.broker._inst(self.symbol)
        self._inst_precision = inst.precision
        self._is_next_open = (
            ctx.broker.config.fill_config.market_fill_timing
            is MarketFillTiming.NEXT_OPEN
        )

    def _precision(self, ctx: BacktestContext) -> MarketPrecision:
        if self._inst_precision is None:
            self._inst_precision = ctx.broker._inst(self.symbol).precision
        return self._inst_precision

    def _is_next_open_mode(self, ctx: BacktestContext) -> bool:
        return (
            ctx.broker.config.fill_config.market_fill_timing
            is MarketFillTiming.NEXT_OPEN
        )

    def _is_force_close_bar(self, ctx: BacktestContext, bar: Bar) -> bool:
        if self.eval_end_decision_ts is None:
            return False
        tf_ms = TF_MS[self.exec_timeframe]
        if self._is_next_open_mode(ctx):
            # Penultimate bar: close order submitted here fills at the final bar open
            return bar.ts >= self.eval_end_decision_ts - 2 * tf_ms
        # Final bar under CURRENT_CLOSE
        return bar.ts >= self.eval_end_decision_ts - tf_ms

    def evaluate_open_position(
        self,
        ctx: Any,
        bar: Bar,
        snap: CausalSnapshot,
        pos: Any,
    ) -> PositionAction:
        """Default conservative open-position handler (D1 fail-closed contract).

        Subclasses that manage live open positions (e.g., time stops, trailing
        SL updates, signal exits) override this method. All other subclasses
        inherit HOLD so live scanners never treat an open position as flat.
        """
        return PositionAction(action="HOLD", reason="default_hold_open_position")

    def _should_block_new_entry(self, ctx: BacktestContext, bar: Bar) -> bool:
        if bar.ts < self.eval_start_ts:
            return True
        if self.execution_guard is not None:
            if not self.execution_guard.evaluate(
                bar.ts, symbol=self.symbol, asset_profile=getattr(self, "asset_profile", None)
            ).allow_entry:
                return True
        if self.eval_end_decision_ts is None:
            return False
        tf_ms = TF_MS[self.exec_timeframe]
        if self._is_next_open_mode(ctx):
            # Do not open on penultimate or final bar so nothing fills on final bar
            return bar.ts >= self.eval_end_decision_ts - 2 * tf_ms
        return bar.ts >= self.eval_end_decision_ts - tf_ms

    def _apply_execution_guard_to_plan(
        self, ctx: BacktestContext, bar: Bar, plan: _EntryPlan
    ) -> Optional[_EntryPlan]:
        """Apply US-open leverage capping (e.g. 1.0x at 09:00-10:00 ET) if configured."""
        if self.execution_guard is None:
            return plan
        eval_res = self.execution_guard.evaluate(
            bar.ts,
            requested_leverage=plan.sizing.target_leverage,
            symbol=self.symbol,
            asset_profile=getattr(self, "asset_profile", None),
        )
        if not eval_res.allow_entry:
            return None
        if eval_res.leverage_cap is None or plan.sizing.target_leverage <= eval_res.leverage_cap:
            return plan
        reasons = tuple(dict.fromkeys(plan.sizing.conviction_reasons + ("us_open_leverage_cap",)))
        guard_budget = (
            replace(self.risk_budget, min_leverage=eval_res.leverage_cap)
            if eval_res.leverage_cap < self.risk_budget.min_leverage
            else self.risk_budget
        )
        capped_sizing = compute_dynamic_sizing(
            side=plan.side,
            ref_entry=plan.sizing.ref_entry,
            hard_sl=plan.hard_sl,
            equity=plan.equity_before,
            precision=self._precision(ctx),
            target_leverage=eval_res.leverage_cap,
            conviction_score=plan.sizing.conviction_score,
            conviction_reasons=reasons,
            global_account_ratio=None,
            budget=guard_budget,
        )
        if not capped_sizing.accepted:
            return None
        return _EntryPlan(
            side=plan.side,
            hard_sl=plan.hard_sl,
            tp1_price=plan.tp1_price,
            tp2_price=plan.tp2_price,
            tp1_frac=plan.tp1_frac,
            sizing=capped_sizing,
            equity_before=plan.equity_before,
            meta=plan.meta,
        )

    def _sync_stop_market_order(self, ctx: BacktestContext, qty: Decimal) -> None:
        """Ensure an exchange-native Stop-Market order protects the active position."""
        if not self.exchange_stop_loss:
            return
        if qty <= ZERO or self.hard_sl is None or self.pos_side is None:
            if self._sl_order_id is not None:
                ctx.cancel_order(self._sl_order_id, self.symbol)
                self._sl_order_id = None
                self._sl_order_price = None
                self._sl_order_qty = ZERO
            return
        tick = self._precision(ctx).price_tick
        q_sl = quantize_to_step(self.hard_sl, tick)
        if q_sl <= ZERO:
            return
        if (
            self._sl_order_id is not None
            and self._sl_order_price == q_sl
            and self._sl_order_qty == qty
        ):
            still_open = any(o.id == self._sl_order_id for o in ctx.open_orders(self.symbol))
            if still_open:
                return
        if self._sl_order_id is not None:
            ctx.cancel_order(self._sl_order_id, self.symbol)
            self._sl_order_id = None
        if self.pos_side is Side.BUY:
            res = ctx.sell_stop_market(self.symbol, qty, q_sl, reduce_only=True)
        else:
            res = ctx.buy_stop_market(self.symbol, qty, q_sl, reduce_only=True)
        self._sl_order_id = res.id
        self._sl_order_price = q_sl
        self._sl_order_qty = qty

    def _pos_contracts_and_side(
        self, ctx: BacktestContext
    ) -> Tuple[Decimal, Optional[Side]]:
        pos = ctx.position(self.symbol)
        if pos is None or pos.contracts <= ZERO:
            return ZERO, None
        return pos.contracts, (Side.BUY if pos.side == "long" else Side.SELL)

    def _submit_tp_limits(self, ctx: BacktestContext, total_qty: Decimal) -> None:
        if self.pessimistic_sl_first or self.tp_orders_placed:
            return
        if total_qty <= ZERO or self.pos_side is None or self.entry_price is None:
            return
        prec = self._precision(ctx)
        tick = prec.price_tick
        step = prec.amount_step

        placed_any = False
        if (
            self.tp1_price is not None
            and self.tp2_price is not None
            and not self.tp1_done
            and ZERO < self.tp1_frac < ONE
        ):
            qty1 = floor_to_step(total_qty * self.tp1_frac, step)
            qty2 = total_qty - qty1
            tp1 = quantize_to_step(self.tp1_price, tick)
            tp2 = quantize_to_step(self.tp2_price, tick)
            if self.pos_side is Side.BUY:
                if qty1 >= (prec.min_amount or step) and tp1 > self.entry_price:
                    ctx.sell_limit(
                        self.symbol, qty1, tp1, post_only=False, reduce_only=True
                    )
                    placed_any = True
                if qty2 >= (prec.min_amount or step) and tp2 > self.entry_price:
                    ctx.sell_limit(
                        self.symbol, qty2, tp2, post_only=False, reduce_only=True
                    )
                    placed_any = True
            else:
                if qty1 >= (prec.min_amount or step) and tp1 < self.entry_price:
                    ctx.buy_limit(
                        self.symbol, qty1, tp1, post_only=False, reduce_only=True
                    )
                    placed_any = True
                if qty2 >= (prec.min_amount or step) and tp2 < self.entry_price:
                    ctx.buy_limit(
                        self.symbol, qty2, tp2, post_only=False, reduce_only=True
                    )
                    placed_any = True
        elif self.tp2_price is not None:
            tp_only = quantize_to_step(self.tp2_price, tick)
            if self.pos_side is Side.BUY and tp_only > self.entry_price:
                ctx.sell_limit(
                    self.symbol, total_qty, tp_only, post_only=False, reduce_only=True
                )
                placed_any = True
            elif self.pos_side is Side.SELL and tp_only < self.entry_price:
                ctx.buy_limit(
                    self.symbol, total_qty, tp_only, post_only=False, reduce_only=True
                )
                placed_any = True

        self.tp_orders_placed = placed_any

    def _move_sl_to_breakeven(self) -> None:
        if self.entry_price is None or self.hard_sl is None or self.pos_side is None:
            return
        # Fee-adjusted breakeven buffer (~0.12% covers taker+maker+slip)
        if self.pos_side is Side.BUY:
            be = self.entry_price * Decimal("1.0012")
            if self.hard_sl < be:
                self.hard_sl = be
        else:
            be = self.entry_price * Decimal("0.9988")
            if self.hard_sl > be:
                self.hard_sl = be

    def _finalize_audit(
        self,
        ctx: BacktestContext,
        *,
        exit_ts: int,
        exit_price: Optional[Decimal],
        exit_reason: str,
        sl_hit: bool,
        tp_hit: bool,
    ) -> None:
        if self._active_audit is not None:
            rec = self._active_audit
            rec.exit_ts = exit_ts
            rec.exit_price = exit_price
            rec.exit_reason = exit_reason
            rec.sl_hit = rec.sl_hit or sl_hit
            rec.tp_hit = rec.tp_hit or tp_hit
            rec.net_pnl = ctx.equity() - self._equity_before_entry
            self.audit_log.append(rec)
            self._active_audit = None
        self._reset_position_state()

    def _reset_position_state(self) -> None:
        self._active_plan = None
        self._pending_exit_info = None
        self.hard_sl = None
        self.initial_hard_sl = None
        self.tp1_price = None
        self.tp2_price = None
        self.tp1_done = False
        self.tp_orders_placed = False
        self.entry_ts = None
        self.entry_price = None
        self.pos_side = None
        self.pos_meta = {}
        self._sl_order_id = None
        self._sl_order_price = None
        self._sl_order_qty = ZERO

    def _open_position(self, ctx: BacktestContext, bar: Bar, plan: _EntryPlan) -> bool:
        """Execute an entry plan safely under both CURRENT_CLOSE and NEXT_OPEN."""
        qty, cur_side = self._pos_contracts_and_side(ctx)
        if qty > ZERO or cur_side is not None:
            return False
        if ctx.open_orders(self.symbol) or self._pending_entry_plan is not None:
            return False

        guarded_plan = self._apply_execution_guard_to_plan(ctx, bar, plan)
        if guarded_plan is None:
            return False
        plan = guarded_plan

        # Final margin check before submitting order
        inst = ctx.broker._inst(self.symbol)
        settle = inst.settle_currency or ctx.broker.config.quote_currency
        avail = ctx.broker._futures_available_margin(settle)
        req_im = (
            plan.sizing.notional / inst.leverage
            + plan.sizing.notional * ctx.broker._max_fee_rate()
        )
        if avail < req_im:
            return False

        self._equity_before_entry = plan.equity_before
        self._pending_entry_plan = plan

        if plan.side is Side.BUY:
            ctx.buy_market(self.symbol, plan.sizing.qty)
        else:
            ctx.sell_market(self.symbol, plan.sizing.qty)

        # Under CURRENT_CLOSE, position is opened immediately
        new_qty, new_side = self._pos_contracts_and_side(ctx)
        if new_qty > ZERO and new_side is not None:
            pos = ctx.position(self.symbol)
            assert pos is not None and pos.entry_price is not None
            self._activate_position(
                ctx,
                plan=plan,
                entry_ts=bar.ts,
                entry_price=pos.entry_price,
                filled_qty=new_qty,
            )
            self._pending_entry_plan = None
            if not self.pessimistic_sl_first:
                self._submit_tp_limits(ctx, new_qty)
            self._sync_stop_market_order(ctx, new_qty)
            return True
        return True

    def _activate_position(
        self,
        ctx: BacktestContext,
        *,
        plan: _EntryPlan,
        entry_ts: int,
        entry_price: Decimal,
        filled_qty: Decimal,
    ) -> None:
        self._active_plan = plan
        self.pos_side = plan.side
        self.entry_ts = entry_ts
        self.entry_price = entry_price
        self.hard_sl = plan.hard_sl
        self.initial_hard_sl = plan.hard_sl
        self.tp1_price = plan.tp1_price
        self.tp2_price = plan.tp2_price
        self.tp1_frac = plan.tp1_frac
        self.tp1_done = False
        self.tp_orders_placed = False
        self.pos_meta = dict(plan.meta)

        eq_ref = plan.equity_before if plan.equity_before > ZERO else ctx.equity()
        actual_lev = (filled_qty * entry_price) / eq_ref if eq_ref > ZERO else ZERO
        self._active_audit = TradeAuditRecord(
            entry_ts=entry_ts,
            exit_ts=None,
            side="long" if plan.side is Side.BUY else "short",
            leverage_at_entry=plan.sizing.target_leverage,
            actual_entry_leverage=actual_lev,
            conviction_score=plan.sizing.conviction_score,
            conviction_reasons=plan.sizing.conviction_reasons,
            entry_price=entry_price,
            hard_sl=plan.hard_sl,
            qty=filled_qty,
            stop_dist_pct=plan.sizing.stop_dist_pct,
            brake_applied=plan.sizing.brake_applied,
        )

    def _close_position(
        self,
        ctx: BacktestContext,
        bar: Bar,
        *,
        reason: str,
        sl_hit: bool = False,
        tp_hit: bool = False,
    ) -> bool:
        """Close full position with reduce_only=True; safe for flat-before-reverse."""
        qty, side = self._pos_contracts_and_side(ctx)
        if qty <= ZERO or side is None:
            return False
        ctx.cancel_all(self.symbol)
        self._pending_exit_info = (reason, sl_hit, tp_hit)
        if side is Side.BUY:
            ctx.sell_market(self.symbol, qty, reduce_only=True)
        else:
            ctx.buy_market(self.symbol, qty, reduce_only=True)

        # Under CURRENT_CLOSE, position closes immediately
        rem_qty, _ = self._pos_contracts_and_side(ctx)
        if rem_qty <= ZERO:
            last_px = ctx.price(self.symbol) or bar.close
            self._finalize_audit(
                ctx,
                exit_ts=bar.ts,
                exit_price=last_px,
                exit_reason=reason,
                sl_hit=sl_hit,
                tp_hit=tp_hit,
            )
            self._last_exit_bar_ts = bar.ts
            return True
        return False

    def _close_partial_tp1(self, ctx: BacktestContext, bar: Bar) -> bool:
        qty, side = self._pos_contracts_and_side(ctx)
        if qty <= ZERO or side is None or self.tp1_done:
            return False
        step = self._precision(ctx).amount_step
        min_amt = self._precision(ctx).min_amount or step
        part_qty = floor_to_step(qty * self.tp1_frac, step)
        if part_qty < min_amt or qty - part_qty < min_amt:
            return False

        if side is Side.BUY:
            ctx.sell_market(self.symbol, part_qty, reduce_only=True)
        else:
            ctx.buy_market(self.symbol, part_qty, reduce_only=True)

        self.tp1_done = True
        if self._active_audit is not None:
            self._active_audit.tp_hit = True
        self._move_sl_to_breakeven()
        return True

    def on_fill(self, ctx: BacktestContext, fill: Fill) -> None:
        if fill.symbol != self.symbol:
            return
        qty, side = self._pos_contracts_and_side(ctx)

        # Case 1: Queued entry market order just filled (NEXT_OPEN)
        if self._pending_entry_plan is not None and qty > ZERO and side is not None:
            plan = self._pending_entry_plan
            self._pending_entry_plan = None
            self._activate_position(
                ctx,
                plan=plan,
                entry_ts=fill.timestamp,
                entry_price=fill.price,
                filled_qty=qty,
            )
            if not self.pessimistic_sl_first:
                self._submit_tp_limits(ctx, qty)
            self._sync_stop_market_order(ctx, qty)
            return

        # Case 2: Active position reduced or closed during step_bar
        if self._active_audit is not None:
            if qty <= ZERO:
                ctx.cancel_all(self.symbol)
                if self._pending_exit_info is not None:
                    reason, sl_hit, tp_hit = self._pending_exit_info
                elif self._sl_order_id is not None and fill.order_id == self._sl_order_id:
                    reason = "trailing_or_be_sl" if self.tp1_done else "hard_sl"
                    sl_hit = True
                    tp_hit = self.tp1_done
                else:
                    reason = "tp_full" if self.tp1_done is False else "tp2"
                    sl_hit = False
                    tp_hit = True
                self._finalize_audit(
                    ctx,
                    exit_ts=fill.timestamp,
                    exit_price=fill.price,
                    exit_reason=reason,
                    sl_hit=sl_hit,
                    tp_hit=tp_hit,
                )
                self._last_exit_bar_ts = fill.timestamp
            else:
                # Partial TP limit filled -> move SL to breakeven and update Stop-Market
                if not self.tp1_done and fill.side is not self.pos_side:
                    self.tp1_done = True
                    self._active_audit.tp_hit = True
                    self._move_sl_to_breakeven()
                    self._sync_stop_market_order(ctx, qty)

    def _recompute_reverse_sizing(
        self,
        ctx: BacktestContext,
        bar: Bar,
        snap: Optional[CausalSnapshot],
        rev_plan: _EntryPlan,
    ) -> Optional[_EntryPlan]:
        """Recompute sizing at flat state while preserving crowding-brake caps."""
        fresh_eq = ctx.equity()
        global_account_ratio: Optional[float] = None
        if snap is not None:
            latest_gar = snap.long_short_latest(
                "global_account_ratio", tf=self.exec_timeframe
            )
            if latest_gar is None and self.exec_timeframe != "1h":
                latest_gar = snap.long_short_latest("global_account_ratio", tf="1h")
            if latest_gar is not None:
                raw_gar = latest_gar.get("long_short_ratio")
                if raw_gar is not None:
                    global_account_ratio = float(raw_gar)

        base_reasons = tuple(dict.fromkeys(rev_plan.sizing.conviction_reasons))
        fresh_sizing = compute_dynamic_sizing(
            side=rev_plan.side,
            ref_entry=bar.close,
            hard_sl=rev_plan.hard_sl,
            equity=fresh_eq,
            precision=self._precision(ctx),
            target_leverage=rev_plan.sizing.target_leverage,
            conviction_score=rev_plan.sizing.conviction_score,
            conviction_reasons=base_reasons,
            global_account_ratio=global_account_ratio,
            budget=self.risk_budget,
        )
        if not fresh_sizing.accepted:
            return None

        brake_applied = fresh_sizing.brake_applied or rev_plan.sizing.brake_applied
        dedup_reasons = tuple(dict.fromkeys(fresh_sizing.conviction_reasons))
        if brake_applied and "crowding_brake_cap" not in dedup_reasons:
            dedup_reasons = dedup_reasons + ("crowding_brake_cap",)
        requested_lev = (
            rev_plan.sizing.requested_leverage
            if rev_plan.sizing.brake_applied
            else fresh_sizing.requested_leverage
        )
        if (
            brake_applied != fresh_sizing.brake_applied
            or dedup_reasons != fresh_sizing.conviction_reasons
            or requested_lev != fresh_sizing.requested_leverage
        ):
            fresh_sizing = replace(
                fresh_sizing,
                requested_leverage=requested_lev,
                conviction_reasons=dedup_reasons,
                brake_applied=brake_applied,
            )

        return _EntryPlan(
            side=rev_plan.side,
            hard_sl=rev_plan.hard_sl,
            tp1_price=rev_plan.tp1_price,
            tp2_price=rev_plan.tp2_price,
            tp1_frac=rev_plan.tp1_frac,
            sizing=fresh_sizing,
            equity_before=fresh_eq,
            meta=rev_plan.meta,
        )

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
        snap = self.feed.snapshot_for_bar(bar, self.exec_timeframe)

        # 1. Force close at end of window
        if self._is_force_close_bar(ctx, bar):
            qty, _ = self._pos_contracts_and_side(ctx)
            if qty > ZERO:
                self._close_position(ctx, bar, reason="window_end_force_close")
            else:
                ctx.cancel_all(self.symbol)
            self._pending_reverse_plan = None
            return

        # 2. If a queued NEXT_OPEN close just flattened us and we have a pending reverse
        qty, side = self._pos_contracts_and_side(ctx)
        if (
            qty <= ZERO
            and self._pending_reverse_plan is not None
            and not self._should_block_new_entry(ctx, bar)
        ):
            rev_plan = self._pending_reverse_plan
            self._pending_reverse_plan = None
            ctx.cancel_all(self.symbol)
            # Recompute sizing with current equity at flat state
            updated_plan = self._recompute_reverse_sizing(ctx, bar, snap, rev_plan)
            if updated_plan is not None:
                self._open_position(ctx, bar, updated_plan)
            return

        # 3. Manage existing open position
        if qty > ZERO and side is not None:
            if not self.pessimistic_sl_first and not self.tp_orders_placed:
                self._submit_tp_limits(ctx, qty)

            if self._pending_exit_info is not None:
                # Waiting for NEXT_OPEN close fill
                return

            # In pessimistic_sl_first mode, check SL strictly BEFORE TP on intra-bar extremes
            if self.pessimistic_sl_first and self.hard_sl is not None:
                sl_triggered = (
                    (bar.low <= self.hard_sl)
                    if side is Side.BUY
                    else (bar.high >= self.hard_sl)
                )
                if sl_triggered:
                    reason = "breakeven_sl" if self.tp1_done else "hard_sl"
                    self._close_position(ctx, bar, reason=reason, sl_hit=True)
                    return

                if self.tp2_price is not None:
                    tp2_hit = (
                        (bar.high >= self.tp2_price)
                        if side is Side.BUY
                        else (bar.low <= self.tp2_price)
                    )
                    if tp2_hit:
                        self._close_position(ctx, bar, reason="tp2", tp_hit=True)
                        return

                if self.tp1_price is not None and not self.tp1_done:
                    tp1_hit = (
                        (bar.high >= self.tp1_price)
                        if side is Side.BUY
                        else (bar.low <= self.tp1_price)
                    )
                    if tp1_hit:
                        self._close_partial_tp1(ctx, bar)

            # Strategy-specific exit / trailing / reversal check
            exit_action = self.manage_position(ctx, bar, snap, side, qty)
            if exit_action is not None:
                action_type, reason, rev_plan = exit_action
                if action_type == "close":
                    is_sl = "sl" in reason
                    self._close_position(ctx, bar, reason=reason, sl_hit=is_sl)
                    return
                if action_type == "reverse" and rev_plan is not None:
                    # Flat-before-reverse invariant
                    is_sl = "sl" in reason
                    flat_now = self._close_position(
                        ctx, bar, reason=reason, sl_hit=is_sl
                    )
                    if flat_now and not self._should_block_new_entry(ctx, bar):
                        ctx.cancel_all(self.symbol)
                        updated_plan = self._recompute_reverse_sizing(
                            ctx, bar, snap, rev_plan
                        )
                        if updated_plan is not None:
                            self._open_position(ctx, bar, updated_plan)
                    elif not self._should_block_new_entry(ctx, bar):
                        self._pending_reverse_plan = rev_plan
                    return
            # Sync Stop-Market SL if manage_position updated hard_sl (e.g. trailing SL)
            rem_qty, _ = self._pos_contracts_and_side(ctx)
            if rem_qty > ZERO:
                self._sync_stop_market_order(ctx, rem_qty)
            return

        # 4. Flat: wait if an entry order is already pending
        if self._pending_entry_plan is not None or ctx.open_orders(self.symbol):
            return

        if self._should_block_new_entry(ctx, bar):
            return

        plan = self.generate_entry(ctx, bar, snap)
        if plan is not None and plan.sizing.accepted:
            self._open_position(ctx, bar, plan)

    def on_stop(self, ctx: BacktestContext) -> None:
        # Defensive cleanup if liquidation or edge condition left an audit record open
        if self._active_audit is not None:
            qty, _ = self._pos_contracts_and_side(ctx)
            if qty <= ZERO:
                self._finalize_audit(
                    ctx,
                    exit_ts=ctx.now_ts,
                    exit_price=ctx.price(self.symbol),
                    exit_reason="stopped_or_liquidated",
                    sl_hit=True,
                    tp_hit=False,
                )

    def manage_position(
        self,
        ctx: BacktestContext,
        bar: Bar,
        snap: CausalSnapshot,
        side: Side,
        qty: Decimal,
    ) -> Optional[Tuple[str, str, Optional[_EntryPlan]]]:
        """Override in subclasses to update trailing SL or return ('close'|'reverse', reason, rev_plan)."""
        return None

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        """Override in subclasses to evaluate two-way entry signals."""
        return None


# ---------------------------------------------------------------------------
# Baseline RangeStrategy (faithful port of backtest_soxl_range.py)
# ---------------------------------------------------------------------------


def _calc_atr(bars: Sequence[Bar], period: int = 14) -> Optional[Decimal]:
    if len(bars) < period + 1:
        return None
    trs: List[Decimal] = []
    for i in range(len(bars) - period, len(bars)):
        cur = bars[i]
        prev = bars[i - 1]
        tr = max(
            cur.high - cur.low,
            abs(cur.high - prev.close),
            abs(cur.low - prev.close),
        )
        trs.append(tr)
    return sum(trs, ZERO) / Decimal(period)


def _calc_adx(bars: Sequence[Bar], period: int = 14) -> Optional[Decimal]:
    if len(bars) < period * 2 + 1:
        return None
    dxs: List[Decimal] = []
    for end in range(len(bars) - period + 1, len(bars) + 1):
        sub = bars[end - period - 1 : end]
        plus_dm = ZERO
        minus_dm = ZERO
        tr_sum = ZERO
        for j in range(1, len(sub)):
            up = sub[j].high - sub[j - 1].high
            down = sub[j - 1].low - sub[j].low
            if up > down and up > ZERO:
                plus_dm += up
            if down > up and down > ZERO:
                minus_dm += down
            tr = max(
                sub[j].high - sub[j].low,
                abs(sub[j].high - sub[j - 1].close),
                abs(sub[j].low - sub[j - 1].close),
            )
            tr_sum += tr
        if tr_sum <= ZERO:
            continue
        pdi = plus_dm / tr_sum * Decimal("100")
        mdi = minus_dm / tr_sum * Decimal("100")
        denom = pdi + mdi
        if denom > ZERO:
            dxs.append(abs(pdi - mdi) / denom * Decimal("100"))
    if not dxs:
        return None
    return sum(dxs, ZERO) / Decimal(len(dxs))


class RangeStrategy(BacktestStrategy):
    """Faithful port of ``backtest_soxl_range.py`` baseline (4h long-only range).

    Supports optional ``eval_end_decision_ts`` end-of-window force-close,
    ``NEXT_OPEN`` safe TP placement via ``on_fill``, and ``pessimistic_sl_first``
    stress mode while preserving exact baseline parity when defaults are used.
    """

    def __init__(
        self,
        symbol: str = SYMBOL,
        *,
        mode: str = "proposed",  # "proposed" | "naive"
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        timeframe: str = "4h",
        risk_budget: Decimal = Decimal("200"),
        max_notional: Decimal = Decimal("5000"),
        pessimistic_sl_first: bool = False,
        force_close_at_end: bool = False,
    ) -> None:
        self.symbol = symbol
        self.mode = mode
        self.eval_start_ts = int(eval_start_ts)
        self.eval_end_decision_ts = (
            int(eval_end_decision_ts) if eval_end_decision_ts is not None else None
        )
        self.timeframe = timeframe
        self.risk_budget = risk_budget
        self.max_notional = max_notional
        self.pessimistic_sl_first = bool(pessimistic_sl_first)
        self.force_close_at_end = bool(force_close_at_end)

        self.entry_price: Optional[Decimal] = None
        self.hard_sl: Optional[Decimal] = None
        self.box_low_ref: Optional[Decimal] = None
        self.box_mid_ref: Optional[Decimal] = None
        self.tp1_price: Optional[Decimal] = None
        self.tp2_price: Optional[Decimal] = None
        self.tp1_done: bool = False
        self.tp_orders_placed: bool = False
        self.consec_below: int = 0
        self.pending_entry: bool = False
        self.pending_qty: Decimal = ZERO
        self.trades_entered: int = 0
        self.sl_exits: int = 0
        self.falsify_exits: int = 0
        self.audit_log: List[TradeAuditRecord] = []
        self._active_audit: Optional[TradeAuditRecord] = None
        self._eq_before: Decimal = ZERO

    def _is_next_open(self, ctx: BacktestContext) -> bool:
        return (
            ctx.broker.config.fill_config.market_fill_timing
            is MarketFillTiming.NEXT_OPEN
        )

    def _is_force_close_bar(self, ctx: BacktestContext, bar: Bar) -> bool:
        if not self.force_close_at_end or self.eval_end_decision_ts is None:
            return False
        tf_ms = TF_MS[self.timeframe]
        if self._is_next_open(ctx):
            return bar.ts >= self.eval_end_decision_ts - 2 * tf_ms
        return bar.ts >= self.eval_end_decision_ts - tf_ms

    def _place_tp_orders(self, ctx: BacktestContext, qty: Decimal) -> None:
        if self.pessimistic_sl_first or self.tp_orders_placed:
            return
        if qty <= ZERO or self.entry_price is None:
            return
        if self.mode == "proposed":
            qty1 = floor_to_step(qty * Decimal("0.5"), Decimal("0.01"))
            qty2 = qty - qty1
            if qty1 > ZERO and self.tp1_price is not None and self.tp1_price > self.entry_price:
                ctx.sell_limit(
                    self.symbol, qty1, self.tp1_price, post_only=False, reduce_only=True
                )
            if qty2 > ZERO and self.tp2_price is not None and self.tp2_price > self.entry_price:
                ctx.sell_limit(
                    self.symbol, qty2, self.tp2_price, post_only=False, reduce_only=True
                )
        else:
            if self.tp2_price is not None and self.tp2_price > self.entry_price:
                ctx.sell_limit(
                    self.symbol, qty, self.tp2_price, post_only=False, reduce_only=True
                )
        self.tp_orders_placed = True

    def on_fill(self, ctx: BacktestContext, fill: Fill) -> None:
        if fill.symbol != self.symbol:
            return
        pos = ctx.position(self.symbol)
        pos_qty = pos.contracts if pos is not None else ZERO

        if self.pending_entry and pos_qty > ZERO:
            self.pending_entry = False
            self.entry_price = fill.price
            if self._active_audit is not None:
                self._active_audit.entry_ts = fill.timestamp
                self._active_audit.entry_price = fill.price
            self._place_tp_orders(ctx, pos_qty)
            return

        if self._active_audit is not None:
            if pos_qty <= ZERO:
                self._active_audit.exit_ts = fill.timestamp
                self._active_audit.exit_price = fill.price
                self._active_audit.tp_hit = True
                if not self._active_audit.exit_reason:
                    self._active_audit.exit_reason = "tp_full"
                self._active_audit.net_pnl = ctx.equity() - self._eq_before
                self.audit_log.append(self._active_audit)
                self._active_audit = None
                self._reset_pos_state()
            elif fill.side is Side.SELL and not self.tp1_done:
                self.tp1_done = True
                self._active_audit.tp_hit = True
                if self.entry_price is not None and self.hard_sl is not None:
                    self.hard_sl = max(self.hard_sl, self.entry_price)

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
        if bar.ts < self.eval_start_ts:
            return

        pos = ctx.position(self.symbol)
        if pos is not None:
            pos_qty = pos.contracts
        else:
            bal = ctx.balance(self.symbol.split("/")[0])
            pos_qty = bal.total
        has_pos = pos_qty > ZERO

        if self._is_force_close_bar(ctx, bar):
            if has_pos:
                ctx.cancel_all(self.symbol)
                ctx.sell_market(self.symbol, pos_qty, reduce_only=True)
                rem = ctx.position(self.symbol)
                if rem is None or rem.contracts <= ZERO:
                    if self._active_audit is not None:
                        self._active_audit.exit_ts = bar.ts
                        self._active_audit.exit_price = bar.close
                        self._active_audit.exit_reason = "window_end_force_close"
                        self._active_audit.net_pnl = ctx.equity() - self._eq_before
                        self.audit_log.append(self._active_audit)
                        self._active_audit = None
                    self._reset_pos_state()
            else:
                ctx.cancel_all(self.symbol)
            return

        hist = ctx.history(self.symbol, limit=40)
        if len(hist) < 30:
            return

        atr = _calc_atr(hist, 14)
        adx = _calc_adx(hist, 14)
        if atr is None or atr <= ZERO:
            return

        box_bars = hist[-19:-1]
        box_low = min(b.low for b in box_bars)
        box_high = max(b.high for b in box_bars)
        box_mid = (box_low + box_high) / Decimal("2")

        if has_pos:
            self.pending_entry = False
            if not self.pessimistic_sl_first and not self.tp_orders_placed:
                self._place_tp_orders(ctx, pos_qty)

            if self.pessimistic_sl_first:
                # Strict SL-first evaluation before TP inside on_bar
                if self.hard_sl is not None and bar.low <= self.hard_sl:
                    ctx.cancel_all(self.symbol)
                    ctx.sell_market(self.symbol, pos_qty, reduce_only=True)
                    self.sl_exits += 1
                    self._close_audit_sync(ctx, bar, "hard_sl", sl_hit=True)
                    self._reset_pos_state()
                    return
                if self.tp2_price is not None and bar.high >= self.tp2_price:
                    ctx.cancel_all(self.symbol)
                    ctx.sell_market(self.symbol, pos_qty, reduce_only=True)
                    self._close_audit_sync(ctx, bar, "tp2", tp_hit=True)
                    self._reset_pos_state()
                    return
                if (
                    self.mode == "proposed"
                    and not self.tp1_done
                    and self.tp1_price is not None
                    and bar.high >= self.tp1_price
                ):
                    q1 = floor_to_step(pos_qty * Decimal("0.5"), Decimal("0.01"))
                    if q1 > ZERO:
                        ctx.sell_market(self.symbol, q1, reduce_only=True)
                    self.tp1_done = True
                    if self._active_audit is not None:
                        self._active_audit.tp_hit = True
                    if self.entry_price is not None and self.hard_sl is not None:
                        self.hard_sl = max(self.hard_sl, self.entry_price)
            else:
                if self.mode == "proposed" and not self.tp1_done:
                    if bar.high >= box_mid and len(ctx.open_orders(self.symbol)) <= 1:
                        self.tp1_done = True
                        if self._active_audit is not None:
                            self._active_audit.tp_hit = True
                        if self.entry_price is not None and self.hard_sl is not None:
                            self.hard_sl = max(self.hard_sl, self.entry_price)

                if self.hard_sl is not None and bar.close <= self.hard_sl:
                    ctx.cancel_all(self.symbol)
                    ctx.sell_market(self.symbol, pos_qty, reduce_only=True)
                    self.sl_exits += 1
                    self._close_audit_sync(ctx, bar, "hard_sl", sl_hit=True)
                    self._reset_pos_state()
                    return

            if self.mode == "proposed" and self.box_low_ref is not None:
                if bar.close < self.box_low_ref:
                    self.consec_below += 1
                else:
                    self.consec_below = 0
                if self.consec_below >= 2 and (adx is None or adx >= Decimal("22")):
                    ctx.cancel_all(self.symbol)
                    ctx.sell_market(self.symbol, pos_qty, reduce_only=True)
                    self.falsify_exits += 1
                    self._close_audit_sync(ctx, bar, "falsify_exit", sl_hit=False)
                    self._reset_pos_state()
                    return
            return

        if self.pending_entry or ctx.open_orders(self.symbol):
            return
        self._reset_pos_state()

        if self.mode == "proposed":
            if adx is not None and adx >= Decimal("28"):
                return
            entry_ceiling = box_low + Decimal("0.35") * atr
            if not (bar.low <= entry_ceiling and bar.close >= box_low):
                return
            sl_price = quantize_to_step(box_low - Decimal("0.75") * atr, Decimal("0.01"))
        else:
            entry_ceiling = box_low + Decimal("0.35") * atr
            if bar.low > entry_ceiling:
                return
            sl_price = quantize_to_step(bar.close * Decimal("0.95"), Decimal("0.01"))

        stop_dist = bar.close - sl_price
        if stop_dist <= ZERO:
            return

        free_cash = ctx.balance("USDT").free
        eff_cap = min(self.max_notional, free_cash * Decimal("0.95"))
        if eff_cap <= Decimal("10"):
            return
        risk_qty = self.risk_budget / stop_dist
        cap_qty = eff_cap / bar.close
        qty = floor_to_step(min(risk_qty, cap_qty), Decimal("0.01"))
        if qty <= ZERO:
            return

        self._eq_before = ctx.equity()
        ctx.buy_market(self.symbol, qty)
        self.pending_entry = True
        self.pending_qty = qty
        self.entry_price = bar.close
        self.hard_sl = sl_price
        self.box_low_ref = box_low
        self.box_mid_ref = box_mid
        self.trades_entered += 1

        if self.mode == "proposed":
            self.tp1_price = quantize_to_step(box_mid, Decimal("0.01"))
            self.tp2_price = quantize_to_step(
                box_high - Decimal("0.25") * atr, Decimal("0.01")
            )
        else:
            self.tp1_price = None
            self.tp2_price = quantize_to_step(box_high, Decimal("0.01"))

        eq_ref = self._eq_before if self._eq_before > ZERO else Decimal("10000")
        lev = (qty * bar.close) / eq_ref
        self._active_audit = TradeAuditRecord(
            entry_ts=bar.ts,
            exit_ts=None,
            side="long",
            leverage_at_entry=lev,
            actual_entry_leverage=lev,
            conviction_score=1.0,
            conviction_reasons=("baseline_range",),
            entry_price=bar.close,
            hard_sl=sl_price,
            qty=qty,
            stop_dist_pct=stop_dist / bar.close,
        )

        # In CURRENT_CLOSE, position is already open; in NEXT_OPEN, wait for on_fill
        pos_after = ctx.position(self.symbol)
        if pos_after is not None and pos_after.contracts > ZERO:
            self.pending_entry = False
            self._place_tp_orders(ctx, pos_after.contracts)

    def _close_audit_sync(
        self,
        ctx: BacktestContext,
        bar: Bar,
        reason: str,
        *,
        sl_hit: bool = False,
        tp_hit: bool = False,
    ) -> None:
        if self._active_audit is None:
            return
        pos_after = ctx.position(self.symbol)
        if pos_after is not None and pos_after.contracts > ZERO:
            self._active_audit.exit_reason = reason
            self._active_audit.sl_hit = sl_hit
            self._active_audit.tp_hit = tp_hit
            return
        self._active_audit.exit_ts = bar.ts
        self._active_audit.exit_price = bar.close
        self._active_audit.exit_reason = reason
        self._active_audit.sl_hit = sl_hit
        self._active_audit.tp_hit = tp_hit
        self._active_audit.net_pnl = ctx.equity() - self._eq_before
        self.audit_log.append(self._active_audit)
        self._active_audit = None

    def _reset_pos_state(self) -> None:
        self.entry_price = None
        self.hard_sl = None
        self.box_low_ref = None
        self.box_mid_ref = None
        self.tp1_price = None
        self.tp2_price = None
        self.tp1_done = False
        self.tp_orders_placed = False
        self.consec_below = 0


# ---------------------------------------------------------------------------
# Convenience Window Runner
# ---------------------------------------------------------------------------


def run_window_backtest(
    snapshot: SOXLSnapshot,
    window: EvalWindow,
    strategy_factory: Callable[..., BacktestStrategy],
    *,
    exec_timeframe: str = "1h",
    fill_config: Optional[FillConfig] = None,
    include_funding: bool = True,
    enable_derivatives: bool = True,
    pessimistic_sl_first: bool = False,
    leverage: Decimal = Decimal("5"),
    margin_mode: MarginMode = MarginMode.CROSS,
    strategy_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[BacktestResult, BacktestStrategy]:
    """Run a single strategy on an ``EvalWindow`` with strict causal feed."""
    inst, cfg = build_soxl_instrument_and_config(
        snapshot,
        fill_config=fill_config,
        leverage=leverage,
        margin_mode=margin_mode,
    )
    feed = CausalMarketFeed.from_snapshot(
        snapshot,
        enable_derivatives=enable_derivatives,
        enable_funding=include_funding,
    )
    window_bars, _ = window.filter_bars(snapshot.bars_by_tf[exec_timeframe], exec_timeframe)
    funding_map = (
        {SYMBOL: snapshot.funding_events} if include_funding else {}
    )
    engine = BacktestEngine({SYMBOL: inst}, cfg, funding_events=funding_map)

    kwargs = dict(strategy_kwargs or {})
    if strategy_factory is RangeStrategy:
        strat = RangeStrategy(
            SYMBOL,
            eval_start_ts=window.eval_start_ts,
            eval_end_decision_ts=window.eval_end_decision_ts,
            timeframe=exec_timeframe,
            pessimistic_sl_first=pessimistic_sl_first,
            **kwargs,
        )
    else:
        strat = strategy_factory(
            feed,
            symbol=SYMBOL,
            eval_start_ts=window.eval_start_ts,
            eval_end_decision_ts=window.eval_end_decision_ts,
            pessimistic_sl_first=pessimistic_sl_first,
            **kwargs,
        )
    result = engine.run(strat, {SYMBOL: window_bars})
    return result, strat


__all__ = [
    "PositionAction",
    "RiskBudget",
    "SizingDecision",
    "TradeAuditRecord",
    "SOXLBaseStrategy",
    "RangeStrategy",
    "build_soxl_instrument_and_config",
    "ceil_to_step",
    "compute_dynamic_sizing",
    "run_window_backtest",
    "validate_stop_geometry",
]
