# -*- coding: utf-8 -*-
"""Unit tests for WeightAllocator 60d causal truncation & PortfolioRunner STRICT_EQUITY_GAP causality."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

import pytest

from exbacktest.models import Bar
from execution.margin_ledger import UnifiedMarginLedger
from execution.portfolio_runner import (
    PortfolioRunner,
    _VirtualStrategyContext,
    _VirtualSubBroker,
    _build_inst_and_cfg,
)
from routing.types import ALL_STRATEGY_IDS, AllocationDecision, RegimeState, WeightMode
from routing.weight_allocator import WeightAllocator
from strategies.soxl_data import SYMBOL, TF_MS


def test_weight_allocator_60d_causal_truncation_and_equal_fallback() -> None:
    """P1-3 #1: WeightAllocator must strictly use dates < utc_date(decision_ts) and fallback to equal if < 60d."""
    start = date(2021, 1, 1)
    # Build 65 daily shadow return observations for RBOT (low vol) and DMRR (high vol)
    rbot_series: List[Tuple[date, float]] = []
    dmrr_series: List[Tuple[date, float]] = []
    for i in range(65):
        d = start + timedelta(days=i)
        rbot_series.append((d, 0.005 if i % 2 == 0 else -0.005))
        dmrr_series.append((d, 0.020 if i % 2 == 0 else -0.020))

    alloc = WeightAllocator(
        WeightMode.CAUSAL_INV_VOL,
        shadow_daily_returns={"RBOT": rbot_series, "DMRR": dmrr_series},
        lookback_days=60,
        max_single_strategy_weight=1.0,
    )

    # On day index 59 (60th calendar day): only 59 strictly prior days (0..58) -> MUST fallback to 50/50
    day59_ts = int(datetime(2021, 3, 1, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert (date(2021, 3, 1) - start).days == 59
    w_fallback = alloc.allocate(("RBOT", "DMRR"), day59_ts)
    assert w_fallback["RBOT"] == pytest.approx(0.5, abs=1e-12)
    assert w_fallback["DMRR"] == pytest.approx(0.5, abs=1e-12)
    assert w_fallback["BBSS"] == pytest.approx(0.0, abs=1e-12)

    # On day index 60 (61st calendar day): exactly 60 strictly prior days (0..59) -> CAUSAL_INV_VOL active!
    # RBOT vol is 1/4 of DMRR vol -> RBOT weight = 4 / (4 + 1) = 0.80, DMRR weight = 0.20
    day60_ts = int(datetime(2021, 3, 2, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert (date(2021, 3, 2) - start).days == 60
    w_iv = alloc.allocate(("RBOT", "DMRR"), day60_ts)
    assert w_iv["RBOT"] == pytest.approx(0.80, abs=1e-3)
    assert w_iv["DMRR"] == pytest.approx(0.20, abs=1e-3)

    # Causal truncation check: mutating day 60 (same day) and day 61+ returns drastically MUST NOT change day60 weights
    rbot_mut = list(rbot_series)
    dmrr_mut = list(dmrr_series)
    for idx in range(60, 65):
        rbot_mut[idx] = (rbot_mut[idx][0], 5.0 if idx % 2 == 0 else -5.0)
        dmrr_mut[idx] = (dmrr_mut[idx][0], 0.0001)
    alloc_mut = WeightAllocator(
        WeightMode.CAUSAL_INV_VOL,
        shadow_daily_returns={"RBOT": rbot_mut, "DMRR": dmrr_mut},
        lookback_days=60,
        max_single_strategy_weight=1.0,
    )
    w_iv_mut = alloc_mut.allocate(("RBOT", "DMRR"), day60_ts)
    assert abs(w_iv["RBOT"] - w_iv_mut["RBOT"]) < 1e-12
    assert abs(w_iv["DMRR"] - w_iv_mut["DMRR"]) < 1e-12


def _make_bar(ts: int, o: float, h: float, l: float, c: float) -> Bar:
    return Bar(
        ts=ts,
        open=Decimal(f"{o:.2f}"),
        high=Decimal(f"{h:.2f}"),
        low=Decimal(f"{l:.2f}"),
        close=Decimal(f"{c:.2f}"),
        volume=Decimal("1000"),
        symbol=SYMBOL,
        timeframe="30m",
        closed=True,
    )


def test_strict_equity_gap_open_queue_causality_and_pending_plan_cleanup() -> None:
    """P1-1 & P1-3 #2:
    1. A router switch to OFF at bar_2's close_ts MUST NOT retroactively block an entry queued at bar_1's close
       that executes at bar_2.open.
    2. When a queued entry IS blocked because allow_new_entries was already False, _pending_entry_plan is cleared.
    """
    tf_30m = TF_MS["30m"]
    t0 = int(datetime(2021, 5, 3, 14, 0, tzinfo=timezone.utc).timestamp() * 1000)
    b1 = _make_bar(t0, 40.0, 40.5, 39.5, 40.0)
    b2 = _make_bar(t0 + tf_30m, 41.0, 41.5, 40.5, 41.0)
    b3 = _make_bar(t0 + 2 * tf_30m, 42.0, 42.5, 41.5, 42.0)

    # Part A: Verify causal ordering inside the exact PortfolioRunner loop structure:
    # At b1 close: DMRR is ACTIVE -> queues entry + sets _pending_entry_plan.
    # At b2 open (BEFORE b2 close_ts router switch): DMRR still has allow_new_entries=True -> MUST fill at b2.open!
    # At b2 close_ts: router switches DMRR OFF -> DMRR becomes DRAINING (open position preserved).
    ledger = UnifiedMarginLedger(initial_cash=10_000.0, taker_fee_rate=0.0)
    inst, cfg = _build_inst_and_cfg(initial_cash=10_000.0, continuous_perp=False, cost_multiplier=1.0)
    sub_broker = _VirtualSubBroker(ledger, inst, cfg)
    ctx = _VirtualStrategyContext(
        "DMRR", ledger, sub_broker, continuous_perp=False, spread_bp=0.0, taker_slippage_bp=0.0
    )

    class _QueuedEntryStrat:
        def __init__(self) -> None:
            self._pending_entry_plan: Optional[str] = None
            self.fills_received: List[float] = []

        def on_fill(self, c: _VirtualStrategyContext, fl: object) -> None:
            self.fills_received.append(float(getattr(fl, "price")))
            self._pending_entry_plan = None

        def on_bar(self, c: _VirtualStrategyContext, bar: Bar) -> None:
            if c.position(SYMBOL) is None and not c.open_orders(SYMBOL):
                self._pending_entry_plan = "pending_long_plan"
                c.buy_market(SYMBOL, Decimal("10"), reduce_only=False)

    strat = _QueuedEntryStrat()
    bars = [b1, b2, b3]

    # Router is ACTIVE at b1 close, then switches OFF at b2 close and b3 close
    def _router(close_ts: int) -> bool:
        return close_ts == b1.ts + tf_30m

    for s_bar in bars:
        close_ts = s_bar.ts + tf_30m
        # Step 0 (FIXED): fill queued orders at s_bar.open BEFORE close_ts routing update
        blocked_before = ctx.blocked_new_entries
        open_fills = ctx.process_queued_orders_at_open(s_bar)
        for fl in open_fills:
            strat.on_fill(ctx, fl)
        if ctx.blocked_new_entries > blocked_before:
            if getattr(strat, "_pending_entry_plan", None) is not None:
                strat._pending_entry_plan = None

        # Step 1: close_ts routing update
        allow_new = _router(close_ts)
        ctx.update_clock(s_bar, allocated_equity=10_000.0 if allow_new else 0.0, allow_new_entries=allow_new)
        strat.on_bar(ctx, s_bar)

    # Order queued at b1 close MUST have filled at b2.open (41.00) despite router turning OFF at b2 close!
    assert strat.fills_received == [41.0]
    assert ledger.get_position("DMRR").qty == pytest.approx(10.0, abs=1e-9)

    # Part B: When a queued entry IS blocked at open because allow_new_entries=False,
    # _pending_entry_plan must be cleared immediately.
    ledger2 = UnifiedMarginLedger(initial_cash=10_000.0, taker_fee_rate=0.0)
    sub_broker2 = _VirtualSubBroker(ledger2, inst, cfg)
    ctx2 = _VirtualStrategyContext(
        "DMRR", ledger2, sub_broker2, continuous_perp=False, spread_bp=0.0, taker_slippage_bp=0.0
    )
    strat2 = _QueuedEntryStrat()
    ctx2.update_clock(b1, allocated_equity=10_000.0, allow_new_entries=True)
    strat2.on_bar(ctx2, b1)
    assert strat2._pending_entry_plan == "pending_long_plan"
    assert len(ctx2.open_orders(SYMBOL)) == 1

    # Simulate allow_new_entries already False prior to b2 open
    ctx2.allow_new_entries = False
    blocked_before = ctx2.blocked_new_entries
    fills2 = ctx2.process_queued_orders_at_open(b2)
    if ctx2.blocked_new_entries > blocked_before:
        strat2._pending_entry_plan = None

    assert fills2 == []
    assert ctx2.blocked_new_entries == 1
    assert strat2._pending_entry_plan is None
    assert not ledger2.get_position("DMRR").is_open


def test_continuous_perp_gap_exit_override_no_double_slippage() -> None:
    """P2-1: gap_exit_price_override with gap_exit_apply_slip=False fills at exact clamped price (no +4bp double slip)."""
    ledger = UnifiedMarginLedger(initial_cash=10_000.0, taker_fee_rate=0.0)
    inst, cfg = _build_inst_and_cfg(initial_cash=10_000.0, continuous_perp=True, cost_multiplier=1.0)
    sub_broker = _VirtualSubBroker(ledger, inst, cfg)
    ctx = _VirtualStrategyContext(
        "RBOT", ledger, sub_broker, continuous_perp=True, spread_bp=2.0, taker_slippage_bp=3.0
    )
    # Open long 10 @ 50.0
    ledger.execute_trade("RBOT", 10.0, 50.0, ts=1000)

    # Gap clamped exit at exact 47.95 (hard_sl=48.00 - 10bp)
    ctx.now_ts = 2000
    ctx.gap_exit_price_override = 47.95
    ctx.gap_exit_apply_slip = False
    ctx.sell_market(SYMBOL, Decimal("10"), reduce_only=True)

    assert not ledger.get_position("RBOT").is_open
    # Last fill price must be exact 47.95, NOT 47.95 * (1 - 0.0004)
    assert ledger.fills[-1].price == pytest.approx(47.95, abs=1e-9)


def test_portfolio_runner_strict_equity_gap_open_queue_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-1 end-to-end: Actual PortfolioRunner.run(continuous_perp=False) must execute queued open
    orders BEFORE close_ts routing update, and clear _pending_entry_plan when blocked.
    """
    from strategies.soxl_data import CausalMarketFeed, EvalWindow, SOXLSnapshot
    import execution.portfolio_runner as pr_mod

    tf_30m = TF_MS["30m"]
    t0 = int(datetime(2021, 5, 3, 14, 0, tzinfo=timezone.utc).timestamp() * 1000)
    b1 = _make_bar(t0, 40.0, 40.5, 39.5, 40.0)
    b2 = _make_bar(t0 + tf_30m, 41.0, 41.5, 40.5, 41.0)
    b3 = _make_bar(t0 + 2 * tf_30m, 42.0, 42.5, 41.5, 42.0)

    snap = SOXLSnapshot(
        metadata={"symbol": SYMBOL},
        instrument_spec={},
        leverage_tiers={},
        funding_info={},
        klines_raw={},
        bars_by_tf={"30m": [b1, b2, b3], "1h": [], "4h": []},
        funding_raw=[],
        funding_events=[],
        open_interest={},
        long_short={},
    )
    feed = CausalMarketFeed.from_snapshot(snap)
    window = EvalWindow(
        name="TEST_EG_CAUSAL",
        label="Test EG Causality",
        eval_start_ts=t0,
        eval_end_decision_ts=t0 + 3 * tf_30m,
        warmup_start_ts=t0,
    )

    recorded: Dict[str, object] = {"fills": [], "pending_plan_after_b2": None}

    class _Dummy30mStrat:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._pending_entry_plan: Optional[str] = None
            self.hard_sl: Optional[Decimal] = None

        def on_start(self, ctx: _VirtualStrategyContext) -> None:
            return None

        def on_fill(self, ctx: _VirtualStrategyContext, fl: object) -> None:
            recorded["fills"].append(float(getattr(fl, "price")))  # type: ignore[union-attr]
            self._pending_entry_plan = None

        def on_bar(self, ctx: _VirtualStrategyContext, bar: Bar) -> None:
            if bar.ts == b1.ts:
                self._pending_entry_plan = "plan_from_b1"
                ctx.buy_market(SYMBOL, Decimal("10"), reduce_only=False)
            elif bar.ts == b2.ts:
                recorded["pending_plan_after_b2"] = self._pending_entry_plan
                # Close position cleanly at b3 open so round_trips increments
                pos = ctx.position(SYMBOL)
                if pos is not None:
                    ctx.sell_market(SYMBOL, pos.contracts, reduce_only=True)

        def on_stop(self, ctx: _VirtualStrategyContext) -> None:
            return None

        def _reset_position_state(self) -> None:
            self._pending_entry_plan = None

    monkeypatch.setitem(
        pr_mod.STRATEGY_REGISTRY,
        "Dual_Mode_Regime_Router",
        {"exec_timeframe": "30m", "factory": _Dummy30mStrat},
    )

    # Router enables DMRR at b1 close, then IMMEDIATELY disables DMRR at b2 close & b3 close
    def _router(close_ts: int) -> AllocationDecision:
        if close_ts == b1.ts + tf_30m:
            return AllocationDecision(
                as_of_ts=close_ts,
                regime=RegimeState.NORMAL,
                active_strategies=("DMRR",),
                weights={"RBOT": 0.0, "DMRR": 1.0, "BBSS": 0.0},
            )
        return AllocationDecision(
            as_of_ts=close_ts,
            regime=RegimeState.BEAR_CRASH,
            active_strategies=("BBSS",),
            weights={"RBOT": 0.0, "DMRR": 0.0, "BBSS": 1.0},
        )

    runner = PortfolioRunner(snap, feed, window, continuous_perp=False, cost_multiplier=1.0)
    res = runner.run(router_fn=_router, enabled_strategies=("DMRR",), enable_funding=False)

    # The entry queued at b1 close MUST have filled at b2.open (not retroactively blocked by b2 close_ts!)
    assert len(recorded["fills"]) == 2  # entry at b2.open + exit at b3.open
    assert recorded["pending_plan_after_b2"] is None
    assert res.blocked_new_entries["DMRR"] == 0
    assert res.total_round_trips == 1
