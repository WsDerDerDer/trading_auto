# -*- coding: utf-8 -*-
"""Gate G5 unit tests: strict non-intrusive DRAINING (no SL/TP rewrite, no forced close, block new entries)."""

from __future__ import annotations

from decimal import Decimal
from typing import Optional

from exbacktest.models import Bar
from execution.margin_ledger import UnifiedMarginLedger
from execution.portfolio_runner import _VirtualStrategyContext, _VirtualSubBroker, _build_inst_and_cfg
from routing.types import StrategyLifecycle
from strategies.soxl_data import SYMBOL


def _bar(ts: int, o: float, h: float, l: float, c: float) -> Bar:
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


class _DummyManagedStrategy:
    """Minimal strategy with native hard_sl & tp2_price to verify Gate G5 non-intrusive DRAINING."""

    def __init__(self) -> None:
        self.hard_sl: Optional[Decimal] = None
        self.tp2_price: Optional[Decimal] = None
        self.entry_attempts: int = 0
        self.native_exits: int = 0

    def on_bar(self, ctx: _VirtualStrategyContext, bar: Bar) -> None:
        pos = ctx.position(SYMBOL)
        if pos is not None and pos.contracts > Decimal("0"):
            # Native software SL/TP management (must remain untouched during DRAINING)
            if self.hard_sl is not None and bar.low <= self.hard_sl:
                ctx.sell_market(SYMBOL, pos.contracts, reduce_only=True)
                self.native_exits += 1
                self.hard_sl = None
                self.tp2_price = None
                return
            if self.tp2_price is not None and bar.high >= self.tp2_price:
                ctx.sell_market(SYMBOL, pos.contracts, reduce_only=True)
                self.native_exits += 1
                self.hard_sl = None
                self.tp2_price = None
                return
            return

        # Flat: attempt new long entry
        self.entry_attempts += 1
        ctx.buy_market(SYMBOL, Decimal("100"), reduce_only=False)
        if ctx.position(SYMBOL) is not None:
            self.hard_sl = Decimal("45.00")
            self.tp2_price = Decimal("55.00")


def test_draining_preserves_native_tpsl_and_blocks_new_entries() -> None:
    """When switched OFF while in position:
    1. Position is NOT force-closed; native hard_sl & tp2_price remain intact.
    2. Position closes naturally when native TP is hit.
    3. Once flat while OFF, new entry attempts are strictly blocked.
    """
    ledger = UnifiedMarginLedger(initial_cash=10_000.0, taker_fee_rate=0.0)
    inst, cfg = _build_inst_and_cfg(initial_cash=10_000.0, continuous_perp=True, cost_multiplier=1.0)
    sub_broker = _VirtualSubBroker(ledger, inst, cfg)
    ctx = _VirtualStrategyContext(
        "DMRR", ledger, sub_broker, continuous_perp=True, spread_bp=0.0, taker_slippage_bp=0.0
    )
    strat = _DummyManagedStrategy()

    # Bar 1: ACTIVE -> opens long 100 @ 50.0 with native SL=45, TP=55
    b1 = _bar(1_800_000, 50.0, 50.5, 49.5, 50.0)
    ledger.set_lifecycle("DMRR", StrategyLifecycle.ACTIVE)
    ctx.update_clock(b1, allocated_equity=10_000.0, allow_new_entries=True)
    strat.on_bar(ctx, b1)
    assert ledger.get_position("DMRR").qty == 100.0
    assert strat.hard_sl == Decimal("45.00")
    assert strat.tp2_price == Decimal("55.00")

    # Bar 2: Router switches DMRR OFF -> DRAINING (allow_new_entries=False)
    # Price is 51.0 (neither SL nor TP hit): position MUST stay open & native SL/TP unchanged!
    b2 = _bar(3_600_000, 50.0, 51.5, 49.8, 51.0)
    ledger.set_lifecycle("DMRR", StrategyLifecycle.DRAINING)
    ctx.update_clock(b2, allocated_equity=0.0, allow_new_entries=False)
    strat.on_bar(ctx, b2)
    assert ledger.get_position("DMRR").qty == 100.0
    assert strat.hard_sl == Decimal("45.00")
    assert strat.tp2_price == Decimal("55.00")
    assert strat.native_exits == 0

    # Bar 3: Still DRAINING, price hits native TP=55.0 -> reduce_only close MUST succeed!
    b3 = _bar(5_400_000, 51.0, 55.5, 51.0, 55.0)
    ctx.update_clock(b3, allocated_equity=0.0, allow_new_entries=False)
    strat.on_bar(ctx, b3)
    assert not ledger.get_position("DMRR").is_open
    assert strat.native_exits == 1
    assert ledger.cash > 10_000.0

    # Bar 4: Now flat & OFF -> new entry attempt MUST be blocked!
    b4 = _bar(7_200_000, 55.0, 56.0, 54.5, 55.5)
    ledger.set_lifecycle("DMRR", StrategyLifecycle.OFF)
    ctx.update_clock(b4, allocated_equity=0.0, allow_new_entries=False)
    strat.on_bar(ctx, b4)
    assert not ledger.get_position("DMRR").is_open
    assert ctx.blocked_new_entries == 1
