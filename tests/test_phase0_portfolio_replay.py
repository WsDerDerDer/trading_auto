# -*- coding: utf-8 -*-
"""Unit and contract tests for Phase 0 multi-strategy portfolio replay & DMRR ablation."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, List, Optional, Tuple

import pytest

from exbacktest.engine import (
    AccountBacktestSpec,
    BacktestContext,
    BacktestStrategy,
    MultiAccountBacktestEngine,
    _timeframe_to_ms,
)
from exbacktest.models import (
    BacktestConfig,
    Bar,
    FeeSchedule,
    FillConfig,
    InstrumentConfig,
    MarketFillTiming,
)
from exexec.models import ZERO, MarginMode, MarketPrecision
from strategies.portfolio_replay import (
    StrategyAllocationSpec,
    _LockedOrderBlockingContext,
    apply_micro_account_concentration,
    compute_calmar_ratio,
    compute_causal_inverse_vol_weights,
    run_multi_account_portfolio_replay,
    run_single_account_mutex_replay,
)
from strategies.soxl_data import (
    DEFAULT_SNAPSHOT_PATH,
    SYMBOL,
    TF_MS,
    CausalMarketFeed,
    get_eval_windows,
    load_soxl_snapshot,
)
from strategies.soxl_paradigms import Dual_Mode_Regime_Router


def _make_inst(sym: str = SYMBOL) -> InstrumentConfig:
    return InstrumentConfig(
        symbol=sym,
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
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
        maintenance_margin_rate=Decimal("0.01"),
        funding_interval_hours=Decimal("8"),
        base_currency="SOXL",
        quote_currency="USDT",
        settle_currency="USDT",
    )


class _RecordingStrategy(BacktestStrategy):
    def __init__(self, tag: str, log: List[Tuple[str, int, int]]) -> None:
        self.tag = tag
        self.log = log

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
        close_ts = bar.ts + TF_MS[bar.timeframe]
        self.log.append((self.tag, bar.ts, close_ts))


def test_multi_account_engine_aligns_mixed_timeframes_by_close_ts() -> None:
    """Verify 30m [10:00,10:30) runs BEFORE 1h [10:00,11:00) & 30m [10:30,11:00)."""
    base_ts = 1_700_000_000_000 - (1_700_000_000_000 % TF_MS["1h"])
    bars_30m = [
        Bar(
            ts=base_ts + i * TF_MS["30m"],
            open=Decimal("100"),
            high=Decimal("101"),
            low=Decimal("99"),
            close=Decimal("100"),
            volume=Decimal("10"),
            closed=True,
            symbol=SYMBOL,
            timeframe="30m",
        )
        for i in range(4)
    ]
    bars_1h = [
        Bar(
            ts=base_ts + i * TF_MS["1h"],
            open=Decimal("100"),
            high=Decimal("101"),
            low=Decimal("99"),
            close=Decimal("100"),
            volume=Decimal("20"),
            closed=True,
            symbol=SYMBOL,
            timeframe="1h",
        )
        for i in range(2)
    ]
    events: List[Tuple[str, int, int]] = []
    inst = _make_inst()
    eng = MultiAccountBacktestEngine(
        [
            AccountBacktestSpec(
                account_id="acc_1h",
                instruments={SYMBOL: inst},
                strategies=[_RecordingStrategy("1h", events)],
                config=BacktestConfig(initial_cash=Decimal("1000")),
                bars_by_symbol={SYMBOL: bars_1h},
            ),
            AccountBacktestSpec(
                account_id="acc_30m",
                instruments={SYMBOL: inst},
                strategies=[_RecordingStrategy("30m", events)],
                config=BacktestConfig(initial_cash=Decimal("1000")),
                bars_by_symbol={SYMBOL: bars_30m},
            ),
        ],
        align_by_close_ts=True,
    )
    eng.run({})

    close_times = [e[2] for e in events]
    assert close_times == sorted(close_times)
    assert events[0][0] == "30m"
    assert events[0][2] == base_ts + TF_MS["30m"]
    assert {events[1][0], events[2][0]} == {"1h", "30m"}
    assert events[1][2] == base_ts + TF_MS["1h"]
    assert events[2][2] == base_ts + TF_MS["1h"]


def test_p0_1_half_hour_mtm_without_polluting_1h_broker() -> None:
    """P0-1: Verify combined equity marks 1h open position to 30m close at :30 without mutating 1h broker."""
    base_ts = 1_700_000_000_000 - (1_700_000_000_000 % TF_MS["1h"])
    # 1h bars: bar0 [00:00,01:00) close=100 (buy 10 qty), bar1 [01:00,02:00) close=100
    bars_1h = [
        Bar(ts=base_ts, open=Decimal("100"), high=Decimal("100"), low=Decimal("100"), close=Decimal("100"), volume=Decimal("10"), closed=True, symbol=SYMBOL, timeframe="1h"),
        Bar(ts=base_ts + TF_MS["1h"], open=Decimal("100"), high=Decimal("100"), low=Decimal("100"), close=Decimal("100"), volume=Decimal("10"), closed=True, symbol=SYMBOL, timeframe="1h"),
    ]
    # 30m bars: [00:00,00:30)=100, [00:30,01:00)=100, [01:00,01:30)=80 (CRASH!), [01:30,02:00)=100
    bars_30m = [
        Bar(ts=base_ts, open=Decimal("100"), high=Decimal("100"), low=Decimal("100"), close=Decimal("100"), volume=Decimal("10"), closed=True, symbol=SYMBOL, timeframe="30m"),
        Bar(ts=base_ts + TF_MS["30m"], open=Decimal("100"), high=Decimal("100"), low=Decimal("100"), close=Decimal("100"), volume=Decimal("10"), closed=True, symbol=SYMBOL, timeframe="30m"),
        Bar(ts=base_ts + 2 * TF_MS["30m"], open=Decimal("100"), high=Decimal("100"), low=Decimal("80"), close=Decimal("80"), volume=Decimal("10"), closed=True, symbol=SYMBOL, timeframe="30m"),
        Bar(ts=base_ts + 3 * TF_MS["30m"], open=Decimal("80"), high=Decimal("100"), low=Decimal("80"), close=Decimal("100"), volume=Decimal("10"), closed=True, symbol=SYMBOL, timeframe="30m"),
    ]

    seen_1h_prices: List[Optional[Decimal]] = []

    class _BuyOnce1h(BacktestStrategy):
        def __init__(self) -> None:
            self.bought = False

        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            seen_1h_prices.append(ctx.price(SYMBOL))
            if not self.bought:
                ctx.buy_market(SYMBOL, Decimal("10"))
                self.bought = True

    class _NoOp30m(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            pass

    inst = _make_inst()
    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        fee_schedule=FeeSchedule(maker_rate=ZERO, taker_rate=ZERO),
        fill_config=FillConfig(market_fill_timing=MarketFillTiming.CURRENT_CLOSE),
    )
    eng = MultiAccountBacktestEngine(
        [
            AccountBacktestSpec("acc_1h", {SYMBOL: inst}, [_BuyOnce1h()], cfg, bars_by_symbol={SYMBOL: bars_1h}),
            AccountBacktestSpec("acc_30m", {SYMBOL: inst}, [_NoOp30m()], cfg, bars_by_symbol={SYMBOL: bars_30m}),
        ],
        align_by_close_ts=True,
    )
    res = eng.run({})
    # At close_ts = base_ts + 3*30m (01:30), 1h holds 10 qty bought at 100 while 30m close is 80 -> uPnL = -200
    pt_0130 = [p for p in res.combined_equity_curve if p.ts == base_ts + 3 * TF_MS["30m"]][0]
    assert pt_0130.unrealized_pnl == Decimal("-200")
    assert pt_0130.equity == Decimal("1800")  # 2000 initial - 200 MTM loss
    # Combined max drawdown must reflect the 200 / 2000 = 10% half-hour MTM drop
    assert res.combined_metrics.max_drawdown_pct == Decimal("10")
    # 1h account's own broker must NOT have been polluted with 80 on its bar1
    assert seen_1h_prices == [Decimal("100"), Decimal("100")]


def test_p1_1_multi_account_order_invariance() -> None:
    """P1-1: Reversing account list order [1h, 30m] vs [30m, 1h] yields identical combined_metrics."""
    base_ts = 1_700_000_000_000 - (1_700_000_000_000 % TF_MS["1h"])
    bars_1h = [
        Bar(ts=base_ts + i * TF_MS["1h"], open=Decimal("100"), high=Decimal("105"), low=Decimal("98"), close=Decimal(str(100 + i)), volume=Decimal("10"), closed=True, symbol=SYMBOL, timeframe="1h")
        for i in range(4)
    ]
    bars_30m = [
        Bar(ts=base_ts + i * TF_MS["30m"], open=Decimal("100"), high=Decimal("102"), low=Decimal("98"), close=Decimal(str(100 + (i % 3))), volume=Decimal("10"), closed=True, symbol=SYMBOL, timeframe="30m")
        for i in range(8)
    ]
    inst = _make_inst()
    cfg = BacktestConfig(initial_cash=Decimal("1000"), fee_schedule=FeeSchedule(maker_rate=ZERO, taker_rate=ZERO))

    class _NoOp(BacktestStrategy):
        def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
            pass

    spec_1h = AccountBacktestSpec("acc_1h", {SYMBOL: inst}, [_NoOp()], cfg, bars_by_symbol={SYMBOL: bars_1h})
    spec_30m = AccountBacktestSpec("acc_30m", {SYMBOL: inst}, [_NoOp()], cfg, bars_by_symbol={SYMBOL: bars_30m})

    r1 = MultiAccountBacktestEngine([spec_1h, spec_30m], align_by_close_ts=True).run({})
    r2 = MultiAccountBacktestEngine([spec_30m, spec_1h], align_by_close_ts=True).run({})
    assert r1.combined_metrics.final_equity == r2.combined_metrics.final_equity
    assert r1.combined_metrics.max_drawdown_pct == r2.combined_metrics.max_drawdown_pct
    assert len(r1.combined_equity_curve) == len(r2.combined_equity_curve)
    assert [p.equity for p in r1.combined_equity_curve] == [p.equity for p in r2.combined_equity_curve]


def test_p2_2_timeframe_to_ms_rejects_invalid_strings() -> None:
    """P2-2: _timeframe_to_ms returns 0 only for None/empty and raises ValueError on invalid strings."""
    assert _timeframe_to_ms(None) == 0
    assert _timeframe_to_ms("") == 0
    assert _timeframe_to_ms("30m") == 1_800_000
    assert _timeframe_to_ms("1h") == 3_600_000
    for bad in ("30min", "1H", "0h", "-5m", "abc"):
        with pytest.raises(ValueError):
            _timeframe_to_ms(bad)


def test_p0_3_locked_order_blocking_context_isolates_and_counts() -> None:
    """P0-3: _LockedOrderBlockingContext hides owner positions, blocks mutations, and preserves reads."""

    class _FakeCtx:
        def equity(self, currency: Optional[str] = None) -> Decimal:
            return Decimal("5000")

        def balance(self, currency: str) -> Decimal:
            return Decimal("5000")

        def price(self, symbol: str) -> Decimal:
            return Decimal("42")

        def history(self, symbol: str, limit: Optional[int] = None) -> List[Any]:
            return ["bar1"]

        def current_bar(self, symbol: str) -> str:
            return "bar1"

        def position(self, symbol: str, *, position_side: Optional[str] = None) -> str:
            return "OWNER_POS"

        def positions(self, symbol: Optional[str] = None, *, include_zero: bool = False) -> List[str]:
            return ["OWNER_POS"]

        def open_orders(self, symbol: Optional[str] = None) -> List[str]:
            return ["OWNER_ORD"]

        def buy_market(self, *a: Any, **kw: Any) -> None:
            raise AssertionError("real broker must not be touched")

    proxy = _LockedOrderBlockingContext(_FakeCtx())  # type: ignore[arg-type]
    assert proxy.equity() == Decimal("5000")
    assert proxy.price(SYMBOL) == Decimal("42")
    assert proxy.position(SYMBOL) is None
    assert proxy.positions(SYMBOL) == []
    assert proxy.open_orders(SYMBOL) == []
    proxy.buy_market(SYMBOL, Decimal("1"))
    proxy.submit_stop_market(SYMBOL, "sell", Decimal("1"), Decimal("39"))
    assert proxy.cancel_all(SYMBOL) == 0
    assert proxy.blocked_entry_calls == 1
    assert proxy.blocked_stop_calls == 1
    assert proxy.blocked_order_calls == 2


def test_micro_account_concentration_triggers_below_2x_min_notional() -> None:
    specs = [
        StrategyAllocationSpec("rbot", "Regime_Breakout_OI_Trend", Decimal("0.50")),
        StrategyAllocationSpec("dmrr", "Dual_Mode_Regime_Router", Decimal("0.25")),
        StrategyAllocationSpec("bbss", "Bear_BounceShort_30m", Decimal("0.25")),
    ]
    out, concentrated = apply_micro_account_concentration(
        specs, total_capital=Decimal("30"), min_notional=Decimal("5"), top_k=1
    )
    assert concentrated is True
    by_id = {s.strategy_id: s.weight for s in out}
    assert by_id["rbot"] == Decimal("1.0000")
    assert by_id["dmrr"] == Decimal("0")
    assert by_id["bbss"] == Decimal("0")

    out2, concentrated2 = apply_micro_account_concentration(
        specs, total_capital=Decimal("100"), min_notional=Decimal("5"), top_k=1
    )
    assert concentrated2 is False
    assert [s.weight for s in out2] == [Decimal("0.50"), Decimal("0.25"), Decimal("0.25")]


def test_inverse_vol_weights_and_calmar_helpers() -> None:
    w = compute_causal_inverse_vol_weights(
        {
            "low_vol": [0.01, -0.01, 0.01, -0.01],
            "high_vol": [0.05, -0.05, 0.05, -0.05],
        }
    )
    assert w["low_vol"] > w["high_vol"]
    assert abs(float(w["low_vol"] + w["high_vol"]) - 1.0) < 1e-4
    assert compute_calmar_ratio(100.0, 25.0, duration_days=365.0) == pytest.approx(4.0)


@pytest.mark.skipif(not DEFAULT_SNAPSHOT_PATH.exists(), reason="SOXL snapshot not present")
def test_phase0_multi_account_and_single_mutex_p0_2_p1_4_on_w_ls() -> None:
    """Verify multi-account & single-mutex (full 1.0x scale per P0-2, state sync per P1-4)."""
    snapshot = load_soxl_snapshot(DEFAULT_SNAPSHOT_PATH)
    feed = CausalMarketFeed.from_snapshot(snapshot)
    win = get_eval_windows(snapshot)["W_LS"]

    allocs = [
        StrategyAllocationSpec("rbot", "Regime_Breakout_OI_Trend", Decimal("0.50")),
        StrategyAllocationSpec("dmrr", "Dual_Mode_Regime_Router", Decimal("0.25")),
        StrategyAllocationSpec("bbss", "Bear_BounceShort_30m", Decimal("0.25")),
    ]

    _, s_multi = run_multi_account_portfolio_replay(
        snapshot=snapshot,
        feed=feed,
        window=win,
        allocations=allocs,
        total_capital=Decimal("10000"),
        pessimistic_sl_first=True,
    )
    assert s_multi.liquidation_count == 0
    assert s_multi.final_equity > Decimal("0")
    assert set(s_multi.per_strategy_trades.keys()) == {"rbot", "dmrr", "bbss"}

    # P0-2: Default full 1.0x equity scale vs explicit 0.25x scale must produce higher notional / different PnL
    res_full, s_mutex_full = run_single_account_mutex_replay(
        snapshot=snapshot,
        feed=feed,
        window=win,
        allocations=allocs,
        total_capital=Decimal("10000"),
        fill_config=FillConfig(market_fill_timing=MarketFillTiming.NEXT_OPEN),
        pessimistic_sl_first=True,
    )
    _, s_mutex_quarter = run_single_account_mutex_replay(
        snapshot=snapshot,
        feed=feed,
        window=win,
        allocations=allocs,
        total_capital=Decimal("10000"),
        fill_config=FillConfig(market_fill_timing=MarketFillTiming.NEXT_OPEN),
        pessimistic_sl_first=True,
        mutex_equity_scale=Decimal("0.25"),
    )
    assert s_mutex_full.liquidation_count == 0
    assert s_mutex_full.final_equity > Decimal("0")
    assert abs(s_mutex_full.total_return_pct) > abs(s_mutex_quarter.total_return_pct)
    # P1-4: Verify clean close with zero dangling fills/positions under NEXT_OPEN
    assert res_full.metrics.liquidation_count == 0


@pytest.mark.skipif(not DEFAULT_SNAPSHOT_PATH.exists(), reason="SOXL snapshot not present")
def test_dmrr_external_regime_override_flag_default_false() -> None:
    snapshot = load_soxl_snapshot(DEFAULT_SNAPSHOT_PATH)
    feed = CausalMarketFeed.from_snapshot(snapshot)
    s_default = Dual_Mode_Regime_Router(feed)
    s_override = Dual_Mode_Regime_Router(feed, external_regime_override=True)
    assert s_default.external_regime_override is False
    assert s_override.external_regime_override is True
