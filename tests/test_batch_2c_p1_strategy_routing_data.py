"""Targeted unit tests for Phase 1 Batch 2C (P1-07, P1-08, P1-09)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import sqlite3
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pytest

from exbot.strategy_scanner import (
    StrategyScanner,
    StrategyScannerConfig,
    bars_from_ohlcv_rows,
)
from exbot.virtual_ledger import PersistentVirtualLedger, VirtualStrategyPosition
from exdata.exchanges import _parse_binance_kline
from exexec.models import MarketPrecision
from routing.btc_causal_router import BTCCausalRegimeRouter
from routing.dynamic_leverage import DynamicLeverageController, DynamicLeverageConfig
from routing.eth_causal_router import ETHCausalRegimeRouter
from routing.portfolio_allocator import (
    PortfolioRiskAllocator,
    PortfolioRiskAllocatorConfig,
    generate_seed_sleeve_returns_file,
)
from routing.soxl_directional_router import DailyBar, SOXLDirectionalRegimeRouter
from routing.weight_allocator import WeightAllocator, WeightMode
from strategies.btc_perp_strategies import (
    BTCFlowDPerpCarryStrategy,
    BTCTrendABreakoutStrategy,
)
from strategies.eth_perp_strategies import (
    ETH_STRATEGY_REGISTRY,
    ETHTrackCCrashShortStrategy,
    TrackDEthOfiFundStrategy,
)
from strategies.market_collector import (
    SOXLArchiveStore,
    SOXLDataCollector,
    CollectorAssetSpec,
)
from strategies.soxl_bear_short_c1 import BBSS_C1_4hEMA50_Gate
from strategies.soxl_bull_orb import BMOM_B2_Session_ORB_1h
from strategies.soxl_data import Bar, CausalMarketFeed, TF_MS
from strategies.soxl_paradigms import Regime_Breakout_OI_Trend


def _utc_ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _make_bars(
    closes: Sequence[float],
    *,
    tf: str = "4h",
    start_ts: int,
    tbv_ratios: Optional[Sequence[Optional[float]]] = None,
    quote_vol_mult: Optional[float] = None,
    tbqv_ratios: Optional[Sequence[Optional[float]]] = None,
    spread_pct: float = 0.01,
) -> List[Bar]:
    step = TF_MS[tf]
    out: List[Bar] = []
    for i, c in enumerate(closes):
        vol = 1000.0
        tbv_r = 0.55 if tbv_ratios is None else tbv_ratios[i]
        tbv = Decimal(f"{vol * tbv_r:.6f}") if tbv_r is not None else None
        qv = Decimal(f"{vol * c * quote_vol_mult:.6f}") if quote_vol_mult is not None else None
        tbqv = None
        if tbqv_ratios is not None and tbqv_ratios[i] is not None and qv is not None:
            tbqv = Decimal(f"{float(qv) * tbqv_ratios[i]:.6f}")
        b = Bar(
            ts=start_ts + i * step,
            open=Decimal(f"{c * (1.0 - spread_pct * 0.2):.4f}"),
            high=Decimal(f"{c * (1.0 + spread_pct):.4f}"),
            low=Decimal(f"{c * (1.0 - spread_pct):.4f}"),
            close=Decimal(f"{c:.4f}"),
            volume=Decimal(f"{vol:.4f}"),
            taker_buy_volume=tbv,
            quote_volume=qv,
            closed=True,
        )
        if tbqv is not None:
            object.__setattr__(b, "taker_buy_quote_volume", tbqv)
        out.append(b)
    return out


def _make_funding(count: int, *, end_ts: int, rate: float = -0.0001) -> List[Dict[str, Any]]:
    step = 8 * 3_600_000
    start = end_ts - (count - 1) * step
    return [{"ts": start + i * step, "funding_rate": rate} for i in range(count)]


def _make_daily_bars(closes: Sequence[float], *, start_date: date = date(2025, 1, 1), spread_pct: float = 0.02) -> List[DailyBar]:
    return [
        DailyBar(
            bar_date=start_date + timedelta(days=i),
            open=c * (1.0 - spread_pct * 0.2),
            high=c * (1.0 + spread_pct),
            low=c * (1.0 - spread_pct),
            close=c,
            volume=1000.0,
        )
        for i, c in enumerate(closes)
    ]


# =============================================================================
# P1-07: Strategy Position Management & TBV Poison-Pill Hardening
# =============================================================================


class TestP107StrategyPositionAndTBV:
    def test_btc_flow_d_single_historical_missing_tbv_skipped_neutrally_while_recent3_fails_closed(self) -> None:
        start = _utc_ms(2025, 1, 1)
        n = 110
        closes = [60000.0 + i * 15.0 for i in range(n)]

        # Case 1: 1 historical missing bar (index -20, outside last 3, 1/84 = 1.19% <= 2%) -> NOT degraded
        ratios_hist_1 = [0.60] * n
        ratios_hist_1[-20] = None
        bars_hist_1 = _make_bars(closes, tf="4h", start_ts=start, tbv_ratios=ratios_hist_1)
        fr = _make_funding(30, end_ts=bars_hist_1[-1].ts, rate=-0.0001)
        feed1 = CausalMarketFeed(bars_by_tf={"4h": bars_hist_1}, enable_derivatives=False, enable_funding=True, funding_rows=fr)
        strat1 = BTCFlowDPerpCarryStrategy(feed1, symbol="BTC/USDT:USDT")
        st1 = strat1._compute_state(feed1.snapshot_for_bar(bars_hist_1[-1], "4h"))
        assert st1 is not None and "score" in st1
        assert not st1.get("data_degraded", False)

        # Case 2: Missing TBV in last 3 bars (index -2) -> real-time Fail-Closed
        ratios_recent = [0.60] * n
        ratios_recent[-2] = None
        bars_recent = _make_bars(closes, tf="4h", start_ts=start, tbv_ratios=ratios_recent)
        feed2 = CausalMarketFeed(bars_by_tf={"4h": bars_recent}, enable_derivatives=False, enable_funding=True, funding_rows=fr)
        strat2 = BTCFlowDPerpCarryStrategy(feed2, symbol="BTC/USDT:USDT")
        st2 = strat2._compute_state(feed2.snapshot_for_bar(bars_recent[-1], "4h"))
        assert st2 is None or st2.get("data_degraded") is True

        # Case 3: Too many historical missing bars (3/84 = 3.57% > 2%) -> Fail-Closed
        ratios_many = [0.60] * n
        ratios_many[-10] = None
        ratios_many[-20] = None
        ratios_many[-30] = None
        bars_many = _make_bars(closes, tf="4h", start_ts=start, tbv_ratios=ratios_many)
        feed3 = CausalMarketFeed(bars_by_tf={"4h": bars_many}, enable_derivatives=False, enable_funding=True, funding_rows=fr)
        strat3 = BTCFlowDPerpCarryStrategy(feed3, symbol="BTC/USDT:USDT")
        st3 = strat3._compute_state(feed3.snapshot_for_bar(bars_many[-1], "4h"))
        assert st3 is None or st3.get("data_degraded") is True

    def test_eth_track_d_leverage_cap_delta_qv_basis_and_degraded_ohlcv_trailing(self) -> None:
        start = _utc_ms(2025, 1, 1)
        n = 210
        closes = [2500.0 + i * 8.0 for i in range(n)]

        # 1. Leverage cap locked to min(1.80, passed_max_leverage)
        bars_ok = _make_bars(closes, tf="4h", start_ts=start, tbv_ratios=[0.60] * n)
        fr = _make_funding(80, end_ts=bars_ok[-1].ts, rate=-0.0001)
        feed_ok = CausalMarketFeed(bars_by_tf={"4h": bars_ok}, enable_derivatives=False, enable_funding=True, funding_rows=fr)
        strat_capped = TrackDEthOfiFundStrategy(feed_ok, symbol="ETH/USDT:USDT", max_leverage=2.50)
        assert strat_capped.max_leverage == pytest.approx(1.80)
        strat_lower = TrackDEthOfiFundStrategy(feed_ok, symbol="ETH/USDT:USDT", max_leverage=1.25)
        assert strat_lower.max_leverage == pytest.approx(1.25)

        # 2. Single historical missing TBV (1/138 < 2%, outside last 3) skipped neutrally
        ratios_1miss = [0.60] * n
        ratios_1miss[-30] = None
        bars_1miss = _make_bars(closes, tf="4h", start_ts=start, tbv_ratios=ratios_1miss)
        feed_1miss = CausalMarketFeed(bars_by_tf={"4h": bars_1miss}, enable_derivatives=False, enable_funding=True, funding_rows=fr)
        st_1miss = TrackDEthOfiFundStrategy(feed_1miss, symbol="ETH/USDT:USDT")._compute_state(
            feed_1miss.snapshot_for_bar(bars_1miss[-1], "4h")
        )
        assert st_1miss is not None and not st_1miss.get("data_degraded", False)

        # 3. Unified delta_qv price basis: native quote_volume + taker_buy_quote_volume matches consistent fallback
        bars_native = _make_bars(
            closes, tf="4h", start_ts=start,
            tbv_ratios=[0.60] * n, quote_vol_mult=1.05, tbqv_ratios=[0.60] * n,
        )
        feed_native = CausalMarketFeed(bars_by_tf={"4h": bars_native}, enable_derivatives=False, enable_funding=True, funding_rows=fr)
        st_native = TrackDEthOfiFundStrategy(feed_native, symbol="ETH/USDT:USDT")._compute_state(
            feed_native.snapshot_for_bar(bars_native[-1], "4h")
        )
        st_fallback = strat_capped._compute_state(feed_ok.snapshot_for_bar(bars_ok[-1], "4h"))
        # Both have uniform 60% buy ratio -> normalized OFI must match (0.20) without price-basis distortion
        assert st_native["z_ofi"] == pytest.approx(st_fallback["z_ofi"], abs=1e-4)

        # 4. During data_degraded (last bar missing TBV), evaluate_open_position still advances OHLCV 4.2x ATR trailing SL
        ratios_deg = [0.60] * n
        ratios_deg[-1] = None
        bars_deg = _make_bars(closes, tf="4h", start_ts=start, tbv_ratios=ratios_deg, spread_pct=0.015)
        feed_deg = CausalMarketFeed(bars_by_tf={"4h": bars_deg}, enable_derivatives=False, enable_funding=True, funding_rows=fr)
        strat_deg = TrackDEthOfiFundStrategy(feed_deg, symbol="ETH/USDT:USDT")
        snap_deg = feed_deg.snapshot_for_bar(bars_deg[-1], "4h")
        pos = SimpleNamespace(
            side="long",
            qty=Decimal("1.0"),
            entry_price=Decimal("2600"),
            hard_sl=Decimal("2400"),
            opened_ts_ms=bars_deg[-25].ts,
            peak_favorable_price=Decimal("3900"),
        )
        act = strat_deg.evaluate_open_position(SimpleNamespace(equity=lambda: Decimal("10000")), bars_deg[-1], snap_deg, pos)
        assert act.action == "UPDATE_SL"
        assert act.reason == "TRAIL_UPDATE_DEGRADED"
        assert act.meta.get("data_degraded") is True
        assert act.new_stop_loss is not None and act.new_stop_loss > Decimal("2400")

    def test_eth_track_c_trailing_atr_mult_unified_none(self) -> None:
        assert ETHTrackCCrashShortStrategy.trailing_atr_mult is None
        assert ETH_STRATEGY_REGISTRY["ETH_Crash_Cascade_Short"]["trailing_atr_mult"] is None
        bars = _make_bars([3000.0] * 10, tf="4h", start_ts=_utc_ms(2025, 1, 1))
        feed = CausalMarketFeed(bars_by_tf={"4h": bars}, enable_derivatives=False)
        inst = ETHTrackCCrashShortStrategy(feed, symbol="ETH/USDT:USDT")
        assert inst.trailing_atr_mult is None

    def test_btc_trend_a_excursion_uses_1d_limit_120_and_persisted_peak(self) -> None:
        start_1d = _utc_ms(2024, 10, 1)
        # 120 daily bars with a peak of 96000 at bar -80 (well beyond 40-day 4h window), currently at 97500
        closes_1d = [70000.0 + i * 300.0 for i in range(40)] + [96000.0] + [97500.0] * 79
        bars_1d = _make_bars(closes_1d, tf="1d", start_ts=start_1d, spread_pct=0.01)
        end_ts = bars_1d[-1].ts
        bars_4h = _make_bars([97500.0] * 100, tf="4h", start_ts=end_ts - 99 * TF_MS["4h"], spread_pct=0.01)
        feed = CausalMarketFeed(bars_by_tf={"4h": bars_4h, "1d": bars_1d}, enable_derivatives=False)
        strat = BTCTrendABreakoutStrategy(feed, symbol="BTC/USDT:USDT")
        snap = feed.snapshot_for_bar(bars_4h[-1], "4h")

        # Opened 90 days ago; persisted peak_favorable_price is 99000 (even higher than 1d high)
        pos = SimpleNamespace(
            side="long",
            qty=Decimal("0.1"),
            entry_price=Decimal("72000"),
            hard_sl=Decimal("70000"),
            opened_ts_ms=bars_1d[-90].ts,
            peak_favorable_price=Decimal("99000"),
        )
        act = strat.evaluate_open_position(SimpleNamespace(equity=lambda: Decimal("10000")), bars_4h[-1], snap, pos)
        assert act.action == "UPDATE_SL"
        assert act.meta.get("peak_favorable_price") is not None
        assert Decimal(str(act.meta["peak_favorable_price"])) >= Decimal("99000")
        assert act.new_stop_loss is not None and act.new_stop_loss > Decimal("80000")

    def test_rbot_stateless_evaluate_open_position_reverse_and_trailing(self) -> None:
        start_4h = _utc_ms(2025, 1, 2, 16)
        # Clean 4h & 1h downtrend breaking below 8-bar channel low during active session (16:00 UTC)
        closes_4h = [60.0] * 35 + [60.0 - i * 0.5 for i in range(40)] + [36.0]
        bars_4h = _make_bars(closes_4h, tf="4h", start_ts=start_4h, spread_pct=0.01)
        end_ts = bars_4h[-1].ts
        closes_1h = [48.0 - i * 0.12 for i in range(79)] + [36.0]
        bars_1h = _make_bars(closes_1h, tf="1h", start_ts=end_ts - 79 * TF_MS["1h"], spread_pct=0.01)
        # Volume surge on breakout bar
        b_last = bars_1h[-1]
        bars_1h[-1] = Bar(
            ts=b_last.ts, open=b_last.open, high=b_last.high, low=b_last.low,
            close=b_last.close, volume=Decimal("5000"), closed=True,
        )
        feed = CausalMarketFeed(bars_by_tf={"1h": bars_1h, "4h": bars_4h}, enable_derivatives=False)
        strat = Regime_Breakout_OI_Trend(feed, symbol="SOXL/USDT:USDT")
        snap = feed.snapshot_for_bar(bars_1h[-1], "1h")

        pos_long = SimpleNamespace(
            side="long",
            qty=Decimal("10"),
            entry_price=Decimal("50.0"),
            hard_sl=Decimal("25.0"),
            opened_ts_ms=bars_1h[-20].ts,
        )
        mock_prec = MarketPrecision(price_tick=Decimal("0.01"), amount_step=Decimal("0.1"), min_amount=Decimal("0.1"), min_notional=Decimal("5"))
        mock_ctx = SimpleNamespace(
            equity=lambda: Decimal("10000"),
            broker=SimpleNamespace(_inst=lambda _sym: SimpleNamespace(precision=mock_prec)),
        )
        from strategies.soxl_common import Side
        strat._eval_breakout = lambda _ctx, _bar, _snap: SimpleNamespace(side=Side.SELL, hard_sl=Decimal("40.0"))
        act_rev = strat.evaluate_open_position(mock_ctx, bars_1h[-1], snap, pos_long)
        assert act_rev.action == "REVERSE"
        assert act_rev.reason == "opposite_breakout"
        assert act_rev.reverse_plan is not None

        # Uptrend without opposite breakout -> ATR trailing UPDATE_SL
        closes_4h_up = [40.0 + i * 0.25 for i in range(76)]
        bars_4h_up = _make_bars(closes_4h_up, tf="4h", start_ts=start_4h, spread_pct=0.01)
        end_up = bars_4h_up[-1].ts
        bars_1h_up = _make_bars([55.0 + i * 0.1 for i in range(80)], tf="1h", start_ts=end_up - 79 * TF_MS["1h"], spread_pct=0.01)
        feed_up = CausalMarketFeed(bars_by_tf={"1h": bars_1h_up, "4h": bars_4h_up}, enable_derivatives=False)
        strat_up = Regime_Breakout_OI_Trend(feed_up, symbol="SOXL/USDT:USDT")
        snap_up = feed_up.snapshot_for_bar(bars_1h_up[-1], "1h")
        pos_up = SimpleNamespace(
            side="long",
            qty=Decimal("10"),
            entry_price=Decimal("52.0"),
            hard_sl=Decimal("45.0"),
            opened_ts_ms=bars_1h_up[-20].ts,
            peak_favorable_price=Decimal("64.0"),
        )
        act_trail = strat_up.evaluate_open_position(mock_ctx, bars_1h_up[-1], snap_up, pos_up)
        assert act_trail.action == "UPDATE_SL"
        assert act_trail.new_stop_loss is not None and act_trail.new_stop_loss > Decimal("45.0")

    def test_bbss_c1_stateless_evaluate_open_position_bull_flip_and_max_hold(self) -> None:
        start_4h = _utc_ms(2025, 1, 1)
        # 4h closes strongly above EMA50 -> structural bull flip exit for short
        closes_4h_bull = [30.0] * 55 + [42.0] * 10
        bars_4h = _make_bars(closes_4h_bull, tf="4h", start_ts=start_4h, spread_pct=0.01)
        end_ts = bars_4h[-1].ts
        bars_1h = _make_bars([42.0] * 60, tf="1h", start_ts=end_ts - 59 * TF_MS["1h"], spread_pct=0.01)
        feed = CausalMarketFeed(bars_by_tf={"1h": bars_1h, "4h": bars_4h}, enable_derivatives=False)
        strat = BBSS_C1_4hEMA50_Gate(feed, symbol="SOXL/USDT:USDT", max_hold_bars=96)
        snap = feed.snapshot_for_bar(bars_1h[-1], "1h")
        pos_short = SimpleNamespace(
            side="short",
            qty=Decimal("-10"),
            entry_price=Decimal("40.0"),
            hard_sl=Decimal("46.0"),
            opened_ts_ms=bars_1h[-10].ts,
        )
        act_bull = strat.evaluate_open_position(SimpleNamespace(equity=lambda: Decimal("10000")), bars_1h[-1], snap, pos_short)
        assert act_bull.action == "EXIT"
        assert act_bull.reason == "bbss_4h_ema50_bull_flip"

        # 4h still bearish, but held >= max_hold_bars (96h) -> time stop EXIT
        closes_4h_bear = [45.0] * 55 + [30.0] * 10
        bars_4h_b = _make_bars(closes_4h_bear, tf="4h", start_ts=start_4h, spread_pct=0.01)
        end_b = bars_4h_b[-1].ts
        bars_1h_b = _make_bars([30.0] * 60, tf="1h", start_ts=end_b - 59 * TF_MS["1h"], spread_pct=0.01)
        feed_b = CausalMarketFeed(bars_by_tf={"1h": bars_1h_b, "4h": bars_4h_b}, enable_derivatives=False)
        strat_b = BBSS_C1_4hEMA50_Gate(feed_b, symbol="SOXL/USDT:USDT", max_hold_bars=96)
        snap_b = feed_b.snapshot_for_bar(bars_1h_b[-1], "1h")
        pos_old = SimpleNamespace(
            side="short",
            qty=Decimal("-10"),
            entry_price=Decimal("32.0"),
            hard_sl=Decimal("36.0"),
            opened_ts_ms=bars_1h_b[-1].ts - 100 * TF_MS["1h"],
        )
        act_time = strat_b.evaluate_open_position(SimpleNamespace(equity=lambda: Decimal("10000")), bars_1h_b[-1], snap_b, pos_old)
        assert act_time.action == "EXIT"
        assert act_time.reason == "bbss_max_hold_time_exit"

    def test_virtual_ledger_entry_atr_peak_persistence_and_bmom_b2_uses_entry_atr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "vl.json"
            vl = PersistentVirtualLedger(
                state_path=path,
                symbol="SOXL/USDT:USDT",
                account_id="acc1",
                strategy_ids=("BMOM_B2",),
            )
            vl.record_fill(
                "BMOM_B2",
                signed_qty=Decimal("10"),
                price=Decimal("50.00"),
                symbol="SOXL/USDT:USDT",
                hard_sl=Decimal("47.00"),
                entry_atr=Decimal("2.00"),
                peak_favorable_price=Decimal("56.50"),
                ts_ms=1_700_000_000_000,
            )
            # Round-trip reload from disk
            vl2 = PersistentVirtualLedger(
                state_path=path,
                symbol="SOXL/USDT:USDT",
                account_id="acc1",
                strategy_ids=("BMOM_B2",),
            )
            p = vl2.get_position("BMOM_B2", symbol="SOXL/USDT:USDT")
            assert p.entry_atr == Decimal("2.00")
            assert p.peak_favorable_price == Decimal("56.50")

            # Backward-compatible deserialization of legacy dict without new fields
            legacy = VirtualStrategyPosition.from_dict(
                {"strategy_id": "BMOM_B2", "symbol": "SOXL/USDT:USDT", "qty": "5", "entry_price": "40"}
            )
            assert legacy.entry_atr is None
            assert legacy.peak_favorable_price is None

            # BMOM_B2 uses persisted entry_atr at 12h funding time-exit check:
            # With small entry_atr=0.50, gain (+2.0) >= 1.2 * entry_atr -> HOLD (runner preserved);
            # Without entry_atr, live ATR (~5.2) makes gain < 1.2 * live_atr -> EXIT (time-exit).
            start = _utc_ms(2025, 1, 1)
            bars_1h = _make_bars([52.0] * 30, tf="1h", start_ts=start, spread_pct=0.05)
            feed = CausalMarketFeed(bars_by_tf={"1h": bars_1h}, enable_derivatives=False)
            bmom = BMOM_B2_Session_ORB_1h(feed, symbol="SOXL/USDT:USDT", max_hold_bars=12)
            snap = feed.snapshot_for_bar(bars_1h[-1], "1h")
            pos_small_atr = SimpleNamespace(
                side="long",
                qty=Decimal("10"),
                entry_price=Decimal("50.00"),
                hard_sl=Decimal("49.00"),
                entry_atr=Decimal("0.50"),
                peak_favorable_price=Decimal("52.50"),
                opened_ts_ms=bars_1h[-15].ts,
            )
            pos_no_atr = SimpleNamespace(
                side="long",
                qty=Decimal("10"),
                entry_price=Decimal("50.00"),
                hard_sl=Decimal("49.00"),
                opened_ts_ms=bars_1h[-15].ts,
            )
            act_persisted = bmom.evaluate_open_position(SimpleNamespace(equity=lambda: Decimal("10000")), bars_1h[-1], snap, pos_small_atr)
            act_live = bmom.evaluate_open_position(SimpleNamespace(equity=lambda: Decimal("10000")), bars_1h[-1], snap, pos_no_atr)
            assert act_persisted.action == "HOLD"
            assert act_live.action == "EXIT"


# =============================================================================
# P1-08: PortfolioRiskAllocator & Routing Hysteresis
# =============================================================================


class TestP108AllocatorAndRouters:
    def test_portfolio_allocator_nominal_denominator_no_ov_feedback_loop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = PortfolioRiskAllocatorConfig(
                state_path=Path(td) / "pa.json",
                warmup_btc_weight=0.50,
            )
            pa = PortfolioRiskAllocator(cfg)
            # Force overlay_mult to 0.50 on snapshot to verify it is NOT in denominator
            pa._last_snapshot = pa.evaluate(as_of_ts_ms=_utc_ms(2025, 1, 1))
            object.__setattr__(pa._last_snapshot, "overlay_mult", 0.50)

            r_btc, r_eth = pa.record_sleeve_daily_pnl(
                "2025-01-02",
                realized_pnl_by_symbol={"BTC/USDT:USDT": 100.0, "ETH/USDT:USDT": -50.0},
                unrealized_pnl_by_symbol={"BTC/USDT:USDT": 0.0, "ETH/USDT:USDT": 0.0},
                total_equity=10000.0,
            )
            # Nominal sleeve equity = 10000 * 0.50 = 5000 -> r_btc = +2%, r_eth = -1% (NOT +4% / -2%!)
            assert r_btc == pytest.approx(0.02, abs=1e-6)
            assert r_eth == pytest.approx(-0.01, abs=1e-6)

    def test_portfolio_allocator_dual_window_rho_and_floored_product_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = PortfolioRiskAllocatorConfig(
                state_path=Path(td) / "pa.json",
                corr_short_window_days=15,
                corr_short_min_periods_days=10,
                corr_window_days=60,
                corr_min_periods_days=20,
                overlay_mult_floor=0.50,
            )
            pa = PortfolioRiskAllocator(cfg)
            # First 45 days: uncorrelated/opposing signs; last 15 days: perfectly correlated high-vol spike
            for i in range(45):
                rb = 0.01 if i % 2 == 0 else -0.01
                re = -0.01 if i % 3 == 0 else 0.01
                pa.record_daily_sleeve_returns(f"2025-01-{i+1:02d}" if i < 31 else f"2025-02-{i-30:02d}", btc_return=rb, eth_return=re, persist=False)
            for i in range(15):
                r = 0.05 if i % 2 == 0 else -0.05
                pa.record_daily_sleeve_returns(f"2025-03-{i+1:02d}", btc_return=r, eth_return=r, persist=False)

            snap = pa.evaluate(as_of_ts_ms=_utc_ms(2025, 3, 16))
            assert snap.rho_15d is not None and snap.rho_15d > 0.95
            assert snap.rho_60d is not None and snap.rho_15d > snap.rho_60d
            # Effective rho uses max(rho_15d, rho_60d) -> corr_mult < 1.0
            assert snap.corr_mult < 1.0
            expected_overlay = min(1.0, max(0.50, snap.vol_mult * snap.corr_mult))
            assert snap.overlay_mult == pytest.approx(expected_overlay, abs=1e-6)
            assert snap.overlay_mult >= 0.50

    def test_portfolio_allocator_validate_seed_file_and_generator(self, caplog: pytest.LogCaptureFixture) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_seed = Path(td) / "missing_seed.json"
            pa_missing = PortfolioRiskAllocator(
                PortfolioRiskAllocatorConfig(
                    state_path=Path(td) / "pa.json",
                    seed_sleeve_returns_path=missing_seed,
                )
            )
            with caplog.at_level(logging.WARNING):
                assert pa_missing.validate_seed_file(strict=False) is False
            assert any("seed" in r.message.lower() for r in caplog.records)
            with pytest.raises(FileNotFoundError):
                pa_missing.validate_seed_file(strict=True)

            # Generate seed file and validate
            seed_path = Path(td) / "valid_seed.json"
            btc_r = {f"2025-01-{d:02d}": 0.005 * ((-1) ** d) for d in range(1, 25)}
            eth_r = {f"2025-01-{d:02d}": 0.006 * ((-1) ** d) for d in range(1, 25)}
            generate_seed_sleeve_returns_file(btc_r, eth_r, seed_path)
            pa_valid = PortfolioRiskAllocator(
                PortfolioRiskAllocatorConfig(
                    state_path=Path(td) / "pa2.json",
                    seed_sleeve_returns_path=seed_path,
                )
            )
            assert pa_valid.validate_seed_file(strict=True) is True
            assert len(pa_valid.to_state_dict()["btc_daily_returns"]) == 24

    def test_btc_and_eth_causal_routers_cold_start_fast_path_dwell_reset_and_bear_exit_hysteresis(self) -> None:
        # 25 days: stable 22 days then sudden -25% crash over 3 days (cold start < 35d, >= 21d)
        closes_cold = [100000.0] * 22 + [88000.0, 76000.0, 65000.0]
        bars_cold = _make_daily_bars(closes_cold, start_date=date(2025, 1, 1), spread_pct=0.02)
        ts_cold_end = int(datetime(2025, 1, 26, 0, 1, tzinfo=timezone.utc).timestamp() * 1000)

        for router_cls in (BTCCausalRegimeRouter, ETHCausalRegimeRouter):
            router = router_cls(daily_bars=bars_cold, fast_path_min_bars=21, bear_exit_confirm_days=3)
            st = router.evaluate(ts_cold_end)
            assert st.regime.value == "BEAR_CRASH"
            assert st.diagnostics.get("fast_path_triggered") is True

        # Sustained fast-path resets dwell_days = 0, and 1-day dead-cat bounce cannot exit BEAR_CRASH
        closes_bear = (
            [100000.0] * 50
            + [88000.0, 76000.0, 65000.0, 58000.0, 52000.0]  # deep crash
            + [95000.0]  # 1-day dead-cat bounce
        )
        bars_bear = _make_daily_bars(closes_bear, start_date=date(2025, 1, 1), spread_pct=0.02)
        btc_r = BTCCausalRegimeRouter(daily_bars=bars_bear, min_dwell_days=7, bear_exit_confirm_days=3)
        d_crash = bars_bear[-2].bar_date + timedelta(days=1)
        d_bounce = bars_bear[-1].bar_date + timedelta(days=1)
        st_crash = btc_r.evaluate(int(datetime(d_crash.year, d_crash.month, d_crash.day, 0, 1, tzinfo=timezone.utc).timestamp() * 1000))
        assert st_crash.regime.value == "BEAR_CRASH"
        assert st_crash.diagnostics.get("dwell_days") == 0
        st_bounce1 = btc_r.evaluate(int(datetime(d_bounce.year, d_bounce.month, d_bounce.day, 0, 1, tzinfo=timezone.utc).timestamp() * 1000))
        assert st_bounce1.regime.value == "BEAR_CRASH"

    def test_soxl_directional_router_liberated_high_vol_bull_requires_confirm_days(self) -> None:
        from routing.soxl_directional_router import RegimeState
        # 55 days below EMA50 (bear), then 2 consecutive days strongly above EMA20 & EMA50
        closes = [40.0] * 40 + [48.0] * 15 + [39.0] + [55.0, 56.0]
        bars = _make_daily_bars(closes, start_date=date(2025, 1, 1), spread_pct=0.02)

        r1 = SOXLDirectionalRegimeRouter(bars, liberation_confirm_days=1)
        r2 = SOXLDirectionalRegimeRouter(bars, liberation_confirm_days=2)
        # Keep underlying 2-state HMM in BEAR_CRASH so liberation gate is strictly exercised
        r1.hmm_2s.evaluate = lambda _ts: SimpleNamespace(regime=RegimeState.BEAR_CRASH, diagnostics={}, regime_probs={}, circuit_breaker_active=False)
        r2.hmm_2s.evaluate = lambda _ts: SimpleNamespace(regime=RegimeState.BEAR_CRASH, diagnostics={}, regime_probs={}, circuit_breaker_active=False)

        d_day1 = bars[-2].bar_date + timedelta(days=1)
        ts_day1 = int(datetime(d_day1.year, d_day1.month, d_day1.day, 0, 1, tzinfo=timezone.utc).timestamp() * 1000)
        d_day2 = bars[-1].bar_date + timedelta(days=1)
        ts_day2 = int(datetime(d_day2.year, d_day2.month, d_day2.day, 0, 1, tzinfo=timezone.utc).timestamp() * 1000)

        # Day 1 above EMA50: confirm=1 liberates, confirm=2 stays in BEAR_CRASH (streak=1 < 2)
        assert r1.evaluate(ts_day1).diagnostics.get("liberated_high_vol_bull") is True
        dec2_day1 = r2.evaluate(ts_day1)
        assert dec2_day1.diagnostics.get("liberated_high_vol_bull") is False
        assert dec2_day1.regime == RegimeState.BEAR_CRASH

        # Day 2 consecutive above EMA50: confirm=2 now liberates!
        dec2_day2 = r2.evaluate(ts_day2)
        assert dec2_day2.diagnostics.get("liberated_high_vol_bull") is True
        assert dec2_day2.regime == RegimeState.TREND_BULL

    def test_weight_allocator_water_filling_cap_in_inv_vol_and_fallback(self) -> None:
        from datetime import date, timedelta
        wa = WeightAllocator(
            mode=WeightMode.CAUSAL_INV_VOL,
            max_single_strategy_weight=0.55,
        )
        # Strategy A has tiny vol (0.002), B and C have huge vol (0.05) -> uncapped A would be > 0.90
        base_d = date(2025, 1, 1)
        for i in range(25):
            d = base_d + timedelta(days=i)
            wa.update_shadow_daily_return("A", d, 0.002 if i % 2 == 0 else -0.002)
            wa.update_shadow_daily_return("B", d, 0.05 if i % 2 == 0 else -0.05)
            wa.update_shadow_daily_return("C", d, 0.05 if i % 2 == 0 else -0.05)
        base_ts = _utc_ms(2025, 1, 1)
        w = wa.allocate(["A", "B", "C"], decision_ts=base_ts + 30 * TF_MS["1d"])
        assert max(w.values()) <= 0.55 + 1e-9
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)

        # Fallback (no return history, 1 active strategy) respects max_single_strategy_weight
        wa_empty = WeightAllocator(
            mode=WeightMode.CAUSAL_INV_VOL,
            max_single_strategy_weight=0.60,
        )
        w_fb = wa_empty.allocate(["ONLY_ONE"], decision_ts=base_ts)
        assert w_fb["ONLY_ONE"] <= 0.60 + 1e-9

    def test_dynamic_leverage_external_l2_locked_decoupled_from_soft_halt(self) -> None:
        cfg = DynamicLeverageConfig()
        assert cfg.vol_mult_max == pytest.approx(1.0)  # §1.3 anti-overfitting: default untouched
        ctrl = DynamicLeverageController(_make_daily_bars([100.0] * 30), config=cfg)
        dec = ctrl.evaluate(
            as_of_ts=_utc_ms(2025, 1, 10),
            total_equity=10000.0,
            external_l2_locked=True,
        )
        assert dec.external_l2_locked is True
        assert dec.soft_halt is False


# =============================================================================
# P1-09: Market Collector Quality, TBV Columns, Checked Gaps & Scanner Clock Buffer
# =============================================================================


class TestP109DataCollectionAndScanner:
    def test_parse_binance_kline_preserves_r9_and_r10(self) -> None:
        raw = [
            1700000000000, "100.0", "110.0", "95.0", "105.0", "500.0",
            1700003599999, "52000.0", 120, "310.5", "32500.75", "0",
        ]
        parsed = _parse_binance_kline(raw, SimpleNamespace(symbol="BTC/USDT:USDT", contract_size=1.0), False, 1700005000000)
        assert parsed is not None
        assert parsed["taker_buy_base_volume"] == pytest.approx(310.5)
        assert parsed["taker_buy_quote_volume"] == pytest.approx(32500.75)

    def test_market_collector_quality_validation_tbv_migration_checked_gaps_and_concurrency(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "archive.sqlite"
            # Pre-create legacy klines table WITHOUT taker_buy_* columns to verify idempotent ALTER migration
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                """
                CREATE TABLE klines (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    ts INTEGER NOT NULL,
                    datetime TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    base_volume REAL NOT NULL,
                    quote_volume REAL,
                    closed INTEGER NOT NULL,
                    collected_ts INTEGER NOT NULL,
                    PRIMARY KEY (exchange, symbol, timeframe, ts)
                )
                """
            )
            conn.commit()
            conn.close()

            store = SOXLArchiveStore(db_path)
            cols = {
                row[1]
                for row in store._conn.execute("PRAGMA table_info(klines)").fetchall()
            }
            assert "taker_buy_base_volume" in cols
            assert "taker_buy_quote_volume" in cols

            # Row-level quality validation: valid row accepted, bad rows skipped with warning
            t0 = _utc_ms(2025, 1, 1)
            rows = [
                # Valid row with TBV/TBQV
                {
                    "ts": t0, "open": 100.0, "high": 105.0, "low": 98.0, "close": 102.0,
                    "base_volume": 500.0, "taker_buy_base_volume": 300.0, "taker_buy_quote_volume": 30600.0, "closed": True,
                },
                # Invalid: high < max(open, close)
                {"ts": t0 + TF_MS["1h"], "open": 100.0, "high": 99.0, "low": 95.0, "close": 101.0, "base_volume": 100.0, "closed": True},
                # Invalid: negative price
                {"ts": t0 + 2 * TF_MS["1h"], "open": -1.0, "high": 105.0, "low": 95.0, "close": 100.0, "base_volume": 100.0, "closed": True},
                # Invalid: NaN
                {"ts": t0 + 3 * TF_MS["1h"], "open": float("nan"), "high": 105.0, "low": 95.0, "close": 100.0, "base_volume": 100.0, "closed": True},
                # Invalid: negative volume
                {"ts": t0 + 4 * TF_MS["1h"], "open": 100.0, "high": 105.0, "low": 95.0, "close": 100.0, "base_volume": -10.0, "closed": True},
            ]
            with caplog.at_level(logging.WARNING):
                inserted = store.upsert_klines(exchange="binance", symbol="BTC/USDT:USDT", timeframe="1h", rows=rows, collected_ts=t0)
            assert inserted == 1
            saved = store._conn.execute(
                "SELECT taker_buy_base_volume, taker_buy_quote_volume FROM klines WHERE ts = ?",
                (t0,),
            ).fetchone()
            assert tuple(saved) == (pytest.approx(300.0), pytest.approx(30600.0))

            # checked_gaps SQLite persistence
            store.record_checked_gap(
                symbol="BTC/USDT:USDT", timeframe="1h", gap_start_ms=t0 + TF_MS["1h"],
                gap_end_ms=t0 + 2 * TF_MS["1h"], status="unfillable", retry_after_ms=t0 + 10_000,
            )
            assert store.should_skip_checked_gap(symbol="BTC/USDT:USDT", timeframe="1h", gap_start_ms=t0 + TF_MS["1h"], now_ms=t0 + 5_000) is True
            assert store.should_skip_checked_gap(symbol="BTC/USDT:USDT", timeframe="1h", gap_start_ms=t0 + TF_MS["1h"], now_ms=t0 + 20_000) is False
            store.close()

            # Re-open store from disk to verify persistence across restarts
            store2 = SOXLArchiveStore(db_path)
            assert store2.get_checked_gap_attempts(symbol="BTC/USDT:USDT", timeframe="1h", gap_start_ms=t0 + TF_MS["1h"]) == 1
            assert store2.should_skip_checked_gap(symbol="BTC/USDT:USDT", timeframe="1h", gap_start_ms=t0 + TF_MS["1h"], now_ms=t0 + 5_000) is True

            # Bounded concurrency in collect_once(max_workers=2)
            import threading
            lock = threading.Lock()
            active_now = 0
            peak_active = 0

            def _slow_fetch_klines(*args, **kwargs):
                nonlocal active_now, peak_active
                with lock:
                    active_now += 1
                    peak_active = max(peak_active, active_now)
                time.sleep(0.04)
                with lock:
                    active_now -= 1
                return [
                    {"ts": t0, "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "base_volume": 50.0, "closed": True}
                ]

            assets = [
                CollectorAssetSpec(
                    name=f"SYM{i}",
                    binance_symbol=f"SYM{i}/USDT:USDT",
                    binance_native_symbol=f"SYM{i}USDT",
                    okx_fut_symbol=None,
                    okx_spot_symbol=None,
                )
                for i in range(4)
            ]
            collector = SOXLDataCollector(
                store2,
                assets=assets,
                timeframes=("1h",),
                initial_start_iso="2025-01-01T00:00:00Z",
                repair_internal_gaps=False,
                include_market_snapshots=False,
                max_workers=2,
                fetch_bn_klines_fn=_slow_fetch_klines,
                fetch_funding_fn=lambda *a, **kw: (None, []),
                fetch_bn_deriv_fn=lambda *a, **kw: [],
                fetch_okx_oi_fn=lambda *a, **kw: [],
                fetch_okx_ls_fn=lambda *a, **kw: [],
                fetch_snapshots_fn=lambda *a, **kw: [],
            )
            summary = collector.collect_once(now_ms=t0 + 10 * TF_MS["1h"], max_workers=2)
            assert summary["errors"] == []
            assert peak_active <= 2
            store2.close()

    def test_scanner_clock_buffer_and_time_offset_filtering(self) -> None:
        t0 = _utc_ms(2025, 1, 1, 0)
        t1 = t0 + TF_MS["1h"]
        rows = [
            [t0, 100.0, 102.0, 99.0, 101.0, 500.0],
            [t1, 101.0, 103.0, 100.0, 102.0, 500.0],
        ]
        # Bar t1 closes at t1 + 1h. At close + 1000ms (< 1500ms default buffer), t1 is filtered out.
        close_t1 = t1 + TF_MS["1h"]
        bars_buf = bars_from_ohlcv_rows(rows, symbol="BTC/USDT:USDT", timeframe="1h", now_ms=close_t1 + 1000)
        assert [b.ts for b in bars_buf] == [t0]

        # At close + 2000ms (>= 1500ms default buffer), t1 is included.
        bars_ok = bars_from_ohlcv_rows(rows, symbol="BTC/USDT:USDT", timeframe="1h", now_ms=close_t1 + 2000)
        assert [b.ts for b in bars_ok] == [t0, t1]

        # Exchange clock ahead by +1000ms (time_offset_ms=+1000) -> close + 1000 + 1000 - 1500 = close + 500 >= close
        bars_off = bars_from_ohlcv_rows(
            rows, symbol="BTC/USDT:USDT", timeframe="1h", now_ms=close_t1 + 1000, time_offset_ms=1000
        )
        assert [b.ts for b in bars_off] == [t0, t1]

    def test_scanner_single_strategy_tbv_fail_closed_on_latest_closed_bar(self) -> None:
        async def _run() -> None:
            start = _utc_ms(2025, 1, 1)
            step = TF_MS["4h"]
            closes = [60000.0 + i * 10.0 for i in range(105)]
            # All historical bars have valid TBV, ONLY latest closed bar misses TBV -> immediate single-strategy Fail-Closed
            rows = [
                [
                    start + i * step, c * 0.999, c * 1.005, c * 0.995, c, 1000.0,
                    None if i == len(closes) - 1 else 600.0,
                ]
                for i, c in enumerate(closes)
            ]
            end_ts = start + len(closes) * step + 2000

            class _Backend:
                async def fetch_ohlcv_extended(self, symbol, *, timeframe="4h", limit=200):
                    return rows

                async def fetch_funding_rate_history(self, symbol, *, limit=30):
                    return _make_funding(25, end_ts=end_ts, rate=-0.0001)

            runner = SimpleNamespace(
                backend=_Backend(),
                store=SimpleNamespace(list_non_terminal_intents=lambda: [], total_realized_pnl=lambda: Decimal("0")),
                policy=SimpleNamespace(max_open_positions=3, max_single_risk_quote=Decimal("200"), max_daily_loss_quote=Decimal("5000"), allow_live=False),
            )
            cfg = StrategyScannerConfig(
                strategy_name="Perp_Flow_Carry_Adaptive",
                symbol="BTC/USDT:USDT",
                strategy_id="BTC_FLOW_D",
                account_id="btc1",
                enable_funding=True,
                scan_interval_sec=1.0,
            )
            scanner = StrategyScanner(cfg, balance_fn=lambda _c: Decimal("10000"))
            res = await scanner.scan_and_submit(runner, now_ms=end_ts)
            assert res.status == "data_degraded_skip"

        asyncio.run(_run())
