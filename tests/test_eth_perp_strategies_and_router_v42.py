# -*- coding: utf-8 -*-
"""Comprehensive unit tests for ETH v4.2 7-strategy suite, 4-state causal router,
CausalMarketFeed reference_bars, LiveRegimeRouterBridge, StrategyScanner P0-4/5/6,
and YAML production templates (pure unittest).
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exbacktest.models import Bar
from exexec.models import Side, ZERO
from routing.eth_causal_router import (
    ETH_REGIME_TILT_MATRIX,
    ETH_ROUTED_DEFAULT_POLICY,
    ETH_STRATEGY_IDS,
    ETHCausalRegimeRouter,
    ETHRouterConfig,
)
from routing.strategy_registry import (
    DEFAULT_STRATEGY_REGISTRY,
    ETH_BUILTIN_STRATEGY_SPECS,
    register_eth_builtin_specs,
)
from routing.types import RegimeState
from strategies.eth_perp_strategies import (
    ETH_STRATEGY_REGISTRY,
    ETHBearC2MainwaveShortStrategy,
    ETHCrisisC1BreakdownShortStrategy,
    ETHCrossAssetE1EMARSStrategy,
    ETHFlowD1OFIFundingStrategy,
    ETHFundingD2SqueezeStrategy,
    ETHTrendA1KeltnerStrategy,
    ETHVolSqueezeF1BBKCStrategy,
    PositionAction,
)
from strategies.macro_regime_gate import DailyBar
from strategies.soxl_data import CausalMarketFeed, TF_MS

HOUR_MS = 3_600_000
DAY_MS = 86_400_000


class _DummyCtx:
    def __init__(self, symbol: str = "ETH/USDT:USDT", equity: float = 10000.0) -> None:
        self.symbol = symbol
        self._eq = Decimal(str(equity))

    def equity(self) -> Decimal:
        return self._eq


def _make_bar(
    ts_ms: int,
    o: float,
    h: float,
    l: float,
    c: float,
    v: float = 1000.0,
    tbv: float | None = 500.0,
    symbol: str = "ETH/USDT:USDT",
    tf: str = "1h",
) -> Bar:
    b = Bar(
        ts=int(ts_ms),
        open=Decimal(f"{o:.6f}"),
        high=Decimal(f"{h:.6f}"),
        low=Decimal(f"{l:.6f}"),
        close=Decimal(f"{c:.6f}"),
        volume=Decimal(f"{v:.4f}"),
        closed=True,
    )
    if tbv is not None:
        object.__setattr__(b, "taker_buy_volume", Decimal(f"{tbv:.4f}"))
    return b


def _make_daily_bars(closes: list[float], start_date: date = date(2024, 1, 1)) -> list[DailyBar]:
    out: list[DailyBar] = []
    for i, c in enumerate(closes):
        d = start_date + timedelta(days=i)
        out.append(
            DailyBar(
                bar_date=d,
                open=c * 0.995,
                high=c * 1.01,
                low=c * 0.99,
                close=c,
                volume=10000.0,
            )
        )
    return out


def _ts_utc(d: date, hour: int = 0) -> int:
    return int(datetime(d.year, d.month, d.day, hour, 0, tzinfo=timezone.utc).timestamp() * 1000)


class TestETHRegistryAndSpecs(unittest.TestCase):
    def test_all_seven_strategies_registered_and_aligned(self) -> None:
        register_eth_builtin_specs(DEFAULT_STRATEGY_REGISTRY)
        self.assertEqual(len(ETH_STRATEGY_REGISTRY), 7)
        self.assertEqual(len(ETH_BUILTIN_STRATEGY_SPECS), 7)
        self.assertEqual(len(ETH_STRATEGY_IDS), 7)

        expected_limits = {
            "ETH_MTF_Keltner_Asym": 500,
            "ETH_Crisis_Breakdown_Short": 500,
            "ETH_Bear_Mainwave_Short": 500,
            "ETH_OFI_Funding_Momentum": 1000,
            "ETH_Funding_Crowding_Squeeze": 1000,
            "ETH_CrossAsset_EMA_RS": 500,
            "ETH_BBKC_Squeeze_MTF": 500,
        }
        for sname, exp_lim in expected_limits.items():
            self.assertIn(sname, ETH_STRATEGY_REGISTRY)
            meta = ETH_STRATEGY_REGISTRY[sname]
            self.assertEqual(meta["kline_limit"], exp_lim)
            cid = meta["canonical_id"]
            self.assertIn(cid, ETH_STRATEGY_IDS)
            self.assertEqual(DEFAULT_STRATEGY_REGISTRY.resolve_canonical_id(sname), cid)
            self.assertEqual(DEFAULT_STRATEGY_REGISTRY.client_tag_for(cid), meta["slug"])

        # Reference symbol & fail-closed flags
        self.assertTrue(ETH_STRATEGY_REGISTRY["ETH_OFI_Funding_Momentum"]["fail_closed_without_taker_buy_volume"])
        self.assertTrue(ETH_STRATEGY_REGISTRY["ETH_Funding_Crowding_Squeeze"]["fail_closed_without_funding_rate"])
        self.assertTrue(ETH_STRATEGY_REGISTRY["ETH_CrossAsset_EMA_RS"]["fail_closed_without_reference_bars"])
        self.assertEqual(
            ETH_STRATEGY_REGISTRY["ETH_CrossAsset_EMA_RS"]["reference_symbols"],
            ("BTC/USDT:USDT",),
        )


class TestETHCausalRegimeRouter(unittest.TestCase):
    def test_warmup_normal_and_never_returns_to_normal(self) -> None:
        closes = [2000.0 + i * 2.0 for i in range(60)]
        bars = _make_daily_bars(closes)
        router = ETHCausalRegimeRouter(daily_bars=bars)

        # Warmup day 20 (< 35 closed bars) -> NORMAL, gross_budget_multiplier=1.0
        d20 = date(2024, 1, 1) + timedelta(days=20)
        dec_warm = router.evaluate(_ts_utc(d20, 1))
        self.assertEqual(dec_warm.regime, RegimeState.NORMAL)
        self.assertEqual(dec_warm.diagnostics["gross_budget_multiplier"], 1.0)
        self.assertAlmostEqual(sum(dec_warm.weights.values()), 1.0, places=5)

        # Post-warmup day 50 -> leaves NORMAL and never returns to NORMAL
        for day_idx in range(36, 60):
            d_i = date(2024, 1, 1) + timedelta(days=day_idx)
            dec = router.evaluate(_ts_utc(d_i, 1))
            self.assertNotEqual(dec.regime, RegimeState.NORMAL)
            self.assertEqual(dec.diagnostics["gross_budget_multiplier"], 3.0)

    def test_fast_path_1d_crash_0d_dwell_and_a1_off(self) -> None:
        # 50 days steady uptrend -> TREND_BULL, then single-day -12% crash
        closes = [2000.0 * (1.006 ** i) for i in range(55)]
        closes.append(closes[-1] * 0.88)  # -12% 1d drop (<= -10%)
        bars = _make_daily_bars(closes)
        router = ETHCausalRegimeRouter(daily_bars=bars)

        d_pre = date(2024, 1, 1) + timedelta(days=55)
        dec_pre = router.evaluate(_ts_utc(d_pre, 1))
        self.assertEqual(dec_pre.regime, RegimeState.TREND_BULL)
        self.assertGreater(dec_pre.weights["ETH_TREND_A1"], 0.15)

        d_crash = date(2024, 1, 1) + timedelta(days=56)
        dec_crash = router.evaluate(_ts_utc(d_crash, 1))
        self.assertEqual(dec_crash.regime, RegimeState.BEAR_CRASH)
        self.assertTrue(dec_crash.diagnostics["fast_path_triggered"])
        self.assertEqual(dec_crash.weights["ETH_TREND_A1"], 0.0)
        self.assertNotIn("ETH_TREND_A1", dec_crash.active_strategies)
        self.assertAlmostEqual(sum(dec_crash.weights.values()), 1.0, places=5)

    def test_hysteresis_7d_dwell_and_causal_prefix(self) -> None:
        # Uptrend -> TREND_BULL, then mild flat pullback (should hold for 7 days)
        closes = [2000.0 * (1.007 ** i) for i in range(50)]
        peak = closes[-1]
        for _ in range(15):
            closes.append(peak * 0.995)
        bars_full = _make_daily_bars(closes)
        bars_prefix = bars_full[:54]  # truncate future bars

        d_check = date(2024, 1, 1) + timedelta(days=53)
        ts_check = _ts_utc(d_check, 2)
        dec_full = ETHCausalRegimeRouter(daily_bars=bars_full).evaluate(ts_check)
        dec_pref = ETHCausalRegimeRouter(daily_bars=bars_prefix).evaluate(ts_check)
        self.assertEqual(dec_full.regime, dec_pref.regime)
        self.assertEqual(dec_full.weights, dec_pref.weights)
        self.assertEqual(dec_full.diagnostics["dwell_days"], dec_pref.diagnostics["dwell_days"])

    def test_60d_shadow_inv_vol_weights_and_48h_rv_brake(self) -> None:
        closes = [2000.0 * (1.005 ** i) for i in range(80)]
        bars = _make_daily_bars(closes)
        start = date(2024, 1, 1)
        # Provide 70 days of shadow returns: ETH_FLOW_D1 low vol, ETH_TREND_A1 high vol
        strat_rets = {}
        for sid in ETH_STRATEGY_IDS:
            scale = 0.006 if sid == "ETH_FLOW_D1" else (0.04 if sid == "ETH_TREND_A1" else 0.015)
            strat_rets[sid] = [
                (start + timedelta(days=i), scale if i % 2 == 0 else -scale)
                for i in range(75)
            ]

        # Also inject extreme 48h hourly swings -> rv48 > 1.80
        eval_day = start + timedelta(days=75)
        eval_ts = _ts_utc(eval_day, 1)
        hourly_closes = []
        px = 2500.0
        for h in range(50):
            ts_h = eval_ts - (50 - h) * HOUR_MS
            px = px * (1.06 if h % 2 == 0 else 0.94)
            hourly_closes.append((ts_h, px))

        router = ETHCausalRegimeRouter(
            daily_bars=bars,
            hourly_closes=hourly_closes,
            strategy_daily_returns=strat_rets,
        )
        dec = router.evaluate(eval_ts)
        self.assertTrue(dec.diagnostics["extreme_rv48_active"])
        self.assertEqual(dec.diagnostics["gross_budget_multiplier"], 1.0)
        # Lower-vol ETH_FLOW_D1 should have higher base weight than high-vol ETH_TREND_A1
        base_w = dec.diagnostics["base_weights"]
        self.assertGreater(base_w["ETH_FLOW_D1"], base_w["ETH_TREND_A1"])
        self.assertAlmostEqual(sum(dec.weights.values()), 1.0, places=5)


class TestCausalMarketFeedReferenceBars(unittest.TestCase):
    def test_reference_bars_strict_causality(self) -> None:
        t0 = _ts_utc(date(2024, 1, 1), 0)
        eth_1d = [_make_bar(t0 + i * DAY_MS, 2000 + i, 2010 + i, 1990 + i, 2005 + i, tf="1d") for i in range(5)]
        btc_1d = [
            _make_bar(t0 + i * DAY_MS, 40000 + i * 100, 40200 + i * 100, 39800 + i * 100, 40100 + i * 100, symbol="BTC/USDT:USDT", tf="1d")
            for i in range(5)
        ]
        feed = CausalMarketFeed(
            bars_by_tf={"1d": eth_1d},
            reference_bars_by_symbol={"BTC/USDT:USDT": {"1d": btc_1d}},
        )
        # Decision right after bar 2 closes -> only bars 0, 1, 2 visible
        snap = feed.snapshot_for_bar(eth_1d[2], "1d")
        vis_btc = snap.reference_bars("BTC/USDT:USDT", "1d")
        self.assertEqual(len(vis_btc), 3)
        self.assertEqual(vis_btc[-1].ts, btc_1d[2].ts)
        self.assertEqual(snap.reference_latest_bar("BTC/USDT:USDT", "1d").ts, btc_1d[2].ts)
        self.assertEqual(snap.reference_bars("UNKNOWN/USDT:USDT", "1d"), [])


class TestETHSevenStrategies(unittest.TestCase):
    def test_a1_keltner_long_and_stepped_vol_and_funding_trim(self) -> None:
        t_end = _ts_utc(date(2024, 4, 1), 0)
        bars_1h = [_make_bar(t_end - (520 - i) * HOUR_MS, 2000 + i * 0.5, 2005 + i * 0.5, 1995 + i * 0.5, 2002 + i * 0.5) for i in range(520)]
        bars_4h = [_make_bar(t_end - (130 - i) * 4 * HOUR_MS, 2000 + i * 2.0, 2008 + i * 2.0, 1995 + i * 2.0, 2005 + i * 2.0, tf="4h") for i in range(130)]
        # Strong breakout on last 4h bar
        bars_4h[-1] = _make_bar(bars_4h[-1].ts, 2260, 2400, 2255, 2390, tf="4h")
        bars_1d = [_make_bar(t_end - (70 - i) * DAY_MS, 1800 + i * 8.0, 1820 + i * 8.0, 1790 + i * 8.0, 1810 + i * 8.0, tf="1d") for i in range(70)]
        # High funding -> should trigger 0.5x long trim
        latest_ts = bars_1h[-1].ts + HOUR_MS
        fr_rows = [{"ts": latest_ts - (10 - k) * 8 * HOUR_MS, "funding_rate": 0.0012} for k in range(10)]

        feed = CausalMarketFeed({"1h": bars_1h, "4h": bars_4h, "1d": bars_1d}, funding_rows=fr_rows)
        strat = ETHTrendA1KeltnerStrategy(feed)
        snap = feed.snapshot_for_bar(bars_1h[-1], "1h")
        plan = strat.generate_entry(_DummyCtx(), bars_1h[-1], snap)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.side, Side.BUY)
        self.assertEqual(plan.meta["fr_trim"], 0.50)

    def test_c1_and_c2_short_entry_and_time_stop(self) -> None:
        t_end = _ts_utc(date(2024, 4, 1), 0)
        # Downtrending 1d, 4h, 1h aligned at t_end with sudden breakdown on last bar
        bars_1d = [_make_bar(t_end - (60 - i) * DAY_MS, 3000 - i * 15, 3010 - i * 15, 2980 - i * 15, 2990 - i * 15, tf="1d") for i in range(60)]
        bars_4h = [_make_bar(t_end - (80 - i) * 4 * HOUR_MS, 2800 - i * 5, 2810 - i * 5, 2790 - i * 5, 2795 - i * 5, tf="4h") for i in range(80)]
        bars_4h[-1] = _make_bar(bars_4h[-1].ts, 2400, 2405, 2250, 2260, tf="4h")

        bars_1h = []
        for i in range(320):
            base = 2600 - i * 0.8
            rng = 5.0 if i < 295 else 35.0
            bars_1h.append(_make_bar(t_end - (320 - i) * HOUR_MS, base, base + rng, base - rng, base - 0.5, v=1000.0, tbv=420.0))
        bars_1h[-1] = _make_bar(bars_1h[-1].ts, 2320, 2330, 2100, 2110, v=2000.0, tbv=800.0)

        feed = CausalMarketFeed({"1h": bars_1h, "4h": bars_4h, "1d": bars_1d})
        snap = feed.snapshot_for_bar(bars_1h[-1], "1h")

        c1 = ETHCrisisC1BreakdownShortStrategy(feed)
        p1 = c1.generate_entry(_DummyCtx(), bars_1h[-1], snap)
        self.assertIsNotNone(p1)
        self.assertEqual(p1.side, Side.SELL)

        # Time stop after 96h
        pos_old = SimpleNamespace(side="short", entry_price=2200.0, stop_loss=2354.0, opened_ts=bars_1h[-1].ts - 100 * HOUR_MS)
        act1 = c1.evaluate_open_position(_DummyCtx(), bars_1h[-1], snap, pos_old)
        self.assertEqual(act1.action, "EXIT")
        self.assertEqual(act1.reason, "C1_TIME_STOP")

        c2 = ETHBearC2MainwaveShortStrategy(feed)
        p2 = c2.generate_entry(_DummyCtx(), bars_1h[-1], snap)
        self.assertIsNotNone(p2)
        self.assertEqual(p2.side, Side.SELL)

    def test_d1_ofi_fail_closed_without_tbv_and_normal_signal(self) -> None:
        t0 = _ts_utc(date(2024, 1, 1), 0)
        # 520 1h bars uptrend with oscillating TBV then strong net taker buying surge at end
        bars_valid = []
        bars_no_tbv = []
        for i in range(520):
            px = 2000.0 + i * 1.2
            tbv = 500.0 + (40.0 if (i % 10 < 5) else -40.0)
            if i >= 450:
                tbv = 850.0  # strong buy imbalance -> OFI_Z >> 1.0
            bars_valid.append(_make_bar(t0 + i * HOUR_MS, px, px + 5, px - 5, px + 1, v=1000.0, tbv=tbv))
            bars_no_tbv.append(_make_bar(t0 + i * HOUR_MS, px, px + 5, px - 5, px + 1, v=1000.0, tbv=None))

        feed_ok = CausalMarketFeed({"1h": bars_valid})
        d1_ok = ETHFlowD1OFIFundingStrategy(feed_ok)
        plan = d1_ok.generate_entry(_DummyCtx(), bars_valid[-1], feed_ok.snapshot_for_bar(bars_valid[-1], "1h"))
        self.assertIsNotNone(plan)
        self.assertEqual(plan.side, Side.BUY)
        self.assertFalse(d1_ok.last_data_degraded)

        # Missing TBV -> strict fail-closed
        feed_bad = CausalMarketFeed({"1h": bars_no_tbv})
        d1_bad = ETHFlowD1OFIFundingStrategy(feed_bad)
        plan_bad = d1_bad.generate_entry(_DummyCtx(), bars_no_tbv[-1], feed_bad.snapshot_for_bar(bars_no_tbv[-1], "1h"))
        self.assertIsNone(plan_bad)
        self.assertTrue(d1_bad.last_data_degraded)

    def test_d2_funding_fail_closed_and_contrarian_squeeze(self) -> None:
        t0 = _ts_utc(date(2024, 1, 1), 0)
        bars_1h = [_make_bar(t0 + i * HOUR_MS, 2000 + i * 1.0, 2005 + i, 1995 + i, 2002 + i) for i in range(520)]
        # 65 funding rows (every 8h), mostly positive, then sharp negative funding -> -FR_Z > 1.0 in uptrend
        fr_rows = []
        for k in range(65):
            fts = t0 + k * 8 * HOUR_MS
            fval = 0.0002 + (0.00005 if k % 2 == 0 else -0.00005)
            if k >= 60:
                fval = -0.0010
            fr_rows.append({"ts": fts, "funding_rate": fval})

        feed_ok = CausalMarketFeed({"1h": bars_1h}, funding_rows=fr_rows)
        d2 = ETHFundingD2SqueezeStrategy(feed_ok)
        plan = d2.generate_entry(_DummyCtx(), bars_1h[-1], feed_ok.snapshot_for_bar(bars_1h[-1], "1h"))
        self.assertIsNotNone(plan)
        self.assertEqual(plan.side, Side.BUY)
        self.assertFalse(d2.last_data_degraded)

        # Insufficient funding history (< 45) -> fail-closed
        feed_short = CausalMarketFeed({"1h": bars_1h}, funding_rows=fr_rows[:20])
        d2_bad = ETHFundingD2SqueezeStrategy(feed_short)
        self.assertIsNone(d2_bad.generate_entry(_DummyCtx(), bars_1h[-1], feed_short.snapshot_for_bar(bars_1h[-1], "1h")))
        self.assertTrue(d2_bad.last_data_degraded)

    def test_e1_cross_asset_alignment_and_stale_btc_isolation(self) -> None:
        t0 = _ts_utc(date(2024, 1, 1), 0)
        eth_1d = [_make_bar(t0 + i * DAY_MS, 2000 + i * 12, 2020 + i * 12, 1980 + i * 12, 2010 + i * 12, tf="1d") for i in range(70)]
        btc_1d = [_make_bar(t0 + i * DAY_MS, 40000 + i * 400, 40500 + i * 400, 39500 + i * 400, 40200 + i * 400, symbol="BTC/USDT:USDT", tf="1d") for i in range(70)]

        feed_ok = CausalMarketFeed({"1d": eth_1d}, reference_bars_by_symbol={"BTC/USDT:USDT": {"1d": btc_1d}})
        e1 = ETHCrossAssetE1EMARSStrategy(feed_ok)
        plan = e1.generate_entry(_DummyCtx(), eth_1d[-1], feed_ok.snapshot_for_bar(eth_1d[-1], "1d"))
        self.assertIsNotNone(plan)
        self.assertEqual(plan.side, Side.BUY)
        self.assertFalse(e1.last_data_degraded)

        # Stale BTC (> 48h lag) -> fail-closed
        feed_stale = CausalMarketFeed({"1d": eth_1d}, reference_bars_by_symbol={"BTC/USDT:USDT": {"1d": btc_1d[:-4]}})
        e1_stale = ETHCrossAssetE1EMARSStrategy(feed_stale)
        self.assertIsNone(e1_stale.generate_entry(_DummyCtx(), eth_1d[-1], feed_stale.snapshot_for_bar(eth_1d[-1], "1d")))
        self.assertTrue(e1_stale.last_data_degraded)

    def test_f1_bbkc_squeeze_entry_and_donchian_exit(self) -> None:
        t_end = _ts_utc(date(2024, 4, 1), 0)
        # Tight 1d range -> BB inside KC (squeeze=1), aligned at t_end
        bars_1d = [_make_bar(t_end - (30 - i) * DAY_MS, 2500.0, 2550.0, 2450.0, 2500.0 + (i % 2) * 2.0, tf="1d") for i in range(30)]
        # 120 4h bars in tight range, then high-volume breakout above BB(90, 2)
        bars_4h = [_make_bar(t_end - (120 - i) * 4 * HOUR_MS, 2500.0, 2505.0, 2495.0, 2500.0 + (i % 3 - 1) * 1.5, v=1000.0, tf="4h") for i in range(120)]
        bars_4h[-1] = _make_bar(bars_4h[-1].ts, 2505.0, 2660.0, 2500.0, 2650.0, v=3000.0, tf="4h")

        feed = CausalMarketFeed({"4h": bars_4h, "1d": bars_1d})
        f1 = ETHVolSqueezeF1BBKCStrategy(feed)
        plan = f1.generate_entry(_DummyCtx(), bars_4h[-1], feed.snapshot_for_bar(bars_4h[-1], "4h"))
        self.assertIsNotNone(plan)
        self.assertEqual(plan.side, Side.BUY)

        # Exit when close drops below 60-bar Donchian low
        bars_4h_exit = list(bars_4h) + [_make_bar(bars_4h[-1].ts + 4 * HOUR_MS, 2490.0, 2495.0, 2400.0, 2410.0, v=1500.0, tf="4h")]
        feed_ex = CausalMarketFeed({"4h": bars_4h_exit, "1d": bars_1d})
        act = f1.evaluate_open_position(
            _DummyCtx(),
            bars_4h_exit[-1],
            feed_ex.snapshot_for_bar(bars_4h_exit[-1], "4h"),
            SimpleNamespace(side="long"),
        )
        self.assertEqual(act.action, "EXIT")
        self.assertEqual(act.reason, "F1_DONCHIAN_LONG_EXIT")


class TestRegimeBridgeAndScannerP0Fixes(unittest.TestCase):
    def test_regime_bridge_eth_4state_weights_and_budget_multiplier(self) -> None:
        from exbot.regime_bridge import LiveRegimeRouterBridge, RegimeSnapshot

        closes = [2000.0 * (1.005 ** i) for i in range(70)]
        bars = _make_daily_bars(closes)
        bridge = LiveRegimeRouterBridge(
            daily_bars=bars,
            routing_policy=ETH_ROUTED_DEFAULT_POLICY,
            router_type="eth_causal_4state",
            min_history_bars=35,
            min_dwell_days=7,
            account_id="eth_perp_prod",
            symbol="ETH/USDT:USDT",
        )
        eval_ts = _ts_utc(date(2024, 1, 1) + timedelta(days=68), 1)
        snap = bridge.refresh_if_due(eval_ts, force=True)
        self.assertEqual(snap.regime, RegimeState.TREND_BULL)
        self.assertEqual(snap.gross_budget_multiplier, 3.0)
        self.assertEqual(bridge.gross_budget_multiplier(), 3.0)
        self.assertAlmostEqual(sum(snap.weights.values()), 1.0, places=5)

        # Round-trip RegimeSnapshot serialization preserves gross_budget_multiplier
        restored = RegimeSnapshot.from_dict(snap.to_dict())
        self.assertEqual(restored.gross_budget_multiplier, 3.0)

        # Degraded overlay zeroes degraded strategy and renormalizes remaining
        bridge.mark_strategy_degraded("ETH_FLOW_D1", True, as_of_ts=eval_ts)
        self.assertEqual(bridge.snapshot.weights["ETH_FLOW_D1"], 0.0)
        self.assertAlmostEqual(sum(bridge.snapshot.weights.values()), 1.0, places=5)

    def test_p0_5_data_degraded_blocks_flat_but_never_blocks_open_pos_exit(self) -> None:
        from exbot.regime_bridge import LiveRegimeRouterBridge
        from exbot.strategy_scanner import StrategyScannerConfig, StrategyScanner

        closes = [2000.0 * (1.005 ** i) for i in range(70)]
        bridge = LiveRegimeRouterBridge(
            daily_bars=_make_daily_bars(closes),
            routing_policy=ETH_ROUTED_DEFAULT_POLICY,
            router_type="eth_causal_4state",
            min_history_bars=35,
            account_id="eth_perp_prod",
            symbol="ETH/USDT:USDT",
        )
        now_ms = _ts_utc(date(2024, 1, 1) + timedelta(days=68), 12)
        bridge.refresh_if_due(now_ms, force=True)

        # Build 600 1h OHLCV rows WITHOUT taker_buy_volume (6 cols only -> triggers TBV degradation)
        t_start = now_ms - 605 * HOUR_MS
        raw_1h = [[t_start + i * HOUR_MS, 2500.0, 2510.0, 2490.0, 2505.0, 1000.0] for i in range(604)]

        fetched_limits: list[int] = []

        def fake_ohlcv(sym: str, tf: str, limit: int) -> list[list[float]]:
            fetched_limits.append(limit)
            return raw_1h

        runner = SimpleNamespace(
            config=SimpleNamespace(shadow_mode=True),
            policy=SimpleNamespace(max_open_positions=14, max_daily_loss_quote=Decimal("10000")),
            store=SimpleNamespace(
                list_non_terminal_intents=lambda: [],
                total_realized_pnl=lambda: ZERO,
                get_intent=lambda _id: None,
            ),
            backend=SimpleNamespace(fetch_funding_rate_history=AsyncMock(return_value=[])),
            execution_guard=None,
            _notify=AsyncMock(),
        )

        # Case 1: Flat (open_pos is None) -> MUST return data_degraded_skip AND enforce P0-4 kline_limit >= 1000
        scanner_flat = StrategyScanner(
            config=StrategyScannerConfig(
                strategy_name="ETH_OFI_Funding_Momentum",
                symbol="ETH/USDT:USDT",
                account_id="eth_perp_prod",
                kline_limit=500,  # intentionally below 1000 to verify P0-4 floor
                scan_interval_sec=1.0,
                live=False,
            ),
            ohlcv_fn=fake_ohlcv,
            balance_fn=lambda: Decimal("10000"),
            regime_bridge=bridge,
        )
        res_flat = asyncio.run(scanner_flat.scan_and_submit(runner, now_ms=now_ms))
        self.assertEqual(res_flat.status, "data_degraded_skip")
        self.assertTrue(bridge.is_strategy_degraded("ETH_FLOW_D1"))
        self.assertGreaterEqual(fetched_limits[-1], 1000)

        # Case 2: Open position exists -> MUST NOT return data_degraded_skip; MUST reach evaluate_open_position()
        scanner_open = StrategyScanner(
            config=StrategyScannerConfig(
                strategy_name="ETH_OFI_Funding_Momentum",
                symbol="ETH/USDT:USDT",
                account_id="eth_perp_prod",
                kline_limit=1000,
                scan_interval_sec=1.0,
                live=False,
            ),
            ohlcv_fn=fake_ohlcv,
            balance_fn=lambda: Decimal("10000"),
            regime_bridge=bridge,
        )
        fake_pos = SimpleNamespace(side="long", qty=Decimal("1"), entry_price=Decimal("2500"), intent_status=None)
        scanner_open._resolve_open_strategy_position = lambda _r, _k: (fake_pos, "intent_open_1")
        res_open = asyncio.run(scanner_open.scan_and_submit(runner, now_ms=now_ms))
        self.assertNotEqual(res_open.status, "data_degraded_skip")
        self.assertEqual(res_open.status, "already_in_position")


class TestETHYAMLTemplatesAndConfigs(unittest.TestCase):
    def test_yaml_templates_load_and_match_locked_params(self) -> None:
        from exexec.accounts import AccountRegistry
        from exbot.asset_profile import AssetProfileRegistry, build_audit_config
        from exbot.audit_monitor import SelfAuditConfig
        from exbot.live import build_routing_v32_components

        for fname, exp_accounts in (
            ("eth_standalone_v42.yaml", {"eth_perp_prod"}),
            ("soxl_btc_eth_multi_asset_v42.yaml", {"soxl_perp_prod", "btc_perp_prod", "eth_perp_prod"}),
        ):
            p = REPO_ROOT / "configs" / "examples" / fname
            self.assertTrue(p.exists(), f"Missing {fname}")
            raw_text = p.read_text(encoding="utf-8")
            self.assertNotIn("/" + "working_dir/", raw_text)
            cfg = yaml.safe_load(raw_text)

            acc_reg = AccountRegistry.from_dict(cfg)
            self.assertEqual(set(acc_reg.list_ids()), exp_accounts)
            eth_acc = acc_reg.get("eth_perp_prod")
            from exbot.live import _policy_from_profile
            eth_pol = _policy_from_profile(eth_acc)
            self.assertEqual(eth_acc.environment, "sandbox")
            self.assertFalse(eth_pol.allow_live)
            self.assertFalse(bool(eth_acc.runner.get('confirm_live', False)))
            self.assertTrue(eth_acc.hedge_mode)
            self.assertTrue(eth_acc.allow_virtual_subledger_concurrency)
            self.assertEqual(eth_pol.max_leverage, Decimal("2.5"))
            self.assertEqual(eth_pol.max_single_risk_pct, Decimal("0.35"))

            prof_reg = AssetProfileRegistry.from_config(cfg.get("asset_profiles"))
            eth_prof = prof_reg.resolve("ETH/USDT:USDT")
            self.assertEqual(eth_prof.trading_days_per_year, 365)
            self.assertEqual(eth_prof.min_history_bars, 60)

            # Build routing_v32 components for ETH account
            bridge, ledger, lev_ctrl = build_routing_v32_components(
                cfg,
                account_id="eth_perp_prod",
                symbol="ETH/USDT:USDT",
            )
            audit_cfg = build_audit_config(eth_prof, cfg.get("self_audit"))
            audit_mon = SimpleNamespace(config=audit_cfg)
            self.assertIsNotNone(bridge)
            self.assertEqual(bridge.router_type, "eth_causal_4state")
            self.assertIsNotNone(lev_ctrl)
            self.assertEqual(lev_ctrl.config.max_strategy_leverage, 2.5)
            self.assertEqual(lev_ctrl.config.max_gross_leverage, 2.5)
            self.assertEqual(lev_ctrl.config.dd_caution_enter_pct, 36.0)
            self.assertEqual(lev_ctrl.config.dd_defensive_enter_pct, 42.0)
            self.assertEqual(lev_ctrl.config.dd_soft_halt_enter_pct, 48.0)

            # Verify 5-tier monotonic DD ladder: 28 < 36 < 42 < 48 < 52
            self.assertIsNotNone(audit_mon)
            self.assertEqual(audit_mon.config.dd_warn_pct, 28.0)
            self.assertEqual(audit_mon.config.dd_protect_pct, 52.0)
            ladder = [
                audit_mon.config.dd_warn_pct,
                lev_ctrl.config.dd_caution_enter_pct,
                lev_ctrl.config.dd_defensive_enter_pct,
                lev_ctrl.config.dd_soft_halt_enter_pct,
                audit_mon.config.dd_protect_pct,
            ]
            self.assertEqual(ladder, [28.0, 36.0, 42.0, 48.0, 52.0])


if __name__ == "__main__":
    unittest.main()
