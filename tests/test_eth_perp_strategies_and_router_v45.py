# -*- coding: utf-8 -*-
"""Comprehensive tests for Hybrid v4.5 ETH_2.5X perpetual strategies, causal router,
multi-TF reference_bars wiring via shared _ohlcv_cache, Fail-Closed TBV & funding
handling with D1 open-position penetration, DynamicLeverageController (0.30 stop-risk cap),
SelfAuditConfig, and v4.5 YAML configs.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exbacktest.models import Bar
from exexec.models import MarketPrecision, Side
from exbot.asset_profile import AssetProfileRegistry, build_audit_config
from exbot.live import build_routing_v32_components
from exbot.regime_bridge import LiveRegimeRouterBridge
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.virtual_ledger import PersistentVirtualLedger
from routing.dynamic_leverage import DynamicLeverageConfig, DynamicLeverageController
from routing.eth_causal_router import (
    ETH_ROUTED_ACD_POLICY,
    ETH_ROUTED_ACD_WEIGHTS,
    ETH_STRATEGY_IDS,
    ETHCausalRegimeRouter,
)
from routing.strategy_registry import DEFAULT_STRATEGY_REGISTRY
from routing.types import RegimeState
from strategies.eth_perp_strategies import (
    ETH_STRATEGY_REGISTRY,
    ETHA1KeltAsymStrategy,
    ETHTrackCCrashShortStrategy,
    TrackDEthOfiFundStrategy,
)
from strategies.macro_regime_gate import DailyBar
from strategies.soxl_common import PositionAction
from strategies.soxl_data import CausalMarketFeed, TF_MS


def _make_bars(
    closes: list[float],
    *,
    symbol: str = "ETH/USDT:USDT",
    tf: str = "4h",
    start_ts: int = 1_704_067_200_000,  # 2024-01-01T00:00:00Z
    tbv_ratio: float | None = 0.55,
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
) -> list[Bar]:
    step = TF_MS[tf]
    out: list[Bar] = []
    for i, c in enumerate(closes):
        o = opens[i] if opens is not None else (closes[i - 1] if i > 0 else c)
        h = highs[i] if highs is not None else max(o, c) * 1.005
        l = lows[i] if lows is not None else min(o, c) * 0.995
        vol = 1000.0
        tbv = Decimal(str(vol * tbv_ratio)) if tbv_ratio is not None else None
        out.append(
            Bar(
                ts=start_ts + i * step,
                open=Decimal(f"{o:.6f}"),
                high=Decimal(f"{h:.6f}"),
                low=Decimal(f"{l:.6f}"),
                close=Decimal(f"{c:.6f}"),
                volume=Decimal(str(vol)),
                symbol=symbol,
                timeframe=tf,
                closed=True,
                quote_volume=Decimal(f"{vol * c:.6f}"),
                taker_buy_volume=tbv,
            )
        )
    return out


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


def _make_funding_rows(
    n: int,
    *,
    start_ts: int = 1_704_067_200_000,
    rate_fn=None,
) -> list[dict]:
    step = 8 * 3_600_000
    rows = []
    for i in range(n):
        r = rate_fn(i) if rate_fn is not None else 0.0001 + 0.00002 * math.sin(i / 5.0)
        rows.append({"ts": start_ts + i * step, "funding_rate": r})
    return rows


class _DummyCtx:
    def __init__(self, equity: float = 1000.0) -> None:
        self._eq = Decimal(str(equity))

    def equity(self) -> Decimal:
        return self._eq


def _make_dummy_runner(*, max_leverage: str = "2.50", backend=None) -> SimpleNamespace:
    return SimpleNamespace(
        store=SimpleNamespace(
            get_intent=lambda _id: None,
            list_non_terminal_intents=lambda: [],
            list_intents=lambda **_k: [],
            get_daily_realized_pnl=lambda *_a, **_k: Decimal("0"),
            total_realized_pnl=lambda: Decimal("0"),
        ),
        config=SimpleNamespace(shadow_mode=True),
        policy=SimpleNamespace(
            max_leverage=Decimal(max_leverage),
            effective_daily_loss_quote=lambda _e: Decimal("500"),
            max_daily_loss_quote=Decimal("500"),
            max_open_positions=3,
        ),
        backend=backend if backend is not None else SimpleNamespace(),
    )


class TestETHStrategiesAndLifecycle(unittest.TestCase):
    def test_eth_a1_keltner_breakout_tilt_and_lifecycle(self) -> None:
        # 145 bars flat around 2000, then sharp breakout up
        closes = [2000.0 + (i % 3 - 1) * 4.0 for i in range(145)]
        closes += [2050.0, 2100.0, 2160.0, 2220.0, 2280.0]
        eth_4h = _make_bars(closes, symbol="ETH/USDT:USDT", tf="4h")
        btc_4h = _make_bars([40000.0] * len(closes), symbol="BTC/USDT:USDT", tf="4h")
        feed = CausalMarketFeed(
            {"4h": eth_4h},
            reference_bars_by_symbol={"BTC/USDT:USDT": {"4h": btc_4h}},
        )
        strat = ETHA1KeltAsymStrategy(feed=feed)
        latest = eth_4h[-1]
        snap = feed.snapshot_for_bar(latest, "4h")
        plan = strat.generate_entry(_DummyCtx(1000.0), latest, snap)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.sizing.side, Side.BUY)
        self.assertAlmostEqual(float(plan.sizing.ref_entry) * 0.82, float(plan.hard_sl), places=2)
        self.assertTrue(plan.meta["disable_trailing_stop"])
        self.assertTrue(plan.meta["ratio_strong"])

        # Rearm guard
        strat._last_exit_bar_ts = latest.ts
        self.assertIsNone(strat.generate_entry(_DummyCtx(1000.0), latest, snap))

        # Open position exit when close drops below EMA84
        closes_drop = closes + [1900.0]
        eth_4h_drop = _make_bars(closes_drop, symbol="ETH/USDT:USDT", tf="4h")
        feed2 = CausalMarketFeed({"4h": eth_4h_drop})
        snap2 = feed2.snapshot_for_bar(eth_4h_drop[-1], "4h")
        pos = SimpleNamespace(side="long", entry_price=Decimal("2280"), hard_sl=Decimal("1869.6"))
        act = strat.evaluate_open_position(_DummyCtx(1000.0), eth_4h_drop[-1], snap2, pos)
        self.assertIsInstance(act, PositionAction)
        self.assertIn(act.action, ("EXIT", "REVERSE"))

    def test_eth_track_c_crash_short_entry_and_ohlcv_lifecycle(self) -> None:
        c1d = [3000.0 - i * 5.0 for i in range(70)]
        btc_1d = [50000.0 + i * 20.0 for i in range(70)]
        start_ts = 1_704_067_200_000
        eth_1d = _make_bars(c1d, symbol="ETH/USDT:USDT", tf="1d", start_ts=start_ts)
        btc_1d_bars = _make_bars(btc_1d, symbol="BTC/USDT:USDT", tf="1d", start_ts=start_ts)

        n4 = 130
        c4 = [2650.0 + (i % 2) * 2.0 for i in range(n4 - 5)]
        o4 = [2650.0 for _ in range(n4 - 5)]
        h4 = [2655.0 for _ in range(n4 - 5)]
        l4 = [2645.0 for _ in range(n4 - 5)]
        for _ in range(5):
            prev_c = c4[-1]
            new_o = prev_c
            new_c = prev_c - 45.0
            o4.append(new_o)
            c4.append(new_c)
            h4.append(new_o + 5.0)
            l4.append(new_c - 5.0)

        start_4h = eth_1d[-1].ts + TF_MS["1d"] - n4 * TF_MS["4h"]
        eth_4h = _make_bars(
            c4, symbol="ETH/USDT:USDT", tf="4h", start_ts=start_4h,
            tbv_ratio=0.40, opens=o4, highs=h4, lows=l4,
        )
        feed = CausalMarketFeed(
            {"4h": eth_4h, "1d": eth_1d},
            reference_bars_by_symbol={"BTC/USDT:USDT": {"1d": btc_1d_bars}},
        )
        strat = ETHTrackCCrashShortStrategy(feed=feed)
        latest = eth_4h[-1]
        snap = feed.snapshot_for_bar(latest, "4h")
        plan = strat.generate_entry(_DummyCtx(1000.0), latest, snap)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.sizing.side, Side.SELL)
        self.assertEqual(plan.sizing.conviction_reasons[0], "CRASH_BD_SHORT")

        pos_be = SimpleNamespace(
            side="short",
            entry_price=Decimal("3200"),
            hard_sl=Decimal("3500"),
            opened_ts_ms=latest.ts - 12 * 3_600_000,
        )
        act_be = strat.evaluate_open_position(_DummyCtx(1000.0), latest, snap, pos_be)
        self.assertIsInstance(act_be, PositionAction)
        self.assertEqual(act_be.action, "UPDATE_SL")
        self.assertEqual(act_be.reason, "CRASH_BE_LOCK")
        self.assertAlmostEqual(float(act_be.new_stop_loss), 3200.0 * 0.996, places=2)

        pos_max = SimpleNamespace(
            side="short",
            entry_price=Decimal("3200"),
            hard_sl=Decimal("3500"),
            opened_ts_ms=latest.ts - 168 * 3_600_000,
        )
        act_max = strat.evaluate_open_position(_DummyCtx(1000.0), latest, snap, pos_max)
        self.assertEqual(act_max.action, "EXIT")
        self.assertEqual(act_max.reason, "CRASH_MAX_HOLD")

    def test_track_d_ofi_funding_entry_and_trailing(self) -> None:
        n = 210
        closes = [2000.0 + i * 2.0 for i in range(n)]
        eth_4h = _make_bars(closes, symbol="ETH/USDT:USDT", tf="4h", tbv_ratio=0.50)
        for i in range(n - 30, n):
            b = eth_4h[i]
            eth_4h[i] = Bar(
                ts=b.ts, open=b.open, high=b.high, low=b.low, close=b.close,
                volume=b.volume, symbol=b.symbol, timeframe=b.timeframe, closed=True,
                quote_volume=b.quote_volume, taker_buy_volume=Decimal("820.0"),
            )
        fr_rows = _make_funding_rows(
            90,
            start_ts=eth_4h[0].ts,
            rate_fn=lambda i: -0.0004 if i >= 85 else 0.0001,
        )
        feed = CausalMarketFeed({"4h": eth_4h}, funding_rows=fr_rows)
        strat = TrackDEthOfiFundStrategy(feed=feed)
        latest = eth_4h[-1]
        snap = feed.snapshot_for_bar(latest, "4h")
        plan = strat.generate_entry(_DummyCtx(1000.0), latest, snap)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.sizing.side, Side.BUY)
        self.assertEqual(plan.sizing.conviction_reasons[0], "LONG_SIG")


class TestETHCausalRouterAndBridge(unittest.TestCase):
    def test_warmup_causality_hysteresis_and_fast_path(self) -> None:
        d_short = _make_daily_bars([2000.0 + i * 5.0 for i in range(50)])
        router_short = ETHCausalRegimeRouter(daily_bars=d_short)
        dec_ts = int(datetime(2024, 3, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        dec = router_short.evaluate(dec_ts)
        self.assertEqual(dec.regime, RegimeState.NORMAL)
        self.assertEqual(dec.weights, ETH_ROUTED_ACD_WEIGHTS[RegimeState.NORMAL])

        bull_closes = [2000.0 * (1.005 ** i) for i in range(100)]
        d_bull = _make_daily_bars(bull_closes)
        router_bull = ETHCausalRegimeRouter(daily_bars=d_bull, min_dwell_days=7)
        dec_bull_ts = int(datetime(2024, 4, 20, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        dec_bull = router_bull.evaluate(dec_bull_ts)
        self.assertEqual(dec_bull.regime, RegimeState.TREND_BULL)
        self.assertEqual(dec_bull.weights, ETH_ROUTED_ACD_WEIGHTS[RegimeState.TREND_BULL])

        crash_closes = list(bull_closes[:90])
        for k in range(1, 11):
            crash_closes.append(crash_closes[-1] * (0.94 if k % 2 == 1 else 0.96))
        d_crash = _make_daily_bars(crash_closes)
        router_crash = ETHCausalRegimeRouter(daily_bars=d_crash, min_dwell_days=7)
        last_d = d_crash[-1].bar_date + timedelta(days=1)
        dec_crash_ts = int(datetime(last_d.year, last_d.month, last_d.day, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        dec_crash = router_crash.evaluate(dec_crash_ts)
        self.assertEqual(dec_crash.regime, RegimeState.BEAR_CRASH)
        self.assertTrue(dec_crash.diagnostics["fast_path_triggered"])
        self.assertEqual(dec_crash.weights, ETH_ROUTED_ACD_WEIGHTS[RegimeState.BEAR_CRASH])

    def test_causal_prefix_invariance_and_bridge_persistence(self) -> None:
        closes = [2000.0 * (1.004 ** i) for i in range(90)] + [2800.0 * (0.97 ** i) for i in range(30)]
        d_bars = _make_daily_bars(closes)
        prefix_bars = d_bars[:80]
        eval_date = d_bars[79].bar_date + timedelta(days=1)
        eval_ts = int(datetime(eval_date.year, eval_date.month, eval_date.day, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)

        r_full = ETHCausalRegimeRouter(daily_bars=d_bars)
        r_pref = ETHCausalRegimeRouter(daily_bars=prefix_bars)
        self.assertEqual(r_full.evaluate(eval_ts).regime, r_pref.evaluate(eval_ts).regime)
        self.assertEqual(r_full.evaluate(eval_ts).weights, r_pref.evaluate(eval_ts).weights)

        with tempfile.TemporaryDirectory() as td:
            snap_path = Path(td) / "eth_regime.json"
            bridge = LiveRegimeRouterBridge(
                daily_bars=d_bars,
                snapshot_path=snap_path,
                min_history_bars=61,
                symbol="ETH/USDT:USDT",
                routing_policy=ETH_ROUTED_ACD_POLICY,
                router_type="eth_causal_4state",
                min_dwell_days=7,
            )
            snap = bridge.refresh_if_due(eval_ts)
            self.assertTrue(snap_path.is_file())
            self.assertAlmostEqual(bridge.gross_budget_multiplier(), 1.0, places=6)
            bridge2 = LiveRegimeRouterBridge(
                daily_bars=d_bars,
                snapshot_path=snap_path,
                min_history_bars=61,
                symbol="ETH/USDT:USDT",
                routing_policy=ETH_ROUTED_ACD_POLICY,
                router_type="eth_causal",
                min_dwell_days=7,
            )
            self.assertEqual(bridge2.refresh_if_due(eval_ts).regime, snap.regime)


class TestETHDynamicLeverageAndSelfAudit(unittest.TestCase):
    def test_dynamic_leverage_eth25x_and_030_stop_cap(self) -> None:
        cfg = DynamicLeverageConfig(
            enable_vol_targeting=True,
            vol_lookback_days=20,
            vol_slow_lookback_days=60,
            trading_days_per_year=365,
            target_annual_vol=0.90,
            vol_mult_min=0.50,
            vol_mult_max=1.80,
            regime_vol_mult_max=None,
            max_strategy_leverage=2.50,
            max_gross_leverage=2.50,
            max_alloc_stop_risk_pct=0.30,
            dd_caution_enter_pct=26.0,
            dd_caution_exit_pct=20.0,
            dd_defensive_enter_pct=35.0,
            dd_defensive_exit_pct=28.0,
            dd_soft_halt_enter_pct=43.0,
            dd_soft_halt_exit_pct=35.0,
        )
        # Low-vol daily bars -> vol_mult hits 1.80
        low_vol_bars = _make_daily_bars([2000.0 + (i % 2) * 2.0 for i in range(70)])
        ctrl = DynamicLeverageController(low_vol_bars, config=cfg)
        last_d = low_vol_bars[-1].bar_date + timedelta(days=1)
        ts_ms = int(datetime(last_d.year, last_d.month, last_d.day, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        mult_res = ctrl.evaluate(ts_ms, total_equity=1000.0, regime="RANGE_CHOP")
        self.assertAlmostEqual(mult_res.vol_multiplier, 1.80, places=4)

        # ETH_A1 with cat_stop_pct=0.18 -> stop_risk_cap = 0.30 / 0.18 = 1.6667 (Audit Condition #1)
        prec = MarketPrecision(
            amount_step=Decimal("0.001"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            min_amount=Decimal("0.001"),
        )
        capped = ctrl.cap_entry_sizing(
            decision=mult_res,
            side=Side.BUY,
            entry_price=Decimal("2000"),
            hard_sl=Decimal("1640"),
            allocated_equity=Decimal("1000"),
            requested_leverage=Decimal("1.60"),
            precision=prec,
        )
        self.assertGreater(capped.effective_leverage, 1.55)
        self.assertLessEqual(capped.effective_leverage, 0.30 / 0.18 + 1e-6)

        # Extreme high-vol daily bars -> vol_mult hits floor 0.50
        hi_vol_bars = _make_daily_bars([2000.0 * (1.15 if i % 2 == 0 else 0.85) for i in range(70)])
        ctrl_hi = DynamicLeverageController(hi_vol_bars, config=cfg)
        mult_hi = ctrl_hi.evaluate(ts_ms, total_equity=1000.0, regime="NORMAL")
        self.assertAlmostEqual(mult_hi.vol_multiplier, 0.50, places=4)


class TestETHBTCReferenceFeedAndFallback(unittest.IsolatedAsyncioTestCase):
    def test_causal_feed_truncates_unclosed_ref_bars(self) -> None:
        eth_4h = _make_bars([2000.0 + i for i in range(10)], symbol="ETH/USDT:USDT", tf="4h")
        btc_4h = _make_bars([40000.0 + i for i in range(12)], symbol="BTC/USDT:USDT", tf="4h")
        feed = CausalMarketFeed(
            {"4h": eth_4h},
            reference_bars_by_symbol={"BTC/USDT:USDT": {"4h": btc_4h}},
        )
        snap = feed.snapshot_for_bar(eth_4h[5], "4h")
        ref = snap.reference_bars("BTC/USDT:USDT", "4h")
        self.assertEqual(len(ref), 6)
        self.assertEqual(ref[-1].ts, eth_4h[5].ts)

    async def test_multi_tf_reference_bars_via_shared_ohlcv_cache(self) -> None:
        """Verify A1 fetches BTC 4h and Track C fetches BTC 1d, reusing 43d46b7's _ohlcv_cache."""
        start_ts = 1_704_067_200_000
        n4 = 405
        n1d = 205
        eth_4h_rows = [[start_ts + i * TF_MS["4h"], 2000, 2010, 1990, 2000 + (i % 3), 1000, 600] for i in range(n4)]
        btc_4h_rows = [[start_ts + i * TF_MS["4h"], 40000, 40100, 39900, 40000, 1000, 500] for i in range(n4)]
        eth_1d_rows = [[start_ts + i * TF_MS["1d"], 2000, 2010, 1990, 2000, 10000, 5000] for i in range(n1d)]
        btc_1d_rows = [[start_ts + i * TF_MS["1d"], 40000, 40100, 39900, 40000, 10000, 5000] for i in range(n1d)]

        backend_calls: list[tuple[str, str, int]] = []

        class _MockBackend:
            async def fetch_ohlcv(self, symbol: str, timeframe: str = "4h", limit: int = 200):
                backend_calls.append((symbol, timeframe, limit))
                if symbol == "BTC/USDT:USDT" and timeframe == "4h":
                    return btc_4h_rows
                if symbol == "BTC/USDT:USDT" and timeframe == "1d":
                    return btc_1d_rows
                if timeframe == "1d":
                    return eth_1d_rows
                return eth_4h_rows

            async def fetch_ohlcv_extended(self, symbol: str, timeframe: str = "4h", limit: int = 200):
                return await self.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

        shared_cache: dict = {}
        runner = _make_dummy_runner(backend=_MockBackend())
        now_ms = eth_4h_rows[-1][0] + TF_MS["4h"] + 1000

        sc_a1 = StrategyScanner(
            StrategyScannerConfig(
                strategy_id="ETH_A1_KELT_ASYM",
                strategy_name="ETH_4h_Asym_Keltner_EthBtcTilt_TailCap",
                symbol="ETH/USDT:USDT",
                kline_limit=400,
                enable_funding=False,
            ),
            balance_fn=lambda _c: Decimal("1000"),
            ohlcv_cache=shared_cache,
        )
        self.assertEqual(sc_a1._reference_symbols, ("BTC/USDT:USDT",))
        self.assertEqual(sc_a1._reference_timeframes, ("4h",))

        res_a1 = await sc_a1.scan_and_submit(runner, now_ms=now_ms)
        self.assertNotEqual(res_a1.status, "error")
        btc_4h_calls = [c for c in backend_calls if c[0] == "BTC/USDT:USDT" and c[1] == "4h"]
        self.assertEqual(len(btc_4h_calls), 1)
        self.assertEqual(btc_4h_calls[0][2], 400)

        # Second A1 scanner sharing _ohlcv_cache in same 4h bucket must NOT re-fetch BTC 4h
        sc_a1_dup = StrategyScanner(
            StrategyScannerConfig(
                strategy_id="ETH_A1_KELT_ASYM",
                strategy_name="ETH_4h_Asym_Keltner_EthBtcTilt_TailCap",
                symbol="ETH/USDT:USDT",
                kline_limit=400,
                enable_funding=False,
            ),
            balance_fn=lambda _c: Decimal("1000"),
            ohlcv_cache=shared_cache,
        )
        await sc_a1_dup.scan_and_submit(runner, now_ms=now_ms)
        self.assertEqual(len([c for c in backend_calls if c[0] == "BTC/USDT:USDT" and c[1] == "4h"]), 1)

        # Track C must fetch BTC 1d reference bars (not 4h)
        sc_c = StrategyScanner(
            StrategyScannerConfig(
                strategy_id="ETH_TRACK_C_CRASH_SHORT",
                strategy_name="ETH_Crash_Cascade_Short",
                symbol="ETH/USDT:USDT",
                kline_limit=200,
                enable_funding=False,
            ),
            balance_fn=lambda _c: Decimal("1000"),
            ohlcv_cache=shared_cache,
        )
        self.assertEqual(sc_c._reference_symbols, ("BTC/USDT:USDT",))
        self.assertEqual(sc_c._reference_timeframes, ("1d",))
        res_c = await sc_c.scan_and_submit(runner, now_ms=now_ms)
        self.assertNotEqual(res_c.status, "error")
        btc_1d_calls = [c for c in backend_calls if c[0] == "BTC/USDT:USDT" and c[1] == "1d"]
        self.assertEqual(len(btc_1d_calls), 1)

    def test_missing_btc_reference_fallback_behavior(self) -> None:
        closes = [2000.0] * 145 + [2060.0, 2120.0, 2180.0, 2240.0, 2300.0]
        eth_4h = _make_bars(closes, symbol="ETH/USDT:USDT", tf="4h")
        feed = CausalMarketFeed({"4h": eth_4h})
        strat_a1 = ETHA1KeltAsymStrategy(feed=feed)
        snap = feed.snapshot_for_bar(eth_4h[-1], "4h")
        plan = strat_a1.generate_entry(_DummyCtx(1000.0), eth_4h[-1], snap)
        self.assertIsNotNone(plan)
        self.assertIsNone(plan.meta["ratio_strong"])

        eth_1d = _make_bars([3000.0 - i * 5.0 for i in range(70)], symbol="ETH/USDT:USDT", tf="1d")
        feed_c = CausalMarketFeed({"4h": eth_4h, "1d": eth_1d})
        strat_c = ETHTrackCCrashShortStrategy(feed=feed_c)
        self.assertFalse(strat_c._is_eth_btc_weak(feed_c.snapshot_for_bar(eth_4h[-1], "4h"), eth_1d))


class TestTakerBuyVolumeAndFundingFailClosed(unittest.IsolatedAsyncioTestCase):
    async def test_tbv_missing_blocks_flat_entry_but_penetrates_open_position(self) -> None:
        n = 150
        start_ts = 1_704_067_200_000
        eth_rows_no_tbv = [
            [start_ts + i * TF_MS["4h"], 2500.0, 2510.0, 2490.0, 2500.0, 1000.0, None]
            for i in range(n)
        ]
        eth_1d_rows = [
            [start_ts + i * TF_MS["1d"], 2500.0, 2510.0, 2490.0, 2500.0, 10000.0]
            for i in range(70)
        ]

        def ohlcv_no_tbv(sym: str, tf: str, limit: int):
            return eth_1d_rows if tf == "1d" else eth_rows_no_tbv

        with tempfile.TemporaryDirectory() as td:
            vl = PersistentVirtualLedger(
                state_path=Path(td) / "vl.json",
                symbol="ETH/USDT:USDT",
                account_id="eth_perp_prod",
                strategy_ids=ETH_STRATEGY_IDS,
            )
            d_bars = _make_daily_bars([2500.0] * 70)
            rb = LiveRegimeRouterBridge(
                daily_bars=d_bars,
                snapshot_path=Path(td) / "snap.json",
                min_history_bars=61,
                symbol="ETH/USDT:USDT",
                routing_policy=ETH_ROUTED_ACD_POLICY,
                router_type="eth_causal_4state",
            )
            now_ms = eth_rows_no_tbv[-1][0] + TF_MS["4h"] + 1000
            rb.refresh_if_due(now_ms)

            scanner = StrategyScanner(
                StrategyScannerConfig(
                    strategy_name="ETH_Crash_Cascade_Short",
                    symbol="ETH/USDT:USDT",
                    kline_limit=150,
                    enable_funding=False,
                ),
                ohlcv_fn=ohlcv_no_tbv,
                balance_fn=lambda _c: Decimal("1000"),
                regime_bridge=rb,
                virtual_ledger=vl,
            )
            runner = _make_dummy_runner()
            res_flat = await scanner.scan_and_submit(runner, now_ms=now_ms)
            self.assertEqual(res_flat.status, "data_degraded_skip")
            snap_after = rb.snapshot
            self.assertEqual(snap_after.weights.get("ETH_TRACK_C_CRASH_SHORT"), 0.0)
            self.assertAlmostEqual(sum(snap_after.weights.values()), 1.0, places=5)

            # Open position MUST penetrate to evaluate_open_position() under D1
            scanner._last_eval_bar_ts = None
            scanner._last_scan_ts_ms = None
            from exbot.intent import IntentStatus

            async def _stub_force_exit(*_a, **_kw):
                return SimpleNamespace(status=IntentStatus.CLOSED)

            runner.force_exit_intent = _stub_force_exit
            vl.record_fill(
                "ETH_TRACK_C_CRASH_SHORT",
                signed_qty=Decimal("-1.0"),
                price=Decimal("2600"),
                symbol="ETH/USDT:USDT",
                leverage=Decimal("1.35"),
                hard_sl=Decimal("2800"),
                intent_id="eth_tbv_open_1",
                ts_ms=eth_rows_no_tbv[-1][0] - 168 * 3_600_000,
            )
            res_open = await scanner.scan_and_submit(runner, now_ms=now_ms)
            self.assertNotEqual(res_open.status, "data_degraded_skip")
            self.assertEqual(res_open.status, "position_exited")
            self.assertEqual(res_open.detail, "CRASH_MAX_HOLD")

    async def test_track_d_funding_stale_blocks_flat_entry_but_penetrates_open_position(self) -> None:
        """D1 + P0-5: TRACK_D_ETH_OFI_FUND funding stale blocks flat entry, penetrates open pos."""
        n = 250
        start_ts = 1_704_067_200_000
        eth_rows = [
            [start_ts + i * TF_MS["4h"], 2500.0 + i * 0.5, 2510.0 + i * 0.5, 2490.0 + i * 0.5, 2500.0 + i * 0.5, 1000.0, 560.0]
            for i in range(n)
        ]
        now_ms = eth_rows[-1][0] + TF_MS["4h"] + 1000
        # Stale funding: last row is > 48h old (> 16h funding_stale_max_hours)
        stale_funding = _make_funding_rows(50, start_ts=start_ts)

        def ohlcv_ok(sym: str, tf: str, limit: int):
            return eth_rows

        async def funding_stale_fn(sym: str, limit: int = 90):
            return stale_funding

        with tempfile.TemporaryDirectory() as td:
            vl = PersistentVirtualLedger(
                state_path=Path(td) / "vl.json",
                symbol="ETH/USDT:USDT",
                account_id="eth_perp_prod",
                strategy_ids=ETH_STRATEGY_IDS,
            )
            d_bars = _make_daily_bars([2500.0] * 70)
            rb = LiveRegimeRouterBridge(
                daily_bars=d_bars,
                snapshot_path=Path(td) / "snap.json",
                min_history_bars=61,
                symbol="ETH/USDT:USDT",
                routing_policy=ETH_ROUTED_ACD_POLICY,
                router_type="eth_causal_4state",
            )
            rb.refresh_if_due(now_ms)

            scanner = StrategyScanner(
                StrategyScannerConfig(
                    strategy_id="TRACK_D_ETH_OFI_FUND",
                    strategy_name="ETH_Orderflow_Funding_Crowding",
                    symbol="ETH/USDT:USDT",
                    kline_limit=250,
                    enable_funding=True,
                ),
                ohlcv_fn=ohlcv_ok,
                balance_fn=lambda _c: Decimal("1000"),
                regime_bridge=rb,
                virtual_ledger=vl,
            )
            runner = _make_dummy_runner(
                backend=SimpleNamespace(fetch_funding_rate_history=funding_stale_fn)
            )

            # 1) Flat -> fail-closed data_degraded_skip
            res_flat = await scanner.scan_and_submit(runner, now_ms=now_ms)
            self.assertEqual(res_flat.status, "data_degraded_skip")
            self.assertIn("funding", str(res_flat.detail))

            # 2) Open position -> MUST penetrate to evaluate_open_position() under D1
            scanner._last_eval_bar_ts = None
            scanner._last_scan_ts_ms = None
            vl.record_fill(
                "TRACK_D_ETH_OFI_FUND",
                signed_qty=Decimal("1.0"),
                price=Decimal("2500"),
                symbol="ETH/USDT:USDT",
                leverage=Decimal("1.0"),
                hard_sl=Decimal("2300"),
                ts_ms=eth_rows[-10][0],
            )
            res_open = await scanner.scan_and_submit(runner, now_ms=now_ms)
            self.assertNotEqual(res_open.status, "data_degraded_skip")
            self.assertIn(
                res_open.status,
                ("already_in_position", "sl_updated", "sl_update_skipped", "position_exited", "exit_pending"),
            )


class TestETHYAMLAndMultiAssetIsolation(unittest.TestCase):
    def test_load_canonical_btc_eth_joint_v45_yaml_and_multi_asset_isolation(self) -> None:
        joint_yaml = REPO_ROOT / "configs" / "examples" / "btc_eth_joint_single_account_v45.yaml"
        self.assertTrue(joint_yaml.is_file(), f"Missing {joint_yaml}")
        cfg = yaml.safe_load(joint_yaml.read_text(encoding="utf-8"))
        for aid, ainfo in cfg["accounts"].items():
            pol = ainfo["policy"]
            for forbidden in (
                "max_account_gross_leverage",
                "max_symbol_gross_leverage",
                "correlated_group_max_leverage",
            ):
                self.assertNotIn(forbidden, pol, f"{joint_yaml.name}:{aid} must omit {forbidden}")

        joint_pol = cfg["accounts"]["btc_eth_joint_prod"]["policy"]
        self.assertEqual(str(joint_pol["max_single_risk_pct"]), "0.30")
        self.assertAlmostEqual(float(joint_pol["max_leverage"]), 3.00, places=4)
        self.assertFalse(bool(joint_pol["allow_live"]))

        reg = AssetProfileRegistry.from_config(cfg.get("asset_profiles"))
        eth_prof = reg.resolve("ETH/USDT:USDT")
        self.assertEqual(eth_prof.trading_days_per_year, 365)
        self.assertEqual(eth_prof.session_mode.value, "24x7")
        self.assertEqual(eth_prof.correlation_group, "crypto_major")
        self.assertEqual(eth_prof.min_history_bars, 61)
        self.assertAlmostEqual(eth_prof.target_annual_vol, 0.90, places=4)

        audit_cfg = build_audit_config(eth_prof)
        self.assertAlmostEqual(audit_cfg.baseline_daily_std, 0.02253, places=5)
        self.assertAlmostEqual(audit_cfg.dd_warn_pct, 22.9, places=2)
        self.assertAlmostEqual(audit_cfg.dd_recovery_pct, 17.9, places=2)
        self.assertAlmostEqual(audit_cfg.dd_protect_pct, 46.0, places=2)
        self.assertEqual(audit_cfg.max_underwater_days_warn, 350)
        self.assertAlmostEqual(audit_cfg.cusum_allowance_sigma, 0.10, places=2)
        self.assertAlmostEqual(audit_cfg.cusum_warn_sigma, 7.46, places=2)
        self.assertAlmostEqual(audit_cfg.cusum_protect_sigma, 10.66, places=2)
        self.assertAlmostEqual(audit_cfg.cusum_recovery_sigma, 3.36, places=2)

        with tempfile.TemporaryDirectory() as td:
            cfg_copy = json.loads(json.dumps(cfg))
            cfg_copy["routing_v32"]["snapshot_path"] = str(Path(td) / "snap_{account_id}.json")
            cfg_copy["routing_v32"]["virtual_ledger_path"] = str(Path(td) / "vl_{account_id}.json")
            eth_rb, _eth_vl, eth_lc = build_routing_v32_components(
                cfg_copy,
                account_id="btc_eth_joint_prod",
                symbol="ETH/USDT:USDT",
                multi_symbol_scoped=True,
            )
            self.assertIsNotNone(eth_rb)
            self.assertEqual(eth_rb.router_type, "eth_causal_4state")
            self.assertIsNotNone(eth_lc)
            self.assertAlmostEqual(eth_lc.config.vol_mult_min, 0.50, places=4)
            self.assertAlmostEqual(eth_lc.config.vol_mult_max, 1.80, places=4)
            self.assertAlmostEqual(eth_lc.config.max_strategy_leverage, 2.50, places=4)
            self.assertAlmostEqual(eth_lc.config.max_gross_leverage, 2.50, places=4)
            self.assertAlmostEqual(eth_lc.config.target_annual_vol, 0.90, places=4)
            self.assertAlmostEqual(eth_lc.config.max_alloc_stop_risk_pct, 0.30, places=4)
            self.assertAlmostEqual(eth_lc.config.dd_caution_enter_pct, 26.0, places=2)
            self.assertAlmostEqual(eth_lc.config.dd_defensive_enter_pct, 35.0, places=2)
            self.assertAlmostEqual(eth_lc.config.dd_soft_halt_enter_pct, 43.0, places=2)
            self.assertIsNone(eth_lc.config.regime_vol_mult_max)

            btc_rb, _bvl, btc_lc = build_routing_v32_components(
                cfg_copy, account_id="btc_eth_joint_prod", symbol="BTC/USDT:USDT", multi_symbol_scoped=True
            )
            self.assertEqual(btc_rb.router_type, "btc_causal_3state")
            self.assertAlmostEqual(btc_lc.config.max_alloc_stop_risk_pct, 0.15, places=4)

            # Inline multi-asset isolation fixture verifying SOXL 0.12 cap remains isolated
            soxl_inline_cfg = {
                "routing_v32": {
                    "enabled": True,
                    "enabled_accounts": ["soxl_perp_prod"],
                    "snapshot_path": str(Path(td) / "soxl_snap.json"),
                    "virtual_ledger_path": str(Path(td) / "soxl_vl.json"),
                    "by_symbol": {
                        "SOXL/USDT:USDT": {
                            "router_type": "soxl_dir_v1",
                            "dynamic_leverage": {
                                "enable_vol_targeting": False,
                                "max_alloc_stop_risk_pct": 0.12,
                                "max_same_dir_net_leverage": 1.80,
                            },
                        }
                    },
                }
            }
            soxl_rb, _svl, soxl_lc = build_routing_v32_components(
                soxl_inline_cfg, account_id="soxl_perp_prod", symbol="SOXL/USDT:USDT", multi_symbol_scoped=True
            )
            self.assertEqual(soxl_rb.router_type, "soxl_dir_v1")
            self.assertAlmostEqual(soxl_lc.config.max_alloc_stop_risk_pct, 0.12, places=4)

        for cid in ETH_STRATEGY_IDS:
            self.assertIn(cid, DEFAULT_STRATEGY_REGISTRY)
        for sname in ETH_STRATEGY_REGISTRY:
            self.assertIn(sname, DEFAULT_STRATEGY_REGISTRY)


if __name__ == "__main__":
    unittest.main()
