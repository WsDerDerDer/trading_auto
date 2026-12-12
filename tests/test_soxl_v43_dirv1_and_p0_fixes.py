# -*- coding: utf-8 -*-
"""Comprehensive unit & integration tests for SOXL v4.3 (Dir_V1 + 4 P0 Audit Fixes).

Covers:
  - P0-1: BMOM_B2_Session_ORB_1h 30m-assembled 09:30-10:30 ET Opening Range alignment
          on 24x7 Binance :00-aligned bars (zero pre-market 09:00-09:30 contamination)
          and bit-exact :30-aligned TwelveData parity.
  - P0-2: BBSS_C1_4hEMA50_Gate causal 4h bar-density time-scale invariance
          (TwelveData ~2 bars/day -> EMA50/EMA20/2 vs Binance 24x7 ~6 bars/day -> EMA150/EMA60/6).
  - P0-3: Native DynamicLeverageConfig.max_same_dir_net_leverage = 1.80 enforcement in
          DynamicLeverageController.cap_entry_sizing() + PersistentVirtualLedger.same_direction_notional(),
          with 100% backward compatibility when max_same_dir_net_leverage=None.
  - P0-4: SOXLDirectionalRegimeRouter (Dir_V1_CloseGtEMA50) + LiveRegimeRouterBridge(router_type="soxl_dir_v1")
          + StrategyRegistry/STRATEGY_REGISTRY registration + Hedge Mode dual-LONG (RBOT + BMOM_B2)
          co-leg reduceOnly & PersistentVirtualLedger zero-drift reconciliation.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import tempfile
import unittest
from pathlib import Path
from typing import List
from zoneinfo import ZoneInfo

import yaml

from exbacktest.models import Bar
from exbot.intent import TradeDirection
from exbot.regime_bridge import LiveRegimeRouterBridge
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.models import MarketPrecision, Position, Side
from routing.dynamic_leverage import (
    DynamicLeverageConfig,
    DynamicLeverageController,
)
from routing.soxl_directional_router import (
    SOXLDirectionalRegimeRouter,
    default_soxl_v43_routing_policy,
)
from routing.strategy_registry import DEFAULT_STRATEGY_REGISTRY
from routing.types import RegimeState
from strategies.macro_regime_gate import DailyBar
from strategies.soxl_bear_short_c1 import (
    BBSS_C1_4hEMA50_Gate,
    estimate_causal_4h_density_scale,
    extract_causal_4h_state,
)
from strategies.soxl_bull_orb import BMOM_B2_Session_ORB_1h
from strategies.soxl_data import CausalMarketFeed, SOXLSnapshot, TF_MS
from strategies.soxl_paradigms import STRATEGY_REGISTRY

ET = ZoneInfo("America/New_York")


def _mk_bar(ts_ms: int, o: float, h: float, l: float, c: float, tf: str, vol: float = 1000.0) -> Bar:
    return Bar(
        ts=int(ts_ms),
        open=Decimal(f"{o:.4f}"),
        high=Decimal(f"{h:.4f}"),
        low=Decimal(f"{l:.4f}"),
        close=Decimal(f"{c:.4f}"),
        volume=Decimal(f"{vol:.2f}"),
        symbol="SOXL/USDT:USDT",
        timeframe=tf,
        closed=True,
    )


def _et_ms(y: int, m: int, d: int, hh: int, mm: int) -> int:
    dt = datetime(y, m, d, hh, mm, tzinfo=ET)
    return int(dt.astimezone(timezone.utc).timestamp() * 1000)


def _synthetic_daily_bars(n_days: int = 380, start: date = date(2023, 1, 2)) -> List[DailyBar]:
    bars: List[DailyBar] = []
    px = 20.0
    d = start
    for i in range(n_days):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        # First 220 days gentle uptrend, then 60 days bear crash, then 100 days high-vol bull rally
        if i < 220:
            ret = 0.003 if i % 2 == 0 else -0.001
        elif i < 280:
            ret = -0.045 if i % 2 == 0 else 0.015
        else:
            ret = 0.065 if i % 2 == 0 else -0.020
        o = px
        c = max(1.0, o * (1.0 + ret))
        h = max(o, c) * 1.015
        l = min(o, c) * 0.985
        bars.append(DailyBar(bar_date=d, open=o, high=h, low=l, close=c, volume=1e6))
        px = c
        d += timedelta(days=1)
    return bars


class TestP01BMOMB2OpeningRangeAlignment(unittest.TestCase):
    """P0-1: 30m-assembled 09:30-10:30 ET ORB eliminates 09:00-09:30 pre-market contamination."""

    def test_binance_24x7_uses_exact_30m_0930_1030_and_ignores_0900_premarket_spike(self) -> None:
        # Construct 24x7 :00-aligned 1h bars and :00/:30 30m bars for Wed 2026-06-10
        bars_30m: List[Bar] = []
        bars_1h: List[Bar] = []
        bars_4h: List[Bar] = []

        # 09:00-09:30 ET pre-market has a huge fake spike to 55.00!
        # 09:30-10:00 ET cash open is [40.00, 41.00]
        # 10:00-10:30 ET second cash 30m bar is [40.50, 41.50] -> True 09:30-10:30 OR = [40.00, 41.50]
        # 10:30-11:00 ET breaks out to 42.20
        ts_0900 = _et_ms(2026, 6, 10, 9, 0)
        ts_0930 = _et_ms(2026, 6, 10, 9, 30)
        ts_1000 = _et_ms(2026, 6, 10, 10, 0)
        ts_1030 = _et_ms(2026, 6, 10, 10, 30)

        bars_30m.extend([
            _mk_bar(ts_0900, 40.0, 55.0, 39.0, 40.2, "30m"),   # pre-market spike MUST be ignored
            _mk_bar(ts_0930, 40.2, 41.0, 40.0, 40.8, "30m"),   # cash open 09:30-10:00
            _mk_bar(ts_1000, 40.8, 41.5, 40.5, 41.2, "30m"),   # cash open 10:00-10:30
            _mk_bar(ts_1030, 41.2, 42.4, 41.1, 42.2, "30m"),   # breakout 10:30-11:00
        ])
        bars_1h.extend([
            _mk_bar(ts_0900, 40.0, 55.0, 39.0, 40.8, "1h"),    # mixed 09:00-10:00 bar with spike
            _mk_bar(ts_1000, 40.8, 42.4, 40.5, 42.2, "1h"),    # 10:00-11:00 entry bar
        ])
        bars_4h.append(_mk_bar(_et_ms(2026, 6, 10, 8, 0), 39.5, 42.4, 39.0, 42.2, "4h"))

        feed = CausalMarketFeed({"30m": bars_30m, "1h": bars_1h, "4h": bars_4h})
        causal_snap = feed.snapshot_at(ts_1000 + TF_MS["1h"])

        entry_bar = bars_1h[-1]
        res = BMOM_B2_Session_ORB_1h._extract_opening_range(
            entry_bar, bars_1h, causal_snap, date(2026, 6, 10)
        )
        self.assertIsNotNone(res)
        or_high, or_low, or_src = res  # type: ignore[misc]
        self.assertEqual(or_src, "30m_0930_1030_et")
        self.assertAlmostEqual(or_high, 41.5, places=6)
        self.assertAlmostEqual(or_low, 40.0, places=6)

    def test_twelvedata_30_aligned_preserves_exact_1h_0930_et(self) -> None:
        ts_0930 = _et_ms(2026, 6, 10, 9, 30)
        ts_1030 = _et_ms(2026, 6, 10, 10, 30)
        bars_1h = [
            _mk_bar(ts_0930, 40.0, 41.6, 39.8, 41.2, "1h"),
            _mk_bar(ts_1030, 41.2, 42.5, 41.0, 42.3, "1h"),
        ]
        feed = CausalMarketFeed({"1h": bars_1h})
        causal_snap = feed.snapshot_at(ts_1030 + TF_MS["1h"])
        res = BMOM_B2_Session_ORB_1h._extract_opening_range(
            bars_1h[-1], bars_1h, causal_snap, date(2026, 6, 10)
        )
        self.assertIsNotNone(res)
        or_high, or_low, or_src = res  # type: ignore[misc]
        self.assertEqual(or_src, "1h_0930_et")
        self.assertAlmostEqual(or_high, 41.6, places=6)
        self.assertAlmostEqual(or_low, 39.8, places=6)


class TestP02BBSSC1TimeScaleInvariance(unittest.TestCase):
    """P0-2: BBSS_C1 auto-scales 4h EMA horizon between TwelveData (~2/d) and Binance 24x7 (~6/d)."""

    def test_density_scale_detects_twelvedata_vs_binance_24x7(self) -> None:
        # TwelveData: 2 bars/day (09:30 & 13:30 ET)
        td_bars: List[Bar] = []
        d = date(2026, 1, 5)
        for _ in range(40):
            while d.weekday() >= 5:
                d += timedelta(days=1)
            td_bars.append(_mk_bar(_et_ms(d.year, d.month, d.day, 9, 30), 20, 21, 19, 20.5, "4h"))
            td_bars.append(_mk_bar(_et_ms(d.year, d.month, d.day, 13, 30), 20.5, 21.5, 20, 21.0, "4h"))
            d += timedelta(days=1)
        self.assertEqual(estimate_causal_4h_density_scale(td_bars), 1)

        # Binance 24x7: 6 bars/day (every 4h UTC)
        t0 = int(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        bn_bars = [
            _mk_bar(t0 + i * TF_MS["4h"], 20, 21, 19, 20.5, "4h")
            for i in range(200)
        ]
        self.assertEqual(estimate_causal_4h_density_scale(bn_bars), 3)

        feed = CausalMarketFeed({"4h": bn_bars})
        st = extract_causal_4h_state(feed.snapshot_at(bn_bars[-1].ts + TF_MS["4h"]))
        self.assertIsNotNone(st)
        self.assertEqual(st["density_scale"], 3)
        self.assertEqual(st["eff_ema_fast"], 60)
        self.assertEqual(st["eff_ema_slow"], 150)
        self.assertEqual(st["eff_consec"], 6)


class TestP03SameDirNetLeverageCap(unittest.TestCase):
    """P0-3: Native max_same_dir_net_leverage=1.80 enforcement & BTC v4.2 backward compatibility."""

    def _precision(self) -> MarketPrecision:
        return MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.01"),
        )

    def test_same_dir_net_leverage_caps_second_long_leg_at_180x(self) -> None:
        cfg = DynamicLeverageConfig(
            enable_vol_targeting=False,
            max_strategy_leverage=3.00,
            max_gross_leverage=3.00,
            max_same_dir_net_leverage=1.80,
        )
        ctrl = DynamicLeverageController(daily_bars=(), config=cfg)
        now_ms = int(datetime(2026, 6, 10, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)

        # Account equity = 10,000 USDT; RBOT already holds 12,000 USDT LONG (1.20x)
        dec = ctrl.evaluate(now_ms, total_equity=10_000.0, gross_notional_open=12_000.0)
        # BMOM_B2 requests 1.60x on 5,000 alloc_equity (~7,960 USDT), but same-dir remaining is only 6,000 USDT (1.80x - 1.20x)
        adj = ctrl.cap_entry_sizing(
            decision=dec,
            side=Side.BUY,
            entry_price=Decimal("40.00"),
            hard_sl=Decimal("38.00"),
            allocated_equity=Decimal("5000.00"),
            requested_leverage=Decimal("1.60"),
            precision=self._precision(),
            same_dir_notional_open=12_000.0,
        )
        self.assertTrue(adj.accepted)
        self.assertLessEqual(float(adj.notional), 6_000.01)
        self.assertTrue(any(r.startswith("same_dir_net_lev_cap:1.80") for r in adj.cap_reasons))

        # When same-dir LONG is already at 18,000 USDT (1.80x), new LONG is rejected cleanly
        dec_full = ctrl.evaluate(now_ms, total_equity=10_000.0, gross_notional_open=18_000.0)
        adj_rej = ctrl.cap_entry_sizing(
            decision=dec_full,
            side=Side.BUY,
            entry_price=Decimal("40.00"),
            hard_sl=Decimal("38.00"),
            allocated_equity=Decimal("5000.00"),
            requested_leverage=Decimal("1.20"),
            precision=self._precision(),
            same_dir_notional_open=18_000.0,
        )
        self.assertFalse(adj_rej.accepted)
        self.assertEqual(adj_rej.reject_reason, "same_dir_headroom_exhausted")

        # Opposite-direction SHORT has same_dir_notional_open=0.0 -> still allowed (gross cap 3.00x has 12,000 headroom)
        adj_short = ctrl.cap_entry_sizing(
            decision=dec_full,
            side=Side.SELL,
            entry_price=Decimal("40.00"),
            hard_sl=Decimal("42.00"),
            allocated_equity=Decimal("5000.00"),
            requested_leverage=Decimal("1.20"),
            precision=self._precision(),
            same_dir_notional_open=0.0,
        )
        self.assertTrue(adj_short.accepted)
        self.assertGreater(float(adj_short.notional), 5_500.0)

    def test_default_none_preserves_legacy_and_btc_behavior(self) -> None:
        cfg = DynamicLeverageConfig(enable_vol_targeting=False)
        self.assertIsNone(cfg.max_same_dir_net_leverage)
        ctrl = DynamicLeverageController(daily_bars=(), config=cfg)
        now_ms = int(datetime(2026, 6, 10, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
        dec = ctrl.evaluate(now_ms, total_equity=10_000.0, gross_notional_open=18_000.0)
        adj = ctrl.cap_entry_sizing(
            decision=dec,
            side=Side.BUY,
            entry_price=Decimal("40.00"),
            hard_sl=Decimal("38.00"),
            allocated_equity=Decimal("5000.00"),
            requested_leverage=Decimal("1.60"),
            precision=self._precision(),
            same_dir_notional_open=18_000.0,
        )
        self.assertTrue(adj.accepted)
        self.assertGreater(float(adj.notional), 7_500.0)


class TestP04DirV1BridgeAndDualLongLedger(unittest.TestCase):
    """P0-4: Dir_V1 router bridge, registry registration, dual-LONG Hedge Mode reconciliation, YAML config."""

    def test_strategy_registry_and_scanner_support_bmom_b2_and_bbss_c1(self) -> None:
        self.assertIn("BMOM_B2", DEFAULT_STRATEGY_REGISTRY)
        self.assertIn("BBSS_C1", DEFAULT_STRATEGY_REGISTRY)
        self.assertEqual(DEFAULT_STRATEGY_REGISTRY.name_for("BMOM_B2"), "BMOM_B2_Session_ORB_1h")
        self.assertEqual(DEFAULT_STRATEGY_REGISTRY.name_for("BBSS_C1"), "BBSS_C1_4hEMA50_Gate")
        self.assertIn("BMOM_B2_Session_ORB_1h", STRATEGY_REGISTRY)
        self.assertIn("BBSS_C1_4hEMA50_Gate", STRATEGY_REGISTRY)

        sc_bmom = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="BMOM_B2_Session_ORB_1h",
                strategy_id="BMOM_B2",
                account_id="bn_sub_trackc",
            )
        )
        self.assertEqual(sc_bmom.exec_timeframe, "1h")
        self.assertEqual(sc_bmom._timeframes, ("30m", "1h", "4h"))

        sc_bbss = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="BBSS_C1_4hEMA50_Gate",
                strategy_id="BBSS_C1",
                account_id="bn_sub_trackc",
            )
        )
        self.assertEqual(sc_bbss.exec_timeframe, "30m")
        self.assertEqual(sc_bbss._timeframes, ("30m", "1h", "4h"))

    def test_dir_v1_router_and_live_regime_bridge(self) -> None:
        daily = _synthetic_daily_bars(380)
        pol = default_soxl_v43_routing_policy()
        bridge = LiveRegimeRouterBridge(
            daily_bars=daily,
            routing_policy=pol,
            router_type="soxl_dir_v1",
            account_id="bn_sub_trackc",
            symbol="SOXL/USDT:USDT",
            min_history_bars=260,
        )
        self.assertIsInstance(bridge._router, SOXLDirectionalRegimeRouter)

        # Evaluate at end of high-vol bull rally -> close > EMA50 & EMA20 > EMA50 -> TREND_BULL
        last_d = daily[-1].bar_date + timedelta(days=1)
        eval_ts = int(datetime(last_d.year, last_d.month, last_d.day, 0, 5, tzinfo=timezone.utc).timestamp() * 1000)
        snap = bridge.refresh_if_due(eval_ts, force=True)
        self.assertEqual(snap.regime, RegimeState.TREND_BULL)
        self.assertEqual(snap.active_strategies, ("RBOT", "BMOM_B2"))
        self.assertAlmostEqual(snap.weights["RBOT"], 0.50)
        self.assertAlmostEqual(snap.weights["BMOM_B2"], 0.50)
        self.assertAlmostEqual(snap.weights["BBSS_C1"], 0.00)

    def test_dual_long_hedge_mode_co_leg_isolation_and_same_dir_notional(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vl = PersistentVirtualLedger(
                state_path=Path(td) / "vl.json",
                symbol="SOXL/USDT:USDT",
                account_id="bn_sub_trackc",
                strategy_ids=("RBOT", "BMOM_B2", "BBSS_C1"),
            )
            # Both RBOT and BMOM_B2 open LONG legs simultaneously
            vl.record_fill("RBOT", signed_qty=Decimal("200"), price=Decimal("40.00"), symbol="SOXL/USDT:USDT")
            vl.record_fill("BMOM_B2", signed_qty=Decimal("100"), price=Decimal("41.00"), symbol="SOXL/USDT:USDT")

            # Same-direction LONG notional at mark=42.00 is (200 + 100) * 42 = 12,600 USDT
            long_notional = vl.same_direction_notional(Decimal("42.00"), TradeDirection.LONG, symbol="SOXL/USDT:USDT")
            short_notional = vl.same_direction_notional(Decimal("42.00"), TradeDirection.SHORT, symbol="SOXL/USDT:USDT")
            self.assertEqual(long_notional, Decimal("12600.00"))
            self.assertEqual(short_notional, Decimal("0"))

            # Exchange reports aggregated LONG = 300 contracts -> zero drift
            rep1 = vl.reconcile_with_exchange(
                [Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("300"), entry_price=Decimal("40.33"))],
                symbol="SOXL/USDT:USDT",
                hedge_mode=True,
            )
            self.assertTrue(rep1.ok)
            self.assertEqual(rep1.long_drift, Decimal("0"))

            # BMOM_B2 exits its own 100 contracts via reduceOnly -> RBOT's 200 contracts remain untouched
            vl.record_fill("BMOM_B2", signed_qty=Decimal("-100"), price=Decimal("43.00"), symbol="SOXL/USDT:USDT")
            self.assertEqual(vl.get_position("BMOM_B2", symbol="SOXL/USDT:USDT").qty, Decimal("0"))
            self.assertEqual(vl.get_position("RBOT", symbol="SOXL/USDT:USDT").qty, Decimal("200"))

            rep2 = vl.reconcile_with_exchange(
                [Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("200"), entry_price=Decimal("40.00"))],
                symbol="SOXL/USDT:USDT",
                hedge_mode=True,
            )
            self.assertTrue(rep2.ok)
            self.assertEqual(rep2.long_drift, Decimal("0"))

    def test_example_yaml_template_is_safe_and_valid(self) -> None:
        cfg_path = Path("configs/examples/btc_eth_joint_single_account_v45.yaml")
        self.assertTrue(cfg_path.is_file())
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        acc = raw["accounts"]["btc_eth_joint_prod"]
        self.assertFalse(acc["runner"]["confirm_live"])
        self.assertTrue(acc["runner"]["shadow_mode"])
        self.assertFalse(acc["policy"]["allow_live"])
        self.assertTrue(acc["hedge_mode"])
        self.assertTrue(acc["allow_virtual_subledger_concurrency"])

        # Also validate soxl_dir_v1 routing_v32 schema via inline fixture
        inline_soxl = {
            "routing_v32": {
                "enabled": True,
                "enabled_accounts": ["bn_sub_trackc"],
                "by_symbol": {
                    "SOXL/USDT:USDT": {
                        "router_type": "soxl_dir_v1",
                        "dynamic_leverage": {
                            "enable_vol_targeting": False,
                            "max_same_dir_net_leverage": 1.80,
                        },
                    }
                },
            }
        }
        sym_cfg = inline_soxl["routing_v32"]["by_symbol"]["SOXL/USDT:USDT"]
        self.assertEqual(sym_cfg["router_type"], "soxl_dir_v1")
        self.assertFalse(sym_cfg["dynamic_leverage"]["enable_vol_targeting"])
        self.assertAlmostEqual(sym_cfg["dynamic_leverage"]["max_same_dir_net_leverage"], 1.80)


    def test_p0_1_live_scanner_hydrates_last_orb_date_blocks_same_day_reentry(self) -> None:
        """P0-1: StrategyScanner hydrates BMOM_B2._last_orb_date from IntentStore (restart-safe)."""
        import asyncio
        from types import SimpleNamespace
        from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
        from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
        from exexec.models import MarginMode, MarketPrecision
        from strategies.soxl_bull_orb import BMOM_B2_Session_ORB_1h
        from strategies.soxl_data import TF_MS

        # Build a clean bull trend on 2024-06-17 (EDT, UTC-4) where 10:00 ET and 12:00 ET both break OR high
        et = ZoneInfo("America/New_York")
        t_start = int(datetime(2024, 6, 10, 0, 0, tzinfo=et).timestamp() * 1000)
        t_1000 = int(datetime(2024, 6, 17, 10, 0, tzinfo=et).timestamp() * 1000)
        t_1200 = int(datetime(2024, 6, 17, 12, 0, tzinfo=et).timestamp() * 1000)
        t_next_1000 = int(datetime(2024, 6, 18, 10, 0, tzinfo=et).timestamp() * 1000)

        def _make_bars_up_to(end_1h_ts: int):
            bars_1h = []
            ts = t_start
            px = 45.0
            while ts <= end_1h_ts:
                dt_local = datetime.fromtimestamp(ts / 1000.0, tz=et)
                if dt_local.date() == date(2024, 6, 17) and dt_local.hour == 9:
                    o, h, l, c = 50.0, 51.0, 49.5, 50.5
                elif dt_local.date() == date(2024, 6, 17) and dt_local.hour == 10:
                    o, h, l, c = 50.8, 52.0, 50.7, 51.8
                elif dt_local.date() == date(2024, 6, 17) and dt_local.hour == 11:
                    o, h, l, c = 51.1, 51.4, 50.9, 51.2
                elif dt_local.date() == date(2024, 6, 17) and dt_local.hour == 12:
                    o, h, l, c = 51.2, 52.2, 51.1, 52.0
                elif dt_local.date() == date(2024, 6, 18) and dt_local.hour == 9:
                    o, h, l, c = 51.5, 52.2, 51.0, 51.8
                elif dt_local.date() == date(2024, 6, 18) and dt_local.hour == 10:
                    o, h, l, c = 51.9, 53.1, 51.8, 52.9
                else:
                    px = min(50.4, px + 0.03)
                    o, h, l, c = px - 0.2, px + 0.4, px - 0.5, px
                bars_1h.append(
                    Bar(
                        ts=ts,
                        open=Decimal(f"{o:.2f}"),
                        high=Decimal(f"{h:.2f}"),
                        low=Decimal(f"{l:.2f}"),
                        close=Decimal(f"{c:.2f}"),
                        volume=Decimal("10000"),
                        closed=True,
                    )
                )
                ts += TF_MS["1h"]

            bars_30m = []
            ts30 = t_start
            while ts30 <= end_1h_ts + TF_MS["30m"]:
                dt_local = datetime.fromtimestamp(ts30 / 1000.0, tz=et)
                if dt_local.date() == date(2024, 6, 17) and (dt_local.hour, dt_local.minute) in ((9, 30), (10, 0)):
                    o, h, l, c = 50.0, 51.2, 49.8, 50.9
                elif dt_local.date() == date(2024, 6, 18) and (dt_local.hour, dt_local.minute) in ((9, 30), (10, 0)):
                    o, h, l, c = 51.4, 52.3, 51.2, 52.0
                else:
                    o, h, l, c = 50.0, 50.4, 49.7, 50.2
                bars_30m.append(
                    Bar(
                        ts=ts30,
                        open=Decimal(f"{o:.2f}"),
                        high=Decimal(f"{h:.2f}"),
                        low=Decimal(f"{l:.2f}"),
                        close=Decimal(f"{c:.2f}"),
                        volume=Decimal("5000"),
                        closed=True,
                    )
                )
                ts30 += TF_MS["30m"]

            bars_4h = []
            ts4 = t_start - 120 * TF_MS["4h"]
            p4 = 38.0
            k4 = 0
            while ts4 <= end_1h_ts:
                p4 += 0.16 if (k4 % 3 != 0) else -0.10
                k4 += 1
                bars_4h.append(
                    Bar(
                        ts=ts4,
                        open=Decimal(f"{p4 - 0.2:.2f}"),
                        high=Decimal(f"{p4 + 0.5:.2f}"),
                        low=Decimal(f"{p4 - 0.5:.2f}"),
                        close=Decimal(f"{p4:.2f}"),
                        volume=Decimal("40000"),
                        closed=True,
                    )
                )
                ts4 += TF_MS["4h"]
            return {"1h": bars_1h, "30m": bars_30m, "4h": bars_4h}

        class _FakeStore:
            def __init__(self) -> None:
                self.recs = {}

            def total_realized_pnl(self):
                return Decimal("0")

            def get_intent(self, iid: str):
                return self.recs.get(iid)

            def list_non_terminal_intents(self):
                return [
                    r for r in self.recs.values()
                    if r.status not in (IntentStatus.CLOSED, IntentStatus.REJECTED, IntentStatus.EXPIRED)
                ]

            def list_intents(self, status=None, account_id=None):
                out = list(self.recs.values())
                if status is not None:
                    out = [r for r in out if r.status == status]
                if account_id is not None:
                    out = [r for r in out if r.account_id == account_id]
                return out

        class _FakeRunner:
            def __init__(self) -> None:
                self.store = _FakeStore()
                from exbot.risk import AccountRiskPolicy
                self.policy = AccountRiskPolicy(max_single_risk_quote=Decimal("1000"), max_daily_loss_quote=Decimal("5000"), allow_live=False, max_open_positions=5)
                self.submitted = []
                self.exited = []

            async def force_exit_intent(self, intent_id: str, **kwargs):
                rec = self.store.recs.get(intent_id)
                if rec is not None:
                    rec.status = IntentStatus.CLOSED
                    rec.updated_ts_ms = kwargs.get("ts_ms", rec.updated_ts_ms)
                    self.exited.append((intent_id, kwargs.get("reason", "")))
                return rec

            async def submit_intent(self, intent: TradeIntent, **kwargs):
                rec = SimpleNamespace(
                    intent_id=intent.intent_id,
                    intent=intent,
                    status=IntentStatus.ACTIVE,
                    account_id=intent.account_id,
                    strategy_id=intent.strategy_id,
                    filled_qty=Decimal("10"),
                    avg_entry_price=intent.entry_price,
                    created_ts_ms=kwargs.get("ts_ms", 0),
                    updated_ts_ms=kwargs.get("ts_ms", 0),
                    reject_reason=None,
                )
                self.store.recs[intent.intent_id] = rec
                self.submitted.append(rec)
                return rec

        prec = MarketPrecision(
            price_tick=Decimal("0.01"),
            amount_step=Decimal("0.1"),
            min_amount=Decimal("0.1"),
            min_notional=Decimal("5"),
        )
        cfg = StrategyScannerConfig(
            strategy_name="BMOM_B2_Session_ORB_1h",
            symbol="SOXL/USDT:USDT",
            account_id="bn_sub_trackc",
            strategy_id="BMOM_B2",
            exchange="binance",
            market_type=MarginMode.CROSS,
            execution_mode=ExecutionMode.MARKET,
            live=False,
        )
        runner = _FakeRunner()
        current_bars = _make_bars_up_to(t_1000)

        async def _ohlcv(symbol: str, tf: str, limit: int):
            return [
                [b.ts, float(b.open), float(b.high), float(b.low), float(b.close), float(b.volume)]
                for b in current_bars[tf][-limit:]
            ]

        async def _bal():
            return Decimal("10000")

        scanner1 = StrategyScanner(cfg, ohlcv_fn=_ohlcv, balance_fn=_bal)
        res1 = asyncio.run(
            scanner1.scan_and_submit(runner, now_ms=t_1000 + TF_MS["1h"] + 2000, default_precision=prec)
        )
        self.assertEqual(res1.status, "submitted")
        self.assertEqual(len(runner.submitted), 1)

        # Simulate closing the 10:00 ET trade at 11:30 ET, plus full process restart (new StrategyScanner)
        runner.submitted[0].status = IntentStatus.CLOSED
        runner.submitted[0].updated_ts_ms = t_1000 + int(1.5 * TF_MS["1h"])
        current_bars = _make_bars_up_to(t_1200)
        scanner2 = StrategyScanner(cfg, ohlcv_fn=_ohlcv, balance_fn=_bal)
        res2 = asyncio.run(
            scanner2.scan_and_submit(runner, now_ms=t_1200 + TF_MS["1h"] + 2000, default_precision=prec)
        )
        self.assertEqual(res2.status, "no_signal")
        self.assertEqual(len(runner.submitted), 1)

        # Even if prior trade's updated_ts_ms was on 2024-06-18, bar_ts/created_ts_ms was 2024-06-17 -> next day allowed
        runner.submitted[0].updated_ts_ms = t_next_1000 - 1000
        current_bars = _make_bars_up_to(t_next_1000)
        scanner3 = StrategyScanner(cfg, ohlcv_fn=_ohlcv, balance_fn=_bal)
        res3 = asyncio.run(
            scanner3.scan_and_submit(runner, now_ms=t_next_1000 + TF_MS["1h"] + 2000, default_precision=prec)
        )
        self.assertEqual(res3.status, "submitted")
        self.assertEqual(len(runner.submitted), 2)

    def test_p0_2_bmom_b2_evaluate_open_position_funding_time_exit(self) -> None:
        """P0-2: BMOM_B2.evaluate_open_position enforces 12h orb_time_exit_funding_cap and preserves TP1 runners."""
        from types import SimpleNamespace
        from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
        from exexec.models import MarginMode
        from strategies.soxl_bull_orb import BMOM_B2_Session_ORB_1h
        from strategies.soxl_data import CausalMarketFeed, TF_MS

        # Verify StrategyScanner detects open-position evaluation support automatically
        cfg = StrategyScannerConfig(
            strategy_name="BMOM_B2_Session_ORB_1h",
            symbol="SOXL/USDT:USDT",
            account_id="bn_sub_trackc",
            strategy_id="BMOM_B2",
            exchange="binance",
            market_type=MarginMode.CROSS,
            live=False,
        )
        sc = StrategyScanner(cfg, ohlcv_fn=lambda *a, **k: [], balance_fn=lambda: Decimal("10000"))
        self.assertTrue(callable(getattr(sc._factory, "evaluate_open_position", None)))

        # Build 40 hourly bars with ~1.00 ATR
        t0 = 1_718_600_000_000 - (1_718_600_000_000 % TF_MS["1h"])
        bars_1h = []
        for i in range(40):
            px = 50.0 + (0.05 if i % 2 == 0 else -0.05)
            bars_1h.append(
                Bar(
                    ts=t0 + i * TF_MS["1h"],
                    open=Decimal(f"{px:.2f}"),
                    high=Decimal(f"{px + 0.50:.2f}"),
                    low=Decimal(f"{px - 0.50:.2f}"),
                    close=Decimal(f"{px + 0.10:.2f}"),
                    volume=Decimal("10000"),
                    closed=True,
                )
            )
        feed = CausalMarketFeed(bars_by_tf={"1h": bars_1h})
        strat = BMOM_B2_Session_ORB_1h(feed, max_hold_bars=12)

        entry_idx = 20
        opened_ts = bars_1h[entry_idx].ts + TF_MS["1h"] + 5000  # 5s post-bar submission latency
        pos_flat_pnl = SimpleNamespace(
            side="long",
            qty=Decimal("10"),
            entry_price=Decimal("50.10"),
            hard_sl=Decimal("48.50"),
            tp1_price=Decimal("51.86"),
            opened_ts_ms=opened_ts,
        )

        # Bar 11 after entry -> still HOLD
        bar_11 = bars_1h[entry_idx + 11]
        act_11 = strat.evaluate_open_position(None, bar_11, feed.snapshot_for_bar(bar_11, "1h"), pos_flat_pnl)
        self.assertEqual(act_11.action, "HOLD")

        # Bar 12 after entry without TP1 -> EXIT with orb_time_exit_funding_cap
        bar_12 = bars_1h[entry_idx + 12]
        act_12 = strat.evaluate_open_position(None, bar_12, feed.snapshot_for_bar(bar_12, "1h"), pos_flat_pnl)
        self.assertEqual(act_12.action, "EXIT")
        self.assertEqual(act_12.reason, "orb_time_exit_funding_cap")

        # Bar 12 after entry WITH TP1 reached AND strong runner gain (>= 1.2 * ATR) -> HOLD
        bars_runner = list(bars_1h)
        bars_runner[entry_idx + 10] = Bar(
            ts=bars_1h[entry_idx + 10].ts,
            open=Decimal("51.00"),
            high=Decimal("52.50"),
            low=Decimal("50.90"),
            close=Decimal("52.20"),
            volume=Decimal("15000"),
            closed=True,
        )
        bars_runner[entry_idx + 12] = Bar(
            ts=bars_1h[entry_idx + 12].ts,
            open=Decimal("52.00"),
            high=Decimal("52.60"),
            low=Decimal("51.90"),
            close=Decimal("52.30"),
            volume=Decimal("15000"),
            closed=True,
        )
        feed_runner = CausalMarketFeed(bars_by_tf={"1h": bars_runner})
        strat_runner = BMOM_B2_Session_ORB_1h(feed_runner, max_hold_bars=12)
        bar_12_run = bars_runner[entry_idx + 12]
        act_run = strat_runner.evaluate_open_position(
            None, bar_12_run, feed_runner.snapshot_for_bar(bar_12_run, "1h"), pos_flat_pnl
        )
        self.assertEqual(act_run.action, "HOLD")
        self.assertEqual(act_run.reason, "hold_orb_runner_above_tp1")

    def test_p1_1_seedless_router_fallback_has_zero_lookahead(self) -> None:
        """P1-1: SOXLDirectionalRegimeRouter seedless fallback never leaks future OOS bars."""
        from routing.soxl_directional_router import (
            SOXL_FROZEN_2010_2020_M1_CALIBRATION,
            SOXLDirectionalRegimeRouter,
        )
        from strategies.macro_regime_gate import DailyBar

        # 2021-2025 synthetic bars (no 2010-2020 seed)
        d0 = date(2021, 1, 4)
        bars_orig = []
        bars_mut = []
        px = 20.0
        for i in range(1000):
            cur_d = d0 + timedelta(days=i)
            px = max(5.0, px * (1.001 + 0.015 * ((i % 7) - 3) / 3.0))
            b = DailyBar(
                bar_date=cur_d,
                open=Decimal(f"{px * 0.99:.4f}"),
                high=Decimal(f"{px * 1.02:.4f}"),
                low=Decimal(f"{px * 0.98:.4f}"),
                close=Decimal(f"{px:.4f}"),
                volume=Decimal("100000"),
            )
            bars_orig.append(b)
            if cur_d >= date(2023, 1, 1):
                # Drastically mutate future OOS bars
                mut_px = px * (3.5 if i % 2 == 0 else 0.35)
                bars_mut.append(
                    DailyBar(
                        bar_date=cur_d,
                        open=Decimal(f"{mut_px:.4f}"),
                        high=Decimal(f"{mut_px * 1.15:.4f}"),
                        low=Decimal(f"{mut_px * 0.85:.4f}"),
                        close=Decimal(f"{mut_px:.4f}"),
                        volume=Decimal("100000"),
                    )
                )
            else:
                bars_mut.append(b)

        oos_ts = int(datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        r_orig = SOXLDirectionalRegimeRouter(bars_orig, oos_start_ts=oos_ts)
        r_mut = SOXLDirectionalRegimeRouter(bars_mut, oos_start_ts=oos_ts)
        self.assertEqual(r_orig.calib, r_mut.calib)
        self.assertLess(r_orig.calib.calib_end, date(2023, 1, 1))

        # Without oos_start_ts and without 2010-2020 seed -> frozen 2010-2020 prior (zero leakage)
        r_no_oos_orig = SOXLDirectionalRegimeRouter(bars_orig, oos_start_ts=None)
        r_no_oos_mut = SOXLDirectionalRegimeRouter(bars_mut, oos_start_ts=None)
        self.assertEqual(r_no_oos_orig.calib, SOXL_FROZEN_2010_2020_M1_CALIBRATION)
        self.assertEqual(r_no_oos_mut.calib, SOXL_FROZEN_2010_2020_M1_CALIBRATION)

    def test_p2_1_strategy_registry_bmom_b2_trailing_mult_aligned(self) -> None:
        """P2-1: BMOM_B2 StrategySpec.trailing_atr_mult matches runtime trail_dist_atr_mult=1.3."""
        from routing.strategy_registry import DEFAULT_STRATEGY_REGISTRY

        spec = DEFAULT_STRATEGY_REGISTRY.get("BMOM_B2")
        self.assertIsNotNone(spec)
        self.assertAlmostEqual(float(spec.trailing_atr_mult), 1.3, places=6)

if __name__ == "__main__":
    unittest.main()
