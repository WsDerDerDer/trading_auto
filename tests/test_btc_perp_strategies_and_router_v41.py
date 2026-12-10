# -*- coding: utf-8 -*-
"""Comprehensive v4.1 Unit & Integration Tests for BTC Perpetual Strategies & Causal Router.

Pure ``unittest`` suite (no pytest dependency) covering:
  1. 3 BTC champion strategies (BTC_TREND_A, BTC_CRISIS_C, BTC_FLOW_D) signal generation,
     open-position lifecycle (HOLD / EXIT / REVERSE Flat-before-Reverse / UPDATE_SL),
     anti-stacking, DRAINING exit-only, and P1-4 stop-loss semantics.
  2. BTCCausalRegimeRouter strict causal prefix invariance, fast-path crash trigger,
     min_dwell_days=7 deterministic restart replay, and LiveRegimeRouterBridge dispatch.
  3. BinanceAdapter.fetch_ohlcv_extended -> AdapterBackend -> StrategyScanner taker_buy_volume
     pipeline + limit=90 funding rate fetch; true taker_buy_volume=None Fail-Closed for
     BTC_FLOW_D, graceful tbr skip for BTC_CRISIS_C, and A+C weight renormalization == 1.0.
  4. clientOrderId <= 32 round-trip, TF_MS["1d"], profile.mmr, _session_status 24/7,
     and SOXL+BTC single-account / multi-account concurrent assembly.
  5. YAML deployment templates validated against SelfAuditConfig (0 unknown/typo fields).
"""

from __future__ import annotations

import asyncio
from dataclasses import fields as dc_fields
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock

import yaml

from exbacktest.models import Bar
from exbot.asset_profile import AssetProfileRegistry, build_asset_profile, build_audit_config
from exbot.audit_monitor import SelfAuditConfig
from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
from exbot.store import IntentRecord
from exbot.live import (
    _resolve_atr_params,
    _scanner_kwargs_from_extra,
    build_routing_v32_components,
)
from exbot.risk import AccountRiskPolicy
from routing.dynamic_leverage import DynamicLeverageConfig, DynamicLeverageController
from exbot.planner import make_strategy_client_id, parse_strategy_from_client_id
from exbot.regime_bridge import LiveRegimeRouterBridge, ManualRoutingOverride
from exbot.runner import AdapterBackend
from exbot.strategy_scanner import (
    StrategyScanner,
    StrategyScannerConfig,
    bars_from_ohlcv_rows,
)
from exbot.virtual_ledger import PersistentVirtualLedger, VirtualStrategyPosition
from exexec.exchanges.binance import BinanceAdapter
from exexec.models import MarginMode, MarketPrecision, Side
from routing.btc_causal_router import (
    BTC_ROUTED_CONS_POLICY,
    BTCCausalRegimeRouter,
)
from routing.m2_causal_hmm import CausalExpandingHMMRouter
from routing.strategy_registry import (
    BUILTIN_STRATEGY_SPECS,
    DEFAULT_STRATEGY_REGISTRY,
    StrategyRegistry,
    register_btc_builtin_specs,
)
from routing.types import RegimeState, StrategyLifecycle
from strategies.btc_perp_strategies import (
    BTC_STRATEGY_REGISTRY,
    BTCCrisisCVolShortStrategy,
    BTCFlowDPerpCarryStrategy,
    BTCTrendABreakoutStrategy,
    PositionAction,
)
from strategies.macro_regime_gate import DailyBar
from strategies.soxl_data import (
    CausalMarketFeed,
    InstrumentSpec,
    TF_MS,
    TIMEFRAMES,
)


def _utc_ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _make_daily_bars(closes: list[float], start: date = date(2025, 1, 1)) -> list[DailyBar]:
    out: list[DailyBar] = []
    for i, c in enumerate(closes):
        d = start + timedelta(days=i)
        out.append(
            DailyBar(
                bar_date=d,
                open=c * 0.995,
                high=c * 1.015,
                low=c * 0.985,
                close=c,
                volume=1000.0,
            )
        )
    return out


def _make_4h_bars(
    closes: list[float],
    *,
    start_ts: int,
    tbv_ratio: float | None = 0.56,
    bearish_last: bool = False,
    vol_spike_last: bool = False,
) -> list[Bar]:
    bars: list[Bar] = []
    step = TF_MS["4h"]
    for i, c in enumerate(closes):
        o = c * (1.03 if (bearish_last and i == len(closes) - 1) else 0.998)
        spread = 0.04 if (vol_spike_last and i >= len(closes) - 8) else 0.008
        h = max(o, c) * (1.0 + spread)
        l = min(o, c) * (1.0 - spread)
        v = Decimal("1000")
        tbv = (v * Decimal(str(tbv_ratio))) if tbv_ratio is not None else None
        bars.append(
            Bar(
                ts=start_ts + i * step,
                open=Decimal(f"{o:.2f}"),
                high=Decimal(f"{h:.2f}"),
                low=Decimal(f"{l:.2f}"),
                close=Decimal(f"{c:.2f}"),
                volume=v,
                symbol="BTC/USDT:USDT",
                timeframe="4h",
                closed=True,
                taker_buy_volume=tbv,
            )
        )
    return bars


def _make_1d_bars(closes: list[float], *, start_ts: int) -> list[Bar]:
    bars: list[Bar] = []
    step = TF_MS["1d"]
    for i, c in enumerate(closes):
        o = c * 0.997
        h = c * 1.015
        l = c * 0.985
        bars.append(
            Bar(
                ts=start_ts + i * step,
                open=Decimal(f"{o:.2f}"),
                high=Decimal(f"{h:.2f}"),
                low=Decimal(f"{l:.2f}"),
                close=Decimal(f"{c:.2f}"),
                volume=Decimal("5000"),
                symbol="BTC/USDT:USDT",
                timeframe="1d",
                closed=True,
            )
        )
    return bars


def _make_funding_rows(n: int, *, end_ts: int, rate: float = 0.0001) -> list[dict]:
    step = 8 * 3600 * 1000
    start = end_ts - (n - 1) * step
    return [{"ts": start + i * step, "funding_rate": rate} for i in range(n)]


def _make_dummy_runner(
    *,
    max_open_positions: int = 3,
    hedge_mode: bool = True,
    backend: object | None = None,
) -> SimpleNamespace:
    intents: dict[str, IntentRecord] = {}
    submitted: list[TradeIntent] = []
    exited: list[tuple[str, str]] = []
    sl_updates: list[tuple[str, Decimal, str]] = []

    class _DummyStore:
        def get_intent(self, iid: str):
            return intents.get(iid)

        def list_non_terminal_intents(self):
            return [
                r
                for r in intents.values()
                if r.status not in (IntentStatus.CLOSED, IntentStatus.REJECTED, IntentStatus.EXPIRED)
            ]

        def active_count(self, *, dry_run: bool = True, account_id: str = "default") -> int:
            return sum(
                1
                for r in self.list_non_terminal_intents()
                if bool(getattr(r, "dry_run", True)) == dry_run
                and getattr(r.intent, "account_id", "default") == account_id
            )

        def list_intents(self, *, status=None, account_id=None):
            out = list(intents.values())
            if status is not None:
                out = [r for r in out if r.status == status]
            if account_id is not None:
                out = [r for r in out if getattr(r.intent, "account_id", "default") == account_id]
            return out

        def total_realized_pnl(self) -> Decimal:
            return Decimal("0")

    async def _submit_intent(intent: TradeIntent, **_kw):
        submitted.append(intent)
        rec = IntentRecord(
            intent_id=intent.intent_id,
            intent=intent,
            status=IntentStatus.ACTIVE,
            suggested_qty="0.10",
            effective_leverage=str(intent.leverage),
            filled_qty="0.10",
            avg_entry_price=str(intent.entry_price),
            stop_order_id=f"sl-{intent.intent_id}",
            dry_run=intent.dry_run,
            updated_ts_ms=intent.expires_at_ms or 0,
        )
        intents[intent.intent_id] = rec
        return rec

    async def _force_exit_intent(intent_id: str, *, reason: str = "", **_kw):
        exited.append((intent_id, reason))
        rec = intents.get(intent_id)
        if rec is not None:
            rec.status = IntentStatus.CLOSED
        return rec

    async def _update_stop_loss_price(intent_id: str, *, new_stop_price: Decimal, reason: str = "", **_kw):
        sl_updates.append((intent_id, new_stop_price, reason))
        rec = intents.get(intent_id)
        return rec

    policy = SimpleNamespace(
        max_open_positions=max_open_positions,
        max_daily_loss_quote=Decimal("500"),
        max_single_risk_quote=Decimal("400"),
        max_leverage=Decimal("2.0"),
        effective_single_risk_quote=lambda eq: min(Decimal("400"), eq * Decimal("0.10")),
    )
    return SimpleNamespace(
        store=_DummyStore(),
        policy=policy,
        backend=backend or SimpleNamespace(),
        config=SimpleNamespace(shadow_mode=True),
        hedge_mode=hedge_mode,
        paused=False,
        kill_switch_active=False,
        submit_intent=_submit_intent,
        force_exit_intent=_force_exit_intent,
        update_stop_loss_price=_update_stop_loss_price,
        daily_realized_pnl=lambda _ts, dry_run=True: Decimal("0"),
        _intents=intents,
        _submitted=submitted,
        _exited=exited,
        _sl_updates=sl_updates,
        _last_mark_prices={},
    )


class TestBTCStrategiesAndLifecycle(unittest.TestCase):
    """P0-1, P0-5, P1-4: 3 BTC strategies signal gen, lifecycle, anti-stacking, DRAINING."""

    def test_btc_trend_a_long_breakout_and_asymmetric_trailing_meta(self):
        start_ts = _utc_ms(2025, 1, 1)
        closes = [50000.0 + i * 100.0 for i in range(95)] + [63500.0]
        bars_1d = _make_1d_bars(closes, start_ts=start_ts)
        feed = CausalMarketFeed(bars_by_tf={"1d": bars_1d}, enable_derivatives=False, enable_funding=False)
        strat = BTCTrendABreakoutStrategy(feed, symbol="BTC/USDT:USDT")
        ctx = SimpleNamespace(equity=lambda: Decimal("10000"))
        snap = feed.snapshot_for_bar(bars_1d[-1], "1d")

        plan = strat.generate_entry(ctx, bars_1d[-1], snap)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.side, Side.BUY)
        self.assertEqual(plan.meta["trail_dist_atr_mult"], "2.6")
        self.assertTrue(plan.meta["disable_trail_activation"])
        self.assertLess(plan.hard_sl, bars_1d[-1].close)

    def test_btc_crisis_c_entry_with_and_without_tbv_and_panic_tighten_update_sl(self):
        start_1d = _utc_ms(2025, 1, 1)
        # Falling daily trend (close < EMA50 and falling EMA20)
        closes_1d = [100000.0 - i * 400.0 for i in range(75)]
        bars_1d = _make_1d_bars(closes_1d, start_ts=start_1d)
        end_1d = bars_1d[-1].ts

        # 4h bars ending in sharp breakdown + vol expansion
        start_4h = end_1d - 119 * TF_MS["4h"]
        closes_4h = [74000.0 - i * 20.0 for i in range(115)] + [71000.0, 69500.0, 68000.0, 66000.0, 63000.0]
        bars_4h_tbv = _make_4h_bars(
            closes_4h, start_ts=start_4h, tbv_ratio=0.35, bearish_last=True, vol_spike_last=True
        )
        bars_4h_none = _make_4h_bars(
            closes_4h, start_ts=start_4h, tbv_ratio=None, bearish_last=True, vol_spike_last=True
        )
        fr_rows = _make_funding_rows(30, end_ts=end_1d, rate=0.00015)

        for label, b4 in (("with_tbv", bars_4h_tbv), ("without_tbv", bars_4h_none)):
            feed = CausalMarketFeed(
                bars_by_tf={"4h": b4, "1d": bars_1d},
                enable_derivatives=False,
                enable_funding=True,
                funding_rows=fr_rows,
            )
            strat = BTCCrisisCVolShortStrategy(feed, symbol="BTC/USDT:USDT")
            ctx = SimpleNamespace(equity=lambda: Decimal("10000"))
            snap = feed.snapshot_for_bar(b4[-1], "4h")
            plan = strat.generate_entry(ctx, b4[-1], snap)
            self.assertIsNotNone(plan, f"BTC_CRISIS_C should fire {label}")
            self.assertEqual(plan.side, Side.SELL)
            self.assertEqual(plan.meta["tbv_degraded"], label == "without_tbv")

        # Panic exhaustion tightening: >4% profit + negative funding < -2.5bps -> UPDATE_SL (1.6x ATR14)
        fr_panic = _make_funding_rows(30, end_ts=end_1d, rate=-0.0004)
        feed_panic = CausalMarketFeed(
            bars_by_tf={"4h": bars_4h_tbv, "1d": bars_1d},
            enable_derivatives=False,
            enable_funding=True,
            funding_rows=fr_panic,
        )
        strat = BTCCrisisCVolShortStrategy(feed_panic, symbol="BTC/USDT:USDT")
        snap = feed_panic.snapshot_for_bar(bars_4h_tbv[-1], "4h")
        pos = SimpleNamespace(
            side="short",
            qty=Decimal("-0.1"),
            entry_price=Decimal("70000"),
            hard_sl=Decimal("76000"),
            updated_ts_ms=bars_4h_tbv[-3].ts,
        )
        act = strat.evaluate_open_position(SimpleNamespace(equity=lambda: Decimal("10000")), bars_4h_tbv[-1], snap, pos)
        self.assertEqual(act.action, "UPDATE_SL")
        self.assertEqual(act.reason, "PANIC_TIGHTEN_SL")
        self.assertIsNotNone(act.new_stop_loss)
        self.assertLess(act.new_stop_loss, Decimal("76000"))

    def test_btc_flow_d_min_funding_21_fixed_sl_fail_closed_and_reverse(self):
        start_4h = _utc_ms(2025, 1, 1)
        closes = [60000.0 + i * 10.0 for i in range(100)]
        bars_bull = _make_4h_bars(closes, start_ts=start_4h, tbv_ratio=0.58)
        end_ts = bars_bull[-1].ts

        # Exactly 21 funding rows must be sufficient (P0-5: aligned from 60 -> 21)
        fr_21 = _make_funding_rows(21, end_ts=end_ts, rate=-0.00005)
        feed = CausalMarketFeed(
            bars_by_tf={"4h": bars_bull},
            enable_derivatives=False,
            enable_funding=True,
            funding_rows=fr_21,
        )
        strat = BTCFlowDPerpCarryStrategy(feed, symbol="BTC/USDT:USDT")
        ctx = SimpleNamespace(equity=lambda: Decimal("10000"))
        snap = feed.snapshot_for_bar(bars_bull[-1], "4h")
        plan = strat.generate_entry(ctx, bars_bull[-1], snap)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.side, Side.BUY)
        # P1-4: BTC_FLOW_D disables trailing stop
        self.assertTrue(plan.meta.get("disable_trailing_stop"))
        self.assertIsNone(plan.meta.get("trail_dist_atr_mult"))

        # Reverse signal when holding LONG and orderflow flips strongly bearish
        bars_bear = _make_4h_bars(closes, start_ts=start_4h, tbv_ratio=0.42)
        feed_bear = CausalMarketFeed(
            bars_by_tf={"4h": bars_bear},
            enable_derivatives=False,
            enable_funding=True,
            funding_rows=_make_funding_rows(21, end_ts=end_ts, rate=0.0004),
        )
        snap_bear = feed_bear.snapshot_for_bar(bars_bear[-1], "4h")
        open_long = SimpleNamespace(side="long", qty=Decimal("0.1"), entry_price=Decimal("60500"), hard_sl=Decimal("58000"))
        act = strat.evaluate_open_position(ctx, bars_bear[-1], snap_bear, open_long)
        self.assertEqual(act.action, "REVERSE")
        self.assertIsNotNone(act.reverse_plan)
        self.assertEqual(act.reverse_plan.side, Side.SELL)

        # Fail-Closed when taker_buy_volume is None (NEVER CLV proxy)
        bars_no_tbv = _make_4h_bars(closes, start_ts=start_4h, tbv_ratio=None)
        feed_no_tbv = CausalMarketFeed(
            bars_by_tf={"4h": bars_no_tbv},
            enable_derivatives=False,
            enable_funding=True,
            funding_rows=fr_21,
        )
        snap_no_tbv = feed_no_tbv.snapshot_for_bar(bars_no_tbv[-1], "4h")
        self.assertIsNone(strat.generate_entry(ctx, bars_no_tbv[-1], snap_no_tbv))
        self.assertTrue(strat.last_data_degraded)

    def test_scanner_anti_stacking_draining_exit_only_and_flat_before_reverse(self):
        async def _run():
            start_4h = _utc_ms(2025, 1, 1)
            closes = [60000.0 + i * 10.0 for i in range(105)]
            step = TF_MS["4h"]

            def _rows(tbv_ratio: float | None):
                return [
                    [
                        start_4h + i * step,
                        c * 0.999,
                        c * 1.005,
                        c * 0.995,
                        c,
                        1000.0,
                        (1000.0 * tbv_ratio) if tbv_ratio is not None else None,
                    ]
                    for i, c in enumerate(closes)
                ]

            end_ts = start_4h + len(closes) * step + 1000
            fr_state = {"rate": -0.00005}
            rows_state = {"rows": _rows(0.58)}

            class _MockBackend:
                def __init__(self):
                    self.fr_limits_seen = []

                async def fetch_ohlcv_extended(self, symbol, *, timeframe="4h", limit=200):
                    return rows_state["rows"]

                async def fetch_funding_rate_history(self, symbol, *, limit=30):
                    self.fr_limits_seen.append(limit)
                    return _make_funding_rows(25, end_ts=end_ts, rate=fr_state["rate"])

            backend = _MockBackend()
            runner = _make_dummy_runner(max_open_positions=3, hedge_mode=True, backend=backend)

            with tempfile.TemporaryDirectory() as td:
                vl = PersistentVirtualLedger(
                    state_path=Path(td) / "vl.json",
                    symbol="BTC/USDT:USDT",
                    account_id="btc1",
                    strategy_ids=("BTC_TREND_A", "BTC_CRISIS_C", "BTC_FLOW_D"),
                )
                vl.update_equity(Decimal("10000"))

                dbars = _make_daily_bars([60000.0 + i * 200.0 for i in range(60)])
                bridge = LiveRegimeRouterBridge(
                    daily_bars=dbars,
                    router_type="btc_causal_3state",
                    min_dwell_days=7,
                    routing_policy=BTC_ROUTED_CONS_POLICY,
                    symbol="BTC/USDT:USDT",
                    account_id="btc1",
                    trading_days_per_year=365,
                )
                bridge.refresh_if_due(end_ts, force=True)

                cfg = StrategyScannerConfig(
                    strategy_name="Perp_Flow_Carry_Adaptive",
                    symbol="BTC/USDT:USDT",
                    strategy_id="BTC_FLOW_D",
                    account_id="btc1",
                    enable_funding=True,
                    scan_interval_sec=1.0,
                )
                scanner = StrategyScanner(
                    cfg,
                    balance_fn=lambda _ccy: Decimal("10000"),
                    regime_bridge=bridge,
                    virtual_ledger=vl,
                )

                # 1. Flat -> submits LONG with trailing_atr_mult=None (P1-4) and limit=90 funding fetch (P0-5)
                res1 = await scanner.scan_and_submit(runner, now_ms=end_ts)
                self.assertEqual(res1.status, "submitted")
                self.assertEqual(backend.fr_limits_seen[-1], 90)
                self.assertIsNone(runner._submitted[-1].trailing_atr_mult)
                vl.record_fill(
                    "BTC_FLOW_D",
                    signed_qty=Decimal("0.10"),
                    price=Decimal("61000"),
                    symbol="BTC/USDT:USDT",
                    intent_id=res1.intent_id,
                    hard_sl=Decimal("58000"),
                )

                # 2. Next bar with still-bullish flow -> HOLD (anti-stacking!)
                closes.append(61100.0)
                rows_state["rows"] = _rows(0.58)
                end_ts2 = start_4h + len(closes) * step + 1000
                res2 = await scanner.scan_and_submit(runner, now_ms=end_ts2)
                self.assertEqual(res2.status, "already_in_position")
                self.assertEqual(len(runner._submitted), 1)

                # 3. Bearish flip while ACTIVE -> Flat-before-Reverse (force_exit THEN submit SHORT)
                closes.append(61000.0)
                rows_state["rows"] = _rows(0.41)
                fr_state["rate"] = 0.0004
                scanner._funding_cache_ts_ms = None
                end_ts3 = start_4h + len(closes) * step + 1000
                res3 = await scanner.scan_and_submit(runner, now_ms=end_ts3)
                self.assertEqual(res3.status, "submitted")
                self.assertEqual(res3.direction, str(TradeDirection.SHORT))
                self.assertEqual(len(runner._exited), 1)
                self.assertEqual(runner._exited[0][0], res1.intent_id)
                self.assertEqual(len(runner._submitted), 2)

                # Record the SHORT in ledger, then put BTC_FLOW_D into DRAINING
                vl.record_fill(
                    "BTC_FLOW_D",
                    signed_qty=Decimal("-0.10"),
                    price=Decimal("61000"),
                    symbol="BTC/USDT:USDT",
                    intent_id=res3.intent_id,
                    hard_sl=Decimal("64000"),
                )
                bridge.mark_strategy_degraded("BTC_FLOW_D", True, ledger=vl, symbol="BTC/USDT:USDT")
                self.assertEqual(vl.get_position("BTC_FLOW_D", symbol="BTC/USDT:USDT").lifecycle, StrategyLifecycle.DRAINING)
                # Clear degradation on bridge snapshot manually to keep DRAINING via manual override test,
                # or test EXIT/REVERSE under DRAINING (is_strategy_allowed_new_entry == False)
                closes.append(61050.0)
                rows_state["rows"] = _rows(0.59)
                fr_state["rate"] = -0.0001
                scanner._funding_cache_ts_ms = None
                end_ts4 = start_4h + len(closes) * step + 1000
                # Simulate DRAINING (allowed_new_entry=False) with valid TBV rows
                bridge._degraded_strategies = {"BTC_FLOW_D"}
                bridge.set_degraded_strategies({"BTC_FLOW_D"}, ledger=vl, symbol="BTC/USDT:USDT")
                # Prevent auto-clear inside scan so we test DRAINING exit-only strictly:
                orig_mark = bridge.mark_strategy_degraded
                bridge.mark_strategy_degraded = lambda *a, **kw: bridge.snapshot
                try:
                    res4 = await scanner.scan_and_submit(runner, now_ms=end_ts4)
                finally:
                    bridge.mark_strategy_degraded = orig_mark
                self.assertEqual(res4.status, "position_exited")
                self.assertEqual(len(runner._exited), 2)
                # Crucially: NO new reverse order opened during DRAINING!
                self.assertEqual(len(runner._submitted), 2)

        asyncio.run(_run())


class TestBTCCausalRouterAndBridge(unittest.TestCase):
    """P0-3 & P1-3: BTCCausalRegimeRouter causality, fast-path, restart replay, degradation."""

    def test_strict_causal_prefix_invariance_and_deterministic_restart(self):
        closes = (
            [50000.0 + i * 300.0 for i in range(60)]
            + [68000.0 - i * 1800.0 for i in range(15)]
            + [41000.0 + (i % 3 - 1) * 300.0 for i in range(30)]
        )
        full_bars = _make_daily_bars(closes, start=date(2025, 1, 1))

        router_full = BTCCausalRegimeRouter(daily_bars=full_bars, min_dwell_days=7)
        for cut in (40, 55, 70, 85, 100):
            ts = int(
                datetime.combine(
                    full_bars[cut].bar_date, datetime.min.time(), tzinfo=timezone.utc
                ).timestamp()
                * 1000
            )
            dec_full = router_full.evaluate(ts)
            # Truncated router has zero future bars
            router_prefix = BTCCausalRegimeRouter(daily_bars=full_bars[:cut], min_dwell_days=7)
            dec_prefix = router_prefix.evaluate(ts)
            self.assertEqual(dec_full.regime, dec_prefix.regime)
            self.assertEqual(dec_full.weights, dec_prefix.weights)
            self.assertEqual(dec_full.diagnostics["dwell_days"], dec_prefix.diagnostics["dwell_days"])
            self.assertEqual(dec_full.diagnostics["switches_30d"], dec_prefix.diagnostics["switches_30d"])

    def test_fast_path_crash_zero_dwell_delay(self):
        # 50 days steady bull, then sharp crash (> -18% dd30 and RV20 >= 60%)
        closes = [50000.0 + i * 400.0 for i in range(50)]
        # Immediately enter TREND_BULL then crash within 2 days (< min_dwell_days=7)
        closes += [69000.0, 61000.0, 52000.0]
        bars = _make_daily_bars(closes, start=date(2025, 1, 1))
        router = BTCCausalRegimeRouter(daily_bars=bars, min_dwell_days=7)

        ts_before = int(
            datetime.combine(bars[49].bar_date + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc).timestamp()
            * 1000
        )
        dec_bull = router.evaluate(ts_before)
        self.assertEqual(dec_bull.regime, RegimeState.TREND_BULL)
        self.assertAlmostEqual(dec_bull.weights["BTC_TREND_A"], 0.45)
        self.assertAlmostEqual(dec_bull.weights["BTC_CRISIS_C"], 0.15)
        self.assertAlmostEqual(dec_bull.weights["BTC_FLOW_D"], 0.40)

        ts_crash = int(
            datetime.combine(bars[-1].bar_date + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc).timestamp()
            * 1000
        )
        dec_crash = router.evaluate(ts_crash)
        self.assertEqual(dec_crash.regime, RegimeState.BEAR_CRASH)
        self.assertTrue(dec_crash.diagnostics["fast_path_triggered"])
        self.assertAlmostEqual(dec_crash.weights["BTC_TREND_A"], 0.0)
        self.assertAlmostEqual(dec_crash.weights["BTC_CRISIS_C"], 0.45)
        self.assertAlmostEqual(dec_crash.weights["BTC_FLOW_D"], 0.55)

    def test_bridge_router_type_dispatch_and_degraded_renormalization(self):
        bars = _make_daily_bars([50000.0 + i * 350.0 for i in range(55)], start=date(2025, 1, 1))
        ts = int(
            datetime.combine(bars[-1].bar_date + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc).timestamp()
            * 1000
        )

        # Default router_type remains hmm_2state (100% backward compatible)
        bridge_hmm = LiveRegimeRouterBridge(daily_bars=bars)
        self.assertIsInstance(bridge_hmm._router, CausalExpandingHMMRouter)

        # btc_causal_3state dispatches BTCCausalRegimeRouter
        bridge_btc = LiveRegimeRouterBridge(
            daily_bars=bars,
            router_type="btc_causal_3state",
            min_dwell_days=7,
            routing_policy=BTC_ROUTED_CONS_POLICY,
            symbol="BTC/USDT:USDT",
            trading_days_per_year=365,
        )
        self.assertIsInstance(bridge_btc._router, BTCCausalRegimeRouter)
        snap = bridge_btc.refresh_if_due(ts, force=True)
        self.assertEqual(snap.regime, RegimeState.TREND_BULL)

        with tempfile.TemporaryDirectory() as td:
            vl = PersistentVirtualLedger(
                state_path=Path(td) / "vl.json",
                symbol="BTC/USDT:USDT",
                account_id="btc1",
                strategy_ids=("BTC_TREND_A", "BTC_CRISIS_C", "BTC_FLOW_D"),
            )
            vl.record_fill(
                "BTC_FLOW_D",
                signed_qty=Decimal("0.1"),
                price=Decimal("65000"),
                symbol="BTC/USDT:USDT",
            )
            # Mark BTC_FLOW_D degraded -> weight 0.0, A+C renormalized to sum == 1.0, D -> DRAINING
            snap_deg = bridge_btc.set_degraded_strategies({"BTC_FLOW_D"}, ledger=vl, symbol="BTC/USDT:USDT")
            self.assertAlmostEqual(snap_deg.weights["BTC_FLOW_D"], 0.0)
            self.assertNotIn("BTC_FLOW_D", snap_deg.active_strategies)
            ac_sum = snap_deg.weights["BTC_TREND_A"] + snap_deg.weights["BTC_CRISIS_C"]
            self.assertAlmostEqual(ac_sum, 1.0, places=5)
            self.assertAlmostEqual(snap_deg.weights["BTC_TREND_A"], 0.75, places=4)
            self.assertAlmostEqual(snap_deg.weights["BTC_CRISIS_C"], 0.25, places=4)
            self.assertEqual(vl.get_position("BTC_FLOW_D", symbol="BTC/USDT:USDT").lifecycle, StrategyLifecycle.DRAINING)

            # Clear degradation -> restores normal weights
            snap_rec = bridge_btc.set_degraded_strategies(set(), ledger=vl, symbol="BTC/USDT:USDT")
            self.assertAlmostEqual(snap_rec.weights["BTC_FLOW_D"], 0.40)
            self.assertEqual(vl.get_position("BTC_FLOW_D", symbol="BTC/USDT:USDT").lifecycle, StrategyLifecycle.ACTIVE)


class TestDataPipelineRegistryAndTemplates(unittest.TestCase):
    """P0-2, P0-4, P0-5, P1-1, P1-2, P2-1, P2-4 verification."""

    def test_binance_adapter_fetch_ohlcv_extended_to_scanner_and_tbv_degraded_skip(self):
        async def _run():
            # Mock BinanceAdapter with fapiPublicGetKlines returning 12-col native rows
            adapter = BinanceAdapter.__new__(BinanceAdapter)
            adapter.id = "binance"
            adapter._markets_loaded = True
            adapter._acquire_limit = AsyncMock()
            adapter._report_rate_headers = MagicMock()
            raw_kline = [
                1735689600000, "90000", "91000", "89500", "90500", "1200.5",
                1735703999999, "108000000", 5000, "720.3", "65000000", "0",
            ]
            adapter._ex = SimpleNamespace(
                market_id=lambda sym: "BTCUSDT",
                timeframes={"4h": "4h"},
                fapiPublicGetKlines=AsyncMock(return_value=[raw_kline]),
                fetch_ohlcv=AsyncMock(return_value=[]),
            )
            backend = AdapterBackend(adapter)
            rows = await backend.fetch_ohlcv_extended("BTC/USDT:USDT", timeframe="4h", limit=10)
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]), 7)
            self.assertAlmostEqual(rows[0][6], 720.3)

            bars = bars_from_ohlcv_rows(
                rows, symbol="BTC/USDT:USDT", timeframe="4h", now_ms=1735689600000 + TF_MS["4h"] + 1000
            )
            self.assertEqual(len(bars), 1)
            self.assertEqual(bars[0].taker_buy_volume, Decimal("720.3"))

            # Verify scanner triggers data_degraded_skip + bridge degradation when TBV is None
            start_4h = _utc_ms(2025, 1, 1)
            rows_6col = [
                [start_4h + i * TF_MS["4h"], 60000, 60200, 59800, 60100, 1000.0]
                for i in range(105)
            ]
            end_ts = start_4h + 106 * TF_MS["4h"]
            dbars = _make_daily_bars([60000.0 + i * 300.0 for i in range(50)])
            bridge = LiveRegimeRouterBridge(
                daily_bars=dbars,
                router_type="btc_causal_3state",
                routing_policy=BTC_ROUTED_CONS_POLICY,
                symbol="BTC/USDT:USDT",
            )
            bridge.refresh_if_due(end_ts, force=True)
            cfg = StrategyScannerConfig(
                strategy_name="Perp_Flow_Carry_Adaptive",
                symbol="BTC/USDT:USDT",
                strategy_id="BTC_FLOW_D",
                account_id="btc1",
                enable_funding=True,
                scan_interval_sec=1.0,
            )
            scanner = StrategyScanner(
                cfg,
                ohlcv_fn=lambda _s, _tf, _lim: rows_6col,
                balance_fn=lambda _c: Decimal("10000"),
                regime_bridge=bridge,
            )
            runner = _make_dummy_runner(max_open_positions=3, hedge_mode=True)
            res = await scanner.scan_and_submit(runner, now_ms=end_ts)
            self.assertEqual(res.status, "data_degraded_skip")
            self.assertAlmostEqual(bridge.weight_for_strategy("BTC_FLOW_D"), 0.0)
            self.assertAlmostEqual(
                bridge.weight_for_strategy("BTC_TREND_A") + bridge.weight_for_strategy("BTC_CRISIS_C"),
                1.0,
                places=5,
            )

        asyncio.run(_run())

    def test_client_order_id_roundtrip_tf_ms_mmr_session_24x7_and_atr_params(self):
        # P0-2: TF_MS has 1d, TIMEFRAMES unchanged
        self.assertEqual(TF_MS["1d"], 86_400_000)
        self.assertEqual(TIMEFRAMES, ("30m", "1h", "4h"))

        # P0-4: BUILTIN_STRATEGY_SPECS unchanged; BTC specs registered in DEFAULT_STRATEGY_REGISTRY
        self.assertEqual(tuple(s.canonical_id for s in BUILTIN_STRATEGY_SPECS), ("RBOT", "DMRR", "BBSS"))
        for cid, expected_tag in (
            ("BTC_TREND_A", "btctrend"),
            ("BTC_CRISIS_C", "btccris"),
            ("BTC_FLOW_D", "btcflow"),
        ):
            client_id = make_strategy_client_id("btc1", cid, "entry", f"auto-btc1-{cid}-12345", seq=0)
            self.assertLessEqual(len(client_id), 32)
            self.assertIn(f"_{expected_tag}_", client_id)
            parsed = parse_strategy_from_client_id(client_id)
            self.assertEqual(parsed, cid)

        # P0-4: _resolve_atr_params resolves BTC_Asym_Macro_Breakout -> 1d
        tf_a, _, _ = _resolve_atr_params("BTC_Asym_Macro_Breakout")
        tf_c, _, _ = _resolve_atr_params("BTC_Crisis_VolExpansion_Short")
        tf_d, _, _ = _resolve_atr_params("Perp_Flow_Carry_Adaptive")
        self.assertEqual(tf_a, "1d")
        self.assertEqual(tf_c, "4h")
        self.assertEqual(tf_d, "4h")

        # P2-4: InstrumentSpec.from_asset_profile reads profile.mmr (0.005 for BTC)
        btc_prof = build_asset_profile("BTC/USDT:USDT", raw_profile={"preset": "crypto_major", "mmr": 0.005})
        spec = InstrumentSpec.from_asset_profile(btc_prof)
        self.assertEqual(spec.maintenance_margin_rate, Decimal("0.005"))

        # P2-1: _session_status passes weekend/after-hours when is_24x7=True
        saturday_ts = _utc_ms(2025, 3, 1, 14)  # Saturday UTC
        blocked_soxl, _ = StrategyScanner._session_status(saturday_ts, is_24x7=False)
        blocked_btc, label_btc = StrategyScanner._session_status(saturday_ts, is_24x7=True)
        self.assertTrue(blocked_soxl)
        self.assertFalse(blocked_btc)
        self.assertIn("24/7", label_btc)

    def test_yaml_templates_valid_self_audit_fields_and_multi_symbol_assembly(self):
        repo_root = Path(__file__).resolve().parents[1]
        valid_audit_fields = {f.name for f in dc_fields(SelfAuditConfig)}

        for fname, expected_max_pos in (
            ("configs/examples/btc_standalone_v41.yaml", 3),
            ("configs/examples/soxl_btc_multi_asset_v41.yaml", 6),
        ):
            cfg = yaml.safe_load((repo_root / fname).read_text(encoding="utf-8"))
            # Safety redlines
            for acc_cfg in cfg["accounts"].values():
                self.assertFalse(acc_cfg["policy"]["allow_live"])
                self.assertFalse(acc_cfg["runner"]["confirm_live"])
                self.assertTrue(acc_cfg["runner"]["shadow_mode"])
                self.assertTrue(acc_cfg["hedge_mode"])
                self.assertTrue(acc_cfg["allow_virtual_subledger_concurrency"])
                self.assertEqual(acc_cfg["policy"]["max_open_positions"], expected_max_pos)

            # Audit profile exact field check (0 typos / unknown fields)
            btc_ap_raw = cfg["asset_profiles"]["BTC/USDT:USDT"]
            audit_raw = btc_ap_raw["audit_profile"]
            unknown = set(audit_raw.keys()) - valid_audit_fields
            self.assertEqual(unknown, set(), f"Unknown SelfAuditConfig fields in {fname}: {unknown}")

            btc_prof = build_asset_profile("BTC/USDT:USDT", raw_profile=btc_ap_raw)
            audit_cfg = build_audit_config(btc_prof)
            self.assertEqual(audit_cfg.dd_warn_pct, 20.0)
            self.assertEqual(audit_cfg.dd_recovery_pct, 15.0)
            self.assertEqual(audit_cfg.dd_protect_pct, 42.0)
            self.assertEqual(audit_cfg.rv20_extreme_protect_pct, 150.0)
            self.assertEqual(audit_cfg.cusum_protect_sigma, 12.5)
            self.assertAlmostEqual(audit_cfg.strategy_baseline_win_rates["BTC_TREND_A"], 0.4769)
            self.assertGreaterEqual(audit_cfg.strategy_signal_drought_warn_days["BTC_CRISIS_C"], 240.0)

            # Verify build_routing_v32_components wires btc_causal_3state + min_dwell_days=7
            with tempfile.TemporaryDirectory() as td:
                cfg_copy = json.loads(json.dumps(cfg))
                cfg_copy["routing_v32"]["snapshot_path"] = str(Path(td) / "snap.json")
                cfg_copy["routing_v32"]["virtual_ledger_path"] = str(Path(td) / "vl.json")
                acc_id = next(iter(cfg_copy["accounts"].keys()))
                rb_btc, vl_btc, lc_btc = build_routing_v32_components(
                    cfg_copy,
                    account_id=acc_id,
                    symbol="BTC/USDT:USDT",
                    multi_symbol_scoped=("SOXL/USDT:USDT" in cfg_copy["asset_profiles"]),
                )
                self.assertIsNotNone(rb_btc)
                self.assertEqual(rb_btc.router_type, "btc_causal_3state")
                self.assertEqual(rb_btc.min_dwell_days, 7)
                self.assertEqual(lc_btc.config.trading_days_per_year, 365)

                if "SOXL/USDT:USDT" in cfg_copy["asset_profiles"]:
                    rb_soxl, _, _ = build_routing_v32_components(
                        cfg_copy,
                        account_id=acc_id,
                        symbol="SOXL/USDT:USDT",
                        multi_symbol_scoped=True,
                    )
                    self.assertEqual(rb_soxl.router_type, "hmm_2state")
                    # Shared virtual ledger isolation between SOXL and BTC
                    vl_btc.record_fill("RBOT", signed_qty=Decimal("10"), price=Decimal("30"), symbol="SOXL/USDT:USDT")
                    vl_btc.record_fill("BTC_TREND_A", signed_qty=Decimal("0.1"), price=Decimal("90000"), symbol="BTC/USDT:USDT")
                    self.assertEqual(vl_btc.get_position("RBOT", symbol="SOXL/USDT:USDT").qty, Decimal("10"))
                    self.assertEqual(vl_btc.get_position("BTC_TREND_A", symbol="BTC/USDT:USDT").qty, Decimal("0.1"))
                    self.assertEqual(vl_btc.get_position("RBOT", symbol="BTC/USDT:USDT").qty, Decimal("0"))



class TestStage6AdversarialAuditRegressions(unittest.TestCase):
    """Stage 6 regression tests closing Stage 5 findings P0-AUD-1, P0-AUD-2, P1-AUD-1."""

    def test_p0_aud_1_tbv_degradation_recovery_and_override_respect(self):
        async def _run():
            start_4h = _utc_ms(2025, 1, 1)
            closes = [60000.0 + i * 10.0 for i in range(105)]
            step = TF_MS["4h"]

            def _rows(tbv_ratio: float | None):
                return [
                    [
                        start_4h + i * step,
                        c * 0.999,
                        c * 1.005,
                        c * 0.995,
                        c,
                        1000.0,
                        (1000.0 * tbv_ratio) if tbv_ratio is not None else None,
                    ]
                    for i, c in enumerate(closes)
                ]

            rows_state = {"rows": _rows(None)}
            end_ts = start_4h + len(closes) * step + 1000

            class _MockBackend:
                async def fetch_ohlcv_extended(self, symbol, *, timeframe="4h", limit=200):
                    return rows_state["rows"]

                async def fetch_funding_rate_history(self, symbol, *, limit=30):
                    return _make_funding_rows(25, end_ts=end_ts, rate=-0.00005)

            runner = _make_dummy_runner(max_open_positions=3, hedge_mode=True, backend=_MockBackend())

            with tempfile.TemporaryDirectory() as td:
                vl = PersistentVirtualLedger(
                    state_path=Path(td) / "vl.json",
                    symbol="BTC/USDT:USDT",
                    account_id="btc1",
                    strategy_ids=("BTC_TREND_A", "BTC_CRISIS_C", "BTC_FLOW_D"),
                )
                vl.update_equity(Decimal("10000"))

                dbars = _make_daily_bars([60000.0 + i * 200.0 for i in range(60)])
                bridge = LiveRegimeRouterBridge(
                    daily_bars=dbars,
                    router_type="btc_causal_3state",
                    min_dwell_days=7,
                    routing_policy=BTC_ROUTED_CONS_POLICY,
                    symbol="BTC/USDT:USDT",
                    account_id="btc1",
                    trading_days_per_year=365,
                )
                bridge.refresh_if_due(end_ts, force=True)

                cfg = StrategyScannerConfig(
                    strategy_name="Perp_Flow_Carry_Adaptive",
                    symbol="BTC/USDT:USDT",
                    strategy_id="BTC_FLOW_D",
                    account_id="btc1",
                    enable_funding=True,
                    scan_interval_sec=1.0,
                )
                scanner = StrategyScanner(
                    cfg,
                    balance_fn=lambda _c: Decimal("10000"),
                    regime_bridge=bridge,
                    virtual_ledger=vl,
                )

                orig_flow_weight = bridge.weight_for_strategy("BTC_FLOW_D")
                self.assertGreater(orig_flow_weight, 0.0)

                # 1. Missing TBV while flat -> Fail-Closed degradation
                res1 = await scanner.scan_and_submit(runner, now_ms=end_ts)
                self.assertEqual(res1.status, "data_degraded_skip")
                self.assertIn("BTC_FLOW_D", bridge.degraded_strategies)
                self.assertTrue(bridge.is_strategy_degraded("BTC_FLOW_D"))
                self.assertAlmostEqual(bridge.weight_for_strategy("BTC_FLOW_D"), 0.0)
                self.assertFalse(bridge.is_strategy_allowed_new_entry("BTC_FLOW_D"))

                # 2. Next bar STILL missing TBV -> probes OHLCV, remains degraded (NOT regime_blocked)
                closes.append(61060.0)
                rows_state["rows"] = _rows(None)
                end_ts2 = start_4h + len(closes) * step + 1000
                res2 = await scanner.scan_and_submit(runner, now_ms=end_ts2)
                self.assertEqual(res2.status, "data_degraded_skip")
                self.assertIn("BTC_FLOW_D", bridge.degraded_strategies)
                self.assertAlmostEqual(bridge.weight_for_strategy("BTC_FLOW_D"), 0.0)

                # 3. TBV recovers -> automatically clears degradation, restores weight, submits entry!
                closes.append(61070.0)
                rows_state["rows"] = _rows(0.58)
                end_ts3 = start_4h + len(closes) * step + 1000
                res3 = await scanner.scan_and_submit(runner, now_ms=end_ts3)
                self.assertNotIn("BTC_FLOW_D", bridge.degraded_strategies)
                self.assertAlmostEqual(bridge.weight_for_strategy("BTC_FLOW_D"), orig_flow_weight)
                self.assertTrue(bridge.is_strategy_allowed_new_entry("BTC_FLOW_D"))
                self.assertEqual(res3.status, "submitted")
                self.assertEqual(len(runner._submitted), 1)

                # 4. Safety: if simultaneously overridden to FORCE_OFF, TBV recovery clears
                #    data degradation ONLY and still respects regime_blocked (zero unauthorized entry)
                runner._intents.clear()
                bridge.mark_strategy_degraded("BTC_FLOW_D", True, ledger=vl, symbol="BTC/USDT:USDT")
                bridge.set_manual_override(ManualRoutingOverride.FORCE_OFF, reason="ops_halt", as_of_ts=end_ts3)
                closes.append(61080.0)
                rows_state["rows"] = _rows(0.58)
                end_ts4 = start_4h + len(closes) * step + 1000
                res4 = await scanner.scan_and_submit(runner, now_ms=end_ts4)
                self.assertNotIn("BTC_FLOW_D", bridge.degraded_strategies)
                self.assertEqual(res4.status, "regime_blocked")
                self.assertEqual(len(runner._submitted), 1)

        asyncio.run(_run())

    def test_p0_aud_2_closing_intent_blocks_reverse_ledger_drift_and_resolve_guard(self):
        async def _run():
            start_4h = _utc_ms(2025, 1, 1)
            closes = [60000.0 + i * 10.0 for i in range(105)]
            step = TF_MS["4h"]

            def _rows(tbv_ratio: float):
                return [
                    [
                        start_4h + i * step,
                        c * 0.999,
                        c * 1.005,
                        c * 0.995,
                        c,
                        1000.0,
                        1000.0 * tbv_ratio,
                    ]
                    for i, c in enumerate(closes)
                ]

            rows_state = {"rows": _rows(0.58)}
            fr_state = {"rate": -0.00005}
            end_ts = start_4h + len(closes) * step + 1000

            class _MockBackend:
                async def fetch_ohlcv_extended(self, symbol, *, timeframe="4h", limit=200):
                    return rows_state["rows"]

                async def fetch_funding_rate_history(self, symbol, *, limit=30):
                    return _make_funding_rows(25, end_ts=end_ts, rate=fr_state["rate"])

            runner = _make_dummy_runner(max_open_positions=3, hedge_mode=True, backend=_MockBackend())

            # Simulate limit close order resting on book (status stays CLOSING, not CLOSED)
            async def _pending_force_exit(intent_id: str, *, reason: str = "", **_kw):
                runner._exited.append((intent_id, reason))
                rec = runner._intents.get(intent_id)
                if rec is not None:
                    rec.status = IntentStatus.CLOSING
                return rec

            runner.force_exit_intent = _pending_force_exit

            with tempfile.TemporaryDirectory() as td:
                vl = PersistentVirtualLedger(
                    state_path=Path(td) / "vl.json",
                    symbol="BTC/USDT:USDT",
                    account_id="btc1",
                    strategy_ids=("BTC_TREND_A", "BTC_CRISIS_C", "BTC_FLOW_D"),
                )
                vl.update_equity(Decimal("10000"))

                dbars = _make_daily_bars([60000.0 + i * 200.0 for i in range(60)])
                bridge = LiveRegimeRouterBridge(
                    daily_bars=dbars,
                    router_type="btc_causal_3state",
                    min_dwell_days=7,
                    routing_policy=BTC_ROUTED_CONS_POLICY,
                    symbol="BTC/USDT:USDT",
                    account_id="btc1",
                    trading_days_per_year=365,
                )
                bridge.refresh_if_due(end_ts, force=True)

                cfg = StrategyScannerConfig(
                    strategy_name="Perp_Flow_Carry_Adaptive",
                    symbol="BTC/USDT:USDT",
                    strategy_id="BTC_FLOW_D",
                    account_id="btc1",
                    enable_funding=True,
                    scan_interval_sec=1.0,
                )
                scanner = StrategyScanner(
                    cfg,
                    balance_fn=lambda _c: Decimal("10000"),
                    regime_bridge=bridge,
                    virtual_ledger=vl,
                )

                # 1. Open LONG
                res1 = await scanner.scan_and_submit(runner, now_ms=end_ts)
                self.assertEqual(res1.status, "submitted")
                vl.record_fill(
                    "BTC_FLOW_D",
                    signed_qty=Decimal("0.10"),
                    price=Decimal("61000"),
                    symbol="BTC/USDT:USDT",
                    intent_id=res1.intent_id,
                    hard_sl=Decimal("58000"),
                    ts_ms=end_ts,
                )

                # 2. REVERSE signal while force_exit returns CLOSING -> MUST NOT clear ledger or submit SHORT!
                closes.append(61000.0)
                rows_state["rows"] = _rows(0.41)
                fr_state["rate"] = 0.0004
                scanner._funding_cache_ts_ms = None
                end_ts2 = start_4h + len(closes) * step + 1000
                res2 = await scanner.scan_and_submit(runner, now_ms=end_ts2)
                self.assertEqual(res2.status, "reverse_waiting_flat")
                self.assertEqual(len(runner._submitted), 1)
                self.assertEqual(len(runner.store.list_non_terminal_intents()), 1)
                self.assertTrue(vl.get_position("BTC_FLOW_D", symbol="BTC/USDT:USDT").is_open)

                # 3. Even if virtual_ledger were flat, _resolve_open_strategy_position MUST still detect
                #    in-flight CLOSING intent in runner.store and block any new entry
                vl.close_position("BTC_FLOW_D", symbol="BTC/USDT:USDT", ts_ms=end_ts2)
                self.assertFalse(vl.get_position("BTC_FLOW_D", symbol="BTC/USDT:USDT").is_open)
                resolved_pos, resolved_iid = scanner._resolve_open_strategy_position(runner, "BTC_FLOW_D")
                self.assertIsNotNone(resolved_pos)
                self.assertEqual(resolved_iid, res1.intent_id)
                self.assertEqual(getattr(resolved_pos, "intent_status", None), IntentStatus.CLOSING)

                closes.append(60950.0)
                rows_state["rows"] = _rows(0.41)
                end_ts3 = start_4h + len(closes) * step + 1000
                res3 = await scanner.scan_and_submit(runner, now_ms=end_ts3)
                self.assertEqual(res3.status, "exit_pending")
                self.assertEqual(res3.detail, "intent_closing_in_flight")
                self.assertEqual(len(runner._submitted), 1)

                # 4. Also test EXIT path when force_exit returns CLOSING (ledger stays open)
                runner._intents[res1.intent_id].status = IntentStatus.ACTIVE
                vl.record_fill(
                    "BTC_FLOW_D",
                    signed_qty=Decimal("0.10"),
                    price=Decimal("61000"),
                    symbol="BTC/USDT:USDT",
                    intent_id=res1.intent_id,
                    hard_sl=Decimal("58000"),
                    ts_ms=end_ts,
                )
                # Force DRAINING so REVERSE routes to EXIT-only branch
                bridge.set_manual_override(ManualRoutingOverride.FORCE_DRAINING, reason="test_exit", as_of_ts=end_ts3)
                closes.append(60900.0)
                rows_state["rows"] = _rows(0.41)
                end_ts4 = start_4h + len(closes) * step + 1000
                res4 = await scanner.scan_and_submit(runner, now_ms=end_ts4)
                self.assertEqual(res4.status, "exit_pending")
                self.assertTrue(vl.get_position("BTC_FLOW_D", symbol="BTC/USDT:USDT").is_open)

                # 5. Once intent actually transitions to CLOSED & ledger closes, scanner cleanly opens new position
                runner._intents[res1.intent_id].status = IntentStatus.CLOSED
                vl.close_position("BTC_FLOW_D", symbol="BTC/USDT:USDT", ts_ms=end_ts4)
                bridge.set_manual_override(ManualRoutingOverride.AUTO, reason="resume", as_of_ts=end_ts4)
                closes.append(60850.0)
                rows_state["rows"] = _rows(0.41)
                end_ts5 = start_4h + len(closes) * step + 1000
                res5 = await scanner.scan_and_submit(runner, now_ms=end_ts5)
                self.assertEqual(res5.status, "submitted")
                self.assertEqual(res5.direction, str(TradeDirection.SHORT))
                self.assertEqual(len(runner._submitted), 2)

        asyncio.run(_run())

    def test_p1_aud_1_update_sl_failure_no_overwrite_and_opened_ts_preserves_excursion(self):
        # Part A: VirtualStrategyPosition opened_ts_ms persistence & legacy fallback
        with tempfile.TemporaryDirectory() as td:
            vl_path = Path(td) / "vl.json"
            vl = PersistentVirtualLedger(
                state_path=vl_path,
                symbol="BTC/USDT:USDT",
                account_id="btc1",
                strategy_ids=("BTC_CRISIS_C",),
            )
            t_open = _utc_ms(2025, 2, 1, 0)
            vl.record_fill(
                "BTC_CRISIS_C",
                signed_qty=Decimal("-0.10"),
                price=Decimal("75000"),
                symbol="BTC/USDT:USDT",
                hard_sl=Decimal("80000"),
                ts_ms=t_open,
            )
            pos = vl.get_position("BTC_CRISIS_C", symbol="BTC/USDT:USDT")
            self.assertEqual(pos.opened_ts_ms, t_open)
            # Round-trip from disk
            vl2 = PersistentVirtualLedger(
                state_path=vl_path,
                symbol="BTC/USDT:USDT",
                account_id="btc1",
                strategy_ids=("BTC_CRISIS_C",),
            )
            self.assertEqual(vl2.get_position("BTC_CRISIS_C", symbol="BTC/USDT:USDT").opened_ts_ms, t_open)

            # Legacy dict without opened_ts_ms falls back cleanly to updated_ts_ms
            legacy_pos = VirtualStrategyPosition.from_dict(
                {
                    "strategy_id": "BTC_CRISIS_C",
                    "symbol": "BTC/USDT:USDT",
                    "qty": "-0.10",
                    "entry_price": "75000",
                    "updated_ts_ms": t_open,
                }
            )
            self.assertEqual(legacy_pos.opened_ts_ms, t_open)

        # Part B: BTC_CRISIS_C excursion window uses opened_ts_ms (not truncated by updated_ts_ms)
        start_1d = _utc_ms(2025, 1, 1)
        closes_1d = [100000.0 - i * 400.0 for i in range(75)]
        bars_1d = _make_1d_bars(closes_1d, start_ts=start_1d)
        end_1d = bars_1d[-1].ts

        start_4h = end_1d - 119 * TF_MS["4h"]
        # Create a trough at bar -6 (price 61000), then modest bounce to 62500 with high ATR so cand_stop > cur_close
        closes_4h = [74000.0 - i * 20.0 for i in range(113)] + [
            65000.0, 61000.0, 62000.0, 62200.0, 62400.0, 62500.0, 62500.0
        ]
        bars_4h = _make_4h_bars(closes_4h, start_ts=start_4h, tbv_ratio=0.40, vol_spike_last=True)
        fr_panic = _make_funding_rows(30, end_ts=end_1d, rate=-0.0004)
        feed_panic = CausalMarketFeed(
            bars_by_tf={"4h": bars_4h, "1d": bars_1d},
            enable_derivatives=False,
            enable_funding=True,
            funding_rows=fr_panic,
        )
        strat = BTCCrisisCVolShortStrategy(feed_panic, symbol="BTC/USDT:USDT")
        snap = feed_panic.snapshot_for_bar(bars_4h[-1], "4h")

        # Opened at bar -8 (before trough at -6), updated_ts_ms pushed to bar -2 (after trough)
        pos_with_opened = SimpleNamespace(
            side="short",
            qty=Decimal("-0.1"),
            entry_price=Decimal("72000"),
            hard_sl=Decimal("78000"),
            opened_ts_ms=bars_4h[-8].ts,
            updated_ts_ms=bars_4h[-2].ts,
        )
        pos_truncated = SimpleNamespace(
            side="short",
            qty=Decimal("-0.1"),
            entry_price=Decimal("72000"),
            hard_sl=Decimal("78000"),
            updated_ts_ms=bars_4h[-2].ts,
        )
        act_full = strat.evaluate_open_position(SimpleNamespace(equity=lambda: Decimal("10000")), bars_4h[-1], snap, pos_with_opened)
        act_trunc = strat.evaluate_open_position(SimpleNamespace(equity=lambda: Decimal("10000")), bars_4h[-1], snap, pos_truncated)
        self.assertEqual(act_full.action, "UPDATE_SL")
        self.assertEqual(act_full.reason, "PANIC_TIGHTEN_SL")
        # Full excursion window includes the 58000 trough -> much tighter SL than truncated window!
        self.assertIsNotNone(act_full.new_stop_loss)
        self.assertIsNotNone(act_trunc.new_stop_loss)
        self.assertLess(act_full.new_stop_loss, act_trunc.new_stop_loss - Decimal("1000"))

        # Part C: Scanner UPDATE_SL must NOT overwrite vpos.hard_sl when runner fails / does not replace SL,
        #         and MUST preserve vpos.opened_ts_ms when runner succeeds.
        async def _run_scanner_sl():
            t0 = bars_4h[-8].ts
            end_ts = bars_4h[-1].ts + TF_MS["4h"] + 1000
            rows_1d = [[b.ts, float(b.open), float(b.high), float(b.low), float(b.close), float(b.volume)] for b in bars_1d]
            rows_4h = [[b.ts, float(b.open), float(b.high), float(b.low), float(b.close), float(b.volume), float(b.taker_buy_volume)] for b in bars_4h]

            class _SLBackend:
                async def fetch_ohlcv_extended(self, symbol, *, timeframe="4h", limit=200):
                    return rows_1d if timeframe == "1d" else rows_4h

                async def fetch_funding_rate_history(self, symbol, *, limit=30):
                    return fr_panic

            runner = _make_dummy_runner(max_open_positions=3, hedge_mode=True, backend=_SLBackend())
            seed_intent = TradeIntent(
                intent_id="seed-crisis-short",
                exchange="binance",
                symbol="BTC/USDT:USDT",
                market_type=MarginMode.ISOLATED,
                direction=TradeDirection.SHORT,
                execution_mode=ExecutionMode.BRACKET,
                entry_price=Decimal("72000"),
                stop_loss=Decimal("78000"),
                risk_budget_quote=Decimal("200"),
                max_notional_quote=Decimal("15000"),
                leverage=Decimal("1.5"),
                account_id="btc1",
                strategy_id="BTC_CRISIS_C",
                dry_run=True,
            )
            runner._intents["seed-crisis-short"] = IntentRecord(
                intent_id="seed-crisis-short",
                intent=seed_intent,
                status=IntentStatus.ACTIVE,
                suggested_qty="0.1",
                effective_leverage="1.5",
                filled_qty="0.1",
                avg_entry_price="72000",
                stop_order_id="sl-orig-1",
                dry_run=True,
                updated_ts_ms=t0,
            )

            with tempfile.TemporaryDirectory() as td:
                vl = PersistentVirtualLedger(
                    state_path=Path(td) / "vl.json",
                    symbol="BTC/USDT:USDT",
                    account_id="btc1",
                    strategy_ids=("BTC_TREND_A", "BTC_CRISIS_C", "BTC_FLOW_D"),
                )
                vl.update_equity(Decimal("10000"))
                vl.record_fill(
                    "BTC_CRISIS_C",
                    signed_qty=Decimal("-0.10"),
                    price=Decimal("72000"),
                    symbol="BTC/USDT:USDT",
                    intent_id="seed-crisis-short",
                    hard_sl=Decimal("78000"),
                    stop_order_id="sl-orig-1",
                    ts_ms=t0,
                )

                cfg = StrategyScannerConfig(
                    strategy_name="BTC_Crisis_VolExpansion_Short",
                    symbol="BTC/USDT:USDT",
                    strategy_id="BTC_CRISIS_C",
                    account_id="btc1",
                    enable_funding=True,
                    scan_interval_sec=1.0,
                )
                scanner = StrategyScanner(
                    cfg,
                    balance_fn=lambda _c: Decimal("10000"),
                    virtual_ledger=vl,
                )

                # Case 1: update_stop_loss_price returns unchanged rec (not replaced) -> hard_sl unchanged!
                res_noop = await scanner.scan_and_submit(runner, now_ms=end_ts)
                self.assertEqual(res_noop.status, "sl_update_skipped")
                vpos = vl.get_position("BTC_CRISIS_C", symbol="BTC/USDT:USDT")
                self.assertEqual(vpos.hard_sl, Decimal("78000"))
                self.assertEqual(vpos.opened_ts_ms, t0)
                self.assertEqual(vpos.updated_ts_ms, t0)

                # Case 2: update_stop_loss_price raises exception -> hard_sl unchanged!
                async def _failing_sl(*_a, **_kw):
                    raise RuntimeError("exchange_sl_rejected")

                runner.update_stop_loss_price = _failing_sl
                scanner._last_eval_bar_ts = None
                res_fail = await scanner.scan_and_submit(runner, now_ms=end_ts + 5000)
                self.assertEqual(res_fail.status, "sl_update_skipped")
                vpos = vl.get_position("BTC_CRISIS_C", symbol="BTC/USDT:USDT")
                self.assertEqual(vpos.hard_sl, Decimal("78000"))
                self.assertEqual(vpos.opened_ts_ms, t0)

                # Case 3: update_stop_loss_price succeeds (new stop_order_id) -> updates hard_sl, preserves opened_ts_ms!
                async def _success_sl(intent_id: str, *, new_stop_price: Decimal, **_kw):
                    rec = runner._intents[intent_id]
                    rec.stop_order_id = "sl-replaced-2"
                    return rec

                runner.update_stop_loss_price = _success_sl
                scanner._last_eval_bar_ts = None
                res_ok = await scanner.scan_and_submit(runner, now_ms=end_ts + 10000)
                self.assertEqual(res_ok.status, "sl_updated")
                vpos = vl.get_position("BTC_CRISIS_C", symbol="BTC/USDT:USDT")
                self.assertLess(vpos.hard_sl, Decimal("78000"))
                self.assertEqual(vpos.stop_order_id, "sl-replaced-2")
                self.assertEqual(vpos.opened_ts_ms, t0)
                self.assertEqual(vpos.updated_ts_ms, end_ts + 10000)

        asyncio.run(_run_scanner_sl())



class TestStageOpt3DynamicLeverageOpt(unittest.TestCase):
    """Stage Opt-3 regression & E2E tests for TIER_3.0X_OPT (H1_chop1.15) & P0/P1/P2 fixes."""

    @staticmethod
    def _make_daily_bars_vol_profile(n_days: int, *, daily_ret_fn) -> list[DailyBar]:
        start = date(2025, 1, 1)
        bars: list[DailyBar] = []
        px = 50000.0
        for i in range(n_days):
            if i > 0:
                px *= 1.0 + daily_ret_fn(i)
            bars.append(
                DailyBar(
                    bar_date=start + timedelta(days=i),
                    open=px * 0.998,
                    high=px * 1.01,
                    low=px * 0.99,
                    close=px,
                    volume=1000.0,
                )
            )
        return bars

    def test_dual_window_vol_cold_start_and_slow_recovery(self):
        # First 45 days: high volatility (+/-4% alternating), next 25 days: calm (+/-0.4% alternating)
        def _ret(i: int) -> float:
            amp = 0.04 if i <= 45 else 0.004
            return amp if (i % 2 == 0) else -amp

        bars = self._make_daily_bars_vol_profile(75, daily_ret_fn=_ret)
        cfg = DynamicLeverageConfig(
            enable_vol_targeting=True,
            vol_lookback_days=20,
            vol_slow_lookback_days=60,
            trading_days_per_year=365,
            target_annual_vol=0.85,
            vol_mult_min=0.55,
            vol_mult_max=1.90,
            regime_vol_mult_max={" range_chop ": 1.15},
        )
        # P1-3: immutable MappingProxyType with uppercase normalized keys
        self.assertEqual(dict(cfg.regime_vol_mult_max), {"RANGE_CHOP": 1.15})
        with self.assertRaises(TypeError):
            cfg.regime_vol_mult_max["TREND_BULL"] = 1.50  # type: ignore[index]

        # Validation errors
        with self.assertRaises(ValueError):
            DynamicLeverageConfig(vol_lookback_days=20, vol_slow_lookback_days=10)
        with self.assertRaises(ValueError):
            DynamicLeverageConfig(
                vol_mult_min=0.55, vol_mult_max=1.90, regime_vol_mult_max={"RANGE_CHOP": 2.50}
            )

        lc = DynamicLeverageController(bars, config=cfg)

        # Day 25 (21-60d cold start): rv_slow is None -> safely falls back to rv_fast
        day25_ts = int(datetime(2025, 1, 27, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        rv_fast_25 = lc._causal_annualized_vol_window(day25_ts, 20)
        rv_slow_25 = lc._causal_annualized_vol_window(day25_ts, 60)
        self.assertIsNotNone(rv_fast_25)
        self.assertIsNone(rv_slow_25)
        dec25 = lc.evaluate(day25_ts, total_equity=10000.0)
        self.assertAlmostEqual(dec25.realized_annual_vol, rv_fast_25, places=6)

        # Day 70 (after 25 calm days): rv_fast is low, rv_slow still high -> conservative max(rv20, rv60)
        day70_ts = int(datetime(2025, 3, 13, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        rv_fast_70 = lc._causal_annualized_vol_window(day70_ts, 20)
        rv_slow_70 = lc._causal_annualized_vol_window(day70_ts, 60)
        self.assertIsNotNone(rv_fast_70)
        self.assertIsNotNone(rv_slow_70)
        self.assertLess(rv_fast_70, rv_slow_70)
        dec70 = lc.evaluate(day70_ts, total_equity=10000.0)
        self.assertAlmostEqual(dec70.realized_annual_vol, rv_slow_70, places=6)

    def test_regime_vol_mult_max_boost_and_cap_and_dyn_boost_reason(self):
        # Calm 70 days -> rv ~ 0.15 -> raw vol_mult > 1.90 -> clamped to 1.90
        bars = self._make_daily_bars_vol_profile(
            70, daily_ret_fn=lambda i: 0.004 if (i % 2 == 0) else -0.004
        )
        cfg = DynamicLeverageConfig(
            enable_vol_targeting=True,
            vol_lookback_days=20,
            vol_slow_lookback_days=60,
            trading_days_per_year=365,
            target_annual_vol=0.85,
            vol_mult_min=0.55,
            vol_mult_max=1.90,
            regime_vol_mult_max={"RANGE_CHOP": 1.15},
            max_strategy_leverage=3.00,
            max_gross_leverage=3.00,
            max_alloc_stop_risk_pct=0.15,
        )
        lc = DynamicLeverageController(bars, config=cfg)
        ts = int(datetime(2025, 3, 15, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

        # TREND_BULL & BEAR_CRASH -> full 1.90x boost, no reg_cap tag
        dec_bull = lc.evaluate(ts, total_equity=10000.0, regime="TREND_BULL")
        self.assertAlmostEqual(dec_bull.vol_multiplier, 1.90, places=6)
        self.assertNotIn("reg_cap=", dec_bull.reason)

        dec_bear = lc.evaluate(ts, total_equity=10000.0, regime="BEAR_CRASH")
        self.assertAlmostEqual(dec_bear.vol_multiplier, 1.90, places=6)
        self.assertNotIn("reg_cap=", dec_bear.reason)

        # RANGE_CHOP (case & whitespace insensitive) -> capped at 1.15x with reg_cap tag
        dec_chop = lc.evaluate(ts, total_equity=10000.0, regime=" range_chop ")
        self.assertAlmostEqual(dec_chop.vol_multiplier, 1.15, places=6)
        self.assertIn("reg_cap=RANGE_CHOP:1.15", dec_chop.reason)

        # P2-2: cap_entry_sizing emits dyn_boost tag when leverage_multiplier > 1.0
        prec = MarketPrecision(
            price_tick=Decimal("0.1"),
            amount_step=Decimal("0.001"),
            min_amount=Decimal("0.001"),
            min_notional=Decimal("5"),
        )
        adj = lc.cap_entry_sizing(
            decision=dec_bull,
            side=Side.BUY,
            entry_price=Decimal("50000"),
            hard_sl=Decimal("47500"),  # 5% stop -> stop_risk_cap = 0.15 / 0.05 = 3.0x
            allocated_equity=Decimal("1000"),
            requested_leverage=Decimal("1.5"),
            precision=prec,
        )
        self.assertTrue(adj.accepted)
        self.assertGreater(adj.effective_leverage, 2.5)
        self.assertTrue(any(r.startswith("dyn_boost:1.900") for r in adj.cap_reasons))

    def test_p0_1_strategy_scanner_e2e_vol_mult_boost_and_chop_cap(self):
        """E2E check that StrategyScanner._build_intent_from_plan actually boosts leverage/notional."""
        bars = self._make_daily_bars_vol_profile(
            70, daily_ret_fn=lambda i: 0.004 if (i % 2 == 0) else -0.004
        )
        cfg = DynamicLeverageConfig(
            enable_vol_targeting=True,
            vol_lookback_days=20,
            vol_slow_lookback_days=60,
            trading_days_per_year=365,
            target_annual_vol=0.85,
            vol_mult_min=0.55,
            vol_mult_max=1.90,
            regime_vol_mult_max={"RANGE_CHOP": 1.15},
            max_strategy_leverage=3.00,
            max_gross_leverage=3.00,
            max_alloc_stop_risk_pct=0.15,
        )
        lc = DynamicLeverageController(bars, config=cfg)
        ts = int(datetime(2025, 3, 15, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        prec = MarketPrecision(
            price_tick=Decimal("0.1"),
            amount_step=Decimal("0.001"),
            min_amount=Decimal("0.001"),
            min_notional=Decimal("5"),
        )
        policy = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_single_risk_pct=Decimal("0.15"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=3,
            max_leverage=Decimal("3.00"),
            allow_live=False,
        )
        runner = SimpleNamespace(policy=policy)
        scanner = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="BTC_Asym_Macro_Breakout",
                symbol="BTC/USDT:USDT",
                strategy_id="BTC_TREND_A",
                max_leverage=3.0,
                max_risk_per_trade=0.12,
            ),
            leverage_controller=lc,
        )
        entry_bar = Bar(
            ts=ts,
            open=Decimal("50000"),
            high=Decimal("50200"),
            low=Decimal("49800"),
            close=Decimal("50000"),
            volume=Decimal("100"),
        )
        plan = SimpleNamespace(
            side=Side.BUY,
            hard_sl=Decimal("47500"),  # 5% stop
            sizing=SimpleNamespace(target_leverage=Decimal("1.50")),
            tp1_frac=Decimal("0"),
            tp1_price=None,
            tp2_price=None,
            note="e2e_boost",
        )
        alloc_eq = Decimal("1000")

        # 1. TREND_BULL: vol_mult=1.90 -> 1.50 * 1.90 = 2.85x (boosted above plan_lev=1.50!)
        dec_bull = lc.evaluate(ts, total_equity=3000.0, regime="TREND_BULL")
        adj_bull = lc.cap_entry_sizing(
            decision=dec_bull,
            side=plan.side,
            entry_price=entry_bar.close,
            hard_sl=plan.hard_sl,
            allocated_equity=alloc_eq,
            requested_leverage=plan.sizing.target_leverage,
            precision=prec,
        )
        intent_bull = scanner._build_intent_from_plan(
            intent_id="opt3-bull",
            plan=plan,
            entry_bar=entry_bar,
            precision=prec,
            equity=alloc_eq,
            runner=runner,
            now_ms=ts,
            leverage_override=Decimal(f"{adj_bull.effective_leverage:.4f}"),
            notional_override=adj_bull.notional,
        )
        self.assertIsNotNone(intent_bull)
        self.assertGreater(intent_bull.leverage, Decimal("2.50"))
        self.assertGreater(intent_bull.max_notional_quote, Decimal("2500"))

        # 2. RANGE_CHOP: vol_mult=1.15 -> 1.50 * 1.15 = 1.725x (boosted above 1.50, capped below 2.0)
        dec_chop = lc.evaluate(ts, total_equity=3000.0, regime="RANGE_CHOP")
        adj_chop = lc.cap_entry_sizing(
            decision=dec_chop,
            side=plan.side,
            entry_price=entry_bar.close,
            hard_sl=plan.hard_sl,
            allocated_equity=alloc_eq,
            requested_leverage=plan.sizing.target_leverage,
            precision=prec,
        )
        intent_chop = scanner._build_intent_from_plan(
            intent_id="opt3-chop",
            plan=plan,
            entry_bar=entry_bar,
            precision=prec,
            equity=alloc_eq,
            runner=runner,
            now_ms=ts,
            leverage_override=Decimal(f"{adj_chop.effective_leverage:.4f}"),
            notional_override=adj_chop.notional,
        )
        self.assertIsNotNone(intent_chop)
        self.assertGreater(intent_chop.leverage, Decimal("1.60"))
        self.assertLess(intent_chop.leverage, Decimal("1.80"))

        # 3. Downstream policy.max_leverage hard cap still respected (e.g., policy=2.00)
        runner_cap2 = SimpleNamespace(
            policy=AccountRiskPolicy(
                max_single_risk_quote=Decimal("5000"),
                max_single_risk_pct=Decimal("0.15"),
                max_daily_loss_quote=Decimal("5000"),
                max_open_positions=3,
                max_leverage=Decimal("2.00"),
                allow_live=False,
            )
        )
        intent_capped = scanner._build_intent_from_plan(
            intent_id="opt3-cap2",
            plan=plan,
            entry_bar=entry_bar,
            precision=prec,
            equity=alloc_eq,
            runner=runner_cap2,
            now_ms=ts,
            leverage_override=Decimal(f"{adj_bull.effective_leverage:.4f}"),
            notional_override=adj_bull.notional,
        )
        self.assertIsNotNone(intent_capped)
        self.assertEqual(intent_capped.leverage, Decimal("2.00"))
        self.assertLessEqual(intent_capped.max_notional_quote, Decimal("2000.00"))

    def test_p1_1_and_p1_2_extra_forwarding_and_daily_bars_sync(self):
        # P1-1: _scanner_kwargs_from_extra forwards max_leverage & max_risk_per_trade
        kw = _scanner_kwargs_from_extra({"max_leverage": "3.0", "max_risk_per_trade": "0.12"})
        self.assertAlmostEqual(kw["max_leverage"], 3.0)
        self.assertAlmostEqual(kw["max_risk_per_trade"], 0.12)

        # StrategyScannerConfig validation
        with self.assertRaises(ValueError):
            StrategyScannerConfig(strategy_name="BTC_Asym_Macro_Breakout", max_leverage=0.0)
        with self.assertRaises(ValueError):
            StrategyScannerConfig(strategy_name="BTC_Asym_Macro_Breakout", max_risk_per_trade=1.5)

        # BTC strategy defaults updated to 3.0 / 0.12
        self.assertAlmostEqual(BTCTrendABreakoutStrategy().max_leverage, 3.0)
        self.assertAlmostEqual(BTCTrendABreakoutStrategy().max_risk_per_trade, 0.12)
        self.assertAlmostEqual(BTCCrisisCVolShortStrategy().max_leverage, 3.0)
        self.assertAlmostEqual(BTCFlowDPerpCarryStrategy().max_leverage, 3.0)

        # P1-2: build_routing_v32_components hydrates leverage_controller from daily_bars
        bars = self._make_daily_bars_vol_profile(
            65, daily_ret_fn=lambda i: 0.01 if (i % 2 == 0) else -0.01
        )
        with tempfile.TemporaryDirectory() as td:
            raw_cfg = {
                "asset_profiles": {"BTC/USDT:USDT": {"preset": "crypto_major"}},
                "routing_v32": {
                    "enabled": True,
                    "enabled_accounts": ["btc1"],
                    "snapshot_path": str(Path(td) / "snap.json"),
                    "virtual_ledger_path": str(Path(td) / "vl.json"),
                    "by_symbol": {
                        "BTC/USDT:USDT": {
                            "router_type": "btc_causal_3state",
                            "min_dwell_days": 7,
                            "min_history_bars": 35,
                            "dynamic_leverage": {
                                "enable_vol_targeting": True,
                                "vol_lookback_days": 20,
                                "vol_slow_lookback_days": 60,
                                "target_annual_vol": 0.85,
                                "vol_mult_min": 0.55,
                                "vol_mult_max": 1.90,
                                "regime_vol_mult_max": {"RANGE_CHOP": 1.15},
                            },
                        }
                    },
                },
            }
            rb, _vl, lc = build_routing_v32_components(
                raw_cfg, account_id="btc1", symbol="BTC/USDT:USDT", daily_bars=bars
            )
            self.assertIsNotNone(rb)
            self.assertIsNotNone(lc)
            ts = int(datetime(2025, 3, 10, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
            dec = lc.evaluate(ts, total_equity=10000.0, regime="TREND_BULL")
            self.assertIsNotNone(dec.realized_annual_vol)
            self.assertNotIn("warmup", dec.reason)

            # P1-2: StrategyScanner daily refresh syncs _history_bars into an initially empty leverage_controller
            lc_empty = DynamicLeverageController((), config=lc.config)
            self.assertIsNone(lc_empty.evaluate(ts, total_equity=10000.0).realized_annual_vol)

            async def _run_refresh():
                scanner = StrategyScanner(
                    StrategyScannerConfig(
                        strategy_name="BTC_Asym_Macro_Breakout",
                        symbol="BTC/USDT:USDT",
                        strategy_id="BTC_TREND_A",
                        scan_interval_sec=1.0,
                    ),
                    balance_fn=lambda _c: Decimal("10000"),
                    regime_bridge=rb,
                    leverage_controller=lc_empty,
                )
                next_ts = int(datetime(2025, 3, 11, 0, 5, tzinfo=timezone.utc).timestamp() * 1000)
                raw_1d = [
                    [
                        int(datetime(b.bar_date.year, b.bar_date.month, b.bar_date.day, tzinfo=timezone.utc).timestamp() * 1000),
                        b.open,
                        b.high,
                        b.low,
                        b.close,
                        b.volume,
                    ]
                    for b in bars
                ]

                class _RefreshBackend:
                    async def fetch_ohlcv(self, symbol, *, timeframe="1d", limit=1000):
                        if timeframe == "1d":
                            return raw_1d
                        return []

                    async def fetch_market_precision(self, symbol):
                        return MarketPrecision(
                            price_tick=Decimal("0.1"),
                            amount_step=Decimal("0.001"),
                            min_amount=Decimal("0.001"),
                            min_notional=Decimal("5"),
                        )

                    async def fetch_balance(self):
                        return {"USDT": {"total": Decimal("10000"), "free": Decimal("10000")}}

                mock_runner = SimpleNamespace(
                    backend=_RefreshBackend(),
                    notifier=None,
                    config=SimpleNamespace(shadow_mode=True),
                    policy=AccountRiskPolicy(
                        max_single_risk_quote=Decimal("5000"),
                        max_single_risk_pct=Decimal("0.15"),
                        max_daily_loss_quote=Decimal("5000"),
                        max_open_positions=3,
                        max_leverage=Decimal("3.00"),
                        allow_live=False,
                    ),
                    store=SimpleNamespace(
                        get_daily_realized_pnl=lambda *_a, **_kw: Decimal("0"),
                        list_active_intents=lambda *_a, **_kw: [],
                    ),
                    is_paused=False,
                    kill_switch_active=False,
                )
                # Ensure refresh_if_due triggers inside real StrategyScanner.scan_and_submit()
                rb._last_refresh_utc_date = "2025-03-09"
                await scanner.scan_and_submit(mock_runner, now_ms=next_ts)
                self.assertTrue(getattr(rb, "last_refresh_triggered", False))
                dec_after = lc_empty.evaluate(next_ts, total_equity=10000.0, regime="TREND_BULL")
                self.assertIsNotNone(dec_after.realized_annual_vol)
                self.assertNotIn("warmup", dec_after.reason)

            asyncio.run(_run_refresh())

    def test_v42_yaml_templates_tier3_opt_alignment_and_zero_unknown_fields(self):
        repo_root = Path(__file__).resolve().parents[1]
        valid_audit_fields = {f.name for f in dc_fields(SelfAuditConfig)}
        valid_dyn_fields = {f.name for f in dc_fields(DynamicLeverageConfig)}

        for fname in (
            "configs/examples/btc_standalone_v41.yaml",
            "configs/examples/soxl_btc_multi_asset_v41.yaml",
        ):
            cfg = yaml.safe_load((repo_root / fname).read_text(encoding="utf-8"))
            # P0-2 & P1-4 policy checks
            for acc_cfg in cfg["accounts"].values():
                pol = acc_cfg["policy"]
                self.assertEqual(Decimal(str(pol["max_leverage"])), Decimal("3.00"))
                self.assertEqual(Decimal(str(pol["max_single_risk_pct"])), Decimal("0.15"))
                self.assertNotIn("max_account_gross_leverage", pol)
                self.assertNotIn("max_symbol_gross_leverage", pol)
                self.assertFalse(pol["allow_live"])
                self.assertFalse(acc_cfg["runner"]["confirm_live"])
                self.assertTrue(acc_cfg["runner"]["shadow_mode"])

            # Audit profile check
            btc_ap = cfg["asset_profiles"]["BTC/USDT:USDT"]
            self.assertAlmostEqual(float(btc_ap["target_annual_vol"]), 0.85)
            audit_raw = btc_ap["audit_profile"]
            self.assertEqual(set(audit_raw.keys()) - valid_audit_fields, set())
            self.assertAlmostEqual(float(audit_raw["baseline_daily_std"]), 0.0245)
            self.assertEqual(int(audit_raw["max_underwater_days_warn"]), 500)
            self.assertAlmostEqual(float(audit_raw["dd_protect_pct"]), 42.0)

            # Dynamic leverage check (zero unknown fields + exact TIER_3.0X values, no RANGE_CHOP cap)
            dyn_raw = cfg["routing_v32"]["by_symbol"]["BTC/USDT:USDT"]["dynamic_leverage"]
            self.assertEqual(set(dyn_raw.keys()) - valid_dyn_fields, set())
            self.assertNotIn("regime_vol_mult_max", dyn_raw)
            with tempfile.TemporaryDirectory() as td:
                cfg_copy = json.loads(json.dumps(cfg))
                cfg_copy["routing_v32"]["snapshot_path"] = str(Path(td) / "snap.json")
                cfg_copy["routing_v32"]["virtual_ledger_path"] = str(Path(td) / "vl.json")
                acc_id = next(iter(cfg_copy["accounts"].keys()))
                _rb, _vl, lc = build_routing_v32_components(
                    cfg_copy,
                    account_id=acc_id,
                    symbol="BTC/USDT:USDT",
                    multi_symbol_scoped=("SOXL/USDT:USDT" in cfg_copy["asset_profiles"]),
                )
                self.assertTrue(lc.config.enable_vol_targeting)
                self.assertEqual(lc.config.vol_lookback_days, 20)
                self.assertEqual(lc.config.vol_slow_lookback_days, 60)
                self.assertAlmostEqual(lc.config.target_annual_vol, 0.85)
                self.assertAlmostEqual(lc.config.vol_mult_min, 0.55)
                self.assertAlmostEqual(lc.config.vol_mult_max, 1.90)
                self.assertIsNone(lc.config.regime_vol_mult_max)
                self.assertAlmostEqual(lc.config.max_strategy_leverage, 3.00)
                self.assertAlmostEqual(lc.config.max_gross_leverage, 3.00)
                self.assertAlmostEqual(lc.config.max_alloc_stop_risk_pct, 0.15)
                # 5-level monotonic drawdown ladder: dd_warn < caution < defensive < soft_halt < dd_protect
                self.assertLess(float(audit_raw["dd_warn_pct"]), lc.config.dd_caution_enter_pct)
                self.assertLess(lc.config.dd_caution_enter_pct, lc.config.dd_defensive_enter_pct)
                self.assertLess(lc.config.dd_defensive_enter_pct, lc.config.dd_soft_halt_enter_pct)
                self.assertLess(lc.config.dd_soft_halt_enter_pct, float(audit_raw["dd_protect_pct"]))

                # Verify SOXL segment untouched in multi-asset YAML
                if "SOXL/USDT:USDT" in cfg_copy["asset_profiles"]:
                    _rb_s, _vl_s, lc_s = build_routing_v32_components(
                        cfg_copy,
                        account_id=acc_id,
                        symbol="SOXL/USDT:USDT",
                        multi_symbol_scoped=True,
                    )
                    self.assertFalse(lc_s.config.enable_vol_targeting)
                    self.assertIsNone(lc_s.config.vol_slow_lookback_days)
                    self.assertIsNone(lc_s.config.regime_vol_mult_max)

            # Strategy YAML entries check
            by_sid = {s["strategy_id"]: s for s in cfg["strategies"]}
            self.assertAlmostEqual(float(by_sid["BTC_TREND_A"]["max_leverage"]), 3.0)
            self.assertAlmostEqual(float(by_sid["BTC_TREND_A"]["max_risk_per_trade"]), 0.12)
            self.assertAlmostEqual(float(by_sid["BTC_CRISIS_C"]["max_leverage"]), 3.0)
            self.assertAlmostEqual(float(by_sid["BTC_FLOW_D"]["max_leverage"]), 3.0)

if __name__ == "__main__":
    unittest.main()
