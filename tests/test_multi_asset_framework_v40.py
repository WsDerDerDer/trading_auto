# -*- coding: utf-8 -*-
"""Comprehensive v4.0 Multi-Asset / Multi-Account Framework Test Suite (unittest).

Covers all 8 required verification scenarios:
1. Same-account multi-symbol concurrency (SOXL/USDT:USDT + BTC/USDT:USDT):
   virtual ledger, routing, shared peak_equity, scoped self-audit isolation,
   supervisor per-scanner blocking & telegram multi-symbol overrides.
2. Multi-account multi-symbol isolation & deterministic state naming/migration
   (v3.2 -> v3.3 idempotent + anti-cross-account/symbol inheritance).
3. Crypto 24/7 (weekends, NVDA earnings, US-open 1x cap do not falsely block/cap,
   including soxl_common.py & soxl_paradigms.py) vs TradFi 252d / 365d annualization.
4. Custom pluggable strategy ID end-to-end across StrategyRegistry + RoutingPolicy +
   LiveRegimeRouterBridge + CausalM1Router + clientOrderId encode/decode.
5. Account-wide gross leverage cap + strict Fail-Closed rejection + capital_weight.
6. Seedless cross-year cold start (train_samples == 0 -> cold_start_policy
   FAIL_CLOSED vs FALLBACK_FIXED_WEIGHTS) + ExchangeAdapter funding history fallback.
7. ETHFI/RESOLV exact base precision lookup + low-priced coin ($0.005 / $0.02)
   12 short TP floors with quantize_to_step (non-10^k tick compatible).
8. 6-Year SOXL continuous perp Plan A (T1_BALANCED_SR12) real backtest zero-regression:
   Total Return +1,057.53%, CAGR +51.03%, Max DD 24.67%, 312 round trips,
   0 liquidations, 0 SelfAudit L2 false positives.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from typing import Any, Dict, List, Optional

import pytest

from exbot.asset_profile import (
    AssetClass,
    AssetProfileRegistry,
    BUILTIN_PRESETS,
    ColdStartPolicy,
    build_asset_profile,
    symbol_to_slug,
)
from exbot.audit_monitor import (
    SelfAuditConfig,
    SelfAuditJournal,
    SelfAuditMonitor,
)
from exbot.guards import (
    DEFAULT_MACRO_EVENTS_2026,
    ExecutionGuard,
    fetch_macro_events_from_calendar,
)
from exbot.intent import (
    ExecutionMode,
    TakeProfitTarget,
    TradeDirection as Direction,
    TradeIntent,
)
from exbot.live import _policy_from_profile
from exbot.planner import (
    default_precision_for_symbol,
    make_strategy_client_id,
    parse_strategy_from_client_id,
)
from exbot.regime_bridge import (
    LiveRegimeRouterBridge,
    ManualRoutingOverride,
    _active_and_weights_for_regime,
)
from exbot.risk import AccountRiskPolicy, RiskCheckContext, RiskGuard
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentStore
from exbot.strategy_scanner import StrategyScannerConfig
from exbot.supervisor import AccountContext, MultiAccountSupervisor
from exbot.telegram import TelegramBotController, TelegramConfig
from exbot.virtual_ledger import (
    PersistentVirtualLedger,
    migrate_legacy_v32_state_if_needed,
)
from exexec.exchanges.base import ExchangeAdapter
from exexec.models import FundingRate, MarketPrecision
from execution.margin_ledger import UnifiedMarginLedger
from execution.portfolio_runner import _compute_sharpe_from_daily
from routing.dynamic_leverage import DynamicLeverageConfig, DynamicLeverageController
from routing.m1_state_machine import CausalM1Router, M1FrozenCalibration
from routing.m2_causal_hmm import CausalExpandingHMMRouter, DailyBar
from routing.strategy_registry import StrategyRegistry, StrategySpec
from routing.types import AllocationDecision, RegimeState, RoutingPolicy
from strategies.soxl_data import make_instrument_spec
from strategies.soxl_paradigms import _is_blocked_session, _safe_short_tp_floor

def _resolve_soxl_6y_snapshot() -> Optional[Path]:
    for env_key in ("SOXL_MULTIYEAR_SNAPSHOT", "TWELVEDATA_BUNDLE_JSON"):
        raw = str(os.environ.get(env_key) or "").strip()
        if raw:
            cand = Path(raw).expanduser()
            if cand.is_file():
                return cand
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        repo_root / "data" / "datasets" / "twelvedata_bundle" / "soxl_twelvedata_multiyear_snapshot.json",
        repo_root.parent / "td_bundle" / "soxl_twelvedata_multiyear_snapshot.json",
    ):
        if rel.is_file():
            return rel
    return None


class _StubRouter:
    def __init__(self, regime: RegimeState = RegimeState.NORMAL) -> None:
        self.regime = regime
        self.calls = 0

    def evaluate(self, as_of_ts: int) -> AllocationDecision:
        self.calls += 1
        return AllocationDecision(
            as_of_ts=as_of_ts,
            regime=self.regime,
            active_strategies=("RBOT",),
            weights={"RBOT": 0.50, "DMRR": 0.0, "BBSS": 0.0},
            regime_probs={RegimeState.NORMAL.value: 0.85, RegimeState.BEAR_CRASH.value: 0.15},
            reason="stub",
        )


class _FakeNotifier:
    def __init__(self) -> None:
        self.messages: List[str] = []
        self.last_kwargs: Dict[str, Any] = {}

    async def send_text(self, text: str, **kwargs: Any) -> bool:
        self.messages.append(str(text))
        self.last_kwargs = dict(kwargs)
        return True


def _make_daily_bars(start_date: date, count: int, base_px: float = 100.0) -> List[DailyBar]:
    bars: List[DailyBar] = []
    px = float(base_px)
    for i in range(count):
        d = start_date + timedelta(days=i)
        px *= 1.005 if i % 2 == 0 else 0.996
        bars.append(
            DailyBar(
                bar_date=d,
                open=round(px * 0.995, 4),
                high=round(px * 1.01, 4),
                low=round(px * 0.99, 4),
                close=round(px, 4),
                volume=1_000_000.0,
            )
        )
    return bars


class TestMultiAssetFrameworkV40(unittest.TestCase):
    """v4.0 multi-asset & multi-account framework verification."""

    # ------------------------------------------------------------------ #
    # Scenario 1: Same-account multi-symbol concurrency (SOXL + BTC)
    # ------------------------------------------------------------------ #
    def test_01_same_account_multi_symbol_ledger_routing_peak_and_scoped_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            vl = PersistentVirtualLedger(state_path=tp / "vl_multi.json")

            # Open concurrent SOXL and BTC positions under the SAME account & strategy_id
            vl.record_fill("RBOT", signed_qty=Decimal("10"), price=Decimal("40"), symbol="SOXL/USDT:USDT")
            vl.record_fill("RBOT", signed_qty=Decimal("0.05"), price=Decimal("60000"), symbol="BTC/USDT:USDT")

            self.assertEqual(set(vl.active_symbols()), {"SOXL/USDT:USDT", "BTC/USDT:USDT"})
            self.assertEqual(
                sum(1 for p in vl.positions_for_symbol("SOXL/USDT:USDT").values() if p.is_open), 1
            )
            self.assertEqual(
                sum(1 for p in vl.positions_for_symbol("BTC/USDT:USDT").values() if p.is_open), 1
            )

            # Strict gross_notional_by_symbol: fails closed if any open symbol lacks a mark price
            partial = vl.gross_notional_by_symbol({"SOXL/USDT:USDT": Decimal("42")}, strict=True)
            self.assertIsNone(partial)

            full_marks = {"SOXL/USDT:USDT": Decimal("42"), "BTC/USDT:USDT": Decimal("62000")}
            by_sym = vl.gross_notional_by_symbol(full_marks, strict=True)
            self.assertIsNotNone(by_sym)
            self.assertEqual(by_sym["SOXL/USDT:USDT"], Decimal("420"))
            self.assertEqual(by_sym["BTC/USDT:USDT"], Decimal("3100"))

            # P1-2: total_equity / last_known_equity alignment
            vl.update_equity(Decimal("12500"))
            self.assertEqual(vl.total_equity, Decimal("12500"))

            # Shared peak_equity synchronization across two symbols on same account (P1-1)
            bars_soxl = _make_daily_bars(date(2025, 1, 1), 30, base_px=40.0)
            bars_btc = _make_daily_bars(date(2025, 1, 1), 30, base_px=60000.0)
            lc_soxl = DynamicLeverageController(bars_soxl, initial_peak_equity=10_000.0)
            lc_btc = DynamicLeverageController(bars_btc, initial_peak_equity=10_000.0)
            ts_now = int(datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
            lc_soxl.evaluate(ts_now, total_equity=15_000.0)
            shared_peak = max(lc_soxl.peak_equity, lc_btc.peak_equity)
            lc_btc.sync_peak_equity(shared_peak)
            self.assertEqual(lc_btc.peak_equity, 15_000.0)

            # P0-1: Scoped SelfAuditMonitor isolation (BTC L2 does NOT block SOXL!)
            mon = SelfAuditMonitor(
                account_id="acc_main",
                config=SelfAuditConfig(
                    per_strategy_consec_losses_protect=2,
                    consec_losses_protect=10,
                ),
                journal=SelfAuditJournal(
                    sqlite_path=tp / "audit_acc_main.db",
                    jsonl_path=tp / "audit_acc_main.jsonl",
                ),
            )
            res1 = mon.record_closed_trade(
                ts_ms=ts_now,
                strategy_id="RBOT",
                realized_pnl=-50.0,
                account_equity=9950.0,
                symbol="BTC/USDT:USDT",
            )
            self.assertFalse(res1.should_enter_draining)
            res2 = mon.record_closed_trade(
                ts_ms=ts_now + 60_000,
                strategy_id="RBOT",
                realized_pnl=-60.0,
                account_equity=9890.0,
                symbol="BTC/USDT:USDT",
            )
            # Local L2 scope triggered on BTC/USDT:USDT::RBOT, NOT account-wide!
            self.assertFalse(res2.should_enter_draining)
            self.assertTrue(len(res2.draining_scopes) >= 1)
            self.assertTrue(mon.is_entry_blocked(symbol="BTC/USDT:USDT", strategy_id="RBOT")[0])
            self.assertFalse(mon.is_entry_blocked(symbol="SOXL/USDT:USDT", strategy_id="RBOT")[0])

            # Scoped audit_ack clears ONLY BTC/USDT:USDT::RBOT
            target_scope = res2.draining_scopes[0]
            mon.acknowledge_and_reset_protection(operator_note="reviewed btc", scope=target_scope)
            self.assertFalse(mon.is_entry_blocked(symbol="BTC/USDT:USDT", strategy_id="RBOT")[0])

            # Multi-symbol bridge override via Supervisor & Telegram /drain + /auto_route
            rb_soxl = LiveRegimeRouterBridge(
                router=_StubRouter(),
                snapshot_path=tp / "rb_soxl.json",
                symbol="SOXL/USDT:USDT",
            )
            rb_btc = LiveRegimeRouterBridge(
                router=_StubRouter(),
                snapshot_path=tp / "rb_btc.json",
                symbol="BTC/USDT:USDT",
            )
            rb_soxl.refresh_if_due(ts_now)
            rb_btc.refresh_if_due(ts_now)

            runner = ExecutionRunner(
                policy=AccountRiskPolicy(max_single_risk_quote=Decimal("200"), max_daily_loss_quote=Decimal("500"), max_open_positions=5, allow_live=False),
                store=IntentStore(":memory:"),
                backend=DryRunBackend(),
                config=RunnerConfig(confirm_live=False, shadow_mode=True),
                account_id="acc_main",
                regime_bridge=rb_soxl,
                regime_bridges={"SOXL/USDT:USDT": rb_soxl, "BTC/USDT:USDT": rb_btc},
                leverage_controller=lc_soxl,
                leverage_controllers={"SOXL/USDT:USDT": lc_soxl, "BTC/USDT:USDT": lc_btc},
                virtual_ledger=vl,
                audit_monitor=mon,
            )
            ctx = AccountContext(
                account_id="acc_main",
                exchange="binance",
                environment="sandbox",
                runner=runner,
                audit_monitor=mon,
            )
            sup = MultiAccountSupervisor(contexts={"acc_main": ctx})
            sup.force_draining_all(reason="ops_multi_drain")
            self.assertEqual(rb_soxl.manual_override, ManualRoutingOverride.FORCE_DRAINING)
            self.assertEqual(rb_btc.manual_override, ManualRoutingOverride.FORCE_DRAINING)

            sup.restore_auto_routing(reason="ops_multi_auto")
            self.assertEqual(rb_soxl.manual_override, ManualRoutingOverride.AUTO)
            self.assertEqual(rb_btc.manual_override, ManualRoutingOverride.AUTO)

            # Telegram /drain & /auto_route cover all bridges
            tg = TelegramBotController(
                TelegramConfig(
                    bot_token="123:abc",
                    chat_id="1001",
                    allowed_chat_ids=("1001",),
                    allowed_user_ids={42},
                ),
                notifier=_FakeNotifier(),
            )
            asyncio.run(tg.handle_command(sup, "1001", "/drain", user_id=42))
            self.assertEqual(rb_soxl.manual_override, ManualRoutingOverride.FORCE_DRAINING)
            self.assertEqual(rb_btc.manual_override, ManualRoutingOverride.FORCE_DRAINING)
            asyncio.run(tg.handle_command(sup, "1001", "/auto_route", user_id=42))
            self.assertEqual(rb_soxl.manual_override, ManualRoutingOverride.AUTO)
            self.assertEqual(rb_btc.manual_override, ManualRoutingOverride.AUTO)
            # Windows: release the journal SQLite handle before tempdir cleanup.
            mon.close()

    # ------------------------------------------------------------------ #
    # Scenario 2: Multi-account isolation & v3.2 -> v3.3 state migration
    # ------------------------------------------------------------------ #
    def test_02_multi_account_profiles_and_atomic_idempotent_state_migration(self) -> None:
        self.assertEqual(
            set(BUILTIN_PRESETS.keys()),
            {"tradfi_leveraged_etf_3x", "tradfi_equity_1x", "crypto_major", "crypto_alt"},
        )
        reg = AssetProfileRegistry(
            raw_profiles={
                "BTC/USDT:USDT": {
                    "preset": "crypto_major",
                    "capital_weight": 0.4,
                },
                "SOXL/USDT:USDT": {"preset": "tradfi_leveraged_etf_3x"},
            },
            routing_global={"min_history_bars": 200},
            routing_by_symbol={"BTC/USDT:USDT": {"min_history_bars": 120}},
        )
        btc_prof = reg.resolve("BTC/USDT:USDT")
        soxl_prof = reg.resolve("SOXL/USDT:USDT")
        self.assertEqual(btc_prof.asset_class, AssetClass.CRYPTO)
        self.assertEqual(btc_prof.trading_days_per_year, 365)
        self.assertTrue(btc_prof.is_24x7)
        self.assertEqual(btc_prof.min_history_bars, 120)
        self.assertAlmostEqual(btc_prof.capital_weight, 0.4)
        self.assertEqual(soxl_prof.asset_class, AssetClass.TRADFI)
        self.assertEqual(soxl_prof.trading_days_per_year, 252)
        self.assertFalse(soxl_prof.is_24x7)

        self.assertEqual(symbol_to_slug("BTC/USDT:USDT"), "btc_usdt_usdt")

        # P1-5: Atomic idempotent migration with account_id & symbol verification
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            legacy_vl = tp / "virtual_ledger_v32.json"
            legacy_payload = {
                "schema_version": 2,
                "account_id": "acc1",
                "symbol": "SOXL/USDT:USDT",
                "positions": {"RBOT": {"strategy_id": "RBOT", "qty": "5"}},
            }
            legacy_vl.write_text(json.dumps(legacy_payload), encoding="utf-8")
            legacy_rb = tp / "regime_snapshot_v32.json"
            legacy_rb.write_text(
                json.dumps({"account_id": "acc1", "symbol": "SOXL/USDT:USDT", "regime": "NORMAL"}),
                encoding="utf-8",
            )

            # Must refuse cross-account inheritance on virtual_ledger & cross-symbol inheritance on regime_snapshot
            res_wrong_acc = migrate_legacy_v32_state_if_needed(tp, "acc2", "SOXL/USDT:USDT")
            self.assertIsNone(res_wrong_acc.get("virtual_ledger"))
            self.assertIsNone(res_wrong_acc.get("regime_snapshot"))

            res_wrong_sym = migrate_legacy_v32_state_if_needed(tp, "acc1", "BTC/USDT:USDT")
            self.assertIsNone(res_wrong_sym.get("regime_snapshot"))

            # Matching account & symbol migrates regime_snapshot atomically
            res_ok = migrate_legacy_v32_state_if_needed(tp, "acc1", "SOXL/USDT:USDT")
            migrated_rb = res_ok.get("regime_snapshot")
            self.assertIsNotNone(migrated_rb)
            self.assertTrue(Path(migrated_rb).exists())
            migrated_vl = tp / "virtual_ledger_acc1.json"
            self.assertTrue(migrated_vl.exists())

            # Idempotent second call does not re-migrate or corrupt existing files
            res_again = migrate_legacy_v32_state_if_needed(tp, "acc1", "SOXL/USDT:USDT")
            self.assertIsNone(res_again.get("regime_snapshot"))
            self.assertIsNone(res_again.get("virtual_ledger"))
            self.assertEqual(
                json.loads(migrated_vl.read_text(encoding="utf-8"))["account_id"],
                "acc1",
            )

    # ------------------------------------------------------------------ #
    # Scenario 3: Crypto 24/7 vs TradFi 252d (Guards + Strategy Layer)
    # ------------------------------------------------------------------ #
    def test_03_crypto_24x7_vs_tradfi_252d_guards_and_strategy_layer(self) -> None:
        soxl_prof = build_asset_profile("SOXL/USDT:USDT", raw_profile={"preset": "tradfi_leveraged_etf_3x"})
        btc_prof = build_asset_profile("BTC/USDT:USDT", raw_profile={"preset": "crypto_major"})
        guard = ExecutionGuard()

        # 1) Saturday afternoon UTC -> strategy layer blocks SOXL, allows BTC 24/7
        sat_ts = int(datetime(2026, 6, 13, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertTrue(_is_blocked_session(sat_ts, asset_profile=soxl_prof))
        self.assertFalse(_is_blocked_session(sat_ts, asset_profile=btc_prof))
        btc_sat = guard.evaluate(sat_ts, symbol="BTC/USDT:USDT", asset_profile=btc_prof)
        self.assertTrue(btc_sat.allow_entry)
        self.assertEqual(
            guard.effective_leverage(sat_ts, Decimal("3"), symbol="BTC/USDT:USDT", asset_profile=btc_prof),
            Decimal("3"),
        )

        # 2) NVDA earnings event (scope="symbol") -> SOXL blocked, BTC unaffected
        nvda_ev = next(e for e in DEFAULT_MACRO_EVENTS_2026 if "NVDA" in e.name)
        self.assertEqual(nvda_ev.scope, "symbol")
        nvda_ts = int(nvda_ev.ts_ms) + 60_000
        soxl_nvda = guard.evaluate(nvda_ts, symbol="SOXL/USDT:USDT", asset_profile=soxl_prof)
        btc_nvda = guard.evaluate(nvda_ts, symbol="BTC/USDT:USDT", asset_profile=btc_prof)
        self.assertFalse(soxl_nvda.allow_entry)
        self.assertTrue(btc_nvda.allow_entry)

        # Dynamic calendar event also marks NVDA as scope="symbol"
        from unittest.mock import patch
        fake_cal = {
            "events": [
                {"title": "NVDA Q3 Earnings", "date": "11-18-2026", "time": "4:00pm", "country": "USD", "impact": "High"}
            ]
        }
        with patch("exdata.news.econ_calendar", return_value=fake_cal):
            dyn_events = fetch_macro_events_from_calendar()
        nvda_dyn = [e for e in dyn_events if "NVDA" in e.name]
        self.assertTrue(len(nvda_dyn) >= 1)
        self.assertEqual(nvda_dyn[0].scope, "symbol")
        self.assertIn("SOXL/USDT:USDT", nvda_dyn[0].symbols)

        # 3) US market open window (13:35 UTC = 09:35 ET): SOXL capped 1x, BTC keeps 3x
        us_open_ts = int(datetime(2026, 6, 3, 13, 35, tzinfo=timezone.utc).timestamp() * 1000)
        soxl_lev = guard.effective_leverage(us_open_ts, Decimal("3"), symbol="SOXL/USDT:USDT", asset_profile=soxl_prof)
        btc_lev = guard.effective_leverage(us_open_ts, Decimal("3"), symbol="BTC/USDT:USDT", asset_profile=btc_prof)
        self.assertEqual(soxl_lev, Decimal("1"))
        self.assertEqual(btc_lev, Decimal("3"))

        # 4) 252d vs 365d Sharpe annualization
        daily_eq = [
            (date(2026, 1, 1) + timedelta(days=i), 10_000.0 * (1.002 if i % 2 == 0 else 1.001) ** (i + 1))
            for i in range(20)
        ]
        s_252 = _compute_sharpe_from_daily(daily_eq, trading_days_per_year=252)
        s_365 = _compute_sharpe_from_daily(daily_eq, trading_days_per_year=365)
        self.assertGreater(s_365, s_252)
        self.assertAlmostEqual(s_365 / s_252, (365.0 / 252.0) ** 0.5, places=6)

    # ------------------------------------------------------------------ #
    # Scenario 4: Custom pluggable strategy ID end-to-end
    # ------------------------------------------------------------------ #
    def test_04_custom_pluggable_strategy_registry_routing_and_client_id(self) -> None:
        reg = StrategyRegistry()
        reg.register(
            StrategySpec(
                canonical_id="MOM_CRYPTO_1H",
                strategy_name="Momentum_Crypto_1H",
                timeframe="1h",
                atr_floor_timeframe="4h",
                client_id_tag="mc1h",
            )
        )
        self.assertEqual(reg.resolve_canonical_id("Momentum_Crypto_1H"), "MOM_CRYPTO_1H")
        self.assertEqual(reg.resolve_canonical_id("mom_crypto_1h"), "MOM_CRYPTO_1H")
        self.assertEqual(reg.client_tag_for("MOM_CRYPTO_1H"), "mc1h")
        self.assertEqual(reg.resolve_from_tag("mc1h"), "MOM_CRYPTO_1H")

        cid = make_strategy_client_id(
            "exbot",
            "MOM_CRYPTO_1H",
            "ent",
            "intent-btc-001",
            registry=reg,
        )
        parsed = parse_strategy_from_client_id(cid, registry=reg)
        self.assertEqual(parsed, "MOM_CRYPTO_1H")

        policy = RoutingPolicy(
            strategy_ids=("MOM_CRYPTO_1H", "RBOT"),
            regime_active_strategies={
                RegimeState.NORMAL: ("MOM_CRYPTO_1H",),
                RegimeState.BEAR_CRASH: ("MOM_CRYPTO_1H", "RBOT"),
            },
            regime_target_weights={
                RegimeState.NORMAL: {"MOM_CRYPTO_1H": 0.60, "RBOT": 0.0},
                RegimeState.BEAR_CRASH: {"MOM_CRYPTO_1H": 0.30, "RBOT": 0.30},
            },
        )
        act_norm, w_norm = _active_and_weights_for_regime(
            RegimeState.NORMAL, ManualRoutingOverride.AUTO, routing_policy=policy
        )
        self.assertEqual(act_norm, ("MOM_CRYPTO_1H",))
        self.assertAlmostEqual(w_norm["MOM_CRYPTO_1H"], 0.60)
        self.assertAlmostEqual(w_norm["RBOT"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            br = LiveRegimeRouterBridge(
                router=_StubRouter(RegimeState.NORMAL),
                snapshot_path=Path(td) / "rb_custom.json",
                symbol="BTC/USDT:USDT",
                routing_policy=policy,
                registry=reg,
            )
            ts = int(datetime(2026, 6, 10, 0, 5, tzinfo=timezone.utc).timestamp() * 1000)
            snap = br.refresh_if_due(ts)
            self.assertEqual(snap.active_strategies, ("MOM_CRYPTO_1H",))
            self.assertTrue(br.is_strategy_allowed_new_entry("MOM_CRYPTO_1H"))
            self.assertFalse(br.is_strategy_allowed_new_entry("RBOT"))

        calib = M1FrozenCalibration(
            date(2010, 1, 1), date(2020, 12, 31), 100,
            -0.25, -0.15, -1.0, -0.5, 0.0, 0.2, 0.3, 0.4,
        )
        m1 = CausalM1Router(
            daily_bars=_make_daily_bars(date(2025, 1, 1), 30),
            bars_4h=[],
            calibration=calib,
            routing_policy=policy,
        )
        self.assertEqual(m1.routing_policy.strategy_ids, ("MOM_CRYPTO_1H", "RBOT"))

    # ------------------------------------------------------------------ #
    # Scenario 5: Portfolio gross leverage cap + Fail-Closed + capital_weight
    # ------------------------------------------------------------------ #
    def test_05_gross_leverage_cap_fail_closed_and_capital_weight(self) -> None:
        fake_profile = SimpleNamespace(
            policy={
                "max_single_risk_quote": "200",
                "max_notional_quote": "10000",
                "max_open_positions": 5,
                "max_leverage": "5",
                "allow_live": False,
                "max_account_gross_leverage": "2.0",
                "max_symbol_gross_leverage": "1.5",
                "correlated_group_max_leverage": "1.8",
            }
        )
        policy = _policy_from_profile(fake_profile)  # type: ignore[arg-type]
        self.assertEqual(policy.max_account_gross_leverage, Decimal("2.0"))
        self.assertEqual(policy.max_symbol_gross_leverage, Decimal("1.5"))
        self.assertEqual(policy.correlated_group_max_leverage, Decimal("1.8"))

        guard = RiskGuard(policy)
        prec = MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            min_amount=Decimal("0.01"),
            contract_size=Decimal("1"),
        )
        btc_prof = build_asset_profile("BTC/USDT:USDT", raw_profile={"preset": "crypto_major"})
        intent = TradeIntent(
            intent_id="test-gross-1",
            exchange="binance",
            market_type="futures",
            symbol="BTC/USDT:USDT",
            direction=Direction.LONG,
            execution_mode=ExecutionMode.BRACKET,
            entry_price=Decimal("50000"),
            stop_loss=Decimal("49000"),
            take_profits=(TakeProfitTarget(price=Decimal("53000"), ratio=Decimal("1")),),
            risk_budget_quote=Decimal("100"),
            max_notional_quote=Decimal("10000"),
            leverage=Decimal("3"),
            dry_run=True,
        )
        ctx_over = RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=1,
            market_precision=prec,
            reference_price=Decimal("50000"),
            equity_quote=Decimal("5000"),
            available_margin_quote=Decimal("5000"),
            account_gross_notional_quote=Decimal("6000"),
            symbol_gross_notional_quote=Decimal("0"),
            asset_profile=btc_prof,
        )
        res_over = guard.validate(intent, ctx_over)
        self.assertFalse(res_over.approved)
        self.assertTrue(any("总名义杠杆" in r or "max_account_gross_leverage" in r for r in res_over.reasons))

        # P0-2: Strict Fail-Closed when open_positions_count > 0 and account_gross_notional_quote is None
        ctx_missing = RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=1,
            market_precision=prec,
            reference_price=Decimal("50000"),
            equity_quote=Decimal("5000"),
            available_margin_quote=Decimal("5000"),
            account_gross_notional_quote=None,
            asset_profile=btc_prof,
        )
        res_fc = guard.validate(intent, ctx_missing)
        self.assertFalse(res_fc.approved)
        self.assertTrue(any("Fail-Closed" in r for r in res_fc.reasons))

        # Within cap -> APPROVED
        ctx_ok = RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=1,
            market_precision=prec,
            reference_price=Decimal("50000"),
            equity_quote=Decimal("5000"),
            available_margin_quote=Decimal("5000"),
            account_gross_notional_quote=Decimal("4000"),
            symbol_gross_notional_quote=Decimal("0"),
            group_gross_notional_quote=Decimal("4000"),
            asset_profile=btc_prof,
        )
        res_ok = guard.validate(intent, ctx_ok)
        self.assertTrue(res_ok.approved, msg=f"Unexpected reject: {res_ok.reasons}")

        # P1-1: capital_weight
        prof_cw = build_asset_profile(
            "BTC/USDT:USDT",
            raw_profile={"preset": "crypto_major", "capital_weight": 0.4},
        )
        self.assertAlmostEqual(prof_cw.capital_weight, 0.4)
        sc_cfg = StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="BTC/USDT:USDT",
            asset_profile=prof_cw,
        )
        self.assertAlmostEqual(sc_cfg.asset_profile.capital_weight, 0.4)

    # ------------------------------------------------------------------ #
    # Scenario 6: Seedless cross-year cold start (P0-3) & Funding (P0-4)
    # ------------------------------------------------------------------ #
    def test_06_seedless_cold_start_policies_and_funding_history_fallback(self) -> None:
        bars_2025 = _make_daily_bars(date(2025, 1, 1), 265, base_px=60000.0)
        ts_eval = int(datetime(2025, 10, 5, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            br_fc = LiveRegimeRouterBridge(
                daily_bars=bars_2025,
                snapshot_path=tp / "snap_fc.json",
                symbol="BTC/USDT:USDT",
                cold_start_policy=ColdStartPolicy.FAIL_CLOSED,
            )
            snap_fc = br_fc.refresh_if_due(ts_eval, force=True)
            self.assertEqual(snap_fc.active_strategies, ())
            self.assertEqual(snap_fc.reason, "cold_start_unfitted_period")
            self.assertIsNotNone(br_fc.last_error)

            br_fb = LiveRegimeRouterBridge(
                daily_bars=bars_2025,
                snapshot_path=tp / "snap_fb.json",
                symbol="BTC/USDT:USDT",
                cold_start_policy=ColdStartPolicy.FALLBACK_FIXED_WEIGHTS,
                fallback_weights={"RBOT": 0.25, "DMRR": 0.0, "BBSS": 0.25},
            )
            snap_fb = br_fb.refresh_if_due(ts_eval, force=True)
            self.assertEqual(snap_fb.reason, "cold_start_unfitted_fallback_weights")
            self.assertEqual(set(snap_fb.active_strategies), {"RBOT", "BBSS"})
            self.assertAlmostEqual(snap_fb.weights["RBOT"], 0.25)
            self.assertAlmostEqual(snap_fb.weights["BBSS"], 0.25)

        # P0-4: ExchangeAdapter base fetch_funding_rate_history fallback to single-point fetch_funding_rate
        async def _fake_fetch_fr(symbol: str) -> FundingRate:
            return FundingRate(
                symbol=symbol,
                funding_rate=Decimal("0.0001"),
                funding_timestamp=1700000000000,
            )

        dummy_adapter = SimpleNamespace(fetch_funding_rate=_fake_fetch_fr)
        hist = asyncio.run(
            ExchangeAdapter.fetch_funding_rate_history(dummy_adapter, "BTC/USDT:USDT", limit=10)  # type: ignore[arg-type]
        )
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0].funding_rate, Decimal("0.0001"))

        sc_no_fund = StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            enable_funding=False,
        )
        self.assertFalse(sc_no_fund.enable_funding)

    # ------------------------------------------------------------------ #
    # Scenario 7: Exact base precision (P1-4) & low-priced short TP (P1-3)
    # ------------------------------------------------------------------ #
    def test_07_exact_base_precision_and_low_price_short_tp_floor(self) -> None:
        # P1-4: ETHFI must NOT match ETH; RESOLV must NOT match SOL
        p_eth = default_precision_for_symbol("ETH/USDT:USDT")
        p_ethfi = default_precision_for_symbol("ETHFI/USDT:USDT")
        p_sol = default_precision_for_symbol("SOL/USDT:USDT")
        p_resolv = default_precision_for_symbol("RESOLV/USDT:USDT", reference_price=Decimal("0.15"))

        self.assertEqual(p_eth.amount_step, Decimal("0.001"))
        self.assertNotEqual(p_ethfi.amount_step, Decimal("0.001"))
        self.assertEqual(p_sol.amount_step, Decimal("0.01"))
        self.assertLess(p_resolv.price_tick, Decimal("0.01"))

        custom_prof = build_asset_profile(
            "DOGE/USDT:USDT",
            raw_profile={
                "preset": "crypto_alt",
                "precision_fallback": {
                    "amount_step": "1",
                    "price_tick": "0.00005",
                    "min_notional": "5",
                    "min_amount": "1",
                },
            },
        )
        p_doge = default_precision_for_symbol("DOGE/USDT:USDT", asset_profile=custom_prof)
        self.assertEqual(p_doge.price_tick, Decimal("0.00005"))
        self.assertEqual(p_doge.amount_step, Decimal("1"))

        # Low-priced coin ($0.005) with non-10^k tick (0.00025)
        floor_low = _safe_short_tp_floor(Decimal("0.005"), Decimal("0.00025"))
        self.assertEqual(floor_low, Decimal("0.00025"))
        self.assertLess(floor_low, Decimal("0.005"))

        floor_mid = _safe_short_tp_floor(Decimal("0.02"), Decimal("0.0005"))
        self.assertEqual(floor_mid, Decimal("0.0005"))
        self.assertLess(floor_mid, Decimal("0.02"))

        floor_hi = _safe_short_tp_floor(Decimal("100"), Decimal("0.01"))
        self.assertEqual(floor_hi, Decimal("1.00"))

        # Multi-symbol UnifiedMarginLedger
        ml = UnifiedMarginLedger(initial_cash=10_000.0)
        ml.execute_trade("RBOT", 10.0, 40.0, ts=1000, symbol="SOXL/USDT:USDT")
        ml.execute_trade("RBOT", 0.1, 60000.0, ts=1000, symbol="BTC/USDT:USDT")
        marks = {"SOXL/USDT:USDT": 42.0, "BTC/USDT:USDT": 61000.0}
        self.assertAlmostEqual(ml.total_unrealized_pnl(marks), 10.0 * 2.0 + 0.1 * 1000.0, places=4)
        self.assertAlmostEqual(ml.gross_notional(marks, symbol="SOXL/USDT:USDT"), 420.0, places=4)
        self.assertAlmostEqual(ml.gross_notional(marks, symbol="BTC/USDT:USDT"), 6100.0, places=4)

        spec_btc = make_instrument_spec("BTC/USDT:USDT", asset_profile=custom_prof)
        self.assertEqual(spec_btc.trading_days_per_year, 365)
        self.assertTrue(spec_btc.is_24x7)

    # ------------------------------------------------------------------ #
    # Scenario 8: 6-Year SOXL Continuous Perp Plan A Zero-Regression
    # ------------------------------------------------------------------ #
    @pytest.mark.slow
    def test_08_soxl_6y_plan_a_zero_regression(self) -> None:
        soxl_snapshot = _resolve_soxl_6y_snapshot()
        if soxl_snapshot is None or not soxl_snapshot.is_file():
            self.skipTest("6Y SOXL dataset missing; set SOXL_MULTIYEAR_SNAPSHOT to run.")

        import execution.portfolio_runner as pr_mod
        from execution.portfolio_runner import PortfolioRunner
        from routing.types import FundingProfile, WeightMode
        from routing.weight_allocator import WeightAllocator
        from strategies.macro_regime_gate import MacroGateConfig, MacroRegime, MacroRegimeGate
        from strategies.soxl_data import CausalMarketFeed, EvalWindow
        from strategies.twelvedata_replay import load_twelvedata_multiyear

        def _utc_ms(iso_str: str) -> int:
            return int(
                datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
                .astimezone(timezone.utc)
                .timestamp()
                * 1000
            )

        class _PlanAAllocator(WeightAllocator):
            def __init__(self) -> None:
                super().__init__(WeightMode.ACTIVE_EQUAL, max_single_strategy_weight=1.0)

            def allocate(self, active_strategies, decision_ts):
                act = set(active_strategies)
                if "BBSS" in act:
                    return {"RBOT": 0.50 if "RBOT" in act else 0.0, "DMRR": 0.0, "BBSS": 0.50}
                return {"RBOT": 0.50 if "RBOT" in act else 0.0, "DMRR": 0.0, "BBSS": 0.0}

        snap, daily_map = load_twelvedata_multiyear(soxl_snapshot)
        soxl_d = daily_map["SOXL"]
        feed = CausalMarketFeed.from_snapshot(snap)
        macro_gate = MacroRegimeGate(
            soxx_daily=daily_map["SOXX"],
            soxl_daily=soxl_d,
            qqq_daily=daily_map["QQQ"],
            spy_daily=daily_map["SPY"],
            config=MacroGateConfig(),
        )
        market_bear_fn = lambda ts: macro_gate.evaluate(ts).regime == MacroRegime.BEAR
        win_full = EvalWindow(
            "FULL_6Y",
            "2021-2026",
            _utc_ms("2021-01-01T00:00:00Z"),
            _utc_ms("2026-12-08T23:59:59Z"),
            _utc_ms("2020-10-16T00:00:00Z"),
        )
        hmm = CausalExpandingHMMRouter(
            timeframe="1d",
            daily_bars=soxl_d,
            n_states=2,
            use_hysteresis=True,
            oos_start_ts=win_full.eval_start_ts,
        )
        lev_ctrl = DynamicLeverageController(
            soxl_d, config=DynamicLeverageConfig(), initial_peak_equity=10_000.0
        )

        captured_ledgers: List[UnifiedMarginLedger] = []
        orig_cls = pr_mod.UnifiedMarginLedger

        def _capture_ledger(*args: Any, **kwargs: Any) -> UnifiedMarginLedger:
            inst = orig_cls(*args, **kwargs)
            captured_ledgers.append(inst)
            return inst

        pr_mod.UnifiedMarginLedger = _capture_ledger  # type: ignore[assignment]
        try:
            runner = PortfolioRunner(
                snap,
                feed,
                win_full,
                initial_cash=10_000.0,
                continuous_perp=True,
                cost_multiplier=1.0,
                funding_profile=FundingProfile.STANDARD,
                market_bear_fn=market_bear_fn,
            )
            res = runner.run(
                router_fn=hmm.evaluate,
                weight_allocator=_PlanAAllocator(),
                enabled_strategies=("RBOT", "BBSS"),
                label="PLAN_A_6Y_V40_REGRESSION",
                leverage_controller=lev_ctrl,
            )
        finally:
            pr_mod.UnifiedMarginLedger = orig_cls  # type: ignore[assignment]

        # Exact zero-regression assertions:
        # Total Return +1,057.53%, CAGR +51.03%, Max DD 24.67%, 312 round trips, 0 liquidations
        self.assertAlmostEqual(res.total_return_pct, 1057.53, delta=0.05)
        self.assertAlmostEqual(res.cagr_pct, 51.03, delta=0.05)
        self.assertAlmostEqual(res.max_drawdown_pct, 24.67, delta=0.05)
        self.assertEqual(res.total_round_trips, 312)
        self.assertEqual(res.liquidation_count, 0)

        # SelfAuditMonitor replay: 0 L2 false positives
        rts = list(captured_ledgers[-1].round_trips)
        daily_eq = list(res.daily_equity_series)
        soxl_by_date = {b.bar_date: float(b.close) for b in soxl_d}
        rts_by_date: Dict[date, List[Any]] = {}
        for rt in rts:
            d_exit = datetime.fromtimestamp(rt.exit_ts / 1000.0, tz=timezone.utc).date()
            rts_by_date.setdefault(d_exit, []).append(rt)

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            mon = SelfAuditMonitor(
                account_id="soxl_6y_v40",
                config=SelfAuditConfig(),
                journal=SelfAuditJournal(
                    sqlite_path=tp / "audit_6y.db",
                    jsonl_path=tp / "audit_6y.jsonl",
                ),
            )
            l2_count = 0
            prev_px = None
            for d_i, eq_i in daily_eq:
                ts_i = int(datetime(d_i.year, d_i.month, d_i.day, 23, 59, tzinfo=timezone.utc).timestamp() * 1000)
                for rt in rts_by_date.get(d_i, ()):
                    ev = mon.record_closed_trade(
                        ts_ms=rt.exit_ts,
                        strategy_id=rt.strategy_id,
                        realized_pnl=float(rt.net_pnl),
                        account_equity=float(eq_i),
                    )
                    if ev.should_enter_draining or ev.draining_scopes:
                        l2_count += 1
                px_i = soxl_by_date.get(d_i)
                mkt_ret = ((px_i / prev_px - 1.0) * 100.0) if (px_i and prev_px and prev_px > 0) else None
                if px_i is not None:
                    prev_px = px_i
                ev_d = mon.record_daily_snapshot(
                    ts_ms=ts_i,
                    equity=float(eq_i),
                    market_daily_ret_pct=mkt_ret,
                )
                if ev_d.should_enter_draining or ev_d.draining_scopes:
                    l2_count += 1

            self.assertEqual(l2_count, 0)
            self.assertFalse(mon.draining_active)
            # Windows: release the journal SQLite handle before tempdir cleanup.
            mon.close()


    # ------------------------------------------------------------------ #
    # Scenario 9 (P0-1): Real multi-account multi-symbol live.py wiring
    # ------------------------------------------------------------------ #
    def test_09_p0_1_live_multi_account_multi_symbol_wiring_and_migration(self) -> None:
        from unittest.mock import patch
        from exexec.accounts import AccountProfile, AccountRegistry
        from exbot.live import _scanner_kwargs_from_extra, run_multi_account_daemon
        from exbot.supervisor import MultiAccountSupervisor

        # 1) _scanner_kwargs_from_extra parses enable_funding
        parsed_extra = _scanner_kwargs_from_extra({"enable_funding": "true", "enable_derivatives": False})
        self.assertTrue(parsed_extra.get("enable_funding"))
        self.assertFalse(parsed_extra.get("enable_derivatives"))

        # 2) Full multi-account multi-symbol (SOXL + BTC) wiring + legacy migration
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            state_dir = tp / "state"
            state_dir.mkdir(parents=True, exist_ok=True)
            # Plant legacy v3.2 state files for acc_multi + SOXL
            (state_dir / "virtual_ledger_v32.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "account_id": "acc_multi",
                        "symbol": "SOXL/USDT:USDT",
                        "positions": {"RBOT": {"strategy_id": "RBOT", "qty": "3"}},
                    }
                ),
                encoding="utf-8",
            )
            (state_dir / "regime_snapshot_v32.json").write_text(
                json.dumps({"account_id": "acc_multi", "symbol": "SOXL/USDT:USDT", "regime": "NORMAL"}),
                encoding="utf-8",
            )

            acc_reg = AccountRegistry(
                {
                    "acc_multi": AccountProfile(
                        account_id="acc_multi",
                        exchange="binance",
                        environment="sandbox",
                        default_symbol="SOXL/USDT:USDT",
                        policy={
                            "max_single_risk_quote": "200",
                            "max_daily_loss_quote": "500",
                            "max_open_positions": 5,
                            "max_leverage": "3",
                            "allow_live": False,
                            "max_account_gross_leverage": "2.5",
                            "correlated_group_max_leverage": "1.5",
                        },
                        runner={"shadow_mode": True},
                    )
                }
            )
            strategies_cfg = {
                "portfolio": {"max_total_open_positions": 10},
                "asset_profiles": {
                    "SOXL/USDT:USDT": {"preset": "tradfi_leveraged_etf_3x"},
                    "BTC/USDT:USDT": {"preset": "crypto_major", "enable_funding_feed": True},
                },
                "routing_v32": {
                    "enabled": True,
                    "enabled_accounts": ["acc_multi"],
                    "snapshot_path": str(state_dir / "regime_snapshot.json"),
                    "virtual_ledger_path": str(state_dir / "virtual_ledger.json"),
                },
                "strategies": [
                    {
                        "strategy_id": "soxl_rbot",
                        "account_id": "acc_multi",
                        "environment": "sandbox",
                        "strategy_name": "Regime_Breakout_OI_Trend",
                        "symbol": "SOXL/USDT:USDT",
                        "enabled": True,
                        "scan_interval_sec": 60,
                    },
                    {
                        "strategy_id": "btc_rbot",
                        "account_id": "acc_multi",
                        "environment": "sandbox",
                        "strategy_name": "Regime_Breakout_OI_Trend",
                        "symbol": "BTC/USDT:USDT",
                        "enabled": True,
                        "scan_interval_sec": 60,
                        "extra": {"enable_funding": True},
                    },
                ],
            }

            class _DummyBackendRouter:
                def __init__(self) -> None:
                    self._be = DryRunBackend()

                def get_backend(self, acc_id: str, expect_sandbox: bool = True) -> DryRunBackend:
                    return self._be

                async def close_all(self) -> None:
                    return None

            captured_sup: List[MultiAccountSupervisor] = []

            async def _fake_run_loop(sup_self: MultiAccountSupervisor, *args: Any, **kwargs: Any) -> Dict[str, List[Any]]:
                captured_sup.append(sup_self)
                return {"acc_multi": []}

            async def _noop_bootstrap(*args: Any, **kwargs: Any) -> bool:
                return False

            with (
                patch.object(MultiAccountSupervisor, "run", _fake_run_loop),
                patch("exbot.live._bootstrap_regime_bridge_on_startup", _noop_bootstrap),
            ):
                asyncio.run(
                    run_multi_account_daemon(
                        accounts_source=acc_reg,
                        strategies_source=strategies_cfg,
                        state_db=tp / "exbot.db",
                        router_override=_DummyBackendRouter(),  # type: ignore[arg-type]
                        install_signals=False,
                        audit_state_dir=state_dir,
                    )
                )

            self.assertEqual(len(captured_sup), 1)
            sup = captured_sup[0]
            ctx = sup.get_context("acc_multi")
            runner = ctx.runner

            # Runner has per-symbol maps for both SOXL and BTC + registry
            self.assertIsNotNone(runner.asset_profile_registry)
            self.assertEqual(set(runner.asset_profiles.keys()), {"SOXL/USDT:USDT", "BTC/USDT:USDT"})
            self.assertEqual(runner.asset_profiles["BTC/USDT:USDT"].asset_class, AssetClass.CRYPTO)
            self.assertEqual(runner.asset_profiles["SOXL/USDT:USDT"].asset_class, AssetClass.TRADFI)
            self.assertEqual(set(runner.regime_bridges.keys()), {"SOXL/USDT:USDT", "BTC/USDT:USDT"})
            self.assertIsNot(
                runner.regime_bridges["SOXL/USDT:USDT"],
                runner.regime_bridges["BTC/USDT:USDT"],
            )
            self.assertEqual(set(runner.leverage_controllers.keys()), {"SOXL/USDT:USDT", "BTC/USDT:USDT"})
            self.assertIsNot(
                runner.leverage_controllers["SOXL/USDT:USDT"],
                runner.leverage_controllers["BTC/USDT:USDT"],
            )

            # SelfAuditMonitor has per-symbol symbol_configs
            self.assertIsNotNone(ctx.audit_monitor)
            self.assertEqual(set(ctx.audit_monitor.symbol_configs.keys()), {"SOXL/USDT:USDT", "BTC/USDT:USDT"})

            # Scanners receive their own symbol's bridge, leverage_controller, asset_profile, and enable_funding
            sc_by_id = {sc.config.strategy_id: sc for sc in sup.list_scanners()}
            self.assertIs(sc_by_id["soxl_rbot"].regime_bridge, runner.regime_bridges["SOXL/USDT:USDT"])
            self.assertIs(sc_by_id["btc_rbot"].regime_bridge, runner.regime_bridges["BTC/USDT:USDT"])
            self.assertIs(sc_by_id["btc_rbot"].leverage_controller, runner.leverage_controllers["BTC/USDT:USDT"])
            self.assertEqual(sc_by_id["btc_rbot"].asset_profile.symbol, "BTC/USDT:USDT")
            self.assertTrue(sc_by_id["btc_rbot"].config.enable_funding)

            # Legacy v3.2 files were atomically migrated during startup
            self.assertTrue((state_dir / "virtual_ledger_acc_multi.json").exists())
            self.assertTrue((state_dir / "regime_snapshot_acc_multi_soxl_usdt_usdt.json").exists())

    # ------------------------------------------------------------------ #
    # Scenario 10 (P0-2): End-to-end Funding History -> CausalMarketFeed
    # ------------------------------------------------------------------ #
    def test_10_p0_2_funding_history_adapter_backend_to_causal_market_feed(self) -> None:
        from unittest.mock import patch
        from exbot.runner import AdapterBackend
        from exbot.strategy_scanner import StrategyScanner
        from strategies.soxl_data import CausalMarketFeed

        fr_items = [
            FundingRate(symbol="BTC/USDT:USDT", funding_rate=Decimal("0.00015"), funding_timestamp=1700000000000),
            FundingRate(symbol="BTC/USDT:USDT", funding_rate=Decimal("0.00025"), funding_timestamp=1700028800000),
        ]

        class _FakeExchangeAdapter:
            async def fetch_funding_rate_history(self, symbol: str, *, limit: int = 30) -> List[FundingRate]:
                return list(fr_items)

        backend = AdapterBackend(_FakeExchangeAdapter())
        fetched = asyncio.run(backend.fetch_funding_rate_history("BTC/USDT:USDT", limit=10))
        self.assertEqual(len(fetched), 2)
        self.assertEqual(fetched[1].funding_rate, Decimal("0.00025"))

        # End-to-end through StrategyScanner -> real CausalMarketFeed
        base_ts = 1700000000000
        ohlcv_1h = [
            [base_ts + i * 3600_000, 60000.0 + i, 60100.0 + i, 59900.0 + i, 60050.0 + i, 100.0]
            for i in range(60)
        ]

        async def _fake_ohlcv(symbol: str, tf: str, limit: int) -> List[List[float]]:
            return ohlcv_1h

        captured_feeds: List[CausalMarketFeed] = []
        orig_feed_init = CausalMarketFeed.__init__

        def _spy_feed_init(feed_self: CausalMarketFeed, *args: Any, **kwargs: Any) -> None:
            orig_feed_init(feed_self, *args, **kwargs)
            captured_feeds.append(feed_self)

        async def _fake_balance(quote: str) -> Decimal:
            return Decimal("10000")

        sc_cfg = StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="btc_fund_test",
            account_id="acc1",
            symbol="BTC/USDT:USDT",
            enable_funding=True,
            kline_limit=60,
        )
        scanner = StrategyScanner(sc_cfg, ohlcv_fn=_fake_ohlcv, balance_fn=_fake_balance)
        dummy_runner = SimpleNamespace(
            backend=backend,
            execution_guard=None,
            store=IntentStore(":memory:"),
            policy=AccountRiskPolicy(max_single_risk_quote=Decimal("200"), max_daily_loss_quote=Decimal("500"), max_open_positions=5, allow_live=False),
            account_id="acc1",
        )
        with patch.object(CausalMarketFeed, "__init__", _spy_feed_init):
            asyncio.run(scanner.scan_and_submit(dummy_runner, now_ms=base_ts + 60 * 3600_000))

        self.assertTrue(len(captured_feeds) >= 1, "CausalMarketFeed was not instantiated during scan_once")
        feed_inst = captured_feeds[0]
        self.assertTrue(feed_inst.enable_funding)
        self.assertEqual(len(feed_inst._funding), 2)
        self.assertAlmostEqual(float(feed_inst._funding[0]["funding_rate"]), 0.00015, places=8)
        self.assertEqual(int(feed_inst._funding[1]["ts"]), 1700028800000)

    # ------------------------------------------------------------------ #
    # Scenario 11 (P0-3): Correlated group resolve() & contract_size
    # ------------------------------------------------------------------ #
    def test_11_p0_3_correlated_group_bypass_and_contract_size_exposure(self) -> None:
        from exbot.intent import IntentStatus
        from exexec.models import MarginMode, Position

        # ATK-1b: Unwarmed built-in crypto_major ETH + BTC must NOT bypass correlated_group_max_leverage=1.5x
        with tempfile.TemporaryDirectory() as td:
            vl = PersistentVirtualLedger(state_path=Path(td) / "vl_atk1b.json")
            # Hold $12,000 of ETH/USDT:USDT (not pre-cached in asset_profiles or registry._profiles)
            vl.record_fill("RBOT", signed_qty=Decimal("4"), price=Decimal("3000"), symbol="ETH/USDT:USDT")
            vl.update_equity(Decimal("10000"))

            policy = AccountRiskPolicy(
                max_single_risk_quote=Decimal("500"),
                max_daily_loss_quote=Decimal("1000"),
                max_open_positions=5,
                max_leverage=Decimal("3"),
                allow_live=False,
                max_account_gross_leverage=Decimal("3.0"),
                correlated_group_max_leverage=Decimal("1.5"),  # cap = $15,000
            )
            reg = AssetProfileRegistry()  # empty cache; ETH not pre-warmed
            runner = ExecutionRunner(
                policy=policy,
                store=IntentStore(":memory:"),
                backend=DryRunBackend(),
                config=RunnerConfig(confirm_live=False, shadow_mode=True),
                account_id="acc_atk1b",
                virtual_ledger=vl,
                asset_profile_registry=reg,
            )
            runner._last_mark_prices["ETH/USDT:USDT"] = Decimal("3000")

            btc_intent = TradeIntent(
                intent_id="atk1b-btc-1",
                exchange="binance",
                market_type=MarginMode.CROSS,
                symbol="BTC/USDT:USDT",
                direction=Direction.LONG,
                execution_mode=ExecutionMode.BRACKET,
                entry_price=Decimal("60000"),
                stop_loss=Decimal("58000"),
                take_profits=(TakeProfitTarget(price=Decimal("66000"), ratio=Decimal("1")),),
                risk_budget_quote=Decimal("200"),
                max_notional_quote=Decimal("6000"),
                leverage=Decimal("2"),
                dry_run=True,
                strategy_id="RBOT",
            )
            prec_btc = MarketPrecision(
                amount_step=Decimal("0.001"),
                price_tick=Decimal("0.1"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.001"),
                contract_size=Decimal("1"),
            )
            rec = asyncio.run(
                runner.submit_intent(
                    btc_intent,
                    precision=prec_btc,
                    reference_price=Decimal("60000"),
                    available_margin_quote=Decimal("10000"),
                    equity_quote=Decimal("10000"),
                    open_positions_count=1,
                )
            )
            self.assertEqual(rec.status, IntentStatus.REJECTED)
            self.assertIsNotNone(rec.reject_reason)

        # ATK-1c: Non-virtual-ledger fetch_positions must multiply by contract_size=0.01
        class _PosBackend(DryRunBackend):
            async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
                return [
                    Position(
                        symbol="BTC/USDT:USDT",
                        side="long",
                        contracts=Decimal("100"),
                        contract_size=Decimal("0.01"),
                        mark_price=Decimal("100000"),
                        entry_price=Decimal("100000"),
                    )
                ]

        policy_1c = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("10000"),
            max_open_positions=5,
            max_leverage=Decimal("3"),
            allow_live=False,
            max_account_gross_leverage=Decimal("2.5"),  # cap = $250,000; existing = 100 * 100000 * 0.01 = $100,000
        )
        runner_1c = ExecutionRunner(
            policy=policy_1c,
            store=IntentStore(":memory:"),
            backend=_PosBackend(),
            config=RunnerConfig(confirm_live=False, shadow_mode=True),
            account_id="acc_atk1c",
            virtual_ledger=None,
            asset_profile_registry=AssetProfileRegistry(),
        )
        intent_1c = TradeIntent(
            intent_id="atk1c-soxl-1",
            exchange="binance",
            market_type=MarginMode.CROSS,
            symbol="SOXL/USDT:USDT",
            direction=Direction.LONG,
            execution_mode=ExecutionMode.BRACKET,
            entry_price=Decimal("40"),
            stop_loss=Decimal("38"),
            take_profits=(TakeProfitTarget(price=Decimal("46"), ratio=Decimal("1")),),
            risk_budget_quote=Decimal("500"),
            max_notional_quote=Decimal("9999"),
            leverage=Decimal("2"),
            dry_run=True,
        )
        prec_soxl = MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            min_amount=Decimal("0.01"),
            contract_size=Decimal("1"),
        )
        rec_1c = asyncio.run(
            runner_1c.submit_intent(
                intent_1c,
                precision=prec_soxl,
                reference_price=Decimal("40"),
                available_margin_quote=Decimal("100000"),
                equity_quote=Decimal("100000"),
                open_positions_count=1,
            )
        )
        self.assertNotEqual(
            rec_1c.status,
            IntentStatus.REJECTED,
            msg=f"ATK-1c false reject (contract_size bug): {rec_1c.reject_reason}",
        )

    # ------------------------------------------------------------------ #
    # Scenario 12 (P1-1): Telegram /drain & /auto_route single & scoped
    # ------------------------------------------------------------------ #
    def test_12_p1_1_telegram_drain_auto_route_single_and_scoped_multi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            ts_now = int(datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)

            rb_a_soxl = LiveRegimeRouterBridge(router=_StubRouter(), snapshot_path=tp / "a_soxl.json", symbol="SOXL/USDT:USDT")
            rb_a_btc = LiveRegimeRouterBridge(router=_StubRouter(), snapshot_path=tp / "a_btc.json", symbol="BTC/USDT:USDT")
            rb_b_btc = LiveRegimeRouterBridge(router=_StubRouter(), snapshot_path=tp / "b_btc.json", symbol="BTC/USDT:USDT")
            for b in (rb_a_soxl, rb_a_btc, rb_b_btc):
                b.refresh_if_due(ts_now)

            runner_a = ExecutionRunner(
                policy=AccountRiskPolicy(max_single_risk_quote=Decimal("200"), max_daily_loss_quote=Decimal("500"), max_open_positions=5, allow_live=False),
                store=IntentStore(":memory:"),
                backend=DryRunBackend(),
                config=RunnerConfig(confirm_live=False, shadow_mode=True),
                account_id="acc_a",
                regime_bridge=rb_a_soxl,
                regime_bridges={"SOXL/USDT:USDT": rb_a_soxl, "BTC/USDT:USDT": rb_a_btc},
            )
            runner_b = ExecutionRunner(
                policy=AccountRiskPolicy(max_single_risk_quote=Decimal("200"), max_daily_loss_quote=Decimal("500"), max_open_positions=5, allow_live=False),
                store=IntentStore(":memory:"),
                backend=DryRunBackend(),
                config=RunnerConfig(confirm_live=False, shadow_mode=True),
                account_id="acc_b",
                regime_bridge=rb_b_btc,
                regime_bridges={"BTC/USDT:USDT": rb_b_btc},
            )

            tg = TelegramBotController(
                TelegramConfig(bot_token="123:abc", chat_id="1001", allowed_chat_ids=("1001",), allowed_user_ids={42}),
                notifier=_FakeNotifier(),
            )

            # Single-account runner: /drain & /auto_route (no NameError, supports symbol scoping)
            asyncio.run(tg.handle_command(runner_a, "1001", "/drain BTC/USDT:USDT", user_id=42))
            self.assertEqual(rb_a_btc.manual_override, ManualRoutingOverride.FORCE_DRAINING)
            self.assertEqual(rb_a_soxl.manual_override, ManualRoutingOverride.AUTO)

            asyncio.run(tg.handle_command(runner_a, "1001", "/auto_route BTC/USDT:USDT", user_id=42))
            self.assertEqual(rb_a_btc.manual_override, ManualRoutingOverride.AUTO)

            # Multi-account supervisor: scoped by account_id & symbol
            sup = MultiAccountSupervisor(
                contexts={
                    "acc_a": AccountContext(account_id="acc_a", exchange="binance", environment="sandbox", runner=runner_a),
                    "acc_b": AccountContext(account_id="acc_b", exchange="binance", environment="sandbox", runner=runner_b),
                }
            )
            asyncio.run(tg.handle_command(sup, "1001", "/drain acc_a BTC/USDT:USDT", user_id=42))
            self.assertEqual(rb_a_btc.manual_override, ManualRoutingOverride.FORCE_DRAINING)
            self.assertEqual(rb_a_soxl.manual_override, ManualRoutingOverride.AUTO)
            self.assertEqual(rb_b_btc.manual_override, ManualRoutingOverride.AUTO)

            asyncio.run(tg.handle_command(sup, "1001", "/auto_route acc_a BTC/USDT:USDT", user_id=42))
            self.assertEqual(rb_a_btc.manual_override, ManualRoutingOverride.AUTO)

    # ------------------------------------------------------------------ #
    # Scenario 13 (P1-2): Safe asset_profile fallback when __init__ bypassed
    # ------------------------------------------------------------------ #
    def test_13_p1_2_strategy_safe_asset_profile_default(self) -> None:
        from strategies.soxl_paradigms import Dual_Mode_Regime_Router, Regime_Breakout_OI_Trend

        dmrr = object.__new__(Dual_Mode_Regime_Router)
        rbot = object.__new__(Regime_Breakout_OI_Trend)
        self.assertIsNone(getattr(dmrr, "asset_profile", None))
        self.assertIsNone(dmrr.asset_profile)
        self.assertIsNone(rbot.asset_profile)

    # ------------------------------------------------------------------ #
    # Scenario 14 (P1-NEW-1 / ATK-5a3): Single-account /audit_ack <scope>
    # ------------------------------------------------------------------ #
    def test_14_p1_new_1_single_account_audit_ack_scoped_isolation(self) -> None:
        # ignore_cleanup_errors: Windows 下 SQLite WAL 句柄可能在 rmtree 时仍被占用
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            tp = Path(td)
            mon = SelfAuditMonitor(
                account_id="single_acc",
                config=SelfAuditConfig(),
                journal=SelfAuditJournal(
                    sqlite_path=tp / "audit_single.db",
                    jsonl_path=tp / "audit_single.jsonl",
                ),
            )
            mon._draining_by_scope = {
                "SOXL/USDT:USDT": "TEST_SOXL_SHOCK",
                "BTC/USDT:USDT": "TEST_BTC_SHOCK",
            }
            mon._draining_active = True

            runner_single = ExecutionRunner(
                policy=AccountRiskPolicy(
                    max_single_risk_quote=Decimal("200"),
                    max_daily_loss_quote=Decimal("500"),
                    max_open_positions=5,
                    allow_live=False,
                ),
                store=IntentStore(":memory:"),
                backend=DryRunBackend(),
                config=RunnerConfig(confirm_live=False, shadow_mode=True),
                account_id="single_acc",
                audit_monitor=mon,
            )

            tg = TelegramBotController(
                TelegramConfig(bot_token="123:abc", chat_id="1001", allowed_chat_ids=("1001",), allowed_user_ids={42}),
                notifier=_FakeNotifier(),
            )

            reply = asyncio.run(
                tg.handle_command(runner_single, "1001", "/audit_ack SOXL/USDT:USDT reviewed_soxl", user_id=42)
            )
            self.assertIsNotNone(reply)
            self.assertIn("reviewed_soxl", reply or "")
            # P0-10: /audit_ack 改为两步确认（60s nonce + 内联按钮），首包只下发确认视图，不得直接解除保护
            self.assertIn("确认解除自审 L2 保护", reply or "")
            self.assertEqual(mon.draining_scopes, ("BTC/USDT:USDT", "SOXL/USDT:USDT"))
            # 点击「确认解除」回调后，仅清除指定 scope
            buttons = (tg.notifier.last_kwargs.get("reply_markup") or {}).get("inline_keyboard") or []
            confirm_data = buttons[0][0]["callback_data"]
            self.assertTrue(str(confirm_data).startswith("ac:"))
            ack_reply = asyncio.run(
                tg.handle_callback(runner_single, "1001", None, str(confirm_data), user_id=42)
            )
            self.assertIsNotNone(ack_reply)
            self.assertEqual(mon.draining_scopes, ("BTC/USDT:USDT",))
            self.assertNotIn("SOXL/USDT:USDT", mon.draining_scopes)
            self.assertIn("BTC/USDT:USDT", mon.draining_scopes)
            # Windows: release the journal SQLite handle before tempdir cleanup.
            mon.close()
            try:
                mon.journal.close()
            except Exception:
                pass
            self.assertTrue(mon.draining_active)
            # Windows: release the journal SQLite handle before tempdir cleanup.
            mon.close()

    # ------------------------------------------------------------------ #
    # Scenario 15 (P1-NEW-2 / ATK-5a2): Unknown symbol/account rejected
    # ------------------------------------------------------------------ #
    def test_15_p1_new_2_unknown_symbol_or_account_drain_auto_route_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            ts_now = int(datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)

            rb_soxl = LiveRegimeRouterBridge(router=_StubRouter(), snapshot_path=tp / "soxl.json", symbol="SOXL/USDT:USDT")
            rb_btc = LiveRegimeRouterBridge(router=_StubRouter(), snapshot_path=tp / "btc.json", symbol="BTC/USDT:USDT")
            rb_eth = LiveRegimeRouterBridge(router=_StubRouter(), snapshot_path=tp / "eth.json", symbol="ETH/USDT:USDT")
            for b in (rb_soxl, rb_btc, rb_eth):
                b.refresh_if_due(ts_now)

            runner_single = ExecutionRunner(
                policy=AccountRiskPolicy(
                    max_single_risk_quote=Decimal("200"),
                    max_daily_loss_quote=Decimal("500"),
                    max_open_positions=5,
                    allow_live=False,
                ),
                store=IntentStore(":memory:"),
                backend=DryRunBackend(),
                config=RunnerConfig(confirm_live=False, shadow_mode=True),
                account_id="acc_a",
                regime_bridge=rb_soxl,
                regime_bridges={"SOXL/USDT:USDT": rb_soxl, "BTC/USDT:USDT": rb_btc},
            )
            runner_b = ExecutionRunner(
                policy=AccountRiskPolicy(
                    max_single_risk_quote=Decimal("200"),
                    max_daily_loss_quote=Decimal("500"),
                    max_open_positions=5,
                    allow_live=False,
                ),
                store=IntentStore(":memory:"),
                backend=DryRunBackend(),
                config=RunnerConfig(confirm_live=False, shadow_mode=True),
                account_id="acc_b",
                regime_bridge=rb_eth,
                regime_bridges={"ETH/USDT:USDT": rb_eth},
            )

            tg = TelegramBotController(
                TelegramConfig(bot_token="123:abc", chat_id="1001", allowed_chat_ids=("1001",), allowed_user_ids={42}),
                notifier=_FakeNotifier(),
            )

            # Single-account: /drain NONEXISTENT must return error and keep SOXL & BTC in AUTO
            reply_drain = asyncio.run(
                tg.handle_command(runner_single, "1001", "/drain NONEXISTENT/USDT:USDT", user_id=42)
            )
            self.assertIn("未找到标的", reply_drain or "")
            self.assertEqual(rb_soxl.manual_override, ManualRoutingOverride.AUTO)
            self.assertEqual(rb_btc.manual_override, ManualRoutingOverride.AUTO)

            # Single-account: /auto_route NONEXISTENT must return error and keep SOXL & BTC unchanged
            reply_auto = asyncio.run(
                tg.handle_command(runner_single, "1001", "/auto_route NONEXISTENT/USDT:USDT", user_id=42)
            )
            self.assertIn("未找到标的", reply_auto or "")
            self.assertEqual(rb_soxl.manual_override, ManualRoutingOverride.AUTO)
            self.assertEqual(rb_btc.manual_override, ManualRoutingOverride.AUTO)

            # Multi-account: unknown account_id or unknown symbol must return error with zero side effects
            sup = MultiAccountSupervisor(
                contexts={
                    "acc_a": AccountContext(account_id="acc_a", exchange="binance", environment="sandbox", runner=runner_single),
                    "acc_b": AccountContext(account_id="acc_b", exchange="binance", environment="sandbox", runner=runner_b),
                }
            )
            reply_bad_acc = asyncio.run(
                tg.handle_command(sup, "1001", "/drain bad_acc SOXL/USDT:USDT", user_id=42)
            )
            self.assertIn("未找到", reply_bad_acc or "")
            self.assertEqual(rb_soxl.manual_override, ManualRoutingOverride.AUTO)
            self.assertEqual(rb_btc.manual_override, ManualRoutingOverride.AUTO)
            self.assertEqual(rb_eth.manual_override, ManualRoutingOverride.AUTO)

            reply_bad_sym = asyncio.run(
                tg.handle_command(sup, "1001", "/drain acc_a NONEXISTENT/USDT:USDT", user_id=42)
            )
            self.assertIn("未找到", reply_bad_sym or "")
            self.assertEqual(rb_soxl.manual_override, ManualRoutingOverride.AUTO)
            self.assertEqual(rb_btc.manual_override, ManualRoutingOverride.AUTO)
            self.assertEqual(rb_eth.manual_override, ManualRoutingOverride.AUTO)


if __name__ == "__main__":
    unittest.main()
