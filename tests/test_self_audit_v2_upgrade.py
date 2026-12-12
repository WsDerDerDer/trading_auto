# -*- coding: utf-8 -*-
"""Comprehensive unittest suite for trading_auto v3.3 Self-Audit v2 & End-to-End Wiring.

Covers all P0/P1/P2 requirements and all 7 Blocker + 5 Major design review fixes.
Runs purely with Python standard library ``unittest`` (no pytest required).
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock

import yaml

from exbot.account_context import AccountContext
from exbot.audit_monitor import (
    AuditCategory,
    AuditLevel,
    SelfAuditConfig,
    SelfAuditJournal,
    SelfAuditMonitor,
    safe_audit_invoke,
)
from exbot.cli import _load_policy
from exbot.health import HealthMetricsServer
from exbot.live import _policy_from_profile
from exbot.risk import AccountRiskPolicy, RiskCheckContext, RiskGuard
from exbot.runner import AdapterBackend, DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentStore
from exbot.supervisor import MultiAccountSupervisor
from exbot.telegram import (
    TelegramConfig,
    TelegramBotController,
    TelegramNotifier,
    build_notification_reply_markup,
    format_notification_message,
)
from exexec.models import MarketPrecision, Side
from routing.dynamic_leverage import (
    DrawdownBrakeTier,
    DynamicLeverageConfig,
    DynamicLeverageController,
)
from strategies.macro_regime_gate import DailyBar

REPO_ROOT = Path(__file__).resolve().parents[1]
SOXL_6Y_SNAPSHOT = Path(
    "/working_dir/c_9cf5f8de079868a0/artifacts/file_generation/ttl=63d/intermediate/td_bundle/soxl_twelvedata_multiyear_snapshot.json"
)


def _sample_precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
        min_amount=Decimal("0.01"),
    )


class TestSelfAuditV2Core(unittest.TestCase):
    """P0-2, P0-3, P1-1, P1-2, P1-4, P2-1, P2-2 & Major-1..4."""

    def test_persistence_restart_and_fail_closed_corrupted_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "self_audit.db"
            jsonl_path = Path(td) / "self_audit_journal.jsonl"
            journal = SelfAuditJournal(sqlite_path=db_path, jsonl_path=jsonl_path)
            try:
                mon = SelfAuditMonitor("bn_sub_trackc", journal=journal)
                ts = 1_796_870_400_000
                # Record daily snapshots + HMM regime history + trades triggering BBSS L2
                mon.record_daily_snapshot(
                    ts_ms=ts, equity=10000.0, has_active_exposure=True, hmm_regime="BULL_TREND"
                )
                mon.record_daily_snapshot(
                    ts_ms=ts + 86_400_000, equity=9000.0, has_active_exposure=True, hmm_regime="BEAR_CRASH"
                )
                for i in range(9):
                    mon.record_closed_trade(
                        ts_ms=ts + (i + 2) * 3_600_000,
                        strategy_id="v32_bbss_soxl",
                        realized_pnl=-50.0,
                        account_equity=9000.0,
                        intent_id=f"bbss_loss_{i}",
                    )
                self.assertTrue(mon.draining_active)
                self.assertIn("STRAT_CONSEC_LOSS_PROTECT", mon.draining_reason or "")
                saved_cusum = mon.status_snapshot()["cusum_sigma"]
                self.assertGreater(saved_cusum, 0.0)
            finally:
                journal.close()

            # Restart with fresh journal & monitor
            journal2 = SelfAuditJournal(sqlite_path=db_path, jsonl_path=jsonl_path)
            try:
                mon2 = SelfAuditMonitor("bn_sub_trackc", journal=journal2)
                self.assertTrue(mon2.load_state())
                self.assertTrue(mon2.draining_active)
                self.assertAlmostEqual(mon2.status_snapshot()["cusum_sigma"], saved_cusum, places=3)
                self.assertEqual(mon2.status_snapshot()["ledgers"]["BBSS"]["consec_losses"], 9)
                # Dedup id persists across restart
                res_dup = mon2.record_closed_trade(
                    ts_ms=ts + 100_000_000,
                    strategy_id="v32_bbss_soxl",
                    realized_pnl=-50.0,
                    account_equity=9000.0,
                    intent_id="bbss_loss_0",
                )
                self.assertEqual(res_dup.snapshot["ledgers"]["BBSS"]["total_trades"], 9)
                self.assertTrue(journal2.wal_checkpoint("PASSIVE"))
            finally:
                journal2.close()

            # Corrupt state_json directly in SQLite -> fail-closed must keep draining_active=True
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                "UPDATE self_audit_state SET state_json = '{corrupted' WHERE account_id = 'bn_sub_trackc'"
            )
            conn.commit()
            conn.close()

            journal3 = SelfAuditJournal(sqlite_path=db_path, jsonl_path=jsonl_path)
            try:
                mon3 = SelfAuditMonitor("bn_sub_trackc", journal=journal3)
                self.assertTrue(mon3.load_state())
                self.assertTrue(mon3.draining_active)
            finally:
                journal3.close()

    def test_cusum_idle_freeze_oscillation_and_zero_equity_guardrail(self) -> None:
        mon = SelfAuditMonitor("acct_cusum")
        ts = 1_790_000_000_000
        mon.record_daily_snapshot(ts_ms=ts, equity=10000.0, has_active_exposure=True)
        # Drop equity to build CUSUM
        mon.record_daily_snapshot(ts_ms=ts + 86_400_000, equity=8500.0, has_active_exposure=True)
        cusum_before_idle = mon.status_snapshot()["cusum_sigma"]
        self.assertGreater(cusum_before_idle, 4.0)

        # 30 idle flat days -> CUSUM must remain strictly frozen
        for d in range(1, 31):
            mon.record_daily_snapshot(
                ts_ms=ts + (d + 1) * 86_400_000,
                equity=8500.0,
                has_active_exposure=False,
            )
        self.assertAlmostEqual(mon.status_snapshot()["cusum_sigma"], cusum_before_idle, places=6)

        # Major-4: equity <= 0 guardrail -> L1_WARN only, does NOT mutate equity/DD/CUSUM or trigger L2
        res_zero = mon.record_daily_snapshot(ts_ms=ts + 35 * 86_400_000, equity=0.0, has_active_exposure=True)
        self.assertFalse(mon.draining_active)
        self.assertEqual(res_zero.emitted_events[0].rule_id, "INTEGRITY_EQUITY_INVALID")
        self.assertEqual(res_zero.emitted_events[0].level, AuditLevel.L1_WARN)
        self.assertEqual(mon.status_snapshot()["last_equity"], 8500.0)

        # +15% / -15% x 15 rounds oscillation -> log-return CUSUM breaches 7.50 sigma L2
        mon_osc = SelfAuditMonitor("acct_osc")
        eq = 10000.0
        t = ts
        mon_osc.record_daily_snapshot(ts_ms=t, equity=eq, has_active_exposure=True)
        for _ in range(15):
            t += 86_400_000
            eq *= 1.15
            mon_osc.record_daily_snapshot(ts_ms=t, equity=eq, has_active_exposure=True)
            t += 86_400_000
            eq *= 0.85
            mon_osc.record_daily_snapshot(ts_ms=t, equity=eq, has_active_exposure=True)
        self.assertTrue(mon_osc.draining_active)
        self.assertGreaterEqual(mon_osc.status_snapshot()["cusum_sigma"], 7.50)

    def test_dual_tier_ledger_skewed_pf_and_masked_consec_losses(self) -> None:
        # 1. High-WR skewed big losses: 14 wins (+10) & 6 losses (-40) -> WR=70%, PF=140/240=0.583 -> L1 PF warn
        mon = SelfAuditMonitor("acct_skew")
        ts = 1_790_000_000_000
        l1_pf_seen = False
        for i in range(20):
            pnl = 10.0 if i < 14 else -40.0
            res = mon.record_closed_trade(
                ts_ms=ts + i * 3600_000,
                strategy_id="RBOT",
                realized_pnl=pnl,
                account_equity=10000.0,
                intent_id=f"skew_{i}",
            )
            if any(e.rule_id == "STRAT_ROLLING_PF_WARN" for e in res.emitted_events):
                l1_pf_seen = True
        self.assertTrue(l1_pf_seen)
        self.assertFalse(mon.draining_active)  # net loss is 100 / 10000 = 1% -> NOT L2

        # 2. Major-4: PF=0.38 with small net loss (4% of equity) must NOT trigger L2
        mon_small = SelfAuditMonitor("acct_pf_small")
        for i in range(20):
            pnl = 19.0 if i < 14 else -110.0  # gross_win=266, gross_loss=660 -> PF=0.403, net=-394 (3.94% of 10k)
            if i == 19:
                pnl = -150.0  # gross_loss=700 -> PF=0.38, net=-434 (4.34%)
            mon_small.record_closed_trade(
                ts_ms=ts + i * 3600_000,
                strategy_id="RBOT",
                realized_pnl=pnl,
                account_equity=10000.0,
                intent_id=f"small_{i}",
            )
        self.assertFalse(mon_small.draining_active)

        # 3a. Stage-5 calibrated boundary: PF=0.424 & net_loss=19% is inside 6Y healthy envelope -> must NOT trigger L2
        mon_env = SelfAuditMonitor("acct_pf_env")
        for i in range(20):
            pnl = 100.0 if i < 14 else -550.0  # gross_win=1400, gross_loss=3300 -> PF=0.424, net=-1900 (19% of 10k)
            mon_env.record_closed_trade(
                ts_ms=ts + i * 3600_000,
                strategy_id="RBOT",
                realized_pnl=pnl,
                account_equity=10000.0,
                intent_id=f"env_{i}",
            )
        self.assertFalse(mon_env.draining_active)

        # 3b. Attack C2-a (severe tier): PF=0.348 < 0.40 AND net_loss=25.0% >= 24.0% -> L2 STRAT_PF_SEVERE_COLLAPSE
        mon_sev = SelfAuditMonitor("acct_pf_sev")
        for i in range(20):
            pnl = 89.0 if i < 15 else -767.0  # gross_win=1335, gross_loss=3835 -> PF=0.348, net=-2500 (25.0% of 10k)
            mon_sev.record_closed_trade(
                ts_ms=ts + i * 3600_000,
                strategy_id="RBOT",
                realized_pnl=pnl,
                account_equity=10000.0,
                intent_id=f"sev_{i}",
            )
        self.assertTrue(mon_sev.draining_active)
        self.assertIn("STRAT_PF_SEVERE_COLLAPSE", mon_sev.draining_reason or "")

        # 3c. Attack C2-b (hard floor tier): PF=0.250 < 0.30 AND net_loss=15.0% >= 12.0% -> L2 STRAT_PF_SEVERE_COLLAPSE
        mon_hard = SelfAuditMonitor("acct_pf_hard")
        for i in range(20):
            pnl = (500.0 / 15.0) if i < 15 else -400.0  # gross_win=500, gross_loss=2000 -> PF=0.250, net=-1500 (15.0% of 10k)
            mon_hard.record_closed_trade(
                ts_ms=ts + i * 3600_000,
                strategy_id="RBOT",
                realized_pnl=pnl,
                account_equity=10000.0,
                intent_id=f"hard_{i}",
            )
        self.assertTrue(mon_hard.draining_active)
        self.assertIn("STRAT_PF_SEVERE_COLLAPSE", mon_hard.draining_reason or "")

        # 4. Masked per-strategy consecutive losses: BBSS loses 9 while RBOT wins in between
        mon_mask = SelfAuditMonitor("acct_mask")
        for i in range(9):
            mon_mask.record_closed_trade(
                ts_ms=ts + (2 * i) * 3600_000,
                strategy_id="BBSS",
                realized_pnl=-25.0,
                account_equity=10000.0,
                intent_id=f"bbss_{i}",
            )
            if i < 8:
                mon_mask.record_closed_trade(
                    ts_ms=ts + (2 * i + 1) * 3600_000,
                    strategy_id="RBOT",
                    realized_pnl=40.0,
                    account_equity=10000.0,
                    intent_id=f"rbot_{i}",
                )
        self.assertTrue(mon_mask.draining_active)
        self.assertEqual(mon_mask.status_snapshot()["ledgers"]["PORTFOLIO"]["consec_losses"], 1)
        self.assertEqual(mon_mask.status_snapshot()["ledgers"]["BBSS"]["consec_losses"], 9)

    def test_scanner_heartbeat_weekend_no_l2_and_drought_only_when_active(self) -> None:
        mon = SelfAuditMonitor("acct_live")
        ts = 1_790_000_000_000
        # Major-2: feed_ok=True but 12h old bar (weekend/market close) -> L1 ONLY, NEVER L2
        res_wknd = mon.record_scanner_heartbeat(
            ts_ms=ts,
            strategy_id="v32_rbot_soxl",
            bar_ts_ms=ts - 12 * 3600 * 1000,
            bar_interval_sec=3600.0,
            is_strategy_active=True,
            signal_generated=False,
            feed_ok=True,
        )
        self.assertFalse(mon.draining_active)
        self.assertTrue(any(e.rule_id == "INTEGRITY_BAR_STALE_WARN" for e in res_wknd.emitted_events))

        # feed_ok=False for 6 min -> L1; for 31 min -> L2
        res_f1 = mon.record_scanner_heartbeat(
            ts_ms=ts + 360_000,
            strategy_id="v32_rbot_soxl",
            bar_ts_ms=None,
            bar_interval_sec=3600.0,
            is_strategy_active=True,
            signal_generated=False,
            feed_ok=False,
        )
        self.assertFalse(mon.draining_active)
        self.assertTrue(any(e.rule_id == "INTEGRITY_DATA_FEED_STALE_WARN" for e in res_f1.emitted_events))

        res_f2 = mon.record_scanner_heartbeat(
            ts_ms=ts + 1_860_000,
            strategy_id="v32_rbot_soxl",
            bar_ts_ms=None,
            bar_interval_sec=3600.0,
            is_strategy_active=True,
            signal_generated=False,
            feed_ok=False,
        )
        self.assertTrue(mon.draining_active)
        self.assertTrue(any(e.rule_id == "INTEGRITY_DATA_FEED_STALE_PROTECT" for e in res_f2.emitted_events))

        # BBSS inactive for 60 days -> drought stays 0; active for 46 days -> L1 drought warn (never L2)
        mon_d = SelfAuditMonitor("acct_drought")
        t0 = 1_790_000_000_000
        mon_d.record_scanner_heartbeat(
            ts_ms=t0,
            strategy_id="BBSS",
            bar_ts_ms=t0 - 1800_000,
            bar_interval_sec=1800.0,
            is_strategy_active=False,
            signal_generated=False,
            feed_ok=True,
        )
        mon_d.record_scanner_heartbeat(
            ts_ms=t0 + 60 * 86_400_000,
            strategy_id="BBSS",
            bar_ts_ms=t0 + 60 * 86_400_000 - 1800_000,
            bar_interval_sec=1800.0,
            is_strategy_active=False,
            signal_generated=False,
            feed_ok=True,
        )
        self.assertEqual(mon_d.status_snapshot()["active_drought_days"].get("BBSS", 0.0), 0.0)
        res_dr = mon_d.record_scanner_heartbeat(
            ts_ms=t0 + 106 * 86_400_000,
            strategy_id="BBSS",
            bar_ts_ms=t0 + 106 * 86_400_000 - 1800_000,
            bar_interval_sec=1800.0,
            is_strategy_active=True,
            signal_generated=False,
            feed_ok=True,
        )
        self.assertTrue(any(e.rule_id == "STRAT_SIGNAL_DROUGHT_WARN" for e in res_dr.emitted_events))
        self.assertFalse(mon_d.draining_active)

    def test_margin_flat_reset_and_missing_fail_closed(self) -> None:
        mon = SelfAuditMonitor("acct_margin")
        ts = 1_790_000_000_000
        # 2 missing readings then flat -> counter resets to 0
        mon.record_margin_snapshot(ts_ms=ts, margin_ratio_pct=None, min_liq_distance_pct=None, has_open_position=True)
        mon.record_margin_snapshot(ts_ms=ts + 30_000, margin_ratio_pct=None, min_liq_distance_pct=None, has_open_position=True)
        mon.record_margin_snapshot(ts_ms=ts + 60_000, margin_ratio_pct=None, min_liq_distance_pct=None, has_open_position=False)
        # 1 more missing after reopen -> should NOT trigger streak=3 yet
        res_1 = mon.record_margin_snapshot(ts_ms=ts + 90_000, margin_ratio_pct=None, min_liq_distance_pct=None, has_open_position=True)
        self.assertEqual(len(res_1.emitted_events), 0)
        # 2 more -> streak=3 triggers L1
        mon.record_margin_snapshot(ts_ms=ts + 120_000, margin_ratio_pct=None, min_liq_distance_pct=None, has_open_position=True)
        res_3 = mon.record_margin_snapshot(ts_ms=ts + 150_000, margin_ratio_pct=None, min_liq_distance_pct=None, has_open_position=True)
        self.assertTrue(any(e.rule_id == "INTEGRITY_MARGIN_DATA_MISSING" for e in res_3.emitted_events))
        # Margin ratio <= 160% -> L2
        res_l2 = mon.record_margin_snapshot(ts_ms=ts + 180_000, margin_ratio_pct=150.0, min_liq_distance_pct=15.0, has_open_position=True)
        self.assertTrue(mon.draining_active)
        self.assertTrue(any(e.rule_id == "EXEC_MARGIN_RATIO_PROTECT" for e in res_l2.emitted_events))

    def test_five_tier_drawdown_monotonic_no_dead_code(self) -> None:
        cfg_lev = DynamicLeverageConfig()
        cfg_aud = SelfAuditConfig()
        self.assertLess(cfg_aud.dd_warn_pct, cfg_lev.dd_caution_enter_pct)
        self.assertLess(cfg_lev.dd_caution_enter_pct, cfg_lev.dd_defensive_enter_pct)
        self.assertLess(cfg_lev.dd_defensive_enter_pct, cfg_lev.dd_soft_halt_enter_pct)
        self.assertLess(cfg_lev.dd_soft_halt_enter_pct, cfg_aud.dd_protect_pct)

        # Verify actual transitions at 25%, 28%, 35%, 42%, 46%
        mon = SelfAuditMonitor("acct_dd", config=SelfAuditConfig(cusum_protect_sigma=999.0, cusum_warn_sigma=998.0))
        bars = [
            DailyBar(bar_date=d, open=30.0, high=31.0, low=29.0, close=30.0, volume=1e6)
            for d in [
                __import__("datetime").date(2025, 1, 1) + __import__("datetime").timedelta(days=i)
                for i in range(30)
            ]
        ]
        ctrl = DynamicLeverageController(bars, initial_peak_equity=1000.0)
        ts = 1_740_000_000_000
        mon.record_daily_snapshot(ts_ms=ts, equity=1000.0, has_active_exposure=False)
        # 25% DD -> L1 warn, lev still NORMAL
        r25 = mon.record_daily_snapshot(ts_ms=ts + 86_400_000, equity=750.0, has_active_exposure=False)
        self.assertTrue(any(e.rule_id == "STRAT_DD_WARN" for e in r25.emitted_events))
        self.assertEqual(ctrl.evaluate(ts, total_equity=750.0).dd_tier, DrawdownBrakeTier.NORMAL)
        # 28% -> CAUTION
        self.assertEqual(ctrl.evaluate(ts, total_equity=720.0).dd_tier, DrawdownBrakeTier.CAUTION)
        # 35% -> DEFENSIVE
        self.assertEqual(ctrl.evaluate(ts, total_equity=650.0).dd_tier, DrawdownBrakeTier.DEFENSIVE)
        # 42% -> SOFT_HALT (0.25x)
        d42 = ctrl.evaluate(ts, total_equity=580.0)
        self.assertEqual(d42.dd_tier, DrawdownBrakeTier.SOFT_HALT)
        self.assertEqual(d42.dd_multiplier, 0.25)
        self.assertFalse(mon.draining_active)
        # 46% -> L2 hard DD protect
        r46 = mon.record_daily_snapshot(ts_ms=ts + 2 * 86_400_000, equity=540.0, has_active_exposure=False)
        self.assertTrue(mon.draining_active)
        self.assertTrue(any(e.rule_id == "STRAT_DD_HARD_PROTECT" for e in r46.emitted_events))

    def test_thread_safety_and_exception_isolation(self) -> None:
        mon = SelfAuditMonitor("acct_conc")
        errors = []

        def worker(idx: int) -> None:
            try:
                for j in range(25):
                    mon.record_closed_trade(
                        ts_ms=1_790_000_000_000 + idx * 1000 + j,
                        strategy_id="RBOT" if j % 2 == 0 else "BBSS",
                        realized_pnl=10.0 if j % 3 else -8.0,
                        account_equity=10000.0,
                        intent_id=f"w{idx}_{j}",
                    )
                    _ = mon.status_snapshot()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(mon.status_snapshot()["ledgers"]["PORTFOLIO"]["total_trades"], 100)

        # Exception isolation via safe_audit_invoke
        async def _run_iso() -> None:
            bad_mon = MagicMock()
            bad_mon.record_daily_snapshot.side_effect = sqlite3.OperationalError("database is locked")
            res = await safe_audit_invoke(bad_mon, "record_daily_snapshot", ts_ms=1, equity=100.0)
            self.assertIsNone(res)

        asyncio.run(_run_iso())


class TestEndToEndWiringAndGovernance(unittest.TestCase):
    """P0-1, P0-4, P1-5, Blocker-1..7, Major-1..5 end-to-end tests."""

    def test_supervisor_resume_vs_audit_ack_telegram_and_health(self) -> None:
        async def _run() -> None:
            store = IntentStore(":memory:")
            mon = SelfAuditMonitor("bn_sub_trackc")
            # Trigger L2 protection
            mon.record_daily_snapshot(ts_ms=1_790_000_000_000, equity=10000.0)
            mon.record_daily_snapshot(ts_ms=1_790_086_400_000, equity=5000.0)
            self.assertTrue(mon.draining_active)

            pol = AccountRiskPolicy(
                max_single_risk_quote=Decimal("50000"),
                max_daily_loss_quote=Decimal("50000"),
                max_open_positions=3,
                max_leverage=Decimal("3"),
                allow_live=False,
                max_single_risk_pct=Decimal("0.12"),
                max_daily_loss_pct=Decimal("0.18"),
            )
            runner = ExecutionRunner(
                policy=pol,
                store=store,
                backend=DryRunBackend(),
                account_id="bn_sub_trackc",
                audit_monitor=mon,
            )
            ctx = AccountContext(
                account_id="bn_sub_trackc",
                exchange="binance",
                environment="sandbox",
                runner=runner,
                audit_draining=mon.draining_active,
                audit_draining_reason=mon.draining_reason,
                audit_monitor=mon,
                symbols=["SOXL/USDT:USDT"],
            )
            hs = HealthMetricsServer(port=0, sqlite_check=lambda: True)
            sup = MultiAccountSupervisor(
                contexts={"bn_sub_trackc": ctx},
                store=store,
                audit_monitors={"bn_sub_trackc": mon},
                health_server=hs,
            )

            # 1. step_account keeps L2 draining and exposes self_audit in /healthz
            await sup.step_account("bn_sub_trackc", now_ms=1_790_090_000_000)
            self.assertTrue(ctx.audit_draining)
            _, health_payload = await hs.evaluate_health()
            self.assertIn("self_audit", health_payload)
            self.assertTrue(health_payload["self_audit"]["bn_sub_trackc"]["draining_active"])

            # 2. /resume does NOT silently clear L2
            res_resume = sup.resume_account("bn_sub_trackc", reason="test")
            self.assertTrue(res_resume["still_audit_draining"]["bn_sub_trackc"])
            self.assertTrue(ctx.audit_draining)
            self.assertTrue(mon.draining_active)

            # 3. Telegram /audit, /resume prompt, /audit_ack require_user=True & atomic clear
            sent_messages = []
            tg_cfg = TelegramConfig(
                bot_token="123:test_token",
                chat_id="1001",
                allowed_user_ids=("42",),
            )
            notifier = TelegramNotifier(
                tg_cfg,
                send_markup_fn=lambda cid, txt, mk: sent_messages.append((cid, txt, mk)),
            )
            self.assertEqual(notifier._resolve_dedup_window("self_audit_l2_protect"), 0.0)
            card = format_notification_message("self_audit_l2_protect", "🚨 [L2 自我保护] 测试卡片", {"raw": "hidden"})
            self.assertEqual(card, "🚨 [L2 自我保护] 测试卡片")
            self.assertNotIn("hidden", card)
            mk = build_notification_reply_markup("self_audit_l2_protect", {})
            self.assertIsNotNone(mk)

            ctrl = TelegramBotController(
                tg_cfg,
                notifier=notifier,
                send_markup_fn=lambda cid, txt, mk: sent_messages.append((cid, txt, mk)),
                edit_fn=lambda cid, mid, txt, mk: sent_messages.append((cid, txt, mk)),
            )
            # Unauthorized user cannot execute /audit_ack
            unauth = await ctrl.handle_command(sup, "1001", "/audit_ack bn_sub_trackc hack", user_id="999")
            self.assertIsNone(unauth)
            self.assertTrue(ctx.audit_draining)

            # /resume requires 60s nonce confirmation (rc:<nonce>) and warns about L2
            res_tg_resume_prompt = await ctrl.handle_command(sup, "1001", "/resume bn_sub_trackc", user_id="42")
            self.assertIn("确认恢复", res_tg_resume_prompt or "")
            rc_cb = sent_messages[-1][2]["inline_keyboard"][0][0]["callback_data"]
            self.assertTrue(rc_cb.startswith("rc:"))
            res_tg_resume = await ctrl.handle_callback(sup, "1001", 1, rc_cb, user_id="42")
            self.assertIn("/audit_ack", res_tg_resume or "")
            self.assertTrue(ctx.audit_draining)

            # /audit renders snapshot
            res_tg_audit = await ctrl.handle_command(sup, "1001", "/audit bn_sub_trackc", user_id="42")
            self.assertIn("L2_PROTECT", res_tg_audit or "")

            # Authorized /audit_ack requires 60s nonce confirmation (ac:<nonce>) and clears both monitor & ctx atomically
            res_tg_ack_prompt = await ctrl.handle_command(sup, "1001", "/audit_ack bn_sub_trackc reviewed_ok", user_id="42")
            self.assertIn("确认解除", res_tg_ack_prompt or "")
            self.assertTrue(ctx.audit_draining)
            ac_cb = sent_messages[-1][2]["inline_keyboard"][0][0]["callback_data"]
            self.assertTrue(ac_cb.startswith("ac:"))
            res_tg_ack = await ctrl.handle_callback(sup, "1001", 2, ac_cb, user_id="42")
            self.assertIn("已解除", res_tg_ack or "")
            self.assertFalse(ctx.audit_draining)
            self.assertFalse(mon.draining_active)

            # Next step_account must NOT re-lock!
            await sup.step_account("bn_sub_trackc", now_ms=1_790_095_000_000)
            self.assertFalse(ctx.audit_draining)
            self.assertFalse(mon.draining_active)
            store.close()

        asyncio.run(_run())

    def test_hedge_mode_margin_sampling_and_adapter_proxy(self) -> None:
        async def _run() -> None:
            fake_adapter = MagicMock()
            fake_adapter.fetch_margin_info = AsyncMock(return_value=SimpleNamespace(margin_ratio=Decimal("300.0")))
            backend = AdapterBackend(fake_adapter)
            mi = await backend.fetch_margin_info("SOXL/USDT:USDT")
            self.assertEqual(mi.margin_ratio, Decimal("300.0"))

            # Test supervisor hedge-mode multi-leg liquidation distance filtering (Major-3)
            store = IntentStore(":memory:")
            mon = SelfAuditMonitor("bn_sub_trackc")
            pol = AccountRiskPolicy(
                max_single_risk_quote=Decimal("50000"),
                max_daily_loss_quote=Decimal("50000"),
                max_open_positions=3,
            )
            mock_backend = MagicMock()
            mock_backend.fetch_margin_info = AsyncMock(return_value=SimpleNamespace(margin_ratio=Decimal("400.0")))
            # Leg 1: fully hedged liq=None; Leg 2: liq=0; Leg 3: mark=100, liq=89 -> 11% (triggers L2 <= 12%)
            mock_backend.fetch_positions = AsyncMock(
                return_value=[
                    SimpleNamespace(contracts=Decimal("10"), mark_price=Decimal("100"), liquidation_price=None),
                    SimpleNamespace(contracts=Decimal("-10"), mark_price=Decimal("100"), liquidation_price=Decimal("0")),
                    SimpleNamespace(contracts=Decimal("5"), mark_price=Decimal("100"), liquidation_price=Decimal("89")),
                ]
            )
            runner = ExecutionRunner(
                policy=pol,
                store=store,
                backend=mock_backend,
                account_id="bn_sub_trackc",
                audit_monitor=mon,
            )
            # Pretend 1 active position in store
            runner.store.active_count = MagicMock(return_value=1)  # type: ignore[method-assign]
            ctx = AccountContext(
                account_id="bn_sub_trackc",
                exchange="binance",
                environment="sandbox",
                runner=runner,
                audit_monitor=mon,
                symbols=["SOXL/USDT:USDT"],
            )
            sup = MultiAccountSupervisor(contexts={"bn_sub_trackc": ctx}, store=store)
            await sup._sample_account_margin_audit(ctx, mon, 1_790_000_000_000)
            self.assertTrue(mon.draining_active)
            self.assertAlmostEqual(mon.status_snapshot()["min_liq_distance_pct"], 11.0, places=2)
            store.close()

        asyncio.run(_run())

    def test_atr_signature_precheck_does_not_swallow_internal_typeerror(self) -> None:
        async def _run() -> None:
            pol = AccountRiskPolicy(
                max_single_risk_quote=Decimal("100"),
                max_daily_loss_quote=Decimal("100"),
                max_open_positions=1,
            )
            runner = ExecutionRunner(policy=pol, store=IntentStore(":memory:"), backend=DryRunBackend())

            # 1. Single-arg ATR function -> works cleanly
            atr_1, err_1 = await runner._resolve_symbol_atr(
                "SOXL/USDT:USDT", lambda sym: Decimal("1.25"), {}, strategy_id="v32_rbot_soxl"
            )
            self.assertEqual(atr_1, Decimal("1.25"))
            self.assertIsNone(err_1)

            # 2. Strategy-aware ATR function that raises internal TypeError -> NOT swallowed
            def buggy_atr(sym: str, strategy_id: str | None = None) -> Decimal:
                return None + Decimal("1")  # type: ignore[operator]

            atr_2, err_2 = await runner._resolve_symbol_atr(
                "SOXL/USDT:USDT", buggy_atr, {}, strategy_id="v32_dmrr_soxl"
            )
            self.assertIsNone(atr_2)
            self.assertIsNotNone(err_2)
            self.assertIn("unsupported operand", err_2 or "")
            runner.store.close()

        asyncio.run(_run())

    def test_risk_policy_daily_loss_pct_and_local_configs(self) -> None:
        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("50000"),
            max_daily_loss_quote=Decimal("50000"),
            max_open_positions=3,
            max_single_risk_pct=Decimal("0.12"),
            max_daily_loss_pct=Decimal("0.18"),
        )
        self.assertEqual(pol.effective_daily_loss_quote(Decimal("1000")), Decimal("180.00"))
        self.assertEqual(pol.effective_daily_loss_quote(None), Decimal("50000"))

        # Validate inline policy YAML loader + canonical production YAML & deploy/exbot.service
        with tempfile.TemporaryDirectory() as td_pol:
            pol_file = Path(td_pol) / "policy_live.yaml"
            pol_file.write_text(
                "max_single_risk_quote: 50000.00\n"
                "max_single_risk_pct: 0.15\n"
                "max_daily_loss_quote: 50000.00\n"
                "max_daily_loss_pct: 0.18\n"
                "max_open_positions: 1\n"
                "max_leverage: 2.3\n"
                "allow_live: false\n"
                "kill_switch: false\n",
                encoding="utf-8",
            )
            pol_loaded = _load_policy(str(pol_file))
            self.assertEqual(pol_loaded.max_daily_loss_pct, Decimal("0.18"))
            self.assertEqual(pol_loaded.max_daily_loss_quote, Decimal("50000.00"))

        joint_yaml = yaml.safe_load(
            (REPO_ROOT / "configs/examples/btc_eth_joint_single_account_v45.yaml").read_text(encoding="utf-8")
        )
        joint_acc = joint_yaml["accounts"]["btc_eth_joint_prod"]
        self.assertFalse(joint_acc["policy"]["allow_live"])
        self.assertEqual(joint_acc["audit_profile"]["dd_protect_pct"], 30.0)
        sids = {s["strategy_id"] for s in joint_yaml["strategies"] if s.get("enabled")}
        self.assertEqual(
            sids,
            {
                "BTC_TREND_A",
                "BTC_CRISIS_C",
                "BTC_FLOW_D",
                "ETH_A1_KELT_ASYM",
                "ETH_TRACK_C_CRASH_SHORT",
                "TRACK_D_ETH_OFI_FUND",
            },
        )

        svc_txt = (REPO_ROOT / "deploy/exbot.service").read_text(encoding="utf-8")
        self.assertIn("exbot multi-watch", svc_txt)
        self.assertIn("/opt/trading_auto/state", svc_txt)

    def test_step_account_multi_scanner_l2_immediate_break(self) -> None:
        """Stage-5 P1: If scanner #1 triggers L2 inside scan_and_submit, scanner #2 must be blocked in the same tick."""
        async def _run() -> None:
            store = IntentStore(":memory:")
            mon = SelfAuditMonitor("bn_sub_trackc")
            pol = AccountRiskPolicy(
                max_single_risk_quote=Decimal("50000"),
                max_daily_loss_quote=Decimal("50000"),
                max_open_positions=3,
            )
            runner = ExecutionRunner(
                policy=pol,
                store=store,
                backend=DryRunBackend(),
                account_id="bn_sub_trackc",
                audit_monitor=mon,
            )
            ctx = AccountContext(
                account_id="bn_sub_trackc",
                exchange="binance",
                environment="sandbox",
                runner=runner,
                audit_monitor=mon,
                symbols=["SOXL/USDT:USDT"],
            )
            hs = HealthMetricsServer(port=0, sqlite_check=lambda: True)
            sup = MultiAccountSupervisor(
                contexts={"bn_sub_trackc": ctx},
                store=store,
                audit_monitors={"bn_sub_trackc": mon},
                health_server=hs,
            )

            # Seed initial healthy feed timestamp 31 minutes before tick
            t0 = 1_790_000_000_000
            mon.record_scanner_heartbeat(
                ts_ms=t0,
                strategy_id="v32_rbot_soxl",
                bar_ts_ms=t0 - 3600_000,
                bar_interval_sec=3600.0,
                is_strategy_active=True,
                signal_generated=False,
                feed_ok=True,
            )

            calls = []

            async def _scan1(_runner, *, now_ms=None, **_kw):
                calls.append("scanner_1")
                # Simulate scanner #1 discovering stale feed (>30min) -> triggers L2 on mon
                mon.record_scanner_heartbeat(
                    ts_ms=int(now_ms or (t0 + 1_860_000)),
                    strategy_id="v32_rbot_soxl",
                    bar_ts_ms=None,
                    bar_interval_sec=3600.0,
                    is_strategy_active=True,
                    signal_generated=False,
                    feed_ok=False,
                )

            async def _scan2(_runner, *, now_ms=None, **_kw):
                calls.append("scanner_2")

            s1 = SimpleNamespace(
                config=SimpleNamespace(
                    strategy_id="v32_rbot_soxl",
                    account_id="bn_sub_trackc",
                    environment="sandbox",
                    strategy_name="RBOT",
                    symbol="SOXL/USDT:USDT",
                ),
                enabled=True,
                notify_fn=None,
                scan_and_submit=AsyncMock(side_effect=_scan1),
            )
            s2 = SimpleNamespace(
                config=SimpleNamespace(
                    strategy_id="v32_bbss_soxl",
                    account_id="bn_sub_trackc",
                    environment="sandbox",
                    strategy_name="BBSS",
                    symbol="SOXL/USDT:USDT",
                ),
                enabled=True,
                notify_fn=None,
                scan_and_submit=AsyncMock(side_effect=_scan2),
            )
            sup.register_scanner(s1)  # type: ignore[arg-type]
            sup.register_scanner(s2)  # type: ignore[arg-type]

            await sup.step_account("bn_sub_trackc", now_ms=t0 + 1_860_000)

            self.assertEqual(calls, ["scanner_1"])
            self.assertEqual(s1.scan_and_submit.await_count, 1)
            self.assertEqual(s2.scan_and_submit.await_count, 0)
            self.assertTrue(mon.draining_active)
            self.assertTrue(ctx.audit_draining)
            _, health_payload = await hs.evaluate_health()
            self.assertTrue(health_payload["self_audit"]["bn_sub_trackc"]["draining_active"])
            store.close()

        asyncio.run(_run())

    def test_six_year_soxl_snapshot_baseline_zero_l2_false_positives(self) -> None:
        """Stage-5 P0: Full 6Y Plan A (RBOT+BBSS, continuous_perp=True) 312 real closed trades + daily equity replay = 0 L2."""
        if not SOXL_6Y_SNAPSHOT.is_file():
            self.skipTest("6Y SOXL snapshot not present")

        from datetime import datetime, timezone
        import execution.portfolio_runner as pr_mod
        from execution.portfolio_runner import PortfolioRunner
        from routing.m2_causal_hmm import CausalExpandingHMMRouter
        from routing.types import FundingProfile, WeightMode
        from routing.weight_allocator import WeightAllocator
        from strategies.macro_regime_gate import MacroGateConfig, MacroRegime, MacroRegimeGate
        from strategies.soxl_data import CausalMarketFeed, EvalWindow
        from strategies.twelvedata_replay import load_twelvedata_multiyear

        def _utc_ms(iso_str: str) -> int:
            return int(datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp() * 1000)

        class _PlanAAllocator(WeightAllocator):
            def __init__(self) -> None:
                super().__init__(WeightMode.ACTIVE_EQUAL, max_single_strategy_weight=1.0)

            def allocate(self, active_strategies, decision_ts):
                act = set(active_strategies)
                if "BBSS" in act:
                    return {"RBOT": 0.50 if "RBOT" in act else 0.0, "DMRR": 0.0, "BBSS": 0.50}
                return {"RBOT": 0.50 if "RBOT" in act else 0.0, "DMRR": 0.0, "BBSS": 0.0}

        snap, daily_map = load_twelvedata_multiyear(SOXL_6Y_SNAPSHOT)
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
        lev_ctrl = DynamicLeverageController(soxl_d, config=DynamicLeverageConfig(), initial_peak_equity=10_000.0)

        captured_ledgers = []
        orig_cls = pr_mod.UnifiedMarginLedger

        def _capture_ledger(*args, **kwargs):
            inst = orig_cls(*args, **kwargs)
            captured_ledgers.append(inst)
            return inst

        pr_mod.UnifiedMarginLedger = _capture_ledger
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
                label="PLAN_A_6Y_TEST",
                leverage_controller=lev_ctrl,
            )
        finally:
            pr_mod.UnifiedMarginLedger = orig_cls

        rts = list(captured_ledgers[-1].round_trips)
        daily_eq = list(res.daily_equity_series)
        self.assertEqual(len(rts), 312)
        self.assertGreater(len(daily_eq), 1400)

        soxl_by_date = {b.bar_date: float(b.close) for b in soxl_d}
        sorted_dates = sorted(soxl_by_date.keys())
        mkt_ret_by_date = {}
        rv20_by_date = {}
        for i, d in enumerate(sorted_dates):
            if i >= 1:
                mkt_ret_by_date[d] = (soxl_by_date[d] / soxl_by_date[sorted_dates[i - 1]] - 1.0) * 100.0
            if i >= 20:
                rets = [math.log(soxl_by_date[sorted_dates[j]] / soxl_by_date[sorted_dates[j - 1]]) for j in range(i - 19, i + 1)]
                mean_r = sum(rets) / len(rets)
                var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
                rv20_by_date[d] = math.sqrt(var_r) * math.sqrt(252.0) * 100.0

        eq_by_date = {d: eq for d, eq in daily_eq}
        events_stream = []
        prev_eq = 10_000.0
        hmm.reset()
        for d, eq in daily_eq:
            ts_day = int(datetime(d.year, d.month, d.day, 23, 59, tzinfo=timezone.utc).timestamp() * 1000)
            active = abs(eq - prev_eq) > 1e-6
            prev_eq = eq
            hmm_dec = hmm.evaluate(ts_day)
            reg = str(hmm_dec.regime.value) if hasattr(hmm_dec.regime, "value") else str(hmm_dec.regime)
            events_stream.append((ts_day, 1, "DAILY", (d, eq, active, mkt_ret_by_date.get(d), rv20_by_date.get(d), reg)))

        for idx, rt in enumerate(rts):
            exit_ts = int(getattr(rt, "exit_ts", 0))
            d_exit = datetime.fromtimestamp(exit_ts / 1000.0, tz=timezone.utc).date()
            events_stream.append((exit_ts, 0, "TRADE", (idx, rt, eq_by_date.get(d_exit, 10_000.0))))

        events_stream.sort(key=lambda x: (x[0], x[1]))

        mon = SelfAuditMonitor("soxl_6y_plan_a_replay")
        l2_events = []
        l1_count = 0
        for ts_ev, _, kind, payload in events_stream:
            if kind == "DAILY":
                d, eq, active, mret, rv20, reg = payload
                ev_res = mon.record_daily_snapshot(
                    ts_ms=ts_ev,
                    equity=eq,
                    has_active_exposure=active,
                    market_daily_ret_pct=mret,
                    rv20_ann_pct=rv20,
                    hmm_regime=reg,
                )
            else:
                idx, rt, eq_ref = payload
                ev_res = mon.record_closed_trade(
                    ts_ms=ts_ev,
                    strategy_id=str(rt.strategy_id),
                    realized_pnl=float(rt.net_pnl),
                    account_equity=eq_ref,
                    intent_id=f"plan_a_rt_{idx}",
                )
            for ev in ev_res.emitted_events:
                if ev.level == AuditLevel.L2_PROTECT:
                    l2_events.append(ev)
                elif ev.level == AuditLevel.L1_WARN:
                    l1_count += 1

        self.assertEqual(len(l2_events), 0, f"Unexpected L2 false positives: {l2_events}")
        self.assertFalse(mon.draining_active)
        self.assertEqual(mon.status_snapshot()["ledgers"]["PORTFOLIO"]["total_trades"], 312)
        self.assertLess(l1_count, 120)


if __name__ == "__main__":
    unittest.main()
