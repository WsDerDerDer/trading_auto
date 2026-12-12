# -*- coding: utf-8 -*-
"""Permanent regression & acceptance test suite for Live Observability & Periodic Review.

Strictly implements the 5 test matrices mandated by
``docs/LIVE_OBSERVABILITY_AND_REVIEW_BLUEPRINT.md`` §5.1:

- Suite 1: Schema & Idempotency (7 tables, 11 indexes, schema_meta, dedup & upsert)
- Suite 2: Fault-Injection Zero-Interference (locked/read-only DB never breaks trading or trips CB)
- Suite 3: Decimal Precision & Net PnL Reconciliation (long/short, contract_size!=1, partial TP fee
  allocation, exit SL slippage -> SelfAuditMonitor alert, positive/negative funding)
- Suite 4: Signal Funnel, 7 Prometheus Metrics & System Health Sampling
- Suite 5: Periodic Review Engine & CLI End-to-End (edge cases, 7-day fixture, alerts, CLI flags)

Zero third-party dependencies: uses only Python stdlib ``unittest.TestCase`` and
``unittest.IsolatedAsyncioTestCase`` so it runs identically under ``python3 -m unittest``
and ``pytest``.
"""

from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
from decimal import Decimal
import io
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import urlopen

from exbot.account_context import AccountContext
from exbot.audit_monitor import (
    AuditCategory,
    AuditEvent,
    AuditLevel,
    SelfAuditConfig,
    SelfAuditJournal,
    SelfAuditMonitor,
)
from exbot.cli import EXIT_OK, build_parser, main as cli_main
from exbot.health import HealthMetricsServer, MetricsRegistry
from exbot.intent import TradeDirection, TradeIntent
from exbot.regime_bridge import (
    LiveRegimeRouterBridge,
    ManualRoutingOverride,
    RegimeSnapshot,
    RegimeState,
)
from exbot.review import ReviewConfig, generate_review_report, parse_window_to_ms
from exbot.risk import AccountRiskPolicy
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.state_machine import IntentStatus
from exbot.store import IntentStore
from exbot.strategy_scanner import ScanResult, StrategyScanner, StrategyScannerConfig
from exbot.supervisor import MultiAccountSupervisor
from exbot.telemetry_store import (
    TelemetryStore,
    allocate_entry_fee,
    compute_slippage_bps,
)
from exbacktest.models import Bar
from exexec.models import MarketPrecision, OrderStatus
from routing.portfolio_allocator import (
    PortfolioAllocationSnapshot,
    PortfolioRiskAllocator,
)


# ---------------------------------------------------------------------------
# Shared Helpers & Test Doubles
# ---------------------------------------------------------------------------

EXPECTED_TABLES = {
    "schema_meta",
    "trade_fills",
    "funding_payments",
    "daily_account_snapshots",
    "regime_allocation_history",
    "signal_evaluations",
    "system_health_samples",
    "review_runs",
    "exchange_order_pnl",
    "account_transfers",
}

EXPECTED_INDEXES = {
    "idx_fills_acc_ts",
    "idx_fills_intent",
    "idx_fills_strat_ts",
    "idx_fills_acc_trade_id",
    "idx_funding_acc_ts",
    "idx_funding_sym_ts",
    "idx_daily_snap_acc_date",
    "idx_regime_hist_acc_sym_ts",
    "idx_regime_hist_date",
    "idx_sig_eval_acc_strat_bar",
    "idx_sig_eval_status",
    "idx_sys_health_acc_ts",
    "idx_ex_order_pnl_acc_ts",
    "idx_transfers_acc_ts",
}

EXPECTED_PROMETHEUS_METRICS = (
    "exbot_up",
    "exbot_loop_heartbeat_timestamp_seconds",
    "exbot_active_positions",
    "exbot_api_errors_total",
    "exbot_ws_freshness_seconds",
    "exbot_reconcile_duration_seconds",
    "exbot_order_latency_seconds",
)


def _default_precision(contract_size: Decimal = Decimal("1")) -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
        contract_size=contract_size,
    )


def _default_policy(allow_live: bool = False) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("2000"),
        max_open_positions=5,
        max_leverage=Decimal("5"),
        allow_live=allow_live,
    )


def _make_intent(
    *,
    intent_id: str = "intent-001",
    account_id: str = "acc_main",
    strategy_id: str = "RBOT",
    symbol: str = "BTC/USDT:USDT",
    direction: str = "long",
    entry_price: str = "100.00",
    stop_loss: str = "95.00",
    take_profits: list[dict[str, str]] | None = None,
    dry_run: bool = True,
) -> TradeIntent:
    if take_profits is None:
        if direction == "long":
            take_profits = [
                {"price": "110.00", "ratio": "0.5"},
                {"price": "120.00", "ratio": "0.5"},
            ]
        else:
            take_profits = [
                {"price": "90.00", "ratio": "1.0"},
            ]
    return TradeIntent.from_dict(
        {
            "intent_id": intent_id,
            "account_id": account_id,
            "strategy_id": strategy_id,
            "exchange": "binance",
            "symbol": symbol,
            "market_type": "cross",
            "direction": direction,
            "execution_mode": "bracket",
            "entry_price": entry_price,
            "stop_loss": stop_loss,
            "take_profits": take_profits,
            "risk_budget_quote": "100",
            "max_notional_quote": "5000",
            "leverage": "2",
            "dry_run": dry_run,
        }
    )


class LockedTelemetryStore:
    """Fault-injection double whose every method raises ``sqlite3.OperationalError``."""

    def __init__(self, message: str = "database is locked") -> None:
        self.message = message
        self.calls: list[str] = []

    def _fail(self, name: str) -> None:
        self.calls.append(name)
        raise sqlite3.OperationalError(self.message)

    def record_trade_fill(self, **kwargs: object) -> bool:
        self._fail("record_trade_fill")
        return False

    def record_funding_payment(self, **kwargs: object) -> bool:
        self._fail("record_funding_payment")
        return False

    def record_daily_snapshot(self, **kwargs: object) -> bool:
        self._fail("record_daily_snapshot")
        return False

    def record_regime_allocation(self, *args: object, **kwargs: object) -> bool:
        self._fail("record_regime_allocation")
        return False

    def record_signal_evaluation(self, **kwargs: object) -> bool:
        self._fail("record_signal_evaluation")
        return False

    def record_system_health_sample(self, **kwargs: object) -> bool:
        self._fail("record_system_health_sample")
        return False

    def record_review_run(self, **kwargs: object) -> bool:
        self._fail("record_review_run")
        return False

    def get_intent_entry_fee_summary(
        self,
        account_id: str,
        intent_id: str,
        *,
        dry_run: bool | None = None,
        **kwargs: object,
    ) -> tuple[Decimal, Decimal]:
        self._fail("get_intent_entry_fee_summary")
        return (Decimal("0"), Decimal("0"))

    def sum_daily_costs(
        self, account_id: str, dry_run: bool, day_start_ms: int, day_end_ms: int
    ) -> dict[str, Decimal]:
        self._fail("sum_daily_costs")
        return {}

    def wal_checkpoint(self, mode: str = "PASSIVE") -> bool:
        self._fail("wal_checkpoint")
        return False

    def prune_old_records(self, **kwargs: object) -> dict[str, int]:
        self._fail("prune_old_records")
        return {}


class FeeAwareDryRunBackend(DryRunBackend):
    """DryRunBackend extension supporting deterministic fees, maker/taker, and funding feeds."""

    def __init__(
        self,
        *,
        fill_entries_immediately: bool = True,
        entry_fee_quote: Decimal = Decimal("0"),
        fee_currency: str = "USDT",
        funding_rows: list[dict[str, object]] | None = None,
    ) -> None:
        super().__init__(fill_entries_immediately=fill_entries_immediately)
        self.entry_fee_quote = entry_fee_quote
        self.fee_currency = fee_currency
        self.funding_rows = list(funding_rows or [])
        self.funding_fetch_calls = 0

    async def place_order(self, order):  # type: ignore[override]
        res = await super().place_order(order)
        if res.status == OrderStatus.CLOSED and not order.reduce_only and self.entry_fee_quote > Decimal("0"):
            res.fee_cost = self.entry_fee_quote
            res.fee_currency = self.fee_currency
        return res

    async def fetch_funding_payments(
        self, symbol: str | None = None, since_ms: int | None = None
    ) -> list[dict[str, object]]:
        self.funding_fetch_calls += 1
        return list(self.funding_rows)


class FakeWsBridge:
    """Minimal WS freshness stub matching MultiAccountSupervisor._extract_ws_ages_sec."""

    def __init__(self, age_sec: float = 1.5, reconnects: int = 0) -> None:
        self._age_sec = age_sec
        self._reconnects = reconnects

    def status(self, ts_ms: int | None = None) -> dict[str, object]:
        now = int(ts_ms) if ts_ms is not None else 1_760_000_000_000
        return {
            "last_order_ts_ms": now - int(self._age_sec * 1000),
            "reconnects": self._reconnects,
        }


class FakePublicWsPool:
    def __init__(self, ages_by_exchange_symbol: dict[str, float]) -> None:
        self._ages = dict(ages_by_exchange_symbol)

    def status(self, ts_ms: int | None = None) -> dict[str, object]:
        return {
            "ticker_age_ms": {k: int(v * 1000) for k, v in self._ages.items()},
        }


# ===========================================================================
# Suite 1 — Schema & Idempotency Tests
# ===========================================================================


class TestTelemetrySchemaAndIdempotency(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "telemetry.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_schema_init_reinit_tables_indexes_and_wal(self) -> None:
        """Verify first init, idempotent re-init, schema_meta=1, 7 tables, 11 indexes, WAL."""
        store1 = TelemetryStore(self.db_path)
        self.addCleanup(store1.close)

        # Re-initializing on the same file must be completely idempotent
        store2 = TelemetryStore(self.db_path)
        self.addCleanup(store2.close)

        conn = sqlite3.connect(str(self.db_path))
        self.addCleanup(conn.close)

        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        self.assertEqual(str(journal_mode).lower(), "wal")

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        self.assertEqual(tables, EXPECTED_TABLES)

        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_autoindex_%'"
            ).fetchall()
        }
        self.assertEqual(indexes, EXPECTED_INDEXES)

        ver_row = conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
        self.assertIsNotNone(ver_row)
        self.assertEqual(ver_row[0], "1")

        self.assertTrue(store1.wal_checkpoint("PASSIVE"))
        pruned = store1.prune_old_records(health_days=90, signal_days=180)
        self.assertEqual(pruned["system_health_samples"], 0)
        self.assertEqual(pruned["signal_evaluations"], 0)

    def test_idempotent_dedup_trade_fills_funding_and_signals(self) -> None:
        """Duplicate writes on UNIQUE keys must succeed without error and produce zero duplicate rows."""
        with TelemetryStore(self.db_path) as store:
            ts = 1_760_000_000_000

            # 1. trade_fills UNIQUE(account_id, order_id, fill_role)
            for _ in range(3):
                ok = store.record_trade_fill(
                    ts_ms=ts,
                    account_id="acc1",
                    dry_run=False,
                    exchange="binance",
                    symbol="BTC/USDT:USDT",
                    strategy_id="RBOT",
                    intent_id="i-1",
                    order_id="ord-1",
                    fill_role="ENTRY",
                    side="buy",
                    direction="long",
                    qty=Decimal("1.5"),
                    fill_price=Decimal("50000.25"),
                    ref_price=Decimal("50000.00"),
                    fee_cost=Decimal("1.25"),
                    fee_currency="USDT",
                    fee_quote=Decimal("1.25"),
                )
                self.assertTrue(ok)
            # Different fill_role on same order_id is distinct
            self.assertTrue(
                store.record_trade_fill(
                    ts_ms=ts + 1000,
                    account_id="acc1",
                    dry_run=False,
                    exchange="binance",
                    symbol="BTC/USDT:USDT",
                    strategy_id="RBOT",
                    intent_id="i-1",
                    order_id="ord-1",
                    fill_role="TP",
                    side="sell",
                    direction="long",
                    qty=Decimal("1.5"),
                    fill_price=Decimal("51000.00"),
                )
            )
            fills = store.query_trade_fills(account_id="acc1", dry_run=False)
            self.assertEqual(len(fills), 2)

            # 2. funding_payments UNIQUE(account_id, exchange, exchange_bill_id)
            for _ in range(3):
                ok = store.record_funding_payment(
                    ts_ms=ts,
                    account_id="acc1",
                    dry_run=False,
                    exchange="binance",
                    symbol="BTC/USDT:USDT",
                    exchange_bill_id="bill-888",
                    funding_rate=Decimal("0.0001"),
                    payment_quote=Decimal("-3.45"),
                    source="exchange_bill",
                )
                self.assertTrue(ok)
            fundings = store.query_funding_payments(account_id="acc1", dry_run=False)
            self.assertEqual(len(fundings), 1)
            self.assertEqual(fundings[0]["payment_quote"], "-3.45")

            # 3. signal_evaluations UNIQUE(account_id, dry_run, strategy_id, symbol, bar_ts_ms)
            for _ in range(3):
                ok = store.record_signal_evaluation(
                    ts_ms=ts,
                    bar_ts_ms=ts - 60_000,
                    account_id="acc1",
                    dry_run=False,
                    exchange="binance",
                    symbol="BTC/USDT:USDT",
                    strategy_id="RBOT",
                    strategy_name="Regime_Breakout_OI_Trend",
                    exec_timeframe="15m",
                    close_price=Decimal("50000"),
                    status="no_signal",
                    features={"rsi": 52.1},
                )
                self.assertTrue(ok)
            # Same bar_ts_ms in sandbox (dry_run=True) must be stored independently
            self.assertTrue(
                store.record_signal_evaluation(
                    ts_ms=ts,
                    bar_ts_ms=ts - 60_000,
                    account_id="acc1",
                    dry_run=True,
                    exchange="binance",
                    symbol="BTC/USDT:USDT",
                    strategy_id="RBOT",
                    strategy_name="Regime_Breakout_OI_Trend",
                    exec_timeframe="15m",
                    close_price=Decimal("50000"),
                    status="no_signal",
                )
            )
            self.assertEqual(len(store.query_signal_evaluations(account_id="acc1", dry_run=False)), 1)
            self.assertEqual(len(store.query_signal_evaluations(account_id="acc1", dry_run=True)), 1)

    def test_daily_snapshot_upsert_and_scope_isolation(self) -> None:
        """Verify daily_account_snapshots PRIMARY KEY upsert and (account_id, dry_run) isolation."""
        with TelemetryStore(self.db_path) as store:
            base_ts = 1_760_000_000_000
            # Initial write for 2026-10-01
            self.assertTrue(
                store.record_daily_snapshot(
                    utc_date="2026-10-01",
                    account_id="acc1",
                    dry_run=False,
                    ts_ms=base_ts,
                    exchange="binance",
                    equity_quote=Decimal("10000.00"),
                    peak_equity_quote=Decimal("10000.00"),
                    drawdown_pct=0.0,
                )
            )
            # Upsert same day with updated equity and drawdown
            self.assertTrue(
                store.record_daily_snapshot(
                    utc_date="2026-10-01",
                    account_id="acc1",
                    dry_run=False,
                    ts_ms=base_ts + 3_600_000,
                    exchange="binance",
                    equity_quote=Decimal("9850.50"),
                    peak_equity_quote=Decimal("10000.00"),
                    drawdown_pct=1.495,
                    audit_level="L1_WARN",
                )
            )
            # Two more days + sandbox row on day 1
            self.assertTrue(
                store.record_daily_snapshot(
                    utc_date="2026-10-02",
                    account_id="acc1",
                    dry_run=False,
                    ts_ms=base_ts + 86_400_000,
                    exchange="binance",
                    equity_quote=Decimal("10120.00"),
                    peak_equity_quote=Decimal("10120.00"),
                )
            )
            self.assertTrue(
                store.record_daily_snapshot(
                    utc_date="2026-10-03",
                    account_id="acc1",
                    dry_run=False,
                    ts_ms=base_ts + 2 * 86_400_000,
                    exchange="binance",
                    equity_quote=Decimal("10250.25"),
                    peak_equity_quote=Decimal("10250.25"),
                )
            )
            self.assertTrue(
                store.record_daily_snapshot(
                    utc_date="2026-10-01",
                    account_id="acc1",
                    dry_run=True,
                    ts_ms=base_ts,
                    exchange="binance",
                    equity_quote=Decimal("500.00"),
                    peak_equity_quote=Decimal("500.00"),
                )
            )

            live_snaps = store.query_daily_snapshots(account_id="acc1", dry_run=False)
            sandbox_snaps = store.query_daily_snapshots(account_id="acc1", dry_run=True)
            self.assertEqual(len(live_snaps), 3)
            self.assertEqual(live_snaps[0]["equity_quote"], "9850.50")
            self.assertEqual(live_snaps[0]["audit_level"], "L1_WARN")
            self.assertEqual(len(sandbox_snaps), 1)
            self.assertEqual(sandbox_snaps[0]["equity_quote"], "500.00")


# ===========================================================================
# Suite 2 — Fault-Injection Zero-Interference Tests (Critical Gate)
# ===========================================================================


class TestFaultInjectionZeroInterference(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        # Restore permissions so TemporaryDirectory cleanup never fails
        for root, dirs, files in os.walk(self.tmp_dir, topdown=False):
            for name in files:
                try:
                    os.chmod(Path(root) / name, stat.S_IRUSR | stat.S_IWUSR)
                except OSError:
                    pass
            for name in dirs:
                try:
                    os.chmod(Path(root) / name, stat.S_IRWXU)
                except OSError:
                    pass
        try:
            os.chmod(self.tmp_dir, stat.S_IRWXU)
        except OSError:
            pass
        self._tmp.cleanup()

    def test_readonly_file_db_isolation(self) -> None:
        """Read-only SQLite telemetry DB must return False and never raise on any write/maintenance."""
        ro_dir = self.tmp_dir / "ro_state"
        ro_dir.mkdir(parents=True, exist_ok=True)
        ro_db = ro_dir / "telemetry.db"

        # Pre-create schema, switch off WAL to single-file DB, then lock down permissions
        store = TelemetryStore(ro_db)
        store.close()
        conn = sqlite3.connect(str(ro_db))
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.close()

        os.chmod(ro_db, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)

        ro_store = TelemetryStore(ro_db)
        self.addCleanup(ro_store.close)
        ts = 1_760_000_000_000

        # If running as non-root, writes fail cleanly with False; in all cases must never raise
        results = [
            ro_store.record_trade_fill(
                ts_ms=ts,
                account_id="acc1",
                dry_run=True,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                intent_id="i-ro",
                order_id="o-ro",
                fill_role="ENTRY",
                side="buy",
                direction="long",
                qty=Decimal("1"),
                fill_price=Decimal("100"),
            ),
            ro_store.record_funding_payment(
                ts_ms=ts,
                account_id="acc1",
                dry_run=True,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                exchange_bill_id="b-ro",
                payment_quote=Decimal("-1"),
            ),
            ro_store.record_daily_snapshot(
                utc_date="2026-10-01",
                account_id="acc1",
                dry_run=True,
                ts_ms=ts,
                exchange="binance",
                equity_quote=Decimal("1000"),
                peak_equity_quote=Decimal("1000"),
            ),
            ro_store.record_regime_allocation(
                ts_ms=ts,
                account_id="acc1",
                dry_run=True,
                symbol="BTC/USDT:USDT",
                source="regime_bridge",
                regime="NORMAL",
            ),
            ro_store.record_signal_evaluation(
                ts_ms=ts,
                bar_ts_ms=ts,
                account_id="acc1",
                dry_run=True,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                strategy_name="Regime_Breakout_OI_Trend",
                exec_timeframe="15m",
                close_price=Decimal("100"),
                status="no_signal",
            ),
            ro_store.record_system_health_sample(
                ts_ms=ts,
                account_id="acc1",
                loop_duration_ms=12.5,
            ),
            ro_store.record_review_run(
                window_start_ts_ms=ts - 86_400_000,
                window_end_ts_ms=ts,
                account_scope="all",
                dry_run=True,
                kpi_summary={},
            ),
        ]
        # Windows: chmod 444 does not stop writes, so read-only semantics are untestable there.
        if os.name != "nt" and os.geteuid() != 0:
            self.assertTrue(all(r is False for r in results), f"Expected all False on RO DB, got {results}")

    async def test_runner_submit_and_reconcile_survive_locked_telemetry_store(self) -> None:
        """Locked TelemetryStore must never break submit_intent/reconcile_intent or trip circuit breaker."""
        state_store = IntentStore(self.tmp_dir / "state.sqlite")
        self.addCleanup(state_store.close)
        locked_ts = LockedTelemetryStore("database is locked")
        backend = DryRunBackend(fill_entries_immediately=True)
        runner = ExecutionRunner(
            policy=_default_policy(),
            store=state_store,
            backend=backend,
            config=RunnerConfig(confirm_live=False, api_error_pause_threshold=2),
            account_id="acc_fault",
            telemetry_store=locked_ts,
        )

        intent = _make_intent(intent_id="fault-intent-1", account_id="acc_fault")
        now_ms = 1_760_000_000_000
        rec = await runner.submit_intent(
            intent,
            precision=_default_precision(),
            reference_price=Decimal("100.00"),
            ts_ms=now_ms,
        )
        self.assertEqual(rec.status, IntentStatus.ACTIVE)
        self.assertEqual(runner._consecutive_api_errors, 0)
        self.assertFalse(runner.paused)

        # Simulate SL hit & reconcile
        sl_order = backend.orders[rec.stop_order_id]
        sl_order.status = OrderStatus.CLOSED
        sl_order.filled = Decimal(str(rec.filled_qty))
        sl_order.remaining = Decimal("0")
        sl_order.avg_price = Decimal("95.00")

        rec2 = await runner.reconcile_intent(
            rec.intent_id,
            precision=_default_precision(),
            ts_ms=now_ms + 60_000,
        )
        self.assertEqual(rec2.status, IntentStatus.CLOSED)
        self.assertEqual(runner._consecutive_api_errors, 0)
        self.assertFalse(runner.paused)
        self.assertIn("record_trade_fill", locked_ts.calls)

    async def test_strategy_scanner_and_supervisor_survive_locked_telemetry_store(self) -> None:
        """Locked TelemetryStore must never break StrategyScanner or MultiAccountSupervisor.step_account."""
        locked_ts = LockedTelemetryStore("database is locked")
        state_store = IntentStore(self.tmp_dir / "sup_state.sqlite")
        self.addCleanup(state_store.close)

        # 1. StrategyScanner with locked telemetry_store
        cfg = StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            symbol="BTC/USDT:USDT",
            exchange="binance",
            account_id="acc_sup",
            live=False,
        )
        scanner = StrategyScanner(cfg, telemetry_store=locked_ts)
        bar = Bar(
            ts=1_760_000_000_000,
            open=Decimal("100.0"),
            high=Decimal("101.0"),
            low=Decimal("99.0"),
            close=Decimal("100.5"),
            volume=Decimal("1000.0"),
        )
        res = scanner._finalize_scan_result(
            ScanResult(
                strategy_name="Regime_Breakout_OI_Trend",
                symbol="BTC/USDT:USDT",
                exec_timeframe="15m",
                bar_ts=bar.ts,
                status="no_signal",
                detail="neutral",
            ),
            now_ms=bar.ts + 1000,
            latest_bar=bar,
        )
        self.assertEqual(res.status, "no_signal")
        self.assertIn("record_signal_evaluation", locked_ts.calls)

        # 2. MultiAccountSupervisor with locked telemetry_store
        backend = FeeAwareDryRunBackend(
            funding_rows=[
                {
                    "exchange_bill_id": "bill-lock-1",
                    "symbol": "BTC/USDT:USDT",
                    "payment_quote": "-0.50",
                    "ts_ms": 1_760_000_000_000,
                }
            ]
        )
        runner = ExecutionRunner(
            policy=_default_policy(),
            store=state_store,
            backend=backend,
            account_id="acc_sup",
            telemetry_store=locked_ts,
        )
        ctx = AccountContext(
            account_id="acc_sup",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            symbols=["BTC/USDT:USDT"],
            price_fn=lambda sym: Decimal("100.00"),
            precision_by_symbol={"BTC/USDT:USDT": _default_precision()},
        )
        supervisor = MultiAccountSupervisor(
            contexts={"acc_sup": ctx},
            store=state_store,
            telemetry_store=locked_ts,
        )
        summary = await supervisor.step_account("acc_sup", now_ms=1_760_000_000_000)
        self.assertEqual(len(summary.errors), 0)
        self.assertFalse(ctx.paused)
        self.assertFalse(ctx.api_error_breaker.tripped)
        self.assertEqual(ctx.api_error_breaker.consecutive_errors, 0)

        # Trigger periodic health sampling too — must also stay isolated
        supervisor._sample_system_health(1_760_000_060_000, loop_duration_ms=25.0)
        self.assertIn("record_funding_payment", locked_ts.calls)
        self.assertIn("record_system_health_sample", locked_ts.calls)

    def test_regime_bridge_and_portfolio_allocator_survive_failing_callback(self) -> None:
        """Failing on_snapshot_recorded callback must not break RegimeBridge or PortfolioRiskAllocator."""
        callback_hits: list[str] = []

        def _exploding_cb(payload: dict[str, object]) -> None:
            callback_hits.append(str(payload.get("source", "")))
            raise sqlite3.OperationalError("database is locked")

        # 1. LiveRegimeRouterBridge
        bridge = LiveRegimeRouterBridge(
            snapshot_path=self.tmp_dir / "regime_snap.json",
            auto_load=False,
            account_id="acc_rb",
            symbol="BTC/USDT:USDT",
            on_snapshot_recorded=_exploding_cb,
        )
        snap = RegimeSnapshot(
            utc_date="2026-10-01",
            as_of_ts=1_760_000_000_000,
            regime=RegimeState.NORMAL,
            alpha_probs={"NORMAL": 0.85, "HIGH_VOL": 0.15},
            active_strategies=("RBOT", "BBSS"),
            weights={"RBOT": 0.6, "BBSS": 0.4},
            manual_override=ManualRoutingOverride.AUTO,
            reason="unit_test",
            min_diag_A=0.92,
            regime_switched=True,
            prev_regime="HIGH_VOL",
            account_id="acc_rb",
            symbol="BTC/USDT:USDT",
        )
        bridge._emit_history_callback(snap, source="regime_bridge")

        # 2. PortfolioRiskAllocator
        allocator = PortfolioRiskAllocator(
            auto_load=False,
            on_snapshot_recorded=_exploding_cb,
        )
        alloc_snap = PortfolioAllocationSnapshot(
            as_of_ts_ms=1_760_000_000_000,
            utc_date="2026-10-01",
            w_btc=0.55,
            w_eth=0.45,
            overlay_mult=0.9,
            vol_mult=0.95,
            corr_mult=0.95,
            weights={"BTC": 0.55, "ETH": 0.45},
            rv_20d=0.42,
            rho_60d=0.65,
            source="portfolio_allocator",
            reason="unit_test",
        )
        allocator._emit_history_callback(alloc_snap)

        self.assertEqual(len(callback_hits), 2)


# ===========================================================================
# Suite 3 — Decimal Precision & Net PnL Reconciliation Tests
# ===========================================================================


class TestPrecisionAndNetPnlReconciliation(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_decimal_slippage_fee_allocation_and_funding_precision(self) -> None:
        """Verify exact Decimal math for slippage, proportional entry fee allocation, and funding."""
        # Buy adverse (+10 bps) vs buy price improvement (-5 bps)
        self.assertAlmostEqual(
            compute_slippage_bps("buy", Decimal("100.00"), Decimal("100.10")) or 0.0,
            10.0,
            places=9,
        )
        self.assertAlmostEqual(
            compute_slippage_bps("buy", Decimal("100.00"), Decimal("99.95")) or 0.0,
            -5.0,
            places=9,
        )
        # Sell adverse (+20 bps) vs sell price improvement (-10 bps)
        self.assertAlmostEqual(
            compute_slippage_bps("sell", Decimal("100.00"), Decimal("99.80")) or 0.0,
            20.0,
            places=9,
        )
        self.assertAlmostEqual(
            compute_slippage_bps("sell", Decimal("100.00"), Decimal("100.10")) or 0.0,
            -10.0,
            places=9,
        )

        # Proportional entry fee allocation must sum exactly to total_entry_fee without float drift
        total_entry_fee = Decimal("0.30")
        alloc_1 = allocate_entry_fee(total_entry_fee, Decimal("0.3"), Decimal("1.0"))
        alloc_2 = allocate_entry_fee(total_entry_fee, Decimal("0.7"), Decimal("1.0"))
        self.assertEqual(alloc_1, Decimal("0.09"))
        self.assertEqual(alloc_2, Decimal("0.21"))
        self.assertEqual(alloc_1 + alloc_2, total_entry_fee)

        # Daily cost aggregation with positive & negative funding
        with TelemetryStore(self.tmp_dir / "prec.db") as store:
            day_start = 1_760_000_000_000
            store.record_trade_fill(
                ts_ms=day_start + 1000,
                account_id="acc1",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                intent_id="i1",
                order_id="o1",
                fill_role="ENTRY",
                side="buy",
                direction="long",
                qty=Decimal("1"),
                fill_price=Decimal("100"),
                fee_quote=Decimal("0.10"),
            )
            store.record_trade_fill(
                ts_ms=day_start + 2000,
                account_id="acc1",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                intent_id="i1",
                order_id="o2",
                fill_role="TP",
                side="sell",
                direction="long",
                qty=Decimal("1"),
                fill_price=Decimal("105"),
                fee_quote=Decimal("0.20"),
                realized_pnl_gross=Decimal("5.00"),
                realized_pnl_net=Decimal("4.70"),
            )
            # Negative funding (paid) + positive funding (received)
            store.record_funding_payment(
                ts_ms=day_start + 3000,
                account_id="acc1",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                exchange_bill_id="f-neg",
                payment_quote=Decimal("-0.35"),
            )
            store.record_funding_payment(
                ts_ms=day_start + 4000,
                account_id="acc1",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                exchange_bill_id="f-pos",
                payment_quote=Decimal("0.15"),
            )
            costs = store.sum_daily_costs("acc1", False, day_start, day_start + 86_400_000)
            self.assertEqual(costs["realized_gross"], Decimal("5.00"))
            self.assertEqual(costs["fee_quote"], Decimal("0.30"))
            self.assertEqual(costs["funding_quote"], Decimal("-0.20"))
            # 5.00 - 0.30 + (-0.20) = 4.50 exact Decimal
            self.assertEqual(costs["realized_net"], Decimal("4.50"))

    async def test_runner_long_short_contract_size_partial_tp_net_pnl(self) -> None:
        """Verify long/short + contract_size=0.01 + partial TP proportional entry fee allocation."""
        tstore = TelemetryStore(self.tmp_dir / "pnl_telemetry.db")
        self.addCleanup(tstore.close)
        state_store = IntentStore(self.tmp_dir / "pnl_state.sqlite")
        self.addCleanup(state_store.close)

        backend = FeeAwareDryRunBackend(
            fill_entries_immediately=True,
            entry_fee_quote=Decimal("0.30"),
        )
        runner = ExecutionRunner(
            policy=_default_policy(),
            store=state_store,
            backend=backend,
            account_id="acc_pnl",
            telemetry_store=tstore,
        )

        # --- Case A: LONG with contract_size = 0.01 and 2 partial TPs (40% / 60%) ---
        long_intent = _make_intent(
            intent_id="long-cs-001",
            account_id="acc_pnl",
            symbol="ETH/USDT:USDT",
            direction="long",
            entry_price="30.00",
            stop_loss="27.00",
            take_profits=[
                {"price": "33.00", "ratio": "0.4"},
                {"price": "36.00", "ratio": "0.6"},
            ],
        )
        cs = Decimal("0.01")
        now_ms = 1_760_000_000_000
        rec = await runner.submit_intent(
            long_intent,
            precision=_default_precision(contract_size=cs),
            reference_price=Decimal("30.00"),
            ts_ms=now_ms,
        )
        self.assertEqual(rec.status, IntentStatus.ACTIVE)
        total_qty = Decimal(str(rec.filled_qty))
        self.assertGreater(total_qty, Decimal("0"))

        # Check ENTRY fill stored with exact fee and contract_size
        entry_fills = tstore.query_trade_fills(intent_id="long-cs-001", fill_role="ENTRY")
        self.assertEqual(len(entry_fills), 1)
        self.assertEqual(Decimal(entry_fills[0]["fee_quote"]), Decimal("0.30"))
        self.assertEqual(Decimal(entry_fills[0]["contract_size"]), cs)

        # Simulate TP1 (40%) and TP2 (60%) fills with explicit exit fees
        tp1_id, tp2_id = rec.tp_order_ids[0], rec.tp_order_ids[1]
        tp1_ord = backend.orders[tp1_id]
        tp1_qty = tp1_ord.amount
        tp1_ord.status = OrderStatus.CLOSED
        tp1_ord.filled = tp1_qty
        tp1_ord.remaining = Decimal("0")
        tp1_ord.avg_price = Decimal("33.00")
        tp1_ord.fee_cost = Decimal("0.12")
        tp1_ord.fee_currency = "USDT"

        await runner.reconcile_intent(rec.intent_id, precision=_default_precision(contract_size=cs), ts_ms=now_ms + 10_000)

        tp2_ord = backend.orders[tp2_id]
        tp2_qty = tp2_ord.amount
        tp2_ord.status = OrderStatus.CLOSED
        tp2_ord.filled = tp2_qty
        tp2_ord.remaining = Decimal("0")
        tp2_ord.avg_price = Decimal("36.00")
        tp2_ord.fee_cost = Decimal("0.18")
        tp2_ord.fee_currency = "USDT"

        rec_closed = await runner.reconcile_intent(
            rec.intent_id, precision=_default_precision(contract_size=cs), ts_ms=now_ms + 20_000
        )
        self.assertEqual(rec_closed.status, IntentStatus.CLOSED)

        tp_fills = tstore.query_trade_fills(intent_id="long-cs-001", fill_role="TP")
        self.assertEqual(len(tp_fills), 2)

        by_oid = {f["order_id"]: f for f in tp_fills}
        tp1_row, tp2_row = by_oid[tp1_id], by_oid[tp2_id]

        exp_tp1_gross = (Decimal("33.00") - Decimal("30.00")) * tp1_qty * cs
        exp_tp1_alloc = (Decimal("0.30") * tp1_qty) / total_qty
        exp_tp1_net = exp_tp1_gross - Decimal("0.12") - exp_tp1_alloc
        self.assertEqual(Decimal(tp1_row["realized_pnl_gross"]), exp_tp1_gross)
        self.assertEqual(Decimal(tp1_row["realized_pnl_net"]), exp_tp1_net)

        exp_tp2_gross = (Decimal("36.00") - Decimal("30.00")) * tp2_qty * cs
        exp_tp2_alloc = (Decimal("0.30") * tp2_qty) / total_qty
        exp_tp2_net = exp_tp2_gross - Decimal("0.18") - exp_tp2_alloc
        self.assertEqual(Decimal(tp2_row["realized_pnl_gross"]), exp_tp2_gross)
        self.assertEqual(Decimal(tp2_row["realized_pnl_net"]), exp_tp2_net)

        # Sum of allocated entry fees across both partial TPs equals total entry fee (when tp1+tp2==total)
        if tp1_qty + tp2_qty == total_qty:
            alloc_sum = Decimal(json.loads(tp1_row["extra_json"])["allocated_entry_fee_quote"]) + Decimal(
                json.loads(tp2_row["extra_json"])["allocated_entry_fee_quote"]
            )
            self.assertEqual(alloc_sum, Decimal("0.30"))

        # --- Case B: SHORT with contract_size = 0.01 ---
        backend.entry_fee_quote = Decimal("0.25")
        short_intent = _make_intent(
            intent_id="short-cs-001",
            account_id="acc_pnl",
            symbol="SOL/USDT:USDT",
            direction="short",
            entry_price="50.00",
            stop_loss="55.00",
            take_profits=[{"price": "45.00", "ratio": "1.0"}],
        )
        srec = await runner.submit_intent(
            short_intent,
            precision=_default_precision(contract_size=cs),
            reference_price=Decimal("50.00"),
            ts_ms=now_ms + 30_000,
        )
        stp_id = srec.tp_order_ids[0]
        stp_ord = backend.orders[stp_id]
        stp_ord.status = OrderStatus.CLOSED
        stp_ord.filled = Decimal(str(srec.filled_qty))
        stp_ord.remaining = Decimal("0")
        stp_ord.avg_price = Decimal("45.00")
        stp_ord.fee_cost = Decimal("0.20")
        stp_ord.fee_currency = "USDT"

        srec_closed = await runner.reconcile_intent(
            srec.intent_id, precision=_default_precision(contract_size=cs), ts_ms=now_ms + 40_000
        )
        self.assertEqual(srec_closed.status, IntentStatus.CLOSED)

        short_tp_fills = tstore.query_trade_fills(intent_id="short-cs-001", fill_role="TP")
        self.assertEqual(len(short_tp_fills), 1)
        exp_short_gross = (Decimal("50.00") - Decimal("45.00")) * Decimal(str(srec.filled_qty)) * cs
        exp_short_net = exp_short_gross - Decimal("0.20") - Decimal("0.25")
        self.assertEqual(Decimal(short_tp_fills[0]["realized_pnl_gross"]), exp_short_gross)
        self.assertEqual(Decimal(short_tp_fills[0]["realized_pnl_net"]), exp_short_net)

    async def test_exit_sl_slippage_triggers_self_audit_alert(self) -> None:
        """Large stop-loss exit slippage must persist to trade_fills and trigger SelfAuditMonitor L1_WARN."""
        tstore = TelemetryStore(self.tmp_dir / "sl_telemetry.db")
        self.addCleanup(tstore.close)
        state_store = IntentStore(self.tmp_dir / "sl_state.sqlite")
        self.addCleanup(state_store.close)
        audit_journal = SelfAuditJournal(sqlite_path=self.tmp_dir / "sl_audit.db")
        self.addCleanup(audit_journal.close)

        audit_monitor = SelfAuditMonitor(
            "acc_sl",
            config=SelfAuditConfig(slippage_single_warn_bp=25.0),
            journal=audit_journal,
        )
        backend = FeeAwareDryRunBackend(fill_entries_immediately=True)
        runner = ExecutionRunner(
            policy=_default_policy(),
            store=state_store,
            backend=backend,
            account_id="acc_sl",
            audit_monitor=audit_monitor,
            telemetry_store=tstore,
        )

        intent = _make_intent(
            intent_id="sl-slip-001",
            account_id="acc_sl",
            entry_price="100.00",
            stop_loss="95.00",
        )
        now_ms = 1_760_000_000_000
        rec = await runner.submit_intent(
            intent,
            precision=_default_precision(),
            reference_price=Decimal("100.00"),
            ts_ms=now_ms,
        )
        chase_len_before = len(audit_monitor._chase_outcomes)

        # Simulate severe SL slippage: trigger ref 95.00 -> filled at 94.00 (~105.26 bps adverse sell)
        sl_ord = backend.orders[rec.stop_order_id]
        sl_ord.status = OrderStatus.CLOSED
        sl_ord.filled = Decimal(str(rec.filled_qty))
        sl_ord.remaining = Decimal("0")
        sl_ord.avg_price = Decimal("94.00")

        rec2 = await runner.reconcile_intent(
            rec.intent_id, precision=_default_precision(), ts_ms=now_ms + 10_000
        )
        self.assertEqual(rec2.status, IntentStatus.CLOSED)

        # 1. Verified in telemetry.db
        sl_fills = tstore.query_trade_fills(intent_id="sl-slip-001", fill_role="SL")
        self.assertEqual(len(sl_fills), 1)
        expected_bps = float(((Decimal("95.00") - Decimal("94.00")) / Decimal("95.00")) * Decimal("10000"))
        self.assertAlmostEqual(sl_fills[0]["slippage_bps"], expected_bps, places=3)

        # 2. Verified SelfAuditMonitor emitted EXEC_EXIT_SLIPPAGE_SPIKE L1_WARN without polluting _chase_outcomes
        self.assertEqual(len(audit_monitor._chase_outcomes), chase_len_before)
        conn = sqlite3.connect(str(self.tmp_dir / "sl_audit.db"))
        self.addCleanup(conn.close)
        rows = conn.execute(
            "SELECT level, rule_id, summary FROM self_audit_events WHERE rule_id = 'EXEC_EXIT_SLIPPAGE_SPIKE'"
        ).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "L1_WARN")
        self.assertIn("SL", rows[0][2])


# ===========================================================================
# Suite 4 — Signal Funnel, 7 Prometheus Metrics & Health Sampling Tests
# ===========================================================================


class TestSignalFunnelMetricsAndHealthSampling(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_strategy_scanner_signal_funnel_dedup_and_4kb_truncation(self) -> None:
        """Verify no_signal/invalid_geometry/submitted persist, already_evaluated skipped, >4KB truncated."""
        with TelemetryStore(self.tmp_dir / "funnel.db") as tstore:
            cfg = StrategyScannerConfig(
                strategy_name="Regime_Breakout_OI_Trend",
                strategy_id="RBOT",
                symbol="BTC/USDT:USDT",
                exchange="binance",
                account_id="acc_fun",
                live=False,
            )
            scanner = StrategyScanner(cfg, telemetry_store=tstore)
            base_ts = 1_760_000_000_000

            # 1. no_signal
            b1 = Bar(ts=base_ts, open=Decimal("100"), high=Decimal("101"), low=Decimal("99"), close=Decimal("100.2"), volume=Decimal("500"))
            scanner._finalize_scan_result(
                ScanResult(status="no_signal", strategy_name="Regime_Breakout_OI_Trend", symbol="BTC/USDT:USDT", exec_timeframe="15m", bar_ts=b1.ts),
                now_ms=base_ts + 500,
                latest_bar=b1,
            )

            # 2. already_evaluated on same bar_ts must NOT write
            scanner._finalize_scan_result(
                ScanResult(status="already_evaluated", strategy_name="Regime_Breakout_OI_Trend", symbol="BTC/USDT:USDT", exec_timeframe="15m", bar_ts=b1.ts),
                now_ms=base_ts + 1000,
                latest_bar=b1,
            )

            # 3. invalid_geometry on bar 2
            b2 = Bar(ts=base_ts + 900_000, open=Decimal("100"), high=Decimal("102"), low=Decimal("98"), close=Decimal("101.0"), volume=Decimal("600"))
            scanner._finalize_scan_result(
                ScanResult(
                    status="invalid_geometry",
                    strategy_name="Regime_Breakout_OI_Trend",
                    symbol="BTC/USDT:USDT",
                    exec_timeframe="15m",
                    bar_ts=b2.ts,
                    direction="long",
                    detail="sl_above_entry",
                ),
                now_ms=b2.ts + 500,
                latest_bar=b2,
            )

            # 4. submitted on bar 3 with oversized (>4KB) snapshot features
            b3 = Bar(ts=base_ts + 1_800_000, open=Decimal("101"), high=Decimal("104"), low=Decimal("100"), close=Decimal("103.5"), volume=Decimal("900"))
            scanner._last_signal_snapshot = {
                "bar_ts": b3.ts,
                "close": 103.5,
                "blocked_session": False,
                "metrics": {f"feat_{i}": "x" * 120 for i in range(60)},  # > 7 KB
            }
            scanner._finalize_scan_result(
                ScanResult(
                    status="submitted",
                    strategy_name="Regime_Breakout_OI_Trend",
                    symbol="BTC/USDT:USDT",
                    exec_timeframe="15m",
                    bar_ts=b3.ts,
                    direction="long",
                    intent_id="intent-sub-1",
                ),
                now_ms=b3.ts + 500,
                latest_bar=b3,
                regime_at_eval="NORMAL",
                weight_at_eval=0.6,
                leverage_at_eval=2.0,
            )

            # 5. Also verify direct TelemetryStore >4KB truncation guard
            huge_features = {"big_blob": "A" * 10_000, "small_key": 42}
            tstore.record_signal_evaluation(
                ts_ms=base_ts + 2_700_000,
                bar_ts_ms=base_ts + 2_700_000,
                account_id="acc_fun",
                dry_run=True,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                strategy_name="Regime_Breakout_OI_Trend",
                exec_timeframe="15m",
                close_price=Decimal("104"),
                status="no_signal",
                features=huge_features,
            )

            rows = tstore.query_signal_evaluations(account_id="acc_fun", dry_run=True)
            self.assertEqual(len(rows), 4)
            statuses = [r["status"] for r in rows]
            self.assertEqual(statuses, ["no_signal", "invalid_geometry", "submitted", "no_signal"])
            self.assertNotIn("already_evaluated", statuses)

            # Every features_json must be valid JSON and <= 4096 UTF-8 bytes
            for r in rows:
                raw_json = r["features_json"]
                self.assertLessEqual(len(raw_json.encode("utf-8")), 4096)
                parsed = json.loads(raw_json)
                self.assertIsInstance(parsed, dict)

            # Oversized direct record must carry _truncated=True and keep small_key
            trunc_parsed = json.loads(rows[3]["features_json"])
            self.assertTrue(trunc_parsed.get("_truncated"))
            self.assertEqual(trunc_parsed.get("small_key"), 42)

    async def test_prometheus_7_metrics_and_health_samples_global_and_account(self) -> None:
        """Verify /metrics exports all 7 Prometheus metrics and system_health_samples has account + __global__."""
        tstore = TelemetryStore(self.tmp_dir / "metrics_telemetry.db")
        self.addCleanup(tstore.close)
        state_store = IntentStore(self.tmp_dir / "metrics_state.sqlite")
        self.addCleanup(state_store.close)

        registry = MetricsRegistry()
        health_server = HealthMetricsServer(
            host="127.0.0.1",
            port=0,
            registry=registry,
            sqlite_path=self.tmp_dir / "metrics_state.sqlite",
        )
        await health_server.start()
        self.addCleanup(lambda: asyncio.run(health_server.stop()) if health_server.is_running else None)

        backend = FeeAwareDryRunBackend(fill_entries_immediately=True)
        runner = ExecutionRunner(
            policy=_default_policy(),
            store=state_store,
            backend=backend,
            account_id="acc_m",
            telemetry_store=tstore,
            health_server=health_server,
        )

        # 1. Submit an intent -> records exbot_order_latency_seconds & creates 1 active position
        now_ms = 1_760_000_000_000
        rec = await runner.submit_intent(
            _make_intent(intent_id="m-intent-1", account_id="acc_m"),
            precision=_default_precision(),
            reference_price=Decimal("100.00"),
            ts_ms=now_ms,
        )
        self.assertEqual(rec.status, IntentStatus.ACTIVE)

        # 2. Record an API error -> increments exbot_api_errors_total
        runner._record_api_error("test_stage", "429 Too Many Requests")

        # 3. Step supervisor with WS pool & private WS -> records reconcile_duration, ws_freshness, active_positions
        ctx = AccountContext(
            account_id="acc_m",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            private_ws=FakeWsBridge(age_sec=2.2),  # type: ignore[arg-type]
            symbols=["BTC/USDT:USDT"],
            price_fn=lambda sym: Decimal("101.00"),
            precision_by_symbol={"BTC/USDT:USDT": _default_precision()},
        )
        supervisor = MultiAccountSupervisor(
            contexts={"acc_m": ctx},
            store=state_store,
            public_ws_pool=FakePublicWsPool({"binance:BTC/USDT:USDT": 1.1}),  # type: ignore[arg-type]
            health_server=health_server,
            telemetry_store=tstore,
        )
        health_server.record_heartbeat(now_ms / 1000.0)
        await supervisor.step_account("acc_m", now_ms=now_ms + 5000)
        supervisor._sample_system_health(now_ms + 70_000, loop_duration_ms=42.5)

        # Fetch live HTTP /metrics endpoint
        url = f"http://{health_server.bound_host}:{health_server.bound_port}/metrics"
        body = await asyncio.to_thread(lambda: urlopen(url, timeout=3.0).read().decode("utf-8"))
        await health_server.stop()

        # Assert all 7 Prometheus metrics are exported with real sample lines (not just HELP/TYPE)
        sample_lines = [ln for ln in body.splitlines() if ln and not ln.startswith("#")]
        for metric_name in EXPECTED_PROMETHEUS_METRICS:
            matching = [ln for ln in sample_lines if ln.startswith(metric_name)]
            self.assertGreater(
                len(matching),
                0,
                f"Expected Prometheus sample for {metric_name} in /metrics:\n{body}",
            )

        # Assert system_health_samples has both account row and __global__ row with RSS & FD
        all_samples = tstore.query_health_samples()
        by_acc = {row["account_id"]: row for row in all_samples}
        self.assertIn("acc_m", by_acc)
        self.assertIn("__global__", by_acc)

        acc_row = by_acc["acc_m"]
        self.assertEqual(acc_row["active_positions"], 1)
        self.assertIsNotNone(acc_row["reconcile_duration_ms"])
        self.assertAlmostEqual(acc_row["loop_duration_ms"], 42.5, places=2)

        global_row = by_acc["__global__"]
        self.assertEqual(global_row["active_positions"], 1)
        # Windows has no `resource` module, so the collector reports RSS as None there.
        if sys.platform != "win32":
            self.assertIsNotNone(global_row["process_rss_mb"])
            self.assertGreater(global_row["process_rss_mb"], 0.0)
        if Path("/proc/self/fd").is_dir():
            self.assertIsNotNone(global_row["open_fds"])
            self.assertGreater(global_row["open_fds"], 0)

    async def test_supervisor_funding_sync_idempotency(self) -> None:
        """Repeated hourly funding sync must persist positive/negative rows without duplicates."""
        tstore = TelemetryStore(self.tmp_dir / "fund_telemetry.db")
        self.addCleanup(tstore.close)
        state_store = IntentStore(self.tmp_dir / "fund_state.sqlite")
        self.addCleanup(state_store.close)

        ts = 1_760_000_000_000
        backend = FeeAwareDryRunBackend(
            funding_rows=[
                {
                    "exchange_bill_id": "bin-fund-1",
                    "symbol": "BTC/USDT:USDT",
                    "funding_rate": "0.0001",
                    "payment_quote": "-1.25",
                    "ts_ms": ts,
                },
                {
                    "exchange_bill_id": "bin-fund-2",
                    "symbol": "ETH/USDT:USDT",
                    "funding_rate": "-0.00005",
                    "payment_quote": "0.45",
                    "ts_ms": ts + 1000,
                },
            ]
        )
        runner = ExecutionRunner(
            policy=_default_policy(),
            store=state_store,
            backend=backend,
            account_id="acc_f",
            telemetry_store=tstore,
        )
        ctx = AccountContext(
            account_id="acc_f",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            symbols=["BTC/USDT:USDT"],
        )
        supervisor = MultiAccountSupervisor(
            contexts={"acc_f": ctx},
            store=state_store,
            telemetry_store=tstore,
        )

        # First sync + second sync 2 hours later returning the exact same bills
        await supervisor._sync_account_funding_payments(ctx, ts)
        await supervisor._sync_account_funding_payments(ctx, ts + 2 * 3_600_000)

        self.assertEqual(backend.funding_fetch_calls, 2)
        rows = tstore.query_funding_payments(account_id="acc_f", dry_run=True)
        self.assertEqual(len(rows), 2)
        self.assertEqual(Decimal(rows[0]["payment_quote"]), Decimal("-1.25"))
        self.assertEqual(Decimal(rows[1]["payment_quote"]), Decimal("0.45"))


# ===========================================================================
# Suite 5 — Periodic Review Engine & CLI End-to-End Tests
# ===========================================================================


class TestReviewEngineAndCliEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _populate_7d_fixture(self) -> tuple[Path, Path, Path, int]:
        """Build a rich 7-day 3-DB fixture exercising all stability, execution, and model rules."""
        tdb = self.tmp_dir / "telemetry.db"
        sdb = self.tmp_dir / "exbot_state.sqlite"
        adb = self.tmp_dir / "self_audit.db"
        now_ms = 1_760_604_800_000  # Anchor end of 7d window
        day_ms = 86_400_000
        start_ms = now_ms - 7 * day_ms

        with TelemetryStore(tdb) as tstore:
            # 1. System health samples: sparse heartbeats (CRITICAL < 98%), high loop P95 (>3000ms CRITICAL),
            #    high reconcile P95 (1500ms WARN), 429 total = 7 (>5 CRITICAL), RSS growth +40% (CRITICAL)
            for i in range(10):
                sample_ts = start_ms + (i + 1) * 3_600_000
                tstore.record_system_health_sample(
                    ts_ms=sample_ts,
                    account_id="acc_live",
                    exchange="binance",
                    loop_duration_ms=3500.0 if i == 9 else 1200.0,
                    reconcile_duration_ms=1500.0 if i == 9 else 400.0,
                    api_errors_delta=1,
                    rate_limit_429_delta=1 if i < 7 else 0,
                    ws_public_age_sec=1.2,
                    ws_private_age_sec=1.5,
                    active_positions=2,
                )
                tstore.record_system_health_sample(
                    ts_ms=sample_ts,
                    account_id="__global__",
                    loop_duration_ms=3500.0 if i == 9 else 1200.0,
                    active_positions=2,
                    process_rss_mb=100.0 + i * 4.5,  # 100.0 -> 140.5 (+40.5% > 30% CRITICAL)
                    open_fds=64 + i,
                )

            # 2. Trade fills (RBOT win, BBSS loss, high order_latency_ms > 1200ms CRITICAL)
            #    Notice: fills sit between day 0 snapshot and day 6 snapshot
            tstore.record_trade_fill(
                ts_ms=start_ms + day_ms + 1000,
                account_id="acc_live",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                intent_id="it-win-1",
                order_id="o-win-e",
                fill_role="ENTRY",
                side="buy",
                direction="long",
                maker_taker="maker",
                qty=Decimal("1"),
                ref_price=Decimal("50000"),
                fill_price=Decimal("50000"),
                fee_quote=Decimal("2.00"),
                order_latency_ms=1500.0,  # > 1200ms CRITICAL
                chase_attempts=1,
            )
            tstore.record_trade_fill(
                ts_ms=start_ms + 2 * day_ms + 1000,
                account_id="acc_live",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                intent_id="it-win-1",
                order_id="o-win-tp",
                fill_role="TP",
                side="sell",
                direction="long",
                maker_taker="maker",
                qty=Decimal("1"),
                ref_price=Decimal("50500"),
                fill_price=Decimal("50500"),
                fee_quote=Decimal("2.00"),
                realized_pnl_gross=Decimal("500.00"),
                realized_pnl_net=Decimal("496.00"),
            )
            tstore.record_trade_fill(
                ts_ms=start_ms + 3 * day_ms + 1000,
                account_id="acc_live",
                dry_run=False,
                exchange="binance",
                symbol="ETH/USDT:USDT",
                strategy_id="BBSS",
                intent_id="it-loss-1",
                order_id="o-loss-e",
                fill_role="ENTRY",
                side="buy",
                direction="long",
                maker_taker="taker",
                qty=Decimal("1"),
                ref_price=Decimal("3000"),
                fill_price=Decimal("3003"),
                fee_quote=Decimal("1.50"),
                order_latency_ms=200.0,
            )
            tstore.record_trade_fill(
                ts_ms=start_ms + 4 * day_ms + 1000,
                account_id="acc_live",
                dry_run=False,
                exchange="binance",
                symbol="ETH/USDT:USDT",
                strategy_id="BBSS",
                intent_id="it-loss-1",
                order_id="o-loss-sl",
                fill_role="SL",
                side="sell",
                direction="long",
                maker_taker="taker",
                qty=Decimal("1"),
                ref_price=Decimal("2900"),
                fill_price=Decimal("2895"),
                fee_quote=Decimal("1.50"),
                realized_pnl_gross=Decimal("-108.00"),
                realized_pnl_net=Decimal("-111.00"),
            )

            # 3. Funding payments (net = -5.00 + 2.00 = -3.00)
            tstore.record_funding_payment(
                ts_ms=start_ms + 2 * day_ms + 2000,
                account_id="acc_live",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                exchange_bill_id="fp-1",
                payment_quote=Decimal("-5.00"),
            )
            tstore.record_funding_payment(
                ts_ms=start_ms + 3 * day_ms + 2000,
                account_id="acc_live",
                dry_run=False,
                exchange="binance",
                symbol="ETH/USDT:USDT",
                exchange_bill_id="fp-2",
                payment_quote=Decimal("2.00"),
            )

            # 4. Daily snapshots over 7 days with intentional equity discrepancy > 0.5%
            #    Expected delta = gross(392) - fee(7) + funding(-3) + dUpnl(0) = +382
            #    Actual equity delta = 10500 - 10000 = +500 -> discrepancy = 118 / 10000 = 1.18% > 0.5% WARN
            equities = ["10000", "10100", "10450", "10380", "10290", "10420", "10500"]
            for d_idx, eq in enumerate(equities):
                snap_ts = start_ms + d_idx * day_ms + 100
                tstore.record_daily_snapshot(
                    utc_date=f"2026-10-{10 + d_idx:02d}",
                    account_id="acc_live",
                    dry_run=False,
                    ts_ms=snap_ts,
                    exchange="binance",
                    equity_quote=Decimal(eq),
                    unrealized_pnl_quote=Decimal("0"),
                    peak_equity_quote=Decimal("10500"),
                    drawdown_pct=1.5 if d_idx == 4 else 0.0,
                    margin_ratio_pct=420.0 - d_idx * 10.0,
                    min_liq_distance_pct=28.5 - d_idx,
                    leverage_tier="T1_NORMAL",
                    effective_leverage_max=1.8,
                )

            # 5. Signal evaluations funnel
            for idx, (st, det, blk) in enumerate([
                ("submitted", None, False),
                ("no_signal", "neutral", False),
                ("no_signal", "neutral", False),
                ("invalid_geometry", "rr_too_low", False),
                ("blocked_session", "us_open_blackout", True),
            ]):
                tstore.record_signal_evaluation(
                    ts_ms=start_ms + (idx + 1) * 3_600_000,
                    bar_ts_ms=start_ms + (idx + 1) * 3_600_000,
                    account_id="acc_live",
                    dry_run=False,
                    exchange="binance",
                    symbol="BTC/USDT:USDT",
                    strategy_id="RBOT",
                    strategy_name="Regime_Breakout_OI_Trend",
                    exec_timeframe="15m",
                    close_price=Decimal("50000"),
                    status=st,
                    blocked_session=blk,
                    detail=det,
                )

            # 6. Regime switches: 6 switches in 7d (> 5 triggers hmm_regime_switches WARN)
            for idx in range(6):
                reg = "HIGH_VOL" if idx % 2 == 0 else "NORMAL"
                prev = "NORMAL" if idx % 2 == 0 else "HIGH_VOL"
                tstore.record_regime_allocation(
                    ts_ms=start_ms + (idx + 1) * day_ms,
                    account_id="acc_live",
                    dry_run=False,
                    symbol="BTC/USDT:USDT",
                    source="regime_bridge",
                    regime=reg,
                    prev_regime=prev,
                    regime_switched=True,
                    min_diag_a=0.88,
                )

        # 7. State DB audit_events (self-heal succeeded WARN + self-heal failed CRITICAL + chase)
        istore = IntentStore(sdb)
        istore.record_event("it-win-1", "entry_chased", {"attempts": 2}, ts_ms=start_ms + day_ms, account_id="acc_live")
        istore.record_event("it-win-1", "missing_stop_loss_healed", {}, ts_ms=start_ms + 2 * day_ms, account_id="acc_live")
        istore.record_event("it-loss-1", "api_error_circuit_breaker", {}, ts_ms=start_ms + 3 * day_ms, account_id="acc_live")
        istore.close()

        # 8. Self-audit DB events (L2_PROTECT -> CRITICAL)
        journal = SelfAuditJournal(sqlite_path=adb)
        journal.record(
            AuditEvent(
                ts_ms=start_ms + 4 * day_ms,
                account_id="acc_live",
                strategy_id="BBSS",
                level=AuditLevel.L2_PROTECT,
                category=AuditCategory.EXECUTION,
                rule_id="EXEC_SLIPPAGE_AVG_PROTECT",
                summary="平均滑点超限",
                reason_detail="test_fixture",
                action_taken="DRAIN_STRATEGY",
            )
        )
        journal.close()

        return tdb, sdb, adb, now_ms

    def test_review_edge_cases_missing_empty_zero_fills_all_losses(self) -> None:
        """Verify missing DBs, empty DBs, zero fills, and all-losing trades never divide by zero or emit NaN."""
        now_ms = 1_760_604_800_000
        self.assertEqual(parse_window_to_ms("7d"), 7 * 86_400_000)

        # 1. Missing DB files (must not create files or raise)
        missing_tdb = self.tmp_dir / "nonexistent_telemetry.db"
        rep_missing = generate_review_report(
            ReviewConfig(
                window="7d",
                telemetry_db=missing_tdb,
                state_db=self.tmp_dir / "nonexistent_state.sqlite",
                audit_db=self.tmp_dir / "nonexistent_audit.db",
                now_ms=now_ms,
            ),
            record_run=True,
        )
        self.assertFalse(missing_tdb.exists())
        json.dumps(rep_missing.to_dict(), allow_nan=False)
        self.assertEqual(rep_missing.sections["execution"]["total_fills"], 0)

        # 2. Empty initialized DB
        empty_tdb = self.tmp_dir / "empty_telemetry.db"
        with TelemetryStore(empty_tdb):
            pass
        rep_empty = generate_review_report(
            ReviewConfig(window="7d", telemetry_db=empty_tdb, state_db=None, audit_db=None, now_ms=now_ms),
            record_run=False,
        )
        json.dumps(rep_empty.to_dict(), allow_nan=False)
        self.assertIsNone(rep_empty.sections["model"]["performance"]["portfolio"]["win_rate_pct"])
        self.assertIsNone(rep_empty.sections["execution"]["cost_attribution"]["cost_drag_pct"])

        # 3. Zero fills (only health + snapshots)
        zf_tdb = self.tmp_dir / "zero_fills.db"
        with TelemetryStore(zf_tdb) as tstore:
            tstore.record_system_health_sample(ts_ms=now_ms - 60_000, account_id="__global__", loop_duration_ms=50.0)
            tstore.record_daily_snapshot(
                utc_date="2026-10-10",
                account_id="acc0",
                dry_run=True,
                ts_ms=now_ms - 86_400_000,
                exchange="binance",
                equity_quote=Decimal("1000"),
                peak_equity_quote=Decimal("1000"),
            )
            tstore.record_daily_snapshot(
                utc_date="2026-10-11",
                account_id="acc0",
                dry_run=True,
                ts_ms=now_ms - 1000,
                exchange="binance",
                equity_quote=Decimal("1000"),
                peak_equity_quote=Decimal("1000"),
            )
        rep_zf = generate_review_report(
            ReviewConfig(window="7d", telemetry_db=zf_tdb, state_db=None, audit_db=None, now_ms=now_ms),
            record_run=False,
        )
        json.dumps(rep_zf.to_dict(), allow_nan=False)
        self.assertEqual(rep_zf.sections["execution"]["total_fills"], 0)
        self.assertEqual(rep_zf.sections["model"]["performance"]["portfolio"]["window_return_pct"], 0.0)

        # 4. All-losing trades (0 wins, 3 losses)
        loss_tdb = self.tmp_dir / "all_losses.db"
        with TelemetryStore(loss_tdb) as tstore:
            for idx in range(3):
                tstore.record_trade_fill(
                    ts_ms=now_ms - (3 - idx) * 3_600_000,
                    account_id="acc_loss",
                    dry_run=False,
                    exchange="binance",
                    symbol="BTC/USDT:USDT",
                    strategy_id="RBOT",
                    intent_id=f"loss-{idx}",
                    order_id=f"ord-loss-{idx}",
                    fill_role="SL",
                    side="sell",
                    direction="long",
                    qty=Decimal("1"),
                    fill_price=Decimal("95"),
                    fee_quote=Decimal("1.0"),
                    realized_pnl_gross=Decimal("-20.0"),
                    realized_pnl_net=Decimal("-21.0"),
                )
        rep_loss = generate_review_report(
            ReviewConfig(window="7d", telemetry_db=loss_tdb, state_db=None, audit_db=None, now_ms=now_ms),
            record_run=False,
        )
        json.dumps(rep_loss.to_dict(), allow_nan=False)
        perf = rep_loss.sections["model"]["performance"]["portfolio"]
        self.assertEqual(perf["trade_count"], 3)
        self.assertEqual(perf["wins"], 0)
        self.assertEqual(perf["losses"], 3)
        self.assertEqual(perf["win_rate_pct"], 0.0)
        self.assertEqual(perf["profit_factor"], 0.0)
        self.assertIsNone(perf["payoff_ratio"])
        self.assertEqual(perf["max_consecutive_losses"], 3)

    def test_review_full_7d_fixture_alerts_reconciliation_and_persistence(self) -> None:
        """Verify 7-day fixture triggers expected WARN/CRITICAL alerts, reconciliation alert, JSON & review_runs."""
        tdb, sdb, adb, now_ms = self._populate_7d_fixture()
        report = generate_review_report(
            ReviewConfig(
                window="7d",
                account_scope="all",
                dry_run=False,
                telemetry_db=tdb,
                state_db=sdb,
                audit_db=adb,
                now_ms=now_ms,
            ),
            record_run=True,
            report_path=self.tmp_dir / "review_7d.md",
        )

        # Strict JSON compliance without NaN/Infinity
        d = report.to_dict()
        serialized = json.dumps(d, allow_nan=False)
        self.assertTrue(len(serialized) > 100)

        # Verify expected alerts
        alert_map = {(a.level, a.metric) for a in report.alerts}
        expected_alerts = {
            ("CRITICAL", "heartbeat_availability_pct"),
            ("CRITICAL", "loop_duration_p95_ms"),
            ("WARN", "reconcile_duration_p95_ms"),
            ("CRITICAL", "order_latency_p95_ms"),
            ("CRITICAL", "rate_limit_429_total"),
            ("CRITICAL", "process_rss_growth_pct"),
            ("WARN", "incident_self_heal_succeeded"),
            ("CRITICAL", "incident_self_heal_failed"),
            ("WARN", "equity_reconciliation_discrepancy_pct"),
            ("WARN", "hmm_regime_switches"),
            ("CRITICAL", "self_audit_l2_protect"),
        }
        self.assertTrue(
            expected_alerts.issubset(alert_map),
            f"Missing alerts: {expected_alerts - alert_map}; got: {alert_map}",
        )

        # Verify Markdown & Telegram summary rendering
        self.assertIn("## 1. 系统稳定性板块", report.markdown)
        self.assertIn("## 2. 执行质量与成本归因板块", report.markdown)
        self.assertIn("## 3. 交易模型与路由板块", report.markdown)
        tg_text = report.format_telegram_summary()
        self.assertIn("CRITICAL", tg_text)

        # Verify review_runs table recorded the run accurately
        with TelemetryStore(tdb) as tstore:
            runs = tstore.query_review_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["warnings_count"], d["warnings_count"])
            self.assertEqual(runs[0]["criticals_count"], d["criticals_count"])
            self.assertEqual(runs[0]["account_scope"], "all")

    def test_cli_review_and_multi_watch_telemetry_flags(self) -> None:
        """Verify exbot review CLI E2E and multi-watch --no-telemetry / --telemetry-db '' parsing."""
        tdb, sdb, adb, _ = self._populate_7d_fixture()
        out_md = self.tmp_dir / "out" / "weekly_review.md"
        out_json = out_md.with_suffix(".json")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "review",
                    "--window",
                    "30d",
                    "--account",
                    "all",
                    "--dry-run",
                    "live",
                    "--telemetry-db",
                    str(tdb),
                    "--state-db",
                    str(sdb),
                    "--audit-db",
                    str(adb),
                    "--out",
                    str(out_md),
                    "--format",
                    "both",
                    "--json",
                ]
            )
        self.assertEqual(rc, EXIT_OK)
        self.assertTrue(out_md.is_file())
        self.assertTrue(out_json.is_file())

        cli_payload = json.loads(buf.getvalue())
        self.assertEqual(cli_payload["command"], "review")
        self.assertEqual(len(cli_payload["written_files"]), 2)
        disk_payload = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertIn("sections", disk_payload)

        # CLI argument parsing for multi-watch telemetry toggles
        parser = build_parser()
        args_default = parser.parse_args(["multi-watch"])
        self.assertEqual(args_default.telemetry_db, "state/telemetry.db")
        self.assertFalse(args_default.no_telemetry)

        args_no_tel = parser.parse_args(["multi-watch", "--no-telemetry"])
        self.assertTrue(args_no_tel.no_telemetry)

        args_empty_tel = parser.parse_args(["multi-watch", "--telemetry-db", ""])
        self.assertEqual(args_empty_tel.telemetry_db, "")

        # Verify _cmd_multi_watch resolves both --no-telemetry and --telemetry-db "" to telemetry_db=None
        from exbot import cli as exbot_cli

        accounts_yaml = self.tmp_dir / "accounts.yaml"
        strategies_yaml = self.tmp_dir / "strategies.yaml"
        accounts_yaml.write_text("accounts: []\n", encoding="utf-8")
        strategies_yaml.write_text("strategies: []\n", encoding="utf-8")

        captured_tdb: list[object] = []

        async def _fake_daemon(**kwargs: object) -> dict[str, object]:
            captured_tdb.append(kwargs.get("telemetry_db"))
            return {"ok": True}

        class _FakeRegistry:
            def list_ids(self) -> list[str]:
                return []

        from exexec.accounts import AccountRegistry

        with (
            patch.object(AccountRegistry, "from_yaml", return_value=_FakeRegistry()),
            patch.object(exbot_cli, "_load_multi_account_entrypoints", return_value=(_fake_daemon, None)),
            patch.object(exbot_cli, "_build_telegram_wiring", return_value=(None, None)),
            redirect_stdout(io.StringIO()),
        ):
            rc1 = cli_main(
                [
                    "multi-watch",
                    "--accounts-config",
                    str(accounts_yaml),
                    "--strategies-config",
                    str(strategies_yaml),
                    "--no-telemetry",
                ]
            )
            rc2 = cli_main(
                [
                    "multi-watch",
                    "--accounts-config",
                    str(accounts_yaml),
                    "--strategies-config",
                    str(strategies_yaml),
                    "--telemetry-db",
                    "",
                ]
            )
            rc3 = cli_main(
                [
                    "multi-watch",
                    "--accounts-config",
                    str(accounts_yaml),
                    "--strategies-config",
                    str(strategies_yaml),
                    "--telemetry-db",
                    str(tdb),
                ]
            )

        self.assertEqual((rc1, rc2, rc3), (EXIT_OK, EXIT_OK, EXIT_OK))
        self.assertEqual(captured_tdb, [None, None, str(tdb)])




# ===========================================================================
# Suite 6 — Wave 4.5 Remediation Regressions (P0-1, P1-1..P1-4, P2-4)
# ===========================================================================


class TestWave45RemediationRegressions(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_p0_1_live_sandbox_isolation_and_cli_default(self) -> None:
        """P0-1: CLI review defaults to --dry-run live; dry_run=None isolates live/sandbox & review_runs."""
        parser = build_parser()
        default_args = parser.parse_args(["review"])
        self.assertEqual(default_args.dry_run, "live")

        tdb = self.tmp_dir / "p0_1_telemetry.db"
        now_ms = 1_760_604_800_000
        day_ms = 86_400_000

        with TelemetryStore(tdb) as tstore:
            # LIVE fill: net +200
            tstore.record_trade_fill(
                ts_ms=now_ms - 2 * day_ms,
                account_id="acc_mix",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                intent_id="it-live-1",
                order_id="o-live-tp",
                fill_role="TP",
                side="sell",
                direction="long",
                qty=Decimal("1"),
                fill_price=Decimal("50200"),
                fee_quote=Decimal("2.00"),
                realized_pnl_gross=Decimal("202.00"),
                realized_pnl_net=Decimal("200.00"),
            )
            # SANDBOX fills: 2 fills, net -50
            tstore.record_trade_fill(
                ts_ms=now_ms - 2 * day_ms,
                account_id="acc_mix",
                dry_run=True,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                intent_id="it-sb-1",
                order_id="o-sb-e",
                fill_role="ENTRY",
                side="buy",
                direction="long",
                qty=Decimal("1"),
                fill_price=Decimal("50000"),
                fee_quote=Decimal("1.00"),
            )
            tstore.record_trade_fill(
                ts_ms=now_ms - day_ms,
                account_id="acc_mix",
                dry_run=True,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                intent_id="it-sb-1",
                order_id="o-sb-sl",
                fill_role="SL",
                side="sell",
                direction="long",
                qty=Decimal("1"),
                fill_price=Decimal("49950"),
                fee_quote=Decimal("1.00"),
                realized_pnl_gross=Decimal("-48.00"),
                realized_pnl_net=Decimal("-50.00"),
            )

        report = generate_review_report(
            ReviewConfig(
                window="7d",
                account_scope="all",
                dry_run=None,
                telemetry_db=tdb,
                state_db=None,
                audit_db=None,
                now_ms=now_ms,
            ),
            record_run=True,
        )

        # Strict isolation in sections["by_dry_run"]
        by_mode = report.sections.get("by_dry_run")
        self.assertIsInstance(by_mode, dict)
        self.assertIn("live", by_mode)
        self.assertIn("sandbox", by_mode)

        live_exe = by_mode["live"]["execution"]
        sb_exe = by_mode["sandbox"]["execution"]
        self.assertEqual(live_exe["total_fills"], 1)
        self.assertEqual(Decimal(live_exe["cost_attribution"]["net_realized_pnl"]), Decimal("200"))
        self.assertEqual(sb_exe["total_fills"], 2)
        self.assertEqual(Decimal(sb_exe["cost_attribution"]["net_realized_pnl"]), Decimal("-50"))

        # Top-level sections strictly reflect LIVE when both exist (never mixed)
        self.assertEqual(report.sections["execution"]["total_fills"], 1)
        self.assertEqual(
            Decimal(report.sections["execution"]["cost_attribution"]["net_realized_pnl"]),
            Decimal("200"),
        )

        # Markdown renders separate Live & Sandbox sections
        self.assertIn("LIVE（实盘模式）", report.markdown)
        self.assertIn("SANDBOX（模拟盘模式）", report.markdown)

        # review_runs records 2 separate rows (dry_run=0 and dry_run=1), never collapsing None into single 0
        with TelemetryStore(tdb) as tstore:
            runs = tstore.query_review_runs()
            self.assertEqual(len(runs), 2)
            self.assertEqual({int(r["dry_run"]) for r in runs}, {0, 1})

    def test_p1_1_stability_deltas_api_errors_429_and_ws_reconnects(self) -> None:
        """P1-1: system_health_samples computes incremental deltas for runner API/429 & WS reconnects."""
        tstore = TelemetryStore(self.tmp_dir / "p1_1_telemetry.db")
        self.addCleanup(tstore.close)
        state_store = IntentStore(self.tmp_dir / "p1_1_state.sqlite")
        self.addCleanup(state_store.close)

        class _CountingPublicWsPool:
            def __init__(self) -> None:
                self.reconnect_count = 2

            def status(self, ts_ms: int | None = None) -> dict[str, object]:
                return {
                    "ticker_age_ms": {"binance:BTC/USDT:USDT": 800},
                    "exchanges": {"binance": {"reconnect_count": self.reconnect_count}},
                }

        pub_pool = _CountingPublicWsPool()
        priv_ws = FakeWsBridge(age_sec=1.0, reconnects=1)
        runner = ExecutionRunner(
            policy=_default_policy(),
            store=state_store,
            backend=DryRunBackend(),
            account_id="acc_delta",
            telemetry_store=tstore,
        )
        ctx = AccountContext(
            account_id="acc_delta",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            private_ws=priv_ws,  # type: ignore[arg-type]
            symbols=["BTC/USDT:USDT"],
        )
        supervisor = MultiAccountSupervisor(
            contexts={"acc_delta": ctx},
            store=state_store,
            public_ws_pool=pub_pool,  # type: ignore[arg-type]
            telemetry_store=tstore,
        )

        # Sample 1: 3 runner API errors (2 of which are 429), pub WS=2 + priv WS=1 -> 3 reconnects
        runner._record_api_error("s1", "HTTP 429 Too Many Requests")
        runner._record_api_error("s2", "rate limit 429")
        runner._record_api_error("s3", "502 Bad Gateway")
        ts1 = 1_760_000_000_000
        supervisor._sample_system_health(ts1, loop_duration_ms=20.0)

        # Sample 2 (+65s): +1 non-429 API error, +0 429, pub WS 2->4 (+2), priv WS unchanged (+0)
        runner._record_api_error("s4", "timeout")
        pub_pool.reconnect_count = 4
        supervisor._sample_system_health(ts1 + 65_000, loop_duration_ms=25.0)

        rows = tstore.query_health_samples(account_id="acc_delta")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["api_errors_delta"], 3)
        self.assertEqual(rows[0]["rate_limit_429_delta"], 2)
        self.assertEqual(rows[0]["ws_reconnects_delta"], 3)

        self.assertEqual(rows[1]["api_errors_delta"], 1)
        self.assertEqual(rows[1]["rate_limit_429_delta"], 0)
        self.assertEqual(rows[1]["ws_reconnects_delta"], 2)

    async def test_p1_2_active_positions_dry_run_unified_with_shadow_mode(self) -> None:
        """P1-2: When ctx.sandbox=False and shadow_mode=True, _ctx_is_dry_run is True and active_positions queries dry_run=True."""
        tstore = TelemetryStore(self.tmp_dir / "p1_2_telemetry.db")
        self.addCleanup(tstore.close)
        state_store = IntentStore(self.tmp_dir / "p1_2_state.sqlite")
        self.addCleanup(state_store.close)
        registry = MetricsRegistry()
        health_server = HealthMetricsServer(
            host="127.0.0.1",
            port=0,
            registry=registry,
            sqlite_path=self.tmp_dir / "p1_2_state.sqlite",
        )

        runner = ExecutionRunner(
            policy=_default_policy(allow_live=True),
            store=state_store,
            backend=DryRunBackend(fill_entries_immediately=True),
            config=RunnerConfig(confirm_live=False, shadow_mode=True),
            account_id="acc_shadow",
            telemetry_store=tstore,
            health_server=health_server,
        )
        # Submit a dry_run=True intent so active_count(dry_run=True)==1 while active_count(dry_run=False)==0
        now_ms = 1_760_000_000_000
        rec = await runner.submit_intent(
            _make_intent(intent_id="sh-intent-1", account_id="acc_shadow", dry_run=True),
            precision=_default_precision(),
            reference_price=Decimal("100.00"),
            ts_ms=now_ms,
        )
        self.assertEqual(rec.status, IntentStatus.ACTIVE)
        self.assertEqual(state_store.active_count(dry_run=True, account_id="acc_shadow"), 1)
        self.assertEqual(state_store.active_count(dry_run=False, account_id="acc_shadow"), 0)

        # environment="live" => ctx.sandbox is False, but runner.config.shadow_mode is True
        ctx = AccountContext(
            account_id="acc_shadow",
            exchange="binance",
            environment="live",
            runner=runner,
            symbols=["BTC/USDT:USDT"],
            price_fn=lambda sym: Decimal("100.50"),
            precision_by_symbol={"BTC/USDT:USDT": _default_precision()},
        )
        self.assertFalse(ctx.sandbox)

        supervisor = MultiAccountSupervisor(
            contexts={"acc_shadow": ctx},
            store=state_store,
            health_server=health_server,
            telemetry_store=tstore,
        )
        self.assertTrue(supervisor._ctx_is_dry_run(ctx))

        await supervisor.step_account("acc_shadow", now_ms=now_ms + 1000)
        rows = tstore.query_health_samples(account_id="acc_shadow")
        self.assertGreaterEqual(len(rows), 1)
        self.assertEqual(rows[-1]["active_positions"], 1)
        self.assertIn('exbot_active_positions{account_id="acc_shadow",exchange="binance"} 1', registry.render())

    async def test_p1_3_shadow_mode_fill_dry_run_and_fee_summary_isolation(self) -> None:
        """P1-3: shadow_mode=True marks trade_fills.dry_run=1; get_intent_entry_fee_summary filters by dry_run."""
        tstore = TelemetryStore(self.tmp_dir / "p1_3_telemetry.db")
        self.addCleanup(tstore.close)
        state_store = IntentStore(self.tmp_dir / "p1_3_state.sqlite")
        self.addCleanup(state_store.close)

        runner = ExecutionRunner(
            policy=_default_policy(allow_live=True),
            store=state_store,
            backend=FeeAwareDryRunBackend(fill_entries_immediately=True, entry_fee_quote=Decimal("0.40")),
            config=RunnerConfig(confirm_live=True, shadow_mode=True),
            account_id="acc_p13",
            telemetry_store=tstore,
        )

        from exbot.store import IntentRecord
        from exexec.models import OrderResult

        # Even when rec.dry_run=False (sandbox=False), shadow_mode=True MUST record trade_fills.dry_run=1
        live_intent = _make_intent(intent_id="same-intent-id", account_id="acc_p13", dry_run=False)
        rec = IntentRecord(
            intent_id="same-intent-id",
            status=IntentStatus.ACTIVE,
            intent=live_intent,
            dry_run=False,
            suggested_qty=Decimal("5"),
            effective_leverage=Decimal("2"),
            account_id="acc_p13",
            strategy_id="RBOT",
            filled_qty="5",
        )
        shadow_order = OrderResult(
            id="shadow-ord-1",
            client_id="cid-shadow-1",
            symbol="BTC/USDT:USDT",
            side="buy",
            order_type="limit",
            amount=Decimal("5"),
            filled=Decimal("5"),
            remaining=Decimal("0"),
            price=Decimal("100.00"),
            avg_price=Decimal("100.00"),
            status=OrderStatus.CLOSED,
            fee_cost=Decimal("0.40"),
            fee_currency="USDT",
        )
        await runner._record_telemetry_fill(
            rec,
            shadow_order,
            fill_role="ENTRY",
            ref_price=Decimal("100.00"),
            ts_ms=1_760_000_000_000,
        )

        shadow_fills = tstore.query_trade_fills(account_id="acc_p13", intent_id="same-intent-id")
        self.assertEqual(len(shadow_fills), 1)
        self.assertEqual(shadow_fills[0]["dry_run"], 1)

        # Insert a live (dry_run=False) ENTRY fill with the exact same (account_id, intent_id)
        tstore.record_trade_fill(
            ts_ms=1_760_000_010_000,
            account_id="acc_p13",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            intent_id="same-intent-id",
            order_id="live-ord-999",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty=Decimal("10"),
            fill_price=Decimal("100.00"),
            fee_cost=Decimal("2.50"),
            fee_currency="USDT",
            fee_quote=Decimal("2.50"),
        )

        live_fee, live_qty = tstore.get_intent_entry_fee_summary("acc_p13", "same-intent-id", dry_run=False)
        sb_fee, sb_qty = tstore.get_intent_entry_fee_summary("acc_p13", "same-intent-id", dry_run=True)
        self.assertEqual((live_fee, live_qty), (Decimal("2.50"), Decimal("10")))
        self.assertEqual((sb_fee, sb_qty), (Decimal("0.40"), Decimal("5")))

    async def test_p1_4_daily_snapshot_contract_size_and_no_audit_monitor(self) -> None:
        """P1-4: Daily snapshot multiplies unrealized PnL by contract_size and works with audit_monitor=None."""
        tstore = TelemetryStore(self.tmp_dir / "p1_4_telemetry.db")
        self.addCleanup(tstore.close)
        state_store = IntentStore(self.tmp_dir / "p1_4_state.sqlite")
        self.addCleanup(state_store.close)

        class _FakePos:
            is_open = True
            symbol = "ETH/USDT:USDT"
            qty = Decimal("100")
            entry_price = Decimal("2000")

        class _FakeVirtualLedger:
            positions = {"RBOT:ETH/USDT:USDT": _FakePos()}

            total_equity = Decimal("10100")

            def summary(self) -> dict[str, object]:
                return {"RBOT": {"equity": "10100"}}

        runner = ExecutionRunner(
            policy=_default_policy(),
            store=state_store,
            backend=DryRunBackend(),
            account_id="acc_p14",
            virtual_ledger=_FakeVirtualLedger(),
            telemetry_store=tstore,
        )
        runner._last_mark_prices = {"ETH/USDT:USDT": Decimal("2100")}

        ctx = AccountContext(
            account_id="acc_p14",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            audit_monitor=None,
            symbols=["ETH/USDT:USDT"],
            precision_by_symbol={"ETH/USDT:USDT": _default_precision(contract_size=Decimal("0.01"))},
        )
        supervisor = MultiAccountSupervisor(
            contexts={"acc_p14": ctx},
            store=state_store,
            audit_monitors={},
            telemetry_store=tstore,
        )

        # Call daily audit with audit_monitor=None -> must still persist daily_account_snapshots
        # Unrealized PnL = 100 * 0.01 * (2100 - 2000) = 100 (NOT 10000)
        ts_ms = 1_760_000_000_000
        await supervisor._sample_account_daily_audit(ctx, None, ts_ms)

        snaps = tstore.query_daily_snapshots(account_id="acc_p14", dry_run=True)
        self.assertEqual(len(snaps), 1)
        self.assertEqual(Decimal(snaps[0]["equity_quote"]), Decimal("10100"))
        self.assertEqual(Decimal(snaps[0]["unrealized_pnl_quote"]), Decimal("100"))

    def test_p2_4_monthly_and_weekly_review_systemd_units(self) -> None:
        """P2-4: Verify monthly & weekly systemd review service/timer deployment files."""
        repo_root = Path(__file__).resolve().parent.parent
        weekly_svc = repo_root / "deploy" / "exbot-review.service"
        monthly_svc = repo_root / "deploy" / "exbot-review-monthly.service"
        monthly_tmr = repo_root / "deploy" / "exbot-review-monthly.timer"

        self.assertTrue(weekly_svc.is_file(), f"Missing {weekly_svc}")
        self.assertTrue(monthly_svc.is_file(), f"Missing {monthly_svc}")
        self.assertTrue(monthly_tmr.is_file(), f"Missing {monthly_tmr}")

        weekly_txt = weekly_svc.read_text(encoding="utf-8")
        monthly_svc_txt = monthly_svc.read_text(encoding="utf-8")
        monthly_tmr_txt = monthly_tmr.read_text(encoding="utf-8")

        self.assertIn("--dry-run live", weekly_txt)
        self.assertIn("--window 30d", monthly_svc_txt)
        self.assertIn("--dry-run live", monthly_svc_txt)
        self.assertIn("OnCalendar=*-*-01", monthly_tmr_txt)
        self.assertIn("Unit=exbot-review-monthly.service", monthly_tmr_txt)


if __name__ == "__main__":
    unittest.main()
