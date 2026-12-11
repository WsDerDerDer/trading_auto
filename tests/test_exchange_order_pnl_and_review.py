# -*- coding: utf-8 -*-
"""Module 4 Acceptance Tests: exchange_order_pnl table, runner bypass, and dual-track review."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import sqlite3
from unittest.mock import MagicMock

import pytest

from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
from exbot.review import ReviewConfig, generate_review_report
from exbot.risk import AccountRiskPolicy
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentRecord, IntentStore
from exbot.telemetry_store import TelemetryStore, _TABLE_META
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.models import MarginMode, OrderResult, OrderStatus


def test_exchange_order_pnl_schema_meta_upsert_and_cache_skip(tmp_path: Path) -> None:
    """1. Table & index creation, _TABLE_META registration, idempotent UPSERT, and cached_filled_qty skip."""
    db_path = tmp_path / "telemetry.db"
    assert "exchange_order_pnl" in _TABLE_META
    meta = _TABLE_META["exchange_order_pnl"]
    assert meta["time_col"] == "fetched_ts_ms"
    assert meta["has_dry_run"] is True
    assert "pnl_diff_quote" in meta["columns"]

    with TelemetryStore(db_path) as store:
        conn = sqlite3.connect(str(db_path))
        try:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            indexes = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                ).fetchall()
            }
        finally:
            conn.close()

        assert "exchange_order_pnl" in tables
        assert "idx_ex_order_pnl_acc_ts" in indexes

        # Initial insert
        ok1 = store.record_exchange_order_pnl(
            account_id="acc_main",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            exchange_order_id="ord-1001",
            client_order_id="cid-1001",
            strategy_id="rbot_btc",
            cached_filled_qty=Decimal("0.5"),
            reported_realized_pnl=Decimal("120.50"),
            reported_fee_quote=Decimal("2.50"),
            reported_funding_quote=Decimal("-1.00"),
            slippage_bps=Decimal("1.25"),
            local_net_pnl=Decimal("116.00"),
            source="my_trades",
            fetched_ts_ms=1_700_000_000_000,
            raw={"info": {"realizedPnl": "120.50"}},
        )
        assert ok1 is True

        rows = store.query_exchange_order_pnl(account_id="acc_main", dry_run=False)
        assert len(rows) == 1
        assert rows[0]["reported_net_pnl"] == "117.00"
        assert rows[0]["pnl_diff_quote"] == "1.00"
        assert rows[0]["fetched_ts_ms"] == 1_700_000_000_000

        # Same key + unchanged cached_filled_qty -> cache hit, skip overwrite!
        ok2 = store.record_exchange_order_pnl(
            account_id="acc_main",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            exchange_order_id="ord-1001",
            cached_filled_qty=Decimal("0.500"),
            reported_realized_pnl=Decimal("999.00"),
            reported_fee_quote=Decimal("0"),
            local_net_pnl=Decimal("0"),
            source="income_api",
            fetched_ts_ms=1_700_000_999_000,
        )
        assert ok2 is True
        rows_after_hit = store.query_exchange_order_pnl(account_id="acc_main", dry_run=False)
        assert len(rows_after_hit) == 1
        assert rows_after_hit[0]["reported_net_pnl"] == "117.00"
        assert rows_after_hit[0]["fetched_ts_ms"] == 1_700_000_000_000

        # Same key + changed cached_filled_qty -> UPSERT updates row cleanly!
        ok3 = store.record_exchange_order_pnl(
            account_id="acc_main",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            exchange_order_id="ord-1001",
            cached_filled_qty=Decimal("1.0"),
            reported_realized_pnl=Decimal("240.00"),
            reported_fee_quote=Decimal("5.00"),
            reported_funding_quote=Decimal("-2.00"),
            local_net_pnl=Decimal("230.00"),
            source="my_trades",
            fetched_ts_ms=1_700_001_000_000,
        )
        assert ok3 is True
        rows_after_upd = store.query_exchange_order_pnl(account_id="acc_main", dry_run=False)
        assert len(rows_after_upd) == 1
        assert rows_after_upd[0]["cached_filled_qty"] == "1.0"
        assert rows_after_upd[0]["reported_net_pnl"] == "233.00"
        assert rows_after_upd[0]["pnl_diff_quote"] == "3.00"
        assert rows_after_upd[0]["fetched_ts_ms"] == 1_700_001_000_000


def test_review_legacy_telemetry_db_without_exchange_order_pnl(tmp_path: Path) -> None:
    """2. Legacy telemetry.db lacking exchange_order_pnl is handled gracefully via _table_exists."""
    legacy_db = tmp_path / "legacy_telemetry.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.execute(
            """
            CREATE TABLE trade_fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                account_id TEXT NOT NULL,
                dry_run INTEGER NOT NULL,
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                strategy_id TEXT,
                intent_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                client_order_id TEXT,
                fill_role TEXT NOT NULL,
                side TEXT NOT NULL,
                direction TEXT NOT NULL,
                order_type TEXT,
                maker_taker TEXT,
                qty TEXT NOT NULL,
                contract_size TEXT NOT NULL DEFAULT '1',
                ref_price TEXT,
                fill_price TEXT NOT NULL,
                slippage_bps REAL,
                fee_cost TEXT NOT NULL DEFAULT '0',
                fee_currency TEXT,
                fee_quote TEXT NOT NULL DEFAULT '0',
                realized_pnl_gross TEXT,
                realized_pnl_net TEXT,
                order_latency_ms REAL,
                chase_attempts INTEGER DEFAULT 0,
                extra_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    now_ms = 1_700_000_100_000
    report = generate_review_report(
        ReviewConfig(
            window="7d",
            account_scope="all",
            dry_run=False,
            state_db=tmp_path / "missing_state.sqlite",
            telemetry_db=legacy_db,
            audit_db=tmp_path / "missing_audit.db",
            now_ms=now_ms,
        ),
        record_run=False,
    )
    ex_recon = report.sections["execution"]["exchange_pnl_reconciliation"]
    assert ex_recon["orders_count"] == 0
    assert ex_recon["status"] == "NO_DATA"


def test_review_exchange_pnl_reconciliation_alert_and_summary(tmp_path: Path) -> None:
    """3. Dual-track discrepancy exceeding threshold triggers ReviewAlert with max diff order ID."""
    tdb = tmp_path / "telemetry.db"
    now_ms = 1_700_000_500_000
    with TelemetryStore(tdb) as store:
        store.record_exchange_order_pnl(
            account_id="acc1",
            dry_run=False,
            exchange="okx",
            symbol="ETH/USDT:USDT",
            exchange_order_id="okx-ord-small",
            strategy_id="bbss_eth",
            cached_filled_qty=Decimal("1"),
            reported_realized_pnl=Decimal("20"),
            reported_fee_quote=Decimal("1"),
            reported_funding_quote=Decimal("0"),
            slippage_bps=Decimal("2.0"),
            local_net_pnl=Decimal("18.5"),
            source="my_trades",
            fetched_ts_ms=now_ms - 10_000,
        )
        store.record_exchange_order_pnl(
            account_id="acc1",
            dry_run=False,
            exchange="okx",
            symbol="BTC/USDT:USDT",
            exchange_order_id="okx-ord-big-diff",
            strategy_id="rbot_btc",
            cached_filled_qty=Decimal("0.5"),
            reported_realized_pnl=Decimal("100"),
            reported_fee_quote=Decimal("2"),
            reported_funding_quote=Decimal("-3"),
            slippage_bps=Decimal("6.0"),
            local_net_pnl=Decimal("80"),  # reported_net=95, diff=+15 (> WARN 5.0)
            source="my_trades",
            fetched_ts_ms=now_ms - 5_000,
        )

    report = generate_review_report(
        ReviewConfig(
            window="7d",
            account_scope="acc1",
            dry_run=False,
            state_db=tmp_path / "missing_state.sqlite",
            telemetry_db=tdb,
            audit_db=tmp_path / "missing_audit.db",
            now_ms=now_ms,
        ),
        record_run=False,
    )
    ex_recon = report.sections["execution"]["exchange_pnl_reconciliation"]
    assert ex_recon["orders_count"] == 2
    assert ex_recon["reconciled_count"] == 2
    assert ex_recon["max_diff_order_id"] == "okx-ord-big-diff"
    assert Decimal(ex_recon["cumulative_pnl_diff_quote"]) == Decimal("15.5")
    assert ex_recon["status"] == "WARN"
    assert ex_recon["avg_slippage_bps"] == 4.0

    matching_alerts = [
        a for a in report.alerts if a.metric == "exchange_pnl_reconciliation_diff_quote"
    ]
    assert len(matching_alerts) == 1
    assert matching_alerts[0].level == "WARN"
    assert "okx-ord-big-diff" in matching_alerts[0].message


@pytest.mark.asyncio
async def test_runner_bypass_records_exchange_pnl_without_touching_virtual_ledger(tmp_path: Path) -> None:
    """4. Runner _record_telemetry_fill bypass records exchange_order_pnl and NEVER mutates virtual_ledger."""
    state_db = tmp_path / "state.sqlite"
    tdb = tmp_path / "telemetry.db"
    store = IntentStore(state_db)
    tstore = TelemetryStore(tdb)
    vledger = PersistentVirtualLedger(state_path=tmp_path / 'vledger.json')
    vledger.record_fill = MagicMock(side_effect=AssertionError("virtual_ledger must never be mutated"))

    try:
        runner = ExecutionRunner(
            backend=DryRunBackend(),
            store=store,
            policy=AccountRiskPolicy(max_single_risk_quote=Decimal("1000"), max_daily_loss_quote=Decimal("3000"), max_open_positions=6),
            config=RunnerConfig(shadow_mode=False),
            account_id="acc_live",
            telemetry_store=tstore,
            virtual_ledger=vledger,
        )
        intent = TradeIntent(
            intent_id="intent-exit-1",
            exchange="binance",
            symbol="BTC/USDT:USDT",
            market_type=MarginMode.ISOLATED,
            direction=TradeDirection.LONG,
            execution_mode=ExecutionMode.BRACKET,
            stop_loss=Decimal("48000"),
            risk_budget_quote=Decimal("400"),
            max_notional_quote=Decimal("10000"),
            entry_price=Decimal("50000"),
            strategy_id="rbot_btc",
            account_id="acc_live",
            dry_run=False,
        )
        rec = IntentRecord(intent_id="intent-exit-1", intent=intent, status=IntentStatus.ACTIVE, suggested_qty=Decimal("0.2"), effective_leverage=Decimal("2"), filled_qty=Decimal("0.2"), account_id="acc_live", dry_run=False)
        exit_order = OrderResult(
            id="ex-ord-999",
            client_id="cid-exit-999",
            symbol="BTC/USDT:USDT",
            side="sell",
            order_type="limit",
            status=OrderStatus.CLOSED,
            amount=Decimal("0.2"),
            filled=Decimal("0.2"),
            remaining=Decimal("0"),
            price=Decimal("51000"),
            avg_price=Decimal("51000"),
            fee_cost=Decimal("2.0"),
            fee_currency="USDT",
            raw={"info": {"realizedPnl": "200.0", "fundingFee": "-1.5"}},
        )
        await runner._record_telemetry_fill(
            rec,
            exit_order,
            fill_role="TP",
            ref_price=Decimal("51000"),
            ts_ms=1_700_000_200_000,
            realized_pnl_gross=Decimal("200.0"),
        )

        # virtual_ledger was NOT called
        vledger.record_fill.assert_not_called()

        rows = tstore.query_exchange_order_pnl(account_id="acc_live", dry_run=False)
        assert len(rows) == 1
        assert rows[0]["exchange_order_id"] == "ex-ord-999"
        assert rows[0]["reported_realized_pnl"] == "200.0"
        assert rows[0]["reported_funding_quote"] == "-1.5"
        assert rows[0]["reported_net_pnl"] == "196.5"
        assert rows[0]["local_net_pnl"] == "198.0"
        assert rows[0]["pnl_diff_quote"] == "-1.5"

        # Entry fill must NOT write exchange_order_pnl
        entry_order = OrderResult(
            id="ex-ord-entry",
            client_id="cid-entry",
            symbol="BTC/USDT:USDT",
            side="buy",
            order_type="limit",
            status=OrderStatus.CLOSED,
            amount=Decimal("0.2"),
            filled=Decimal("0.2"),
            remaining=Decimal("0"),
            price=Decimal("50000"),
            avg_price=Decimal("50000"),
            raw={"info": {"realizedPnl": "0"}},
        )
        await runner._record_telemetry_fill(
            rec,
            entry_order,
            fill_role="ENTRY",
            ref_price=Decimal("50000"),
            ts_ms=1_700_000_100_000,
        )
        rows_after_entry = tstore.query_exchange_order_pnl(account_id="acc_live", dry_run=False)
        assert len(rows_after_entry) == 1
    finally:
        tstore.close()
        store.close()
