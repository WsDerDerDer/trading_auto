# -*- coding: utf-8 -*-
"""Unit & integration tests for P1-2 Telemetry & Review Microstructure Diagnostics.

Covers:
1. Idempotent incremental migration of legacy telemetry DBs, Decimal-as-TEXT storage,
   and UPSERT semantics for ``intent_execution_outcomes`` and ``fill_markouts``.
2. Fault-injection zero-interference (read-only DB / bad inputs never raise).
3. Intent-level execution funnel (``execution["intent_funnel"]``) via both explicit
   ``intent_execution_outcomes`` and inferred ``signal_evaluations`` + ``trade_fills``
   + ``audit_events`` fallback.
4. Pure Decimal direction-normalized 1m/5m Markout via injected ``markout_price_lookup``,
   persisted ``fill_markouts``, and graceful degradation to ``None`` / ``NO_DATA``.
5. Top-level ``go_no_go`` empirical gate: 4 hard prerequisite vetoes (``dry_run=0`` 30d,
   ``ENTRY >= 30``, zero unhealed incidents, ``p95_latency_sec <= 300s``), 4 trigger
   indicators with hit-count verdict (``GO`` / ``CONDITIONAL`` / ``NO_GO``), strict
   ``live`` / ``sandbox`` isolation, and Markdown / JSON rendering.
"""

from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import sqlite3
import stat
from typing import Any, Dict, Optional

import pytest

from exbot.review import (
    ReviewConfig,
    compute_markout_bps,
    generate_review_report,
)
from exbot.telemetry_store import TelemetryStore, _TABLE_META

DAY_MS = 86_400_000
TF_4H_MS = 14_400_000
BASE_NOW_MS = 1_765_000_000_000


def _init_audit_events_db(state_db: Path, events: list[dict[str, Any]]) -> None:
    conn = sqlite3.connect(str(state_db))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                account_id TEXT NOT NULL DEFAULT 'default',
                intent_id TEXT,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        for ev in events:
            conn.execute(
                """
                INSERT INTO audit_events (ts_ms, account_id, intent_id, event_type, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    int(ev["ts_ms"]),
                    str(ev.get("account_id", "acc_live")),
                    ev.get("intent_id"),
                    str(ev["event_type"]),
                    json.dumps(ev.get("payload", {})),
                ),
            )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Idempotent Migration, Decimal-as-TEXT & Exception Isolation
# ---------------------------------------------------------------------------


def test_legacy_db_idempotent_migration_and_decimal_text_storage(tmp_path: Path) -> None:
    """Legacy pre-P1-2 SQLite DB migrates cleanly without data loss; Decimal stored as TEXT."""
    db_path = tmp_path / "legacy_telemetry.db"

    # Build a minimal legacy trade_fills table lacking P1-2 markout columns and tables
    conn = sqlite3.connect(str(db_path))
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
                extra_json TEXT NOT NULL DEFAULT '{}',
                UNIQUE(account_id, order_id, fill_role)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO trade_fills (
                ts_ms, account_id, dry_run, exchange, symbol, strategy_id,
                intent_id, order_id, fill_role, side, direction, qty, fill_price
            ) VALUES (?, 'acc1', 0, 'binance', 'BTC/USDT:USDT', 'RBOT', 'i-old', 'o-old', 'ENTRY', 'buy', 'long', '0.5', '50000.12345678')
            """,
            (BASE_NOW_MS - 3600_000,),
        )
        conn.commit()
    finally:
        conn.close()

    assert "intent_execution_outcomes" in _TABLE_META
    assert "fill_markouts" in _TABLE_META

    with TelemetryStore(db_path) as store:
        # Legacy row preserved
        old_fills = store.query_trade_fills(account_id="acc1", dry_run=False)
        assert len(old_fills) == 1
        assert old_fills[0]["fill_price"] == "50000.12345678"

        # Querying lazy tables before any write returns [] cleanly
        assert store.list_intent_execution_outcomes(account_id="acc1") == []
        assert store.list_fill_markouts(account_id="acc1") == []

        # Idempotent schema creation
        assert store.ensure_microstructure_schema() is True
        assert store.ensure_microstructure_schema() is True

        # Upsert intent execution outcome with exact Decimal-as-TEXT
        assert (
            store.record_intent_execution_outcome(
                ts_ms=BASE_NOW_MS - 1000,
                account_id="acc1",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                intent_id="i-old",
                direction="long",
                signal_price=Decimal("50000.12345678"),
                limit_price=Decimal("49999.87654321"),
                outcome="partial_filled",
                chase_attempts=1,
                filled_qty=Decimal("0.25"),
                target_qty=Decimal("0.50"),
                detail="partial_first_pass",
            )
            is True
        )
        # Update same intent_id -> UPSERT replaces outcome & fill_ratio
        assert (
            store.record_intent_execution_outcome(
                ts_ms=BASE_NOW_MS - 500,
                account_id="acc1",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                intent_id="i-old",
                direction="long",
                outcome="filled",
                chase_attempts=2,
                filled_qty=Decimal("0.50"),
                target_qty=Decimal("0.50"),
            )
            is True
        )
        outcomes = store.list_intent_execution_outcomes(account_id="acc1", dry_run=False)
        assert len(outcomes) == 1
        assert outcomes[0]["outcome"] == "filled"
        assert outcomes[0]["chase_attempts"] == 2
        assert outcomes[0]["signal_price"] == "50000.12345678"
        assert outcomes[0]["filled_qty"] == "0.50"
        assert outcomes[0]["fill_ratio"] == pytest.approx(1.0)

        # Upsert 1m markout first, then 5m markout later -> COALESCE preserves 1m!
        assert (
            store.upsert_fill_markout(
                ts_ms=BASE_NOW_MS - 3600_000,
                account_id="acc1",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                intent_id="i-old",
                order_id="o-old",
                fill_role="ENTRY",
                side="buy",
                fill_price=Decimal("50000"),
                markout_1m_price=Decimal("50050"),
            )
            is True
        )
        assert (
            store.upsert_fill_markout(
                ts_ms=BASE_NOW_MS - 3600_000,
                account_id="acc1",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id="RBOT",
                intent_id="i-old",
                order_id="o-old",
                fill_role="ENTRY",
                side="buy",
                fill_price=Decimal("50000"),
                markout_5m_price=Decimal("50100"),
            )
            is True
        )
        markouts = store.list_fill_markouts(account_id="acc1", dry_run=False)
        assert len(markouts) == 1
        assert Decimal(markouts[0]["markout_1m_bps"]) == Decimal("10")
        assert Decimal(markouts[0]["markout_5m_bps"]) == Decimal("20")
        assert markouts[0]["markout_1m_price"] == "50050"
        assert markouts[0]["markout_5m_price"] == "50100"

        # Mirrored onto trade_fills columns
        refreshed_fills = store.query_trade_fills(account_id="acc1", dry_run=False)
        assert Decimal(refreshed_fills[0]["markout_1m_bps"]) == Decimal("10")
        assert Decimal(refreshed_fills[0]["markout_5m_bps"]) == Decimal("20")


def test_microstructure_store_exception_isolation_readonly_and_bad_params(tmp_path: Path) -> None:
    """Read-only DB and malformed inputs must return False/[] and never propagate exceptions."""
    ro_dir = tmp_path / "ro_state"
    ro_dir.mkdir(parents=True, exist_ok=True)
    ro_db = ro_dir / "telemetry.db"

    init_store = TelemetryStore(ro_db)
    init_store.close()
    conn = sqlite3.connect(str(ro_db))
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.close()

    os.chmod(ro_db, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)

    try:
        with TelemetryStore(ro_db) as store:
            # Invalid params never raise
            assert (
                store.record_intent_execution_outcome(
                    account_id="",
                    dry_run=False,
                    symbol="BTC/USDT:USDT",
                    intent_id="",
                    outcome="",
                )
                is False
            )
            assert (
                store.upsert_fill_markout(
                    account_id="acc1",
                    dry_run=False,
                    order_id="o-1",
                    symbol="BTC/USDT:USDT",
                    side="buy",
                    fill_price=Decimal("0"),
                )
                is False
            )

            # Read-only DB queries on non-existent lazy tables return [] safely
            assert store.list_intent_execution_outcomes() == []
            assert store.list_fill_markouts() == []

            # Writes on read-only DB return False (when non-root on POSIX) and never raise
            w1 = store.record_intent_execution_outcome(
                account_id="acc1",
                dry_run=False,
                symbol="BTC/USDT:USDT",
                intent_id="i-ro",
                outcome="filled",
            )
            w2 = store.upsert_fill_markout(
                account_id="acc1",
                dry_run=False,
                order_id="o-ro",
                symbol="BTC/USDT:USDT",
                side="buy",
                fill_price=Decimal("100"),
                markout_1m_price=Decimal("101"),
            )
            if os.name != "nt" and os.geteuid() != 0:
                assert w1 is False
                assert w2 is False
    finally:
        os.chmod(ro_dir, stat.S_IRWXU)
        os.chmod(ro_db, stat.S_IRUSR | stat.S_IWUSR)


# ---------------------------------------------------------------------------
# 2. Intent Execution Funnel (Explicit + Inferred Fallback)
# ---------------------------------------------------------------------------


def test_review_intent_funnel_explicit_outcomes_and_breakdown(tmp_path: Path) -> None:
    """Explicit intent_execution_outcomes computes first-order/chased/partial/missed rates."""
    tdb = tmp_path / "telemetry.db"
    ts = BASE_NOW_MS - DAY_MS

    with TelemetryStore(tdb) as store:
        rows = [
            # 2 first-order fills
            ("i-1", "RBOT", "filled", 0, "1", "1"),
            ("i-2", "RBOT", "filled", 0, "1", "1"),
            # 2 chased fills
            ("i-3", "RBOT", "filled", 2, "1", "1"),
            ("i-4", "BBSS", "filled", 3, "1", "1"),
            # 1 partial fill
            ("i-5", "BBSS", "partial_filled", 1, "0.4", "1"),
            # 1 OOB / terminated unfilled miss
            ("i-6", "RBOT", "oob_missed", 2, "0", "1"),
            # 1 expired / canceled miss
            ("i-7", "BBSS", "expired_missed", 1, "0", "1"),
        ]
        for idx, (iid, strat, out, ch, fq, tq) in enumerate(rows):
            store.record_intent_execution_outcome(
                ts_ms=ts + idx * 1000,
                account_id="acc_a",
                dry_run=False,
                exchange="binance",
                symbol="BTC/USDT:USDT",
                strategy_id=strat,
                intent_id=iid,
                outcome=out,
                chase_attempts=ch,
                filled_qty=fq,
                target_qty=tq,
            )

    report = generate_review_report(
        ReviewConfig(
            window="7d",
            account_scope="all",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
        ),
        record_run=False,
    )
    funnel = report.sections["execution"]["intent_funnel"]
    assert funnel["source"] == "intent_execution_outcomes"
    assert funnel["submitted_intents"] == 7
    assert funnel["first_order_filled_intents"] == 2
    assert funnel["chased_filled_intents"] == 2
    assert funnel["filled_intents"] == 4
    assert funnel["partial_filled_intents"] == 1
    assert funnel["entries_terminated_unfilled"] == 1
    assert funnel["missed_oob_intents"] == 1
    assert funnel["expired_canceled"] == 1
    assert funnel["missed_expired_intents"] == 1
    assert funnel["missed_intents"] == 2
    assert funnel["fill_rate_pct"] == pytest.approx((5 / 7) * 100.0, abs=0.02)
    assert funnel["missed_rate_pct"] == pytest.approx((2 / 7) * 100.0, abs=0.02)
    assert funnel["avg_chase_attempts"] == pytest.approx((0 + 0 + 2 + 3 + 1 + 2 + 1) / 7, abs=0.02)
    assert "acc_a" in funnel["by_account"]
    assert set(funnel["by_strategy"].keys()) == {"RBOT", "BBSS"}
    assert funnel["by_strategy"]["RBOT"]["submitted_intents"] == 4
    assert funnel["by_strategy"]["BBSS"]["submitted_intents"] == 3


def test_review_intent_funnel_inferred_from_signals_fills_and_audit_events(tmp_path: Path) -> None:
    """When intent_execution_outcomes is absent, funnel infers from signals, fills & audit_events."""
    tdb = tmp_path / "telemetry.db"
    sdb = tmp_path / "state.sqlite"
    ts = BASE_NOW_MS - DAY_MS

    with TelemetryStore(tdb) as store:
        for idx, iid in enumerate(("inf-1", "inf-2", "inf-3", "inf-4")):
            store.record_signal_evaluation(
                ts_ms=ts + idx * 1000,
                bar_ts_ms=ts + idx * 1000,
                account_id="acc_inf",
                dry_run=False,
                exchange="binance",
                symbol="ETH/USDT:USDT",
                strategy_id="RBOT",
                strategy_name="RBOT",
                exec_timeframe="4h",
                close_price="2000",
                status="submitted",
                intent_id=iid,
            )
        # inf-1: first-order fill (chase_attempts=0)
        store.record_trade_fill(
            ts_ms=ts + 2000,
            account_id="acc_inf",
            dry_run=False,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            strategy_id="RBOT",
            intent_id="inf-1",
            order_id="o-inf-1",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="1",
            fill_price="2000",
            chase_attempts=0,
        )
        # inf-2: chased fill (chase_attempts=2)
        store.record_trade_fill(
            ts_ms=ts + 3000,
            account_id="acc_inf",
            dry_run=False,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            strategy_id="RBOT",
            intent_id="inf-2",
            order_id="o-inf-2",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="1",
            fill_price="2001",
            chase_attempts=2,
        )

    _init_audit_events_db(
        sdb,
        [
            {
                "ts_ms": ts + 4000,
                "account_id": "acc_inf",
                "intent_id": "inf-3",
                "event_type": "entries_terminated_unfilled",
            },
            {
                "ts_ms": ts + 5000,
                "account_id": "acc_inf",
                "intent_id": "inf-4",
                "event_type": "expired_canceled",
            },
        ],
    )

    report = generate_review_report(
        ReviewConfig(
            window="7d",
            account_scope="all",
            dry_run=False,
            telemetry_db=tdb,
            state_db=sdb,
            audit_db=None,
            now_ms=BASE_NOW_MS,
        ),
        record_run=False,
    )
    funnel = report.sections["execution"]["intent_funnel"]
    assert funnel["source"] == "inferred"
    assert funnel["submitted_intents"] == 4
    assert funnel["first_order_filled_intents"] == 1
    assert funnel["chased_filled_intents"] == 1
    assert funnel["entries_terminated_unfilled"] == 1
    assert funnel["expired_canceled"] == 1
    assert funnel["missed_intents"] == 2
    assert funnel["fill_rate_pct"] == pytest.approx(50.0)
    assert funnel["missed_rate_pct"] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# 3. Direction-Normalized 1m / 5m Markout
# ---------------------------------------------------------------------------


def test_direction_normalized_markout_decimal_and_review_lookup(tmp_path: Path) -> None:
    """Verify buy/sell sign normalization, Decimal precision, offline lookup & graceful None."""
    # Buy: future > fill -> positive; future < fill -> negative (adverse selection)
    assert compute_markout_bps("buy", Decimal("2000"), Decimal("2004")) == Decimal("20")
    assert compute_markout_bps("buy", Decimal("2000"), Decimal("1996")) == Decimal("-20")
    # Sell: future < fill -> positive; future > fill -> negative (adverse selection)
    assert compute_markout_bps("sell", Decimal("2000"), Decimal("1994")) == Decimal("30")
    assert compute_markout_bps("sell", Decimal("2000"), Decimal("2002")) == Decimal("-10")
    # Invalid inputs -> None
    assert compute_markout_bps("buy", Decimal("0"), Decimal("100")) is None
    assert compute_markout_bps("unknown", Decimal("100"), Decimal("101")) is None

    tdb = tmp_path / "telemetry.db"
    t0 = BASE_NOW_MS - 3600_000
    with TelemetryStore(tdb) as store:
        # Fill 1: ENTRY buy @ 2000 -> +1m=2004 (+20bp), +5m=2010 (+50bp)
        store.record_trade_fill(
            ts_ms=t0,
            account_id="acc_m",
            dry_run=False,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            strategy_id="RBOT",
            intent_id="i-m1",
            order_id="o-m1",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="1",
            fill_price="2000",
        )
        # Fill 2: ENTRY sell @ 2000 -> +1m=2002 (-10bp adverse), +5m=1998 (+10bp)
        store.record_trade_fill(
            ts_ms=t0 + 600_000,
            account_id="acc_m",
            dry_run=False,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            strategy_id="RBOT",
            intent_id="i-m2",
            order_id="o-m2",
            fill_role="ENTRY",
            side="sell",
            direction="short",
            qty="1",
            fill_price="2000",
        )
        # Fill 3: EXIT sell @ 2010 -> +1m=2010 (0bp), +5m=2014 (-19.9005bp adverse)
        store.record_trade_fill(
            ts_ms=t0 + 1_200_000,
            account_id="acc_m",
            dry_run=False,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            strategy_id="RBOT",
            intent_id="i-m1",
            order_id="o-m3",
            fill_role="TP",
            side="sell",
            direction="long",
            qty="1",
            fill_price="2010",
        )

    price_table: Dict[int, Decimal] = {
        t0 + 60_000: Decimal("2004"),
        t0 + 300_000: Decimal("2010"),
        t0 + 600_000 + 60_000: Decimal("2002"),
        t0 + 600_000 + 300_000: Decimal("1998"),
        t0 + 1_200_000 + 60_000: Decimal("2010"),
        t0 + 1_200_000 + 300_000: Decimal("2014"),
    }

    def _lookup(symbol: str, target_ts_ms: int) -> Optional[Decimal]:
        return price_table.get(target_ts_ms)

    report = generate_review_report(
        ReviewConfig(
            window="7d",
            account_scope="all",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            markout_price_lookup=_lookup,
        ),
        record_run=False,
    )
    mk = report.sections["execution"]["markout"]
    assert mk["status"] == "OK"
    assert mk["markout_1m_bps"]["samples"] == 3
    # (20 + (-10) + 0) / 3 = 3.333...
    assert mk["markout_1m_bps"]["mean_bps"] == pytest.approx(10.0 / 3.0, abs=0.01)
    assert mk["markout_1m_bps"]["median_bps"] == pytest.approx(0.0)
    assert mk["markout_1m_bps"]["adverse_count"] == 1
    assert mk["markout_1m_bps"]["adverse_ratio_pct"] == pytest.approx(33.33, abs=0.05)

    assert mk["by_role_group"]["ENTRY"]["markout_1m_bps"]["samples"] == 2
    assert mk["by_role_group"]["ENTRY"]["markout_1m_bps"]["mean_bps"] == pytest.approx(5.0)
    assert mk["by_role_group"]["EXIT"]["markout_1m_bps"]["samples"] == 1
    assert mk["by_role_group"]["EXIT"]["markout_5m_bps"]["adverse_count"] == 1

    # Without lookup and without persisted markouts -> graceful None / NO_DATA
    def _exploding_lookup(symbol: str, target_ts_ms: int) -> Optional[Decimal]:
        raise RuntimeError("offline feed unavailable")

    report_no_data = generate_review_report(
        ReviewConfig(
            window="7d",
            account_scope="all",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            markout_price_lookup=_exploding_lookup,
        ),
        record_run=False,
    )
    mk_none = report_no_data.sections["execution"]["markout"]
    assert mk_none["status"] == "NO_DATA"
    assert mk_none["markout_1m_bps"]["mean_bps"] is None
    assert mk_none["markout_5m_bps"]["mean_bps"] is None


# ---------------------------------------------------------------------------
# 4. Go / No-Go Empirical Gate: Hard Prerequisites, Trigger Hit-Count & Isolation
# ---------------------------------------------------------------------------


def _seed_30d_live_dataset(
    tdb: Path,
    *,
    entry_count: int = 30,
    dry_run: bool = False,
    maker_ratio_maker_count: int = 27,
    fill_price: str = "2001",
    ref_close: str = "2000",
    latency_sec: int = 30,
    missed_extra: int = 0,
) -> tuple[Any, Any]:
    """Populate a clean 30d dataset returning (signal_bar_lookup, markout_price_lookup)."""
    bar_close_map: Dict[int, Decimal] = {}
    with TelemetryStore(tdb) as store:
        for i in range(entry_count):
            bar_close_ts = BASE_NOW_MS - (entry_count - i) * TF_4H_MS
            fill_ts = bar_close_ts + latency_sec * 1000
            bar_close_map[fill_ts] = (Decimal(ref_close), bar_close_ts)  # type: ignore[assignment]
            mt = "maker" if i < maker_ratio_maker_count else "taker"
            iid = f"intent-{i:03d}"
            store.record_trade_fill(
                ts_ms=fill_ts,
                account_id="acc_live",
                dry_run=dry_run,
                exchange="binance",
                symbol="ETH/USDT:USDT",
                strategy_id="RBOT",
                intent_id=iid,
                order_id=f"ord-{i:03d}",
                fill_role="ENTRY",
                side="buy",
                direction="long",
                maker_taker=mt,
                qty="1",
                ref_price=ref_close,
                fill_price=fill_price,
                slippage_bps=5.0,
            )
            store.record_intent_execution_outcome(
                ts_ms=fill_ts,
                account_id="acc_live",
                dry_run=dry_run,
                exchange="binance",
                symbol="ETH/USDT:USDT",
                strategy_id="RBOT",
                intent_id=iid,
                outcome="filled",
                chase_attempts=0,
                filled_qty="1",
                target_qty="1",
            )
        for m in range(missed_extra):
            store.record_intent_execution_outcome(
                ts_ms=BASE_NOW_MS - (m + 1) * 60_000,
                account_id="acc_live",
                dry_run=dry_run,
                exchange="binance",
                symbol="ETH/USDT:USDT",
                strategy_id="RBOT",
                intent_id=f"intent-miss-{m:03d}",
                outcome="expired_missed",
                chase_attempts=2,
                filled_qty="0",
                target_qty="1",
            )

    def _sig_lookup(symbol: str, fill_ts_ms: int, timeframe_ms: int) -> Any:
        return bar_close_map.get(fill_ts_ms)

    def _mk_lookup_good(symbol: str, target_ts_ms: int) -> Optional[Decimal]:
        return Decimal("2003")  # +10 bps favorable for buy @ 2001

    return _sig_lookup, _mk_lookup_good


def test_gonogo_hard_prerequisite_vetoes(tmp_path: Path) -> None:
    """Each of the 4 hard prerequisites independently vetoes GO -> NO_GO."""
    # 1. Window < 30d
    tdb1 = tmp_path / "t1.db"
    sig_lk, mk_lk = _seed_30d_live_dataset(tdb1, entry_count=30)
    r_short = generate_review_report(
        ReviewConfig(
            window="7d",
            dry_run=False,
            telemetry_db=tdb1,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_lk,
            markout_price_lookup=mk_lk,
        ),
        record_run=False,
    )
    g1 = r_short.sections["go_no_go"]
    assert g1["verdict"] == "NO_GO"
    assert "live_30d_window" in g1["failed_prerequisites"]

    # 2. Sandbox mode (dry_run=True) even with 30d and 30 fills -> NO_GO
    tdb2 = tmp_path / "t2.db"
    sig_lk2, mk_lk2 = _seed_30d_live_dataset(tdb2, entry_count=30, dry_run=True)
    r_sb = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=True,
            telemetry_db=tdb2,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_lk2,
            markout_price_lookup=mk_lk2,
        ),
        record_run=False,
    )
    assert r_sb.sections["go_no_go"]["verdict"] == "NO_GO"
    assert "live_30d_window" in r_sb.sections["go_no_go"]["failed_prerequisites"]

    # 3. ENTRY < 30 fills -> NO_GO
    tdb3 = tmp_path / "t3.db"
    sig_lk3, mk_lk3 = _seed_30d_live_dataset(tdb3, entry_count=12)
    r_few = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=False,
            telemetry_db=tdb3,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_lk3,
            markout_price_lookup=mk_lk3,
        ),
        record_run=False,
    )
    assert r_few.sections["go_no_go"]["verdict"] == "NO_GO"
    assert "min_entry_fills" in r_few.sections["go_no_go"]["failed_prerequisites"]

    # 4. Unhealed incident -> NO_GO
    sdb4 = tmp_path / "state4.sqlite"
    _init_audit_events_db(
        sdb4,
        [
            {
                "ts_ms": BASE_NOW_MS - DAY_MS,
                "account_id": "acc_live",
                "intent_id": "intent-001",
                "event_type": "missing_stop_loss_heal_failed",
            }
        ],
    )
    r_inc = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=False,
            telemetry_db=tdb1,
            state_db=sdb4,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_lk,
            markout_price_lookup=mk_lk,
        ),
        record_run=False,
    )
    assert r_inc.sections["go_no_go"]["verdict"] == "NO_GO"
    assert "zero_unhealed_incidents" in r_inc.sections["go_no_go"]["failed_prerequisites"]

    # 5. p95_latency_sec > 300s -> NO_GO
    tdb5 = tmp_path / "t5.db"
    sig_lk5, mk_lk5 = _seed_30d_live_dataset(tdb5, entry_count=30, latency_sec=420)
    r_lat = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=False,
            telemetry_db=tdb5,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_lk5,
            markout_price_lookup=mk_lk5,
        ),
        record_run=False,
    )
    assert r_lat.sections["go_no_go"]["verdict"] == "NO_GO"
    assert "p95_latency_sla" in r_lat.sections["go_no_go"]["failed_prerequisites"]


def test_gonogo_trigger_hit_counts_markdown_and_live_sandbox_isolation(tmp_path: Path) -> None:
    """Verify GO (0 hits), CONDITIONAL (1 hit), NO_GO (>=2 hits), Markdown & live/sandbox split."""
    # Case A: 0 triggers hit -> GO
    tdb_go = tmp_path / "go.db"
    sig_lk, mk_lk = _seed_30d_live_dataset(
        tdb_go,
        entry_count=30,
        maker_ratio_maker_count=27,  # 90% maker
        fill_price="2001",  # +5 bps slippage (<25 bps)
        ref_close="2000",
        latency_sec=30,  # <= 300s
        missed_extra=2,  # 2/32 = 6.25% (<15%)
    )
    # Also inject a sandbox row into the same DB to verify strict live/sandbox isolation
    with TelemetryStore(tdb_go) as store:
        store.record_trade_fill(
            ts_ms=BASE_NOW_MS - DAY_MS,
            account_id="acc_live",
            dry_run=True,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            strategy_id="RBOT",
            intent_id="sb-1",
            order_id="sb-o-1",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            maker_taker="taker",
            qty="1",
            fill_price="2100",
        )

    rep_go = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=None,  # test multi-mode isolation
            telemetry_db=tdb_go,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_lk,
            markout_price_lookup=mk_lk,
        ),
        record_run=True,
    )
    assert rep_go.sections["go_no_go"]["verdict"] == "GO"
    assert rep_go.sections["go_no_go"]["prerequisites_passed"] is True
    assert rep_go.sections["go_no_go"]["triggered_count"] == 0
    assert rep_go.sections["by_dry_run"]["live"]["go_no_go"]["verdict"] == "GO"
    assert rep_go.sections["by_dry_run"]["sandbox"]["go_no_go"]["verdict"] == "NO_GO"
    assert "live_30d_window" in rep_go.sections["by_dry_run"]["sandbox"]["go_no_go"]["failed_prerequisites"]

    # Markdown renders Go/No-Go, intent_funnel, and markout tables
    assert "Go / No-Go 放量实证门禁裁决" in rep_go.markdown
    assert "intent_funnel" in rep_go.markdown
    assert "离线 1m / 5m 方向归一化 Markout" in rep_go.markdown
    # JSON serialization strictly valid (no NaN/Infinity)
    encoded = json.dumps(rep_go.to_dict(), allow_nan=False)
    assert '"verdict": "GO"' in encoded

    # Case B: 1 trigger hit (missed_rate_pct > 15%) -> CONDITIONAL
    tdb_cond = tmp_path / "cond.db"
    sig_c, mk_c = _seed_30d_live_dataset(
        tdb_cond,
        entry_count=30,
        maker_ratio_maker_count=27,
        fill_price="2001",
        ref_close="2000",
        latency_sec=30,
        missed_extra=10,  # 10/40 = 25% > 15% -> 1 trigger hit
    )
    rep_cond = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=False,
            telemetry_db=tdb_cond,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_c,
            markout_price_lookup=mk_c,
        ),
        record_run=False,
    )
    assert rep_cond.sections["go_no_go"]["verdict"] == "CONDITIONAL"
    assert rep_cond.sections["go_no_go"]["triggered_count"] == 1
    assert rep_cond.sections["go_no_go"]["triggered_metrics"] == ["intent_missed_rate_pct"]

    # Case C: >= 2 triggers hit (slippage > 25bp + maker < 70% + adverse markout < -5bp) -> NO_GO
    tdb_nogo = tmp_path / "nogo.db"
    sig_n, _ = _seed_30d_live_dataset(
        tdb_nogo,
        entry_count=30,
        maker_ratio_maker_count=10,  # 33.3% < 70% -> trigger 1
        fill_price="2010",  # +50 bps > 25 bps -> trigger 2
        ref_close="2000",
        latency_sec=30,
        missed_extra=0,
    )

    def _mk_adverse(symbol: str, target_ts_ms: int) -> Optional[Decimal]:
        return Decimal("2000")  # buy @ 2010 -> future 2000 -> -49.75 bps (< -5 bps) -> trigger 3

    rep_nogo = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=False,
            telemetry_db=tdb_nogo,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_n,
            markout_price_lookup=_mk_adverse,
        ),
        record_run=False,
    )
    g_nogo = rep_nogo.sections["go_no_go"]
    assert g_nogo["prerequisites_passed"] is True
    assert g_nogo["verdict"] == "NO_GO"
    assert g_nogo["triggered_count"] == 3
    assert set(g_nogo["triggered_metrics"]) == {
        "signal_bar_slippage_p95_bps",
        "maker_fill_ratio_pct",
        "markout_adverse_selection_bps",
    }


def test_review_empty_db_degrades_gracefully(tmp_path: Path) -> None:
    """Empty telemetry DB produces valid report with None markout/funnel rates and NO_GO."""
    tdb = tmp_path / "empty.db"
    with TelemetryStore(tdb):
        pass

    report = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
        ),
        record_run=False,
    )
    assert report.sections["execution"]["intent_funnel"]["submitted_intents"] == 0
    assert report.sections["execution"]["intent_funnel"]["missed_rate_pct"] is None
    assert report.sections["execution"]["markout"]["status"] == "NO_DATA"
    assert report.sections["execution"]["markout"]["markout_1m_bps"]["mean_bps"] is None
    assert report.sections["go_no_go"]["verdict"] == "NO_GO"
    json.dumps(report.to_dict(), allow_nan=False)


def test_gonogo_critical_alert_vetoes_even_with_zero_unhealed_incidents(tmp_path: Path) -> None:
    """Any CRITICAL alert (even with self_heal_failed_or_manual_count == 0) must hard-veto to NO_GO."""
    tdb = tmp_path / "crit_veto.db"
    sig_lk, mk_lk = _seed_30d_live_dataset(
        tdb,
        entry_count=30,
        maker_ratio_maker_count=27,
        fill_price="2001",
        ref_close="2000",
        latency_sec=30,
        missed_extra=0,
    )
    # Inject a non-incident CRITICAL alert (rate_limit_429_total = 10 > 5)
    with TelemetryStore(tdb) as store:
        store.record_system_health_sample(
            ts_ms=BASE_NOW_MS - DAY_MS,
            account_id="acc_live",
            exchange="binance",
            rate_limit_429_delta=10,
            loop_duration_ms=100.0,
        )

    report = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_lk,
            markout_price_lookup=mk_lk,
        ),
        record_run=False,
    )
    g = report.sections["go_no_go"]
    assert g["unhealed_incidents_count"] == 0
    assert g["criticals_count"] >= 1
    assert g["prerequisites_passed"] is False
    assert g["verdict"] == "NO_GO"
    assert "zero_critical_alerts" in g["failed_prerequisites"]
    assert "zero_unhealed_incidents" not in g["failed_prerequisites"]


def test_gonogo_5m_adverse_markout_not_masked_by_benign_1m_markout(tmp_path: Path) -> None:
    """Benign 1m markout (-1.0 bp) must NOT mask severe 5m adverse markout (-12.0 bp)."""
    tdb = tmp_path / "m5_adverse.db"
    sig_lk, _ = _seed_30d_live_dataset(
        tdb,
        entry_count=30,
        maker_ratio_maker_count=27,
        fill_price="2000",
        ref_close="2000",
        latency_sec=30,
        missed_extra=0,
    )

    # Record exact fill timestamps so lookup distinguishes +1m vs +5m deterministically
    with TelemetryStore(tdb) as store:
        fill_ts_set = {int(f["ts_ms"]) for f in store.query_trade_fills(dry_run=False)}

    def _mk_lookup_1m_ok_5m_bad(symbol: str, target_ts_ms: int) -> Optional[Decimal]:
        if (target_ts_ms - 60_000) in fill_ts_set:
            return Decimal("1999.80")  # (1999.80 - 2000) / 2000 * 10000 = -1.0 bp
        if (target_ts_ms - 300_000) in fill_ts_set:
            return Decimal("1997.60")  # (1997.60 - 2000) / 2000 * 10000 = -12.0 bp
        return None

    report = generate_review_report(
        ReviewConfig(
            window="30d",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=BASE_NOW_MS,
            signal_bar_lookup=sig_lk,
            markout_price_lookup=_mk_lookup_1m_ok_5m_bad,
        ),
        record_run=False,
    )
    g = report.sections["go_no_go"]
    assert g["prerequisites_passed"] is True
    assert g["verdict"] == "CONDITIONAL"
    assert g["triggered_count"] == 1
    assert g["triggered_metrics"] == ["markout_adverse_selection_bps"]

    mk_check = next(c for c in g["trigger_checks"] if c["id"] == "markout_adverse_selection_bps")
    assert mk_check["triggered"] is True
    assert mk_check["triggered_horizon"] == "5m"
    assert mk_check["observed"] == pytest.approx(-12.0, abs=0.02)
    assert mk_check["observed_by_horizon"]["1m"] == pytest.approx(-1.0, abs=0.02)
    assert mk_check["observed_by_horizon"]["5m"] == pytest.approx(-12.0, abs=0.02)
    assert "5m" in mk_check["observed_display"]
