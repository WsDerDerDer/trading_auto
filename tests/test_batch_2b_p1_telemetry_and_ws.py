# -*- coding: utf-8 -*-
"""Batch 2B (P1-05, P1-06 & P1-08 supervisor side) targeted unit tests."""

from __future__ import annotations

import asyncio
import sys
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional
from unittest.mock import MagicMock

import pytest

from exbot.review import (
    ReviewAlert,
    _build_execution_section,
    _build_model_section,
    _open_readonly_sqlite,
    generate_review_report,
    ReviewConfig,
)
from exbot.supervisor import AccountContext, MultiAccountSupervisor
from exbot.telemetry_store import TelemetryStore
from exbot.ws_state import PrivateAccountWsBridge, PublicMarketWsPool, WsStateBridge
from exexec.exchanges import (
    BinanceAdapter,
    DualLayerRateLimiter,
    GridRateLimitError,
    OkxAdapter,
    Secrets,
)
from exexec.exchanges.common import parse_fill, quantize_order
from exexec.models import (
    MarginMode,
    MarketPrecision,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Side,
    Ticker,
)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _make_exchange_cfg(name: str, *, symbol: str = "BTC/USDT:USDT", default_type: Optional[str] = None) -> Any:
    return SimpleNamespace(
        name=name,
        market=SimpleNamespace(symbol=symbol, margin_mode=MarginMode.ISOLATED, leverage=3),
        default_type=default_type,
        fallback="none",
        timeout_ms=5000,
        enable_rate_limit=False,
        proxies=None,
    )


# ===========================================================================
# P1-05: TelemetryStore, Review & Supervisor
# ===========================================================================


def test_p1_05_auto_vacuum_incremental_and_wal_truncate(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry.db"
    with TelemetryStore(db_path) as store:
        conn = sqlite3.connect(str(db_path))
        try:
            auto_vac = conn.execute("PRAGMA auto_vacuum;").fetchone()[0]
            assert int(auto_vac) == 2  # 2 == INCREMENTAL
        finally:
            conn.close()

        assert store.incremental_vacuum(pages=200) is True
        assert store.wal_checkpoint(mode="TRUNCATE") is True


def test_p1_05_idempotent_migration_on_legacy_db(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_telemetry.db"
    # Create legacy schema without trade_id, strategy_id, allocation_weight, account_transfers
    conn = sqlite3.connect(str(db_path))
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
        CREATE TABLE funding_payments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_ms INTEGER NOT NULL,
            account_id TEXT NOT NULL,
            dry_run INTEGER NOT NULL,
            exchange TEXT NOT NULL,
            symbol TEXT NOT NULL,
            exchange_bill_id TEXT NOT NULL,
            funding_rate TEXT,
            position_notional TEXT,
            payment_quote TEXT NOT NULL,
            currency TEXT NOT NULL DEFAULT 'USDT',
            source TEXT NOT NULL,
            raw_json TEXT NOT NULL DEFAULT '{}',
            UNIQUE(account_id, exchange, exchange_bill_id)
        )
        """
    )
    conn.commit()
    conn.close()

    # Opening via TelemetryStore must idempotently migrate columns and table
    with TelemetryStore(db_path) as store:
        assert store.record_account_transfer(
            transfer_id="tr_001",
            account_id="acc1",
            asset="USDT",
            amount=Decimal("5000"),
            direction="deposit",
            ts_ms=1_700_000_000_000,
        )
        transfers = store.list_account_transfers(account_id="acc1")
        assert len(transfers) == 1
        assert transfers[0]["amount"] == "5000"

    conn = sqlite3.connect(str(db_path))
    try:
        fill_cols = {r[1] for r in conn.execute("PRAGMA table_info(trade_fills)").fetchall()}
        fund_cols = {r[1] for r in conn.execute("PRAGMA table_info(funding_payments)").fetchall()}
        assert "trade_id" in fill_cols
        assert "strategy_id" in fund_cols
        assert "allocation_weight" in fund_cols
    finally:
        conn.close()


def test_p1_05_record_trade_fill_partial_incremental_upsert_and_trade_id_dedup(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry_fills.db"
    with TelemetryStore(db_path) as store:
        base_kwargs = dict(
            ts_ms=1_700_000_000_000,
            account_id="acc1",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            strategy_id="TREND_A",
            intent_id="intent_1",
            order_id="ord_1",
            fill_role="EXIT_TP",
            side="sell",
            direction="long",
        )
        # 1. Initial partial fill: 0.3
        assert store.record_trade_fill(
            **base_kwargs,
            qty=Decimal("0.3"),
            fill_price=Decimal("60000"),
            fee_quote=Decimal("1.8"),
            realized_pnl_gross=Decimal("30"),
            realized_pnl_net=Decimal("28.2"),
            trade_id="t_1",
        )
        # 2. Same trade_id duplicate must be ignored even if payload differs
        assert store.record_trade_fill(
            **base_kwargs,
            qty=Decimal("0.9"),
            fill_price=Decimal("61000"),
            fee_quote=Decimal("5.4"),
            realized_pnl_gross=Decimal("90"),
            realized_pnl_net=Decimal("84.6"),
            trade_id="t_1",
        )
        rows = store.query_trade_fills(account_id="acc1")
        assert len(rows) == 1
        assert Decimal(rows[0]["qty"]) == Decimal("0.3")

        # 3. Subsequent partial fill increment (new trade_id, larger cumulative qty 1.0) updates row
        assert store.record_trade_fill(
            **{**base_kwargs, "ts_ms": 1_700_000_005_000},
            qty=Decimal("1.0"),
            fill_price=Decimal("60500"),
            fee_quote=Decimal("6.05"),
            realized_pnl_gross=Decimal("120"),
            realized_pnl_net=Decimal("113.95"),
            trade_id="t_2",
        )
        rows = store.query_trade_fills(account_id="acc1")
        assert len(rows) == 1
        assert Decimal(rows[0]["qty"]) == Decimal("1.0")
        assert Decimal(rows[0]["fill_price"]) == Decimal("60500")
        assert Decimal(rows[0]["fee_quote"]) == Decimal("6.05")
        assert Decimal(rows[0]["realized_pnl_net"]) == Decimal("113.95")
        assert rows[0]["trade_id"] == "t_2"

        # 4. Out-of-order smaller qty (0.5 < 1.0) must NOT regress cumulative fill
        assert store.record_trade_fill(
            **{**base_kwargs, "ts_ms": 1_700_000_006_000},
            qty=Decimal("0.5"),
            fill_price=Decimal("59000"),
            fee_quote=Decimal("2.95"),
            realized_pnl_gross=Decimal("50"),
            realized_pnl_net=Decimal("47.05"),
            trade_id="t_stale",
        )
        rows = store.query_trade_fills(account_id="acc1")
        assert len(rows) == 1
        assert Decimal(rows[0]["qty"]) == Decimal("1.0")
        assert Decimal(rows[0]["realized_pnl_net"]) == Decimal("113.95")


def test_p1_05_open_readonly_sqlite_fallback_enforces_query_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ro_test.db"
    with TelemetryStore(db_path):
        pass

    real_connect = sqlite3.connect

    def _connect_fail_uri(dsn: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        if kwargs.get("uri"):
            raise sqlite3.OperationalError("simulated uri mode failure")
        return real_connect(dsn, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", _connect_fail_uri)
    conn = _open_readonly_sqlite(db_path)
    assert conn is not None
    try:
        query_only = conn.execute("PRAGMA query_only;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert int(query_only) == 1
        assert int(busy_timeout) == 5000
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES ('x', 'y')"
            )
    finally:
        conn.close()


def test_p1_05_review_funding_in_model_section_and_transfer_deduction_in_recon() -> None:
    t0 = 1_700_000_000_000
    t1 = t0 + 86_400_000

    # Two strategies: STRAT_A wins +100, loses -40; STRAT_B wins +50
    fills = [
        {
            "id": 1, "ts_ms": t0 + 10_000, "account_id": "acc1", "dry_run": 0,
            "symbol": "BTC/USDT:USDT", "strategy_id": "STRAT_A", "intent_id": "i1",
            "fill_role": "EXIT_TP", "realized_pnl_gross": "105", "fee_quote": "5", "realized_pnl_net": "100",
        },
        {
            "id": 2, "ts_ms": t0 + 20_000, "account_id": "acc1", "dry_run": 0,
            "symbol": "BTC/USDT:USDT", "strategy_id": "STRAT_A", "intent_id": "i2",
            "fill_role": "EXIT_SL", "realized_pnl_gross": "-35", "fee_quote": "5", "realized_pnl_net": "-40",
        },
        {
            "id": 3, "ts_ms": t0 + 30_000, "account_id": "acc1", "dry_run": 0,
            "symbol": "BTC/USDT:USDT", "strategy_id": "STRAT_B", "intent_id": "i3",
            "fill_role": "EXIT_TP", "realized_pnl_gross": "52", "fee_quote": "2", "realized_pnl_net": "50",
        },
    ]
    # Funding: -10 directly to STRAT_A, and -20 unallocated split 75%/25% via regime_history -> -15 STRAT_A, -5 STRAT_B
    funding = [
        {
            "id": 1, "ts_ms": t0 + 15_000, "account_id": "acc1", "dry_run": 0,
            "symbol": "BTC/USDT:USDT", "payment_quote": "-10", "strategy_id": "STRAT_A",
        },
        {
            "id": 2, "ts_ms": t0 + 25_000, "account_id": "acc1", "dry_run": 0,
            "symbol": "BTC/USDT:USDT", "payment_quote": "-20", "strategy_id": "",
        },
    ]
    regime = [
        {
            "ts_ms": t0 + 5_000, "account_id": "acc1", "symbol": "BTC/USDT:USDT",
            "strategy_weights_json": json.dumps({"STRAT_A": "0.75", "STRAT_B": "0.25"}),
        }
    ]
    # Equity snapshots: start 10000, deposit +5000, realized_gross=(105-35+52)=122, fee=12, funding=-30 => net trading +80
    # End equity = 10000 + 5000 + 80 = 15080
    snaps = [
        {"utc_date": "2026-01-01", "account_id": "acc1", "dry_run": 0, "ts_ms": t0, "equity_quote": "10000", "unrealized_pnl_quote": "0"},
        {"utc_date": "2026-01-02", "account_id": "acc1", "dry_run": 0, "ts_ms": t1, "equity_quote": "15080", "unrealized_pnl_quote": "0"},
    ]
    transfers = [
        {"transfer_id": "dep1", "account_id": "acc1", "asset": "USDT", "amount": "5000", "direction": "deposit", "ts_ms": t0 + 50_000},
    ]

    alerts: List[ReviewAlert] = []
    exec_sec = _build_execution_section(
        trade_fills=fills,
        funding_payments=funding,
        daily_snapshots=snaps,
        audit_events=[],
        alerts=alerts,
        account_transfers=transfers,
    )
    recon = exec_sec["equity_reconciliation"][0]
    assert recon["status"] == "OK"
    assert Decimal(recon["net_transfer_quote"]) == Decimal("5000")
    assert Decimal(recon["discrepancy_quote"]) == Decimal("0")
    assert not any(a.metric == "equity_reconciliation_discrepancy_pct" for a in alerts)

    model_alerts: List[ReviewAlert] = []
    model_sec = _build_model_section(
        trade_fills=fills,
        daily_snapshots=snaps,
        regime_history=regime,
        signal_evaluations=[],
        self_audit_events=[],
        window_ms=86_400_000,
        account_scope="acc1",
        alerts=model_alerts,
        funding_payments=funding,
    )
    # STRAT_A: trades net = 60, funding = -10 + -15 = -25 => total_net = 35; PF = 100 / (40 + 25) = 1.538
    strat_a = model_sec["performance"]["by_strategy"]["STRAT_A"]
    assert Decimal(strat_a["total_funding_quote"]) == Decimal("-25")
    assert Decimal(strat_a["total_net_pnl"]) == Decimal("35")
    assert strat_a["profit_factor"] == pytest.approx(100.0 / 65.0, rel=1e-2)

    # STRAT_B: trades net = 50, funding = -5 => total_net = 45
    strat_b = model_sec["performance"]["by_strategy"]["STRAT_B"]
    assert Decimal(strat_b["total_funding_quote"]) == Decimal("-5")
    assert Decimal(strat_b["total_net_pnl"]) == Decimal("45")

    # Portfolio: trades net = 110, funding = -30 => total_net = 80
    port = model_sec["performance"]["portfolio"]
    assert Decimal(port["total_funding_quote"]) == Decimal("-30")
    assert Decimal(port["total_net_pnl"]) == Decimal("80")


def test_p1_05_and_p1_08_supervisor_funding_allocation_maintenance_and_allocator(tmp_path: Path) -> None:
    tstore = TelemetryStore(tmp_path / "sup_telemetry.db")
    vac_calls: List[int] = []
    wal_modes: List[str] = []
    orig_vac = tstore.incremental_vacuum
    orig_wal = tstore.wal_checkpoint

    def _spy_vac(pages: int = 200) -> bool:
        vac_calls.append(pages)
        return orig_vac(pages=pages)

    def _spy_wal(mode: str = "PASSIVE") -> bool:
        wal_modes.append(mode)
        return orig_wal(mode=mode)

    tstore.incremental_vacuum = _spy_vac  # type: ignore[method-assign]
    tstore.wal_checkpoint = _spy_wal  # type: ignore[method-assign]

    # Build minimal supervisor with dummy store & account context
    dummy_store = SimpleNamespace(db_path=":memory:", list_intents=lambda account_id=None: [])
    recorded_alloc_calls: List[Dict[str, Any]] = []

    class _DummyAllocator:
        enabled = True

        def record_sleeve_daily_pnl(self, date_str: str, **kwargs: Any) -> None:
            recorded_alloc_calls.append({"date": date_str, **kwargs})

        def refresh_if_due(self, ts_ms: int, persist: bool = True) -> None:
            pass

    vl = SimpleNamespace(
        total_equity=Decimal("10000"),
        positions={
            "s1": SimpleNamespace(is_open=True, symbol="BTC/USDT:USDT", strategy_id="STRAT_A", qty=Decimal("0.75"), entry_price=Decimal("60000")),
            "s2": SimpleNamespace(is_open=True, symbol="BTC/USDT:USDT", strategy_id="STRAT_B", qty=Decimal("0.25"), entry_price=Decimal("60000")),
        },
    )

    async def _fake_fetch_funding(since_ms: Optional[int] = None) -> List[Dict[str, Any]]:
        return [
            {
                "exchange_bill_id": "bill_999",
                "ts_ms": 1_760_000_000_000,  # 2025-10-09 UTC
                "symbol": "BTC/USDT:USDT",
                "payment_quote": "-10.0",
                "currency": "USDT",
            }
        ]

    runner = SimpleNamespace(
        backend=SimpleNamespace(fetch_funding_payments=_fake_fetch_funding),
        config=SimpleNamespace(dry_run=False),
        virtual_ledger=vl,
        portfolio_allocator=_DummyAllocator(),
        store=dummy_store,
        risk_guard=None,
        paused=False,
        _last_mark_prices={},
    )
    ctx = AccountContext(
        account_id="acc1",
        exchange="binance",
        environment="live",
        symbols=["BTC/USDT:USDT"],
        runner=runner,  # type: ignore[arg-type]
    )
    sup = MultiAccountSupervisor(contexts={"acc1": ctx}, store=dummy_store, telemetry_store=tstore)  # type: ignore[arg-type]

    # 1. Funding sync splits -10.0 across STRAT_A (0.75 -> -7.5) and STRAT_B (0.25 -> -2.5)
    _run(sup._sync_account_funding_payments(ctx, ts_ms=1_760_000_100_000))
    rows = tstore.query_funding_payments(account_id="acc1")
    assert len(rows) == 2
    by_strat = {r["strategy_id"]: (Decimal(r["payment_quote"]), Decimal(r["allocation_weight"])) for r in rows}
    assert by_strat["STRAT_A"] == (Decimal("-7.50000000"), Decimal("0.75"))
    assert by_strat["STRAT_B"] == (Decimal("-2.50000000"), Decimal("0.25"))

    # 2. P1-08 supervisor side: _refresh_account_portfolio_allocator merges previous day funding into realized_by_sym
    next_day_ts = 1_760_000_000_000 + 86_400_000
    _run(sup._refresh_account_portfolio_allocator(ctx, ts_ms=next_day_ts))
    assert len(recorded_alloc_calls) == 1
    assert recorded_alloc_calls[0]["realized_pnl_by_symbol"]["BTC/USDT:USDT"] == pytest.approx(-10.0)

    # 3. Maintenance cycle runs incremental_vacuum(200) and wal_checkpoint("TRUNCATE")
    _run(sup._run_maintenance_cycle(now_ms=next_day_ts))
    assert 200 in vac_calls
    assert "TRUNCATE" in wal_modes
    tstore.close()


# ===========================================================================
# P1-06: PrivateAccountWsBridge, Market Staleness, Rate Limiter & Adapters
# ===========================================================================


def test_p1_06_private_ws_bridge_streams_reconcile_idle_timeout_and_listen_key() -> None:
    reconcile_events: List[str] = []
    syncing_during_cb: List[bool] = []
    renew_calls = 0
    reset_calls = 0

    class _MockPrivateBackend:
        def __init__(self) -> None:
            self.order_calls = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            self.order_calls += 1
            if self.order_calls == 1:
                # Idle timeout -> must NOT increment reconnect_count or errors
                await asyncio.sleep(0.2)
                return []
            if self.order_calls == 2:
                raise RuntimeError("listenKeyExpired")
            await asyncio.sleep(0.01)
            return [OrderResult(id="ord_ws_1", client_id="c_ws_1", status=OrderStatus.OPEN, side=Side.BUY, price=Decimal("60000"), amount=Decimal("0.1"), filled=Decimal("0"), remaining=Decimal("0.1"))]

        async def watch_positions(self) -> List[Dict[str, Any]]:
            await asyncio.sleep(0.01)
            return [{"symbol": "BTC/USDT:USDT", "side": "long", "contracts": "0.5"}]

        async def watch_balance(self) -> Dict[str, Any]:
            await asyncio.sleep(0.01)
            return {"USDT": {"total": "10000"}}

        async def watch_my_trades(self, symbol: str) -> List[Dict[str, Any]]:
            await asyncio.sleep(0.01)
            return [{"trade_id": "tr_ws_1", "symbol": symbol}]

        async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
            return [OrderResult(id="ord_rest_1", client_id="c_rest_1", status=OrderStatus.OPEN, side=Side.BUY, price=Decimal("59000"), amount=Decimal("0.2"), filled=Decimal("0"), remaining=Decimal("0.2"))]

        async def fetch_positions(self) -> List[Dict[str, Any]]:
            return [{"symbol": "BTC/USDT:USDT", "side": "long", "contracts": "0.5"}]

        async def fetch_balance(self) -> Dict[str, Any]:
            return {"USDT": {"total": "10000"}}

        async def fetch_my_trades(self, symbol: str) -> List[Dict[str, Any]]:
            return [{"trade_id": "tr_rest_1", "symbol": symbol}]

        async def renew_listen_key(self) -> None:
            nonlocal renew_calls
            renew_calls += 1

        async def reset_listen_key(self) -> None:
            nonlocal reset_calls
            reset_calls += 1

    backend = _MockPrivateBackend()

    async def _scenario() -> None:
        bridge = PrivateAccountWsBridge(
            "acc1",
            backend,
            ["BTC/USDT:USDT"],
            receive_timeout_sec=0.06,
            reconnect_base_sec=0.01,
            reconnect_max_sec=0.02,
            listen_key_renew_interval_sec=0.05,
        )

        async def _on_reconcile() -> None:
            syncing_during_cb.append(bridge.syncing)
            reconcile_events.append("reconciled")

        bridge.set_on_reconnect_reconcile(_on_reconcile)
        assert await bridge.start() is True
        # Initial connect must have run reconcile with syncing=True and reset syncing=False
        assert bridge.syncing is False
        assert bridge.reconcile_count >= 1
        assert syncing_during_cb[0] is True
        assert bridge.cached_order("ord_rest_1") is not None

        # Wait for idle timeout (order_calls==1), then listenKeyExpired (order_calls==2), then recovery (order_calls==3)
        await asyncio.sleep(0.22)
        await bridge.stop()

        assert bridge.position_events >= 1
        assert bridge.balance_events >= 1
        assert bridge.trade_events >= 1
        assert renew_calls >= 1
        assert reset_calls >= 1
        assert bridge.reconcile_count >= 2
        assert bridge.syncing is False

    _run(_scenario())


def test_p1_06_private_ws_idle_timeout_does_not_count_as_reconnect() -> None:
    class _IdleBackend:
        def supports_ws(self) -> bool:
            return True

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(1.0)
            return []

    async def _scenario() -> None:
        bridge = PrivateAccountWsBridge(
            "acc_idle",
            _IdleBackend(),
            ["BTC/USDT:USDT"],
            receive_timeout_sec=0.05,
            reconcile_on_connect=False,
        )
        assert await bridge.start() is True
        await asyncio.sleep(0.14)
        assert bridge.reconnect_count == 0
        assert bridge.errors == {}
        assert bridge.healthy() is True
        await bridge.stop()

    _run(_scenario())


def test_p1_06_ws_state_bridge_orders_idle_timeout_vs_ticker_timeout() -> None:
    class _OrdersIdleTickerOkBackend:
        def __init__(self) -> None:
            self.order_calls = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_ticker(self, symbol: str) -> Ticker:
            await asyncio.sleep(0.01)
            return Ticker(symbol=symbol, last=Decimal("60000"), timestamp=0)

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            self.order_calls += 1
            await asyncio.sleep(1.0)
            return []

    class _TickerStalledBackend:
        def __init__(self) -> None:
            self.ticker_calls = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_ticker(self, symbol: str) -> Ticker:
            self.ticker_calls += 1
            await asyncio.sleep(1.0)
            return Ticker(symbol=symbol, last=Decimal("60000"), timestamp=0)

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(1.0)
            return []

    async def _scenario() -> None:
        # 1. _orders_loop idle TimeoutError does NOT increment reconnect_count or record error
        b_idle = _OrdersIdleTickerOkBackend()
        bridge_ok = WsStateBridge(
            b_idle,
            ["BTC/USDT:USDT"],
            receive_timeout_sec=0.5,
            orders_receive_timeout_sec=0.04,
            reconnect_base_sec=0.01,
            reconnect_max_sec=0.02,
        )
        assert await bridge_ok.start() is True
        for _ in range(100):
            if b_idle.order_calls >= 2:
                break
            await asyncio.sleep(0.01)
        assert b_idle.order_calls >= 2
        assert bridge_ok.reconnect_count == 0
        assert "orders:BTC/USDT:USDT" not in bridge_ok.errors
        await bridge_ok.stop()

        # 2. _ticker_loop TimeoutError DOES increment reconnect_count and record ticker error
        b_stall = _TickerStalledBackend()
        bridge_stall = WsStateBridge(
            b_stall,
            ["BTC/USDT:USDT"],
            receive_timeout_sec=0.04,
            orders_receive_timeout_sec=0.5,
            reconnect_base_sec=0.01,
            reconnect_max_sec=0.02,
        )
        assert await bridge_stall.start() is True
        for _ in range(100):
            if bridge_stall.reconnect_count >= 1:
                break
            await asyncio.sleep(0.01)
        assert bridge_stall.reconnect_count >= 1
        assert "ticker:BTC/USDT:USDT" in bridge_stall.errors
        assert "orders:BTC/USDT:USDT" not in bridge_stall.errors
        await bridge_stall.stop()

    _run(_scenario())


@pytest.mark.skipif(sys.platform == "win32", reason="Windows proactor 事件循环下 asyncio.run 取消残留 ticker 任务会挂起（POSIX selector 正常）")
@pytest.mark.skipif(sys.platform == "win32", reason="Windows proactor 事件循环下 asyncio.run 取消残留 ticker 任务会挂起（POSIX selector 正常）")
def test_p1_06_ticker_exchange_timestamp_staleness_and_regression() -> None:
    now_box = [1_700_000_010_000]
    tickers_seq = [
        Ticker(symbol="BTC/USDT:USDT", last=Decimal("60000"), timestamp=1_700_000_009_000),  # fresh (1s lag)
        Ticker(symbol="BTC/USDT:USDT", last=Decimal("60001"), timestamp=1_700_000_005_000),  # lag=5s > 3s -> stale
        Ticker(symbol="BTC/USDT:USDT", last=Decimal("60002"), timestamp=1_700_000_009_500),  # fresh again
        Ticker(symbol="BTC/USDT:USDT", last=Decimal("60003"), timestamp=1_700_000_009_200),  # timestamp regression -> stale
    ]

    class _TickerBackend:
        def __init__(self) -> None:
            self.idx = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_ticker(self, symbol: str) -> Ticker:
            if self.idx < len(tickers_seq):
                t = tickers_seq[self.idx]
                self.idx += 1
                return t
            await asyncio.sleep(1.0)
            return tickers_seq[-1]

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(1.0)
            return []

    async def _scenario() -> None:
        pool = PublicMarketWsPool(stale_ms=5_000, stale_exchange_ms=3_000, now_ms_fn=lambda: now_box[0])
        backend = _TickerBackend()
        pool.register_backend("binance", backend)
        pool.subscribe("binance", "BTC/USDT:USDT")

        # Drive directly via pool._tickers / _ticker_loop check
        # Test fresh -> stale lag -> fresh -> stale regression deterministically
        backend_single = _TickerBackend()
        bridge = WsStateBridge(backend_single, ["BTC/USDT:USDT"], stale_ms=5_000, stale_exchange_ms=3_000, now_ms_fn=lambda: now_box[0])
        assert await bridge.start() is True
        await asyncio.sleep(0.05)
        # After all 4 ticks, last tick had timestamp regression (9200 < 9500) => stale=True
        assert bridge.is_ticker_stale("BTC/USDT:USDT") is True
        assert bridge.latest_price("BTC/USDT:USDT") is None
        assert bridge.symbol_healthy("BTC/USDT:USDT") is False
        await bridge.stop()

        # Also verify PublicMarketWsPool flags lag > 3000ms as stale
        class _LagBackend:
            def supports_ws(self) -> bool:
                return True

            async def watch_ticker(self, symbol: str) -> Ticker:
                return Ticker(symbol=symbol, last=Decimal("60000"), timestamp=now_box[0] - 4_000)

        pool2 = PublicMarketWsPool(stale_ms=10_000, stale_exchange_ms=3_000, now_ms_fn=lambda: now_box[0])
        pool2.register_backend("binance", _LagBackend())
        pool2.subscribe("binance", "BTC/USDT:USDT")
        assert await pool2.start() is True
        await asyncio.sleep(0.03)
        assert pool2.is_ticker_stale("binance", "BTC/USDT:USDT") is True
        assert pool2.latest_price("binance", "BTC/USDT:USDT") is None
        assert pool2.symbol_healthy("binance", "BTC/USDT:USDT") is False
        await pool2.stop()

    _run(_scenario())


def test_p1_06_rate_limiter_market_weight_order_count_and_circuit_breaker() -> None:
    now = [100.0]
    limiter = DualLayerRateLimiter(clock=lambda: now[0])

    # Binance USDT-M defaults to 2400/min
    assert limiter.get_weight_limit("binance", "future") == 2400
    fut_bucket = limiter.get_ip_bucket("binance", "1.2.3.4", market_type="future")
    assert fut_bucket.capacity == pytest.approx(2400.0)

    # Order count headers dynamically throttle account bucket
    acc_bucket = limiter.get_account_bucket("acc1")
    base_refill = acc_bucket.refill_per_sec
    limiter.report_order_counts("acc1", count_10s=280, count_1m=100, limit_10s=300, limit_1m=1200)
    assert limiter.get_order_counts("acc1")["10s"] == 280
    assert acc_bucket.refill_per_sec < base_refill

    # Circuit breaker: normal request waits, priority_reduce_only bypasses pause_until
    limiter.trigger_circuit_breaker("binance", cooldown_sec=15.0, egress_ip="1.2.3.4", reason="429")
    assert limiter.is_paused("binance", egress_ip="1.2.3.4") is True
    normal_wait = _run(
        limiter.acquire_order("acc1", "binance", egress_ip="1.2.3.4", sleep=False, priority_reduce_only=False)
    )
    reduce_wait = _run(
        limiter.acquire_order("acc1", "binance", egress_ip="1.2.3.4", sleep=False, priority_reduce_only=True)
    )
    assert normal_wait >= 15.0
    assert reduce_wait == pytest.approx(0.0)


def test_p1_06_quantize_order_directional_rounding() -> None:
    prec = MarketPrecision(price_tick=Decimal("0.1"), amount_step=Decimal("0.01"))
    # BUY rounds price DOWN, SELL rounds price UP, qty always DOWN
    buy_px, buy_qty = quantize_order(Decimal("100.09"), Decimal("1.239"), prec, side=Side.BUY)
    sell_px, sell_qty = quantize_order(Decimal("100.01"), Decimal("1.239"), prec, side=Side.SELL)
    assert buy_px == Decimal("100.0")
    assert buy_qty == Decimal("1.23")
    assert sell_px == Decimal("100.1")
    assert sell_qty == Decimal("1.23")


def test_p1_06_parse_fill_fees_aggregation_raw_fallback_and_sign_normalization() -> None:
    # 1. `fees` list aggregation
    f1 = parse_fill(
        {
            "id": "t1", "symbol": "BTC/USDT:USDT", "side": "buy",
            "price": "60000", "amount": "0.1",
            "fees": [
                {"cost": "0.5", "currency": "USDT"},
                {"cost": "0.25", "currency": "USDT"},
            ],
        },
        exchange="binance",
    )
    assert f1.fee_cost == Decimal("0.75")
    assert f1.fee_currency == "USDT"

    # 2. Binance raw info fallback (commission / commissionAsset)
    f2 = parse_fill(
        {
            "id": "t2", "symbol": "BTC/USDT:USDT", "side": "sell",
            "price": "60000", "amount": "0.1",
            "info": {"commission": "1.2", "commissionAsset": "USDT"},
        },
        exchange="binance",
    )
    assert f2.fee_cost == Decimal("1.2")
    assert f2.fee_currency == "USDT"

    # 3. OKX raw info fallback: negative info.fee (-0.8) = cost -> normalized +0.8; positive (+0.3) = rebate -> -0.3
    f3 = parse_fill(
        {
            "id": "t3", "symbol": "BTC/USDT:USDT", "side": "buy",
            "price": "60000", "amount": "0.1",
            "info": {"fee": "-0.8", "feeCcy": "USDT"},
        },
        exchange="okx",
    )
    assert f3.fee_cost == Decimal("0.8")
    assert f3.fee_currency == "USDT"

    f4 = parse_fill(
        {
            "id": "t4", "symbol": "BTC/USDT:USDT", "side": "sell",
            "price": "60000", "amount": "0.1",
            "info": {"fee": "0.3", "feeCcy": "USDT"},
        },
        exchange="okx",
    )
    assert f4.fee_cost == Decimal("-0.3")


def test_p1_06_binance_timestamp_retry_dapi_pagination_and_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    td_calls = 0
    balance_attempts = 0
    trade_pages_called = 0
    dapi_calls: List[Dict[str, Any]] = []
    fapi_calls: List[Dict[str, Any]] = []

    class _StubBnClient:
        options = {"defaultType": "future"}
        last_response_headers: Dict[str, Any] = {
            "X-MBX-USED-WEIGHT-1M": "100",
            "X-MBX-ORDER-COUNT-10S": "5",
            "X-MBX-ORDER-COUNT-1M": "20",
        }

        def market(self, symbol: str) -> Dict[str, Any]:
            if symbol == "BTC/USD:BTC":
                return {"id": "BTCUSD_PERP", "symbol": symbol, "contract": True, "inverse": True, "linear": False}
            return {"id": "BTCUSDT", "symbol": symbol, "contract": True, "inverse": False, "linear": True}

        def market_id(self, symbol: str) -> str:
            return self.market(symbol)["id"]

        async def load_time_difference(self) -> int:
            nonlocal td_calls
            td_calls += 1
            return 100

        async def fetch_balance(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            nonlocal balance_attempts
            balance_attempts += 1
            if balance_attempts == 1:
                raise RuntimeError("binance -1021 Timestamp for this request was 1000ms ahead of the server's time")
            return {"USDT": {"free": "1000", "used": "0", "total": "1000"}}

        async def fetch_my_trades(self, symbol: str, since: Optional[int] = None, limit: Optional[int] = None, params: Any = None) -> List[Dict[str, Any]]:
            nonlocal trade_pages_called
            trade_pages_called += 1
            if trade_pages_called == 1:
                return [
                    {"id": "1", "symbol": symbol, "side": "buy", "price": "60000", "amount": "0.1", "timestamp": 1000},
                    {"id": "2", "symbol": symbol, "side": "buy", "price": "60010", "amount": "0.1", "timestamp": 2000},
                ]
            if trade_pages_called == 2:
                return [
                    {"id": "3", "symbol": symbol, "side": "sell", "price": "60100", "amount": "0.1", "timestamp": 3000},
                ]
            return []

        async def fapiPrivateGetIncome(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
            fapi_calls.append(dict(params))
            if len(fapi_calls) == 1:
                return [
                    {"tranId": "f1", "symbol": "BTCUSDT", "incomeType": "FUNDING_FEE", "income": "-1.0", "asset": "USDT", "time": 1000},
                    {"tranId": "f2", "symbol": "BTCUSDT", "incomeType": "FUNDING_FEE", "income": "-2.0", "asset": "USDT", "time": 2000},
                ]
            return [
                {"tranId": "f3", "symbol": "BTCUSDT", "incomeType": "FUNDING_FEE", "income": "-3.0", "asset": "USDT", "time": 3000},
            ]

        async def dapiPrivateGetIncome(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
            dapi_calls.append(dict(params))
            return [
                {"tranId": "d1", "symbol": "BTCUSD_PERP", "incomeType": "FUNDING_FEE", "income": "-0.001", "asset": "BTC", "time": 5000},
            ]

    monkeypatch.setattr(BinanceAdapter, "_new_client", staticmethod(lambda cfg: (_StubBnClient(), False)))
    adapter = BinanceAdapter(_make_exchange_cfg("binance", default_type="future"), Secrets("k", "s"))
    adapter._markets_loaded = True
    limiter = DualLayerRateLimiter(clock=lambda: 100.0)
    adapter._rate_limiter = limiter
    adapter.account_id = "bn1"
    adapter.egress_ip = "1.1.1.1"

    # 1. -1021 triggers load_time_difference and succeeds on retry; weight=5 consumed; order-count headers parsed
    bal = _run(adapter.fetch_balance("USDT"))
    assert td_calls == 1
    assert balance_attempts == 2
    assert bal["USDT"].total == Decimal("1000")
    assert limiter.get_order_counts("bn1") == {"10s": 5, "1m": 20}
    assert limiter.get_ip_bucket("binance", "1.1.1.1", market_type="future").available_tokens == pytest.approx(2395.0)

    # 2. fetch_my_trades auto-pagination (limit=2 -> 2 pages -> 3 unique fills)
    fills = _run(adapter.fetch_my_trades("BTC/USDT:USDT", since=500, limit=2, max_pages=5))
    assert [f.trade_id for f in fills] == ["1", "2", "3"]
    assert trade_pages_called == 2

    # 3. fetch_funding_payments: fapi pagination + dapi dispatch for inverse contract
    f_rows = _run(adapter.fetch_funding_payments("BTC/USDT:USDT", since_ms=500, limit=2, max_pages=5))
    assert [r["exchange_bill_id"] for r in f_rows] == ["f1", "f2", "f3"]
    assert len(fapi_calls) == 2

    d_rows = _run(adapter.fetch_funding_payments("BTC/USD:BTC", since_ms=500, limit=10))
    assert len(dapi_calls) == 1
    assert d_rows[0]["exchange_bill_id"] == "d1"


def test_p1_06_okx_debt_skip_archive_switch_inst_type_and_50011_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    archive_calls: List[Dict[str, Any]] = []
    regular_calls: List[Dict[str, Any]] = []
    td_calls = 0
    pos_attempts = 0

    class _StubOkxClient:
        options = {"defaultType": "swap"}
        last_response_headers: Dict[str, Any] = {}

        def market(self, symbol: str) -> Dict[str, Any]:
            return {"id": "BTC-USDT-SWAP", "symbol": symbol, "contract": True, "swap": True}

        async def load_time_difference(self) -> int:
            nonlocal td_calls
            td_calls += 1
            return 50

        async def fetch_balance(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            return {
                "info": {},
                "debt": {"USDT": "10"},  # Must be skipped, NOT parsed as a currency!
                "USDT": {"free": "500", "used": "100", "total": "600"},
            }

        async def fetch_positions(self, symbols: Optional[List[str]] = None) -> List[Dict[str, Any]]:
            nonlocal pos_attempts
            pos_attempts += 1
            if pos_attempts == 1:
                raise RuntimeError("okx 50102 Timestamp request expired")
            return []

        async def privateGetAccountBillsArchive(self, params: Dict[str, Any]) -> Dict[str, Any]:
            archive_calls.append(dict(params))
            if len(archive_calls) == 1:
                return {
                    "code": "0",
                    "data": [
                        {"billId": "b2", "type": "8", "instType": "SWAP", "instId": "BTC-USDT-SWAP", "ts": "2000", "pnl": "-1.5", "ccy": "USDT"},
                        {"billId": "b1", "type": "8", "instType": "SWAP", "instId": "BTC-USDT-SWAP", "ts": "1000", "pnl": "-2.5", "ccy": "USDT"},
                    ],
                }
            return {
                "code": "0",
                "data": [
                    {"billId": "b0", "type": "8", "instType": "SWAP", "instId": "BTC-USDT-SWAP", "ts": "500", "pnl": "-0.5", "ccy": "USDT"},
                ],
            }

        async def privateGetAccountBills(self, params: Dict[str, Any]) -> Dict[str, Any]:
            regular_calls.append(dict(params))
            return {"code": "50011", "msg": "Too Many Requests", "data": []}

    monkeypatch.setattr(OkxAdapter, "_new_client", staticmethod(lambda cfg: (_StubOkxClient(), False)))
    adapter = OkxAdapter(_make_exchange_cfg("okx", default_type="swap"), Secrets("k", "s", "p"))
    adapter._markets_loaded = True
    limiter = DualLayerRateLimiter(clock=lambda: 200.0)
    adapter._rate_limiter = limiter
    adapter.account_id = "okx1"
    adapter.egress_ip = "2.2.2.2"

    # 1. "debt" key must be skipped in fetch_balance
    bals = _run(adapter.fetch_balance())
    assert "debt" not in bals
    assert "USDT" in bals

    # 2. OKX 50102 timestamp expired triggers load_time_difference + retry
    _run(adapter.fetch_positions())
    assert td_calls == 1
    assert pos_attempts == 2

    # 3. since_ms > 7 days ago switches to privateGetAccountBillsArchive, passes instType="SWAP", and paginates via after=billId
    old_since = int(time.time() * 1000) - 10 * 86_400_000
    rows = _run(adapter.fetch_funding_payments("BTC/USDT:USDT", since_ms=old_since, limit=2, max_pages=5))
    assert [r["exchange_bill_id"] for r in rows] == ["b2", "b1", "b0"]
    assert len(archive_calls) == 2
    assert archive_calls[0]["instType"] == "SWAP"
    assert archive_calls[1]["after"] == "b1"

    # 4. OKX 50011 triggers shared circuit breaker
    recent_since = int(time.time() * 1000) - 3_600_000
    with pytest.raises(GridRateLimitError):
        _run(adapter.fetch_funding_payments("BTC/USDT:USDT", since_ms=recent_since, limit=10))
    assert limiter.is_paused("okx", egress_ip="2.2.2.2") is True
