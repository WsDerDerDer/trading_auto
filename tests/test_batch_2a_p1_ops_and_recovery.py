# -*- coding: utf-8 -*-
"""Phase 1 — Batch 2A 靶向单元测试（P1-01 ~ P1-04）。

覆盖范围：
- P1-01: _expire_stale_entering_intents 部分成交转 ACTIVE+账本+挂SL/紧急平仓；
         _heal_missing_stop_loss 外部归零核销闭单释放配额与 D3 锁；
         MakerEntryExecutor.place_entry_order 重定价 fetch_ticker 异常返回 POST_ONLY_REJECTED。
- P1-02: reconcile --repair (dry-run / .lock 排他校验 / adopt / flatten) 与官方模板 shadow_execution="paper"。
- P1-03: /livez vs /readyz 探针拆分、Dockerfile HEALTHCHECK、SIGTERM 停机撤未成单+WAL checkpoint+3s通知超时、
         WatchedFileHandler 单主轮转与新凭据+异常栈脱敏。
- P1-04: sd_notify (AF_UNIX)、DeadManHeartbeatManager 外部心跳、backup_trading_state.py 真实 SQLite 热备与校验、
         exbot-backup.service / .timer 单元校验。
"""

from __future__ import annotations

import asyncio
import configparser
import importlib.util
import io
import json
import logging
import os
import socket
import sqlite3
import tarfile
import time
from datetime import datetime, timezone
from decimal import Decimal
from logging.handlers import RotatingFileHandler, WatchedFileHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import pytest
import yaml

try:  # POSIX 专用：Windows 无 fcntl，相关用例跳过
    import fcntl  # type: ignore[assignment]
    _HAS_FCNTL = True
except ImportError:  # pragma: no cover - Windows only
    fcntl = None  # type: ignore[assignment]
    _HAS_FCNTL = False

_HAS_AF_UNIX = hasattr(socket, "AF_UNIX")

from exbot.cli import EXIT_OK, EXIT_VALIDATION, main as cli_main
from exbot.health import HealthMetricsServer
from exbot.intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.live import (
    DeadManHeartbeatManager,
    _cancel_unfilled_entering_on_shutdown,
    _wal_checkpoint_truncate,
    ping_external_heartbeat,
    sd_notify,
)
from exbot.logging_setup import SecretMaskingFilter, configure_logging, mask_secrets
from exbot.maker_executor import MakerEntryExecutor, MakerPlaceStatus
from exbot.planner import PlannedOrder, default_precision_for_symbol
from exbot.reconciler import repair_account_state
from exbot.risk import AccountRiskPolicy
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentRecord, IntentStore
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.exchanges.base import GridOrderRejected
from exexec.models import MarginMode, MarketPrecision, OrderResult, OrderStatus, Position, Side, Ticker

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_policy(*, max_open_positions: int = 2) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        allow_live=False,
        max_leverage=Decimal("3"),
        max_open_positions=max_open_positions,
        max_single_risk_pct=Decimal("0.30"),
        max_single_risk_quote=Decimal("25000"),
        max_daily_loss_pct=Decimal("0.10"),
        max_daily_loss_quote=Decimal("25000"),
    )


def _make_intent(
    intent_id: str,
    *,
    symbol: str = "BTC/USDT:USDT",
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("50000"),
    stop_loss: Decimal = Decimal("48000"),
    expires_at_ms: Optional[int] = None,
    account_id: str = "acc_test",
    strategy_id: str = "BTC_TREND_A",
    take_profits: Tuple[TakeProfitTarget, ...] = (
        TakeProfitTarget(price=Decimal("55000"), ratio=Decimal("1")),
    ),
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol=symbol,
        market_type=MarginMode.CROSS,
        direction=direction,
        execution_mode=ExecutionMode.BRACKET,
        stop_loss=stop_loss,
        risk_budget_quote=Decimal("500"),
        max_notional_quote=Decimal("10000"),
        entry_price=entry_price,
        take_profits=take_profits,
        expires_at_ms=expires_at_ms,
        dry_run=True,
        account_id=account_id,
        strategy_id=strategy_id,
    )


async def _http_get(host: str, port: int, path: str) -> Tuple[int, Dict[str, Any]]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        req = f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
        writer.write(req.encode("ascii"))
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=5.0)
    finally:
        writer.close()
        await writer.wait_closed()
    head, _, body = raw.partition(b"\r\n\r\n")
    status_code = int(head.decode("latin-1").split("\r\n")[0].split(" ")[1])
    return status_code, json.loads(body.decode("utf-8"))


# ===========================================================================
# P1-01: 执行边角态收口
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_01_expire_stale_entering_partial_fill_activates_and_mounts_sl(tmp_path: Path) -> None:
    """过期撤单发现 effective_filled > 0 时，就地完成 ENTERING->ACTIVE、同步 VirtualLedger 并挂保护单。"""
    store = IntentStore(tmp_path / "p1_01_exp.sqlite")
    vl = PersistentVirtualLedger(
        state_path=tmp_path / "vl.json",
        symbol="BTC/USDT:USDT",
        account_id="acc_test",
        strategy_ids=["BTC_TREND_A"],
        auto_load=False,
    )
    placed_orders: List[PlannedOrder] = []

    class _PartialOnCancelBackend(DryRunBackend):
        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            return OrderResult(
                id=order_id,
                client_id=f"cid-{order_id}",
                symbol=symbol,
                side=Side.BUY,
                status=OrderStatus.OPEN,
                amount=Decimal("1.0"),
                filled=Decimal("0.4"),
                remaining=Decimal("0.6"),
                price=Decimal("50000"),
                avg_price=Decimal("50000"),
            )

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            return OrderResult(
                id=order_id,
                client_id=f"cid-{order_id}",
                symbol=symbol,
                side=Side.BUY,
                status=OrderStatus.CANCELED,
                amount=Decimal("1.0"),
                filled=Decimal("0.4"),
                remaining=Decimal("0.6"),
                price=Decimal("50000"),
                avg_price=Decimal("50000"),
            )

        async def place_order(self, order: PlannedOrder) -> OrderResult:
            placed_orders.append(order)
            return OrderResult(
                id=f"ord-{len(placed_orders)}",
                client_id=order.client_id or f"cid-{len(placed_orders)}",
                symbol=order.symbol,
                side=order.side,
                status=OrderStatus.OPEN,
                amount=order.qty,
                filled=Decimal("0"),
                remaining=order.qty,
                price=order.price or order.trigger_price,
            )

    try:
        backend = _PartialOnCancelBackend()
        runner = ExecutionRunner(
            policy=_make_policy(),
            store=store,
            backend=backend,
            config=RunnerConfig(confirm_live=False, shadow_mode=False),
            account_id="acc_test",
            virtual_ledger=vl,
        )
        intent = _make_intent("exp-partial-001", expires_at_ms=1000)
        rec = IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ENTERING,
            intent=intent,
            dry_run=True,
            suggested_qty="1.0",
            effective_leverage="2",
            entry_order_id="e-001",
            filled_qty="0",
            account_id="acc_test",
            strategy_id="BTC_TREND_A",
        )
        store.upsert_intent(rec)

        await runner._expire_stale_entering_intents(now_ms=2000)

        updated = store.get_intent("exp-partial-001")
        assert updated is not None
        assert updated.status == IntentStatus.ACTIVE
        assert Decimal(updated.filled_qty) == Decimal("0.4")
        assert updated.stop_order_id is not None
        assert Decimal(updated.sl_covered_qty) == Decimal("0.4")
        assert len(updated.tp_order_ids) == 1
        # VirtualLedger synced
        vpos = vl.get_position("BTC_TREND_A", symbol="BTC/USDT:USDT")
        assert vpos.qty == Decimal("0.4")
        # SL order placed with reduce_only=True
        sl_orders = [o for o in placed_orders if o.role == "stop_loss"]
        assert len(sl_orders) == 1
        assert sl_orders[0].qty == Decimal("0.4")
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p1_01_expire_stale_entering_partial_fill_sl_failure_triggers_emergency_close(
    tmp_path: Path,
) -> None:
    """过期撤单部分成交后补挂 SL 失败，必须立即触发 _emergency_close_unprotected，不留裸仓。"""
    store = IntentStore(tmp_path / "p1_01_exp_fail.sqlite")
    emergency_closed: List[Tuple[str, Side, Decimal]] = []

    class _SlFailBackend(DryRunBackend):
        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            return OrderResult(
                id=order_id,
                client_id=f"cid-{order_id}",
                symbol=symbol,
                side=Side.BUY,
                status=OrderStatus.OPEN,
                amount=Decimal("1.0"),
                filled=Decimal("0.5"),
                remaining=Decimal("0.5"),
                price=Decimal("50000"),
                avg_price=Decimal("50000"),
            )

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            return OrderResult(
                id=order_id,
                client_id=f"cid-{order_id}",
                symbol=symbol,
                side=Side.BUY,
                status=OrderStatus.CANCELED,
                amount=Decimal("1.0"),
                filled=Decimal("0.5"),
                remaining=Decimal("0.5"),
                price=Decimal("50000"),
                avg_price=Decimal("50000"),
            )

        async def place_order(self, order: PlannedOrder) -> OrderResult:
            if order.role == "stop_loss":
                raise RuntimeError("exchange_sl_rejected")
            return await super().place_order(order)

        async def close_position_market(
            self,
            symbol: str,
            side: Side,
            qty: Decimal,
            **kwargs: Any,
        ) -> OrderResult:
            emergency_closed.append((symbol, side, qty))
            return OrderResult(
                id="emg-1",
                client_id="cid-emg-1",
                symbol=symbol,
                side=side,
                status=OrderStatus.CLOSED,
                amount=qty,
                filled=qty,
                remaining=Decimal("0"),
                price=Decimal("49900"),
                avg_price=Decimal("49900"),
            )

    try:
        runner = ExecutionRunner(
            policy=_make_policy(),
            store=store,
            backend=_SlFailBackend(),
            config=RunnerConfig(confirm_live=False, shadow_mode=False),
            account_id="acc_test",
        )
        intent = _make_intent("exp-partial-sl-fail", expires_at_ms=1000)
        rec = IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ENTERING,
            intent=intent,
            dry_run=True,
            suggested_qty="1.0",
            effective_leverage="2",
            entry_order_id="e-002",
            filled_qty="0",
            account_id="acc_test",
            strategy_id="BTC_TREND_A",
        )
        store.upsert_intent(rec)

        await runner._expire_stale_entering_intents(now_ms=2000)

        assert len(emergency_closed) == 1
        assert emergency_closed[0][2] == Decimal("0.5")
        updated = store.get_intent("exp-partial-sl-fail")
        assert updated is not None
        assert updated.status == IntentStatus.CLOSED
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p1_01_heal_missing_sl_external_flat_closes_intent_and_releases_d3_lock(
    tmp_path: Path,
) -> None:
    """_heal_missing_stop_loss 确认交易所仓位归零后，SQLite 置 CLOSED 并释放 max_open_positions 与 D3 锁。"""
    store = IntentStore(tmp_path / "p1_01_heal.sqlite")
    vl = PersistentVirtualLedger(
        state_path=tmp_path / "vl_heal.json",
        symbol="BTC/USDT:USDT",
        account_id="acc_test",
        strategy_ids=["BTC_TREND_A"],
        auto_load=False,
    )

    class _FlatExchangeBackend(DryRunBackend):
        async def fetch_positions(self, symbols: Any = None) -> List[Position]:
            return []

    try:
        runner = ExecutionRunner(
            policy=_make_policy(max_open_positions=1),
            store=store,
            backend=_FlatExchangeBackend(),
            config=RunnerConfig(confirm_live=False, shadow_mode=False),
            account_id="acc_test",
            virtual_ledger=vl,
        )
        intent = _make_intent("heal-flat-001", take_profits=())
        rec = IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=True,
            suggested_qty="0.5",
            effective_leverage="2",
            entry_order_id="e-heal-1",
            stop_order_id=None,
            filled_qty="0.5",
            avg_entry_price="50000",
            account_id="acc_test",
            strategy_id="BTC_TREND_A",
        )
        store.upsert_intent(rec)
        vl.record_fill("BTC_TREND_A", signed_qty=Decimal("0.5"), price=Decimal("50000"), symbol="BTC/USDT:USDT", intent_id=intent.intent_id)

        healed = await runner._heal_missing_stop_loss(
            rec,
            default_precision_for_symbol("BTC/USDT:USDT"),
            now_ms=1_700_000_000_000,
        )
        assert healed is None
        persisted = store.get_intent("heal-flat-001")
        assert persisted is not None
        assert persisted.status == IntentStatus.CLOSED
        assert persisted.reject_reason == "shortfall_external_closed_writeoff"
        assert store.list_non_terminal_intents(account_id="acc_test") == []
        assert vl.get_position("BTC_TREND_A", symbol="BTC/USDT:USDT").qty == Decimal("0")
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p1_01_maker_executor_reprice_ticker_exception_returns_post_only_rejected(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """MakerEntryExecutor 重定价时 fetch_ticker 抛异常不再吞错，记录 warning 并返回 POST_ONLY_REJECTED。"""

    class _TickerFailBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            raise GridOrderRejected("binance", "create_order", "-5022 Post Only rejected", payload={"reason": "post_only"})

        async def fetch_ticker(self, symbol: str) -> Ticker:
            raise ConnectionError("ticker_timeout_504")

    cfg = SimpleNamespace(
        chase_max_slippage_pct=Decimal("0.005"),
        chase_fallback_to_taker=False,
    )
    executor = MakerEntryExecutor(_TickerFailBackend(), cfg, client_id_prefix="t1")
    intent = _make_intent("mk-reprice-001")
    ord_req = PlannedOrder(
        role="entry",
        symbol=intent.symbol,
        side=Side.BUY,
        order_type="limit",
        qty=Decimal("0.1"),
        price=Decimal("50000"),
        post_only=True,
        client_id="t1mk001",
    )
    with caplog.at_level(logging.WARNING, logger="exbot.maker_executor"):
        outcome = await executor.place_entry_order(
            ord_req,
            intent=intent,
            precision=MarketPrecision(price_tick=Decimal("0.1"), amount_step=Decimal("0.001")),
            attempt_seq=1,
            allow_immediate_reprice=True,
        )
    assert outcome.status == MakerPlaceStatus.POST_ONLY_REJECTED
    assert outcome.reason is not None and outcome.reason.startswith("reprice_ticker_failed:")
    assert "ticker_timeout_504" in outcome.reason
    assert any("reprice fetch_ticker failed" in r.message for r in caplog.records)


# ===========================================================================
# P1-02: reconcile --repair (dry-run / lock / adopt / flatten) & YAML template
# ===========================================================================


class _RepairMockBackend:
    def __init__(
        self,
        positions: List[Position],
        open_orders: List[OrderResult],
    ) -> None:
        self._positions = list(positions)
        self._open_orders = list(open_orders)
        self.canceled_symbols: List[str] = []
        self.canceled_orders: List[str] = []
        self.closed_positions: List[Tuple[str, Side, Decimal, Optional[str]]] = []

    async def fetch_positions(self, symbols: Any = None) -> List[Position]:
        return list(self._positions)

    async def fetch_open_orders(self, symbol: Optional[str] = None) -> List[OrderResult]:
        if symbol is None:
            return list(self._open_orders)
        return [o for o in self._open_orders if o.symbol == symbol]

    async def cancel_all_orders(self, symbol: str) -> None:
        self.canceled_symbols.append(symbol)
        self._open_orders = [o for o in self._open_orders if o.symbol != symbol]

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        self.canceled_orders.append(order_id)
        return OrderResult(id=order_id, client_id=f"cid-{order_id}", symbol=symbol, side=Side.BUY, status=OrderStatus.CANCELED, amount=Decimal("0"), filled=Decimal("0"), remaining=Decimal("0"))

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        position_side: Optional[str] = None,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        self.closed_positions.append((symbol, side, qty, position_side))
        return OrderResult(
            id=f"flat-{len(self.closed_positions)}",
            client_id=client_id or f"cid-flat-{len(self.closed_positions)}",
            symbol=symbol,
            side=side,
            status=OrderStatus.CLOSED,
            amount=qty,
            filled=qty,
            remaining=Decimal("0"),
            price=Decimal("50000"),
            avg_price=Decimal("50000"),
        )


@pytest.mark.asyncio
@pytest.mark.skipif(not _HAS_FCNTL, reason="需 POSIX fcntl.flock 校验排他锁")
async def test_p1_02_reconcile_repair_dry_run_adopt_flatten_and_lock(tmp_path: Path) -> None:
    db_path = tmp_path / "repair_state.sqlite"
    vl_path = tmp_path / "virtual_ledger.json"
    store = IntentStore(db_path)

    try:
        # Local stale intent on ETH (does not exist on exchange)
        stale_intent = _make_intent("stale-eth-1", symbol="ETH/USDT:USDT", entry_price=Decimal("3000"), stop_loss=Decimal("2800"))
        store.upsert_intent(
            IntentRecord(
                intent_id=stale_intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=stale_intent,
                dry_run=False,
                suggested_qty="2.0",
                effective_leverage="2",
                filled_qty="2.0",
                avg_entry_price="3000",
                account_id="acc_test",
                strategy_id="ETH_A1_KELT_ASYM",
            )
        )

        # Exchange truth has BTC short 0.5 and an orphan order
        ex_pos = [
            Position(
                symbol="BTC/USDT:USDT",
                side="short",
                contracts=Decimal("0.5"),
                entry_price=Decimal("60000"),
                mark_price=Decimal("59500"),
            )
        ]
        ex_orders = [
            OrderResult(
                id="orphan-1",
                client_id="cid-orphan-1",
                symbol="BTC/USDT:USDT",
                side=Side.BUY,
                status=OrderStatus.OPEN,
                amount=Decimal("0.5"),
                filled=Decimal("0"),
                remaining=Decimal("0.5"),
                price=Decimal("58000"),
            )
        ]

        # 1. Fail-fast when .lock is held by main trading daemon
        lock_file = Path(f"{db_path.resolve()}.lock")
        with lock_file.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with pytest.raises(RuntimeError, match="排他锁"):
                    await repair_account_state(
                        store=store,
                        backend=_RepairMockBackend(ex_pos, ex_orders),
                        mode="adopt",
                        dry_run=True,
                        account_id="acc_test",
                        state_db_path=db_path,
                    )
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

        # 2. Dry-run preview does not mutate DB or virtual_ledger
        backend_dry = _RepairMockBackend(ex_pos, ex_orders)
        res_dry = await repair_account_state(
            store=store,
            backend=backend_dry,
            mode="adopt",
            dry_run=True,
            account_id="acc_test",
            virtual_ledger_path=vl_path,
            state_db_path=db_path,
            now_ms=1_700_000_001_000,
        )
        assert res_dry.dry_run is True
        assert res_dry.executed is False
        assert len(res_dry.actions_planned) >= 2
        assert len(res_dry.actions_executed) == 0
        assert not vl_path.exists()
        assert store.get_intent("stale-eth-1").status == IntentStatus.ACTIVE

        # 3. Adopt mode executes and aligns SQLite + virtual_ledger.json
        backend_adopt = _RepairMockBackend(ex_pos, ex_orders)
        res_adopt = await repair_account_state(
            store=store,
            backend=backend_adopt,
            mode="adopt",
            dry_run=False,
            account_id="acc_test",
            virtual_ledger_path=vl_path,
            state_db_path=db_path,
            now_ms=1_700_000_002_000,
        )
        assert res_adopt.executed is True
        assert not res_adopt.has_errors
        assert store.get_intent("stale-eth-1").status == IntentStatus.CLOSED
        active_after_adopt = store.list_non_terminal_intents(account_id="acc_test")
        assert len(active_after_adopt) == 1
        assert active_after_adopt[0].intent.symbol == "BTC/USDT:USDT"
        assert active_after_adopt[0].intent.direction == TradeDirection.SHORT
        assert Decimal(active_after_adopt[0].filled_qty) == Decimal("0.5")
        assert vl_path.is_file()
        vl_reloaded = PersistentVirtualLedger(state_path=vl_path, account_id="acc_test", auto_load=True)
        assert vl_reloaded.get_position("RECONCILE_ADOPT", symbol="BTC/USDT:USDT").qty == Decimal("-0.5")

        # 4. Flatten mode cancels all orders, reduces positions to zero, writes off SQLite & VL
        backend_flat = _RepairMockBackend(ex_pos, ex_orders)
        res_flat = await repair_account_state(
            store=store,
            backend=backend_flat,
            mode="flatten",
            dry_run=False,
            account_id="acc_test",
            virtual_ledger_path=vl_path,
            state_db_path=db_path,
            now_ms=1_700_000_003_000,
        )
        assert res_flat.executed is True
        assert not res_flat.has_errors
        assert "BTC/USDT:USDT" in backend_flat.canceled_symbols
        assert len(backend_flat.closed_positions) == 1
        assert backend_flat.closed_positions[0] == ("BTC/USDT:USDT", Side.BUY, Decimal("0.5"), "short")
        assert store.list_non_terminal_intents(account_id="acc_test") == []
        vl_after_flat = PersistentVirtualLedger(state_path=vl_path, account_id="acc_test", auto_load=True)
        assert vl_after_flat.get_position("RECONCILE_ADOPT", symbol="BTC/USDT:USDT").qty == Decimal("0")
    finally:
        store.close()


def test_p1_02_cli_reconcile_repair_guards_and_template_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "cli_rec.sqlite"
    IntentStore(db_path).close()

    # --no-dry-run without --confirm must be rejected
    rc_reject = cli_main(["reconcile", "--state-db", str(db_path), "--repair", "--mode", "adopt", "--no-dry-run"])
    assert rc_reject == EXIT_VALIDATION

    # Default --repair --mode adopt runs in dry-run preview safely
    rc_preview = cli_main(["reconcile", "--state-db", str(db_path), "--repair", "--mode", "adopt", "--json"])
    assert rc_preview == EXIT_OK
    out = capsys.readouterr().out.strip()
    data = json.loads(out.splitlines()[-1])
    assert data["command"] == "reconcile_repair"
    assert data["dry_run"] is True
    assert data["executed"] is False

    # Official v45 template has shadow_execution: "paper" and shutdown_cancel_entering: true
    tpl_path = REPO_ROOT / "configs" / "examples" / "btc_eth_joint_single_account_v45.yaml"
    raw = yaml.safe_load(tpl_path.read_text(encoding="utf-8"))
    runner_cfg = raw["accounts"]["btc_eth_joint_prod"]["runner"]
    assert runner_cfg["shadow_execution"] == "paper"
    assert runner_cfg["shutdown_cancel_entering"] is True
    # Hard redlines intact
    assert runner_cfg["chase_fallback_to_taker"] is False
    assert raw["accounts"]["btc_eth_joint_prod"]["hedge_mode"] is True
    assert raw["accounts"]["btc_eth_joint_prod"]["policy"]["max_single_risk_pct"] == "0.30"


# ===========================================================================
# P1-03: /livez vs /readyz, graceful shutdown, WatchedFileHandler & secret masking
# ===========================================================================


@pytest.mark.asyncio
async def test_p1_03_livez_vs_readyz_and_healthz_probes(tmp_path: Path) -> None:
    state_db = tmp_path / "state.sqlite"
    tel_db = tmp_path / "telemetry.db"
    audit_db = tmp_path / "self_audit.db"
    for p in (state_db, tel_db, audit_db):
        c = sqlite3.connect(p)
        c.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        c.commit()
        c.close()

    now = [1_700_000_000.0]
    server = HealthMetricsServer(
        host="127.0.0.1",
        port=0,
        sqlite_path=state_db,
        telemetry_db_path=tel_db,
        audit_db_path=audit_db,
        heartbeat_timeout_sec=60.0,
        ws_freshness_threshold_sec=60.0,
        api_error_rate_threshold=0.20,
        bar_lag_sla_sec=900.0,
        clock=lambda: now[0],
    )
    async with server:
        h, p = server.bound_host, server.bound_port
        server.record_heartbeat(now[0])
        server.set_account_status("acc1", "ok", circuit_breaker="closed")
        server.set_ws_freshness("acc1", "BTC/USDT:USDT", 5.0)
        server.set_bar_lag_sec("acc1", 120.0, symbol="BTC/USDT:USDT")
        server.set_ledger_drift("acc1", False)

        # All healthy -> /livez 200, /readyz 200, /healthz 200
        c_live, p_live = await _http_get(h, p, "/livez")
        c_ready, p_ready = await _http_get(h, p, "/readyz")
        c_health, p_health = await _http_get(h, p, "/healthz")
        assert c_live == 200 and p_live["alive"] is True
        assert c_ready == 200 and p_ready["ready"] is True
        assert c_health == 200 and p_health["liveness_ok"] is True

        # Manual /pause and audit_draining: /livez MUST still return 200, /readyz MUST return 503
        server.set_account_status("acc1", "paused", circuit_breaker="closed")
        server.set_audit_status("acc1", draining_active=True, draining_reason="manual_pause")
        c_live2, p_live2 = await _http_get(h, p, "/livez")
        c_ready2, p_ready2 = await _http_get(h, p, "/readyz")
        assert c_live2 == 200
        assert "acc1" in p_live2["paused_accounts"]
        assert "acc1" in p_live2["draining_accounts"]
        assert c_ready2 == 503 and p_ready2["ready"] is False

        # Restore account & audit, test WS stale >= 60s -> /readyz 503
        server.set_account_status("acc1", "ok", circuit_breaker="closed")
        server.set_audit_status("acc1", draining_active=False)
        server.set_ws_freshness("acc1", "BTC/USDT:USDT", 65.0)
        c_ws, p_ws = await _http_get(h, p, "/readyz")
        assert c_ws == 503 and p_ws["checks"]["ws_freshness"]["ok"] is False

        # Restore WS, test 4h bar lag SLA >= 900s -> /readyz 503
        server.set_ws_freshness("acc1", "BTC/USDT:USDT", 3.0)
        server.set_bar_lag_sec("acc1", 950.0, symbol="BTC/USDT:USDT")
        c_lag, p_lag = await _http_get(h, p, "/readyz")
        assert c_lag == 503 and p_lag["checks"]["bar_lag_sla"]["ok"] is False

        # Restore bar lag, test ledger drift -> /readyz 503
        server.set_bar_lag_sec("acc1", 100.0, symbol="BTC/USDT:USDT")
        server.set_ledger_drift("acc1", True, detail="surplus_drift")
        c_dr, p_dr = await _http_get(h, p, "/readyz")
        assert c_dr == 503 and p_dr["checks"]["ledger_drift"]["ok"] is False

        # Restore ledger drift, test API error rate > 0.20 -> /readyz 503
        server.set_ledger_drift("acc1", False)
        server.set_api_error_rate("acc1", 0.50)
        c_err, p_err = await _http_get(h, p, "/readyz")
        assert c_err == 503 and p_err["checks"]["api_error_rate"]["ok"] is False

        # Heartbeat timeout -> /livez MUST return 503
        server.set_api_error_rate("acc1", 0.0)
        now[0] += 120.0
        c_dead, p_dead = await _http_get(h, p, "/livez")
        assert c_dead == 503 and p_dead["status"] == "unhealthy"


@pytest.mark.asyncio
async def test_p1_03_graceful_shutdown_cancels_only_unfilled_entering_and_checkpoints_wal(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "shutdown.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    try:
        runner = ExecutionRunner(
            policy=_make_policy(),
            store=store,
            backend=backend,
            config=RunnerConfig(confirm_live=False, shadow_mode=False, shutdown_cancel_entering=True),
            account_id="acc_test",
        )
        i_unfilled = _make_intent("sd-unfilled-1")
        i_partial = _make_intent("sd-partial-1", symbol="ETH/USDT:USDT", entry_price=Decimal("3000"), stop_loss=Decimal("2800"))
        store.upsert_intent(
            IntentRecord(
                intent_id=i_unfilled.intent_id,
                status=IntentStatus.ENTERING,
                intent=i_unfilled,
                dry_run=True,
                suggested_qty="0.1",
                effective_leverage="2",
                entry_order_id="e-u-1",
                filled_qty="0",
                account_id="acc_test",
            )
        )
        store.upsert_intent(
            IntentRecord(
                intent_id=i_partial.intent_id,
                status=IntentStatus.ENTERING,
                intent=i_partial,
                dry_run=True,
                suggested_qty="1.0",
                effective_leverage="2",
                entry_order_id="e-p-1",
                filled_qty="0.3",
                account_id="acc_test",
            )
        )
        ctx = SimpleNamespace(account_id="acc_test", runner=runner)
        canceled = await _cancel_unfilled_entering_on_shutdown({"acc_test": ctx}, global_enabled=True)
        assert canceled == ["sd-unfilled-1"]
        assert store.get_intent("sd-unfilled-1").status == IntentStatus.CLOSED
        assert store.get_intent("sd-partial-1").status == IntentStatus.ENTERING

        # WAL checkpoint runs cleanly & prefers public thread-safe wal_checkpoint("TRUNCATE")
        _wal_checkpoint_truncate(store, "state_store")

        calls: List[Tuple[str, Optional[str]]] = []

        class _PublicWalStore:
            def __init__(self) -> None:
                self._conn = SimpleNamespace(
                    execute=lambda sql: (_ for _ in ()).throw(AssertionError("不应绕过 wal_checkpoint 直连 _conn"))
                )

            def wal_checkpoint(self, mode: str = "PASSIVE") -> None:
                calls.append(("mode", mode))

        class _NoArgWalStore:
            def wal_checkpoint(self) -> None:
                calls.append(("noarg", None))

        _wal_checkpoint_truncate(_PublicWalStore(), "public_wal")
        _wal_checkpoint_truncate(_NoArgWalStore(), "noarg_wal")
        assert calls == [("mode", "TRUNCATE"), ("noarg", None)]
    finally:
        store.close()


def test_p1_03_logging_watched_file_handler_and_secret_traceback_masking(tmp_path: Path) -> None:
    log_path = tmp_path / "exbot.jsonl"
    buf = io.StringIO()
    lg = configure_logging(
        log_file=log_path,
        json_format=True,
        stream=buf,
        logger_name="exbot.test_p1_03",
    )
    file_handlers = [h for h in lg.handlers if isinstance(h, WatchedFileHandler)]
    rot_handlers = [h for h in lg.handlers if isinstance(h, RotatingFileHandler)]
    assert len(file_handlers) == 1
    assert len(rot_handlers) == 0

    # Direct pattern checks
    raw_msg = (
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secretpayload "
        "EXBOT_AI_API_KEY=ai_key_999999 "
        "token=sk-1234567890abcdef123456 "
        "TELEGRAM_BOT_TOKEN=123456:ABCDEF_secret_tg_tok"
    )
    masked = mask_secrets(raw_msg)
    assert "secretpayload" not in masked
    assert "ai_key_999999" not in masked
    assert "sk-1234567890abcdef123456" not in masked
    assert "ABCDEF_secret_tg_tok" not in masked
    assert "sk-***" in masked

    # Traceback masking through SecretMaskingFilter (both JSON and plain text)
    plain_buf = io.StringIO()
    plain_lg = configure_logging(
        json_format=False,
        stream=plain_buf,
        logger_name="exbot.test_p1_03_plain",
    )
    try:
        raise RuntimeError("HTTP failed Authorization: Bearer my_super_secret_jwt_123 sk-abcdef1234567890xy")
    except RuntimeError:
        lg.exception("request failed")
        plain_lg.exception("request failed plain")

    json_line = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert "my_super_secret_jwt_123" not in json_line.get("exc", "")
    assert "sk-abcdef1234567890xy" not in json_line.get("exc", "")
    plain_out = plain_buf.getvalue()
    assert "my_super_secret_jwt_123" not in plain_out
    assert "sk-abcdef1234567890xy" not in plain_out

    # logrotate config must not use copytruncate
    lr_txt = (REPO_ROOT / "deploy" / "logrotate-exbot").read_text(encoding="utf-8")
    assert "copytruncate" not in lr_txt
    assert "create " in lr_txt


# ===========================================================================
# P1-04: 死人开关 (sd_notify + 外部心跳) 与 SQLite 热备脚本
# ===========================================================================


@pytest.mark.asyncio
@pytest.mark.skipif(not _HAS_AF_UNIX, reason="Windows 无 AF_UNIX socket")
async def test_p1_04_sd_notify_and_deadman_heartbeat_manager(tmp_path: Path) -> None:
    # 1. Non-systemd environment silently skips
    assert sd_notify("READY=1", notify_socket="") is False

    # 2. Real AF_UNIX DGRAM socket receives READY=1 & WATCHDOG=1
    sock_path = str(tmp_path / "notify.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    srv.bind(sock_path)
    srv.settimeout(1.0)
    try:
        now = [100.0]
        pinged_urls: List[str] = []

        async def _fake_ping(url: str, *, timeout_sec: float = 5.0) -> bool:
            pinged_urls.append(url)
            return True

        mgr = DeadManHeartbeatManager(
            heartbeat_url="https://hc-ping.example.test/abc",
            external_interval_sec=60.0,
            notify_socket=sock_path,
            clock=lambda: now[0],
        )
        assert mgr.notify_ready() is True
        assert srv.recv(128).decode("utf-8") == "READY=1"

        with patch("exbot.live.ping_external_heartbeat", side_effect=_fake_ping):
            assert mgr.on_reconcile_completed() is True
            assert srv.recv(128).decode("utf-8") == "WATCHDOG=1"
            await asyncio.sleep(0.02)
            assert len(pinged_urls) == 1

            # Within 60s -> WATCHDOG=1 still sent, external ping throttled
            now[0] += 30.0
            assert mgr.on_reconcile_completed() is True
            assert srv.recv(128).decode("utf-8") == "WATCHDOG=1"
            await asyncio.sleep(0.02)
            assert len(pinged_urls) == 1

            # After 60s -> external ping fires again
            now[0] += 31.0
            assert mgr.on_reconcile_completed() is True
            assert srv.recv(128).decode("utf-8") == "WATCHDOG=1"
            await asyncio.sleep(0.02)
            assert len(pinged_urls) == 2

        await mgr.close()
    finally:
        srv.close()

    # 3. Unreachable external heartbeat degrades gracefully (never raises)
    ok = await ping_external_heartbeat("http://127.0.0.1:1/dead", timeout_sec=0.5)
    assert ok is False


def test_p1_04_backup_trading_state_real_sqlite_hot_backup_integrity_and_retention(
    tmp_path: Path,
) -> None:
    script_path = REPO_ROOT / "scripts" / "backup_trading_state.py"
    assert script_path.is_file()
    spec = importlib.util.spec_from_file_location("backup_trading_state", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    out_dir = tmp_path / "backups"
    data_dir.mkdir()
    (state_dir / "btc_eth_joint_prod").mkdir(parents=True)
    out_dir.mkdir()

    # Create 3 real WAL-mode SQLite DBs with rows
    state_db = data_dir / "exbot_state.sqlite"
    tel_db = state_dir / "telemetry.db"
    audit_db = state_dir / "self_audit.db"
    for idx, db_p in enumerate((state_db, tel_db, audit_db), start=1):
        conn = sqlite3.connect(db_p)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
        conn.execute("INSERT INTO items (id, val) VALUES (?, ?)", (idx, f"payload-{idx}"))
        conn.commit()
        conn.close()

    (state_dir / "btc_eth_joint_prod" / "virtual_ledger.json").write_text(
        json.dumps({"account_id": "btc_eth_joint_prod", "positions": {}}),
        encoding="utf-8",
    )

    # Plant an expired backup snapshot (> 30 days old) and a recent one
    now_dt = datetime(2026, 12, 12, 6, 0, 0, tzinfo=timezone.utc)
    old_snap = out_dir / "exbot_backup_20261001T000000Z.tar.gz"
    old_snap.write_bytes(b"old")
    old_mtime = now_dt.timestamp() - (45 * 86400)
    os.utime(old_snap, (old_mtime, old_mtime))

    fresh_snap = out_dir / "exbot_backup_20261210T000000Z.tar.gz"
    fresh_snap.write_bytes(b"fresh")
    fresh_mtime = now_dt.timestamp() - (2 * 86400)
    os.utime(fresh_snap, (fresh_mtime, fresh_mtime))

    # 1. Plain hot backup + integrity check + pruning
    summary = mod.create_backup_bundle(
        state_db=state_db,
        telemetry_db=tel_db,
        audit_db=audit_db,
        state_dir=state_dir,
        output_dir=out_dir,
        retain_days=30,
        now_utc=now_dt,
    )
    assert summary["status"] == "ok"
    assert summary["encrypted"] is False
    assert summary["rclone_synced"] is False
    assert len(summary["databases"]) == 3
    assert all(d["integrity_check"] == "ok" for d in summary["databases"])
    assert summary["json_files_count"] == 1
    assert str(old_snap) in summary["pruned_files"]
    assert not old_snap.exists()
    assert fresh_snap.exists()

    archive = Path(summary["archive_path"])
    assert archive.is_file()
    with tarfile.open(archive, "r:gz") as tf:
        names = set(tf.getnames())
        assert "manifest.json" in names
        assert "db/exbot_state.sqlite" in names
        assert "db/telemetry.db" in names
        assert "db/self_audit.db" in names
        assert "json/btc_eth_joint_prod/virtual_ledger.json" in names
        # Extract one DB and verify data survived intact
        extract_dir = tmp_path / "extracted"
        tf.extract("db/exbot_state.sqlite", path=extract_dir)
        c_chk = sqlite3.connect(extract_dir / "db" / "exbot_state.sqlite")
        try:
            assert c_chk.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert c_chk.execute("SELECT val FROM items WHERE id = 1").fetchone() == ("payload-1",)
        finally:
            c_chk.close()

    # 2. Optional age encryption & rclone sync invocation
    cmds: List[List[str]] = []

    def _fake_run(cmd: List[str], check: bool = False, **kwargs: Any) -> Any:
        cmds.append(list(cmd))
        if cmd[0] == "age":
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"age-encrypted-bytes")
        return SimpleNamespace(returncode=0)

    with patch.object(mod.subprocess, "run", side_effect=_fake_run):
        enc_summary = mod.create_backup_bundle(
            state_db=state_db,
            telemetry_db=tel_db,
            audit_db=audit_db,
            state_dir=state_dir,
            output_dir=out_dir,
            age_recipient="age1examplepublickey",
            rclone_remote="s3:exbot-backups/prod",
            retain_days=30,
            now_utc=datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc),
        )
    assert enc_summary["encrypted"] is True
    assert enc_summary["rclone_synced"] is True
    assert enc_summary["archive_path"].endswith(".tar.gz.age")
    assert cmds[0][0] == "age" and "age1examplepublickey" in cmds[0]
    assert cmds[1][0] == "rclone" and "s3:exbot-backups/prod" in cmds[1]


def test_p1_04_systemd_units_watchdog_and_backup_timer() -> None:
    # exbot.service: Type=notify, WatchdogSec=120s, TimeoutStopSec=60
    svc_parser = configparser.ConfigParser(interpolation=None, strict=False)
    svc_parser.read(REPO_ROOT / "deploy" / "exbot.service", encoding="utf-8")
    assert svc_parser["Service"]["Type"] == "notify"
    assert svc_parser["Service"]["WatchdogSec"] == "120s"
    assert svc_parser["Service"]["TimeoutStopSec"] == "60"

    # exbot-backup.service & exbot-backup.timer
    b_svc = configparser.ConfigParser(interpolation=None, strict=False)
    b_svc.read(REPO_ROOT / "deploy" / "exbot-backup.service", encoding="utf-8")
    assert b_svc["Service"]["Type"] == "oneshot"
    assert "backup_trading_state.py" in b_svc["Service"]["ExecStart"]

    b_tmr = configparser.ConfigParser(interpolation=None, strict=False)
    b_tmr.read(REPO_ROOT / "deploy" / "exbot-backup.timer", encoding="utf-8")
    assert "00/6:00:00" in b_tmr["Timer"]["OnCalendar"]
    assert b_tmr["Timer"]["Unit"] == "exbot-backup.service"
