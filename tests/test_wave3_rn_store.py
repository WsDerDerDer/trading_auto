# -*- coding: utf-8 -*-
"""Wave 3 Track 2 (RN + Store + State Machine + Virtual Ledger) 4 项 P2 加固单测。

覆盖：
  - AUD-RN-P2-01 (store.py): 乐观锁 CAS、BEGIN IMMEDIATE 写事务、原子归档落盘 + id <= max_archived_id 精确删除
  - AUD-RN-P2-02 (state_machine.py / runner.py): CLOSING -> ACTIVE 合法迁移与统一 _set_status 调用
  - AUD-RN-P2-03 (runner.py): _oob_counts / _not_found_counts 持久化对齐与 _get_op_lock 跨 loop 元数据重置
  - AUD-RN-P2-04 (virtual_ledger.py): PersistentVirtualLedger.save() 跨进程 flock + 文件/父目录 fsync
"""

from __future__ import annotations

import asyncio

try:  # POSIX only
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest

from exbot.intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.risk import AccountRiskPolicy, RiskGuard
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.state_machine import (
    ALLOWED_TRANSITIONS,
    InvalidTransitionError,
    assert_transition,
    can_transition,
)
from exbot.store import ConcurrencyError, IntentRecord, IntentStore, OptimisticLockError
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.models import MarketPrecision, OrderResult, OrderStatus, Side, Ticker


def _prec() -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.1"),
        amount_step=Decimal("0.01"),
        min_amount=Decimal("0.01"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )


def _policy() -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("2000"),
        max_open_positions=5,
        max_leverage=Decimal("5"),
        allow_live=False,
    )


def _make_intent(
    intent_id: str = "w3-001",
    *,
    symbol: str = "BTC/USDT:USDT",
    direction: TradeDirection = TradeDirection.LONG,
    entry: Decimal = Decimal("100.0"),
    sl: Decimal = Decimal("95.0"),
    dry_run: bool = True,
    account_id: str = "default",
    strategy_id: Optional[str] = "strat_a",
) -> TradeIntent:
    tp1_px = Decimal("110.0") if direction == TradeDirection.LONG else Decimal("90.0")
    tp2_px = Decimal("120.0") if direction == TradeDirection.LONG else Decimal("80.0")
    return TradeIntent(
        intent_id=intent_id,
        exchange="okx",
        market_type="cross",
        symbol=symbol,
        risk_budget_quote=Decimal("50"),
        direction=direction,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=entry,
        stop_loss=sl,
        take_profits=[
            TakeProfitTarget(price=tp1_px, ratio=Decimal("0.5")),
            TakeProfitTarget(price=tp2_px, ratio=Decimal("0.5")),
        ],
        leverage=Decimal("2"),
        max_notional_quote=Decimal("1000"),
        dry_run=dry_run,
        account_id=account_id,
        strategy_id=strategy_id,
    )


def _make_record(
    intent_id: str = "w3-001",
    *,
    status: IntentStatus = IntentStatus.ENTERING,
    filled_qty: str = "0",
    entry_order_ids: Optional[List[str]] = None,
    stop_order_id: Optional[str] = None,
    tp_order_ids: Optional[List[str]] = None,
    close_order_id: Optional[str] = None,
    client_order_ids: Optional[Dict[str, Any]] = None,
) -> IntentRecord:
    intent = _make_intent(intent_id)
    return IntentRecord(
        intent_id=intent_id,
        status=status,
        intent=intent,
        dry_run=True,
        suggested_qty="2.00",
        effective_leverage="2",
        entry_order_ids=list(entry_order_ids or []),
        stop_order_id=stop_order_id,
        tp_order_ids=list(tp_order_ids or []),
        close_order_id=close_order_id,
        filled_qty=filled_qty,
        avg_entry_price="100.0" if Decimal(filled_qty) > 0 else None,
        client_order_ids=dict(client_order_ids or {}),
        created_ts_ms=1_700_000_000_000,
        updated_ts_ms=1_700_000_000_000,
    )


# ========================================================================= #
# AUD-RN-P2-01: IntentStore 乐观锁 CAS + BEGIN IMMEDIATE + 原子审计归档
# ========================================================================= #


class TestStoreOptimisticLockAndTx:
    def test_upsert_intent_backward_compat_and_cas_success(self, tmp_path: Path) -> None:
        store = IntentStore(tmp_path / "intents.db")
        try:
            rec = _make_record("cas-1", status=IntentStatus.ENTERING)
            assert rec.version == 0

            # 默认 expected_version=None 保持向后兼容并递增 version
            store.upsert_intent(rec)
            assert rec.version == 1
            loaded = store.get_intent("cas-1")
            assert loaded is not None and loaded.version == 1

            # 传入正确 expected_version=1 执行 CAS 更新并递增 version -> 2
            loaded.status = IntentStatus.ACTIVE
            loaded.filled_qty = "2.00"
            store.upsert_intent(loaded, expected_version=1)
            assert loaded.version == 2

            reloaded = store.get_intent("cas-1")
            assert reloaded is not None
            assert reloaded.version == 2
            assert reloaded.status == IntentStatus.ACTIVE
            assert reloaded.filled_qty == "2.00"
        finally:
            store.close()

    def test_upsert_intent_cas_conflict_raises_and_preserves_state(self, tmp_path: Path) -> None:
        store = IntentStore(tmp_path / "intents.db")
        try:
            rec = _make_record("cas-2", status=IntentStatus.ENTERING)
            store.upsert_intent(rec)  # version -> 1

            stale = store.get_intent("cas-2")
            fresh = store.get_intent("cas-2")
            assert stale is not None and fresh is not None

            # fresh 先提交成功，version 1 -> 2
            fresh.status = IntentStatus.ACTIVE
            store.upsert_intent(fresh, expected_version=1)
            assert fresh.version == 2

            # stale 仍持有 expected_version=1，CAS 必须失败且不改写 DB 与 stale.version
            stale.status = IntentStatus.REJECTED
            with pytest.raises(OptimisticLockError) as exc_info:
                store.upsert_intent(stale, expected_version=1)
            assert isinstance(exc_info.value, ConcurrencyError)
            assert stale.version == 1

            db_rec = store.get_intent("cas-2")
            assert db_rec is not None
            assert db_rec.version == 2
            assert db_rec.status == IntentStatus.ACTIVE

            # 不存在的 intent_id 传入 expected_version 也应触发 OptimisticLockError
            missing = _make_record("cas-missing")
            with pytest.raises(OptimisticLockError):
                store.upsert_intent(missing, expected_version=0)
        finally:
            store.close()

    def test_upsert_intent_with_event_cas_rolls_back_event_on_conflict(self, tmp_path: Path) -> None:
        store = IntentStore(tmp_path / "intents.db")
        try:
            rec = _make_record("cas-ev-1", status=IntentStatus.ENTERING)
            store.upsert_intent(rec)  # version -> 1

            # 正确版本号：意图与事件同时原子落盘
            rec.status = IntentStatus.ACTIVE
            store.upsert_intent_with_event(
                rec,
                "activated",
                {"ok": True},
                ts_ms=1000,
                expected_version=1,
            )
            assert rec.version == 2
            assert len(store.list_events("cas-ev-1")) == 1

            # 过期版本号：抛 OptimisticLockError，且事务回滚，不写入新事件
            rec.status = IntentStatus.CLOSING
            with pytest.raises(OptimisticLockError):
                store.upsert_intent_with_event(
                    rec,
                    "stale_closing",
                    {"ok": False},
                    ts_ms=2000,
                    expected_version=1,
                )
            assert rec.version == 2
            db_rec = store.get_intent("cas-ev-1")
            assert db_rec is not None and db_rec.status == IntentStatus.ACTIVE
            events = store.list_events("cas-ev-1")
            assert len(events) == 1
            assert events[0]["event_type"] == "activated"
        finally:
            store.close()

    def test_write_transactions_use_begin_immediate(self, tmp_path: Path) -> None:
        store = IntentStore(tmp_path / "tx.db")
        traced: List[str] = []
        try:
            store._conn.set_trace_callback(traced.append)
            rec = _make_record("tx-1")
            store.upsert_intent(rec)
            store.upsert_intent_with_event(rec, "ev1", {"a": 1}, ts_ms=100)
            store.record_event("tx-1", "ev2", {"b": 2}, ts_ms=200)
            store.set_runner_pause_state("default", paused=True, reason="test")
            store.archive_old_audit_events(older_than_ts_ms=150)

            begin_stmts = [s.strip().upper() for s in traced if s.strip().upper().startswith("BEGIN")]
            assert len(begin_stmts) >= 5
            assert all(s == "BEGIN IMMEDIATE" for s in begin_stmts), f"Unexpected BEGIN statements: {begin_stmts}"
        finally:
            store._conn.set_trace_callback(None)
            store.close()

    def test_archive_old_audit_events_atomic_replace_and_id_bound_delete(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        db_path = tmp_path / "archive.db"
        archive_file = tmp_path / "archives" / "audit.jsonl"
        store = IntentStore(db_path)
        try:
            store.record_event("i1", "e1", {"n": 1}, ts_ms=100)
            store.record_event("i1", "e2", {"n": 2}, ts_ms=200)
            store.record_event("i1", "e3", {"n": 3}, ts_ms=500)

            # 1) 若原子落盘（os.replace）失败，绝不删除 DB 中任何事件且清理临时文件
            orig_replace = os.replace

            def _boom_replace(src: Any, dst: Any) -> None:
                raise OSError("disk full simulated")

            monkeypatch.setattr(os, "replace", _boom_replace)
            with pytest.raises(OSError, match="disk full simulated"):
                store.archive_old_audit_events(older_than_ts_ms=300, archive_path=archive_file)
            assert len(store.list_events("i1")) == 3
            assert not archive_file.exists()
            assert list(archive_file.parent.glob("*.tmp")) == []

            # 2) 恢复 os.replace；在 os.replace 被调用的瞬间通过独立连接插入一条 ts_ms < 300 但 id 更大的新记录，
            # 验证 DELETE 仅删除 id <= max_archived_id，绝不误删未归档的新记录！
            fsync_calls: List[int] = []
            orig_fsync = os.fsync

            def _spy_fsync(fd: int) -> None:
                fsync_calls.append(fd)
                orig_fsync(fd)

            injected = {"done": False}

            def _inject_and_replace(src: Any, dst: Any) -> None:
                orig_replace(src, dst)
                if not injected["done"]:
                    injected["done"] = True
                    other = sqlite3.connect(str(db_path), timeout=5.0)
                    try:
                        other.execute(
                            "INSERT INTO audit_events (ts_ms, intent_id, event_type, payload_json, account_id) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (150, "i1", "late_old_event", json.dumps({"n": 99}), "default"),
                        )
                        other.commit()
                    finally:
                        other.close()

            monkeypatch.setattr(os, "fsync", _spy_fsync)
            monkeypatch.setattr(os, "replace", _inject_and_replace)

            deleted = store.archive_old_audit_events(older_than_ts_ms=300, archive_path=archive_file)
            assert deleted == 2
            assert len(fsync_calls) >= 1

            # 归档文件中恰好包含最初的 e1/e2
            lines = [json.loads(line) for line in archive_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert [x["event_type"] for x in lines] == ["e1", "e2"]

            # DB 中仍保留 late_old_event（id > max_archived_id）和 e3（ts_ms >= 300）
            remaining = store.list_events("i1")
            assert [e["event_type"] for e in remaining] == ["e3", "late_old_event"]

            # 3) 二次归档到同一 archive_file：原子保留旧行并追加 late_old_event
            monkeypatch.setattr(os, "replace", orig_replace)
            deleted2 = store.archive_old_audit_events(older_than_ts_ms=300, archive_path=archive_file)
            assert deleted2 == 1
            lines2 = [json.loads(line) for line in archive_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert [x["event_type"] for x in lines2] == ["e1", "e2", "late_old_event"]
            assert [e["event_type"] for e in store.list_events("i1")] == ["e3"]
        finally:
            store.close()


# ========================================================================= #
# AUD-RN-P2-02: CLOSING -> ACTIVE 状态机迁移与 runner._set_status 一致性
# ========================================================================= #


class TestClosingToActiveTransition:
    def test_state_machine_allows_closing_to_active(self) -> None:
        assert IntentStatus.ACTIVE in ALLOWED_TRANSITIONS[IntentStatus.CLOSING]
        assert can_transition(IntentStatus.CLOSING, IntentStatus.ACTIVE) is True
        assert_transition(IntentStatus.CLOSING, IntentStatus.ACTIVE, intent_id="sm-1")

        # 终态仍然禁止回滚到 ACTIVE
        for terminal in (IntentStatus.CLOSED, IntentStatus.REJECTED, IntentStatus.EXPIRED):
            assert can_transition(terminal, IntentStatus.ACTIVE) is False
            with pytest.raises(InvalidTransitionError):
                assert_transition(terminal, IntentStatus.ACTIVE, intent_id="sm-term")

    def test_runner_has_no_direct_status_assignment_outside_set_status(self) -> None:
        runner_src = Path(__file__).resolve().parents[1] / "src" / "exbot" / "runner.py"
        text = runner_src.read_text(encoding="utf-8")
        direct_assigns = [
            (lineno, line.strip())
            for lineno, line in enumerate(text.splitlines(), 1)
            if re.search(r"\.status\s*=[^=]", line)
        ]
        assert len(direct_assigns) == 1, f"Found direct .status assignment bypassing _set_status: {direct_assigns}"
        assert direct_assigns[0][1] == "rec.status = new_status"

    def test_reconcile_closing_cancel_reverts_to_active_via_set_status(self, tmp_path: Path) -> None:
        store = IntentStore(tmp_path / "reconcile.db")
        backend = DryRunBackend()
        backend.set_price("BTC/USDT:USDT", Decimal("100.0"))
        runner = ExecutionRunner(
            store=store,
            backend=backend,
            policy=_policy(),
            config=RunnerConfig(),
        )
        try:
            rec = _make_record(
                "closing-rb-1",
                status=IntentStatus.CLOSING,
                filled_qty="2.00",
                close_order_id="close-ord-1",
            )
            store.upsert_intent(rec)

            # 模拟 close_order_id 已被交易所撤销
            backend.fetch_order = AsyncMock(  # type: ignore[method-assign]
                return_value=OrderResult(
                    id="close-ord-1",
                    client_id="cid-close-1",
                    status=OrderStatus.CANCELED,
                    side=Side.SELL,
                    price=Decimal("100.0"),
                    amount=Decimal("2.00"),
                    filled=Decimal("0"),
                    remaining=Decimal("2.00"),
                )
            )

            set_status_calls: List[tuple[IntentStatus, IntentStatus]] = []
            orig_set_status = runner._set_status

            def _spy_set_status(r: IntentRecord, nxt: IntentStatus) -> None:
                set_status_calls.append((r.status, nxt))
                orig_set_status(r, nxt)

            runner._set_status = _spy_set_status  # type: ignore[method-assign]

            updated = asyncio.run(runner.reconcile_intent("closing-rb-1", precision=_prec()))
            assert updated is not None
            assert updated.status == IntentStatus.ACTIVE
            assert updated.close_order_id is None
            assert (IntentStatus.CLOSING, IntentStatus.ACTIVE) in set_status_calls
            ev_types = [e["event_type"] for e in store.list_events("closing-rb-1")]
            assert "force_exit_canceled" in ev_types
        finally:
            store.close()


# ========================================================================= #
# AUD-RN-P2-03: _oob_counts / _not_found_counts 持久化 + _get_op_lock 跨 loop 重置
# ========================================================================= #


class TestPersistentCountersAndCrossLoopLock:
    def _build_runner(
        self,
        store: IntentStore,
        *,
        backend: Optional[DryRunBackend] = None,
        not_found_threshold: int = 3,
        chase_max_oob_checks: int = 3,
    ) -> ExecutionRunner:
        if backend is None:
            b = DryRunBackend()
            b.set_price("BTC/USDT:USDT", Decimal("100.0"))
        else:
            b = backend
        return ExecutionRunner(
            store=store,
            backend=b,
            policy=_policy(),
            config=RunnerConfig(
                order_not_found_terminal_threshold=not_found_threshold,
                chase_max_oob_checks=chase_max_oob_checks,
            ),
        )

    def test_oob_count_persists_across_runner_restart_and_clears(self, tmp_path: Path) -> None:
        db_path = tmp_path / "oob.db"
        store1 = IntentStore(db_path)
        try:
            rec = _make_record("oob-1", status=IntentStatus.ENTERING, entry_order_ids=["e-1"])
            store1.upsert_intent(rec)

            r1 = self._build_runner(store1)
            assert r1._get_oob_count(rec) == 0
            r1._set_oob_count(rec, 2)
            assert r1._oob_counts["oob-1"] == 2
            assert rec.client_order_ids["_oob_count"] == 2
        finally:
            store1.close()

        # 模拟进程重启：全新 IntentStore + 全新 ExecutionRunner（内存 _oob_counts 为空）
        store2 = IntentStore(db_path)
        try:
            r2 = self._build_runner(store2)
            assert r2._oob_counts == {}
            reloaded = store2.get_intent("oob-1")
            assert reloaded is not None
            assert r2._get_oob_count(reloaded) == 2
            assert r2._oob_counts["oob-1"] == 2

            # 清零后内存与持久化均移除
            r2._set_oob_count(reloaded, 0)
            assert "oob-1" not in r2._oob_counts
            assert "_oob_count" not in reloaded.client_order_ids
            after_clear = store2.get_intent("oob-1")
            assert after_clear is not None
            assert "_oob_count" not in after_clear.client_order_ids
        finally:
            store2.close()

    def test_not_found_count_persists_across_runner_restart_and_resets_on_success(
        self,
        tmp_path: Path,
    ) -> None:
        db_path = tmp_path / "nf.db"
        store1 = IntentStore(db_path)
        try:
            rec = _make_record("nf-1", status=IntentStatus.ACTIVE, filled_qty="2.00", stop_order_id="sl-99")
            store1.upsert_intent(rec)

            b1 = DryRunBackend()
            b1.fetch_order = AsyncMock(side_effect=RuntimeError("Order does not exist (-2011)"))  # type: ignore[method-assign]
            r1 = self._build_runner(store1, backend=b1, not_found_threshold=3)

            # 连续 2 次查无订单（未达阈值 3）
            res1 = asyncio.run(
                r1._safe_fetch_order("sl-99", "BTC/USDT:USDT", intent_id="nf-1", role="stop_loss", now_ms=1000, rec=rec)
            )
            res2 = asyncio.run(
                r1._safe_fetch_order("sl-99", "BTC/USDT:USDT", intent_id="nf-1", role="stop_loss", now_ms=2000, rec=rec)
            )
            assert res1 is None and res2 is None
            assert rec.client_order_ids["_not_found_counts"]["stop_loss:sl-99"] == 2
        finally:
            store1.close()

        # 模拟重启：新 Runner 内存 _not_found_counts 为空，第 3 次查无订单直接达到阈值 3 并合成 CANCELED
        store2 = IntentStore(db_path)
        try:
            b2 = DryRunBackend()
            b2.fetch_order = AsyncMock(side_effect=RuntimeError("Order not found (-2011)"))  # type: ignore[method-assign]
            r2 = self._build_runner(store2, backend=b2, not_found_threshold=3)
            assert r2._not_found_counts == {}

            reloaded = store2.get_intent("nf-1")
            assert reloaded is not None
            res3 = asyncio.run(
                r2._safe_fetch_order(
                    "sl-99", "BTC/USDT:USDT", intent_id="nf-1", role="stop_loss", now_ms=3000, rec=reloaded
                )
            )
            assert res3 is not None
            assert res3.status == OrderStatus.CANCELED
            assert reloaded.client_order_ids["_not_found_counts"]["stop_loss:sl-99"] == 3

            # 若随后成功查到订单，应同步清零内存与持久化计数
            b2.fetch_order = AsyncMock(  # type: ignore[method-assign]
                return_value=OrderResult(
                    id="sl-99",
                    client_id=None,
                    status=OrderStatus.OPEN,
                    side=Side.SELL,
                    price=Decimal("95.0"),
                    amount=Decimal("2.00"),
                    filled=Decimal("0"),
                    remaining=Decimal("2.00"),
                )
            )
            res4 = asyncio.run(
                r2._safe_fetch_order(
                    "sl-99", "BTC/USDT:USDT", intent_id="nf-1", role="stop_loss", now_ms=4000, rec=reloaded
                )
            )
            assert res4 is not None and res4.status == OrderStatus.OPEN
            assert "nf-1:stop_loss:sl-99" not in r2._not_found_counts
            after_ok = store2.get_intent("nf-1")
            assert after_ok is not None
            assert "_not_found_counts" not in after_ok.client_order_ids
        finally:
            store2.close()

    def test_get_op_lock_resets_stale_metadata_across_event_loops(self, tmp_path: Path) -> None:
        store = IntentStore(tmp_path / "lock.db")
        runner = self._build_runner(store)
        try:
            loop1 = asyncio.new_event_loop()
            try:
                async def _phase1() -> tuple[asyncio.Lock, asyncio.Task[Any]]:
                    lock1 = runner._get_op_lock()
                    # 模拟旧 loop 遗留的锁元数据（如旧 loop 异常中断未释放）
                    runner._op_lock_owner = asyncio.current_task()
                    runner._op_lock_depth = 3
                    runner._collect_lock = asyncio.Lock()
                    return lock1, asyncio.current_task()  # type: ignore[return-value]

                lock1, old_task = loop1.run_until_complete(_phase1())
                assert runner._op_lock_loop is loop1
                assert runner._op_lock_owner is old_task
                assert runner._op_lock_depth == 3
                assert runner._collect_lock is not None
            finally:
                loop1.close()

            loop2 = asyncio.new_event_loop()
            try:
                async def _phase2() -> None:
                    lock2 = runner._get_op_lock()
                    assert lock2 is not lock1
                    assert runner._op_lock_loop is loop2
                    assert runner._op_lock_owner is None
                    assert runner._op_lock_depth == 0
                    assert runner._collect_lock is None

                    # 在新 loop 上正常重入 _exclusive()，不报 bound to a different event loop
                    async with runner._exclusive():
                        assert runner._op_lock_depth == 1
                        async with runner._exclusive():
                            assert runner._op_lock_depth == 2
                    assert runner._op_lock_owner is None
                    assert runner._op_lock_depth == 0

                loop2.run_until_complete(_phase2())
            finally:
                loop2.close()
        finally:
            store.close()


# ========================================================================= #
# AUD-RN-P2-04: PersistentVirtualLedger.save() flock + file/dir fsync
# ========================================================================= #


class TestVirtualLedgerAtomicSaveAndFlock:
    @pytest.mark.skipif(fcntl is None, reason="fcntl.flock 仅 POSIX 可用，Windows 无对应语义")
    def test_save_uses_flock_file_fsync_replace_and_dir_fsync(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        state_path = tmp_path / "vl" / "virtual_ledger_acc1.json"
        ledger = PersistentVirtualLedger(
            state_path=state_path,
            symbol="BTC/USDT:USDT",
            account_id="acc1",
            strategy_ids=("strat_a",),
        )

        events: List[str] = []
        orig_flock = fcntl.flock
        orig_fsync = os.fsync
        orig_replace = os.replace
        orig_open = os.open

        dir_fds: set[int] = set()

        def _spy_flock(fd: int, op: int) -> None:
            if op == fcntl.LOCK_EX:
                events.append("flock_ex")
            elif op == fcntl.LOCK_UN:
                events.append("flock_un")
            orig_flock(fd, op)

        def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            fd = orig_open(path, flags, *args, **kwargs)
            if str(path) == str(state_path.parent) and flags == os.O_RDONLY:
                dir_fds.add(fd)
            return fd

        def _spy_fsync(fd: int) -> None:
            events.append("dir_fsync" if fd in dir_fds else "file_fsync")
            orig_fsync(fd)

        def _spy_replace(src: Any, dst: Any) -> None:
            events.append("replace")
            orig_replace(src, dst)

        monkeypatch.setattr(fcntl, "flock", _spy_flock)
        monkeypatch.setattr(os, "open", _spy_open)
        monkeypatch.setattr(os, "fsync", _spy_fsync)
        monkeypatch.setattr(os, "replace", _spy_replace)

        ledger.record_fill("strat_a", signed_qty=Decimal("1.5"), price=Decimal("100.0"), persist=True)

        assert events == ["flock_ex", "file_fsync", "replace", "dir_fsync", "flock_un"]
        lock_file = state_path.parent / f".{state_path.name}.lock"
        assert lock_file.exists()
        assert state_path.exists()
        reloaded = PersistentVirtualLedger(state_path=state_path, symbol="BTC/USDT:USDT", account_id="acc1")
        assert reloaded.get_position("strat_a").qty == Decimal("1.5")

    @pytest.mark.skipif(fcntl is None, reason="fcntl.flock 仅 POSIX 可用，Windows 无对应语义")
    def test_save_respects_cross_process_flock_exclusion(self, tmp_path: Path) -> None:
        state_path = tmp_path / "virtual_ledger_proc.json"
        lock_path = state_path.parent / f".{state_path.name}.lock"
        src_root = str(Path(__file__).resolve().parents[1] / "src")

        # 父进程先持有排他 flock，验证子进程调用 save() 会阻塞直到父进程释放锁
        with lock_path.open("a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            script = (
                "import sys, time\n"
                f"sys.path.insert(0, {src_root!r})\n"
                "from decimal import Decimal\n"
                "from exbot.virtual_ledger import PersistentVirtualLedger\n"
                f"vl = PersistentVirtualLedger(state_path={str(state_path)!r}, symbol='BTC/USDT:USDT', account_id='acc1', strategy_ids=('strat_a',))\n"
                "print('READY', flush=True)\n"
                "t0 = time.monotonic()\n"
                "vl.record_fill('strat_a', signed_qty=Decimal('3.0'), price=Decimal('200.0'), persist=True)\n"
                "print(f'{time.monotonic() - t0:.4f}', flush=True)\n"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert proc.stdout is not None
            ready_line = proc.stdout.readline().strip()
            assert ready_line == "READY"
            time.sleep(0.25)
            assert proc.poll() is None, "Child save() should block while parent holds flock"
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

        out, err = proc.communicate(timeout=10)
        assert proc.returncode == 0, f"Child failed: {err}"
        elapsed = float(out.strip())
        assert elapsed >= 0.15
        parsed = json.loads(state_path.read_text(encoding="utf-8"))
        assert parsed["positions"]["strat_a"]["qty"] == "3.0"
