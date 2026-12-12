# -*- coding: utf-8 -*-
"""exbot SQLite 状态与审计持久化（IntentStore）。

记录每个 :class:`TradeIntent` 的生命周期状态、关联订单（入场单 / 原生 Stop-Market 止损单 /
分批止盈单 / 独立强平单）、幂等 ``client_order_ids`` 与不可变审计事件，
支持多账号隔离查询、老库自动迁移、WAL 检查点与旧审计事件归档（P2-04）。
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sqlite3
import tempfile
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Mapping, Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

from .intent import IntentStatus, TradeIntent

__all__ = [
    "ConcurrencyError",
    "OptimisticLockError",
    "StrategyCircuitSnapshot",
    "IntentRecord",
    "IntentStore",
]


class ConcurrencyError(RuntimeError):
    """数据库并发写冲突异常基类（AUD-RN-P2-01）。"""


class OptimisticLockError(ConcurrencyError):
    """乐观锁 CAS 版本号不匹配异常（AUD-RN-P2-01）。"""

_VALID_WAL_MODES = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})
_ZERO = Decimal("0")


@dataclass(frozen=True)
class StrategyCircuitSnapshot:
    """持久化策略级熔断状态快照（Module 2 §3.2.1）。"""

    account_id: str
    symbol: str
    strategy_id: str
    action: str
    consecutive_rejects: int
    paused: bool
    pause_reason: Optional[str] = None
    last_reject_code: Optional[str] = None
    last_reject_detail: Optional[str] = None
    last_reject_ts_ms: int = 0
    last_fill_ts_ms: int = 0
    updated_ts_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "account_id": self.account_id,
            "symbol": self.symbol,
            "strategy_id": self.strategy_id,
            "action": self.action,
            "consecutive_rejects": self.consecutive_rejects,
            "paused": self.paused,
            "pause_reason": self.pause_reason,
            "last_reject_code": self.last_reject_code,
            "last_reject_detail": self.last_reject_detail,
            "last_reject_ts_ms": self.last_reject_ts_ms,
            "last_fill_ts_ms": self.last_fill_ts_ms,
            "updated_ts_ms": self.updated_ts_ms,
        }


@dataclass
class IntentRecord:
    """持久化后的 TradeIntent 运行态快照。"""

    intent_id: str
    status: IntentStatus
    intent: TradeIntent
    dry_run: bool
    suggested_qty: str
    effective_leverage: str
    entry_order_id: Optional[str] = None
    stop_order_id: Optional[str] = None
    tp_order_ids: List[str] = field(default_factory=list)
    filled_qty: str = "0"
    closed_qty: str = "0"
    avg_entry_price: Optional[str] = None
    realized_pnl: str = "0"
    reject_reason: Optional[str] = None
    activated_ts_ms: Optional[int] = None
    created_ts_ms: int = 0
    updated_ts_ms: int = 0
    # P0-07 / P2-04 结构化与多账号字段
    client_order_ids: Dict[str, Any] = field(default_factory=dict)
    entry_order_ids: List[str] = field(default_factory=list)
    close_order_id: Optional[str] = None
    account_id: str = "default"
    strategy_id: Optional[str] = None
    version: int = 0
    sl_covered_qty: str = "0"
    signal_bar_close_ts_ms: int = 0

    def __post_init__(self) -> None:
        if self.tp_order_ids is None:
            object.__setattr__(self, "tp_order_ids", [])
        if self.client_order_ids is None:
            object.__setattr__(self, "client_order_ids", {})
        if self.entry_order_ids is None:
            object.__setattr__(self, "entry_order_ids", [])
        if not self.entry_order_ids and self.entry_order_id:
            object.__setattr__(
                self,
                "entry_order_ids",
                [oid for oid in str(self.entry_order_id).split(",") if oid],
            )
        elif self.entry_order_ids and not self.entry_order_id:
            object.__setattr__(self, "entry_order_id", ",".join(self.entry_order_ids))

        intent_acc = getattr(self.intent, "account_id", "default") or "default"
        if (not self.account_id or self.account_id == "default") and intent_acc != "default":
            object.__setattr__(self, "account_id", str(intent_acc))
        elif not self.account_id:
            object.__setattr__(self, "account_id", "default")

        if self.strategy_id is None:
            intent_strat = getattr(self.intent, "strategy_id", None)
            if intent_strat:
                object.__setattr__(self, "strategy_id", str(intent_strat))

        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if not self.__dict__.get("_initialized", False):
            return
        if name == "entry_order_id":
            cleaned = [oid for oid in str(value).split(",") if oid] if value else []
            object.__setattr__(self, "entry_order_ids", cleaned)
        elif name == "entry_order_ids":
            cleaned = [str(oid) for oid in (value or []) if oid]
            object.__setattr__(self, "entry_order_ids", cleaned)
            object.__setattr__(self, "entry_order_id", ",".join(cleaned) if cleaned else None)

    def sync_entry_order_ids(self, ids: Sequence[str]) -> None:
        """同步结构化 ``entry_order_ids`` 与向后兼容的 ``entry_order_id`` 字段。"""
        cleaned = [str(oid) for oid in ids if oid]
        self.entry_order_ids = cleaned
        self.entry_order_id = ",".join(cleaned) if cleaned else None

    def get_entry_order_ids(self) -> List[str]:
        """返回结构化入场单 ID 列表（兼容老数据逗号拼接字段）。"""
        if self.entry_order_ids:
            return list(self.entry_order_ids)
        if self.entry_order_id:
            return [oid for oid in str(self.entry_order_id).split(",") if oid]
        return []

    @property
    def remaining_qty(self) -> Decimal:
        """当前剩余净持仓量：``max(0, filled_qty - closed_qty)``。"""
        try:
            filled = Decimal(self.filled_qty or "0")
        except Exception:  # noqa: BLE001
            filled = Decimal("0")
        try:
            closed = Decimal(self.closed_qty or "0")
        except Exception:  # noqa: BLE001
            closed = Decimal("0")
        rem = filled - closed
        return rem if rem > Decimal("0") else Decimal("0")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent_id": self.intent_id,
            "status": str(self.status),
            "dry_run": self.dry_run,
            "symbol": self.intent.symbol,
            "exchange": self.intent.exchange,
            "direction": str(self.intent.direction),
            "execution_mode": str(self.intent.execution_mode),
            "suggested_qty": self.suggested_qty,
            "effective_leverage": self.effective_leverage,
            "entry_order_id": self.entry_order_id,
            "entry_order_ids": self.get_entry_order_ids(),
            "stop_order_id": self.stop_order_id,
            "tp_order_ids": list(self.tp_order_ids),
            "close_order_id": self.close_order_id,
            "client_order_ids": dict(self.client_order_ids),
            "filled_qty": self.filled_qty,
            "closed_qty": self.closed_qty,
            "avg_entry_price": self.avg_entry_price,
            "realized_pnl": self.realized_pnl,
            "reject_reason": self.reject_reason,
            "activated_ts_ms": self.activated_ts_ms,
            "created_ts_ms": self.created_ts_ms,
            "updated_ts_ms": self.updated_ts_ms,
            "account_id": self.account_id,
            "strategy_id": self.strategy_id,
            "version": self.version,
            "sl_covered_qty": self.sl_covered_qty,
            "signal_bar_close_ts_ms": self.signal_bar_close_ts_ms,
        }


class IntentStore:
    """基于 SQLite 的交易意图与执行审计存储。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._init_schema()

    def _configure_connection(self) -> None:
        """启用 WAL 与 busy_timeout，避免 CLI / 只读工具与守护进程并发访问时 ``database is locked``。"""
        if self.db_path == ":memory:":
            return
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """显式开启 ``BEGIN IMMEDIATE`` 写事务，避免默认 ``DEFERRED`` 升级死锁与 ``SQLITE_BUSY``（AUD-RN-P2-01）。"""
        if self._conn.in_transaction:
            yield self._conn
            return
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        else:
            if self._conn.in_transaction:
                self._conn.execute("COMMIT")

    def close(self) -> None:
        self._conn.close()

    def get_scanner_state(self, state_key: str) -> Optional[str]:
        """读取持久化扫盘运行时状态（P0-01: 跨重启保留连续 TBV 降级计数等）。"""
        row = self._conn.execute(
            "SELECT state_value FROM scanner_runtime_state WHERE state_key = ?",
            (str(state_key),),
        ).fetchone()
        return str(row["state_value"]) if row is not None else None

    def set_scanner_state(
        self,
        state_key: str,
        state_value: str,
        *,
        updated_at_ms: Optional[int] = None,
    ) -> None:
        """幂等写入持久化扫盘运行时状态。"""
        ts_val = int(updated_at_ms) if updated_at_ms is not None else int(time.time() * 1000)
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO scanner_runtime_state (state_key, state_value, updated_at_ms)
                VALUES (?, ?, ?)
                ON CONFLICT(state_key) DO UPDATE SET
                    state_value = excluded.state_value,
                    updated_at_ms = excluded.updated_at_ms
                """,
                (str(state_key), str(state_value), ts_val),
            )

    def _init_schema(self) -> None:
        with self._write_tx():
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS intents (
                    intent_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    dry_run INTEGER NOT NULL,
                    intent_json TEXT NOT NULL,
                    suggested_qty TEXT NOT NULL,
                    effective_leverage TEXT NOT NULL,
                    entry_order_id TEXT,
                    stop_order_id TEXT,
                    tp_order_ids_json TEXT NOT NULL DEFAULT '[]',
                    filled_qty TEXT NOT NULL DEFAULT '0',
                    closed_qty TEXT NOT NULL DEFAULT '0',
                    avg_entry_price TEXT,
                    realized_pnl TEXT NOT NULL DEFAULT '0',
                    reject_reason TEXT,
                    activated_ts_ms INTEGER,
                    created_ts_ms INTEGER NOT NULL,
                    updated_ts_ms INTEGER NOT NULL,
                    client_order_ids_json TEXT NOT NULL DEFAULT '{}',
                    entry_order_ids_json TEXT NOT NULL DEFAULT '[]',
                    close_order_id TEXT,
                    account_id TEXT NOT NULL DEFAULT 'default',
                    strategy_id TEXT,
                    version INTEGER NOT NULL DEFAULT 0,
                    sl_covered_qty TEXT NOT NULL DEFAULT '0',
                    signal_bar_close_ts_ms INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(intents)").fetchall()
            }
            migrations: List[Tuple[str, str]] = [
                ("activated_ts_ms", "INTEGER"),
                ("client_order_ids_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("entry_order_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("close_order_id", "TEXT"),
                ("account_id", "TEXT NOT NULL DEFAULT 'default'"),
                ("strategy_id", "TEXT"),
                ("version", "INTEGER NOT NULL DEFAULT 0"),
                ("closed_qty", "TEXT NOT NULL DEFAULT '0'"),
                ("sl_covered_qty", "TEXT NOT NULL DEFAULT '0'"),
                ("signal_bar_close_ts_ms", "INTEGER NOT NULL DEFAULT 0"),
            ]
            for col_name, col_def in migrations:
                if col_name not in cols:
                    self._conn.execute(
                        f"ALTER TABLE intents ADD COLUMN {col_name} {col_def}"
                    )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_ms INTEGER NOT NULL,
                    intent_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    account_id TEXT NOT NULL DEFAULT 'default',
                    strategy_id TEXT
                )
                """
            )
            audit_cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(audit_events)").fetchall()
            }
            audit_migrations: List[Tuple[str, str]] = [
                ("account_id", "TEXT NOT NULL DEFAULT 'default'"),
                ("strategy_id", "TEXT"),
            ]
            for col_name, col_def in audit_migrations:
                if col_name not in audit_cols:
                    self._conn.execute(
                        f"ALTER TABLE audit_events ADD COLUMN {col_name} {col_def}"
                    )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS macro_events (
                    name TEXT NOT NULL,
                    ts_ms INTEGER NOT NULL,
                    source TEXT NOT NULL DEFAULT 'builtin',
                    fetched_ts_ms INTEGER NOT NULL,
                    PRIMARY KEY (name, ts_ms)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_macro_events_ts ON macro_events (ts_ms)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_intents_acc_status ON intents (account_id, status)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_intents_acc_pnl ON intents (account_id, dry_run, updated_ts_ms)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_intent_id ON audit_events (intent_id, id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_acc_ts ON audit_events (account_id, ts_ms)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scanner_runtime_state (
                    state_key TEXT PRIMARY KEY,
                    state_value TEXT NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runner_state (
                    account_id TEXT PRIMARY KEY,
                    paused INTEGER NOT NULL DEFAULT 0,
                    pause_reason TEXT,
                    api_error_paused INTEGER NOT NULL DEFAULT 0,
                    updated_ts_ms INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS strategy_circuit_state (
                    account_id              TEXT NOT NULL,
                    symbol                  TEXT NOT NULL,
                    strategy_id             TEXT NOT NULL,
                    action                  TEXT NOT NULL,
                    consecutive_rejects     INTEGER NOT NULL DEFAULT 0,
                    paused                  INTEGER NOT NULL DEFAULT 0,
                    pause_reason            TEXT,
                    last_reject_code        TEXT,
                    last_reject_detail      TEXT,
                    last_reject_ts_ms       INTEGER NOT NULL DEFAULT 0,
                    last_fill_ts_ms         INTEGER NOT NULL DEFAULT 0,
                    updated_ts_ms           INTEGER NOT NULL,
                    PRIMARY KEY (account_id, symbol, strategy_id, action)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_strat_circuit_paused
                    ON strategy_circuit_state (account_id, paused, symbol, strategy_id)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exit_cooldowns (
                    account_id              TEXT NOT NULL,
                    symbol                  TEXT NOT NULL,
                    strategy_id             TEXT NOT NULL,
                    side                    TEXT NOT NULL,
                    failed_qty              TEXT NOT NULL,
                    cooldown_until_ts_ms    INTEGER NOT NULL,
                    last_error              TEXT,
                    updated_ts_ms           INTEGER NOT NULL,
                    PRIMARY KEY (account_id, symbol, strategy_id, side)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_flags (
                    scope           TEXT PRIMARY KEY,
                    paused          INTEGER NOT NULL DEFAULT 0,
                    pause_reason    TEXT DEFAULT '',
                    updated_at_ms   INTEGER NOT NULL,
                    operator        TEXT DEFAULT ''
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS virtual_positions (
                    account_id            TEXT NOT NULL,
                    strategy_id           TEXT NOT NULL,
                    symbol                TEXT NOT NULL,
                    side                  TEXT NOT NULL DEFAULT 'flat',
                    qty                   TEXT NOT NULL DEFAULT '0',
                    avg_entry_price       TEXT NOT NULL DEFAULT '0',
                    entry_atr             TEXT,
                    peak_favorable_price  TEXT,
                    funding_pnl_accum     TEXT NOT NULL DEFAULT '0',
                    slippage_bps_ewma     TEXT NOT NULL DEFAULT '0',
                    updated_at_ms         INTEGER NOT NULL DEFAULT 0,
                    payload_json          TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (account_id, strategy_id, symbol)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_virtual_positions_account
                ON virtual_positions (account_id, updated_at_ms)
                """
            )

    # -- WAL 维护与旧审计归档（P2-04）-------------------------------------- #

    def wal_checkpoint(self, mode: str = "TRUNCATE") -> Tuple[int, int, int]:
        """执行 ``PRAGMA wal_checkpoint`` 收缩 WAL 日志；返回 ``(busy, log_frames, checkpointed_frames)``。"""
        norm = str(mode or "TRUNCATE").strip().upper()
        if norm not in _VALID_WAL_MODES:
            raise ValueError(
                f"无效的 WAL checkpoint 模式: {mode!r}，可选: {', '.join(sorted(_VALID_WAL_MODES))}"
            )
        if self.db_path == ":memory:":
            return (0, 0, 0)
        row = self._conn.execute(f"PRAGMA wal_checkpoint({norm});").fetchone()
        if row is None:
            return (0, 0, 0)
        return (int(row[0]), int(row[1]), int(row[2]))

    def archive_old_audit_events(
        self,
        older_than_ts_ms: int,
        *,
        archive_path: Optional[Union[str, Path]] = None,
    ) -> int:
        """归档并清理早于 ``older_than_ts_ms`` 的 ``audit_events`` 记录，返回清理条数（AUD-RN-P2-01）。

        先写临时归档文件 -> ``flush()`` + ``os.fsync()`` -> ``os.replace()`` 原子落盘，
        随后在同一 ``BEGIN IMMEDIATE`` 事务中仅按已归档的 ``id <= max_archived_id`` 精确删除。
        """
        cutoff = int(older_than_ts_ms)
        rows = self._conn.execute(
            "SELECT * FROM audit_events WHERE ts_ms < ? ORDER BY id ASC",
            (cutoff,),
        ).fetchall()
        if not rows:
            return 0

        max_archived_id = max(int(row["id"]) for row in rows)

        if archive_path is not None:
            out_path = Path(archive_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=str(out_path.parent),
                prefix=f".{out_path.name}.",
                suffix=".tmp",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    if out_path.exists():
                        with out_path.open("r", encoding="utf-8") as existing_fh:
                            while True:
                                chunk = existing_fh.read(65536)
                                if not chunk:
                                    break
                                fh.write(chunk)
                    for row in rows:
                        keys = set(row.keys())
                        entry = {
                            "id": int(row["id"]),
                            "ts_ms": int(row["ts_ms"]),
                            "intent_id": row["intent_id"],
                            "event_type": row["event_type"],
                            "payload": json.loads(row["payload_json"]),
                            "account_id": str(row["account_id"]) if "account_id" in keys and row["account_id"] else "default",
                            "strategy_id": row["strategy_id"] if "strategy_id" in keys else None,
                        }
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, out_path)
                try:
                    dir_fd = os.open(str(out_path.parent), os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    pass
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

        with self._write_tx():
            cur = self._conn.execute(
                "DELETE FROM audit_events WHERE ts_ms < ? AND id <= ?",
                (cutoff, max_archived_id),
            )
            deleted = int(cur.rowcount if cur.rowcount is not None else len(rows))
        return deleted

    # -- 宏观事件缓存 ------------------------------------------------------ #

    def replace_macro_events(
        self,
        events: Sequence[Tuple[str, int]],
        *,
        source: str,
        fetched_ts_ms: int,
    ) -> int:
        """用最新拉取结果整体替换动态宏观事件缓存（同一 ``source`` 维度）。"""
        with self._write_tx():
            self._conn.execute("DELETE FROM macro_events WHERE source = ?", (source,))
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO macro_events (name, ts_ms, source, fetched_ts_ms)
                VALUES (?, ?, ?, ?)
                """,
                [(str(name), int(ts), str(source), int(fetched_ts_ms)) for name, ts in events],
            )
        return len(events)

    def list_macro_events(self, source: Optional[str] = None) -> List[Tuple[str, int, int]]:
        """返回 ``[(name, ts_ms, fetched_ts_ms)]``，按时间升序。"""
        if source is None:
            cur = self._conn.execute(
                "SELECT name, ts_ms, fetched_ts_ms FROM macro_events ORDER BY ts_ms ASC"
            )
        else:
            cur = self._conn.execute(
                "SELECT name, ts_ms, fetched_ts_ms FROM macro_events "
                "WHERE source = ? ORDER BY ts_ms ASC",
                (source,),
            )
        return [(str(r["name"]), int(r["ts_ms"]), int(r["fetched_ts_ms"])) for r in cur.fetchall()]

    def _execute_upsert_intent(
        self,
        rec: IntentRecord,
        now_ms: int,
        *,
        expected_version: Optional[int] = None,
    ) -> None:
        created = rec.created_ts_ms or now_ms
        updated = rec.updated_ts_ms or now_ms
        entry_ids = rec.get_entry_order_ids()
        entry_order_id_str = ",".join(entry_ids) if entry_ids else rec.entry_order_id
        rec.entry_order_ids = entry_ids
        rec.entry_order_id = entry_order_id_str
        intent_json_str = json.dumps(rec.intent.to_dict(), ensure_ascii=False)
        tp_ids_json = json.dumps(rec.tp_order_ids, ensure_ascii=False)
        cids_json = json.dumps(rec.client_order_ids or {}, ensure_ascii=False, default=str)
        eids_json = json.dumps(entry_ids, ensure_ascii=False)
        eff_acc = rec.account_id or "default"

        if expected_version is not None:
            exp_v = int(expected_version)
            next_version = exp_v + 1
            cur = self._conn.execute(
                """
                UPDATE intents SET
                    status=?,
                    dry_run=?,
                    intent_json=?,
                    suggested_qty=?,
                    effective_leverage=?,
                    entry_order_id=?,
                    stop_order_id=?,
                    tp_order_ids_json=?,
                    filled_qty=?,
                    closed_qty=?,
                    avg_entry_price=?,
                    realized_pnl=?,
                    reject_reason=?,
                    activated_ts_ms=?,
                    updated_ts_ms=?,
                    client_order_ids_json=?,
                    entry_order_ids_json=?,
                    close_order_id=?,
                    account_id=?,
                    strategy_id=?,
                    version=?,
                    sl_covered_qty=?,
                    signal_bar_close_ts_ms=?
                WHERE intent_id=? AND version=?
                """,
                (
                    str(rec.status),
                    1 if rec.dry_run else 0,
                    intent_json_str,
                    rec.suggested_qty,
                    rec.effective_leverage,
                    entry_order_id_str,
                    rec.stop_order_id,
                    tp_ids_json,
                    rec.filled_qty,
                    rec.closed_qty,
                    rec.avg_entry_price,
                    rec.realized_pnl,
                    rec.reject_reason,
                    rec.activated_ts_ms,
                    updated,
                    cids_json,
                    eids_json,
                    rec.close_order_id,
                    eff_acc,
                    rec.strategy_id,
                    next_version,
                    str(getattr(rec, "sl_covered_qty", "0") or "0"),
                    int(getattr(rec, "signal_bar_close_ts_ms", 0) or 0),
                    rec.intent_id,
                    exp_v,
                ),
            )
            if cur.rowcount == 0:
                raise OptimisticLockError(
                    f"乐观锁 CAS 更新失败: intent_id={rec.intent_id!r}, expected_version={exp_v}"
                )
            rec.version = next_version
            return

        next_version = int(rec.version) + 1
        self._conn.execute(
            """
            INSERT INTO intents (
                intent_id, status, dry_run, intent_json, suggested_qty,
                effective_leverage, entry_order_id, stop_order_id,
                tp_order_ids_json, filled_qty, closed_qty, avg_entry_price,
                realized_pnl, reject_reason, activated_ts_ms, created_ts_ms, updated_ts_ms,
                client_order_ids_json, entry_order_ids_json, close_order_id,
                account_id, strategy_id, version, sl_covered_qty, signal_bar_close_ts_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(intent_id) DO UPDATE SET
                status=excluded.status,
                dry_run=excluded.dry_run,
                intent_json=excluded.intent_json,
                suggested_qty=excluded.suggested_qty,
                effective_leverage=excluded.effective_leverage,
                entry_order_id=excluded.entry_order_id,
                stop_order_id=excluded.stop_order_id,
                tp_order_ids_json=excluded.tp_order_ids_json,
                filled_qty=excluded.filled_qty,
                closed_qty=excluded.closed_qty,
                avg_entry_price=excluded.avg_entry_price,
                realized_pnl=excluded.realized_pnl,
                reject_reason=excluded.reject_reason,
                activated_ts_ms=excluded.activated_ts_ms,
                updated_ts_ms=excluded.updated_ts_ms,
                client_order_ids_json=excluded.client_order_ids_json,
                entry_order_ids_json=excluded.entry_order_ids_json,
                close_order_id=excluded.close_order_id,
                account_id=excluded.account_id,
                strategy_id=excluded.strategy_id,
                version=excluded.version,
                sl_covered_qty=excluded.sl_covered_qty,
                signal_bar_close_ts_ms=excluded.signal_bar_close_ts_ms
            """,
            (
                rec.intent_id,
                str(rec.status),
                1 if rec.dry_run else 0,
                intent_json_str,
                rec.suggested_qty,
                rec.effective_leverage,
                entry_order_id_str,
                rec.stop_order_id,
                tp_ids_json,
                rec.filled_qty,
                rec.closed_qty,
                rec.avg_entry_price,
                rec.realized_pnl,
                rec.reject_reason,
                rec.activated_ts_ms,
                created,
                updated,
                cids_json,
                eids_json,
                rec.close_order_id,
                eff_acc,
                rec.strategy_id,
                next_version,
                str(getattr(rec, "sl_covered_qty", "0") or "0"),
                int(getattr(rec, "signal_bar_close_ts_ms", 0) or 0),
            ),
        )
        rec.version = next_version

    def _execute_record_event(
        self,
        intent_id: str,
        event_type: str,
        payload: Optional[Dict[str, Any]],
        ts_ms: int,
        *,
        account_id: str = "default",
        strategy_id: Optional[str] = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO audit_events (ts_ms, intent_id, event_type, payload_json, account_id, strategy_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                ts_ms,
                intent_id,
                event_type,
                json.dumps(payload or {}, ensure_ascii=False, default=str),
                str(account_id or "default"),
                strategy_id,
            ),
        )

    def upsert_intent(
        self,
        rec: IntentRecord,
        *,
        expected_version: Optional[int] = None,
    ) -> None:
        now_ms = int(time.time() * 1000)
        with self._write_tx():
            self._execute_upsert_intent(rec, now_ms, expected_version=expected_version)

    def upsert_intent_with_event(
        self,
        rec: IntentRecord,
        event_type: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
        expected_version: Optional[int] = None,
    ) -> None:
        """在单个 SQLite ``BEGIN IMMEDIATE`` 事务中原子写入意图快照与审计事件（P0-07 / AUD-RN-P2-01）。"""
        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)
        eff_acc = str(account_id or rec.account_id or "default")
        eff_strat = strategy_id if strategy_id is not None else rec.strategy_id
        with self._write_tx():
            self._execute_upsert_intent(rec, now_ms, expected_version=expected_version)
            self._execute_record_event(
                rec.intent_id,
                event_type,
                payload,
                now_ms,
                account_id=eff_acc,
                strategy_id=eff_strat,
            )

    def record_event(
        self,
        intent_id: str,
        event_type: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        ts_ms: Optional[int] = None,
        account_id: str = "default",
        strategy_id: Optional[str] = None,
    ) -> None:
        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)
        with self._write_tx():
            self._execute_record_event(
                intent_id,
                event_type,
                payload,
                now_ms,
                account_id=account_id,
                strategy_id=strategy_id,
            )

    def append_audit_event(
        self,
        event_type: str,
        payload: Optional[Mapping[str, Any]] = None,
        *,
        intent_id: str = "__operator__",
        account_id: str = "default",
        ts_ms: Optional[int] = None,
        strategy_id: Optional[str] = None,
    ) -> None:
        """记录控制面/运维审计事件（P0-10）。"""
        self.record_event(
            intent_id,
            event_type,
            dict(payload) if payload is not None else None,
            ts_ms=ts_ms,
            account_id=account_id,
            strategy_id=strategy_id,
        )

    def _row_to_record(self, row: sqlite3.Row) -> IntentRecord:
        intent = TradeIntent.from_dict(json.loads(row["intent_json"]))
        keys = set(row.keys())
        raw_cids = row["client_order_ids_json"] if "client_order_ids_json" in keys else "{}"
        raw_eids = row["entry_order_ids_json"] if "entry_order_ids_json" in keys else "[]"
        try:
            cids = json.loads(raw_cids) if raw_cids else {}
            if not isinstance(cids, dict):
                cids = {}
        except Exception:  # noqa: BLE001
            cids = {}
        try:
            eids = json.loads(raw_eids) if raw_eids else []
            if not isinstance(eids, list):
                eids = []
        except Exception:  # noqa: BLE001
            eids = []
        entry_order_id = row["entry_order_id"]
        if not eids and entry_order_id:
            eids = [oid for oid in str(entry_order_id).split(",") if oid]
        elif eids and not entry_order_id:
            entry_order_id = ",".join(str(x) for x in eids if x)
        return IntentRecord(
            intent_id=row["intent_id"],
            status=IntentStatus.from_value(row["status"]),
            intent=intent,
            dry_run=bool(row["dry_run"]),
            suggested_qty=row["suggested_qty"],
            effective_leverage=row["effective_leverage"],
            entry_order_id=entry_order_id,
            stop_order_id=row["stop_order_id"],
            tp_order_ids=json.loads(row["tp_order_ids_json"]),
            filled_qty=row["filled_qty"],
            closed_qty=str(row["closed_qty"]) if ("closed_qty" in keys and row["closed_qty"] is not None) else "0",
            avg_entry_price=row["avg_entry_price"],
            realized_pnl=row["realized_pnl"],
            reject_reason=row["reject_reason"],
            activated_ts_ms=int(row["activated_ts_ms"]) if row["activated_ts_ms"] is not None else None,
            created_ts_ms=int(row["created_ts_ms"]),
            updated_ts_ms=int(row["updated_ts_ms"]),
            client_order_ids=cids,
            entry_order_ids=[str(x) for x in eids if x],
            close_order_id=row["close_order_id"] if "close_order_id" in keys else None,
            account_id=str(row["account_id"]) if ("account_id" in keys and row["account_id"]) else "default",
            strategy_id=row["strategy_id"] if "strategy_id" in keys else None,
            version=int(row["version"]) if ("version" in keys and row["version"] is not None) else 0,
            sl_covered_qty=str(row["sl_covered_qty"]) if ("sl_covered_qty" in keys and row["sl_covered_qty"] is not None) else "0",
            signal_bar_close_ts_ms=int(row["signal_bar_close_ts_ms"]) if ("signal_bar_close_ts_ms" in keys and row["signal_bar_close_ts_ms"] is not None) else 0,
        )

    def get_intent(self, intent_id: str) -> Optional[IntentRecord]:
        cur = self._conn.execute(
            "SELECT * FROM intents WHERE intent_id = ?", (intent_id,)
        )
        row = cur.fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_intents(
        self,
        status: Optional[IntentStatus] = None,
        *,
        dry_run: Optional[bool] = None,
        account_id: Optional[str] = None,
    ) -> List[IntentRecord]:
        sql = "SELECT * FROM intents WHERE 1 = 1"
        params: List[Any] = []
        if status is not None:
            sql += " AND status = ?"
            params.append(str(status))
        if dry_run is not None:
            sql += " AND dry_run = ?"
            params.append(1 if dry_run else 0)
        if account_id is not None:
            sql += " AND account_id = ?"
            params.append(str(account_id))
        sql += " ORDER BY created_ts_ms DESC"
        cur = self._conn.execute(sql, tuple(params))
        return [self._row_to_record(r) for r in cur.fetchall()]

    def list_non_terminal_intents(
        self,
        *,
        dry_run: Optional[bool] = None,
        account_id: Optional[str] = None,
    ) -> List[IntentRecord]:
        sql = "SELECT * FROM intents WHERE status NOT IN (?, ?, ?)"
        params: List[Any] = [
            str(IntentStatus.CLOSED),
            str(IntentStatus.REJECTED),
            str(IntentStatus.EXPIRED),
        ]
        if dry_run is not None:
            sql += " AND dry_run = ?"
            params.append(1 if dry_run else 0)
        if account_id is not None:
            sql += " AND account_id = ?"
            params.append(str(account_id))
        sql += " ORDER BY created_ts_ms DESC"
        cur = self._conn.execute(sql, tuple(params))
        return [self._row_to_record(r) for r in cur.fetchall()]

    def list_events(
        self,
        intent_id: Optional[str] = None,
        *,
        account_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM audit_events WHERE 1 = 1"
        params: List[Any] = []
        if intent_id is not None:
            sql += " AND intent_id = ?"
            params.append(intent_id)
        if account_id is not None:
            sql += " AND account_id = ?"
            params.append(str(account_id))
        if strategy_id is not None:
            sql += " AND strategy_id = ?"
            params.append(str(strategy_id))
        sql += " ORDER BY id ASC"
        cur = self._conn.execute(sql, tuple(params))
        out: List[Dict[str, Any]] = []
        for row in cur.fetchall():
            keys = set(row.keys())
            out.append(
                {
                    "id": int(row["id"]),
                    "ts_ms": int(row["ts_ms"]),
                    "intent_id": row["intent_id"],
                    "event_type": row["event_type"],
                    "payload": json.loads(row["payload_json"]),
                    "account_id": str(row["account_id"])
                    if ("account_id" in keys and row["account_id"])
                    else "default",
                    "strategy_id": row["strategy_id"] if "strategy_id" in keys else None,
                }
            )
        return out

    def total_realized_pnl(
        self,
        *,
        since_ts_ms: Optional[int] = None,
        dry_run: Optional[bool] = None,
        account_id: Optional[str] = None,
    ) -> Decimal:
        """累计已实现盈亏。"""
        sql = "SELECT realized_pnl FROM intents WHERE 1 = 1"
        params: List[Any] = []
        if dry_run is not None:
            sql += " AND dry_run = ?"
            params.append(1 if dry_run else 0)
        if account_id is not None:
            sql += " AND account_id = ?"
            params.append(str(account_id))
        if since_ts_ms is not None:
            sql += " AND updated_ts_ms >= ?"
            params.append(int(since_ts_ms))
        cur = self._conn.execute(sql, tuple(params))
        total = Decimal("0")
        for row in cur.fetchall():
            total += Decimal(row["realized_pnl"])
        return total

    def active_count(
        self,
        *,
        dry_run: Optional[bool] = None,
        account_id: Optional[str] = None,
    ) -> int:
        """统计活跃在途意图数量，支持按 ``dry_run`` 与 ``account_id`` 严格隔离（P1-03）。"""
        sql = "SELECT COUNT(*) AS cnt FROM intents WHERE status IN (?, ?, ?)"
        params: List[Any] = [
            str(IntentStatus.ENTERING),
            str(IntentStatus.ACTIVE),
            str(IntentStatus.CLOSING),
        ]
        if dry_run is not None:
            sql += " AND dry_run = ?"
            params.append(1 if dry_run else 0)
        if account_id is not None:
            sql += " AND account_id = ?"
            params.append(str(account_id))
        cur = self._conn.execute(sql, tuple(params))
        row = cur.fetchone()
        return int(row["cnt"]) if row is not None else 0

    # -- Runner 暂停/熔断状态持久化（AUD-RN-P0-01）-------------------------- #

    def get_runner_pause_state(
        self,
        account_id: str = "default",
    ) -> Optional[Dict[str, Any]]:
        """读取指定账号持久化的暂停/熔断状态；无记录时返回 ``None``。"""
        acc = str(account_id or "default").strip() or "default"
        cur = self._conn.execute(
            "SELECT account_id, paused, pause_reason, api_error_paused, updated_ts_ms "
            "FROM runner_state WHERE account_id = ?",
            (acc,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return {
            "account_id": str(row["account_id"]),
            "paused": bool(row["paused"]),
            "pause_reason": row["pause_reason"],
            "api_error_paused": bool(row["api_error_paused"]),
            "updated_ts_ms": int(row["updated_ts_ms"]),
        }

    def set_runner_pause_state(
        self,
        account_id: str = "default",
        *,
        paused: bool,
        reason: Optional[str] = None,
        api_error_paused: bool = False,
        ts_ms: Optional[int] = None,
    ) -> None:
        """持久化指定账号的暂停/熔断状态，重启后由 ExecutionRunner 自动恢复。"""
        acc = str(account_id or "default").strip() or "default"
        now_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO runner_state (account_id, paused, pause_reason, api_error_paused, updated_ts_ms)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    paused=excluded.paused,
                    pause_reason=excluded.pause_reason,
                    api_error_paused=excluded.api_error_paused,
                    updated_ts_ms=excluded.updated_ts_ms
                """,
                (
                    acc,
                    1 if paused else 0,
                    reason,
                    1 if api_error_paused else 0,
                    now_ms,
                ),
            )

    # -- 持久化运行控制标志 / kill_switch（P0-08）--------------------------- #

    def get_runtime_flag(self, scope: str) -> Optional[Dict[str, Any]]:
        """读取指定作用域的持久化 ``runtime_flags``；无记录返回 ``None``。"""
        norm_scope = str(scope or "default").strip() or "default"
        row = self._conn.execute(
            """
            SELECT scope, paused, pause_reason, updated_at_ms, operator
            FROM runtime_flags
            WHERE scope = ?
            """,
            (norm_scope,),
        ).fetchone()
        if row is None:
            return None
        return {
            "scope": str(row["scope"]),
            "paused": bool(row["paused"]),
            "pause_reason": str(row["pause_reason"] or ""),
            "updated_at_ms": int(row["updated_at_ms"]),
            "operator": str(row["operator"] or ""),
        }

    def set_runtime_flag(
        self,
        scope: str,
        paused: bool,
        pause_reason: str = "",
        operator: str = "",
        *,
        updated_at_ms: Optional[int] = None,
    ) -> None:
        """幂等持久化 ``runtime_flags``（支持账号级与全局 kill_switch）。"""
        norm_scope = str(scope or "default").strip() or "default"
        now_ms = int(updated_at_ms) if updated_at_ms is not None else int(time.time() * 1000)
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO runtime_flags (scope, paused, pause_reason, updated_at_ms, operator)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope) DO UPDATE SET
                    paused=excluded.paused,
                    pause_reason=excluded.pause_reason,
                    updated_at_ms=excluded.updated_at_ms,
                    operator=excluded.operator
                """,
                (
                    norm_scope,
                    1 if paused else 0,
                    str(pause_reason or ""),
                    now_ms,
                    str(operator or ""),
                ),
            )

    # -- 策略级持久化熔断与退出冷却（Module 2 §3.2.1）----------------------- #

    @staticmethod
    def _row_to_strategy_circuit(row: sqlite3.Row) -> StrategyCircuitSnapshot:
        return StrategyCircuitSnapshot(
            account_id=str(row["account_id"]),
            symbol=str(row["symbol"]),
            strategy_id=str(row["strategy_id"]),
            action=str(row["action"]),
            consecutive_rejects=int(row["consecutive_rejects"]),
            paused=bool(row["paused"]),
            pause_reason=row["pause_reason"],
            last_reject_code=row["last_reject_code"],
            last_reject_detail=row["last_reject_detail"],
            last_reject_ts_ms=int(row["last_reject_ts_ms"]),
            last_fill_ts_ms=int(row["last_fill_ts_ms"]),
            updated_ts_ms=int(row["updated_ts_ms"]),
        )

    def get_strategy_circuit(
        self,
        account_id: str,
        symbol: str,
        strategy_id: str,
        action: str = "ENTRY",
    ) -> Optional[StrategyCircuitSnapshot]:
        """查询单个 ``(account_id, symbol, strategy_id, action)`` 的持久化熔断状态。"""
        acc = str(account_id or "default").strip() or "default"
        sym = str(symbol or "").strip()
        sid = str(strategy_id or "").strip()
        act = str(action or "ENTRY").strip().upper()
        row = self._conn.execute(
            """
            SELECT * FROM strategy_circuit_state
            WHERE account_id = ? AND symbol = ? AND strategy_id = ? AND action = ?
            """,
            (acc, sym, sid, act),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_strategy_circuit(row)

    def record_strategy_rejection(
        self,
        account_id: str,
        symbol: str,
        strategy_id: str,
        action: str,
        *,
        reject_code: str = "",
        reject_detail: str = "",
        threshold: int = 5,
        now_ts_ms: Optional[int] = None,
    ) -> StrategyCircuitSnapshot:
        """原子递增策略级连续拒单计数；达到 ``threshold``（默认 5）时置 ``paused=1``。"""
        acc = str(account_id or "default").strip() or "default"
        sym = str(symbol or "").strip()
        sid = str(strategy_id or "").strip()
        act = str(action or "ENTRY").strip().upper()
        now = int(now_ts_ms) if now_ts_ms is not None else int(time.time() * 1000)
        code = str(reject_code or "").strip()
        detail = str(reject_detail or "").strip()
        eff_threshold = int(threshold)

        with self._write_tx():
            existing = self._conn.execute(
                """
                SELECT consecutive_rejects, paused, pause_reason, last_fill_ts_ms
                FROM strategy_circuit_state
                WHERE account_id = ? AND symbol = ? AND strategy_id = ? AND action = ?
                """,
                (acc, sym, sid, act),
            ).fetchone()
            old_rejects = int(existing["consecutive_rejects"]) if existing is not None else 0
            old_paused = int(existing["paused"]) if existing is not None else 0
            old_reason = existing["pause_reason"] if existing is not None else None
            last_fill_ts = int(existing["last_fill_ts_ms"]) if existing is not None else 0

            new_rejects = old_rejects + 1
            if eff_threshold > 0 and new_rejects >= eff_threshold:
                new_paused = 1
                new_reason = old_reason or f"strategy_circuit_paused:{act}:{code or 'rejected'}"
            else:
                new_paused = old_paused
                new_reason = old_reason

            self._conn.execute(
                """
                INSERT INTO strategy_circuit_state (
                    account_id, symbol, strategy_id, action,
                    consecutive_rejects, paused, pause_reason,
                    last_reject_code, last_reject_detail,
                    last_reject_ts_ms, last_fill_ts_ms, updated_ts_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, symbol, strategy_id, action) DO UPDATE SET
                    consecutive_rejects=excluded.consecutive_rejects,
                    paused=excluded.paused,
                    pause_reason=excluded.pause_reason,
                    last_reject_code=excluded.last_reject_code,
                    last_reject_detail=excluded.last_reject_detail,
                    last_reject_ts_ms=excluded.last_reject_ts_ms,
                    updated_ts_ms=excluded.updated_ts_ms
                """,
                (
                    acc,
                    sym,
                    sid,
                    act,
                    new_rejects,
                    new_paused,
                    new_reason,
                    code or None,
                    detail or None,
                    now,
                    last_fill_ts,
                    now,
                ),
            )
        return StrategyCircuitSnapshot(
            account_id=acc,
            symbol=sym,
            strategy_id=sid,
            action=act,
            consecutive_rejects=new_rejects,
            paused=bool(new_paused),
            pause_reason=new_reason,
            last_reject_code=code or None,
            last_reject_detail=detail or None,
            last_reject_ts_ms=now,
            last_fill_ts_ms=last_fill_ts,
            updated_ts_ms=now,
        )

    def reset_strategy_rejection_on_fill(
        self,
        account_id: str,
        symbol: str,
        strategy_id: str,
        action: str,
        *,
        filled_qty: Decimal,
        now_ts_ms: Optional[int] = None,
    ) -> None:
        """清零铁律：仅当 ``filled_qty > 0`` 时清零 ``consecutive_rejects`` 并更新 ``last_fill_ts_ms``。"""
        try:
            qty = filled_qty if isinstance(filled_qty, Decimal) else Decimal(str(filled_qty))
        except Exception:  # noqa: BLE001
            return
        if qty <= _ZERO:
            return
        acc = str(account_id or "default").strip() or "default"
        sym = str(symbol or "").strip()
        sid = str(strategy_id or "").strip()
        act = str(action or "ENTRY").strip().upper()
        now = int(now_ts_ms) if now_ts_ms is not None else int(time.time() * 1000)
        with self._write_tx():
            self._conn.execute(
                """
                UPDATE strategy_circuit_state
                SET consecutive_rejects = 0,
                    last_fill_ts_ms = ?,
                    updated_ts_ms = ?
                WHERE account_id = ? AND symbol = ? AND strategy_id = ? AND action = ?
                """,
                (now, now, acc, sym, sid, act),
            )

    def resume_strategy_circuit(
        self,
        account_id: str,
        symbol: str,
        strategy_id: str,
        *,
        action: Optional[str] = None,
        now_ts_ms: Optional[int] = None,
    ) -> int:
        """人工恢复策略熔断，重置 ``paused=0, consecutive_rejects=0``，返回影响行数。"""
        acc = str(account_id or "default").strip() or "default"
        sym = str(symbol or "").strip()
        sid = str(strategy_id or "").strip()
        now = int(now_ts_ms) if now_ts_ms is not None else int(time.time() * 1000)
        with self._write_tx():
            if action is not None:
                act = str(action).strip().upper()
                cur = self._conn.execute(
                    """
                    UPDATE strategy_circuit_state
                    SET paused = 0,
                        pause_reason = NULL,
                        consecutive_rejects = 0,
                        updated_ts_ms = ?
                    WHERE account_id = ? AND symbol = ? AND strategy_id = ? AND action = ?
                    """,
                    (now, acc, sym, sid, act),
                )
            else:
                cur = self._conn.execute(
                    """
                    UPDATE strategy_circuit_state
                    SET paused = 0,
                        pause_reason = NULL,
                        consecutive_rejects = 0,
                        updated_ts_ms = ?
                    WHERE account_id = ? AND symbol = ? AND strategy_id = ?
                    """,
                    (now, acc, sym, sid),
                )
            return int(cur.rowcount if cur.rowcount is not None else 0)

    def list_paused_strategy_scopes(self, account_id: str) -> Set[str]:
        """返回与 ``audit_monitor.normalize_audit_scope(strategy_id, symbol)`` 对齐的已熔断 L2 作用域集合。"""
        from .audit_monitor import normalize_audit_scope

        acc = str(account_id or "default").strip() or "default"
        rows = self._conn.execute(
            """
            SELECT DISTINCT symbol, strategy_id
            FROM strategy_circuit_state
            WHERE account_id = ? AND paused = 1
            """,
            (acc,),
        ).fetchall()
        scopes: Set[str] = set()
        for row in rows:
            scopes.add(normalize_audit_scope(str(row["strategy_id"]), str(row["symbol"])))
        return scopes

    def list_paused_strategy_circuits(self, account_id: str) -> List[StrategyCircuitSnapshot]:
        """列出指定账号所有处于 ``paused=1`` 状态的策略熔断快照。"""
        acc = str(account_id or "default").strip() or "default"
        rows = self._conn.execute(
            """
            SELECT * FROM strategy_circuit_state
            WHERE account_id = ? AND paused = 1
            ORDER BY symbol ASC, strategy_id ASC, action ASC
            """,
            (acc,),
        ).fetchall()
        return [self._row_to_strategy_circuit(row) for row in rows]

    def set_exit_cooldown(
        self,
        account_id: str,
        symbol: str,
        strategy_id: str,
        side: str,
        *,
        failed_qty: Decimal,
        cooldown_ms: int = 60_000,
        error: str = "",
        now_ts_ms: Optional[int] = None,
    ) -> None:
        """为常规非保护性退出写入 60s 冷却记录；相同数量在冷却期内不再重复发单。"""
        acc = str(account_id or "default").strip() or "default"
        sym = str(symbol or "").strip()
        sid = str(strategy_id or "").strip()
        side_norm = str(side or "").strip().lower()
        now = int(now_ts_ms) if now_ts_ms is not None else int(time.time() * 1000)
        until = now + max(0, int(cooldown_ms))
        qty_str = str(failed_qty if isinstance(failed_qty, Decimal) else Decimal(str(failed_qty)))
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO exit_cooldowns (
                    account_id, symbol, strategy_id, side,
                    failed_qty, cooldown_until_ts_ms, last_error, updated_ts_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, symbol, strategy_id, side) DO UPDATE SET
                    failed_qty=excluded.failed_qty,
                    cooldown_until_ts_ms=excluded.cooldown_until_ts_ms,
                    last_error=excluded.last_error,
                    updated_ts_ms=excluded.updated_ts_ms
                """,
                (acc, sym, sid, side_norm, qty_str, until, str(error or "") or None, now),
            )

    def is_exit_cooldown_active(
        self,
        account_id: str,
        symbol: str,
        strategy_id: str,
        side: str,
        *,
        requested_qty: Decimal,
        now_ts_ms: Optional[int] = None,
    ) -> Tuple[bool, int]:
        """检查退出冷却是否生效；过期或 ``requested_qty != Decimal(failed_qty)`` 自动删除并解除。"""
        acc = str(account_id or "default").strip() or "default"
        sym = str(symbol or "").strip()
        sid = str(strategy_id or "").strip()
        side_norm = str(side or "").strip().lower()
        now = int(now_ts_ms) if now_ts_ms is not None else int(time.time() * 1000)
        row = self._conn.execute(
            """
            SELECT failed_qty, cooldown_until_ts_ms
            FROM exit_cooldowns
            WHERE account_id = ? AND symbol = ? AND strategy_id = ? AND side = ?
            """,
            (acc, sym, sid, side_norm),
        ).fetchone()
        if row is None:
            return (False, 0)
        until = int(row["cooldown_until_ts_ms"])
        failed_dec = Decimal(str(row["failed_qty"]))
        req_dec = requested_qty if isinstance(requested_qty, Decimal) else Decimal(str(requested_qty))
        if now < until and req_dec == failed_dec:
            return (True, until - now)
        with self._write_tx():
            self._conn.execute(
                """
                DELETE FROM exit_cooldowns
                WHERE account_id = ? AND symbol = ? AND strategy_id = ? AND side = ?
                """,
                (acc, sym, sid, side_norm),
            )
        return (False, 0)

    # -- 虚拟子账本单事务持久化（P2-05）------------------------------------ #

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """公开的 ``BEGIN IMMEDIATE`` 写事务上下文管理器，用于跨表原子提交（P2-05）。"""
        with self._write_tx() as conn:
            yield conn

    def upsert_virtual_position(
        self,
        *,
        account_id: str,
        strategy_id: str,
        symbol: str,
        side: str = "flat",
        qty: str = "0",
        avg_entry_price: str = "0",
        entry_atr: Optional[str] = None,
        peak_favorable_price: Optional[str] = None,
        funding_pnl_accum: str = "0",
        slippage_bps_ewma: str = "0",
        updated_at_ms: Optional[int] = None,
        payload: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """在 ``BEGIN IMMEDIATE`` 事务中幂等写入单条虚拟仓位记录。"""
        ts_val = int(updated_at_ms) if updated_at_ms is not None else int(time.time() * 1000)
        payload_str = (
            json.dumps(dict(payload), ensure_ascii=False, sort_keys=True)
            if payload is not None
            else "{}"
        )
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO virtual_positions (
                    account_id, strategy_id, symbol, side, qty, avg_entry_price,
                    entry_atr, peak_favorable_price, funding_pnl_accum,
                    slippage_bps_ewma, updated_at_ms, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, strategy_id, symbol) DO UPDATE SET
                    side = excluded.side,
                    qty = excluded.qty,
                    avg_entry_price = excluded.avg_entry_price,
                    entry_atr = excluded.entry_atr,
                    peak_favorable_price = excluded.peak_favorable_price,
                    funding_pnl_accum = excluded.funding_pnl_accum,
                    slippage_bps_ewma = excluded.slippage_bps_ewma,
                    updated_at_ms = excluded.updated_at_ms,
                    payload_json = excluded.payload_json
                """,
                (
                    str(account_id),
                    str(strategy_id),
                    str(symbol),
                    str(side or "flat"),
                    str(qty),
                    str(avg_entry_price),
                    str(entry_atr) if entry_atr is not None else None,
                    str(peak_favorable_price) if peak_favorable_price is not None else None,
                    str(funding_pnl_accum),
                    str(slippage_bps_ewma),
                    ts_val,
                    payload_str,
                ),
            )

    def upsert_virtual_positions_batch(
        self,
        account_id: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        replace_account: bool = False,
    ) -> int:
        """在单个 ``BEGIN IMMEDIATE`` 事务中批量原子写入某账号的全部虚拟仓位。"""
        acc = str(account_id)
        now_ms = int(time.time() * 1000)
        with self._write_tx():
            if replace_account:
                self._conn.execute(
                    "DELETE FROM virtual_positions WHERE account_id = ?",
                    (acc,),
                )
            for row in rows:
                payload = row.get("payload")
                if isinstance(payload, Mapping):
                    payload_str = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True)
                elif isinstance(row.get("payload_json"), str):
                    payload_str = str(row["payload_json"])
                else:
                    payload_str = "{}"
                ts_val = int(row.get("updated_at_ms") or now_ms)
                self._conn.execute(
                    """
                    INSERT INTO virtual_positions (
                        account_id, strategy_id, symbol, side, qty, avg_entry_price,
                        entry_atr, peak_favorable_price, funding_pnl_accum,
                        slippage_bps_ewma, updated_at_ms, payload_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(account_id, strategy_id, symbol) DO UPDATE SET
                        side = excluded.side,
                        qty = excluded.qty,
                        avg_entry_price = excluded.avg_entry_price,
                        entry_atr = excluded.entry_atr,
                        peak_favorable_price = excluded.peak_favorable_price,
                        funding_pnl_accum = excluded.funding_pnl_accum,
                        slippage_bps_ewma = excluded.slippage_bps_ewma,
                        updated_at_ms = excluded.updated_at_ms,
                        payload_json = excluded.payload_json
                    """,
                    (
                        acc,
                        str(row["strategy_id"]),
                        str(row["symbol"]),
                        str(row.get("side") or "flat"),
                        str(row.get("qty", "0")),
                        str(row.get("avg_entry_price", "0")),
                        str(row["entry_atr"]) if row.get("entry_atr") is not None else None,
                        (
                            str(row["peak_favorable_price"])
                            if row.get("peak_favorable_price") is not None
                            else None
                        ),
                        str(row.get("funding_pnl_accum", "0")),
                        str(row.get("slippage_bps_ewma", "0")),
                        ts_val,
                        payload_str,
                    ),
                )
        return len(rows)

    def list_virtual_positions(
        self,
        *,
        account_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """读取持久化的虚拟仓位列表（全部数值字段均为 TEXT 字符串以保留 Decimal 精度）。"""
        if account_id is not None:
            cur = self._conn.execute(
                """
                SELECT account_id, strategy_id, symbol, side, qty, avg_entry_price,
                       entry_atr, peak_favorable_price, funding_pnl_accum,
                       slippage_bps_ewma, updated_at_ms, payload_json
                FROM virtual_positions
                WHERE account_id = ?
                ORDER BY symbol, strategy_id
                """,
                (str(account_id),),
            )
        else:
            cur = self._conn.execute(
                """
                SELECT account_id, strategy_id, symbol, side, qty, avg_entry_price,
                       entry_atr, peak_favorable_price, funding_pnl_accum,
                       slippage_bps_ewma, updated_at_ms, payload_json
                FROM virtual_positions
                ORDER BY account_id, symbol, strategy_id
                """
            )
        out: List[Dict[str, Any]] = []
        for r in cur.fetchall():
            try:
                payload = json.loads(r["payload_json"]) if r["payload_json"] else {}
            except Exception:  # noqa: BLE001
                payload = {}
            out.append(
                {
                    "account_id": str(r["account_id"]),
                    "strategy_id": str(r["strategy_id"]),
                    "symbol": str(r["symbol"]),
                    "side": str(r["side"]),
                    "qty": str(r["qty"]),
                    "avg_entry_price": str(r["avg_entry_price"]),
                    "entry_atr": str(r["entry_atr"]) if r["entry_atr"] is not None else None,
                    "peak_favorable_price": (
                        str(r["peak_favorable_price"])
                        if r["peak_favorable_price"] is not None
                        else None
                    ),
                    "funding_pnl_accum": str(r["funding_pnl_accum"]),
                    "slippage_bps_ewma": str(r["slippage_bps_ewma"]),
                    "updated_at_ms": int(r["updated_at_ms"]),
                    "payload": payload if isinstance(payload, dict) else {},
                }
            )
        return out

    def delete_virtual_position(
        self,
        account_id: str,
        strategy_id: str,
        symbol: str,
    ) -> bool:
        """删除单条虚拟仓位记录。"""
        with self._write_tx():
            cur = self._conn.execute(
                """
                DELETE FROM virtual_positions
                WHERE account_id = ? AND strategy_id = ? AND symbol = ?
                """,
                (str(account_id), str(strategy_id), str(symbol)),
            )
            return cur.rowcount > 0

    def delete_virtual_positions_for_account(self, account_id: str) -> int:
        """在单个 ``BEGIN IMMEDIATE`` 事务内原子清空指定账号的全部 ``virtual_positions`` 记录。"""
        with self._write_tx():
            cur = self._conn.execute(
                "DELETE FROM virtual_positions WHERE account_id = ?",
                (str(account_id),),
            )
            return int(cur.rowcount or 0)

    def replace_virtual_positions_for_account(
        self,
        account_id: str,
        rows: Sequence[Mapping[str, Any]],
    ) -> int:
        """在单个 ``BEGIN IMMEDIATE`` 事务内先清空该账号旧 ``virtual_positions`` 行，再原子写入新真值。"""
        return self.upsert_virtual_positions_batch(
            account_id,
            rows,
            replace_account=True,
        )

    def commit_intent_and_virtual_position(
        self,
        record: IntentRecord,
        *,
        event_type: Optional[str] = None,
        event_payload: Optional[Mapping[str, Any]] = None,
        virtual_position: Optional[Mapping[str, Any]] = None,
        virtual_positions: Optional[Sequence[Mapping[str, Any]]] = None,
        ts_ms: Optional[int] = None,
    ) -> None:
        """在单个 ``BEGIN IMMEDIATE`` 事务中原子提交 ``intents``、``audit_events`` 与 ``virtual_positions``（P2-05）。"""
        now_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        with self._write_tx():
            self.upsert_intent(record)
            if event_type:
                self.record_event(
                    record.intent_id,
                    event_type,
                    dict(event_payload or {}),
                    ts_ms=now_ms,
                    account_id=record.account_id,
                    strategy_id=record.strategy_id,
                )
            rows_to_write: List[Mapping[str, Any]] = []
            if virtual_position is not None:
                rows_to_write.append(virtual_position)
            if virtual_positions:
                rows_to_write.extend(virtual_positions)
            if rows_to_write:
                self.upsert_virtual_positions_batch(
                    record.account_id,
                    rows_to_write,
                    replace_account=False,
                )
