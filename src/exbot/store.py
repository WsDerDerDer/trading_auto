# -*- coding: utf-8 -*-
"""exbot SQLite 状态与审计持久化（IntentStore）。

记录每个 :class:`TradeIntent` 的生命周期状态、关联订单（入场单 / 原生 Stop-Market 止损单 /
分批止盈单）与不可变审计事件，支持断线恢复与 CLI ``status`` 查询。
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .intent import IntentStatus, TradeIntent

__all__ = [
    "IntentRecord",
    "IntentStore",
]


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
    tp_order_ids: List[str] = None  # type: ignore[assignment]
    filled_qty: str = "0"
    avg_entry_price: Optional[str] = None
    realized_pnl: str = "0"
    reject_reason: Optional[str] = None
    activated_ts_ms: Optional[int] = None
    created_ts_ms: int = 0
    updated_ts_ms: int = 0

    def __post_init__(self) -> None:
        if self.tp_order_ids is None:
            self.tp_order_ids = []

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
            "stop_order_id": self.stop_order_id,
            "tp_order_ids": list(self.tp_order_ids),
            "filled_qty": self.filled_qty,
            "avg_entry_price": self.avg_entry_price,
            "realized_pnl": self.realized_pnl,
            "reject_reason": self.reject_reason,
            "activated_ts_ms": self.activated_ts_ms,
            "created_ts_ms": self.created_ts_ms,
            "updated_ts_ms": self.updated_ts_ms,
        }


class IntentStore:
    """基于 SQLite 的交易意图与执行审计存储。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._init_schema()

    def _configure_connection(self) -> None:
        """启用 WAL 与 busy_timeout，避免 CLI / 只读工具与守护进程并发访问时 ``database is locked``。

        ``busy_timeout`` 与 ``connect(timeout=)`` 语义重叠，PRAGMA 生效后实际
        锁等待上限以 PRAGMA 为准（5s），因此两边统一成同一个值。
        """
        if self.db_path == ":memory:":
            return
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        with self._conn:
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
                    avg_entry_price TEXT,
                    realized_pnl TEXT NOT NULL DEFAULT '0',
                    reject_reason TEXT,
                    activated_ts_ms INTEGER,
                    created_ts_ms INTEGER NOT NULL,
                    updated_ts_ms INTEGER NOT NULL
                )
                """
            )
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(intents)").fetchall()
            }
            if "activated_ts_ms" not in cols:
                self._conn.execute("ALTER TABLE intents ADD COLUMN activated_ts_ms INTEGER")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_ms INTEGER NOT NULL,
                    intent_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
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

    # -- 宏观事件缓存 ------------------------------------------------------ #

    def replace_macro_events(
        self,
        events: Sequence[Tuple[str, int]],
        *,
        source: str,
        fetched_ts_ms: int,
    ) -> int:
        """用最新拉取结果整体替换动态宏观事件缓存（同一 ``source`` 维度）。"""
        with self._conn:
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

    def upsert_intent(self, rec: IntentRecord) -> None:
        now_ms = int(time.time() * 1000)
        created = rec.created_ts_ms or now_ms
        updated = rec.updated_ts_ms or now_ms
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO intents (
                    intent_id, status, dry_run, intent_json, suggested_qty,
                    effective_leverage, entry_order_id, stop_order_id,
                    tp_order_ids_json, filled_qty, avg_entry_price,
                    realized_pnl, reject_reason, activated_ts_ms, created_ts_ms, updated_ts_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    avg_entry_price=excluded.avg_entry_price,
                    realized_pnl=excluded.realized_pnl,
                    reject_reason=excluded.reject_reason,
                    activated_ts_ms=excluded.activated_ts_ms,
                    updated_ts_ms=excluded.updated_ts_ms
                """,
                (
                    rec.intent_id,
                    str(rec.status),
                    1 if rec.dry_run else 0,
                    json.dumps(rec.intent.to_dict(), ensure_ascii=False),
                    rec.suggested_qty,
                    rec.effective_leverage,
                    rec.entry_order_id,
                    rec.stop_order_id,
                    json.dumps(rec.tp_order_ids, ensure_ascii=False),
                    rec.filled_qty,
                    rec.avg_entry_price,
                    rec.realized_pnl,
                    rec.reject_reason,
                    rec.activated_ts_ms,
                    created,
                    updated,
                ),
            )

    def record_event(
        self,
        intent_id: str,
        event_type: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        ts_ms: Optional[int] = None,
    ) -> None:
        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO audit_events (ts_ms, intent_id, event_type, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    now_ms,
                    intent_id,
                    event_type,
                    json.dumps(payload or {}, ensure_ascii=False, default=str),
                ),
            )

    def _row_to_record(self, row: sqlite3.Row) -> IntentRecord:
        intent = TradeIntent.from_dict(json.loads(row["intent_json"]))
        return IntentRecord(
            intent_id=row["intent_id"],
            status=IntentStatus.from_value(row["status"]),
            intent=intent,
            dry_run=bool(row["dry_run"]),
            suggested_qty=row["suggested_qty"],
            effective_leverage=row["effective_leverage"],
            entry_order_id=row["entry_order_id"],
            stop_order_id=row["stop_order_id"],
            tp_order_ids=json.loads(row["tp_order_ids_json"]),
            filled_qty=row["filled_qty"],
            avg_entry_price=row["avg_entry_price"],
            realized_pnl=row["realized_pnl"],
            reject_reason=row["reject_reason"],
            activated_ts_ms=int(row["activated_ts_ms"]) if row["activated_ts_ms"] is not None else None,
            created_ts_ms=int(row["created_ts_ms"]),
            updated_ts_ms=int(row["updated_ts_ms"]),
        )

    def get_intent(self, intent_id: str) -> Optional[IntentRecord]:
        cur = self._conn.execute(
            "SELECT * FROM intents WHERE intent_id = ?", (intent_id,)
        )
        row = cur.fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_intents(
        self, status: Optional[IntentStatus] = None
    ) -> List[IntentRecord]:
        if status is not None:
            cur = self._conn.execute(
                "SELECT * FROM intents WHERE status = ? ORDER BY created_ts_ms DESC",
                (str(status),),
            )
        else:
            cur = self._conn.execute(
                "SELECT * FROM intents ORDER BY created_ts_ms DESC"
            )
        return [self._row_to_record(r) for r in cur.fetchall()]

    def list_non_terminal_intents(self) -> List[IntentRecord]:
        cur = self._conn.execute(
            "SELECT * FROM intents WHERE status NOT IN (?, ?, ?) ORDER BY created_ts_ms DESC",
            (
                str(IntentStatus.CLOSED),
                str(IntentStatus.REJECTED),
                str(IntentStatus.EXPIRED),
            ),
        )
        return [self._row_to_record(r) for r in cur.fetchall()]

    def list_events(self, intent_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if intent_id is not None:
            cur = self._conn.execute(
                "SELECT * FROM audit_events WHERE intent_id = ? ORDER BY id ASC",
                (intent_id,),
            )
        else:
            cur = self._conn.execute(
                "SELECT * FROM audit_events ORDER BY id ASC"
            )
        out: List[Dict[str, Any]] = []
        for row in cur.fetchall():
            out.append(
                {
                    "id": int(row["id"]),
                    "ts_ms": int(row["ts_ms"]),
                    "intent_id": row["intent_id"],
                    "event_type": row["event_type"],
                    "payload": json.loads(row["payload_json"]),
                }
            )
        return out

    def total_realized_pnl(
        self,
        *,
        since_ts_ms: Optional[int] = None,
        dry_run: Optional[bool] = None,
    ) -> Decimal:
        """累计已实现盈亏。

        * ``since_ts_ms`` —— 只统计 ``updated_ts_ms >= since_ts_ms`` 的意图。
          日内亏损熔断必须传当日日界时间戳，否则跨日历史盈亏会永久累加进
          "日内亏损"（P0-1）。
        * ``dry_run`` —— 只统计模拟（``True``）或实盘（``False``）意图。
          同一 SQLite 库里跑过演练时，实盘熔断不能被演练盈亏污染（P0-1）。
          ``None`` 表示不过滤（累计盈亏展示用）。
        """
        sql = "SELECT realized_pnl FROM intents WHERE 1 = 1"
        params: List[Any] = []
        if dry_run is not None:
            sql += " AND dry_run = ?"
            params.append(1 if dry_run else 0)
        if since_ts_ms is not None:
            sql += " AND updated_ts_ms >= ?"
            params.append(int(since_ts_ms))
        cur = self._conn.execute(sql, tuple(params))
        total = Decimal("0")
        for row in cur.fetchall():
            total += Decimal(row["realized_pnl"])
        return total

    def active_count(self) -> int:
        cur = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM intents WHERE status IN (?, ?, ?)",
            (
                str(IntentStatus.ENTERING),
                str(IntentStatus.ACTIVE),
                str(IntentStatus.CLOSING),
            ),
        )
        row = cur.fetchone()
        return int(row["cnt"]) if row is not None else 0
