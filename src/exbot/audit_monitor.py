# -*- coding: utf-8 -*-
"""Quantitative Self-Audit, Drift Detection & Tiered Self-Protection Monitor (v2).

Calibrated strictly against the 6-year (2021-2026) Plan A (RBOT + BBSS, continuous perp)
empirical baseline on SOXL:
- Non-severe anomalies -> L1_WARN (alert + structured audit trail ONLY, zero trading interference)
- Confirmed severe anomalies -> L2_PROTECT (enter DRAINING: block new entries while keeping
  existing positions fully managed by exchange SL, reconciliation, and trailing stops)
- Every anomaly, state transition, metric snapshot, and running state is persisted to an
  isolated WAL SQLite database (``state/self_audit.db``: ``self_audit_events`` +
  ``self_audit_state``) and append-only JSONL, with full thread-safety and exception isolation.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
import json
import logging
import math
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)


class AuditLevel(str, Enum):
    OK = "OK"
    L1_WARN = "L1_WARN"
    L2_PROTECT = "L2_PROTECT"


class AuditCategory(str, Enum):
    MARKET = "MARKET"
    STRATEGY = "STRATEGY"
    EXECUTION = "EXECUTION"
    INTEGRITY = "INTEGRITY"


class StrategyGovernanceStatus(str, Enum):
    ACTIVE = "ACTIVE"
    QUARANTINE = "QUARANTINE"


_CANON_STRATEGY_MAP: Dict[str, str] = {
    "PORTFOLIO": "PORTFOLIO",
    "RBOT": "RBOT",
    "REGIME_BREAKOUT_OI_TREND": "RBOT",
    "BBSS": "BBSS",
    "BEAR_BOUNCESHORT_30M": "BBSS",
    "DMRR": "DMRR",
    "DUAL_MODE_REGIME_ROUTER": "DMRR",
}


def normalize_audit_strategy_id(raw_id: Optional[str]) -> str:
    """Normalize strategy ID to canonical scope (PORTFOLIO / RBOT / BBSS / DMRR / custom upper)."""
    s = str(raw_id or "").strip().upper()
    if not s:
        return "PORTFOLIO"
    if s in _CANON_STRATEGY_MAP:
        return _CANON_STRATEGY_MAP[s]
    try:
        from routing.strategy_registry import DEFAULT_STRATEGY_REGISTRY

        resolved = DEFAULT_STRATEGY_REGISTRY.resolve_canonical_id(s)
        if resolved:
            return resolved
    except Exception:
        pass
    for token in ("RBOT", "BBSS", "DMRR"):
        if token in s:
            return token
    return s


def normalize_audit_scope(strategy_id: Optional[str], symbol: Optional[str] = None) -> str:
    """Build scoped audit key: L0='PORTFOLIO', L1='<symbol>', L2='<symbol>::<strategy_id>'."""
    canon = normalize_audit_strategy_id(strategy_id)
    sym = str(symbol or "").strip()
    if not sym:
        return canon
    if canon == "PORTFOLIO":
        return sym
    return f"{sym}::{canon}"


@dataclass(frozen=True)
class SymbolDailyMarketSample:
    """Per-symbol daily market structure metrics for multi-symbol self-audit (P0-1)."""

    market_daily_ret_pct: Optional[float] = None
    rv20_ann_pct: Optional[float] = None
    hmm_regime: Optional[str] = None
    hmm_switches_14d: Optional[int] = None
    hmm_switches_30d: Optional[int] = None
    funding_rate_8h_bp: Optional[float] = None


def _utc_date_str(ts_ms: int) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


@dataclass(frozen=True)
class SelfAuditConfig:
    """Empirically calibrated v2 thresholds (6Y Plan A RBOT+BBSS baseline: 2021-2026 SOXL)."""

    # --- Market Structure (SOXL 6Y: |ret| P99=22.55%, P99.5=24.73%; RV20 P5=57.8%, P95=192.5%) ---
    daily_shock_warn_pct: float = 20.0
    daily_shock_protect_pct: float = 25.0  # Matches single_day_shock_pct survival bound
    rv20_high_warn_pct: float = 200.0
    rv20_low_warn_pct: float = 45.0
    rv20_extreme_protect_pct: float = 270.0
    hmm_switches_14d_warn: int = 5  # Strictly > 6Y healthy max (4)
    hmm_switches_30d_warn: int = 7  # Strictly > 6Y healthy max (6)
    hmm_history_max_days: int = 35
    neg_funding_rate_bp: float = -5.0  # -0.05% per 8h
    neg_funding_streak_warn: int = 6

    # --- Strategy Performance (P1-1: Active-day log-return CUSUM, sigma=0.03595, 6Y max=5.643σ) ---
    baseline_daily_std: float = 0.03595
    cusum_allowance_sigma: float = 0.10
    cusum_warn_sigma: float = 5.50  # Close to 6Y active-day log P99 (5.396σ)
    cusum_protect_sigma: float = 7.50  # +32.9% margin above 6Y healthy max (5.643σ)
    cusum_recovery_sigma: float = 2.80  # Hysteresis recovery threshold
    max_underwater_days_warn: int = 120  # WARN only

    # --- Trade-level Statistical Drift (P1-2: Dual-tier PORTFOLIO + per-strategy ledgers) ---
    trade_window_size: int = 20
    min_trades_for_stat: int = 20
    baseline_win_rate: float = 0.529
    strategy_baseline_win_rates: Mapping[str, float] = field(
        default_factory=lambda: {
            "PORTFOLIO": 0.529,
            "RBOT": 0.486,
            "BBSS": 0.567,
        }
    )
    win_rate_warn_pvalue: float = 0.05
    win_rate_protect_pvalue: float = 0.01
    rolling_pf_warn_floor: float = 0.75  # Independent L1 channel (calibrated for high SNR; does NOT require p-value)
    rolling_pf_protect_floor: float = 0.85  # Co-required with p <= 0.01 for STRAT_STAT_EDGE_COLLAPSE
    # Major-4 / Stage-5 calibrated outside 6Y Plan A healthy envelope (PORTFOLIO minPF=0.410, maxWinLoss=21.33%):
    # (PF < 0.40 AND net_loss >= 24.0% equity) OR (PF < 0.30 AND net_loss >= 12.0% equity)
    rolling_pf_severe_protect_floor: float = 0.40
    rolling_pf_severe_net_loss_pct: float = 24.0
    rolling_pf_hard_protect_floor: float = 0.30
    rolling_pf_hard_net_loss_pct: float = 12.0
    consec_losses_warn: int = 7  # PORTFOLIO 6Y max=7
    consec_losses_protect: int = 11
    per_strategy_consec_losses_warn: int = 6  # RBOT/BBSS 6Y max=6
    per_strategy_consec_losses_protect: int = 9

    # --- Execution Implementation Shortfall (Backtest assumption: 5bp one-way) ---
    slippage_window_size: int = 10
    min_fills_for_slip: int = 5
    slippage_avg_warn_bp: float = 20.0
    slippage_single_warn_bp: float = 50.0
    slippage_avg_protect_bp: float = 45.0
    chase_fail_rate_warn: float = 0.30

    # --- Hard Drawdown Safety Backstop (P1-4: 5-tier monotonic 25%<28%<35%<42%<46%) ---
    dd_warn_pct: float = 25.0
    dd_recovery_pct: float = 20.0
    dd_protect_pct: float = 46.0

    # --- Co-confirmation for Market Shock L2 ---
    shock_protect_adverse_eq_ret_pct: float = -10.0
    shock_protect_dd_pct: float = 25.0

    # --- Data Feed Stale & Active-State Signal Drought (P2-1 + Major-2) ---
    data_feed_stale_warn_sec: float = 300.0  # 5 min
    data_feed_stale_protect_sec: float = 1800.0  # 30 min (feed_ok=False only by default)
    bar_stale_warn_multiplier: float = 2.5
    bar_stale_protect_multiplier: float = 6.0
    bar_stale_triggers_l2: bool = False  # Major-2: avoid L2 false trips on US market close/weekend
    max_signal_bar_lag_sec: Optional[float] = None  # P0-01 红线 #4: 显式 1h (3600s) 信号滞后硬上限
    portfolio_signal_drought_warn_days: float = 45.0
    strategy_signal_drought_warn_days: Mapping[str, float] = field(
        default_factory=lambda: {
            "RBOT": 60.0,
            "BBSS": 45.0,
        }
    )

    # --- Cross Margin Coverage Ratio & Liquidation Distance (P2-2 + Major-3) ---
    # margin_ratio_pct = (equity / maint_margin) * 100 (100% = liquidation, larger is safer)
    margin_ratio_warn_pct: float = 250.0
    margin_ratio_protect_pct: float = 160.0
    liq_distance_warn_pct: float = 20.0
    liq_distance_protect_pct: float = 12.0
    margin_missing_warn_streak: int = 3

    # --- Per-Strategy QUARANTINE Governance (P2-07B, pure Decimal) ---
    quarantine_scale: Decimal = Decimal("0.25")
    quarantine_slippage_threshold_bp: Decimal = Decimal("25.0")
    quarantine_slippage_consec_count: int = 3
    quarantine_rolling_trade_window: int = 30
    quarantine_rolling_pf_floor: Decimal = Decimal("0.80")
    quarantine_rolling_net_pnl_floor: Decimal = Decimal("0")

    # --- Anti-Spam, Persistence & Governance ---
    warn_cooldown_sec: float = 6.0 * 3600.0
    persistent_daily_warn_cooldown_sec: float = 7.0 * 86400.0
    protect_cooldown_sec: float = 3600.0
    state_persist_throttle_sec: float = 60.0
    auto_recover_protect: bool = False


@dataclass(frozen=True)
class AuditEvent:
    """Immutable, post-mortem-ready self-audit record."""

    ts_ms: int
    account_id: str
    strategy_id: str
    level: AuditLevel
    category: AuditCategory
    rule_id: str
    summary: str
    reason_detail: str
    action_taken: str  # "ALERT_ONLY" | "ENTER_DRAINING" | "RECOVERED"
    metrics: Dict[str, Any] = field(default_factory=dict)
    thresholds: Dict[str, Any] = field(default_factory=dict)
    market_context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ts_ms": self.ts_ms,
            "account_id": self.account_id,
            "strategy_id": self.strategy_id,
            "level": self.level.value,
            "category": self.category.value,
            "rule_id": self.rule_id,
            "summary": self.summary,
            "reason_detail": self.reason_detail,
            "action_taken": self.action_taken,
            "metrics": dict(self.metrics),
            "thresholds": dict(self.thresholds),
            "market_context": dict(self.market_context),
        }

    def format_telegram(self) -> str:
        badge = (
            "🚨 [L2 自我保护]"
            if self.level == AuditLevel.L2_PROTECT
            else ("⚠️ [L1 预警]" if self.level == AuditLevel.L1_WARN else "✅ [恢复]")
        )
        lines = [
            f"{badge} {self.category.value} | {self.rule_id}",
            f"账号/策略: {self.account_id} / {self.strategy_id}",
            f"结论: {self.summary}",
            f"原因: {self.reason_detail}",
            f"动作: {self.action_taken}",
        ]
        if self.metrics:
            kv = ", ".join(f"{k}={v}" for k, v in list(self.metrics.items())[:6])
            lines.append(f"关键指标: {kv}")
        if self.level == AuditLevel.L2_PROTECT:
            lines.append(f"解除方式: 复盘确认后执行 /audit_ack {self.account_id} <复盘说明>")
        return "\n".join(lines)


class SelfAuditJournal:
    """Thread-safe dual-sink durable audit store (isolated WAL SQLite + append-only JSONL).

    Major-1: Maintains a single lazily-opened persistent SQLite connection guarded by
    ``_io_lock`` (eliminating ``with sqlite3.connect()`` FD leaks), WAL mode,
    ``synchronous=NORMAL``, ``busy_timeout=5000``, and strict exception isolation.
    """

    def __init__(
        self,
        *,
        sqlite_path: Optional[Path] = None,
        jsonl_path: Optional[Path] = None,
    ) -> None:
        self.sqlite_path = Path(sqlite_path) if sqlite_path is not None else None
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._io_lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._mem_events: List[AuditEvent] = []
        self._mem_states: Dict[str, Dict[str, Any]] = {}

        if self.sqlite_path is not None:
            try:
                self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
                self._ensure_conn_locked()
            except Exception as exc:  # noqa: BLE001
                logger.warning("SelfAuditJournal SQLite init failed (isolated): %s", exc)
        if self.jsonl_path is not None:
            try:
                self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("SelfAuditJournal JSONL dir init failed (isolated): %s", exc)

    def _open_conn(self) -> sqlite3.Connection:
        assert self.sqlite_path is not None
        conn = sqlite3.connect(
            str(self.sqlite_path),
            timeout=5.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS self_audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                account_id TEXT NOT NULL,
                strategy_id TEXT NOT NULL,
                level TEXT NOT NULL,
                category TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                reason_detail TEXT NOT NULL,
                action_taken TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                thresholds_json TEXT NOT NULL,
                market_context_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_self_audit_ts ON self_audit_events(ts_ms)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_self_audit_rule ON self_audit_events(rule_id, level)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_self_audit_acct ON self_audit_events(account_id, ts_ms)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS self_audit_state (
                account_id        TEXT PRIMARY KEY,
                schema_version    INTEGER NOT NULL DEFAULT 2,
                updated_ts_ms     INTEGER NOT NULL,
                draining_active   INTEGER NOT NULL DEFAULT 0,
                draining_reason   TEXT,
                peak_equity       REAL NOT NULL DEFAULT 0.0,
                last_equity       REAL,
                cusum_sigma       REAL NOT NULL DEFAULT 0.0,
                underwater_days   INTEGER NOT NULL DEFAULT 0,
                state_json        TEXT NOT NULL
            )
            """
        )
        conn.commit()
        return conn

    def _ensure_conn_locked(self) -> Optional[sqlite3.Connection]:
        if self.sqlite_path is None:
            return None
        if self._conn is None:
            self._conn = self._open_conn()
        return self._conn

    def _reset_conn_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None

    def close(self) -> None:
        """Close persistent SQLite connection cleanly."""
        with self._io_lock:
            self._reset_conn_locked()

    def wal_checkpoint(self, mode: str = "PASSIVE") -> bool:
        """Run SQLite WAL checkpoint safely under ``_io_lock``."""
        mode_clean = str(mode or "PASSIVE").strip().upper()
        if mode_clean not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            mode_clean = "PASSIVE"
        with self._io_lock:
            if self.sqlite_path is None:
                return False
            for attempt in range(2):
                try:
                    conn = self._ensure_conn_locked()
                    if conn is None:
                        return False
                    conn.execute(f"PRAGMA wal_checkpoint({mode_clean});")
                    return True
                except sqlite3.Error as exc:
                    self._reset_conn_locked()
                    if attempt == 1:
                        logger.warning("SelfAuditJournal wal_checkpoint failed (isolated): %s", exc)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("SelfAuditJournal wal_checkpoint unexpected error: %s", exc)
                    return False
        return False

    def record(self, event: AuditEvent) -> None:
        """Persist an audit event to memory, SQLite, and JSONL with strict error isolation."""
        with self._io_lock:
            self._mem_events.append(event)
            if len(self._mem_events) > 2000:
                self._mem_events = self._mem_events[-1000:]

            if self.sqlite_path is not None:
                params = (
                    event.ts_ms,
                    event.account_id,
                    event.strategy_id,
                    event.level.value,
                    event.category.value,
                    event.rule_id,
                    event.summary,
                    event.reason_detail,
                    event.action_taken,
                    json.dumps(event.metrics, ensure_ascii=False, sort_keys=True),
                    json.dumps(event.thresholds, ensure_ascii=False, sort_keys=True),
                    json.dumps(event.market_context, ensure_ascii=False, sort_keys=True),
                )
                for attempt in range(2):
                    try:
                        conn = self._ensure_conn_locked()
                        if conn is None:
                            break
                        conn.execute(
                            """
                            INSERT INTO self_audit_events (
                                ts_ms, account_id, strategy_id, level, category, rule_id,
                                summary, reason_detail, action_taken,
                                metrics_json, thresholds_json, market_context_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            params,
                        )
                        conn.commit()
                        break
                    except sqlite3.Error as exc:
                        self._reset_conn_locked()
                        if attempt == 1:
                            logger.warning("SelfAuditJournal SQLite record failed (isolated): %s", exc)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("SelfAuditJournal SQLite record error (isolated): %s", exc)
                        break

            if self.jsonl_path is not None:
                try:
                    self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("SelfAuditJournal JSONL append failed (isolated): %s", exc)

    def save_state(
        self,
        account_id: str,
        *,
        updated_ts_ms: int,
        draining_active: bool,
        draining_reason: Optional[str],
        peak_equity: float,
        last_equity: Optional[float],
        cusum_sigma: float,
        underwater_days: int,
        state_dict: Dict[str, Any],
        schema_version: int = 2,
    ) -> bool:
        """Atomically upsert running audit state for ``account_id``."""
        acc = str(account_id)
        payload = {
            "account_id": acc,
            "schema_version": int(schema_version),
            "updated_ts_ms": int(updated_ts_ms),
            "draining_active": 1 if draining_active else 0,
            "draining_reason": draining_reason,
            "peak_equity": float(peak_equity),
            "last_equity": float(last_equity) if last_equity is not None else None,
            "cusum_sigma": float(cusum_sigma),
            "underwater_days": int(underwater_days),
            "state": dict(state_dict),
        }
        with self._io_lock:
            self._mem_states[acc] = payload
            if self.sqlite_path is None:
                return True
            state_json = json.dumps(state_dict, ensure_ascii=False, sort_keys=True)
            params = (
                acc,
                int(schema_version),
                int(updated_ts_ms),
                1 if draining_active else 0,
                draining_reason,
                float(peak_equity),
                float(last_equity) if last_equity is not None else None,
                float(cusum_sigma),
                int(underwater_days),
                state_json,
            )
            for attempt in range(2):
                try:
                    conn = self._ensure_conn_locked()
                    if conn is None:
                        return False
                    conn.execute(
                        """
                        INSERT INTO self_audit_state (
                            account_id, schema_version, updated_ts_ms,
                            draining_active, draining_reason,
                            peak_equity, last_equity, cusum_sigma, underwater_days,
                            state_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(account_id) DO UPDATE SET
                            schema_version = excluded.schema_version,
                            updated_ts_ms = excluded.updated_ts_ms,
                            draining_active = excluded.draining_active,
                            draining_reason = excluded.draining_reason,
                            peak_equity = excluded.peak_equity,
                            last_equity = excluded.last_equity,
                            cusum_sigma = excluded.cusum_sigma,
                            underwater_days = excluded.underwater_days,
                            state_json = excluded.state_json
                        """,
                        params,
                    )
                    conn.commit()
                    return True
                except sqlite3.Error as exc:
                    self._reset_conn_locked()
                    if attempt == 1:
                        logger.warning("SelfAuditJournal save_state failed (isolated): %s", exc)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("SelfAuditJournal save_state error (isolated): %s", exc)
                    return False
        return False

    def load_state(self, account_id: str) -> Optional[Dict[str, Any]]:
        """Load persisted audit state row (top-level columns + parsed ``state_json``)."""
        acc = str(account_id)
        with self._io_lock:
            if self.sqlite_path is not None and self.sqlite_path.is_file():
                for attempt in range(2):
                    try:
                        conn = self._ensure_conn_locked()
                        if conn is None:
                            break
                        row = conn.execute(
                            "SELECT * FROM self_audit_state WHERE account_id = ?",
                            (acc,),
                        ).fetchone()
                        if row is None:
                            return None
                        parsed_state: Optional[Dict[str, Any]] = None
                        raw_json = row["state_json"]
                        try:
                            obj = json.loads(raw_json)
                            if isinstance(obj, dict):
                                parsed_state = obj
                        except Exception as exc:  # noqa: BLE001
                            logger.error(
                                "SelfAuditJournal[%s] corrupted state_json (will fail-closed on top-level columns): %s",
                                acc,
                                exc,
                            )
                        return {
                            "account_id": row["account_id"],
                            "schema_version": int(row["schema_version"]),
                            "updated_ts_ms": int(row["updated_ts_ms"]),
                            "draining_active": bool(row["draining_active"]),
                            "draining_reason": row["draining_reason"],
                            "peak_equity": float(row["peak_equity"] or 0.0),
                            "last_equity": float(row["last_equity"]) if row["last_equity"] is not None else None,
                            "cusum_sigma": float(row["cusum_sigma"] or 0.0),
                            "underwater_days": int(row["underwater_days"] or 0),
                            "state": parsed_state,
                        }
                    except sqlite3.Error as exc:
                        self._reset_conn_locked()
                        if attempt == 1:
                            logger.warning("SelfAuditJournal load_state failed (isolated): %s", exc)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("SelfAuditJournal load_state error (isolated): %s", exc)
                        break
            cached = self._mem_states.get(acc)
            return dict(cached) if cached is not None else None

    def query_recent(
        self,
        limit: int = 50,
        *,
        level: Optional[AuditLevel] = None,
        account_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._io_lock:
            if self.sqlite_path is not None and self.sqlite_path.is_file():
                for attempt in range(2):
                    try:
                        conn = self._ensure_conn_locked()
                        if conn is None:
                            break
                        clauses: List[str] = []
                        args: List[Any] = []
                        if level is not None:
                            clauses.append("level = ?")
                            args.append(level.value)
                        if account_id is not None:
                            clauses.append("account_id = ?")
                            args.append(str(account_id))
                        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                        args.append(int(limit))
                        rows = conn.execute(
                            f"SELECT * FROM self_audit_events {where_sql} ORDER BY ts_ms DESC, id DESC LIMIT ?",
                            tuple(args),
                        ).fetchall()
                        return [
                            {
                                "id": r["id"],
                                "ts_ms": r["ts_ms"],
                                "account_id": r["account_id"],
                                "strategy_id": r["strategy_id"],
                                "level": r["level"],
                                "category": r["category"],
                                "rule_id": r["rule_id"],
                                "summary": r["summary"],
                                "reason_detail": r["reason_detail"],
                                "action_taken": r["action_taken"],
                                "metrics": json.loads(r["metrics_json"]),
                                "thresholds": json.loads(r["thresholds_json"]),
                                "market_context": json.loads(r["market_context_json"]),
                            }
                            for r in rows
                        ]
                    except sqlite3.Error as exc:
                        self._reset_conn_locked()
                        if attempt == 1:
                            logger.warning("SelfAuditJournal query_recent failed (isolated): %s", exc)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("SelfAuditJournal query_recent error (isolated): %s", exc)
                        break

            evs = list(self._mem_events)
            if level is not None:
                evs = [e for e in evs if e.level == level]
            if account_id is not None:
                evs = [e for e in evs if e.account_id == str(account_id)]
            return [e.to_dict() for e in reversed(evs[-int(limit) :])]

    def export_postmortem_summary(self, limit: int = 200, *, account_id: Optional[str] = None) -> Dict[str, Any]:
        rows = self.query_recent(limit=limit, account_id=account_id)
        by_level: Dict[str, int] = {}
        by_rule: Dict[str, int] = {}
        for r in rows:
            by_level[r["level"]] = by_level.get(r["level"], 0) + 1
            by_rule[r["rule_id"]] = by_rule.get(r["rule_id"], 0) + 1
        return {
            "total_events": len(rows),
            "counts_by_level": by_level,
            "counts_by_rule": by_rule,
            "latest_protect_events": [r for r in rows if r["level"] == AuditLevel.L2_PROTECT.value][:10],
            "latest_warn_events": [r for r in rows if r["level"] == AuditLevel.L1_WARN.value][:10],
        }


def _binomial_lower_tail_pvalue(k: int, n: int, p0: float) -> float:
    """Exact one-sided lower-tail Binomial P(X <= k | n, p0) without scipy."""
    if n <= 0:
        return 1.0
    k = max(0, min(k, n))
    p0 = min(1.0, max(0.0, float(p0)))
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i) * (p0 ** i) * ((1.0 - p0) ** (n - i))
    return min(1.0, max(0.0, total))


@dataclass
class StrategyTradeLedger:
    """Rolling closed-trade ledger for a single scope (PORTFOLIO / RBOT / BBSS)."""

    maxlen: int = 50
    trade_pnls: Deque[float] = field(default_factory=lambda: deque(maxlen=50))
    consec_losses: int = 0
    total_trades: int = 0

    def __post_init__(self) -> None:
        if self.trade_pnls.maxlen != self.maxlen:
            self.trade_pnls = deque(self.trade_pnls, maxlen=self.maxlen)

    def record(self, pnl: float) -> None:
        val = float(pnl)
        self.trade_pnls.append(val)
        self.total_trades += 1
        if val < 0.0:
            self.consec_losses += 1
        elif val > 0.0:
            self.consec_losses = 0

    def rolling_stats(self, window_size: int) -> Dict[str, Any]:
        win_slice = list(self.trade_pnls)[-window_size:]
        n = len(win_slice)
        if n == 0:
            return {
                "n": 0,
                "wins": 0,
                "win_rate_pct": None,
                "pf": None,
                "net_pnl": 0.0,
                "consec_losses": self.consec_losses,
                "total_trades": self.total_trades,
            }
        wins = sum(1 for x in win_slice if x > 0.0)
        gross_win = sum(x for x in win_slice if x > 0.0)
        gross_loss = abs(sum(x for x in win_slice if x < 0.0))
        pf = (gross_win / gross_loss) if gross_loss > 1e-9 else 9.99
        return {
            "n": n,
            "wins": wins,
            "win_rate_pct": round(wins / n * 100.0, 1),
            "pf": round(pf, 3),
            "net_pnl": round(sum(win_slice), 4),
            "consec_losses": self.consec_losses,
            "total_trades": self.total_trades,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trade_pnls": [float(x) for x in self.trade_pnls],
            "consec_losses": int(self.consec_losses),
            "total_trades": int(self.total_trades),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, maxlen: int) -> "StrategyTradeLedger":
        raw_pnls = data.get("trade_pnls") or []
        pnls: List[float] = []
        for item in raw_pnls:
            try:
                v = float(item)
                if math.isfinite(v):
                    pnls.append(v)
            except (TypeError, ValueError):
                continue
        return cls(
            maxlen=maxlen,
            trade_pnls=deque(pnls[-maxlen:], maxlen=maxlen),
            consec_losses=max(0, int(data.get("consec_losses") or 0)),
            total_trades=max(0, int(data.get("total_trades") or len(pnls))),
        )


@dataclass
class AuditEvaluationResult:
    """Outcome of a single monitor evaluation cycle (P0-1: L0 account vs L1/L2 scoped draining)."""

    highest_level: AuditLevel
    should_enter_draining: bool
    draining_reason: Optional[str]
    emitted_events: Tuple[AuditEvent, ...] = ()
    snapshot: Dict[str, Any] = field(default_factory=dict)
    draining_scopes: Tuple[str, ...] = ()


class SelfAuditMonitor:
    """Thread-safe stateful causal self-audit & drift protection engine for a single account."""

    _MAX_DEDUP_IDS = 500

    def __init__(
        self,
        account_id: str,
        *,
        config: Optional[SelfAuditConfig] = None,
        journal: Optional[SelfAuditJournal] = None,
        symbol_configs: Optional[Mapping[str, SelfAuditConfig]] = None,
    ) -> None:
        self.account_id = str(account_id)
        self.config = config or SelfAuditConfig()
        self.symbol_configs: Dict[str, SelfAuditConfig] = dict(symbol_configs or {})
        self.journal = journal or SelfAuditJournal()
        self._state_lock = threading.RLock()

        # Equity & active-day log-return CUSUM trackers
        self._peak_equity: float = 0.0
        self._last_equity: Optional[float] = None
        self._last_daily_date_utc: Optional[str] = None
        self._underwater_days: int = 0
        self._active_days_count: int = 0
        self._cusum_sigma: float = 0.0
        self._neg_funding_streak: int = 0
        self._hmm_regime_history: List[List[str]] = []  # [[utc_date, regime], ...]

        # Dual-tier trade ledgers (PORTFOLIO + per-strategy RBOT/BBSS)
        self._ledger_maxlen = max(self.config.trade_window_size, 50)
        self._ledgers: Dict[str, StrategyTradeLedger] = {
            "PORTFOLIO": StrategyTradeLedger(maxlen=self._ledger_maxlen)
        }

        # Execution quality & idempotent intent dedup
        self._slippage_bps: Deque[float] = deque(maxlen=max(self.config.slippage_window_size, 20))
        self._chase_outcomes: Deque[bool] = deque(maxlen=20)
        self._audited_intent_ids: Deque[str] = deque(maxlen=self._MAX_DEDUP_IDS)
        self._audited_intent_ids_set: Set[str] = set()
        self._audited_entry_intent_ids: Deque[str] = deque(maxlen=self._MAX_DEDUP_IDS)
        self._audited_entry_intent_ids_set: Set[str] = set()
        self._audited_exit_fill_keys: Deque[str] = deque(maxlen=self._MAX_DEDUP_IDS)
        self._audited_exit_fill_keys_set: Set[str] = set()

        # Liveness (feed stale + active-state signal drought) & margin trackers
        self._last_feed_ts_ms: Optional[int] = None
        self._last_bar_ts_by_strategy: Dict[str, int] = {}
        self._active_drought_days_by_strategy: Dict[str, float] = {"PORTFOLIO": 0.0}
        self._last_drought_tick_ts_by_strategy: Dict[str, int] = {}
        self._consecutive_margin_missing: int = 0
        self._last_margin_ratio_pct: Optional[float] = None
        self._last_min_liq_distance_pct: Optional[float] = None

        # Governance & persistence throttle
        self._active_rules: Dict[str, AuditLevel] = {}
        self._last_emitted_ts_ms: Dict[str, int] = {}
        self._draining_active: bool = False
        self._draining_reason: Optional[str] = None
        self._draining_by_scope: Dict[str, str] = {}
        self._persisted_circuit_scopes: Dict[str, str] = {}
        self._slippage_bps_by_symbol: Dict[str, Deque[float]] = {}
        # P2-07B: 分策略 QUARANTINE 隔离状态机
        self._quarantined_strategies: Dict[str, Dict[str, Any]] = {}
        self._strategy_slippage_breach_streak: Dict[str, int] = {}
        self._strategy_quarantine_trades: Dict[str, Deque[Decimal]] = {}
        self._last_market_context: Dict[str, Any] = {}
        self._last_persist_ts_ms: int = 0

    def _config_for_symbol(self, symbol: Optional[str]) -> SelfAuditConfig:
        if symbol and symbol in self.symbol_configs:
            return self.symbol_configs[symbol]
        return self.config

    @property
    def draining_active(self) -> bool:
        with self._state_lock:
            return self._draining_active

    @property
    def draining_reason(self) -> Optional[str]:
        with self._state_lock:
            return self._draining_reason

    @property
    def draining_scopes(self) -> Tuple[str, ...]:
        with self._state_lock:
            return tuple(sorted(self._draining_by_scope.keys()))

    @property
    def persisted_circuit_scopes(self) -> Tuple[str, ...]:
        with self._state_lock:
            return tuple(sorted(self._persisted_circuit_scopes.keys()))

    def sync_strategy_circuit_scopes(
        self,
        paused_scopes: Any,
    ) -> Dict[str, Any]:
        """同步持久化策略熔断作用域到可观测快照，区分瞬时审计排空与永久人工确认态（Module 2 §3.2.2）。"""
        with self._state_lock:
            next_map: Dict[str, str] = {}
            if isinstance(paused_scopes, Mapping):
                for k, v in paused_scopes.items():
                    sk = str(k or "").strip()
                    if sk:
                        next_map[sk] = str(v or "strategy_circuit_paused")
            elif paused_scopes is not None:
                for item in paused_scopes:
                    sk = str(item or "").strip()
                    if sk:
                        next_map[sk] = "strategy_circuit_paused"
            self._persisted_circuit_scopes = next_map
            return self._status_snapshot_locked()

    def set_strategy_circuit_paused(
        self,
        symbol: str,
        strategy_id: str,
        *,
        paused: bool,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """更新单个策略作用域的持久化熔断可观测状态并返回刷新后的快照。"""
        scoped = normalize_audit_scope(strategy_id, symbol)
        with self._state_lock:
            if paused:
                self._persisted_circuit_scopes[scoped] = str(reason or f"strategy_circuit_paused:{scoped}")
            else:
                self._persisted_circuit_scopes.pop(scoped, None)
            return self._status_snapshot_locked()

    def is_entry_blocked(
        self,
        symbol: Optional[str] = None,
        strategy_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Check whether new entries are blocked for (symbol, strategy_id) under L0/L1/L2 draining or persisted circuit (P0-1 / Module 2)."""
        with self._state_lock:
            if self._draining_active:
                return (True, self._draining_reason)
            sym = str(symbol or "").strip()
            if sym and sym in self._draining_by_scope:
                return (True, self._draining_by_scope[sym])
            if sym and strategy_id:
                scoped = normalize_audit_scope(strategy_id, sym)
                if scoped in self._draining_by_scope:
                    return (True, self._draining_by_scope[scoped])
                if scoped in self._persisted_circuit_scopes:
                    return (True, self._persisted_circuit_scopes[scoped])
            if strategy_id:
                canon = normalize_audit_strategy_id(strategy_id)
                if canon in self._draining_by_scope:
                    return (True, self._draining_by_scope[canon])
                if canon in self._persisted_circuit_scopes:
                    return (True, self._persisted_circuit_scopes[canon])
            return (False, None)

    def _get_or_create_ledger(self, scope: str) -> StrategyTradeLedger:
        led = self._ledgers.get(scope)
        if led is None:
            led = StrategyTradeLedger(maxlen=self._ledger_maxlen)
            self._ledgers[scope] = led
        return led

    def _record_dedup_id(self, dq: Deque[str], s: Set[str], intent_id: str) -> bool:
        """Return True if newly added; False if already seen."""
        if intent_id in s:
            return False
        if len(dq) >= dq.maxlen:
            evicted = dq.popleft()
            s.discard(evicted)
        dq.append(intent_id)
        s.add(intent_id)
        return True

    # ------------------------------------------------------------------ #
    # P2-07B: 分策略 QUARANTINE 隔离状态机
    # ------------------------------------------------------------------ #

    def _quarantine_key(self, strategy_id: str, symbol: Optional[str] = None) -> str:
        if symbol:
            return normalize_audit_scope(strategy_id, symbol)
        raw = str(strategy_id or "").strip()
        if "::" in raw:
            sym_part, sid_part = raw.split("::", 1)
            return normalize_audit_scope(sid_part, sym_part)
        return normalize_audit_strategy_id(raw)

    def _activate_quarantine_locked(
        self,
        *,
        strategy_key: str,
        reason: str,
        rule_id: str,
        ts_ms: int,
        scale: Optional[Decimal] = None,
        metrics: Optional[Mapping[str, Any]] = None,
        thresholds: Optional[Mapping[str, Any]] = None,
        summary: Optional[str] = None,
        reason_detail: Optional[str] = None,
        category: AuditCategory = AuditCategory.STRATEGY,
    ) -> Tuple[Dict[str, Any], Optional[AuditEvent]]:
        eff_scale = (
            Decimal(str(scale))
            if scale is not None
            else Decimal(str(self.config.quarantine_scale))
        )
        if eff_scale < Decimal("0"):
            eff_scale = Decimal("0")
        elif eff_scale > Decimal("1"):
            eff_scale = Decimal("1")

        already = strategy_key in self._quarantined_strategies
        record: Dict[str, Any] = {
            "status": StrategyGovernanceStatus.QUARANTINE.value,
            "strategy_id": strategy_key,
            "scale": str(eff_scale),
            "reason": str(reason),
            "rule_id": str(rule_id),
            "quarantined_ts_ms": int(ts_ms),
            "metrics": dict(metrics or {}),
        }
        self._quarantined_strategies[strategy_key] = record

        ev: Optional[AuditEvent] = None
        if not already:
            ev = AuditEvent(
                ts_ms=int(ts_ms),
                account_id=self.account_id,
                strategy_id=strategy_key,
                level=AuditLevel.L1_WARN,
                category=category,
                rule_id=str(rule_id),
                summary=summary or f"[{strategy_key}] 触发分策略 QUARANTINE 隔离，仓位缩放降至 {eff_scale}",
                reason_detail=reason_detail or f"strategy={strategy_key}, reason={reason}, scale={eff_scale}",
                action_taken=StrategyGovernanceStatus.QUARANTINE.value,
                metrics=dict(metrics or {}),
                thresholds=dict(thresholds or {}),
                market_context=dict(self._last_market_context),
            )
            self._active_rules[f"{rule_id}:{strategy_key}"] = AuditLevel.L1_WARN
            self._last_emitted_ts_ms[f"{rule_id}:{strategy_key}"] = int(ts_ms)
            self.journal.record(ev)
        return dict(record), ev

    def quarantine_strategy(
        self,
        strategy_id: str,
        *,
        reason: str = "manual_quarantine",
        ts_ms: Optional[int] = None,
        scale: Optional[Decimal] = None,
        rule_id: str = "STRAT_QUARANTINE_MANUAL",
        symbol: Optional[str] = None,
        metrics: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """显式将指定策略标记为 ``QUARANTINE`` 并降权至试运行底仓比例。"""
        now_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        with self._state_lock:
            key = self._quarantine_key(strategy_id, symbol=symbol)
            rec, _ = self._activate_quarantine_locked(
                strategy_key=key,
                reason=reason,
                rule_id=rule_id,
                ts_ms=now_ms,
                scale=scale,
                metrics=metrics,
            )
            self._persist_state_locked(now_ms, force=True)
            return rec

    def release_strategy_quarantine(
        self,
        strategy_id: str,
        *,
        operator: str = "manual",
        note: str = "",
        ts_ms: Optional[int] = None,
        symbol: Optional[str] = None,
    ) -> bool:
        """解除指定策略的 ``QUARANTINE`` 隔离状态并恢复目标仓位缩放系数至 ``1``。"""
        now_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        with self._state_lock:
            key = self._quarantine_key(strategy_id, symbol=symbol)
            canon = normalize_audit_strategy_id(strategy_id)
            removed_keys: List[str] = []
            for cand in (key, canon, str(strategy_id or "").strip().upper()):
                if cand and cand in self._quarantined_strategies:
                    self._quarantined_strategies.pop(cand, None)
                    removed_keys.append(cand)
                if cand:
                    self._strategy_slippage_breach_streak.pop(cand, None)
            if not removed_keys:
                return False
            for rk in removed_keys:
                for active_k in list(self._active_rules.keys()):
                    if active_k.endswith(f":{rk}") and active_k.startswith("STRAT_QUARANTINE_"):
                        self._active_rules.pop(active_k, None)
            ev = AuditEvent(
                ts_ms=now_ms,
                account_id=self.account_id,
                strategy_id=key,
                level=AuditLevel.OK,
                category=AuditCategory.STRATEGY,
                rule_id="STRAT_QUARANTINE_RELEASED",
                summary=f"[{key}] 已解除分策略 QUARANTINE 隔离，恢复正常仓位缩放 1.0",
                reason_detail=f"operator={operator}, note={note or 'released'}",
                action_taken="RECOVERED",
                metrics={"released_keys": removed_keys},
                thresholds={},
                market_context=dict(self._last_market_context),
            )
            self.journal.record(ev)
            self._persist_state_locked(now_ms, force=True)
            return True

    def get_strategy_quarantine_state(
        self,
        strategy_id: str,
        *,
        symbol: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """查询指定策略的 ``QUARANTINE`` 状态记录（未隔离返回 ``None``）。"""
        with self._state_lock:
            key = self._quarantine_key(strategy_id, symbol=symbol)
            canon = normalize_audit_strategy_id(strategy_id)
            raw_upper = str(strategy_id or "").strip().upper()
            for cand in (key, canon, raw_upper):
                if cand and cand in self._quarantined_strategies:
                    return dict(self._quarantined_strategies[cand])
            return None

    def is_strategy_quarantined(
        self,
        strategy_id: str,
        *,
        symbol: Optional[str] = None,
    ) -> bool:
        return self.get_strategy_quarantine_state(strategy_id, symbol=symbol) is not None

    def get_strategy_quarantine_scale(
        self,
        strategy_id: str,
        *,
        symbol: Optional[str] = None,
    ) -> Decimal:
        """返回策略目标仓位缩放系数（纯 ``Decimal``）：未隔离返回 ``Decimal('1')``，隔离中返回底仓比例（默认 ``0.25``）。"""
        state = self.get_strategy_quarantine_state(strategy_id, symbol=symbol)
        if state is None:
            return Decimal("1")
        try:
            return Decimal(str(state.get("scale", self.config.quarantine_scale)))
        except Exception:  # noqa: BLE001
            return Decimal(str(self.config.quarantine_scale))

    def list_quarantined_strategies(self) -> Dict[str, Dict[str, Any]]:
        """返回当前所有处于 ``QUARANTINE`` 状态的策略映射副本。"""
        with self._state_lock:
            return {k: dict(v) for k, v in self._quarantined_strategies.items()}

    def _serialize_state_locked(self, ts_ms: int) -> Dict[str, Any]:
        return {
            "schema_version": 3,
            "account_id": self.account_id,
            "updated_ts_ms": int(ts_ms),
            "equity_curve": {
                "peak_equity": self._peak_equity,
                "last_equity": self._last_equity,
                "last_daily_date_utc": self._last_daily_date_utc,
                "cusum_sigma": self._cusum_sigma,
                "underwater_days": self._underwater_days,
                "active_days_count": self._active_days_count,
                "neg_funding_streak": self._neg_funding_streak,
                "hmm_regime_history": list(self._hmm_regime_history),
            },
            "protection": {
                "draining_active": self._draining_active,
                "draining_reason": self._draining_reason,
                "draining_by_scope": dict(self._draining_by_scope),
                "quarantined_strategies": {k: dict(v) for k, v in self._quarantined_strategies.items()},
                "strategy_slippage_breach_streak": dict(self._strategy_slippage_breach_streak),
                "strategy_quarantine_trades": {
                    k: [str(x) for x in dq] for k, dq in self._strategy_quarantine_trades.items()
                },
                "active_rules": {k: v.value for k, v in self._active_rules.items()},
                "last_emitted_ts_ms": dict(self._last_emitted_ts_ms),
            },
            "trade_ledgers": {k: v.to_dict() for k, v in self._ledgers.items()},
            "execution": {
                "slippage_bps": [float(x) for x in self._slippage_bps],
                "chase_outcomes": [bool(x) for x in self._chase_outcomes],
                "audited_intent_ids": list(self._audited_intent_ids),
                "audited_entry_intent_ids": list(self._audited_entry_intent_ids),
                "audited_exit_fill_keys": list(self._audited_exit_fill_keys),
            },
            "liveness_and_margin": {
                "last_feed_ts_ms": self._last_feed_ts_ms,
                "last_bar_ts_by_strategy": dict(self._last_bar_ts_by_strategy),
                "active_drought_days_by_strategy": dict(self._active_drought_days_by_strategy),
                "last_drought_tick_ts_by_strategy": dict(self._last_drought_tick_ts_by_strategy),
                "consecutive_margin_missing": self._consecutive_margin_missing,
                "last_margin_ratio_pct": self._last_margin_ratio_pct,
                "last_min_liq_distance_pct": self._last_min_liq_distance_pct,
            },
            "last_market_context": dict(self._last_market_context),
        }

    def _persist_state_locked(self, ts_ms: int, *, force: bool = False) -> None:
        throttle_ms = int(max(0.0, float(self.config.state_persist_throttle_sec)) * 1000.0)
        if not force and self._last_persist_ts_ms > 0 and (ts_ms - self._last_persist_ts_ms) < throttle_ms:
            return
        state_dict = self._serialize_state_locked(ts_ms)
        self.journal.save_state(
            self.account_id,
            updated_ts_ms=ts_ms,
            draining_active=self._draining_active,
            draining_reason=self._draining_reason,
            peak_equity=self._peak_equity,
            last_equity=self._last_equity,
            cusum_sigma=self._cusum_sigma,
            underwater_days=self._underwater_days,
            state_dict=state_dict,
            schema_version=3,
        )
        self._last_persist_ts_ms = int(ts_ms)

    def load_state(self) -> bool:
        """Restore persisted running state from ``self_audit_state`` (fail-closed on L2)."""
        with self._state_lock:
            row = self.journal.load_state(self.account_id)
            if row is None:
                return False

            top_draining = bool(row.get("draining_active", False))
            top_reason = row.get("draining_reason")
            self._peak_equity = max(0.0, float(row.get("peak_equity") or 0.0))
            last_eq_raw = row.get("last_equity")
            self._last_equity = float(last_eq_raw) if last_eq_raw is not None else None
            self._cusum_sigma = max(0.0, float(row.get("cusum_sigma") or 0.0))
            self._underwater_days = max(0, int(row.get("underwater_days") or 0))
            self._draining_active = top_draining
            self._draining_reason = str(top_reason) if top_reason else None

            st = row.get("state")
            if isinstance(st, dict):
                try:
                    ec = st.get("equity_curve") or {}
                    if isinstance(ec, dict):
                        if ec.get("peak_equity") is not None:
                            self._peak_equity = max(0.0, float(ec["peak_equity"]))
                        if ec.get("last_equity") is not None:
                            self._last_equity = float(ec["last_equity"])
                        if ec.get("last_daily_date_utc") is not None:
                            self._last_daily_date_utc = str(ec["last_daily_date_utc"])
                        if ec.get("cusum_sigma") is not None:
                            self._cusum_sigma = max(0.0, float(ec["cusum_sigma"]))
                        if ec.get("underwater_days") is not None:
                            self._underwater_days = max(0, int(ec["underwater_days"]))
                        if ec.get("active_days_count") is not None:
                            self._active_days_count = max(0, int(ec["active_days_count"]))
                        if ec.get("neg_funding_streak") is not None:
                            self._neg_funding_streak = max(0, int(ec["neg_funding_streak"]))
                        raw_hist = ec.get("hmm_regime_history")
                        if isinstance(raw_hist, list):
                            cleaned_hist: List[List[str]] = []
                            for pair in raw_hist[-self.config.hmm_history_max_days :]:
                                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                                    cleaned_hist.append([str(pair[0]), str(pair[1])])
                            self._hmm_regime_history = cleaned_hist

                    prot = st.get("protection") or {}
                    if isinstance(prot, dict):
                        json_draining = bool(prot.get("draining_active", False))
                        # Fail-closed: if top-level column OR state_json indicates L2, keep L2 active
                        self._draining_active = bool(top_draining or json_draining)
                        if prot.get("draining_reason") and not self._draining_reason:
                            self._draining_reason = str(prot["draining_reason"])
                        raw_rules = prot.get("active_rules") or {}
                        if isinstance(raw_rules, dict):
                            restored_rules: Dict[str, AuditLevel] = {}
                            for rk, rv in raw_rules.items():
                                try:
                                    restored_rules[str(rk)] = AuditLevel(str(rv))
                                except ValueError:
                                    continue
                            self._active_rules = restored_rules
                        raw_emitted = prot.get("last_emitted_ts_ms") or {}
                        if isinstance(raw_emitted, dict):
                            self._last_emitted_ts_ms = {
                                str(k): int(v) for k, v in raw_emitted.items() if v is not None
                            }
                        raw_scoped = prot.get("draining_by_scope") or {}
                        if isinstance(raw_scoped, dict):
                            self._draining_by_scope = {
                                str(k): str(v) for k, v in raw_scoped.items() if v is not None
                            }
                        raw_q = prot.get("quarantined_strategies")
                        if isinstance(raw_q, dict):
                            self._quarantined_strategies = {
                                str(k): dict(v)
                                for k, v in raw_q.items()
                                if str(k).strip() and isinstance(v, Mapping)
                            }
                        raw_q_streak = prot.get("strategy_slippage_breach_streak")
                        if isinstance(raw_q_streak, dict):
                            self._strategy_slippage_breach_streak = {
                                str(k): max(0, int(v))
                                for k, v in raw_q_streak.items()
                                if str(k).strip() and v is not None
                            }
                        raw_q_trades = prot.get("strategy_quarantine_trades")
                        if isinstance(raw_q_trades, dict):
                            q_win = max(int(self.config.quarantine_rolling_trade_window), 30)
                            self._strategy_quarantine_trades = {}
                            for k, vals in raw_q_trades.items():
                                if str(k).strip() and isinstance(vals, list):
                                    self._strategy_quarantine_trades[str(k)] = deque(
                                        [Decimal(str(x)) for x in vals[-q_win:]],
                                        maxlen=q_win,
                                    )

                    ledgers_raw = st.get("trade_ledgers") or {}
                    if isinstance(ledgers_raw, dict):
                        restored_ledgers: Dict[str, StrategyTradeLedger] = {}
                        for lk, lv in ledgers_raw.items():
                            if isinstance(lv, dict):
                                restored_ledgers[str(lk)] = StrategyTradeLedger.from_dict(
                                    lv, maxlen=self._ledger_maxlen
                                )
                        if "PORTFOLIO" not in restored_ledgers:
                            restored_ledgers["PORTFOLIO"] = StrategyTradeLedger(maxlen=self._ledger_maxlen)
                        self._ledgers = restored_ledgers

                    exe = st.get("execution") or {}
                    if isinstance(exe, dict):
                        self._slippage_bps = deque(
                            [float(x) for x in (exe.get("slippage_bps") or [])][-self._slippage_bps.maxlen :],
                            maxlen=self._slippage_bps.maxlen,
                        )
                        self._chase_outcomes = deque(
                            [bool(x) for x in (exe.get("chase_outcomes") or [])][-self._chase_outcomes.maxlen :],
                            maxlen=self._chase_outcomes.maxlen,
                        )
                        closed_ids = [str(x) for x in (exe.get("audited_intent_ids") or [])][-self._MAX_DEDUP_IDS :]
                        self._audited_intent_ids = deque(closed_ids, maxlen=self._MAX_DEDUP_IDS)
                        self._audited_intent_ids_set = set(closed_ids)
                        entry_ids = [
                            str(x) for x in (exe.get("audited_entry_intent_ids") or [])
                        ][-self._MAX_DEDUP_IDS :]
                        self._audited_entry_intent_ids = deque(entry_ids, maxlen=self._MAX_DEDUP_IDS)
                        self._audited_entry_intent_ids_set = set(entry_ids)
                        exit_keys = [
                            str(x) for x in (exe.get("audited_exit_fill_keys") or [])
                        ][-self._MAX_DEDUP_IDS :]
                        self._audited_exit_fill_keys = deque(exit_keys, maxlen=self._MAX_DEDUP_IDS)
                        self._audited_exit_fill_keys_set = set(exit_keys)

                    lm = st.get("liveness_and_margin") or {}
                    if isinstance(lm, dict):
                        self._last_feed_ts_ms = (
                            int(lm["last_feed_ts_ms"]) if lm.get("last_feed_ts_ms") is not None else None
                        )
                        if isinstance(lm.get("last_bar_ts_by_strategy"), dict):
                            self._last_bar_ts_by_strategy = {
                                str(k): int(v) for k, v in lm["last_bar_ts_by_strategy"].items() if v is not None
                            }
                        if isinstance(lm.get("active_drought_days_by_strategy"), dict):
                            self._active_drought_days_by_strategy = {
                                str(k): max(0.0, float(v))
                                for k, v in lm["active_drought_days_by_strategy"].items()
                                if v is not None
                            }
                            self._active_drought_days_by_strategy.setdefault("PORTFOLIO", 0.0)
                        if isinstance(lm.get("last_drought_tick_ts_by_strategy"), dict):
                            self._last_drought_tick_ts_by_strategy = {
                                str(k): int(v)
                                for k, v in lm["last_drought_tick_ts_by_strategy"].items()
                                if v is not None
                            }
                        self._consecutive_margin_missing = max(0, int(lm.get("consecutive_margin_missing") or 0))
                        self._last_margin_ratio_pct = (
                            float(lm["last_margin_ratio_pct"])
                            if lm.get("last_margin_ratio_pct") is not None
                            else None
                        )
                        self._last_min_liq_distance_pct = (
                            float(lm["last_min_liq_distance_pct"])
                            if lm.get("last_min_liq_distance_pct") is not None
                            else None
                        )

                    mctx = st.get("last_market_context")
                    if isinstance(mctx, dict):
                        self._last_market_context = dict(mctx)
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "SelfAuditMonitor[%s] partial state restore error (fail-closed preserved): %s",
                        self.account_id,
                        exc,
                    )

            # Fail-closed guarantee from top-level column
            if top_draining:
                self._draining_active = True
                if not self._draining_reason:
                    self._draining_reason = str(top_reason or "audit_l2_protect_restored")

            return True

    def close(self) -> None:
        """Release the underlying journal's SQLite handle.

        ``SelfAuditJournal`` keeps a persistent connection for WAL throughput. On
        Windows that handle keeps the DB file locked, so callers that own a
        throwaway journal (tests, one-off replays) must close it before deleting
        the containing directory.
        """
        try:
            self.journal.close()
        except Exception:  # noqa: BLE001 - closing must never raise
            pass

    def __enter__(self) -> "SelfAuditMonitor":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def acknowledge_and_reset_protection(
        self,
        *,
        ts_ms: Optional[int] = None,
        operator_note: str = "manual_ack",
        scope: Optional[str] = None,
    ) -> AuditEvent:
        """Explicit human acknowledgment after post-mortem review to clear L2 protection (account or scoped)."""
        with self._state_lock:
            now = int(ts_ms if ts_ms is not None else time.time() * 1000)
            target_scope = str(scope or "").strip()
            if target_scope:
                removed: Dict[str, str] = {}
                for k in list(self._draining_by_scope.keys()):
                    if k == target_scope or k.startswith(f"{target_scope}::"):
                        removed[k] = self._draining_by_scope.pop(k)
                for lk, ledger in self._ledgers.items():
                    if lk == target_scope or lk.startswith(f"{target_scope}::"):
                        ledger.consec_losses = 0
                for rk in list(self._active_rules.keys()):
                    if rk.startswith(f"{target_scope}:"):
                        self._active_rules.pop(rk, None)
                prev_reason = "; ".join(f"{k}={v}" for k, v in removed.items()) or "none"
                ev = AuditEvent(
                    ts_ms=now,
                    account_id=self.account_id,
                    strategy_id=target_scope,
                    level=AuditLevel.OK,
                    category=AuditCategory.INTEGRITY,
                    rule_id="MANUAL_ACK_RESUME",
                    summary=f"人工复盘确认，解除局部 L2 保护 ({target_scope})",
                    reason_detail=f"scope={target_scope}; prev_reason={prev_reason}; operator_note={operator_note}",
                    action_taken="RECOVERED",
                    metrics={"cleared_scopes": sorted(removed.keys())},
                    thresholds={},
                    market_context=dict(self._last_market_context),
                )
                self.journal.record(ev)
                self._persist_state_locked(now, force=True)
                return ev

            prev_reason = self._draining_reason or "none"
            self._draining_active = False
            self._draining_reason = None
            self._draining_by_scope.clear()
            self._cusum_sigma = 0.0
            for ledger in self._ledgers.values():
                ledger.consec_losses = 0
            self._active_rules.clear()
            ev = AuditEvent(
                ts_ms=now,
                account_id=self.account_id,
                strategy_id="PORTFOLIO",
                level=AuditLevel.OK,
                category=AuditCategory.INTEGRITY,
                rule_id="MANUAL_ACK_RESUME",
                summary="人工复盘确认，解除 L2 自我保护",
                reason_detail=f"prev_reason={prev_reason}; operator_note={operator_note}",
                action_taken="RECOVERED",
                metrics={"cusum_sigma_reset": 0.0},
                thresholds={},
                market_context=dict(self._last_market_context),
            )
            self.journal.record(ev)
            self._persist_state_locked(now, force=True)
            return ev

    def _maybe_emit(
        self,
        *,
        ts_ms: int,
        strategy_id: str,
        level: AuditLevel,
        category: AuditCategory,
        rule_id: str,
        summary: str,
        reason_detail: str,
        metrics: Dict[str, Any],
        thresholds: Dict[str, Any],
        market_context: Dict[str, Any],
        cooldown_sec: Optional[float] = None,
        draining_scope: Optional[str] = None,
    ) -> Optional[AuditEvent]:
        key = f"{strategy_id}:{rule_id}"
        prev_level = self._active_rules.get(key, AuditLevel.OK)
        last_ts = self._last_emitted_ts_ms.get(key, -10**18)
        eff_cd = (
            cooldown_sec
            if cooldown_sec is not None
            else (self.config.protect_cooldown_sec if level == AuditLevel.L2_PROTECT else self.config.warn_cooldown_sec)
        )
        cooldown_ms = int(eff_cd * 1000.0)
        escalated = (level == AuditLevel.L2_PROTECT and prev_level != AuditLevel.L2_PROTECT) or (
            level == AuditLevel.L1_WARN and prev_level == AuditLevel.OK
        )
        if not escalated and (ts_ms - last_ts) < cooldown_ms:
            return None

        self._active_rules[key] = level
        self._last_emitted_ts_ms[key] = ts_ms
        action = "ENTER_DRAINING" if level == AuditLevel.L2_PROTECT else "ALERT_ONLY"
        if level == AuditLevel.L2_PROTECT:
            if draining_scope and draining_scope != "PORTFOLIO":
                self._draining_by_scope[str(draining_scope)] = f"{rule_id}: {summary}"
                action = f"ENTER_SCOPED_DRAINING:{draining_scope}"
            else:
                self._draining_active = True
                self._draining_reason = f"{rule_id}: {summary}"

        ev = AuditEvent(
            ts_ms=ts_ms,
            account_id=self.account_id,
            strategy_id=strategy_id,
            level=level,
            category=category,
            rule_id=rule_id,
            summary=summary,
            reason_detail=reason_detail,
            action_taken=action,
            metrics=metrics,
            thresholds=thresholds,
            market_context=market_context,
        )
        self.journal.record(ev)
        return ev

    def _clear_rule_if_active(self, rule_id: str, strategy_id: str = "PORTFOLIO") -> None:
        key = f"{strategy_id}:{rule_id}"
        self._active_rules.pop(key, None)

    def _update_hmm_history_and_switches(
        self,
        *,
        utc_date: str,
        hmm_regime: Optional[str],
        hmm_switches_14d: Optional[int],
        hmm_switches_30d: Optional[int],
    ) -> Tuple[Optional[int], Optional[int]]:
        """Blocker-4: Self-maintained 35-day HMM regime history for 14d/30d switch counts."""
        if hmm_regime:
            reg = str(hmm_regime).strip().upper()
            if self._hmm_regime_history and self._hmm_regime_history[-1][0] == utc_date:
                self._hmm_regime_history[-1][1] = reg
            else:
                self._hmm_regime_history.append([utc_date, reg])
            if len(self._hmm_regime_history) > self.config.hmm_history_max_days:
                self._hmm_regime_history = self._hmm_regime_history[-self.config.hmm_history_max_days :]

        def _count_switches(window_days: int) -> int:
            seq = self._hmm_regime_history[-window_days:]
            if len(seq) < 2:
                return 0
            return sum(1 for i in range(1, len(seq)) if seq[i][1] != seq[i - 1][1])

        sw14 = hmm_switches_14d
        sw30 = hmm_switches_30d
        if hmm_regime:
            if sw14 is None:
                sw14 = _count_switches(14)
            if sw30 is None:
                sw30 = _count_switches(30)
        return sw14, sw30

    # -- Incremental Ingestion Hooks --------------------------------------- #

    def record_daily_snapshot(
        self,
        *,
        ts_ms: int,
        equity: float,
        has_active_exposure: Optional[bool] = None,
        market_daily_ret_pct: Optional[float] = None,
        rv20_ann_pct: Optional[float] = None,
        hmm_regime: Optional[str] = None,
        hmm_switches_14d: Optional[int] = None,
        hmm_switches_30d: Optional[int] = None,
        funding_rate_8h_bp: Optional[float] = None,
        symbol: Optional[str] = None,
        market_by_symbol: Optional[Mapping[str, Any]] = None,
    ) -> AuditEvaluationResult:
        """Evaluate daily equity curve (active-day log CUSUM / DD / underwater) & market regime drift."""
        with self._state_lock:
            cfg = self.config
            emitted: List[AuditEvent] = []

            # Major-4: Equity validity guardrail (reject <= 0 / NaN / inf before mutating state)
            try:
                eq_val = float(equity)
            except (TypeError, ValueError):
                eq_val = float("nan")
            if not math.isfinite(eq_val) or eq_val <= 0.0:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L1_WARN,
                    category=AuditCategory.INTEGRITY,
                    rule_id="INTEGRITY_EQUITY_INVALID",
                    summary=f"收到无效净值读数 ({equity})，已拦截防误触回撤熔断",
                    reason_detail="equity <= 0 或非有限数，跳过本次净值/回撤/CUSUM 更新",
                    metrics={"raw_equity": str(equity)},
                    thresholds={"min_valid_equity": "> 0"},
                    market_context=dict(self._last_market_context),
                )
                if ev:
                    emitted.append(ev)
                    self._persist_state_locked(ts_ms, force=True)
                return self._build_result_locked(emitted)

            utc_date = _utc_date_str(ts_ms)
            self._last_daily_date_utc = utc_date
            sw14, sw30 = self._update_hmm_history_and_switches(
                utc_date=utc_date,
                hmm_regime=hmm_regime,
                hmm_switches_14d=hmm_switches_14d,
                hmm_switches_30d=hmm_switches_30d,
            )

            mctx = {
                "hmm_regime": hmm_regime,
                "market_daily_ret_pct": round(market_daily_ret_pct, 3) if market_daily_ret_pct is not None else None,
                "rv20_ann_pct": round(rv20_ann_pct, 2) if rv20_ann_pct is not None else None,
                "hmm_switches_14d": sw14,
                "hmm_switches_30d": sw30,
                "funding_rate_8h_bp": round(funding_rate_8h_bp, 3) if funding_rate_8h_bp is not None else None,
            }
            self._last_market_context = mctx

            # 1. Equity, Drawdown & Underwater Duration
            if eq_val >= self._peak_equity:
                self._peak_equity = eq_val
                self._underwater_days = 0
            else:
                self._underwater_days += 1

            dd_pct = ((self._peak_equity - eq_val) / self._peak_equity * 100.0) if self._peak_equity > 1e-9 else 0.0

            # 2. P1-1: Active-day Log-Return Standardized Downward CUSUM
            daily_eq_ret = 0.0
            if self._last_equity is not None and self._last_equity > 1e-9:
                daily_eq_ret = eq_val / self._last_equity - 1.0
                is_active_day = (abs(daily_eq_ret) > 1e-7) or bool(has_active_exposure)
                if is_active_day:
                    self._active_days_count += 1
                    log_ret = math.log(eq_val / self._last_equity)
                    z = log_ret / max(cfg.baseline_daily_std, 1e-6)
                    self._cusum_sigma = max(0.0, self._cusum_sigma - z - cfg.cusum_allowance_sigma)
                # Idle flat day: strictly freeze self._cusum_sigma
            self._last_equity = eq_val

            # v4.0 P0-1: Multi-symbol per-symbol market structure audit (L1 symbol-scoped draining)
            if market_by_symbol:
                daily_eq_ret_pct_ms = daily_eq_ret * 100.0
                for sym_k, sample in market_by_symbol.items():
                    scfg = self._config_for_symbol(sym_k)
                    s_ret = (
                        sample.get("market_daily_ret_pct")
                        if isinstance(sample, Mapping)
                        else getattr(sample, "market_daily_ret_pct", None)
                    )
                    s_rv20 = (
                        sample.get("rv20_ann_pct")
                        if isinstance(sample, Mapping)
                        else getattr(sample, "rv20_ann_pct", None)
                    )
                    if s_ret is not None:
                        abs_s_ret = abs(float(s_ret))
                        dmg = (
                            daily_eq_ret_pct_ms <= scfg.shock_protect_adverse_eq_ret_pct
                            or dd_pct >= scfg.shock_protect_dd_pct
                        )
                        if abs_s_ret >= scfg.daily_shock_protect_pct and dmg:
                            ev = self._maybe_emit(
                                ts_ms=ts_ms,
                                strategy_id=sym_k,
                                level=AuditLevel.L2_PROTECT,
                                category=AuditCategory.MARKET,
                                rule_id="MKT_EXTREME_DAILY_SHOCK",
                                summary=f"[{sym_k}] 单日极端波动 {s_ret:+.2f}% 叠加组合受损，触发标的级保护",
                                reason_detail=f"symbol={sym_k}, |ret|={abs_s_ret:.2f}% >= {scfg.daily_shock_protect_pct:.1f}%",
                                metrics={"symbol": sym_k, "market_daily_ret_pct": round(float(s_ret), 3), "dd_pct": round(dd_pct, 2)},
                                thresholds={"protect_pct": scfg.daily_shock_protect_pct},
                                market_context=dict(mctx),
                                draining_scope=sym_k,
                            )
                            if ev:
                                emitted.append(ev)
                        elif abs_s_ret >= scfg.daily_shock_warn_pct:
                            ev = self._maybe_emit(
                                ts_ms=ts_ms,
                                strategy_id=sym_k,
                                level=AuditLevel.L1_WARN,
                                category=AuditCategory.MARKET,
                                rule_id="MKT_DAILY_SHOCK_WARN",
                                summary=f"[{sym_k}] 单日大幅波动 {s_ret:+.2f}%",
                                reason_detail=f"symbol={sym_k}, |ret|={abs_s_ret:.2f}% >= {scfg.daily_shock_warn_pct:.1f}%",
                                metrics={"symbol": sym_k, "market_daily_ret_pct": round(float(s_ret), 3)},
                                thresholds={"warn_pct": scfg.daily_shock_warn_pct},
                                market_context=dict(mctx),
                            )
                            if ev:
                                emitted.append(ev)
                    if s_rv20 is not None and float(s_rv20) >= scfg.rv20_extreme_protect_pct:
                        ev = self._maybe_emit(
                            ts_ms=ts_ms,
                            strategy_id=sym_k,
                            level=AuditLevel.L2_PROTECT,
                            category=AuditCategory.MARKET,
                            rule_id="MKT_RV20_EXTREME_PROTECT",
                            summary=f"[{sym_k}] RV20 极端飙升 {float(s_rv20):.1f}%，触发标的级保护",
                            reason_detail=f"symbol={sym_k}, rv20={float(s_rv20):.1f}% >= {scfg.rv20_extreme_protect_pct:.1f}%",
                            metrics={"symbol": sym_k, "rv20_ann_pct": round(float(s_rv20), 2)},
                            thresholds={"extreme_protect_pct": scfg.rv20_extreme_protect_pct},
                            market_context=dict(mctx),
                            draining_scope=sym_k,
                        )
                        if ev:
                            emitted.append(ev)

            # Rule M1: Market Single-Day Extreme Shock (L2 requires portfolio damage co-confirmation)
            if market_daily_ret_pct is not None:
                abs_ret = abs(float(market_daily_ret_pct))
                daily_eq_ret_pct = daily_eq_ret * 100.0
                portfolio_damaged = (
                    daily_eq_ret_pct <= cfg.shock_protect_adverse_eq_ret_pct
                    or dd_pct >= cfg.shock_protect_dd_pct
                )
                if abs_ret >= cfg.daily_shock_protect_pct and portfolio_damaged:
                    ev = self._maybe_emit(
                        ts_ms=ts_ms,
                        strategy_id="PORTFOLIO",
                        level=AuditLevel.L2_PROTECT,
                        category=AuditCategory.MARKET,
                        rule_id="MKT_EXTREME_DAILY_SHOCK",
                        summary=f"极端单日冲击 {market_daily_ret_pct:+.2f}% 且净值受损 ({daily_eq_ret_pct:+.2f}%/DD {dd_pct:.1f}%)，触发 L2 保护",
                        reason_detail=(
                            f"|mkt_ret|={abs_ret:.2f}% >= {cfg.daily_shock_protect_pct:.1f}% 且 "
                            f"组合单日受损 {daily_eq_ret_pct:+.2f}% / 回撤 {dd_pct:.2f}%"
                        ),
                        metrics={
                            "market_daily_ret_pct": round(market_daily_ret_pct, 2),
                            "daily_eq_ret_pct": round(daily_eq_ret_pct, 2),
                            "dd_pct": round(dd_pct, 2),
                        },
                        thresholds={
                            "protect_pct": cfg.daily_shock_protect_pct,
                            "adverse_eq_ret_pct": cfg.shock_protect_adverse_eq_ret_pct,
                        },
                        market_context=mctx,
                    )
                    if ev:
                        emitted.append(ev)
                elif abs_ret >= cfg.daily_shock_warn_pct:
                    ev = self._maybe_emit(
                        ts_ms=ts_ms,
                        strategy_id="PORTFOLIO",
                        level=AuditLevel.L1_WARN,
                        category=AuditCategory.MARKET,
                        rule_id="MKT_HIGH_DAILY_SHOCK",
                        summary=f"单日标的波动达 {market_daily_ret_pct:+.2f}%（P99 尾部预警）",
                        reason_detail=f"|daily_ret|={abs_ret:.2f}% >= {cfg.daily_shock_warn_pct:.1f}%",
                        metrics={"market_daily_ret_pct": round(market_daily_ret_pct, 2)},
                        thresholds={"warn_pct": cfg.daily_shock_warn_pct},
                        market_context=mctx,
                    )
                    if ev:
                        emitted.append(ev)

            # Rule M2: RV20 Volatility Regime Extremes
            if rv20_ann_pct is not None:
                if rv20_ann_pct >= cfg.rv20_high_warn_pct or rv20_ann_pct <= cfg.rv20_low_warn_pct:
                    ev = self._maybe_emit(
                        ts_ms=ts_ms,
                        strategy_id="PORTFOLIO",
                        level=AuditLevel.L1_WARN,
                        category=AuditCategory.MARKET,
                        rule_id="MKT_RV20_EXTREME",
                        summary=f"20日年化波动率偏离常态区间 ({rv20_ann_pct:.1f}%)",
                        reason_detail=f"RV20={rv20_ann_pct:.1f}% 超出 [{cfg.rv20_low_warn_pct:.0f}%, {cfg.rv20_high_warn_pct:.0f}%]",
                        metrics={"rv20_ann_pct": round(rv20_ann_pct, 2)},
                        thresholds={"low": cfg.rv20_low_warn_pct, "high": cfg.rv20_high_warn_pct},
                        market_context=mctx,
                        cooldown_sec=cfg.persistent_daily_warn_cooldown_sec,
                    )
                    if ev:
                        emitted.append(ev)
                else:
                    self._clear_rule_if_active("MKT_RV20_EXTREME")

            # Rule M3: HMM Regime Thrashing
            if (sw14 is not None and sw14 >= cfg.hmm_switches_14d_warn) or (
                sw30 is not None and sw30 >= cfg.hmm_switches_30d_warn
            ):
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L1_WARN,
                    category=AuditCategory.MARKET,
                    rule_id="MKT_HMM_THRASHING",
                    summary="HMM 体制路由切换频次突破 6 年历史极值",
                    reason_detail=f"14日切换={sw14}(阈{cfg.hmm_switches_14d_warn}), 30日切换={sw30}(阈{cfg.hmm_switches_30d_warn})",
                    metrics={"switches_14d": sw14, "switches_30d": sw30},
                    thresholds={"warn_14d": cfg.hmm_switches_14d_warn, "warn_30d": cfg.hmm_switches_30d_warn},
                    market_context=mctx,
                )
                if ev:
                    emitted.append(ev)
            else:
                self._clear_rule_if_active("MKT_HMM_THRASHING")

            # Rule M4: Negative Funding Streak (L1 WARN only)
            if funding_rate_8h_bp is not None:
                if funding_rate_8h_bp <= cfg.neg_funding_rate_bp:
                    self._neg_funding_streak += 1
                else:
                    self._neg_funding_streak = 0
                if self._neg_funding_streak >= cfg.neg_funding_streak_warn:
                    ev = self._maybe_emit(
                        ts_ms=ts_ms,
                        strategy_id="PORTFOLIO",
                        level=AuditLevel.L1_WARN,
                        category=AuditCategory.MARKET,
                        rule_id="MKT_NEG_FUNDING_STREAK",
                        summary=f"连续 {self._neg_funding_streak} 期极端负资金费率 ({funding_rate_8h_bp:.2f}bp)",
                        reason_detail=f"连续 {self._neg_funding_streak} 期 <= {cfg.neg_funding_rate_bp:.2f}bp/8h",
                        metrics={"streak": self._neg_funding_streak, "funding_bp": round(funding_rate_8h_bp, 3)},
                        thresholds={"streak_warn": cfg.neg_funding_streak_warn, "rate_bp": cfg.neg_funding_rate_bp},
                        market_context=mctx,
                    )
                    if ev:
                        emitted.append(ev)

            # Rule S1: Active-day Log-Return Downward CUSUM Drift
            if self._cusum_sigma >= cfg.cusum_protect_sigma:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L2_PROTECT,
                    category=AuditCategory.STRATEGY,
                    rule_id="STRAT_CUSUM_ALPHA_DECAY",
                    summary=f"策略活跃日对数 CUSUM 负向漂移达 {self._cusum_sigma:.2f}σ，触发 L2 自我保护",
                    reason_detail=(
                        f"CUSUM={self._cusum_sigma:.2f}σ >= 保护红线 {cfg.cusum_protect_sigma:.2f}σ"
                        f"（6年健康上限 5.64σ），当前回撤 {dd_pct:.2f}%"
                    ),
                    metrics={"cusum_sigma": round(self._cusum_sigma, 3), "dd_pct": round(dd_pct, 2), "equity": round(eq_val, 2)},
                    thresholds={"protect_sigma": cfg.cusum_protect_sigma, "healthy_6y_max": 5.643},
                    market_context=mctx,
                )
                if ev:
                    emitted.append(ev)
            elif self._cusum_sigma >= cfg.cusum_warn_sigma:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L1_WARN,
                    category=AuditCategory.STRATEGY,
                    rule_id="STRAT_CUSUM_DRIFT_WARN",
                    summary=f"策略活跃日对数 CUSUM 负偏离预警 ({self._cusum_sigma:.2f}σ)",
                    reason_detail=f"CUSUM={self._cusum_sigma:.2f}σ >= 预警线 {cfg.cusum_warn_sigma:.2f}σ（未达 L2 保护线）",
                    metrics={"cusum_sigma": round(self._cusum_sigma, 3), "dd_pct": round(dd_pct, 2)},
                    thresholds={"warn_sigma": cfg.cusum_warn_sigma, "protect_sigma": cfg.cusum_protect_sigma},
                    market_context=mctx,
                    cooldown_sec=cfg.persistent_daily_warn_cooldown_sec,
                )
                if ev:
                    emitted.append(ev)
            elif self._cusum_sigma <= cfg.cusum_recovery_sigma:
                self._clear_rule_if_active("STRAT_CUSUM_DRIFT_WARN")

            # Rule S2: Hard Drawdown Backstop (P1-4: 25% L1 / 20% exit / 46% L2)
            if dd_pct >= cfg.dd_protect_pct:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L2_PROTECT,
                    category=AuditCategory.STRATEGY,
                    rule_id="STRAT_DD_HARD_PROTECT",
                    summary=f"组合回撤达 {dd_pct:.2f}%，突破硬回撤保护线 ({cfg.dd_protect_pct:.1f}%)",
                    reason_detail=f"drawdown={dd_pct:.2f}% >= {cfg.dd_protect_pct:.1f}%",
                    metrics={"dd_pct": round(dd_pct, 2), "peak_equity": round(self._peak_equity, 2), "equity": round(eq_val, 2)},
                    thresholds={"protect_dd_pct": cfg.dd_protect_pct},
                    market_context=mctx,
                )
                if ev:
                    emitted.append(ev)
            elif dd_pct >= cfg.dd_warn_pct:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L1_WARN,
                    category=AuditCategory.STRATEGY,
                    rule_id="STRAT_DD_WARN",
                    summary=f"组合回撤达 {dd_pct:.2f}%（进入 25% 观察警戒区）",
                    reason_detail=f"drawdown={dd_pct:.2f}% >= {cfg.dd_warn_pct:.1f}%（方案 A 6 年历史最大回撤 24.67%）",
                    metrics={"dd_pct": round(dd_pct, 2), "underwater_days": self._underwater_days},
                    thresholds={"warn_dd_pct": cfg.dd_warn_pct},
                    market_context=mctx,
                )
                if ev:
                    emitted.append(ev)
            elif dd_pct <= cfg.dd_recovery_pct:
                self._clear_rule_if_active("STRAT_DD_WARN")

            # Rule S3: Underwater Duration (L1 WARN only)
            if self._underwater_days >= cfg.max_underwater_days_warn:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L1_WARN,
                    category=AuditCategory.STRATEGY,
                    rule_id="STRAT_UNDERWATER_DURATION",
                    summary=f"净值连续 {self._underwater_days} 个交易日未创新高",
                    reason_detail=f"underwater_days={self._underwater_days} >= {cfg.max_underwater_days_warn}（纯预警供复盘）",
                    metrics={"underwater_days": self._underwater_days, "dd_pct": round(dd_pct, 2)},
                    thresholds={"warn_days": cfg.max_underwater_days_warn},
                    market_context=mctx,
                    cooldown_sec=cfg.persistent_daily_warn_cooldown_sec,
                )
                if ev:
                    emitted.append(ev)

            self._persist_state_locked(ts_ms, force=True)
            return self._build_result_locked(emitted, dd_pct=dd_pct)

    def record_intraday_equity_snapshot(
        self,
        *,
        ts_ms: int,
        equity: float,
        market_context: Optional[Mapping[str, Any]] = None,
    ) -> AuditEvaluationResult:
        """P0-01 红线 #4: 分钟级日内净值回撤采样，实时更新 peak_equity 并触发 dd_protect_pct L2。"""
        with self._state_lock:
            cfg = self.config
            emitted: List[AuditEvent] = []
            try:
                eq_val = float(equity)
            except (TypeError, ValueError):
                return self._build_result_locked(emitted)
            if not math.isfinite(eq_val) or eq_val <= 0.0:
                return self._build_result_locked(emitted)
            mctx = dict(market_context) if market_context else dict(self._last_market_context)
            if self._peak_equity <= 0.0:
                self._peak_equity = eq_val
            elif eq_val > self._peak_equity:
                self._peak_equity = eq_val
            dd_pct = (
                max(0.0, (1.0 - eq_val / self._peak_equity) * 100.0)
                if self._peak_equity > 0.0
                else 0.0
            )
            if dd_pct >= cfg.dd_protect_pct:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L2_PROTECT,
                    category=AuditCategory.STRATEGY,
                    rule_id="STRAT_DD_HARD_PROTECT",
                    summary=f"日内净值回撤达 {dd_pct:.2f}%，突破硬回撤保护线 ({cfg.dd_protect_pct:.1f}%)",
                    reason_detail=f"intraday_drawdown={dd_pct:.2f}% >= {cfg.dd_protect_pct:.1f}%",
                    metrics={"dd_pct": round(dd_pct, 2), "peak_equity": round(self._peak_equity, 2), "equity": round(eq_val, 2)},
                    thresholds={"protect_dd_pct": cfg.dd_protect_pct},
                    market_context=mctx,
                )
                if ev:
                    emitted.append(ev)
            elif dd_pct >= cfg.dd_warn_pct:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L1_WARN,
                    category=AuditCategory.STRATEGY,
                    rule_id="STRAT_DD_WARN",
                    summary=f"日内净值回撤达 {dd_pct:.2f}%（进入警戒区）",
                    reason_detail=f"intraday_drawdown={dd_pct:.2f}% >= {cfg.dd_warn_pct:.1f}%",
                    metrics={"dd_pct": round(dd_pct, 2), "peak_equity": round(self._peak_equity, 2), "equity": round(eq_val, 2)},
                    thresholds={"warn_dd_pct": cfg.dd_warn_pct},
                    market_context=mctx,
                )
                if ev:
                    emitted.append(ev)
            elif dd_pct <= cfg.dd_recovery_pct:
                self._clear_rule_if_active("STRAT_DD_WARN")
            self._persist_state_locked(ts_ms, force=bool(emitted))
            return self._build_result_locked(emitted, dd_pct=dd_pct)

    def _evaluate_trade_ledger_locked(
        self,
        *,
        scope: str,
        ledger: StrategyTradeLedger,
        ts_ms: int,
        account_equity: Optional[float],
        emitted: List[AuditEvent],
        draining_scope: Optional[str] = None,
    ) -> None:
        cfg = self.config
        is_portfolio = scope == "PORTFOLIO"
        cl_warn = cfg.consec_losses_warn if is_portfolio else cfg.per_strategy_consec_losses_warn
        cl_protect = cfg.consec_losses_protect if is_portfolio else cfg.per_strategy_consec_losses_protect

        # Rule S4: Consecutive Loss Streak (independent per scope)
        if ledger.consec_losses >= cl_protect:
            ev = self._maybe_emit(
                ts_ms=ts_ms,
                strategy_id=scope,
                level=AuditLevel.L2_PROTECT,
                    draining_scope=draining_scope,
                category=AuditCategory.STRATEGY,
                rule_id="STRAT_CONSEC_LOSS_PROTECT",
                summary=f"[{scope}] 连续亏损达 {ledger.consec_losses} 笔，触发异常连败保护",
                reason_detail=f"scope={scope}, consec_losses={ledger.consec_losses} >= {cl_protect}",
                metrics={"scope": scope, "consec_losses": ledger.consec_losses},
                thresholds={"protect": cl_protect},
                market_context=dict(self._last_market_context),
            )
            if ev:
                emitted.append(ev)
        elif ledger.consec_losses >= cl_warn:
            ev = self._maybe_emit(
                ts_ms=ts_ms,
                strategy_id=scope,
                level=AuditLevel.L1_WARN,
                category=AuditCategory.STRATEGY,
                rule_id="STRAT_CONSEC_LOSS_WARN",
                summary=f"[{scope}] 连续亏损 {ledger.consec_losses} 笔（连败预警）",
                reason_detail=f"scope={scope}, consec_losses={ledger.consec_losses} >= {cl_warn}",
                metrics={"scope": scope, "consec_losses": ledger.consec_losses},
                thresholds={"warn": cl_warn},
                market_context=dict(self._last_market_context),
            )
            if ev:
                emitted.append(ev)
        elif ledger.consec_losses == 0:
            self._clear_rule_if_active("STRAT_CONSEC_LOSS_WARN", strategy_id=scope)

        # Rule S5 & Independent PF Channel (P1-2 + Major-4)
        if len(ledger.trade_pnls) < cfg.min_trades_for_stat:
            return

        win_slice = list(ledger.trade_pnls)[-cfg.trade_window_size :]
        n = len(win_slice)
        wins = sum(1 for x in win_slice if x > 0.0)
        gross_win = sum(x for x in win_slice if x > 0.0)
        gross_loss = abs(sum(x for x in win_slice if x < 0.0))
        pf = (gross_win / gross_loss) if gross_loss > 1e-9 else 9.99
        window_net_pnl = sum(win_slice)
        p0 = float(cfg.strategy_baseline_win_rates.get(scope, cfg.baseline_win_rate))
        pval = _binomial_lower_tail_pvalue(wins, n, p0)

        # Equity reference for dual-confirmed PF L2
        eq_ref: Optional[float] = None
        if account_equity is not None and math.isfinite(float(account_equity)) and float(account_equity) > 0.0:
            eq_ref = float(account_equity)
        elif self._last_equity is not None and self._last_equity > 0.0:
            eq_ref = float(self._last_equity)
        window_net_loss_pct: Optional[float] = (
            (max(0.0, -window_net_pnl) / eq_ref * 100.0) if eq_ref is not None else None
        )

        # 1. Classic Binomial + PF co-confirmed L2
        if pval <= cfg.win_rate_protect_pvalue and pf < cfg.rolling_pf_protect_floor:
            ev = self._maybe_emit(
                ts_ms=ts_ms,
                strategy_id=scope,
                level=AuditLevel.L2_PROTECT,
                    draining_scope=draining_scope,
                category=AuditCategory.STRATEGY,
                rule_id="STRAT_STAT_EDGE_COLLAPSE",
                summary=f"[{scope}] 近 {n} 笔胜率 ({wins/n*100:.1f}%, p={pval:.4f}) 与 PF ({pf:.2f}) 双重显著恶化",
                reason_detail=(
                    f"scope={scope}, 二项单侧检验 p={pval:.4f} <= {cfg.win_rate_protect_pvalue} (p0={p0:.3f}) "
                    f"且滚动 PF={pf:.2f} < {cfg.rolling_pf_protect_floor}"
                ),
                metrics={
                    "scope": scope,
                    "n": n,
                    "wins": wins,
                    "win_rate_pct": round(wins / n * 100.0, 1),
                    "p_value": round(pval, 5),
                    "pf": round(pf, 3),
                },
                thresholds={"p_protect": cfg.win_rate_protect_pvalue, "pf_floor": cfg.rolling_pf_protect_floor},
                market_context=dict(self._last_market_context),
            )
            if ev:
                emitted.append(ev)
        elif pval <= cfg.win_rate_warn_pvalue:
            ev = self._maybe_emit(
                ts_ms=ts_ms,
                strategy_id=scope,
                level=AuditLevel.L1_WARN,
                category=AuditCategory.STRATEGY,
                rule_id="STRAT_WINRATE_DRIFT_WARN",
                summary=f"[{scope}] 近 {n} 笔胜率显著低于基线 ({wins/n*100:.1f}%, p={pval:.4f})",
                reason_detail=f"scope={scope}, 二项单侧检验 p={pval:.4f} <= {cfg.win_rate_warn_pvalue} (p0={p0:.3f})，当前 PF={pf:.2f}",
                metrics={
                    "scope": scope,
                    "n": n,
                    "wins": wins,
                    "win_rate_pct": round(wins / n * 100.0, 1),
                    "p_value": round(pval, 5),
                    "pf": round(pf, 3),
                },
                thresholds={"p_warn": cfg.win_rate_warn_pvalue},
                market_context=dict(self._last_market_context),
            )
            if ev:
                emitted.append(ev)
        else:
            self._clear_rule_if_active("STRAT_WINRATE_DRIFT_WARN", strategy_id=scope)

        # 2. Independent Rolling PF Channel (detects high-WR skewed big losses without p-value)
        severe_pf_hit = False
        if window_net_loss_pct is not None:
            if (pf < cfg.rolling_pf_severe_protect_floor and window_net_loss_pct >= cfg.rolling_pf_severe_net_loss_pct) or (
                pf < cfg.rolling_pf_hard_protect_floor and window_net_loss_pct >= cfg.rolling_pf_hard_net_loss_pct
            ):
                severe_pf_hit = True
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id=scope,
                    level=AuditLevel.L2_PROTECT,
                    draining_scope=draining_scope,
                    category=AuditCategory.STRATEGY,
                    rule_id="STRAT_PF_SEVERE_COLLAPSE",
                    summary=f"[{scope}] 滚动 {n} 笔 PF={pf:.2f} 且窗口净损达权益 {window_net_loss_pct:.1f}%，触发偏度巨亏 L2 保护",
                    reason_detail=(
                        f"scope={scope}, PF={pf:.3f}, 窗口净损={window_net_loss_pct:.2f}% 权益 "
                        f"(条件: PF<{cfg.rolling_pf_severe_protect_floor}&净损>={cfg.rolling_pf_severe_net_loss_pct}% "
                        f"或 PF<{cfg.rolling_pf_hard_protect_floor}&净损>={cfg.rolling_pf_hard_net_loss_pct}%)"
                    ),
                    metrics={
                        "scope": scope,
                        "pf": round(pf, 3),
                        "window_net_loss_pct": round(window_net_loss_pct, 2),
                        "win_rate_pct": round(wins / n * 100.0, 1),
                    },
                    thresholds={
                        "pf_severe": cfg.rolling_pf_severe_protect_floor,
                        "loss_severe_pct": cfg.rolling_pf_severe_net_loss_pct,
                        "pf_hard": cfg.rolling_pf_hard_protect_floor,
                        "loss_hard_pct": cfg.rolling_pf_hard_net_loss_pct,
                    },
                    market_context=dict(self._last_market_context),
                )
                if ev:
                    emitted.append(ev)

        if not severe_pf_hit and pf < cfg.rolling_pf_warn_floor:
            ev = self._maybe_emit(
                ts_ms=ts_ms,
                strategy_id=scope,
                level=AuditLevel.L1_WARN,
                category=AuditCategory.STRATEGY,
                rule_id="STRAT_ROLLING_PF_WARN",
                summary=f"[{scope}] 近 {n} 笔滚动盈亏比 PF={pf:.2f} 跌破 {cfg.rolling_pf_warn_floor:.2f}（独立偏度预警）",
                reason_detail=(
                    f"scope={scope}, rolling_pf={pf:.3f} < {cfg.rolling_pf_warn_floor:.2f} "
                    f"(胜率={wins/n*100:.1f}%, 窗口净损={round(window_net_loss_pct, 2) if window_net_loss_pct is not None else 'N/A'}%)"
                ),
                metrics={
                    "scope": scope,
                    "pf": round(pf, 3),
                    "win_rate_pct": round(wins / n * 100.0, 1),
                    "window_net_pnl": round(window_net_pnl, 2),
                },
                thresholds={"pf_warn_floor": cfg.rolling_pf_warn_floor},
                market_context=dict(self._last_market_context),
                cooldown_sec=cfg.persistent_daily_warn_cooldown_sec,
            )
            if ev:
                emitted.append(ev)
        elif pf >= cfg.rolling_pf_warn_floor:
            self._clear_rule_if_active("STRAT_ROLLING_PF_WARN", strategy_id=scope)

    def record_closed_trade(
        self,
        *,
        ts_ms: int,
        strategy_id: str,
        realized_pnl: float,
        account_equity: Optional[float] = None,
        intent_id: Optional[str] = None,
        symbol: Optional[str] = None,
    ) -> AuditEvaluationResult:
        """Evaluate closed-trade dual-tier ledgers (PORTFOLIO + per-strategy/scoped) with intent_id dedup."""
        with self._state_lock:
            emitted: List[AuditEvent] = []
            if intent_id:
                iid = str(intent_id).strip()
                if iid and not self._record_dedup_id(self._audited_intent_ids, self._audited_intent_ids_set, iid):
                    return self._build_result_locked(emitted)

            pnl = float(realized_pnl)
            canon_sid = normalize_audit_strategy_id(strategy_id)
            scoped_sid = normalize_audit_scope(strategy_id, symbol)

            # Update PORTFOLIO ledger always, plus per-strategy (or symbol::strategy) ledger if distinct
            targets: List[Tuple[str, Optional[str]]] = [("PORTFOLIO", None)]
            if symbol and canon_sid != "PORTFOLIO":
                targets.append((scoped_sid, scoped_sid))
            elif canon_sid != "PORTFOLIO":
                targets.append((canon_sid, None))

            for sc, d_scope in targets:
                ledger = self._get_or_create_ledger(sc)
                ledger.record(pnl)
                self._evaluate_trade_ledger_locked(
                    scope=sc,
                    ledger=ledger,
                    ts_ms=ts_ms,
                    account_equity=account_equity,
                    emitted=emitted,
                    draining_scope=d_scope,
                )

            # P2-07B: 单策略滚动 N 笔（默认 30 笔）盈亏比 / 净收益统计下界自动 QUARANTINE
            if canon_sid != "PORTFOLIO":
                cfg_q = self._config_for_symbol(symbol)
                q_key = self._quarantine_key(strategy_id, symbol=symbol)
                q_win = max(1, int(cfg_q.quarantine_rolling_trade_window))
                pnl_dec = Decimal(str(realized_pnl))
                dq = self._strategy_quarantine_trades.get(q_key)
                if dq is None or dq.maxlen != q_win:
                    dq = deque(dq or (), maxlen=q_win)
                    self._strategy_quarantine_trades[q_key] = dq
                dq.append(pnl_dec)
                if len(dq) >= q_win:
                    gross_profit = sum((x for x in dq if x > Decimal("0")), Decimal("0"))
                    gross_loss = sum((-x for x in dq if x < Decimal("0")), Decimal("0"))
                    net_pnl = sum(dq, Decimal("0"))
                    pf_dec = (gross_profit / gross_loss) if gross_loss > Decimal("0") else Decimal("999")
                    pf_floor = Decimal(str(cfg_q.quarantine_rolling_pf_floor))
                    net_floor = Decimal(str(cfg_q.quarantine_rolling_net_pnl_floor))
                    pf_breach = pf_dec < pf_floor
                    net_breach = net_pnl < net_floor
                    if pf_breach or net_breach:
                        _rec, q_ev = self._activate_quarantine_locked(
                            strategy_key=q_key,
                            reason="rolling_30_trade_edge_breach",
                            rule_id="STRAT_QUARANTINE_ROLLING_EDGE",
                            ts_ms=ts_ms,
                            scale=cfg_q.quarantine_scale,
                            metrics={
                                "window": q_win,
                                "rolling_pf": str(pf_dec.quantize(Decimal("0.0001"))),
                                "rolling_net_pnl": str(net_pnl),
                                "gross_profit": str(gross_profit),
                                "gross_loss": str(gross_loss),
                            },
                            thresholds={
                                "pf_floor": str(pf_floor),
                                "net_pnl_floor": str(net_floor),
                            },
                            summary=(
                                f"[{q_key}] 近 {q_win} 笔滚动盈亏比 PF={pf_dec:.3f} / "
                                f"净收益={net_pnl} 跌破下界，自动进入 QUARANTINE（仓位缩放 {cfg_q.quarantine_scale}）"
                            ),
                            reason_detail=(
                                f"window={q_win}, pf={pf_dec:.4f} (< {pf_floor}), "
                                f"net_pnl={net_pnl} (< {net_floor})"
                            ),
                            category=AuditCategory.STRATEGY,
                        )
                        if q_ev is not None:
                            emitted.append(q_ev)

            self._persist_state_locked(ts_ms, force=True)
            return self._build_result_locked(emitted)

    def record_execution_fill(
        self,
        *,
        ts_ms: int,
        strategy_id: str,
        ref_price: float,
        fill_price: float,
        side: str,
        chase_filled: bool = True,
        intent_id: Optional[str] = None,
        symbol: Optional[str] = None,
        is_exit: bool = False,
        fill_role: str = "ENTRY",
        order_id: Optional[str] = None,
    ) -> AuditEvaluationResult:
        """Track implementation shortfall (adverse slippage in bp) and chase fill rate.

        Supports both entry fills (``is_exit=False``) and exit fills (``is_exit=True``,
        e.g. ``SL``, ``TRAIL_SL``, ``TP``, ``FORCE_EXIT``, ``EMERGENCY_CLOSE``, ``SL_FAILSAFE``).
        Exit fills use a separate deduplication set so audited entry intents never suppress
        exit slippage monitoring, and do not pollute ``_chase_outcomes``.
        """
        with self._state_lock:
            cfg = self._config_for_symbol(symbol)
            emitted: List[AuditEvent] = []
            is_exit_flag = bool(is_exit)
            role_norm = str(fill_role or ("EXIT" if is_exit_flag else "ENTRY")).strip().upper()
            if not role_norm:
                role_norm = "EXIT" if is_exit_flag else "ENTRY"

            if intent_id:
                iid = str(intent_id).strip()
                if iid:
                    if is_exit_flag:
                        oid_clean = str(order_id).strip() if order_id else ""
                        exit_key = f"{iid}:{role_norm}:{oid_clean}" if oid_clean else f"{iid}:{role_norm}"
                        if not self._record_dedup_id(
                            self._audited_exit_fill_keys, self._audited_exit_fill_keys_set, exit_key
                        ):
                            return self._build_result_locked(emitted)
                    else:
                        if not self._record_dedup_id(
                            self._audited_entry_intent_ids, self._audited_entry_intent_ids_set, iid
                        ):
                            return self._build_result_locked(emitted)

            canon_sid = normalize_audit_strategy_id(strategy_id)
            if not is_exit_flag:
                self._chase_outcomes.append(bool(chase_filled))

            if (is_exit_flag or chase_filled) and ref_price > 1e-9 and fill_price > 1e-9:
                is_buy = str(side).strip().lower() in {"buy", "long"}
                adverse_bp = (
                    ((fill_price - ref_price) / ref_price * 10_000.0)
                    if is_buy
                    else ((ref_price - fill_price) / ref_price * 10_000.0)
                )
                self._slippage_bps.append(adverse_bp)
                # P2-07B: 单策略连续 Implementation Shortfall（滑点 bps）超标自动 QUARANTINE（纯 Decimal）
                if canon_sid != "PORTFOLIO":
                    ref_dec = Decimal(str(ref_price))
                    fill_dec = Decimal(str(fill_price))
                    adverse_bp_dec = (
                        ((fill_dec - ref_dec) / ref_dec * Decimal("10000"))
                        if is_buy
                        else ((ref_dec - fill_dec) / ref_dec * Decimal("10000"))
                    )
                    q_key = self._quarantine_key(strategy_id, symbol=symbol)
                    slip_thr = Decimal(str(cfg.quarantine_slippage_threshold_bp))
                    if adverse_bp_dec >= slip_thr:
                        streak = int(self._strategy_slippage_breach_streak.get(q_key, 0)) + 1
                        self._strategy_slippage_breach_streak[q_key] = streak
                        if streak >= max(1, int(cfg.quarantine_slippage_consec_count)):
                            _rec, q_ev = self._activate_quarantine_locked(
                                strategy_key=q_key,
                                reason="consecutive_implementation_shortfall_breach",
                                rule_id="STRAT_QUARANTINE_SLIPPAGE",
                                ts_ms=ts_ms,
                                scale=cfg.quarantine_scale,
                                metrics={
                                    "adverse_bp": str(adverse_bp_dec.quantize(Decimal("0.01"))),
                                    "consec_breach_count": streak,
                                    "fill_role": role_norm,
                                },
                                thresholds={
                                    "slippage_threshold_bp": str(slip_thr),
                                    "consec_count": int(cfg.quarantine_slippage_consec_count),
                                },
                                summary=(
                                    f"[{q_key}] 连续 {streak} 笔实盘滑点 >= {slip_thr}bp，"
                                    f"自动进入 QUARANTINE（仓位缩放 {cfg.quarantine_scale}）"
                                ),
                                reason_detail=(
                                    f"strategy={q_key}, consec_breach={streak}, "
                                    f"last_adverse_bp={adverse_bp_dec:.2f}bp >= {slip_thr}bp"
                                ),
                                category=AuditCategory.EXECUTION,
                            )
                            if q_ev is not None:
                                emitted.append(q_ev)
                    else:
                        self._strategy_slippage_breach_streak[q_key] = 0
                if symbol:
                    sym_dq = self._slippage_bps_by_symbol.setdefault(
                        symbol, deque(maxlen=max(cfg.slippage_window_size, 20))
                    )
                    sym_dq.append(adverse_bp)
                else:
                    sym_dq = self._slippage_bps

                if adverse_bp >= cfg.slippage_single_warn_bp:
                    single_rule_id = "EXEC_EXIT_SLIPPAGE_SPIKE" if is_exit_flag else "EXEC_SINGLE_SLIPPAGE_SPIKE"
                    single_summary = (
                        f"出场单({role_norm})异常不利滑点 {adverse_bp:.1f}bp"
                        if is_exit_flag
                        else f"单笔异常不利滑点 {adverse_bp:.1f}bp"
                    )
                    ev = self._maybe_emit(
                        ts_ms=ts_ms,
                        strategy_id=canon_sid,
                        level=AuditLevel.L1_WARN,
                        category=AuditCategory.EXECUTION,
                        rule_id=single_rule_id,
                        summary=single_summary,
                        reason_detail=(
                            f"role={role_norm}, is_exit={is_exit_flag}, "
                            f"ref={ref_price:.4f}, fill={fill_price:.4f}, side={side}, "
                            f"slip={adverse_bp:.1f}bp >= {cfg.slippage_single_warn_bp:.1f}bp"
                        ),
                        metrics={
                            "adverse_bp": round(adverse_bp, 2),
                            "fill_role": role_norm,
                            "is_exit": is_exit_flag,
                        },
                        thresholds={"single_warn_bp": cfg.slippage_single_warn_bp},
                        market_context=dict(self._last_market_context),
                    )
                    if ev:
                        emitted.append(ev)

                if len(sym_dq) >= cfg.min_fills_for_slip:
                    recent = list(sym_dq)[-cfg.slippage_window_size :]
                    avg_bp = sum(recent) / len(recent)
                    if avg_bp >= cfg.slippage_avg_protect_bp:
                        ev = self._maybe_emit(
                            ts_ms=ts_ms,
                            strategy_id=symbol or canon_sid,
                            level=AuditLevel.L2_PROTECT,
                            category=AuditCategory.EXECUTION,
                            rule_id="EXEC_SLIPPAGE_BLOWUP",
                            summary=f"近 {len(recent)} 笔平均不利滑点飙升至 {avg_bp:.1f}bp，触发流动性保护",
                            reason_detail=f"avg_slip={avg_bp:.1f}bp >= {cfg.slippage_avg_protect_bp:.1f}bp（已突破2倍成本压力线）",
                            metrics={
                                "avg_slip_bp": round(avg_bp, 2),
                                "n_fills": len(recent),
                                "symbol": symbol,
                                "fill_role": role_norm,
                                "is_exit": is_exit_flag,
                            },
                            thresholds={"protect_bp": cfg.slippage_avg_protect_bp},
                            market_context=dict(self._last_market_context),
                            draining_scope=symbol if symbol else None,
                        )
                        if ev:
                            emitted.append(ev)
                    elif avg_bp >= cfg.slippage_avg_warn_bp:
                        ev = self._maybe_emit(
                            ts_ms=ts_ms,
                            strategy_id=canon_sid,
                            level=AuditLevel.L1_WARN,
                            category=AuditCategory.EXECUTION,
                            rule_id="EXEC_SLIPPAGE_DRIFT_WARN",
                            summary=f"近 {len(recent)} 笔平均滑点偏高 ({avg_bp:.1f}bp vs 基线 5bp)",
                            reason_detail=f"avg_slip={avg_bp:.1f}bp >= {cfg.slippage_avg_warn_bp:.1f}bp",
                            metrics={
                                "avg_slip_bp": round(avg_bp, 2),
                                "n_fills": len(recent),
                                "fill_role": role_norm,
                                "is_exit": is_exit_flag,
                            },
                            thresholds={"warn_bp": cfg.slippage_avg_warn_bp},
                            market_context=dict(self._last_market_context),
                        )
                        if ev:
                            emitted.append(ev)

            if not is_exit_flag and len(self._chase_outcomes) >= 10:
                fail_rate = sum(1 for ok in self._chase_outcomes if not ok) / len(self._chase_outcomes)
                if fail_rate >= cfg.chase_fail_rate_warn:
                    ev = self._maybe_emit(
                        ts_ms=ts_ms,
                        strategy_id=canon_sid,
                        level=AuditLevel.L1_WARN,
                        category=AuditCategory.EXECUTION,
                        rule_id="EXEC_CHASE_FAIL_RATE_WARN",
                        summary=f"Maker 追单失效率偏高 ({fail_rate*100:.1f}%)",
                        reason_detail=f"最近 {len(self._chase_outcomes)} 次追单失败率 {fail_rate*100:.1f}% >= {cfg.chase_fail_rate_warn*100:.0f}%",
                        metrics={"chase_fail_rate_pct": round(fail_rate * 100.0, 1)},
                        thresholds={"warn_rate_pct": cfg.chase_fail_rate_warn * 100.0},
                        market_context=dict(self._last_market_context),
                    )
                    if ev:
                        emitted.append(ev)

            self._persist_state_locked(ts_ms, force=True)
            return self._build_result_locked(emitted)

    def record_scanner_heartbeat(
        self,
        *,
        ts_ms: int,
        strategy_id: str,
        bar_ts_ms: Optional[int],
        bar_interval_sec: float,
        is_strategy_active: bool,
        signal_generated: bool,
        feed_ok: bool,
        symbol: Optional[str] = None,
    ) -> AuditEvaluationResult:
        """P2-1 + Major-2: Track data feed staleness and active-state signal drought."""
        with self._state_lock:
            cfg = self.config
            emitted: List[AuditEvent] = []
            sid = normalize_audit_strategy_id(strategy_id)
            interval_s = max(60.0, float(bar_interval_sec or 60.0))

            # 1. Data feed connectivity vs bar freshness (Major-2)
            if feed_ok:
                self._last_feed_ts_ms = int(ts_ms)
                self._clear_rule_if_active("INTEGRITY_DATA_FEED_STALE_WARN", strategy_id="PORTFOLIO")

                if bar_ts_ms is not None and int(bar_ts_ms) > 0:
                    self._last_bar_ts_by_strategy[sid] = int(bar_ts_ms)
                    # Major-2: bar.ts is bar open time -> close time = bar_ts_ms + interval
                    bar_close_ts_ms = int(bar_ts_ms) + int(interval_s * 1000.0)
                    bar_lag_sec = max(0.0, (int(ts_ms) - bar_close_ts_ms) / 1000.0)
                    warn_bound = max(cfg.data_feed_stale_warn_sec, cfg.bar_stale_warn_multiplier * interval_s)
                    protect_bound = max(cfg.data_feed_stale_protect_sec, cfg.bar_stale_protect_multiplier * interval_s)
                    if cfg.max_signal_bar_lag_sec is not None and float(cfg.max_signal_bar_lag_sec) > 0.0:
                        protect_bound = float(cfg.max_signal_bar_lag_sec)
                        warn_bound = min(warn_bound, min(900.0, protect_bound))

                    if bar_lag_sec >= protect_bound and cfg.bar_stale_triggers_l2:
                        ev = self._maybe_emit(
                            ts_ms=ts_ms,
                            strategy_id=sid,
                            level=AuditLevel.L2_PROTECT,
                        draining_scope=symbol if symbol else None,
                            category=AuditCategory.INTEGRITY,
                            rule_id="INTEGRITY_DATA_FEED_STALE_PROTECT",
                            summary=f"[{sid}] K线长时间停更 ({bar_lag_sec/60.0:.1f} 分钟)，触发 L2 保护",
                            reason_detail=f"bar_lag_sec={bar_lag_sec:.0f}s > {protect_bound:.0f}s (interval={interval_s:.0f}s)",
                            metrics={"bar_lag_sec": round(bar_lag_sec, 1), "interval_sec": interval_s},
                            thresholds={"protect_sec": protect_bound},
                            market_context=dict(self._last_market_context),
                        )
                        if ev:
                            emitted.append(ev)
                    elif bar_lag_sec > warn_bound:
                        ev = self._maybe_emit(
                            ts_ms=ts_ms,
                            strategy_id=sid,
                            level=AuditLevel.L1_WARN,
                            category=AuditCategory.INTEGRITY,
                            rule_id="INTEGRITY_BAR_STALE_WARN",
                            summary=f"[{sid}] 行情接口正常但 K 线延迟 {bar_lag_sec/60.0:.1f} 分钟（可能休市/停盘）",
                            reason_detail=f"feed_ok=True, bar_lag_sec={bar_lag_sec:.0f}s > {warn_bound:.0f}s（仅预警不锁仓）",
                            metrics={"bar_lag_sec": round(bar_lag_sec, 1), "interval_sec": interval_s},
                            thresholds={"warn_sec": warn_bound},
                            market_context=dict(self._last_market_context),
                            cooldown_sec=cfg.warn_cooldown_sec,
                        )
                        if ev:
                            emitted.append(ev)
                    else:
                        self._clear_rule_if_active("INTEGRITY_BAR_STALE_WARN", strategy_id=sid)
            else:
                if self._last_feed_ts_ms is None:
                    self._last_feed_ts_ms = int(ts_ms)
                feed_gap_sec = max(0.0, (int(ts_ms) - self._last_feed_ts_ms) / 1000.0)
                if feed_gap_sec >= cfg.data_feed_stale_protect_sec:
                    ev = self._maybe_emit(
                        ts_ms=ts_ms,
                        strategy_id="PORTFOLIO",
                        level=AuditLevel.L2_PROTECT,
                        draining_scope=symbol if symbol else None,
                        category=AuditCategory.INTEGRITY,
                        rule_id="INTEGRITY_DATA_FEED_STALE_PROTECT",
                        summary=f"行情数据源持续断流达 {feed_gap_sec/60.0:.1f} 分钟，触发 L2 保护",
                        reason_detail=f"feed_ok=False, feed_gap_sec={feed_gap_sec:.0f}s >= {cfg.data_feed_stale_protect_sec:.0f}s",
                        metrics={"feed_gap_sec": round(feed_gap_sec, 1)},
                        thresholds={"protect_sec": cfg.data_feed_stale_protect_sec},
                        market_context=dict(self._last_market_context),
                    )
                    if ev:
                        emitted.append(ev)
                elif feed_gap_sec >= cfg.data_feed_stale_warn_sec:
                    ev = self._maybe_emit(
                        ts_ms=ts_ms,
                        strategy_id="PORTFOLIO",
                        level=AuditLevel.L1_WARN,
                        category=AuditCategory.INTEGRITY,
                        rule_id="INTEGRITY_DATA_FEED_STALE_WARN",
                        summary=f"行情数据源断流预警 ({feed_gap_sec/60.0:.1f} 分钟)",
                        reason_detail=f"feed_ok=False, feed_gap_sec={feed_gap_sec:.0f}s >= {cfg.data_feed_stale_warn_sec:.0f}s",
                        metrics={"feed_gap_sec": round(feed_gap_sec, 1)},
                        thresholds={"warn_sec": cfg.data_feed_stale_warn_sec},
                        market_context=dict(self._last_market_context),
                    )
                    if ev:
                        emitted.append(ev)

            # 2. Active-state Signal Drought (L1_WARN only; frozen when strategy is OFF/DRAINING)
            if signal_generated:
                for sc in ("PORTFOLIO", sid):
                    self._active_drought_days_by_strategy[sc] = 0.0
                    self._last_drought_tick_ts_by_strategy[sc] = int(ts_ms)
                    self._clear_rule_if_active("STRAT_SIGNAL_DROUGHT_WARN", strategy_id=sc)
            elif is_strategy_active:
                for sc in ("PORTFOLIO", sid):
                    prev_tick = self._last_drought_tick_ts_by_strategy.get(sc)
                    if prev_tick is not None and int(ts_ms) > prev_tick:
                        delta_days = (int(ts_ms) - prev_tick) / 86_400_000.0
                        self._active_drought_days_by_strategy[sc] = (
                            self._active_drought_days_by_strategy.get(sc, 0.0) + delta_days
                        )
                    else:
                        self._active_drought_days_by_strategy.setdefault(sc, 0.0)
                    self._last_drought_tick_ts_by_strategy[sc] = int(ts_ms)

                    drought_days = self._active_drought_days_by_strategy[sc]
                    thresh = (
                        cfg.portfolio_signal_drought_warn_days
                        if sc == "PORTFOLIO"
                        else float(cfg.strategy_signal_drought_warn_days.get(sc, cfg.portfolio_signal_drought_warn_days))
                    )
                    if drought_days >= thresh:
                        ev = self._maybe_emit(
                            ts_ms=ts_ms,
                            strategy_id=sc,
                            level=AuditLevel.L1_WARN,
                            category=AuditCategory.STRATEGY,
                            rule_id="STRAT_SIGNAL_DROUGHT_WARN",
                            summary=f"[{sc}] 处于 ACTIVE 态已连续 {drought_days:.1f} 天无开仓信号",
                            reason_detail=f"scope={sc}, active_drought_days={drought_days:.1f} >= {thresh:.1f}（纯预警不锁仓）",
                            metrics={"scope": sc, "active_drought_days": round(drought_days, 2)},
                            thresholds={"warn_days": thresh},
                            market_context=dict(self._last_market_context),
                            cooldown_sec=cfg.persistent_daily_warn_cooldown_sec,
                        )
                        if ev:
                            emitted.append(ev)
            else:
                # Strategy is OFF / DRAINING: freeze drought counter and advance tick anchor
                self._last_drought_tick_ts_by_strategy[sid] = int(ts_ms)

            self._persist_state_locked(ts_ms, force=bool(emitted))
            return self._build_result_locked(emitted)

    def record_margin_snapshot(
        self,
        *,
        ts_ms: int,
        margin_ratio_pct: Optional[float],
        min_liq_distance_pct: Optional[float],
        has_open_position: bool,
    ) -> AuditEvaluationResult:
        """P2-2 + Major-3: Track cross margin coverage ratio & nearest liquidation distance."""
        with self._state_lock:
            cfg = self.config
            emitted: List[AuditEvent] = []

            if not has_open_position:
                self._consecutive_margin_missing = 0
                self._last_margin_ratio_pct = None
                self._last_min_liq_distance_pct = None
                self._clear_rule_if_active("INTEGRITY_MARGIN_DATA_MISSING", strategy_id="PORTFOLIO")
                self._clear_rule_if_active("EXEC_MARGIN_RATIO_WARN", strategy_id="PORTFOLIO")
                self._persist_state_locked(ts_ms, force=False)
                return self._build_result_locked(emitted)

            mr_val: Optional[float] = None
            if margin_ratio_pct is not None:
                try:
                    v = float(margin_ratio_pct)
                    if math.isfinite(v) and v > 0.0:
                        mr_val = v
                except (TypeError, ValueError):
                    mr_val = None

            liq_val: Optional[float] = None
            if min_liq_distance_pct is not None:
                try:
                    lv = float(min_liq_distance_pct)
                    if math.isfinite(lv) and lv >= 0.0:
                        liq_val = lv
                except (TypeError, ValueError):
                    liq_val = None

            if mr_val is None:
                self._consecutive_margin_missing += 1
                if self._consecutive_margin_missing >= cfg.margin_missing_warn_streak:
                    ev = self._maybe_emit(
                        ts_ms=ts_ms,
                        strategy_id="PORTFOLIO",
                        level=AuditLevel.L1_WARN,
                        category=AuditCategory.INTEGRITY,
                        rule_id="INTEGRITY_MARGIN_DATA_MISSING",
                        summary=f"持仓期间连续 {self._consecutive_margin_missing} 次未能获取有效保证金率",
                        reason_detail=f"consecutive_margin_missing={self._consecutive_margin_missing} >= {cfg.margin_missing_warn_streak}（fail-closed 预警）",
                        metrics={"consecutive_missing": self._consecutive_margin_missing},
                        thresholds={"warn_streak": cfg.margin_missing_warn_streak},
                        market_context=dict(self._last_market_context),
                    )
                    if ev:
                        emitted.append(ev)
            else:
                self._consecutive_margin_missing = 0
                self._last_margin_ratio_pct = mr_val
                self._clear_rule_if_active("INTEGRITY_MARGIN_DATA_MISSING", strategy_id="PORTFOLIO")

            if liq_val is not None:
                self._last_min_liq_distance_pct = liq_val

            l2_hit = (mr_val is not None and mr_val <= cfg.margin_ratio_protect_pct) or (
                liq_val is not None and liq_val <= cfg.liq_distance_protect_pct
            )
            l1_hit = (mr_val is not None and mr_val <= cfg.margin_ratio_warn_pct) or (
                liq_val is not None and liq_val <= cfg.liq_distance_warn_pct
            )

            if l2_hit:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L2_PROTECT,
                    category=AuditCategory.EXECUTION,
                    rule_id="EXEC_MARGIN_RATIO_PROTECT",
                    summary=f"全仓保证金覆盖率 ({mr_val if mr_val is not None else 'N/A'}%) 或强平距离 ({liq_val if liq_val is not None else 'N/A'}%) 逼近红线，触发 L2 保护",
                    reason_detail=(
                        f"margin_ratio_pct={mr_val} (<= {cfg.margin_ratio_protect_pct}%) OR "
                        f"min_liq_distance_pct={liq_val}% (<= {cfg.liq_distance_protect_pct}%)"
                    ),
                    metrics={
                        "margin_ratio_pct": round(mr_val, 2) if mr_val is not None else None,
                        "min_liq_distance_pct": round(liq_val, 2) if liq_val is not None else None,
                    },
                    thresholds={
                        "margin_ratio_protect_pct": cfg.margin_ratio_protect_pct,
                        "liq_distance_protect_pct": cfg.liq_distance_protect_pct,
                    },
                    market_context=dict(self._last_market_context),
                )
                if ev:
                    emitted.append(ev)
            elif l1_hit:
                ev = self._maybe_emit(
                    ts_ms=ts_ms,
                    strategy_id="PORTFOLIO",
                    level=AuditLevel.L1_WARN,
                    category=AuditCategory.EXECUTION,
                    rule_id="EXEC_MARGIN_RATIO_WARN",
                    summary=f"全仓保证金缓冲收窄预警 (覆盖率={mr_val if mr_val is not None else 'N/A'}%, 强平距离={liq_val if liq_val is not None else 'N/A'}%)",
                    reason_detail=(
                        f"margin_ratio_pct={mr_val} (<= {cfg.margin_ratio_warn_pct}%) OR "
                        f"min_liq_distance_pct={liq_val}% (<= {cfg.liq_distance_warn_pct}%)"
                    ),
                    metrics={
                        "margin_ratio_pct": round(mr_val, 2) if mr_val is not None else None,
                        "min_liq_distance_pct": round(liq_val, 2) if liq_val is not None else None,
                    },
                    thresholds={
                        "margin_ratio_warn_pct": cfg.margin_ratio_warn_pct,
                        "liq_distance_warn_pct": cfg.liq_distance_warn_pct,
                    },
                    market_context=dict(self._last_market_context),
                )
                if ev:
                    emitted.append(ev)
            else:
                self._clear_rule_if_active("EXEC_MARGIN_RATIO_WARN", strategy_id="PORTFOLIO")

            self._persist_state_locked(ts_ms, force=bool(emitted))
            return self._build_result_locked(emitted)

    def _build_result_locked(
        self,
        emitted: Sequence[AuditEvent],
        *,
        dd_pct: Optional[float] = None,
    ) -> AuditEvaluationResult:
        highest = AuditLevel.OK
        if (
            self._draining_active
            or self._draining_by_scope
            or any(e.level == AuditLevel.L2_PROTECT for e in emitted)
        ):
            highest = AuditLevel.L2_PROTECT
        elif any(e.level == AuditLevel.L1_WARN for e in emitted) or any(
            lvl == AuditLevel.L1_WARN for lvl in self._active_rules.values()
        ):
            highest = AuditLevel.L1_WARN
        return AuditEvaluationResult(
            highest_level=highest,
            should_enter_draining=self._draining_active,
            draining_reason=self._draining_reason,
            emitted_events=tuple(emitted),
            snapshot=self._status_snapshot_locked(dd_pct=dd_pct),
            draining_scopes=tuple(sorted(self._draining_by_scope.keys())),
        )

    def _status_snapshot_locked(self, *, dd_pct: Optional[float] = None) -> Dict[str, Any]:
        avg_slip = (sum(self._slippage_bps) / len(self._slippage_bps)) if self._slippage_bps else None
        computed_dd = dd_pct
        if computed_dd is None and self._peak_equity > 1e-9 and self._last_equity is not None:
            computed_dd = max(0.0, (self._peak_equity - self._last_equity) / self._peak_equity * 100.0)

        port_ledger = self._get_or_create_ledger("PORTFOLIO")
        ledgers_summary = {
            k: v.rolling_stats(self.config.trade_window_size) for k, v in self._ledgers.items()
        }
        highest_level = (
            AuditLevel.L2_PROTECT.value
            if self._draining_active
            else (
                AuditLevel.L1_WARN.value
                if any(lvl == AuditLevel.L1_WARN for lvl in self._active_rules.values())
                else AuditLevel.OK.value
            )
        )
        return {
            "account_id": self.account_id,
            "level": highest_level,
            "draining_active": self._draining_active,
            "draining_reason": self._draining_reason,
            "draining_scopes": sorted(self._draining_by_scope.keys()),
            "draining_by_scope": dict(self._draining_by_scope),
            "persisted_circuit_scopes": sorted(self._persisted_circuit_scopes.keys()),
            "persisted_circuit_by_scope": dict(self._persisted_circuit_scopes),
            "quarantined_strategies": {k: dict(v) for k, v in self._quarantined_strategies.items()},
            "peak_equity": round(self._peak_equity, 2),
            "last_equity": round(self._last_equity, 2) if self._last_equity is not None else None,
            "dd_pct": round(computed_dd, 2) if computed_dd is not None else None,
            "cusum_sigma": round(self._cusum_sigma, 3),
            "cusum_warn_sigma": self.config.cusum_warn_sigma,
            "cusum_protect_sigma": self.config.cusum_protect_sigma,
            "underwater_days": self._underwater_days,
            "active_days_count": self._active_days_count,
            "consec_losses": port_ledger.consec_losses,
            "ledgers": ledgers_summary,
            "avg_slippage_bp": round(avg_slip, 2) if avg_slip is not None else None,
            "margin_ratio_pct": round(self._last_margin_ratio_pct, 2) if self._last_margin_ratio_pct is not None else None,
            "min_liq_distance_pct": (
                round(self._last_min_liq_distance_pct, 2) if self._last_min_liq_distance_pct is not None else None
            ),
            "last_feed_ts_ms": self._last_feed_ts_ms,
            "active_drought_days": {k: round(v, 2) for k, v in self._active_drought_days_by_strategy.items()},
            "active_rules": {k: v.value for k, v in self._active_rules.items()},
            "market_context": dict(self._last_market_context),
        }

    def status_snapshot(self, *, dd_pct: Optional[float] = None) -> Dict[str, Any]:
        with self._state_lock:
            return self._status_snapshot_locked(dd_pct=dd_pct)


async def safe_audit_invoke(
    monitor: Optional[SelfAuditMonitor],
    method_name: str,
    /,
    **kwargs: Any,
) -> Optional[Any]:
    """Non-blocking, exception-isolated bridge for calling SelfAuditMonitor from asyncio loops."""
    if monitor is None:
        return None
    fn = getattr(monitor, method_name, None)
    if not callable(fn):
        return None
    try:
        return await asyncio.to_thread(fn, **kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "SelfAuditMonitor.%s execution error isolated (trading loop unaffected): %s",
            method_name,
            exc,
        )
        return None


__all__ = [
    "AuditLevel",
    "AuditCategory",
    "SelfAuditConfig",
    "AuditEvent",
    "SelfAuditJournal",
    "StrategyTradeLedger",
    "AuditEvaluationResult",
    "SelfAuditMonitor",
    "normalize_audit_strategy_id",
    "normalize_audit_scope",
    "SymbolDailyMarketSample",
    "safe_audit_invoke",
]
