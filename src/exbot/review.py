# -*- coding: utf-8 -*-
"""Automated Live Observability & Periodic Review Engine (OBS-P2-3).

Implements ``src/exbot/review.py`` strictly following
``docs/LIVE_OBSERVABILITY_AND_REVIEW_BLUEPRINT.md`` (§2.2, §2.3, §3 OBS-P2-3,
§4.1~§4.3):

- Reads across the three isolated SQLite stores (``telemetry.db``,
  ``exbot_state.sqlite``, ``self_audit.db``) with graceful degradation when any
  database or table is missing or empty.
- Enforces Decimal-only monetary aggregation, strict ``(account_id, dry_run)``
  isolation, zero division-by-zero / ``NaN`` / ``Infinity`` output, and
  standardised Markdown + JSON + Telegram summary generation.
- Persists each completed review run summary into ``telemetry.db:review_runs``
  when ``record_run=True`` and the telemetry database is writable.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import logging
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union

from .telemetry_store import TelemetryStore, compute_markout_bps

__all__ = [
    "ReviewAlert",
    "ReviewConfig",
    "ReviewReport",
    "compute_markout_bps",
    "compute_signal_bar_slippage_bps",
    "generate_review_report",
    "parse_window_to_ms",
]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Blueprint §4 Thresholds
# ---------------------------------------------------------------------------

_WINDOW_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h|d|w)\s*$", re.IGNORECASE)
_UNIT_TO_MS: Dict[str, int] = {
    "ms": 1,
    "s": 1_000,
    "m": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 7 * 86_400_000,
}

CANONICAL_FILL_ROLES: Tuple[str, ...] = (
    "ENTRY",
    "TP",
    "SL",
    "TRAIL_SL",
    "FORCE_EXIT",
    "EMERGENCY_CLOSE",
    "SL_FAILSAFE",
)

# Blueprint §4.1 audit_events classification (aligned with src/exbot/runner.py)
_SELF_HEAL_SUCCEEDED_EVENTS = frozenset({
    "missing_stop_loss_healed",
    "orphan_position_resolved",
    "emergency_close_executed",
    "sl_failsafe_market_triggered",
})

_SELF_HEAL_FAILED_OR_MANUAL_EVENTS = frozenset({
    "api_error_circuit_breaker",
    "missing_stop_loss_heal_failed",
    "critical_unprotected_position",
    "sl_failsafe_cancel_failed_paused",
    "virtual_ledger_drift_paused",
    "virtual_ledger_shortfall_blocked",
    "order_not_found_position_conflict",
    "auto_exit_close_failed",
    "rollback_cancel_failed",
})

_INCIDENT_DETECTED_EVENTS = frozenset({
    "missing_stop_loss_detected",
    "orphan_position_detected",
    "virtual_ledger_surplus_warning",
})

# Strategy 6Y backtest baseline win rates from SelfAuditConfig (§4.3)
_BASELINE_WIN_RATES_PCT: Dict[str, float] = {
    "PORTFOLIO": 52.9,
    "RBOT": 48.6,
    "BBSS": 56.7,
}

# §4.1 Stability Thresholds
_HEARTBEAT_WARN_PCT = 99.5
_HEARTBEAT_CRITICAL_PCT = 98.0
_LOOP_P95_WARN_MS = 1500.0
_LOOP_P95_CRITICAL_MS = 3000.0
_RECONCILE_P95_WARN_MS = 1000.0
_RECONCILE_P95_CRITICAL_MS = 2500.0
_ORDER_LATENCY_P95_WARN_MS = 500.0
_ORDER_LATENCY_P95_CRITICAL_MS = 1200.0
_RATE_LIMIT_429_WARN = 1
_RATE_LIMIT_429_CRITICAL = 5  # > 5 triggers CRITICAL
_RSS_GROWTH_WARN_PCT = 15.0
_RSS_GROWTH_CRITICAL_PCT = 30.0

# §4.2 Reconciliation & Signal Bar Deviation Thresholds
_EQUITY_RECON_WARN_PCT = 0.5
_EXCHANGE_PNL_DIFF_WARN_QUOTE = Decimal("5.0")
_EXCHANGE_PNL_DIFF_CRITICAL_QUOTE = Decimal("50.0")
_SIGNAL_BAR_DEFAULT_TIMEFRAME_MS = 14_400_000  # 4h
_SIGNAL_DEV_SLIPPAGE_P95_WARN_BPS = 25.0
_SIGNAL_DEV_SLIPPAGE_P95_CRITICAL_BPS = 60.0
_SIGNAL_DEV_LATENCY_P95_WARN_SEC = 300.0  # > 300s violates 4h close -> ACK < 5m SLA
_SIGNAL_DEV_LATENCY_P95_CRITICAL_SEC = 600.0
_SIGNAL_DEV_TOP_WORST_LIMIT = 10
_TF_MS_TO_LABEL: Dict[int, str] = {
    60_000: "1m",
    180_000: "3m",
    300_000: "5m",
    900_000: "15m",
    1_800_000: "30m",
    3_600_000: "1h",
    7_200_000: "2h",
    14_400_000: "4h",
    21_600_000: "6h",
    28_800_000: "8h",
    43_200_000: "12h",
    86_400_000: "1d",
}
_BUY_SIDES = frozenset({"buy", "b", "open_long", "add_long", "close_short", "reduce_short"})
_SELL_SIDES = frozenset({"sell", "s", "open_short", "add_short", "close_long", "reduce_long"})

# §4.3 HMM Switch Thresholds
_HMM_SWITCH_14D_WARN = 5
_HMM_SWITCH_30D_WARN = 7

# P1-2: Go / No-Go Empirical Gate Thresholds
_GONOGO_MIN_WINDOW_DAYS = 30.0
_GONOGO_MIN_ENTRY_FILLS = 30
_GONOGO_MAX_P95_LATENCY_SEC = 300.0
_GONOGO_TRIGGER_SLIPPAGE_P95_BPS = 25.0
_GONOGO_TRIGGER_MISSED_RATE_PCT = 15.0
_GONOGO_TRIGGER_MAKER_RATIO_PCT = 70.0
_GONOGO_TRIGGER_MARKOUT_MEAN_BPS = -5.0
_MARKOUT_1M_MS = 60_000
_MARKOUT_5M_MS = 300_000


# ---------------------------------------------------------------------------
# Public Data Structures & Window Parser
# ---------------------------------------------------------------------------


def parse_window_to_ms(window: str) -> int:
    """Parse a human-readable window string (e.g. ``'2d'``, ``'7d'``, ``'30d'``, ``'24h'``, ``'12h'``) to ms."""
    if not isinstance(window, str) or not window.strip():
        raise ValueError(f"Invalid review window: {window!r}")
    match = _WINDOW_RE.match(window)
    if match is None:
        raise ValueError(
            f"Unsupported review window format: {window!r}. "
            "Expected formats like '12h', '24h', '2d', '7d', '30d', '1w'."
        )
    amount = Decimal(match.group(1))
    unit = match.group(2).lower()
    if amount <= Decimal("0"):
        raise ValueError(f"Review window must be positive: {window!r}")
    ms = int(amount * Decimal(_UNIT_TO_MS[unit]))
    if ms <= 0:
        raise ValueError(f"Review window resolves to <= 0 ms: {window!r}")
    return ms


@dataclass
class ReviewConfig:
    """Configuration for a periodic review run."""

    window: str = "7d"
    account_scope: str = "all"
    dry_run: Optional[bool] = None
    state_db: Optional[Union[str, Path]] = Path("data/exbot_state.sqlite")
    telemetry_db: Optional[Union[str, Path]] = Path("state/telemetry.db")
    audit_db: Optional[Union[str, Path]] = Path("state/self_audit.db")
    now_ms: Optional[int] = None
    signal_bar_timeframe_ms: int = _SIGNAL_BAR_DEFAULT_TIMEFRAME_MS
    signal_bar_lookup: Optional[Callable[..., Any]] = None
    signal_bar_cache_dir: Optional[Union[str, Path]] = None
    markout_price_lookup: Optional[Callable[[str, int], Optional[Any]]] = None


@dataclass
class ReviewAlert:
    """Structured warning or critical alert emitted by the review engine."""

    level: Literal["WARN", "CRITICAL"]
    section: str
    metric: str
    message: str
    account_id: str = "__global__"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "level": self.level,
            "section": self.section,
            "metric": self.metric,
            "message": self.message,
            "account_id": self.account_id,
        }


@dataclass
class ReviewReport:
    """Complete periodic review report (structured sections, alerts, Markdown, Telegram summary)."""

    window_start_ts_ms: int
    window_end_ts_ms: int
    account_scope: str
    dry_run: Optional[bool]
    sections: Dict[str, Any] = field(default_factory=dict)
    alerts: List[ReviewAlert] = field(default_factory=list)
    markdown: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Return a strictly JSON-serialisable dictionary with zero NaN/Infinity values."""
        payload = {
            "window_start_ts_ms": int(self.window_start_ts_ms),
            "window_end_ts_ms": int(self.window_end_ts_ms),
            "window_start_utc": _fmt_ts_utc(self.window_start_ts_ms),
            "window_end_utc": _fmt_ts_utc(self.window_end_ts_ms),
            "account_scope": str(self.account_scope),
            "dry_run": self.dry_run,
            "warnings_count": sum(1 for a in self.alerts if a.level == "WARN"),
            "criticals_count": sum(1 for a in self.alerts if a.level == "CRITICAL"),
            "alerts": [a.to_dict() for a in self.alerts],
            "sections": self.sections,
        }
        return _sanitize_json(payload)

    def format_telegram_summary(self) -> str:
        """Render a concise Telegram-friendly review digest with KPIs and alerts."""
        crit_cnt = sum(1 for a in self.alerts if a.level == "CRITICAL")
        warn_cnt = sum(1 for a in self.alerts if a.level == "WARN")
        status_badge = "🚨 CRITICAL" if crit_cnt > 0 else ("⚠️ WARN" if warn_cnt > 0 else "✅ OK")

        stab = self.sections.get("stability", {})
        exe = self.sections.get("execution", {})
        mod = self.sections.get("model", {})
        perf = mod.get("performance", {}).get("portfolio", {})
        cost = exe.get("cost_attribution", {})

        dry_label = "ALL" if self.dry_run is None else ("DRY_RUN" if self.dry_run else "LIVE")
        lines = [
            f"📊 实盘定期复盘摘要 [{status_badge}]",
            f"窗口: {_fmt_ts_utc(self.window_start_ts_ms)} ~ {_fmt_ts_utc(self.window_end_ts_ms)}",
            f"范围: account={self.account_scope} | mode={dry_label}",
            f"预警: CRITICAL={crit_cnt}, WARN={warn_cnt}",
            "",
            "1) 系统稳定性:",
            f"  心跳可用率: {_fmt_pct(stab.get('heartbeat_availability_pct'))}"
            f" | Loop P95: {_fmt_ms(stab.get('loop_duration_p95_ms'))}"
            f" | 下单 P95: {_fmt_ms(stab.get('order_latency_p95_ms'))}"
            f" | 429: {stab.get('rate_limit_429_total', 0)}",
            "2) 执行与成本:",
            f"  成交笔数: {exe.get('total_fills', 0)}"
            f" | Post-Only: {_fmt_pct(exe.get('maker_ratio', {}).get('maker_volume_pct'))}"
            f" | 净盈亏: {cost.get('net_realized_pnl', '0')} USDT"
            f" | 成本拖拽: {_fmt_pct(cost.get('cost_drag_pct'))}",
            "3) 模型与风险:",
            f"  窗口收益: {_fmt_pct(perf.get('window_return_pct'))}"
            f" | 最大回撤: {_fmt_pct(perf.get('max_drawdown_pct'))}"
            f" | 胜率: {_fmt_pct(perf.get('win_rate_pct'))}"
            f" | PF: {_fmt_num(perf.get('profit_factor'), 2)}",
        ]
        if self.alerts:
            lines.append("")
            lines.append("重点预警:")
            for alert in self.alerts[:8]:
                icon = "🔴" if alert.level == "CRITICAL" else "🟡"
                lines.append(f"  {icon} [{alert.account_id}] {alert.metric}: {alert.message}")
            if len(self.alerts) > 8:
                lines.append(f"  ... 共 {len(self.alerts)} 条预警，详见完整报告")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pure Math / Decimal / Formatting Helpers
# ---------------------------------------------------------------------------


def _parse_decimal(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    try:
        dec = Decimal(str(value).strip())
    except (InvalidOperation, ValueError, TypeError):
        return None
    return dec if dec.is_finite() else None


def _dec_or_zero(value: Any) -> Decimal:
    dec = _parse_decimal(value)
    return dec if dec is not None else Decimal("0")


def _dec_str(value: Decimal, places: int = 6) -> str:
    """Format Decimal cleanly without scientific notation."""
    if not value.is_finite():
        return "0"
    quant = Decimal("1").scaleb(-places)
    q = value.quantize(quant)
    s = format(q, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _opt_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    clean = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not clean:
        return None
    if len(clean) == 1:
        return float(clean[0])
    k = (len(clean) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(clean[int(k)])
    res = clean[f] * (c - k) + clean[c] * (k - f)
    return float(res) if math.isfinite(res) else None


def _mean(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not clean:
        return None
    res = sum(clean) / len(clean)
    return float(res) if math.isfinite(res) else None


def _round_opt(value: Optional[float], ndigits: int = 4) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), ndigits)


def _fmt_ts_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _fmt_pct(value: Optional[float], digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.{digits}f}%"


def _fmt_ms(value: Optional[float], digits: int = 1) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.{digits}f} ms"


def _fmt_num(value: Optional[float], digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.{digits}f}"


def _sanitize_json(obj: Any) -> Any:
    """Recursively ensure all floats are finite and Decimals become strings."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, Decimal):
        return _dec_str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _normalize_scope(account_scope: Optional[str]) -> Optional[str]:
    if account_scope is None:
        return None
    s = str(account_scope).strip()
    if not s or s.lower() in ("all", "*"):
        return None
    return s


# ---------------------------------------------------------------------------
# Safe Read-Only SQLite Readers
# ---------------------------------------------------------------------------


def _open_readonly_sqlite(db_path: Optional[Union[str, Path]]) -> Optional[sqlite3.Connection]:
    """Open an existing SQLite DB in read-only mode without creating missing files."""
    if db_path is None:
        return None
    raw = str(db_path).strip()
    if not raw or raw == ":memory:":
        return None
    path = Path(raw)
    if not path.is_file():
        return None
    try:
        uri = f"file:{path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn
    except sqlite3.Error:
        try:
            conn = sqlite3.connect(str(path), timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            return conn
        except sqlite3.Error as exc:
            logger.warning("Review engine failed to open SQLite %s: %s", path, exc)
            return None


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    try:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name = ?",
            (table_name,),
        ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    try:
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        return {str(r["name"]) for r in rows}
    except sqlite3.Error:
        return set()


def _safe_query_rows(
    conn: Optional[sqlite3.Connection],
    table: str,
    sql: str,
    params: Sequence[Any],
) -> List[Dict[str, Any]]:
    if conn is None or not _table_exists(conn, table):
        return []
    try:
        rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        logger.warning("Review engine query failed on %s: %s", table, exc)
        return []


def _load_telemetry_data(
    telemetry_db: Optional[Union[str, Path]],
    *,
    start_ts_ms: int,
    end_ts_ms: int,
    account_filter: Optional[str],
    dry_run: Optional[bool],
) -> Dict[str, List[Dict[str, Any]]]:
    data: Dict[str, List[Dict[str, Any]]] = {
        "trade_fills": [],
        "funding_payments": [],
        "daily_account_snapshots": [],
        "regime_allocation_history": [],
        "signal_evaluations": [],
        "system_health_samples": [],
        "exchange_order_pnl": [],
        "account_transfers": [],
        "intent_execution_outcomes": [],
        "fill_markouts": [],
    }
    conn = _open_readonly_sqlite(telemetry_db)
    if conn is None:
        return data

    try:
        dry_int = None if dry_run is None else (1 if dry_run else 0)

        def _build_query(
            table: str,
            time_col: str,
            order_by: str,
            *,
            has_dry_run: bool = True,
            include_global_account: bool = False,
        ) -> List[Dict[str, Any]]:
            clauses = [f"{time_col} >= ?", f"{time_col} <= ?"]
            params: List[Any] = [int(start_ts_ms), int(end_ts_ms)]
            if account_filter is not None:
                if include_global_account:
                    clauses.append("(account_id = ? OR account_id = '__global__')")
                    params.append(account_filter)
                else:
                    clauses.append("account_id = ?")
                    params.append(account_filter)
            if has_dry_run and dry_int is not None:
                clauses.append("dry_run = ?")
                params.append(dry_int)
            sql = f"SELECT * FROM {table} WHERE {' AND '.join(clauses)} ORDER BY {order_by}"
            return _safe_query_rows(conn, table, sql, params)

        data["trade_fills"] = _build_query("trade_fills", "ts_ms", "ts_ms ASC, id ASC")
        data["funding_payments"] = _build_query("funding_payments", "ts_ms", "ts_ms ASC, id ASC")
        data["daily_account_snapshots"] = _build_query(
            "daily_account_snapshots", "ts_ms", "utc_date ASC, ts_ms ASC"
        )
        data["regime_allocation_history"] = _build_query(
            "regime_allocation_history", "ts_ms", "ts_ms ASC, id ASC"
        )
        data["signal_evaluations"] = _build_query(
            "signal_evaluations", "bar_ts_ms", "bar_ts_ms ASC, id ASC"
        )
        data["system_health_samples"] = _build_query(
            "system_health_samples",
            "ts_ms",
            "ts_ms ASC, id ASC",
            has_dry_run=False,
            include_global_account=True,
        )
        if _table_exists(conn, "exchange_order_pnl"):
            data["exchange_order_pnl"] = _build_query(
                "exchange_order_pnl",
                "fetched_ts_ms",
                "fetched_ts_ms ASC, id ASC",
            )
        if _table_exists(conn, "account_transfers"):
            data["account_transfers"] = _build_query(
                "account_transfers",
                "ts_ms",
                "ts_ms ASC, transfer_id ASC",
                has_dry_run=False,
            )
        if _table_exists(conn, "intent_execution_outcomes"):
            data["intent_execution_outcomes"] = _build_query(
                "intent_execution_outcomes",
                "ts_ms",
                "ts_ms ASC, id ASC",
            )
        if _table_exists(conn, "fill_markouts"):
            data["fill_markouts"] = _build_query(
                "fill_markouts",
                "ts_ms",
                "ts_ms ASC, id ASC",
            )
    finally:
        conn.close()

    return data


def _load_audit_events(
    state_db: Optional[Union[str, Path]],
    *,
    start_ts_ms: int,
    end_ts_ms: int,
    account_filter: Optional[str],
    dry_run: Optional[bool],
) -> List[Dict[str, Any]]:
    conn = _open_readonly_sqlite(state_db)
    if conn is None:
        return []
    try:
        if not _table_exists(conn, "audit_events"):
            return []
        cols = _table_columns(conn, "audit_events")
        clauses = ["ts_ms >= ?", "ts_ms <= ?"]
        params: List[Any] = [int(start_ts_ms), int(end_ts_ms)]
        if account_filter is not None and "account_id" in cols:
            clauses.append("(account_id = ? OR account_id = '__runner__' OR account_id = 'default')")
            params.append(account_filter)

        # Optional dry_run filtering via intents join when intents table exists
        if dry_run is not None and _table_exists(conn, "intents"):
            dry_int = 1 if dry_run else 0
            sql = (
                "SELECT ae.* FROM audit_events ae "
                "LEFT JOIN intents i ON ae.intent_id = i.intent_id "
                f"WHERE ae.ts_ms >= ? AND ae.ts_ms <= ? "
                "AND (i.dry_run IS NULL OR i.dry_run = ?)"
            )
            j_params: List[Any] = [int(start_ts_ms), int(end_ts_ms), dry_int]
            if account_filter is not None and "account_id" in cols:
                sql += " AND (ae.account_id = ? OR ae.account_id = '__runner__')"
                j_params.append(account_filter)
            sql += " ORDER BY ae.ts_ms ASC, ae.id ASC"
            return _safe_query_rows(conn, "audit_events", sql, j_params)

        sql = f"SELECT * FROM audit_events WHERE {' AND '.join(clauses)} ORDER BY ts_ms ASC, id ASC"
        return _safe_query_rows(conn, "audit_events", sql, params)
    finally:
        conn.close()


def _load_self_audit_events(
    audit_db: Optional[Union[str, Path]],
    *,
    start_ts_ms: int,
    end_ts_ms: int,
    account_filter: Optional[str],
) -> List[Dict[str, Any]]:
    conn = _open_readonly_sqlite(audit_db)
    if conn is None:
        return []
    try:
        clauses = ["ts_ms >= ?", "ts_ms <= ?"]
        params: List[Any] = [int(start_ts_ms), int(end_ts_ms)]
        if account_filter is not None:
            clauses.append("account_id = ?")
            params.append(account_filter)
        sql = f"SELECT * FROM self_audit_events WHERE {' AND '.join(clauses)} ORDER BY ts_ms ASC, id ASC"
        return _safe_query_rows(conn, "self_audit_events", sql, params)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Section 4.1: System Stability
# ---------------------------------------------------------------------------


def _build_stability_section(
    *,
    health_samples: Sequence[Dict[str, Any]],
    trade_fills: Sequence[Dict[str, Any]],
    audit_events: Sequence[Dict[str, Any]],
    window_ms: int,
    account_scope: str,
    account_filter: Optional[str],
    alerts: List[ReviewAlert],
) -> Dict[str, Any]:
    expected_minutes = max(1, int(round(window_ms / 60_000.0)))

    # 1. Heartbeat availability: prefer __global__ (for scope='all') or target account; dedup by minute bucket
    global_samples = [s for s in health_samples if str(s.get("account_id") or "") == "__global__"]
    if account_filter is not None:
        target_samples = [s for s in health_samples if str(s.get("account_id") or "") == account_filter]
        hb_source = target_samples if target_samples else global_samples
    else:
        hb_source = global_samples if global_samples else list(health_samples)

    minute_buckets = {int(s["ts_ms"]) // 60_000 for s in hb_source if s.get("ts_ms") is not None}
    actual_heartbeat_minutes = len(minute_buckets)
    heartbeat_availability_pct: Optional[float] = None
    if actual_heartbeat_minutes > 0:
        heartbeat_availability_pct = min(100.0, (actual_heartbeat_minutes / expected_minutes) * 100.0)
        if heartbeat_availability_pct < _HEARTBEAT_CRITICAL_PCT:
            alerts.append(
                ReviewAlert(
                    level="CRITICAL",
                    section="stability",
                    metric="heartbeat_availability_pct",
                    message=(
                        f"心跳可用率 {heartbeat_availability_pct:.2f}% < {_HEARTBEAT_CRITICAL_PCT:.1f}% "
                        f"({actual_heartbeat_minutes}/{expected_minutes} min)"
                    ),
                    account_id=account_scope,
                )
            )
        elif heartbeat_availability_pct < _HEARTBEAT_WARN_PCT:
            alerts.append(
                ReviewAlert(
                    level="WARN",
                    section="stability",
                    metric="heartbeat_availability_pct",
                    message=(
                        f"心跳可用率 {heartbeat_availability_pct:.2f}% 低于 {_HEARTBEAT_WARN_PCT:.1f}% "
                        f"({actual_heartbeat_minutes}/{expected_minutes} min)"
                    ),
                    account_id=account_scope,
                )
            )

    # 2. Loop duration P95
    loop_vals = [
        v for v in (_opt_float(s.get("loop_duration_ms")) for s in health_samples) if v is not None
    ]
    loop_p95 = _percentile(loop_vals, 95.0)
    if loop_p95 is not None:
        if loop_p95 > _LOOP_P95_CRITICAL_MS:
            alerts.append(
                ReviewAlert(
                    level="CRITICAL",
                    section="stability",
                    metric="loop_duration_p95_ms",
                    message=f"主循环耗时 P95={loop_p95:.1f}ms > {_LOOP_P95_CRITICAL_MS:.0f}ms",
                    account_id=account_scope,
                )
            )
        elif loop_p95 >= _LOOP_P95_WARN_MS:
            alerts.append(
                ReviewAlert(
                    level="WARN",
                    section="stability",
                    metric="loop_duration_p95_ms",
                    message=f"主循环耗时 P95={loop_p95:.1f}ms 处于预警区间 ({_LOOP_P95_WARN_MS:.0f}~{_LOOP_P95_CRITICAL_MS:.0f}ms)",
                    account_id=account_scope,
                )
            )

    # 3. Reconcile duration P95
    reconcile_vals = [
        v for v in (_opt_float(s.get("reconcile_duration_ms")) for s in health_samples) if v is not None
    ]
    reconcile_p95 = _percentile(reconcile_vals, 95.0)
    if reconcile_p95 is not None:
        if reconcile_p95 > _RECONCILE_P95_CRITICAL_MS:
            alerts.append(
                ReviewAlert(
                    level="CRITICAL",
                    section="stability",
                    metric="reconcile_duration_p95_ms",
                    message=f"对账耗时 P95={reconcile_p95:.1f}ms > {_RECONCILE_P95_CRITICAL_MS:.0f}ms",
                    account_id=account_scope,
                )
            )
        elif reconcile_p95 >= _RECONCILE_P95_WARN_MS:
            alerts.append(
                ReviewAlert(
                    level="WARN",
                    section="stability",
                    metric="reconcile_duration_p95_ms",
                    message=f"对账耗时 P95={reconcile_p95:.1f}ms 处于预警区间 ({_RECONCILE_P95_WARN_MS:.0f}~{_RECONCILE_P95_CRITICAL_MS:.0f}ms)",
                    account_id=account_scope,
                )
            )

    # 4. Order latency P95 (from trade_fills)
    latency_vals = [
        v for v in (_opt_float(f.get("order_latency_ms")) for f in trade_fills) if v is not None
    ]
    order_latency_p95 = _percentile(latency_vals, 95.0)
    if order_latency_p95 is not None:
        if order_latency_p95 > _ORDER_LATENCY_P95_CRITICAL_MS:
            alerts.append(
                ReviewAlert(
                    level="CRITICAL",
                    section="stability",
                    metric="order_latency_p95_ms",
                    message=f"下单延迟 P95={order_latency_p95:.1f}ms > {_ORDER_LATENCY_P95_CRITICAL_MS:.0f}ms",
                    account_id=account_scope,
                )
            )
        elif order_latency_p95 >= _ORDER_LATENCY_P95_WARN_MS:
            alerts.append(
                ReviewAlert(
                    level="WARN",
                    section="stability",
                    metric="order_latency_p95_ms",
                    message=f"下单延迟 P95={order_latency_p95:.1f}ms 处于预警区间 ({_ORDER_LATENCY_P95_WARN_MS:.0f}~{_ORDER_LATENCY_P95_CRITICAL_MS:.0f}ms)",
                    account_id=account_scope,
                )
            )

    # 5. API errors, 429 rate limits, WS reconnects
    api_errors_total = sum(int(s.get("api_errors_delta") or 0) for s in health_samples)
    rate_limit_429_total = sum(int(s.get("rate_limit_429_delta") or 0) for s in health_samples)
    ws_reconnects_total = sum(int(s.get("ws_reconnects_delta") or 0) for s in health_samples)
    cb_open_samples = sum(
        1 for s in health_samples if str(s.get("circuit_breaker_state") or "").lower() == "open"
    )

    if rate_limit_429_total > _RATE_LIMIT_429_CRITICAL:
        alerts.append(
            ReviewAlert(
                level="CRITICAL",
                section="stability",
                metric="rate_limit_429_total",
                message=f"API 限流 (429) 次数={rate_limit_429_total} > {_RATE_LIMIT_429_CRITICAL}",
                account_id=account_scope,
            )
        )
    elif rate_limit_429_total >= _RATE_LIMIT_429_WARN:
        alerts.append(
            ReviewAlert(
                level="WARN",
                section="stability",
                metric="rate_limit_429_total",
                message=f"API 限流 (429) 次数={rate_limit_429_total} (1~{_RATE_LIMIT_429_CRITICAL})",
                account_id=account_scope,
            )
        )

    # 6. Circuit breaker / Missing SL / Orphan position incidents from audit_events
    incident_by_type: Counter[str] = Counter()
    heal_succeeded_count = 0
    heal_failed_count = 0
    detected_count = 0
    for ev in audit_events:
        ev_type = str(ev.get("event_type") or "").strip()
        if ev_type in _SELF_HEAL_FAILED_OR_MANUAL_EVENTS:
            heal_failed_count += 1
            incident_by_type[ev_type] += 1
        elif ev_type in _SELF_HEAL_SUCCEEDED_EVENTS:
            heal_succeeded_count += 1
            incident_by_type[ev_type] += 1
        elif ev_type in _INCIDENT_DETECTED_EVENTS:
            detected_count += 1
            incident_by_type[ev_type] += 1

    if heal_failed_count >= 1:
        alerts.append(
            ReviewAlert(
                level="CRITICAL",
                section="stability",
                metric="incident_self_heal_failed",
                message=f"出现熔断/自愈失败/需人工介入事件 {heal_failed_count} 次",
                account_id=account_scope,
            )
        )
    if heal_succeeded_count >= 1:
        alerts.append(
            ReviewAlert(
                level="WARN",
                section="stability",
                metric="incident_self_heal_succeeded",
                message=f"出现缺止损/孤儿仓/紧急平仓自愈成功事件 {heal_succeeded_count} 次",
                account_id=account_scope,
            )
        )

    # 7. Process RSS memory growth trend
    rss_series = [
        v for v in (_opt_float(s.get("process_rss_mb")) for s in (global_samples or health_samples))
        if v is not None and v > 0.0
    ]
    fd_series = [int(s["open_fds"]) for s in (global_samples or health_samples) if s.get("open_fds") is not None]
    rss_first: Optional[float] = rss_series[0] if rss_series else None
    rss_last: Optional[float] = rss_series[-1] if rss_series else None
    rss_max: Optional[float] = max(rss_series) if rss_series else None
    rss_growth_pct: Optional[float] = None
    if len(rss_series) >= 2 and rss_first is not None and rss_first > 0.0 and rss_last is not None:
        rss_growth_pct = ((rss_last - rss_first) / rss_first) * 100.0
        if rss_growth_pct > _RSS_GROWTH_CRITICAL_PCT:
            alerts.append(
                ReviewAlert(
                    level="CRITICAL",
                    section="stability",
                    metric="process_rss_growth_pct",
                    message=(
                        f"进程内存 RSS 首尾增幅 +{rss_growth_pct:.1f}% > +{_RSS_GROWTH_CRITICAL_PCT:.0f}% "
                        f"({rss_first:.1f}MB -> {rss_last:.1f}MB，疑似内存泄漏)"
                    ),
                    account_id="__global__",
                )
            )
        elif rss_growth_pct >= _RSS_GROWTH_WARN_PCT:
            alerts.append(
                ReviewAlert(
                    level="WARN",
                    section="stability",
                    metric="process_rss_growth_pct",
                    message=(
                        f"进程内存 RSS 首尾增幅 +{rss_growth_pct:.1f}% "
                        f"({rss_first:.1f}MB -> {rss_last:.1f}MB)"
                    ),
                    account_id="__global__",
                )
            )

    return {
        "samples_count": len(health_samples),
        "expected_minutes": expected_minutes,
        "actual_heartbeat_minutes": actual_heartbeat_minutes,
        "heartbeat_availability_pct": _round_opt(heartbeat_availability_pct, 3),
        "loop_duration_p95_ms": _round_opt(loop_p95, 2),
        "loop_duration_avg_ms": _round_opt(_mean(loop_vals), 2),
        "reconcile_duration_p95_ms": _round_opt(reconcile_p95, 2),
        "reconcile_duration_avg_ms": _round_opt(_mean(reconcile_vals), 2),
        "order_latency_p95_ms": _round_opt(order_latency_p95, 2),
        "order_latency_avg_ms": _round_opt(_mean(latency_vals), 2),
        "order_latency_samples": len(latency_vals),
        "api_errors_total": api_errors_total,
        "rate_limit_429_total": rate_limit_429_total,
        "ws_reconnects_total": ws_reconnects_total,
        "circuit_breaker_open_samples": cb_open_samples,
        "incident_events": {
            "self_heal_succeeded_count": heal_succeeded_count,
            "self_heal_failed_or_manual_count": heal_failed_count,
            "detected_count": detected_count,
            "by_event_type": dict(sorted(incident_by_type.items())),
        },
        "process_memory": {
            "first_rss_mb": _round_opt(rss_first, 2),
            "last_rss_mb": _round_opt(rss_last, 2),
            "max_rss_mb": _round_opt(rss_max, 2),
            "rss_growth_pct": _round_opt(rss_growth_pct, 2),
            "max_open_fds": max(fd_series) if fd_series else None,
        },
    }


# ---------------------------------------------------------------------------
# Section 4.2: Execution Quality & Cost Attribution
# ---------------------------------------------------------------------------


def _build_exchange_pnl_reconciliation(
    *,
    exchange_order_pnl: Sequence[Dict[str, Any]],
    alerts: List[ReviewAlert],
    warn_threshold_quote: Decimal = _EXCHANGE_PNL_DIFF_WARN_QUOTE,
    critical_threshold_quote: Decimal = _EXCHANGE_PNL_DIFF_CRITICAL_QUOTE,
) -> Dict[str, Any]:
    """Aggregate exchange-reported order PnL vs local trade_fills net PnL (Module 4 §3.4.1)."""
    orders_count = len(exchange_order_pnl)
    if orders_count == 0:
        return {
            "orders_count": 0,
            "reconciled_count": 0,
            "reported_realized_pnl_quote": "0",
            "reported_fee_quote": "0",
            "reported_funding_quote": "0",
            "reported_net_pnl_quote": "0",
            "local_net_pnl_quote": "0",
            "cumulative_pnl_diff_quote": "0",
            "avg_slippage_bps": None,
            "p95_slippage_bps": None,
            "max_abs_diff_quote": "0",
            "max_diff_order_id": None,
            "max_diff_symbol": None,
            "status": "NO_DATA",
        }

    reconciled_count = 0
    total_reported_realized = Decimal("0")
    total_reported_fee = Decimal("0")
    total_reported_funding = Decimal("0")
    total_reported_net = Decimal("0")
    total_local_net = Decimal("0")
    cumulative_diff = Decimal("0")
    slippage_samples: List[float] = []

    max_abs_diff = Decimal("0")
    max_diff_order_id: Optional[str] = None
    max_diff_symbol: Optional[str] = None
    max_diff_account: Optional[str] = None

    for row in exchange_order_pnl:
        r_real = _dec_or_zero(row.get("reported_realized_pnl"))
        r_fee = _dec_or_zero(row.get("reported_fee_quote"))
        r_fund = _dec_or_zero(row.get("reported_funding_quote"))
        r_net_raw = _parse_decimal(row.get("reported_net_pnl"))
        r_net = r_net_raw if r_net_raw is not None else (r_real - r_fee + r_fund)

        total_reported_realized += r_real
        total_reported_fee += r_fee
        total_reported_funding += r_fund
        total_reported_net += r_net

        slip_f = _opt_float(row.get("slippage_bps"))
        if slip_f is not None:
            slippage_samples.append(slip_f)

        l_net = _parse_decimal(row.get("local_net_pnl"))
        diff = _parse_decimal(row.get("pnl_diff_quote"))
        if diff is None and l_net is not None:
            diff = r_net - l_net

        if l_net is not None:
            total_local_net += l_net
        if diff is not None:
            reconciled_count += 1
            cumulative_diff += diff
            abs_d = abs(diff)
            if abs_d > max_abs_diff or (max_diff_order_id is None and abs_d >= Decimal("0")):
                max_abs_diff = abs_d
                max_diff_order_id = str(row.get("exchange_order_id") or "") or None
                max_diff_symbol = str(row.get("symbol") or "") or None
                max_diff_account = str(row.get("account_id") or "") or None

    abs_cum = abs(cumulative_diff)
    status = "OK"
    if abs_cum > critical_threshold_quote or max_abs_diff > critical_threshold_quote:
        status = "CRITICAL"
        alerts.append(
            ReviewAlert(
                level="CRITICAL",
                section="execution",
                metric="exchange_pnl_reconciliation_diff_quote",
                message=(
                    f"交易所盈亏双轨累计偏差 {_dec_str(cumulative_diff, 4)} USDT "
                    f"(最大单笔偏差 {_dec_str(max_abs_diff, 4)} USDT, 订单 {max_diff_order_id or 'N/A'}) "
                    f"超过 CRITICAL 阈值 {_dec_str(critical_threshold_quote, 2)} USDT"
                ),
                account_id=max_diff_account,
            )
        )
    elif abs_cum > warn_threshold_quote or max_abs_diff > warn_threshold_quote:
        status = "WARN"
        alerts.append(
            ReviewAlert(
                level="WARN",
                section="execution",
                metric="exchange_pnl_reconciliation_diff_quote",
                message=(
                    f"交易所盈亏双轨累计偏差 {_dec_str(cumulative_diff, 4)} USDT "
                    f"(最大单笔偏差 {_dec_str(max_abs_diff, 4)} USDT, 订单 {max_diff_order_id or 'N/A'}) "
                    f"超过 WARN 阈值 {_dec_str(warn_threshold_quote, 2)} USDT"
                ),
                account_id=max_diff_account,
            )
        )

    return {
        "orders_count": orders_count,
        "reconciled_count": reconciled_count,
        "reported_realized_pnl_quote": _dec_str(total_reported_realized, 6),
        "reported_fee_quote": _dec_str(total_reported_fee, 6),
        "reported_funding_quote": _dec_str(total_reported_funding, 6),
        "reported_net_pnl_quote": _dec_str(total_reported_net, 6),
        "local_net_pnl_quote": _dec_str(total_local_net, 6),
        "cumulative_pnl_diff_quote": _dec_str(cumulative_diff, 6),
        "avg_slippage_bps": _round_opt(_mean(slippage_samples), 3),
        "p95_slippage_bps": _round_opt(_percentile(slippage_samples, 95.0), 3),
        "max_abs_diff_quote": _dec_str(max_abs_diff, 6),
        "max_diff_order_id": max_diff_order_id,
        "max_diff_symbol": max_diff_symbol,
        "status": status,
    }



def compute_signal_bar_slippage_bps(
    side: str,
    ref_close: Any,
    fill_price: Any,
) -> Optional[Decimal]:
    """Compute direction-normalized slippage in bps using pure Decimal arithmetic.

    Positive values represent adverse slippage (execution cost); negative values
    represent favorable fills (price improvement):
    - buy:  (fill_price - ref_close) / ref_close * 10000
    - sell: (ref_close - fill_price) / ref_close * 10000
    """
    ref = _parse_decimal(ref_close)
    fill = _parse_decimal(fill_price)
    if ref is None or fill is None or ref <= Decimal("0") or fill <= Decimal("0"):
        return None
    s = str(side or "").strip().lower()
    if s in _BUY_SIDES:
        return ((fill - ref) / ref) * Decimal("10000")
    if s in _SELL_SIDES:
        return ((ref - fill) / ref) * Decimal("10000")
    return None


def _normalize_symbol_key(symbol: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(symbol or "").strip().upper())


def _normalize_ts_ms(raw_ts: Any) -> Optional[int]:
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    try:
        val = int(float(raw_ts))
    except (TypeError, ValueError):
        return None
    if val <= 0:
        return None
    # Heuristic: values < 1e12 are Unix seconds; convert to milliseconds
    if val < 1_000_000_000_000:
        val *= 1_000
    return val


def _extract_bar_close_and_ts(
    raw_bar: Any,
    timeframe_ms: int,
) -> Optional[Tuple[Decimal, int]]:
    """Normalize a bar record into ``(ref_close, bar_close_ts_ms)``."""
    if raw_bar is None:
        return None
    if isinstance(raw_bar, (tuple, list)) and len(raw_bar) == 2 and not isinstance(raw_bar[0], Mapping):
        close_px = _parse_decimal(raw_bar[0])
        close_ts = _normalize_ts_ms(raw_bar[1])
        if close_px is not None and close_px > Decimal("0") and close_ts is not None:
            return (close_px, close_ts)
        return None
    if not isinstance(raw_bar, Mapping):
        return None
    if raw_bar.get("closed") is False:
        return None

    close_px: Optional[Decimal] = None
    for k in ("ref_close", "close", "close_price", "c"):
        if k in raw_bar and raw_bar.get(k) is not None:
            close_px = _parse_decimal(raw_bar.get(k))
            if close_px is not None:
                break
    if close_px is None or close_px <= Decimal("0"):
        return None

    close_ts: Optional[int] = None
    for k in ("bar_close_ts_ms", "close_ts_ms", "close_time_ms", "close_time"):
        if k in raw_bar and raw_bar.get(k) is not None:
            close_ts = _normalize_ts_ms(raw_bar.get(k))
            if close_ts is not None:
                break
    if close_ts is None:
        for k in ("bar_open_ts_ms", "open_ts_ms", "bar_ts_ms", "ts_ms", "ts", "time", "timestamp", "open_time"):
            if k in raw_bar and raw_bar.get(k) is not None:
                open_ts = _normalize_ts_ms(raw_bar.get(k))
                if open_ts is not None:
                    close_ts = open_ts + max(1, int(timeframe_ms))
                    break
    if close_ts is None:
        return None
    return (close_px, close_ts)


def _select_latest_closed_bar(
    indexed_bars: Sequence[Tuple[int, Decimal]],
    fill_ts_ms: int,
) -> Optional[Tuple[Decimal, int]]:
    """Binary-search rightmost bar with ``bar_close_ts_ms <= fill_ts_ms`` (anti-lookahead)."""
    if not indexed_bars:
        return None
    close_ts_list = [item[0] for item in indexed_bars]
    pos = bisect_right(close_ts_list, int(fill_ts_ms)) - 1
    if pos < 0:
        return None
    close_ts, close_px = indexed_bars[pos]
    return (close_px, close_ts)


def _index_bar_records(
    bars: Iterable[Any],
    timeframe_ms: int,
) -> List[Tuple[int, Decimal]]:
    by_ts: Dict[int, Decimal] = {}
    for b in bars:
        parsed = _extract_bar_close_and_ts(b, timeframe_ms)
        if parsed is not None:
            close_px, close_ts = parsed
            by_ts[close_ts] = close_px
    return sorted(by_ts.items(), key=lambda x: x[0])


def _load_local_bar_cache(
    cache_dir: Optional[Union[str, Path]],
    timeframe_ms: int,
) -> Dict[str, List[Tuple[int, Decimal]]]:
    """Load local offline K-line JSON/CSV cache files without any network calls."""
    if cache_dir is None:
        return {}
    root = Path(cache_dir)
    if not root.exists():
        return {}

    tf_label = _TF_MS_TO_LABEL.get(int(timeframe_ms), "4h")
    files: List[Path] = []
    if root.is_file():
        files.append(root)
    elif root.is_dir():
        for ext in ("*.json", "*.csv"):
            files.extend(sorted(root.glob(ext))[:64])

    raw_by_sym: Dict[str, List[Any]] = defaultdict(list)

    def _register_bars(sym_candidates: Sequence[str], rows: Iterable[Any]) -> None:
        keys = set()
        for sc in sym_candidates:
            s_clean = str(sc or "").strip()
            if not s_clean:
                continue
            keys.add(s_clean.upper())
            norm = _normalize_symbol_key(s_clean)
            if norm:
                keys.add(norm)
        if not keys:
            return
        row_list = list(rows)
        for k in keys:
            raw_by_sym[k].extend(row_list)

    for fp in files:
        try:
            suffix = fp.suffix.lower()
            if suffix == ".json":
                payload = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    _register_bars([fp.stem], payload)
                elif isinstance(payload, Mapping):
                    sym_cands: List[str] = []
                    for meta_key in ("metadata", "instrument_spec"):
                        meta = payload.get(meta_key)
                        if isinstance(meta, Mapping):
                            for sk in ("ccxt_symbol", "symbol", "native_symbol"):
                                if meta.get(sk):
                                    sym_cands.append(str(meta[sk]))
                    if payload.get("symbol"):
                        sym_cands.append(str(payload["symbol"]))
                    if not sym_cands:
                        sym_cands.append(fp.stem)

                    klines_obj = payload.get("klines")
                    if isinstance(klines_obj, Mapping):
                        tf_rows = klines_obj.get(tf_label) or klines_obj.get(tf_label.lower())
                        if isinstance(tf_rows, list):
                            _register_bars(sym_cands, tf_rows)
                    elif isinstance(klines_obj, list):
                        _register_bars(sym_cands, klines_obj)
                    elif isinstance(payload.get("bars"), list):
                        _register_bars(sym_cands, payload["bars"])
            elif suffix == ".csv":
                with fp.open("r", encoding="utf-8", newline="") as fh:
                    reader = csv.DictReader(fh)
                    grouped_csv: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                    for row in reader:
                        row_sym = str(row.get("symbol") or fp.stem).strip()
                        grouped_csv[row_sym].append(dict(row))
                    for row_sym, rows in grouped_csv.items():
                        _register_bars([row_sym], rows)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load local signal bar cache %s: %s", fp, exc)

    return {k: _index_bar_records(v, timeframe_ms) for k, v in raw_by_sym.items() if v}


def _index_signal_evaluations_bars(
    signal_evaluations: Sequence[Dict[str, Any]],
    default_timeframe_ms: int,
) -> Dict[str, List[Tuple[int, Decimal]]]:
    """Index closed bars from ``signal_evaluations`` table by symbol (offline)."""
    by_sym: Dict[str, Dict[int, Decimal]] = defaultdict(dict)
    for ev in signal_evaluations:
        sym = str(ev.get("symbol") or "").strip()
        if not sym:
            continue
        close_px = _parse_decimal(ev.get("close_price"))
        open_ts = _normalize_ts_ms(ev.get("bar_ts_ms"))
        if close_px is None or close_px <= Decimal("0") or open_ts is None:
            continue
        tf_ms = default_timeframe_ms
        exec_tf = str(ev.get("exec_timeframe") or "").strip()
        if exec_tf:
            try:
                tf_ms = parse_window_to_ms(exec_tf)
            except ValueError:
                tf_ms = default_timeframe_ms
        close_ts = open_ts + max(1, int(tf_ms))
        for key in (sym.upper(), _normalize_symbol_key(sym)):
            if key:
                by_sym[key][close_ts] = close_px
    return {k: sorted(v.items(), key=lambda x: x[0]) for k, v in by_sym.items()}


def _lookup_bar_from_callback(
    callback: Callable[..., Any],
    *,
    symbol: str,
    fill_ts_ms: int,
    timeframe_ms: int,
) -> Optional[Tuple[Decimal, int]]:
    """Invoke pluggable ``signal_bar_lookup`` with strict anti-lookahead validation."""
    try:
        try:
            raw = callback(symbol, int(fill_ts_ms), int(timeframe_ms))
        except TypeError:
            raw = callback(symbol, int(fill_ts_ms))
    except Exception as exc:  # noqa: BLE001
        logger.warning("signal_bar_lookup failed for %s @ %s: %s", symbol, fill_ts_ms, exc)
        return None

    if raw is None:
        return None
    if isinstance(raw, list) and (not raw or isinstance(raw[0], Mapping)):
        indexed = _index_bar_records(raw, timeframe_ms)
        return _select_latest_closed_bar(indexed, fill_ts_ms)
    parsed = _extract_bar_close_and_ts(raw, timeframe_ms)
    if parsed is None:
        return None
    close_px, close_ts = parsed
    # Strict anti-lookahead guard: never accept a future bar
    if close_ts > int(fill_ts_ms):
        return None
    return (close_px, close_ts)


def _lookup_bar_from_fill_fallback(
    fill: Mapping[str, Any],
    *,
    fill_ts_ms: int,
    timeframe_ms: int,
) -> Optional[Tuple[Decimal, Optional[int]]]:
    """Reuse existing ``trade_fills.ref_price`` (and optional bar close ts in ``extra_json``)."""
    ref_px = _parse_decimal(fill.get("ref_price"))
    if ref_px is None or ref_px <= Decimal("0"):
        return None
    bar_close_ts: Optional[int] = None
    raw_extra = fill.get("extra_json")
    if raw_extra:
        try:
            extra = json.loads(raw_extra) if isinstance(raw_extra, str) else raw_extra
            if isinstance(extra, Mapping):
                for k in ("signal_bar_close_ts_ms", "bar_close_ts_ms", "close_ts_ms"):
                    if extra.get(k) is not None:
                        cand = _normalize_ts_ms(extra.get(k))
                        if cand is not None and cand <= int(fill_ts_ms):
                            bar_close_ts = cand
                            break
                if bar_close_ts is None:
                    for k in ("signal_bar_ts_ms", "bar_ts_ms", "bar_open_ts_ms"):
                        if extra.get(k) is not None:
                            open_ts = _normalize_ts_ms(extra.get(k))
                            if open_ts is not None:
                                cand = open_ts + max(1, int(timeframe_ms))
                                if cand <= int(fill_ts_ms):
                                    bar_close_ts = cand
                                    break
        except Exception:  # noqa: BLE001
            pass
    return (ref_px, bar_close_ts)


def _build_signal_bar_deviation(
    *,
    trade_fills: Sequence[Dict[str, Any]],
    signal_evaluations: Sequence[Dict[str, Any]],
    alerts: List[ReviewAlert],
    account_scope: str = "all",
    timeframe_ms: int = _SIGNAL_BAR_DEFAULT_TIMEFRAME_MS,
    bar_lookup: Optional[Callable[..., Any]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    slippage_p95_warn_bps: float = _SIGNAL_DEV_SLIPPAGE_P95_WARN_BPS,
    slippage_p95_critical_bps: float = _SIGNAL_DEV_SLIPPAGE_P95_CRITICAL_BPS,
    latency_p95_warn_sec: float = _SIGNAL_DEV_LATENCY_P95_WARN_SEC,
    latency_p95_critical_sec: float = _SIGNAL_DEV_LATENCY_P95_CRITICAL_SEC,
) -> Dict[str, Any]:
    """Compare live fills against the most recent closed signal K-line bar (offline-only)."""
    eff_tf_ms = max(1, int(timeframe_ms or _SIGNAL_BAR_DEFAULT_TIMEFRAME_MS))
    total_fills = len(trade_fills)

    local_cache = _load_local_bar_cache(cache_dir, eff_tf_ms) if bar_lookup is None else {}
    eval_index = (
        _index_signal_evaluations_bars(signal_evaluations, eff_tf_ms)
        if bar_lookup is None and signal_evaluations
        else {}
    )

    role_totals: Counter[str] = Counter()
    role_slips: Dict[str, List[float]] = defaultdict(list)
    role_lats: Dict[str, List[float]] = defaultdict(list)

    all_slips: List[float] = []
    all_lats: List[float] = []
    matched_records: List[Dict[str, Any]] = []

    for idx, fill in enumerate(trade_fills):
        role = str(fill.get("fill_role") or "UNKNOWN").strip().upper()
        role_totals[role] += 1

        fill_ts = _normalize_ts_ms(fill.get("ts_ms"))
        fill_price = _parse_decimal(fill.get("fill_price"))
        symbol = str(fill.get("symbol") or "").strip()
        side = str(fill.get("side") or "").strip().lower()
        if fill_ts is None or fill_price is None or fill_price <= Decimal("0") or not symbol:
            continue

        ref_close: Optional[Decimal] = None
        bar_close_ts_ms: Optional[int] = None
        bar_source: Optional[str] = None

        if bar_lookup is not None:
            found = _lookup_bar_from_callback(
                bar_lookup,
                symbol=symbol,
                fill_ts_ms=fill_ts,
                timeframe_ms=eff_tf_ms,
            )
            if found is not None:
                ref_close, bar_close_ts_ms = found
                bar_source = "custom_lookup"
        else:
            sym_keys = (symbol.upper(), _normalize_symbol_key(symbol))
            # 1. Local cache files
            for sk in sym_keys:
                if sk in local_cache:
                    found = _select_latest_closed_bar(local_cache[sk], fill_ts)
                    if found is not None:
                        ref_close, bar_close_ts_ms = found
                        bar_source = "local_cache"
                        break
            # 2. signal_evaluations table (offline telemetry)
            if ref_close is None and eval_index:
                for sk in sym_keys:
                    if sk in eval_index:
                        found = _select_latest_closed_bar(eval_index[sk], fill_ts)
                        if found is not None:
                            ref_close, bar_close_ts_ms = found
                            bar_source = "signal_evaluations"
                            break
            # 3. trade_fills.ref_price fallback
            if ref_close is None:
                fb = _lookup_bar_from_fill_fallback(
                    fill,
                    fill_ts_ms=fill_ts,
                    timeframe_ms=eff_tf_ms,
                )
                if fb is not None:
                    ref_close, bar_close_ts_ms = fb
                    bar_source = "fill_ref_price"

        if ref_close is None:
            continue

        slip_dec = compute_signal_bar_slippage_bps(side, ref_close, fill_price)
        if slip_dec is None:
            continue

        slip_float = float(slip_dec)
        if not math.isfinite(slip_float):
            continue

        latency_ms: Optional[int] = None
        latency_sec: Optional[float] = None
        if bar_close_ts_ms is not None and bar_close_ts_ms <= fill_ts:
            latency_ms = max(0, int(fill_ts) - int(bar_close_ts_ms))
            latency_sec = round(latency_ms / 1000.0, 3)

        all_slips.append(slip_float)
        role_slips[role].append(slip_float)
        if latency_sec is not None:
            all_lats.append(latency_sec)
            role_lats[role].append(latency_sec)

        raw_fill_id = fill.get("id")
        fill_id_token = (
            str(raw_fill_id)
            if raw_fill_id is not None and str(raw_fill_id).strip()
            else str(fill.get("order_id") or idx)
        )
        matched_records.append(
            {
                "evidence_id": f"dev:{fill_id_token}",
                "fill_id": raw_fill_id,
                "order_id": fill.get("order_id"),
                "intent_id": fill.get("intent_id"),
                "account_id": str(fill.get("account_id") or "default"),
                "symbol": symbol,
                "strategy_id": fill.get("strategy_id"),
                "fill_role": role,
                "side": side,
                "fill_ts_ms": int(fill_ts),
                "bar_close_ts_ms": int(bar_close_ts_ms) if bar_close_ts_ms is not None else None,
                "ref_close": _dec_str(ref_close, 8),
                "fill_price": _dec_str(fill_price, 8),
                "slippage_bps": _dec_str(slip_dec, 4),
                "slippage_bps_float": _round_opt(slip_float, 4),
                "latency_ms": latency_ms,
                "latency_sec": latency_sec,
                "source": bar_source,
            }
        )

    matched_fills = len(matched_records)
    coverage_pct: Optional[float] = (
        (matched_fills / total_fills) * 100.0 if total_fills > 0 else None
    )

    ordered_roles = list(CANONICAL_FILL_ROLES) + sorted(
        r for r in role_totals.keys() if r not in CANONICAL_FILL_ROLES
    )
    by_role: Dict[str, Dict[str, Any]] = {}
    for role in ordered_roles:
        r_total = int(role_totals.get(role, 0))
        r_slips = role_slips.get(role, [])
        r_lats = role_lats.get(role, [])
        r_matched = len(r_slips)
        by_role[role] = {
            "total_fills": r_total,
            "matched_fills": r_matched,
            "coverage_pct": _round_opt((r_matched / r_total) * 100.0, 2) if r_total > 0 else None,
            "avg_slippage_bps": _round_opt(_mean(r_slips), 3),
            "p50_slippage_bps": _round_opt(_percentile(r_slips, 50.0), 3),
            "p95_slippage_bps": _round_opt(_percentile(r_slips, 95.0), 3),
            "avg_latency_sec": _round_opt(_mean(r_lats), 3),
            "p95_latency_sec": _round_opt(_percentile(r_lats, 95.0), 3),
        }

    # Sort worst adverse slippage first (highest positive slippage_bps first)
    top_worst = sorted(
        matched_records,
        key=lambda r: (
            -(r["slippage_bps_float"] if r["slippage_bps_float"] is not None else -1e18),
            -(r["latency_ms"] if r["latency_ms"] is not None else -1),
            r["fill_ts_ms"],
        ),
    )[:_SIGNAL_DEV_TOP_WORST_LIMIT]

    avg_slip = _mean(all_slips)
    p50_slip = _percentile(all_slips, 50.0)
    p95_slip = _percentile(all_slips, 95.0)
    avg_lat = _mean(all_lats)
    p95_lat = _percentile(all_lats, 95.0)

    status = "NO_DATA" if matched_fills == 0 else "OK"
    if p95_slip is not None:
        if p95_slip > slippage_p95_critical_bps:
            status = "CRITICAL"
            alerts.append(
                ReviewAlert(
                    level="CRITICAL",
                    section="execution",
                    metric="signal_bar_slippage_p95_bps",
                    message=(
                        f"实盘-信号K线方向归一化滑点 P95={p95_slip:.2f} bps "
                        f"> CRITICAL 阈值 {slippage_p95_critical_bps:.1f} bps "
                        f"(matched={matched_fills}/{total_fills})"
                    ),
                    account_id=account_scope,
                )
            )
        elif p95_slip > slippage_p95_warn_bps:
            status = "WARN"
            alerts.append(
                ReviewAlert(
                    level="WARN",
                    section="execution",
                    metric="signal_bar_slippage_p95_bps",
                    message=(
                        f"实盘-信号K线方向归一化滑点 P95={p95_slip:.2f} bps "
                        f"> WARN 阈值 {slippage_p95_warn_bps:.1f} bps "
                        f"(matched={matched_fills}/{total_fills})"
                    ),
                    account_id=account_scope,
                )
            )

    if p95_lat is not None:
        if p95_lat > latency_p95_critical_sec:
            status = "CRITICAL"
            alerts.append(
                ReviewAlert(
                    level="CRITICAL",
                    section="execution",
                    metric="signal_bar_latency_p95_sec",
                    message=(
                        f"实盘-信号K线执行延迟 P95={p95_lat:.1f}s "
                        f"> CRITICAL 阈值 {latency_p95_critical_sec:.0f}s "
                        f"(严重违背 <5m SLA, n={len(all_lats)})"
                    ),
                    account_id=account_scope,
                )
            )
        elif p95_lat > latency_p95_warn_sec:
            if status != "CRITICAL":
                status = "WARN"
            alerts.append(
                ReviewAlert(
                    level="WARN",
                    section="execution",
                    metric="signal_bar_latency_p95_sec",
                    message=(
                        f"实盘-信号K线执行延迟 P95={p95_lat:.1f}s "
                        f"> {latency_p95_warn_sec:.0f}s (违背 <5m SLA, n={len(all_lats)})"
                    ),
                    account_id=account_scope,
                )
            )

    return {
        "timeframe_ms": eff_tf_ms,
        "total_fills": total_fills,
        "matched_fills": matched_fills,
        "unmatched_fills": total_fills - matched_fills,
        "coverage_pct": _round_opt(coverage_pct, 2),
        "avg_slippage_bps": _round_opt(avg_slip, 3),
        "p50_slippage_bps": _round_opt(p50_slip, 3),
        "p95_slippage_bps": _round_opt(p95_slip, 3),
        "avg_latency_sec": _round_opt(avg_lat, 3),
        "p95_latency_sec": _round_opt(p95_lat, 3),
        "latency_samples": len(all_lats),
        "by_role": by_role,
        "top_worst_deviations": top_worst,
        "status": status,
    }


def _summarize_intent_funnel_bucket(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    submitted = len(records)
    first_order_filled = 0
    chased_filled = 0
    partial_filled = 0
    terminated_unfilled = 0
    expired_canceled = 0
    canceled_or_rejected = 0
    pending_or_untracked = 0
    chase_attempts_vals: List[float] = []

    for r in records:
        cat = str(r.get("category") or "")
        ch = int(r.get("chase_attempts") or 0)
        if cat == "first_order_filled":
            first_order_filled += 1
            chase_attempts_vals.append(float(ch))
        elif cat == "chased_filled":
            chased_filled += 1
            chase_attempts_vals.append(float(ch))
        elif cat == "partial_filled":
            partial_filled += 1
            chase_attempts_vals.append(float(ch))
        elif cat == "entries_terminated_unfilled":
            terminated_unfilled += 1
            chase_attempts_vals.append(float(ch))
        elif cat == "expired_canceled":
            expired_canceled += 1
            chase_attempts_vals.append(float(ch))
        elif cat == "canceled_or_rejected":
            canceled_or_rejected += 1
            chase_attempts_vals.append(float(ch))
        else:
            pending_or_untracked += 1

    filled_total = first_order_filled + chased_filled
    any_filled = filled_total + partial_filled
    missed_total = terminated_unfilled + expired_canceled

    fill_rate_pct: Optional[float] = (any_filled / submitted) * 100.0 if submitted > 0 else None
    first_order_fill_rate_pct: Optional[float] = (
        (first_order_filled / submitted) * 100.0 if submitted > 0 else None
    )
    missed_rate_pct: Optional[float] = (missed_total / submitted) * 100.0 if submitted > 0 else None

    return {
        "submitted_intents": submitted,
        "filled_intents": filled_total,
        "first_order_filled_intents": first_order_filled,
        "chased_filled_intents": chased_filled,
        "partial_filled_intents": partial_filled,
        "entries_terminated_unfilled": terminated_unfilled,
        "expired_canceled": expired_canceled,
        "missed_oob_intents": terminated_unfilled,
        "missed_expired_intents": expired_canceled,
        "missed_intents": missed_total,
        "canceled_or_rejected_intents": canceled_or_rejected,
        "pending_or_untracked_intents": pending_or_untracked,
        "fill_rate_pct": _round_opt(fill_rate_pct, 2),
        "first_order_fill_rate_pct": _round_opt(first_order_fill_rate_pct, 2),
        "missed_rate_pct": _round_opt(missed_rate_pct, 2),
        "avg_chase_attempts": _round_opt(_mean(chase_attempts_vals), 2),
    }


def _build_intent_funnel(
    *,
    intent_execution_outcomes: Sequence[Dict[str, Any]] = (),
    signal_evaluations: Sequence[Dict[str, Any]] = (),
    trade_fills: Sequence[Dict[str, Any]] = (),
    audit_events: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Build intent-level execution funnel (submitted -> first/chased fill -> missed)."""
    # Index explicit outcomes by (account_id, intent_id)
    explicit_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in intent_execution_outcomes:
        iid = str(row.get("intent_id") or "").strip()
        if not iid:
            continue
        acc = str(row.get("account_id") or "default").strip() or "default"
        explicit_by_key[(acc, iid)] = row

    # Collect fallback signals, ENTRY fills, and terminal miss audit events
    eval_meta_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    eval_acc_by_iid: Dict[str, str] = {}
    for ev in signal_evaluations:
        st = str(ev.get("status") or "").strip().lower()
        iid = str(ev.get("intent_id") or "").strip()
        if st != "submitted" or not iid:
            continue
        acc = str(ev.get("account_id") or "default").strip() or "default"
        strat = str(ev.get("strategy_id") or "UNKNOWN").strip() or "UNKNOWN"
        eval_meta_by_key[(acc, iid)] = {"account_id": acc, "strategy_id": strat}
        eval_acc_by_iid.setdefault(iid, acc)

    entry_fills_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    fill_acc_by_iid: Dict[str, str] = {}
    for f in trade_fills:
        if str(f.get("fill_role") or "").strip().upper() != "ENTRY":
            continue
        iid = str(f.get("intent_id") or "").strip()
        if not iid:
            continue
        acc = str(f.get("account_id") or "default").strip() or "default"
        entry_fills_by_key[(acc, iid)].append(f)
        fill_acc_by_iid.setdefault(iid, acc)

    audit_events_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for ev in audit_events:
        ev_type = str(ev.get("event_type") or "").strip()
        if ev_type not in (
            "entries_terminated_unfilled",
            "expired_canceled",
            "entry_chased",
            "entry_chase_failed",
        ):
            continue
        iid = str(ev.get("intent_id") or "").strip()
        if not iid:
            continue
        raw_acc = str(ev.get("account_id") or "").strip()
        if not raw_acc or raw_acc in ("__runner__", "default"):
            acc = eval_acc_by_iid.get(iid) or fill_acc_by_iid.get(iid) or (raw_acc or "default")
        else:
            acc = raw_acc
        audit_events_by_key[(acc, iid)].append(ev)

    all_keys = sorted(
        set(explicit_by_key.keys())
        | set(eval_meta_by_key.keys())
        | set(entry_fills_by_key.keys())
        | set(audit_events_by_key.keys())
    )

    resolved: List[Dict[str, Any]] = []
    explicit_used = 0
    inferred_used = 0

    for acc, iid in all_keys:
        if (acc, iid) in explicit_by_key:
            explicit_used += 1
            row = explicit_by_key[(acc, iid)]
            out = str(row.get("outcome") or "").strip().lower()
            chase_att = max(0, int(row.get("chase_attempts") or 0))
            strat = (
                str(row.get("strategy_id") or "").strip()
                or eval_meta_by_key.get((acc, iid), {}).get("strategy_id")
                or "UNKNOWN"
            )
            if out == "filled":
                cat = "first_order_filled" if chase_att == 0 else "chased_filled"
            elif out == "partial_filled":
                cat = "partial_filled"
            elif out in ("expired_missed", "expired_canceled"):
                cat = "expired_canceled"
            elif out in ("oob_missed", "entries_terminated_unfilled"):
                cat = "entries_terminated_unfilled"
            elif out in ("canceled", "rejected"):
                cat = "canceled_or_rejected"
            else:
                cat = "pending_or_untracked"
            resolved.append(
                {
                    "account_id": acc,
                    "strategy_id": strat,
                    "intent_id": iid,
                    "category": cat,
                    "chase_attempts": chase_att,
                }
            )
            continue

        inferred_used += 1
        fills = entry_fills_by_key.get((acc, iid), [])
        evs = audit_events_by_key.get((acc, iid), [])
        strat = eval_meta_by_key.get((acc, iid), {}).get("strategy_id") or "UNKNOWN"
        if strat == "UNKNOWN" and fills:
            strat = str(fills[0].get("strategy_id") or "UNKNOWN").strip() or "UNKNOWN"

        ev_types = {str(e.get("event_type") or "").strip() for e in evs}
        ev_chased_count = sum(1 for e in evs if str(e.get("event_type") or "").strip() == "entry_chased")

        if fills:
            max_chase = max(int(f.get("chase_attempts") or 0) for f in fills)
            if max_chase == 0 and ev_chased_count > 0:
                max_chase = ev_chased_count
            cat = "first_order_filled" if max_chase == 0 else "chased_filled"
            resolved.append(
                {
                    "account_id": acc,
                    "strategy_id": strat,
                    "intent_id": iid,
                    "category": cat,
                    "chase_attempts": max_chase,
                }
            )
        elif "expired_canceled" in ev_types:
            resolved.append(
                {
                    "account_id": acc,
                    "strategy_id": strat,
                    "intent_id": iid,
                    "category": "expired_canceled",
                    "chase_attempts": ev_chased_count,
                }
            )
        elif "entries_terminated_unfilled" in ev_types:
            resolved.append(
                {
                    "account_id": acc,
                    "strategy_id": strat,
                    "intent_id": iid,
                    "category": "entries_terminated_unfilled",
                    "chase_attempts": ev_chased_count,
                }
            )
        else:
            resolved.append(
                {
                    "account_id": acc,
                    "strategy_id": strat,
                    "intent_id": iid,
                    "category": "pending_or_untracked",
                    "chase_attempts": ev_chased_count,
                }
            )

    if explicit_used > 0 and inferred_used > 0:
        source = "mixed"
    elif explicit_used > 0:
        source = "intent_execution_outcomes"
    elif inferred_used > 0:
        source = "inferred"
    else:
        source = "no_data"

    by_account_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_strategy_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in resolved:
        by_account_groups[rec["account_id"]].append(rec)
        by_strategy_groups[rec["strategy_id"]].append(rec)

    summary = _summarize_intent_funnel_bucket(resolved)
    summary["by_account"] = {
        acc: _summarize_intent_funnel_bucket(recs)
        for acc, recs in sorted(by_account_groups.items())
    }
    summary["by_strategy"] = {
        strat: _summarize_intent_funnel_bucket(recs)
        for strat, recs in sorted(by_strategy_groups.items())
    }
    summary["source"] = source
    return summary


def _summarize_markout_horizon(bps_values: Sequence[Decimal]) -> Dict[str, Any]:
    n = len(bps_values)
    if n == 0:
        return {
            "samples": 0,
            "mean_bps": None,
            "median_bps": None,
            "adverse_count": 0,
            "adverse_ratio_pct": None,
        }
    total = sum(bps_values, Decimal("0"))
    mean_dec = total / Decimal(n)
    ordered = sorted(bps_values)
    if n % 2 == 1:
        median_dec = ordered[n // 2]
    else:
        median_dec = (ordered[n // 2 - 1] + ordered[n // 2]) / Decimal("2")
    adverse_cnt = sum(1 for v in bps_values if v < Decimal("0"))
    adverse_ratio = (Decimal(adverse_cnt) / Decimal(n)) * Decimal("100")
    return {
        "samples": n,
        "mean_bps": _round_opt(float(mean_dec), 3),
        "median_bps": _round_opt(float(median_dec), 3),
        "adverse_count": adverse_cnt,
        "adverse_ratio_pct": _round_opt(float(adverse_ratio), 2),
    }


def _select_bar_at_or_after(
    indexed_bars: Sequence[Tuple[int, Decimal]],
    target_ts_ms: int,
    max_skew_ms: int = 60_000,
) -> Optional[Decimal]:
    """Find bar close price nearest at/after ``target_ts_ms`` within ``max_skew_ms``."""
    if not indexed_bars:
        return None
    ts_list = [item[0] for item in indexed_bars]
    pos = bisect_right(ts_list, int(target_ts_ms) - 1)
    if pos < len(indexed_bars):
        bar_ts, bar_px = indexed_bars[pos]
        if 0 <= (bar_ts - int(target_ts_ms)) <= max_skew_ms:
            return bar_px
    if pos > 0:
        prev_ts, prev_px = indexed_bars[pos - 1]
        if 0 <= (int(target_ts_ms) - prev_ts) <= max_skew_ms:
            return prev_px
    return None


def _build_markout_section(
    *,
    trade_fills: Sequence[Dict[str, Any]],
    fill_markouts: Sequence[Dict[str, Any]] = (),
    markout_price_lookup: Optional[Callable[[str, int], Optional[Any]]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compute direction-normalized 1m/5m post-fill markout (Decimal-only, offline-safe)."""
    persisted_by_key: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}
    for row in fill_markouts:
        key = (
            str(row.get("account_id") or "default"),
            1 if row.get("dry_run") else 0,
            str(row.get("order_id") or ""),
            str(row.get("fill_role") or "ENTRY").strip().upper(),
        )
        persisted_by_key[key] = row

    local_1m_cache = (
        _load_local_bar_cache(cache_dir, _MARKOUT_1M_MS)
        if markout_price_lookup is None and cache_dir is not None
        else {}
    )

    all_1m: List[Decimal] = []
    all_5m: List[Decimal] = []
    entry_1m: List[Decimal] = []
    entry_5m: List[Decimal] = []
    exit_1m: List[Decimal] = []
    exit_5m: List[Decimal] = []

    def _safe_lookup_price(symbol: str, target_ts: int) -> Optional[Decimal]:
        if markout_price_lookup is not None:
            try:
                raw = markout_price_lookup(symbol, int(target_ts))
            except Exception as exc:  # noqa: BLE001
                logger.warning("markout_price_lookup failed for %s @ %s: %s", symbol, target_ts, exc)
                return None
            px = _parse_decimal(raw)
            return px if (px is not None and px > Decimal("0")) else None
        if local_1m_cache:
            for sk in (symbol.upper(), _normalize_symbol_key(symbol)):
                if sk in local_1m_cache:
                    px = _select_bar_at_or_after(local_1m_cache[sk], target_ts)
                    if px is not None and px > Decimal("0"):
                        return px
        return None

    def _record_pair(role: str, bps_1m: Optional[Decimal], bps_5m: Optional[Decimal]) -> None:
        is_entry = role == "ENTRY"
        if bps_1m is not None:
            all_1m.append(bps_1m)
            if is_entry:
                entry_1m.append(bps_1m)
            else:
                exit_1m.append(bps_1m)
        if bps_5m is not None:
            all_5m.append(bps_5m)
            if is_entry:
                entry_5m.append(bps_5m)
            else:
                exit_5m.append(bps_5m)

    if trade_fills:
        for fill in trade_fills:
            role = str(fill.get("fill_role") or "UNKNOWN").strip().upper()
            side = str(fill.get("side") or "").strip().lower()
            symbol = str(fill.get("symbol") or "").strip()
            fill_ts = _normalize_ts_ms(fill.get("ts_ms"))
            fill_px = _parse_decimal(fill.get("fill_price"))
            if not symbol or fill_px is None or fill_px <= Decimal("0"):
                continue

            bps_1m: Optional[Decimal] = None
            bps_5m: Optional[Decimal] = None

            # 1. Pluggable offline lookup (highest priority when injected)
            if markout_price_lookup is not None and fill_ts is not None:
                px_1m = _safe_lookup_price(symbol, fill_ts + _MARKOUT_1M_MS)
                if px_1m is not None:
                    bps_1m = compute_markout_bps(side, fill_px, px_1m)
                px_5m = _safe_lookup_price(symbol, fill_ts + _MARKOUT_5M_MS)
                if px_5m is not None:
                    bps_5m = compute_markout_bps(side, fill_px, px_5m)

            # 2. Persisted fill_markouts table
            if bps_1m is None or bps_5m is None:
                pkey = (
                    str(fill.get("account_id") or "default"),
                    1 if fill.get("dry_run") else 0,
                    str(fill.get("order_id") or ""),
                    role,
                )
                pm = persisted_by_key.get(pkey)
                if pm is not None:
                    if bps_1m is None:
                        bps_1m = _parse_decimal(pm.get("markout_1m_bps"))
                        if bps_1m is None and pm.get("markout_1m_price") is not None:
                            bps_1m = compute_markout_bps(side, fill_px, pm.get("markout_1m_price"))
                    if bps_5m is None:
                        bps_5m = _parse_decimal(pm.get("markout_5m_bps"))
                        if bps_5m is None and pm.get("markout_5m_price") is not None:
                            bps_5m = compute_markout_bps(side, fill_px, pm.get("markout_5m_price"))

            # 3. Inline trade_fills columns
            if bps_1m is None:
                bps_1m = _parse_decimal(fill.get("markout_1m_bps"))
                if bps_1m is None and fill.get("markout_1m_price") is not None:
                    bps_1m = compute_markout_bps(side, fill_px, fill.get("markout_1m_price"))
            if bps_5m is None:
                bps_5m = _parse_decimal(fill.get("markout_5m_bps"))
                if bps_5m is None and fill.get("markout_5m_price") is not None:
                    bps_5m = compute_markout_bps(side, fill_px, fill.get("markout_5m_price"))

            # 4. Local 1m bar cache fallback
            if markout_price_lookup is None and local_1m_cache and fill_ts is not None:
                if bps_1m is None:
                    px_1m = _safe_lookup_price(symbol, fill_ts + _MARKOUT_1M_MS)
                    if px_1m is not None:
                        bps_1m = compute_markout_bps(side, fill_px, px_1m)
                if bps_5m is None:
                    px_5m = _safe_lookup_price(symbol, fill_ts + _MARKOUT_5M_MS)
                    if px_5m is not None:
                        bps_5m = compute_markout_bps(side, fill_px, px_5m)

            _record_pair(role, bps_1m, bps_5m)
    elif fill_markouts:
        for pm in fill_markouts:
            role = str(pm.get("fill_role") or "ENTRY").strip().upper()
            side = str(pm.get("side") or "").strip().lower()
            fill_px = _parse_decimal(pm.get("fill_price"))
            bps_1m = _parse_decimal(pm.get("markout_1m_bps"))
            if bps_1m is None and fill_px is not None and pm.get("markout_1m_price") is not None:
                bps_1m = compute_markout_bps(side, fill_px, pm.get("markout_1m_price"))
            bps_5m = _parse_decimal(pm.get("markout_5m_bps"))
            if bps_5m is None and fill_px is not None and pm.get("markout_5m_price") is not None:
                bps_5m = compute_markout_bps(side, fill_px, pm.get("markout_5m_price"))
            _record_pair(role, bps_1m, bps_5m)

    return {
        "total_fills": len(trade_fills) if trade_fills else len(fill_markouts),
        "markout_1m_bps": _summarize_markout_horizon(all_1m),
        "markout_5m_bps": _summarize_markout_horizon(all_5m),
        "by_role_group": {
            "ENTRY": {
                "markout_1m_bps": _summarize_markout_horizon(entry_1m),
                "markout_5m_bps": _summarize_markout_horizon(entry_5m),
            },
            "EXIT": {
                "markout_1m_bps": _summarize_markout_horizon(exit_1m),
                "markout_5m_bps": _summarize_markout_horizon(exit_5m),
            },
        },
        "status": "OK" if (all_1m or all_5m) else "NO_DATA",
    }


def _build_execution_section(
    *,
    trade_fills: Sequence[Dict[str, Any]],
    funding_payments: Sequence[Dict[str, Any]],
    daily_snapshots: Sequence[Dict[str, Any]],
    audit_events: Sequence[Dict[str, Any]],
    alerts: List[ReviewAlert],
    exchange_order_pnl: Sequence[Dict[str, Any]] = (),
    signal_evaluations: Sequence[Dict[str, Any]] = (),
    account_transfers: Sequence[Dict[str, Any]] = (),
    intent_execution_outcomes: Sequence[Dict[str, Any]] = (),
    fill_markouts: Sequence[Dict[str, Any]] = (),
    account_scope: str = "all",
    signal_bar_timeframe_ms: int = _SIGNAL_BAR_DEFAULT_TIMEFRAME_MS,
    signal_bar_lookup: Optional[Callable[..., Any]] = None,
    signal_bar_cache_dir: Optional[Union[str, Path]] = None,
    markout_price_lookup: Optional[Callable[[str, int], Optional[Any]]] = None,
) -> Dict[str, Any]:
    # 1. Slippage grouped by fill_role
    fills_by_role: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    all_slippages: List[float] = []
    for fill in trade_fills:
        role = str(fill.get("fill_role") or "UNKNOWN").strip().upper()
        fills_by_role[role].append(fill)
        s_bps = _opt_float(fill.get("slippage_bps"))
        if s_bps is not None:
            all_slippages.append(s_bps)

    ordered_roles = list(CANONICAL_FILL_ROLES) + sorted(
        r for r in fills_by_role.keys() if r not in CANONICAL_FILL_ROLES
    )
    slippage_by_role: Dict[str, Dict[str, Any]] = {}
    for role in ordered_roles:
        role_fills = fills_by_role.get(role, [])
        role_slips = [
            v for v in (_opt_float(f.get("slippage_bps")) for f in role_fills) if v is not None
        ]
        slippage_by_role[role] = {
            "count": len(role_fills),
            "slippage_samples": len(role_slips),
            "avg_slippage_bps": _round_opt(_mean(role_slips), 3),
            "p95_slippage_bps": _round_opt(_percentile(role_slips, 95.0), 3),
        }

    # 2. Chase success rate & average retry attempts
    chased_count = 0
    chase_failed_count = 0
    event_attempts: List[float] = []
    for ev in audit_events:
        ev_type = str(ev.get("event_type") or "").strip()
        if ev_type == "entry_chased":
            chased_count += 1
        elif ev_type == "entry_chase_failed":
            chase_failed_count += 1
        else:
            continue
        raw_payload = ev.get("payload_json")
        if raw_payload:
            try:
                p = json.loads(raw_payload) if isinstance(raw_payload, str) else raw_payload
                if isinstance(p, Mapping):
                    att = _opt_float(p.get("attempts", p.get("attempt")))
                    if att is not None and att > 0:
                        event_attempts.append(att)
            except Exception:  # noqa: BLE001
                pass

    chase_total = chased_count + chase_failed_count
    chase_success_rate_pct: Optional[float] = (
        (chased_count / chase_total) * 100.0 if chase_total > 0 else None
    )

    entry_fills = fills_by_role.get("ENTRY", [])
    fill_chase_attempts = [int(f.get("chase_attempts") or 0) for f in entry_fills]
    positive_chase_attempts = [float(a) for a in fill_chase_attempts if a > 0]
    if positive_chase_attempts:
        avg_chase_attempts = _mean(positive_chase_attempts)
    elif event_attempts:
        avg_chase_attempts = _mean(event_attempts)
    elif entry_fills:
        avg_chase_attempts = 0.0
    else:
        avg_chase_attempts = None

    # 3. Post-Only (maker) volume & count ratio
    maker_qty = Decimal("0")
    taker_qty = Decimal("0")
    unknown_qty = Decimal("0")
    maker_count = 0
    taker_count = 0
    unknown_count = 0
    for fill in trade_fills:
        qty = abs(_dec_or_zero(fill.get("qty")))
        mt = str(fill.get("maker_taker") or "unknown").strip().lower()
        if mt == "maker":
            maker_qty += qty
            maker_count += 1
        elif mt == "taker":
            taker_qty += qty
            taker_count += 1
        else:
            unknown_qty += qty
            unknown_count += 1

    total_qty = maker_qty + taker_qty + unknown_qty
    maker_volume_pct: Optional[float] = (
        float((maker_qty / total_qty) * Decimal("100")) if total_qty > Decimal("0") else None
    )
    maker_fill_pct: Optional[float] = (
        (maker_count / len(trade_fills)) * 100.0 if trade_fills else None
    )

    # 4. Cost attribution & cost drag ratio (Decimal-only)
    gross_pnl = Decimal("0")
    total_fee_quote = Decimal("0")
    for fill in trade_fills:
        g = _parse_decimal(fill.get("realized_pnl_gross"))
        if g is not None:
            gross_pnl += g
        f_q = _parse_decimal(fill.get("fee_quote"))
        if f_q is not None:
            total_fee_quote += f_q

    total_funding_quote = Decimal("0")
    for fp in funding_payments:
        pay = _parse_decimal(fp.get("payment_quote"))
        if pay is not None:
            total_funding_quote += pay

    net_cost_quote = total_fee_quote - total_funding_quote
    net_realized_pnl = gross_pnl - total_fee_quote + total_funding_quote
    cost_drag_ratio: Optional[float] = None
    cost_drag_pct: Optional[float] = None
    if abs(gross_pnl) > Decimal("0"):
        cost_drag_ratio = float(net_cost_quote / abs(gross_pnl))
        cost_drag_pct = cost_drag_ratio * 100.0

    # 5. Per-(account_id, dry_run) equity reconciliation
    snaps_by_scope: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for snap in daily_snapshots:
        key = (str(snap.get("account_id") or "default"), 1 if snap.get("dry_run") else 0)
        snaps_by_scope[key].append(snap)

    fills_by_scope: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for fill in trade_fills:
        key = (str(fill.get("account_id") or "default"), 1 if fill.get("dry_run") else 0)
        fills_by_scope[key].append(fill)

    funding_by_scope: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for fp in funding_payments:
        key = (str(fp.get("account_id") or "default"), 1 if fp.get("dry_run") else 0)
        funding_by_scope[key].append(fp)

    transfers_by_account: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for tr in account_transfers:
        transfers_by_account[str(tr.get("account_id") or "default")].append(tr)

    reconciliation_rows: List[Dict[str, Any]] = []
    for (acc_id, dry_int), snaps in sorted(snaps_by_scope.items()):
        ordered_snaps = sorted(snaps, key=lambda r: (str(r.get("utc_date") or ""), int(r.get("ts_ms") or 0)))
        if len(ordered_snaps) < 2:
            reconciliation_rows.append(
                {
                    "account_id": acc_id,
                    "dry_run": bool(dry_int),
                    "snapshots_count": len(ordered_snaps),
                    "status": "INSUFFICIENT_SNAPSHOTS",
                    "discrepancy_pct": None,
                }
            )
            continue

        first_snap = ordered_snaps[0]
        last_snap = ordered_snaps[-1]
        t_start = int(first_snap.get("ts_ms") or 0)
        t_end = int(last_snap.get("ts_ms") or 0)

        start_eq = _dec_or_zero(first_snap.get("equity_quote"))
        end_eq = _dec_or_zero(last_snap.get("equity_quote"))
        equity_delta = end_eq - start_eq

        start_upnl = _dec_or_zero(first_snap.get("unrealized_pnl_quote"))
        end_upnl = _dec_or_zero(last_snap.get("unrealized_pnl_quote"))
        delta_upnl = end_upnl - start_upnl

        scope_gross = Decimal("0")
        scope_fee = Decimal("0")
        for f in fills_by_scope.get((acc_id, dry_int), []):
            f_ts = int(f.get("ts_ms") or 0)
            if t_start < f_ts <= t_end:
                g = _parse_decimal(f.get("realized_pnl_gross"))
                if g is not None:
                    scope_gross += g
                fq = _parse_decimal(f.get("fee_quote"))
                if fq is not None:
                    scope_fee += fq

        scope_funding = Decimal("0")
        for fp in funding_by_scope.get((acc_id, dry_int), []):
            fp_ts = int(fp.get("ts_ms") or 0)
            if t_start < fp_ts <= t_end:
                pay = _parse_decimal(fp.get("payment_quote"))
                if pay is not None:
                    scope_funding += pay

        scope_net_transfer = Decimal("0")
        for tr in transfers_by_account.get(acc_id, []):
            tr_ts = int(tr.get("ts_ms") or 0)
            if t_start < tr_ts <= t_end:
                amt = _parse_decimal(tr.get("amount"))
                if amt is None:
                    continue
                direction = str(tr.get("direction") or "").strip().lower()
                if direction in ("deposit", "in", "transfer_in", "credit"):
                    scope_net_transfer += abs(amt)
                elif direction in ("withdraw", "withdrawal", "out", "transfer_out", "debit"):
                    scope_net_transfer -= abs(amt)
                else:
                    scope_net_transfer += amt

        expected_delta = scope_gross - scope_fee + scope_funding + delta_upnl + scope_net_transfer
        discrepancy_quote = equity_delta - expected_delta

        base_eq = abs(start_eq) if abs(start_eq) > Decimal("0") else abs(end_eq)
        discrepancy_pct: Optional[float]
        if base_eq > Decimal("0"):
            discrepancy_pct = float((abs(discrepancy_quote) / base_eq) * Decimal("100"))
        elif discrepancy_quote == Decimal("0"):
            discrepancy_pct = 0.0
        else:
            discrepancy_pct = None

        status = "OK"
        if discrepancy_pct is not None and discrepancy_pct > _EQUITY_RECON_WARN_PCT:
            status = "WARN"
            alerts.append(
                ReviewAlert(
                    level="WARN",
                    section="execution",
                    metric="equity_reconciliation_discrepancy_pct",
                    message=(
                        f"净值勾稽偏差 {discrepancy_pct:.3f}% > {_EQUITY_RECON_WARN_PCT:.1f}% "
                        f"(ΔEquity={_dec_str(equity_delta, 4)}, 预期={_dec_str(expected_delta, 4)}, "
                        f"差额={_dec_str(discrepancy_quote, 4)} USDT)"
                    ),
                    account_id=acc_id,
                )
            )

        reconciliation_rows.append(
            {
                "account_id": acc_id,
                "dry_run": bool(dry_int),
                "start_date": first_snap.get("utc_date"),
                "end_date": last_snap.get("utc_date"),
                "snapshots_count": len(ordered_snaps),
                "start_equity_quote": _dec_str(start_eq, 6),
                "end_equity_quote": _dec_str(end_eq, 6),
                "equity_delta_quote": _dec_str(equity_delta, 6),
                "realized_gross_quote": _dec_str(scope_gross, 6),
                "fee_quote": _dec_str(scope_fee, 6),
                "funding_quote": _dec_str(scope_funding, 6),
                "net_transfer_quote": _dec_str(scope_net_transfer, 6),
                "delta_unrealized_quote": _dec_str(delta_upnl, 6),
                "expected_delta_quote": _dec_str(expected_delta, 6),
                "discrepancy_quote": _dec_str(discrepancy_quote, 6),
                "discrepancy_pct": _round_opt(discrepancy_pct, 4),
                "status": status,
            }
        )

    return {
        "total_fills": len(trade_fills),
        "avg_slippage_bps": _round_opt(_mean(all_slippages), 3),
        "p95_slippage_bps": _round_opt(_percentile(all_slippages, 95.0), 3),
        "slippage_by_role": slippage_by_role,
        "chase_stats": {
            "chased_count": chased_count,
            "chase_failed_count": chase_failed_count,
            "chase_total": chase_total,
            "chase_success_rate_pct": _round_opt(chase_success_rate_pct, 2),
            "avg_chase_attempts": _round_opt(avg_chase_attempts, 2),
            "avg_chase_attempts_all_entries": _round_opt(
                _mean([float(a) for a in fill_chase_attempts]), 2
            ),
        },
        "maker_ratio": {
            "maker_count": maker_count,
            "taker_count": taker_count,
            "unknown_count": unknown_count,
            "maker_qty": _dec_str(maker_qty, 6),
            "total_qty": _dec_str(total_qty, 6),
            "maker_volume_pct": _round_opt(maker_volume_pct, 2),
            "maker_fill_pct": _round_opt(maker_fill_pct, 2),
        },
        "cost_attribution": {
            "realized_pnl_gross": _dec_str(gross_pnl, 6),
            "total_fee_quote": _dec_str(total_fee_quote, 6),
            "total_funding_quote": _dec_str(total_funding_quote, 6),
            "net_cost_quote": _dec_str(net_cost_quote, 6),
            "net_realized_pnl": _dec_str(net_realized_pnl, 6),
            "cost_drag_ratio": _round_opt(cost_drag_ratio, 4),
            "cost_drag_pct": _round_opt(cost_drag_pct, 2),
        },
        "equity_reconciliation": reconciliation_rows,
        "exchange_pnl_reconciliation": _build_exchange_pnl_reconciliation(
            exchange_order_pnl=exchange_order_pnl,
            alerts=alerts,
        ),
        "signal_bar_deviation": _build_signal_bar_deviation(
            trade_fills=trade_fills,
            signal_evaluations=signal_evaluations,
            alerts=alerts,
            account_scope=account_scope,
            timeframe_ms=signal_bar_timeframe_ms,
            bar_lookup=signal_bar_lookup,
            cache_dir=signal_bar_cache_dir,
        ),
        "intent_funnel": _build_intent_funnel(
            intent_execution_outcomes=intent_execution_outcomes,
            signal_evaluations=signal_evaluations,
            trade_fills=trade_fills,
            audit_events=audit_events,
        ),
        "markout": _build_markout_section(
            trade_fills=trade_fills,
            fill_markouts=fill_markouts,
            markout_price_lookup=markout_price_lookup,
            cache_dir=signal_bar_cache_dir,
        ),
    }


# ---------------------------------------------------------------------------
# Section 4.3: Trading Model, Routing & Self-Audit
# ---------------------------------------------------------------------------


def _compute_trade_metrics(
    trades: Sequence[Tuple[int, Decimal, Decimal, Decimal]],
    *,
    baseline_win_rate_pct: Optional[float] = None,
    funding_quote: Decimal = Decimal("0"),
) -> Dict[str, Any]:
    """Compute win rate, PF, payoff ratio, consecutive losses from ``(ts_ms, net, gross, fee)`` + funding."""
    ordered = sorted(trades, key=lambda x: x[0])
    n = len(ordered)
    if n == 0:
        return {
            "trade_count": 0,
            "wins": 0,
            "losses": 0,
            "breakeven": 0,
            "win_rate_pct": None,
            "baseline_win_rate_pct": baseline_win_rate_pct,
            "profit_factor": None,
            "payoff_ratio": None,
            "max_consecutive_losses": 0,
            "current_consecutive_losses": 0,
            "total_net_pnl": _dec_str(funding_quote, 6) if funding_quote != Decimal("0") else "0",
            "total_gross_pnl": "0",
            "total_fee_quote": "0",
            "total_funding_quote": _dec_str(funding_quote, 6) if funding_quote != Decimal("0") else "0",
        }

    wins = 0
    losses = 0
    breakeven = 0
    gross_win = Decimal("0")
    gross_loss = Decimal("0")
    total_net = Decimal("0")
    total_gross = Decimal("0")
    total_fee = Decimal("0")
    cur_consec = 0
    max_consec = 0

    for _, net_pnl, gross_pnl, fee_q in ordered:
        total_net += net_pnl
        total_gross += gross_pnl
        total_fee += fee_q
        if net_pnl > Decimal("0"):
            wins += 1
            gross_win += net_pnl
            cur_consec = 0
        elif net_pnl < Decimal("0"):
            losses += 1
            gross_loss += abs(net_pnl)
            cur_consec += 1
            if cur_consec > max_consec:
                max_consec = cur_consec
        else:
            breakeven += 1

    total_net_with_funding = total_net + funding_quote
    pf_win = gross_win + (funding_quote if funding_quote > Decimal("0") else Decimal("0"))
    pf_loss = gross_loss + (abs(funding_quote) if funding_quote < Decimal("0") else Decimal("0"))

    win_rate_pct = (wins / n) * 100.0
    profit_factor: Optional[float] = None
    if pf_loss > Decimal("0"):
        profit_factor = float(pf_win / pf_loss)

    payoff_ratio: Optional[float] = None
    if wins > 0 and losses > 0 and gross_loss > Decimal("0"):
        avg_win = gross_win / Decimal(wins)
        avg_loss = gross_loss / Decimal(losses)
        if avg_loss > Decimal("0"):
            payoff_ratio = float(avg_win / avg_loss)

    return {
        "trade_count": n,
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "win_rate_pct": _round_opt(win_rate_pct, 2),
        "baseline_win_rate_pct": baseline_win_rate_pct,
        "profit_factor": _round_opt(profit_factor, 3),
        "payoff_ratio": _round_opt(payoff_ratio, 3),
        "max_consecutive_losses": max_consec,
        "current_consecutive_losses": cur_consec,
        "total_net_pnl": _dec_str(total_net_with_funding, 6),
        "total_gross_pnl": _dec_str(total_gross, 6),
        "total_fee_quote": _dec_str(total_fee, 6),
        "total_funding_quote": _dec_str(funding_quote, 6) if funding_quote != Decimal("0") else "0",
    }


def _compute_equity_curve_metrics(
    daily_snapshots: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute window return, max drawdown, and annualized Sharpe from daily snapshots."""
    if not daily_snapshots:
        return {
            "window_return_pct": None,
            "max_drawdown_pct": None,
            "annualized_sharpe": None,
            "daily_points": 0,
        }

    # Aggregate equity by utc_date across scopes (only if single dry_run or grouped)
    # To avoid distorting returns when multiple accounts exist, sum equity per utc_date
    # for dates where snapshots are present.
    by_date: Dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    reported_dds: List[float] = []
    for snap in daily_snapshots:
        d = str(snap.get("utc_date") or "")
        eq = _parse_decimal(snap.get("equity_quote"))
        if d and eq is not None:
            by_date[d] += eq
        dd = _opt_float(snap.get("drawdown_pct"))
        if dd is not None and dd >= 0.0:
            reported_dds.append(dd)

    ordered_dates = sorted(by_date.keys())
    equities = [by_date[d] for d in ordered_dates]
    n = len(equities)

    window_return_pct: Optional[float] = None
    if n >= 2 and equities[0] > Decimal("0"):
        window_return_pct = float(((equities[-1] - equities[0]) / equities[0]) * Decimal("100"))

    # Peak-to-trough max drawdown over window
    window_max_dd: Optional[float] = None
    peak = Decimal("0")
    max_dd_dec = Decimal("0")
    for eq in equities:
        if eq > peak:
            peak = eq
        if peak > Decimal("0"):
            dd_dec = ((peak - eq) / peak) * Decimal("100")
            if dd_dec > max_dd_dec:
                max_dd_dec = dd_dec
    if n >= 2:
        window_max_dd = float(max_dd_dec)
    elif reported_dds:
        window_max_dd = max(reported_dds)

    if reported_dds and window_max_dd is not None:
        max_drawdown_pct = max(window_max_dd, max(reported_dds))
    else:
        max_drawdown_pct = window_max_dd if window_max_dd is not None else (max(reported_dds) if reported_dds else None)

    # Annualized Sharpe (365 trading days for perpetual futures)
    annualized_sharpe: Optional[float] = None
    if n >= 3:
        daily_returns: List[float] = []
        for idx in range(1, n):
            prev_eq = equities[idx - 1]
            curr_eq = equities[idx]
            if prev_eq > Decimal("0"):
                ret = float((curr_eq - prev_eq) / prev_eq)
                if math.isfinite(ret):
                    daily_returns.append(ret)
        if len(daily_returns) >= 2:
            mean_r = sum(daily_returns) / len(daily_returns)
            var_r = sum((r - mean_r) ** 2 for r in daily_returns) / (len(daily_returns) - 1)
            std_r = math.sqrt(var_r) if var_r > 0.0 else 0.0
            if std_r > 1e-12:
                sharpe = (mean_r / std_r) * math.sqrt(365.0)
                if math.isfinite(sharpe):
                    annualized_sharpe = sharpe

    return {
        "window_return_pct": _round_opt(window_return_pct, 3),
        "max_drawdown_pct": _round_opt(max_drawdown_pct, 3),
        "annualized_sharpe": _round_opt(annualized_sharpe, 3),
        "daily_points": n,
    }


def _allocate_funding_by_strategy(
    funding_payments: Sequence[Dict[str, Any]],
    regime_history: Sequence[Dict[str, Any]],
    known_strategies: Sequence[str],
) -> Tuple[Decimal, Dict[str, Decimal]]:
    """Allocate funding_payments to strategy_id (direct or pro-rata by concurrent strategy weights)."""
    total_funding = Decimal("0")
    by_strategy: Dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    if not funding_payments:
        return total_funding, by_strategy

    # Pre-parse regime_history strategy weights sorted by ts_ms
    parsed_regimes: List[Tuple[int, str, str, Dict[str, Decimal]]] = []
    for r in regime_history:
        raw_w = r.get("strategy_weights_json")
        if not raw_w:
            continue
        try:
            obj = json.loads(raw_w) if isinstance(raw_w, str) else raw_w
        except (TypeError, ValueError):
            continue
        if not isinstance(obj, Mapping):
            continue
        weights: Dict[str, Decimal] = {}
        for sid, val in obj.items():
            d = _parse_decimal(val)
            if d is not None and d > Decimal("0"):
                weights[str(sid).strip()] = d
        if weights:
            parsed_regimes.append(
                (
                    int(r.get("ts_ms") or 0),
                    str(r.get("account_id") or "default"),
                    str(r.get("symbol") or ""),
                    weights,
                )
            )
    parsed_regimes.sort(key=lambda x: x[0])

    def _lookup_weights(ts_ms: int, acc: str, sym: str) -> Optional[Dict[str, Decimal]]:
        # Prefer exact (account_id, symbol) with latest ts <= fp_ts, then account_id, then nearest
        for match_sym in (True, False):
            best_le: Optional[Dict[str, Decimal]] = None
            best_any: Optional[Tuple[int, Dict[str, Decimal]]] = None
            for r_ts, r_acc, r_sym, w_map in parsed_regimes:
                if r_acc != acc:
                    continue
                if match_sym and sym and r_sym and r_sym != sym:
                    continue
                if r_ts <= ts_ms:
                    best_le = w_map
                dist = abs(r_ts - ts_ms)
                if best_any is None or dist < best_any[0]:
                    best_any = (dist, w_map)
            if best_le is not None:
                return best_le
            if best_any is not None:
                return best_any[1]
        return None

    fallback_strats = sorted({s for s in known_strategies if s and s != "UNKNOWN"})

    for fp in funding_payments:
        pay = _parse_decimal(fp.get("payment_quote"))
        if pay is None or pay == Decimal("0"):
            continue
        total_funding += pay
        direct_sid = str(fp.get("strategy_id") or "").strip()
        if direct_sid:
            by_strategy[direct_sid] += pay
            continue
        fp_ts = int(fp.get("ts_ms") or 0)
        fp_acc = str(fp.get("account_id") or "default")
        fp_sym = str(fp.get("symbol") or "")
        w_map = _lookup_weights(fp_ts, fp_acc, fp_sym)
        if w_map:
            total_w = sum(w_map.values(), Decimal("0"))
            if total_w > Decimal("0"):
                items = sorted(w_map.items())
                allocated = Decimal("0")
                for idx, (sid, w) in enumerate(items):
                    if idx == len(items) - 1:
                        share = pay - allocated
                    else:
                        share = pay * (w / total_w)
                        allocated += share
                    by_strategy[sid] += share
                continue
        if fallback_strats:
            n_s = Decimal(len(fallback_strats))
            allocated = Decimal("0")
            for idx, sid in enumerate(fallback_strats):
                if idx == len(fallback_strats) - 1:
                    share = pay - allocated
                else:
                    share = pay / n_s
                    allocated += share
                by_strategy[sid] += share
        else:
            by_strategy["UNALLOCATED"] += pay

    return total_funding, by_strategy


def _build_model_section(
    *,
    trade_fills: Sequence[Dict[str, Any]],
    daily_snapshots: Sequence[Dict[str, Any]],
    regime_history: Sequence[Dict[str, Any]],
    signal_evaluations: Sequence[Dict[str, Any]],
    self_audit_events: Sequence[Dict[str, Any]],
    window_ms: int,
    account_scope: str,
    alerts: List[ReviewAlert],
    funding_payments: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    # 1. Portfolio + per-strategy closed trade performance
    # Group exit fills by (account_id, dry_run, intent_id) so partial TPs don't inflate trade count
    intent_buckets: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    for fill in trade_fills:
        gross = _parse_decimal(fill.get("realized_pnl_gross"))
        net = _parse_decimal(fill.get("realized_pnl_net"))
        if gross is None and net is None:
            continue
        acc = str(fill.get("account_id") or "default")
        dry_int = 1 if fill.get("dry_run") else 0
        intent_id = str(fill.get("intent_id") or f"fill_{fill.get('id', '')}")
        key = (acc, dry_int, intent_id)
        fee_q = _dec_or_zero(fill.get("fee_quote"))
        eff_gross = gross if gross is not None else Decimal("0")
        eff_net = net if net is not None else (eff_gross - fee_q)
        ts_ms = int(fill.get("ts_ms") or 0)
        strat = str(fill.get("strategy_id") or "UNKNOWN").strip() or "UNKNOWN"

        if key not in intent_buckets:
            intent_buckets[key] = {
                "ts_ms": ts_ms,
                "strategy_id": strat,
                "net": eff_net,
                "gross": eff_gross,
                "fee": fee_q,
            }
        else:
            b = intent_buckets[key]
            b["ts_ms"] = max(b["ts_ms"], ts_ms)
            b["net"] += eff_net
            b["gross"] += eff_gross
            b["fee"] += fee_q
            if b["strategy_id"] == "UNKNOWN" and strat != "UNKNOWN":
                b["strategy_id"] = strat

    all_trades: List[Tuple[int, Decimal, Decimal, Decimal]] = []
    trades_by_strategy: Dict[str, List[Tuple[int, Decimal, Decimal, Decimal]]] = defaultdict(list)
    for b in intent_buckets.values():
        tup = (b["ts_ms"], b["net"], b["gross"], b["fee"])
        all_trades.append(tup)
        trades_by_strategy[b["strategy_id"]].append(tup)

    total_funding_quote, funding_by_strategy = _allocate_funding_by_strategy(
        funding_payments,
        regime_history,
        list(trades_by_strategy.keys()),
    )

    eq_metrics = _compute_equity_curve_metrics(daily_snapshots)
    portfolio_perf = {
        **eq_metrics,
        **_compute_trade_metrics(
            all_trades,
            baseline_win_rate_pct=_BASELINE_WIN_RATES_PCT.get("PORTFOLIO"),
            funding_quote=total_funding_quote,
        ),
    }

    by_strategy_perf: Dict[str, Dict[str, Any]] = {}
    all_strat_ids = sorted(set(trades_by_strategy.keys()) | set(funding_by_strategy.keys()))
    for strat_id in all_strat_ids:
        upper_strat = strat_id.upper()
        baseline_wr = _BASELINE_WIN_RATES_PCT.get(upper_strat)
        by_strategy_perf[strat_id] = _compute_trade_metrics(
            trades_by_strategy.get(strat_id, ()),
            baseline_win_rate_pct=baseline_wr,
            funding_quote=funding_by_strategy.get(strat_id, Decimal("0")),
        )

    # 2. Signal evaluations funnel & top 5 block reasons
    total_evals = len(signal_evaluations)
    status_counts: Counter[str] = Counter()
    block_reasons: Counter[str] = Counter()
    blocked_session_count = 0
    for ev in signal_evaluations:
        st = str(ev.get("status") or "unknown").strip() or "unknown"
        status_counts[st] += 1
        if int(ev.get("blocked_session") or 0):
            blocked_session_count += 1
        if st != "submitted":
            detail = str(ev.get("detail") or "").strip()
            reason_key = detail if detail else st
            block_reasons[reason_key] += 1

    status_distribution = {
        st: {
            "count": cnt,
            "pct": round((cnt / total_evals) * 100.0, 2) if total_evals > 0 else 0.0,
        }
        for st, cnt in status_counts.most_common()
    }
    non_submitted_total = sum(block_reasons.values())
    top_block_reasons = [
        {
            "reason": reason,
            "count": cnt,
            "pct": round((cnt / non_submitted_total) * 100.0, 2) if non_submitted_total > 0 else 0.0,
        }
        for reason, cnt in block_reasons.most_common(5)
    ]

    # 3. Regime allocation history: switch count, occupancy, avg min_diag_a
    switch_count = sum(1 for r in regime_history if int(r.get("regime_switched") or 0) == 1)
    regime_counts: Counter[str] = Counter()
    min_diag_vals: List[float] = []
    for r in regime_history:
        reg = r.get("regime")
        if reg is not None and str(reg).strip():
            regime_counts[str(reg).strip()] += 1
        mda = _opt_float(r.get("min_diag_a"))
        if mda is not None:
            min_diag_vals.append(mda)

    total_regime_labeled = sum(regime_counts.values())
    regime_occupancy_pct = {
        reg: {
            "count": cnt,
            "pct": round((cnt / total_regime_labeled) * 100.0, 2) if total_regime_labeled > 0 else 0.0,
        }
        for reg, cnt in regime_counts.most_common()
    }
    avg_min_diag_a = _round_opt(_mean(min_diag_vals), 4)

    window_days = window_ms / 86_400_000.0
    hmm_threshold = _HMM_SWITCH_14D_WARN if window_days <= 14.0 else _HMM_SWITCH_30D_WARN
    if switch_count > hmm_threshold:
        alerts.append(
            ReviewAlert(
                level="WARN",
                section="model",
                metric="hmm_regime_switches",
                message=f"HMM 体制切换 {switch_count} 次 > 阈值 {hmm_threshold} 次（疑似高频抖动）",
                account_id=account_scope,
            )
        )

    # 4. Risk exposure & leverage tier distribution
    margin_ratios = [
        v for v in (_opt_float(s.get("margin_ratio_pct")) for s in daily_snapshots) if v is not None
    ]
    liq_dists = [
        v for v in (_opt_float(s.get("min_liq_distance_pct")) for s in daily_snapshots) if v is not None
    ]
    eff_levs = [
        v for v in (_opt_float(s.get("effective_leverage_max")) for s in daily_snapshots) if v is not None
    ]
    tier_counts: Counter[str] = Counter()
    for s in daily_snapshots:
        tier = s.get("leverage_tier")
        if tier is not None and str(tier).strip():
            tier_counts[str(tier).strip()] += 1
    total_tiers = sum(tier_counts.values())
    leverage_tier_distribution = {
        tier: {
            "count": cnt,
            "pct": round((cnt / total_tiers) * 100.0, 2) if total_tiers > 0 else 0.0,
        }
        for tier, cnt in tier_counts.most_common()
    }

    # 5. Self-audit events L1/L2 summary
    l1_count = 0
    l2_count = 0
    other_audit_count = 0
    by_category: Counter[str] = Counter()
    by_rule_id: Counter[str] = Counter()
    l2_highlights: List[Dict[str, Any]] = []
    for ev in self_audit_events:
        lvl = str(ev.get("level") or "").strip().upper()
        cat = str(ev.get("category") or "UNKNOWN").strip().upper()
        rule = str(ev.get("rule_id") or "UNKNOWN").strip()
        by_category[cat] += 1
        by_rule_id[rule] += 1
        if lvl == "L1_WARN":
            l1_count += 1
        elif lvl == "L2_PROTECT":
            l2_count += 1
            l2_highlights.append(
                {
                    "ts_ms": int(ev.get("ts_ms") or 0),
                    "account_id": str(ev.get("account_id") or "default"),
                    "strategy_id": str(ev.get("strategy_id") or "PORTFOLIO"),
                    "rule_id": rule,
                    "summary": str(ev.get("summary") or ""),
                    "action_taken": str(ev.get("action_taken") or ""),
                }
            )
        else:
            other_audit_count += 1

    if l2_count >= 1:
        alerts.append(
            ReviewAlert(
                level="CRITICAL",
                section="model",
                metric="self_audit_l2_protect",
                message=f"自审计触发 L2_PROTECT 保护事件 {l2_count} 次",
                account_id=account_scope,
            )
        )
    elif l1_count >= 1:
        alerts.append(
            ReviewAlert(
                level="WARN",
                section="model",
                metric="self_audit_l1_warn",
                message=f"自审计触发 L1_WARN 预警事件 {l1_count} 次",
                account_id=account_scope,
            )
        )

    return {
        "performance": {
            "portfolio": portfolio_perf,
            "by_strategy": by_strategy_perf,
        },
        "signal_funnel": {
            "total_evaluations": total_evals,
            "blocked_session_count": blocked_session_count,
            "status_distribution": status_distribution,
            "top_block_reasons": top_block_reasons,
        },
        "regime_routing": {
            "total_records": len(regime_history),
            "switch_count": switch_count,
            "regime_occupancy_pct": regime_occupancy_pct,
            "avg_min_diag_a": avg_min_diag_a,
        },
        "risk_and_leverage": {
            "min_margin_ratio_pct": _round_opt(min(margin_ratios), 2) if margin_ratios else None,
            "min_liq_distance_pct": _round_opt(min(liq_dists), 2) if liq_dists else None,
            "max_effective_leverage": _round_opt(max(eff_levs), 2) if eff_levs else None,
            "leverage_tier_distribution": leverage_tier_distribution,
        },
        "self_audit_summary": {
            "total_events": len(self_audit_events),
            "l1_warn_count": l1_count,
            "l2_protect_count": l2_count,
            "other_count": other_audit_count,
            "by_category": dict(by_category.most_common()),
            "by_rule_id": dict(by_rule_id.most_common()),
            "recent_l2_events": l2_highlights[-10:],
        },
    }


# ---------------------------------------------------------------------------
# P1-2: Empirical Go / No-Go Release Gate
# ---------------------------------------------------------------------------


def _build_go_no_go_section(
    *,
    stability: Mapping[str, Any],
    execution: Mapping[str, Any],
    model: Mapping[str, Any],
    alerts: Sequence[ReviewAlert],
    window_ms: int,
    mode_dry_run: bool,
    trade_fills: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate empirical Go / No-Go gate with hard prerequisites & 4 trigger indicators."""
    window_days = round(window_ms / 86_400_000.0, 2)
    entry_fills_count = sum(
        1 for f in trade_fills if str(f.get("fill_role") or "").strip().upper() == "ENTRY"
    )
    unhealed_incidents = int(
        (stability.get("incident_events") or {}).get("self_heal_failed_or_manual_count") or 0
    )
    sig_dev = execution.get("signal_bar_deviation") or {}
    p95_latency_sec = _opt_float(sig_dev.get("p95_latency_sec"))
    criticals_count = sum(1 for a in alerts if a.level == "CRITICAL")
    warnings_count = sum(1 for a in alerts if a.level == "WARN")

    # --- Hard Prerequisites (5 items; any failure vetoes GO) ---
    prereq_live_30d_pass = (not mode_dry_run) and (window_days >= _GONOGO_MIN_WINDOW_DAYS)
    prereq_entry_pass = entry_fills_count >= _GONOGO_MIN_ENTRY_FILLS
    prereq_incidents_pass = unhealed_incidents == 0
    prereq_criticals_pass = criticals_count == 0
    prereq_latency_pass = (
        True if p95_latency_sec is None else (p95_latency_sec <= _GONOGO_MAX_P95_LATENCY_SEC)
    )

    hard_prerequisites: List[Dict[str, Any]] = [
        {
            "id": "live_30d_window",
            "label": "实盘模式且窗口满 30 天",
            "passed": prereq_live_30d_pass,
            "status": "PASS" if prereq_live_30d_pass else "FAIL",
            "observed": {
                "dry_run": bool(mode_dry_run),
                "window_days": window_days,
            },
            "observed_display": f"{'DRY_RUN' if mode_dry_run else 'LIVE'} / {window_days:.1f}d",
            "threshold": "dry_run=0 且 window >= 30d",
        },
        {
            "id": "min_entry_fills",
            "label": "ENTRY 成交样本数达标",
            "passed": prereq_entry_pass,
            "status": "PASS" if prereq_entry_pass else "FAIL",
            "observed": entry_fills_count,
            "observed_display": f"{entry_fills_count} 笔",
            "threshold": f">= {_GONOGO_MIN_ENTRY_FILLS} 笔",
        },
        {
            "id": "zero_unhealed_incidents",
            "label": "零未自愈事故 / 人工介入事件",
            "passed": prereq_incidents_pass,
            "status": "PASS" if prereq_incidents_pass else "FAIL",
            "observed": unhealed_incidents,
            "observed_display": f"{unhealed_incidents} 次",
            "threshold": "== 0 次",
        },
        {
            "id": "zero_critical_alerts",
            "label": "零 CRITICAL 严重告警",
            "passed": prereq_criticals_pass,
            "status": "PASS" if prereq_criticals_pass else "FAIL",
            "observed": criticals_count,
            "observed_display": f"{criticals_count} 条",
            "threshold": "== 0 条",
        },
        {
            "id": "p95_latency_sla",
            "label": "信号 K 线执行延迟 P95 <= 300s",
            "passed": prereq_latency_pass,
            "status": (
                "NO_DATA"
                if p95_latency_sec is None
                else ("PASS" if prereq_latency_pass else "FAIL")
            ),
            "observed": _round_opt(p95_latency_sec, 2),
            "observed_display": "N/A" if p95_latency_sec is None else f"{p95_latency_sec:.1f}s",
            "threshold": f"<= {_GONOGO_MAX_P95_LATENCY_SEC:.0f}s",
        },
    ]

    failed_prerequisites = [p["id"] for p in hard_prerequisites if not p["passed"]]
    prerequisites_passed = len(failed_prerequisites) == 0

    # --- 4 Empirical Trigger Indicators (hit-count verdict) ---
    p95_slip_bps = _opt_float(sig_dev.get("p95_slippage_bps"))
    trig_slip = p95_slip_bps is not None and p95_slip_bps > _GONOGO_TRIGGER_SLIPPAGE_P95_BPS

    funnel = execution.get("intent_funnel") or {}
    missed_rate_pct = _opt_float(funnel.get("missed_rate_pct"))
    trig_missed = missed_rate_pct is not None and missed_rate_pct > _GONOGO_TRIGGER_MISSED_RATE_PCT

    maker_info = execution.get("maker_ratio") or {}
    maker_pct = _opt_float(maker_info.get("maker_volume_pct"))
    if maker_pct is None:
        maker_pct = _opt_float(maker_info.get("maker_fill_pct"))
    trig_maker = maker_pct is not None and maker_pct < _GONOGO_TRIGGER_MAKER_RATIO_PCT

    markout_info = execution.get("markout") or {}
    m1_mean = _opt_float((markout_info.get("markout_1m_bps") or {}).get("mean_bps"))
    m5_mean = _opt_float((markout_info.get("markout_5m_bps") or {}).get("mean_bps"))
    m1_triggered = m1_mean is not None and m1_mean < _GONOGO_TRIGGER_MARKOUT_MEAN_BPS
    m5_triggered = m5_mean is not None and m5_mean < _GONOGO_TRIGGER_MARKOUT_MEAN_BPS
    trig_markout = m1_triggered or m5_triggered
    available_markouts = [v for v in (m1_mean, m5_mean) if v is not None]
    eff_markout_mean: Optional[float] = min(available_markouts) if available_markouts else None

    if m1_triggered and m5_triggered:
        triggered_horizon: Optional[str] = "1m&5m"
    elif m1_triggered:
        triggered_horizon = "1m"
    elif m5_triggered:
        triggered_horizon = "5m"
    else:
        triggered_horizon = None

    if m1_mean is not None and m5_mean is not None:
        markout_horizon = triggered_horizon or "1m/5m"
        markout_obs_display = f"1m={m1_mean:.2f} bp, 5m={m5_mean:.2f} bp (worst={eff_markout_mean:.2f} bp)"
        if triggered_horizon is not None:
            markout_obs_display += f" [触发: {triggered_horizon}]"
    elif m1_mean is not None:
        markout_horizon = "1m"
        markout_obs_display = f"1m={m1_mean:.2f} bp"
    elif m5_mean is not None:
        markout_horizon = "5m"
        markout_obs_display = f"5m={m5_mean:.2f} bp"
    else:
        markout_horizon = "1m/5m"
        markout_obs_display = "N/A"

    trigger_checks: List[Dict[str, Any]] = [
        {
            "id": "signal_bar_slippage_p95_bps",
            "label": "信号 K 线滑点 P95 (bp)",
            "triggered": trig_slip,
            "passed": not trig_slip,
            "status": (
                "NO_DATA" if p95_slip_bps is None else ("TRIGGERED" if trig_slip else "OK")
            ),
            "observed": _round_opt(p95_slip_bps, 3),
            "observed_display": "N/A" if p95_slip_bps is None else f"{p95_slip_bps:.2f} bp",
            "threshold": f"> {_GONOGO_TRIGGER_SLIPPAGE_P95_BPS:.1f} bp 触发",
        },
        {
            "id": "intent_missed_rate_pct",
            "label": "意图级踏空率 (%)",
            "triggered": trig_missed,
            "passed": not trig_missed,
            "status": (
                "NO_DATA" if missed_rate_pct is None else ("TRIGGERED" if trig_missed else "OK")
            ),
            "observed": _round_opt(missed_rate_pct, 2),
            "observed_display": _fmt_pct(missed_rate_pct),
            "threshold": f"> {_GONOGO_TRIGGER_MISSED_RATE_PCT:.1f}% 触发",
        },
        {
            "id": "maker_fill_ratio_pct",
            "label": "Post-Only (Maker) 占比 (%)",
            "triggered": trig_maker,
            "passed": not trig_maker,
            "status": (
                "NO_DATA" if maker_pct is None else ("TRIGGERED" if trig_maker else "OK")
            ),
            "observed": _round_opt(maker_pct, 2),
            "observed_display": _fmt_pct(maker_pct),
            "threshold": f"< {_GONOGO_TRIGGER_MAKER_RATIO_PCT:.1f}% 触发",
        },
        {
            "id": "markout_adverse_selection_bps",
            "label": f"{markout_horizon} 方向归一化 Markout 均值 (bp)",
            "triggered": trig_markout,
            "passed": not trig_markout,
            "status": (
                "NO_DATA"
                if eff_markout_mean is None
                else ("TRIGGERED" if trig_markout else "OK")
            ),
            "observed": _round_opt(eff_markout_mean, 3),
            "observed_by_horizon": {
                "1m": _round_opt(m1_mean, 3),
                "5m": _round_opt(m5_mean, 3),
            },
            "triggered_horizon": triggered_horizon,
            "observed_display": markout_obs_display,
            "threshold": f"min(1m, 5m) < {_GONOGO_TRIGGER_MARKOUT_MEAN_BPS:.1f} bp 触发",
        },
    ]

    triggered_metrics = [c["id"] for c in trigger_checks if c["triggered"]]
    triggered_count = len(triggered_metrics)

    if not prerequisites_passed:
        verdict = "NO_GO"
        reason = f"前置硬门禁未通过: {', '.join(failed_prerequisites)}"
    elif triggered_count == 0:
        verdict = "GO"
        reason = "全部前置硬门禁通过且 4 项实证触发指标命中 0 项，允许放量。"
    elif triggered_count == 1:
        verdict = "CONDITIONAL"
        reason = f"前置硬门禁通过，命中 1/4 项触发指标 ({triggered_metrics[0]})，需有条件观察或小步调优。"
    else:
        verdict = "NO_GO"
        reason = (
            f"命中 {triggered_count}/4 项实证触发指标 ({', '.join(triggered_metrics)})，"
            "禁止放量，需优先优化执行微结构。"
        )

    return {
        "verdict": verdict,
        "reason": reason,
        "dry_run": bool(mode_dry_run),
        "window_days": window_days,
        "entry_fills_count": entry_fills_count,
        "unhealed_incidents_count": unhealed_incidents,
        "p95_latency_sec": _round_opt(p95_latency_sec, 2),
        "criticals_count": criticals_count,
        "warnings_count": warnings_count,
        "prerequisites_passed": prerequisites_passed,
        "failed_prerequisites": failed_prerequisites,
        "hard_prerequisites": hard_prerequisites,
        "triggered_count": triggered_count,
        "total_trigger_checks": len(trigger_checks),
        "triggered_metrics": triggered_metrics,
        "trigger_checks": trigger_checks,
        "checks": hard_prerequisites + trigger_checks,
    }


# ---------------------------------------------------------------------------
# Markdown Renderer
# ---------------------------------------------------------------------------


def _render_sections_markdown_body(
    *,
    stab: Mapping[str, Any],
    exe: Mapping[str, Any],
    mod: Mapping[str, Any],
    alerts: Sequence[Any],
    go_no_go: Optional[Mapping[str, Any]] = None,
    h_prefix: str = "",
) -> List[str]:
    """Render the 3 review sections (plus optional alerts table) at heading level ``h_prefix``."""
    h2 = f"{h_prefix}##"
    h3 = f"{h_prefix}###"
    lines: List[str] = []

    if isinstance(go_no_go, Mapping):
        verdict = str(go_no_go.get("verdict") or "NO_GO")
        badge = "✅ GO" if verdict == "GO" else ("⚠️ CONDITIONAL" if verdict == "CONDITIONAL" else "🛑 NO_GO")
        lines.extend([
            f"{h2} Go / No-Go 放量实证门禁裁决 (`{verdict}`)",
            "",
            f"- **裁决结论**：**{badge}** | **触发命中**：`{go_no_go.get('triggered_count', 0)}/{go_no_go.get('total_trigger_checks', 4)}` | **说明**：{go_no_go.get('reason', '')}",
            "",
            f"{h3} 前置硬门禁 (`hard_prerequisites`)",
            "",
            "| 门禁项 | 实测值 | 阈值要求 | 状态 |",
            "| :--- | :--- | :--- | :--- |",
        ])
        for item in go_no_go.get("hard_prerequisites") or ():
            lines.append(
                f"| `{item.get('id')}` ({item.get('label')}) | {item.get('observed_display')} | "
                f"{item.get('threshold')} | **{item.get('status')}** |"
            )
        lines.extend([
            "",
            f"{h3} 实证触发指标 (`trigger_checks`)",
            "",
            "| 触发指标 | 实测值 | 触发阈值 | 状态 |",
            "| :--- | :--- | :--- | :--- |",
        ])
        for item in go_no_go.get("trigger_checks") or ():
            lines.append(
                f"| `{item.get('id')}` ({item.get('label')}) | {item.get('observed_display')} | "
                f"{item.get('threshold')} | **{item.get('status')}** |"
            )
        lines.append("")

    if alerts:
        lines.append(f"{h2} 0. 预警与异常摘要")
        lines.append("")
        lines.append("| 级别 | 板块 | 账号 | 指标 | 说明 |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for a in alerts:
            if isinstance(a, Mapping):
                lvl = a.get("level", "")
                sec = a.get("section", "")
                acc = a.get("account_id", "")
                met = a.get("metric", "")
                msg = a.get("message", "")
            else:
                lvl = a.level
                sec = a.section
                acc = a.account_id
                met = a.metric
                msg = a.message
            lines.append(f"| **{lvl}** | `{sec}` | `{acc}` | `{met}` | {msg} |")
        lines.append("")

    # §4.1 Stability
    mem = stab["process_memory"]
    inc = stab["incident_events"]
    lines.extend([
        f"{h2} 1. 系统稳定性板块 (§4.1)",
        "",
        "| 指标项 | 当前值 | 正常基线 | 预警 / 异常阈值 |",
        "| :--- | :--- | :--- | :--- |",
        f"| 心跳可用率 | {_fmt_pct(stab['heartbeat_availability_pct'])} ({stab['actual_heartbeat_minutes']}/{stab['expected_minutes']} min) | >= 99.5% | WARN 98.0%~99.5% / CRITICAL < 98.0% |",
        f"| 主循环耗时 P95 | {_fmt_ms(stab['loop_duration_p95_ms'])} | < 1500 ms | WARN 1500~3000 ms / CRITICAL > 3000 ms |",
        f"| 对账耗时 P95 | {_fmt_ms(stab['reconcile_duration_p95_ms'])} | < 1000 ms | WARN 1000~2500 ms / CRITICAL > 2500 ms |",
        f"| 下单延迟 P95 | {_fmt_ms(stab['order_latency_p95_ms'])} (n={stab['order_latency_samples']}) | < 500 ms | WARN 500~1200 ms / CRITICAL > 1200 ms |",
        f"| API 限流 (429) 次数 | {stab['rate_limit_429_total']} (总 API 错误={stab['api_errors_total']}, WS重连={stab['ws_reconnects_total']}) | 0 | WARN 1~5 / CRITICAL > 5 |",
        f"| 熔断 / 缺止损 / 孤儿仓 | 自愈成功={inc['self_heal_succeeded_count']}, 失败/人工={inc['self_heal_failed_or_manual_count']} | 0 | 自愈>=1 WARN / 失败>=1 CRITICAL |",
        f"| 进程内存 RSS 趋势 | {_fmt_pct(mem['rss_growth_pct'])} ({_fmt_num(mem['first_rss_mb'], 1)} -> {_fmt_num(mem['last_rss_mb'], 1)} MB) | < +15% | WARN +15%~+30% / CRITICAL > +30% |",
        "",
    ])

    # §4.2 Execution & Cost
    chase = exe["chase_stats"]
    maker = exe["maker_ratio"]
    cost = exe["cost_attribution"]
    lines.extend([
        f"{h2} 2. 执行质量与成本归因板块 (§4.2)",
        "",
        f"{h3} 2.1 分角色滑点统计 (bp)",
        "",
        "| 成交角色 (`fill_role`) | 成交笔数 | 有效样本 | 平均滑点 (bp) | P95 滑点 (bp) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for role, stats in exe["slippage_by_role"].items():
        lines.append(
            f"| `{role}` | {stats['count']} | {stats['slippage_samples']} | "
            f"{_fmt_num(stats['avg_slippage_bps'], 2)} | {_fmt_num(stats['p95_slippage_bps'], 2)} |"
        )
    lines.extend([
        "",
        f"{h3} 2.2 追单、挂单占比与成本拖拽",
        "",
        f"- **追单统计**：成功 `{chase['chased_count']}` / 失败 `{chase['chase_failed_count']}`，"
        f"成功率 `{_fmt_pct(chase['chase_success_rate_pct'])}`，平均重试次数 `{_fmt_num(chase['avg_chase_attempts'], 2)}`",
        f"- **Post-Only (Maker) 占比**：成交量占比 `{_fmt_pct(maker['maker_volume_pct'])}`"
        f"（笔数占比 `{_fmt_pct(maker['maker_fill_pct'])}`，maker={maker['maker_count']} / taker={maker['taker_count']} / unknown={maker['unknown_count']}）",
        f"- **成本归因**：毛盈亏 `{cost['realized_pnl_gross']} USDT`，手续费 `{cost['total_fee_quote']} USDT`，"
        f"Funding `{cost['total_funding_quote']} USDT`，净实现盈亏 `{cost['net_realized_pnl']} USDT`，"
        f"交易成本拖拽比 `{_fmt_pct(cost['cost_drag_pct'])}`",
        "",
        f"{h3} 2.3 账户级净值勾稽核对",
        "",
    ])
    recon_rows = exe["equity_reconciliation"]
    if recon_rows:
        lines.append("| 账号 | 模式 | 首尾权益差 | 理论变动 (毛利-费+Funding+Δ浮盈) | 偏差额 | 偏差率 | 状态 |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
        for r in recon_rows:
            mode_s = "DRY_RUN" if r["dry_run"] else "LIVE"
            if r["status"] == "INSUFFICIENT_SNAPSHOTS":
                lines.append(f"| `{r['account_id']}` | `{mode_s}` | N/A | N/A | N/A | N/A | 快照不足 ({r['snapshots_count']}) |")
            else:
                lines.append(
                    f"| `{r['account_id']}` | `{mode_s}` | {r['equity_delta_quote']} | "
                    f"{r['expected_delta_quote']} | {r['discrepancy_quote']} | "
                    f"{_fmt_pct(r['discrepancy_pct'], 3)} | **{r['status']}** |"
                )
    else:
        lines.append("- 当前窗口内无 `daily_account_snapshots` 记录，跳过净值勾稽。")
    lines.append("")

    ex_recon = exe.get("exchange_pnl_reconciliation")
    if isinstance(ex_recon, Mapping):
        lines.extend([
            f"{h3} 2.4 交易所盈亏双轨核对 (`exchange_order_pnl`)",
            "",
        ])
        if int(ex_recon.get("orders_count") or 0) > 0:
            lines.append(
                f"- **核对笔数**：`{ex_recon['reconciled_count']}/{ex_recon['orders_count']}` | "
                f"**状态**：`{ex_recon['status']}` | "
                f"**交易所净盈亏**：`{ex_recon['reported_net_pnl_quote']} USDT` | "
                f"**本地净盈亏**：`{ex_recon['local_net_pnl_quote']} USDT` | "
                f"**累计偏差**：`{ex_recon['cumulative_pnl_diff_quote']} USDT`"
            )
            lines.append(
                f"- **归因拆解**：已实现盈亏 `{ex_recon['reported_realized_pnl_quote']} USDT`，"
                f"手续费 `{ex_recon['reported_fee_quote']} USDT`，"
                f"资金费率 `{ex_recon['reported_funding_quote']} USDT`，"
                f"平均/P95 滑点 `{_fmt_num(ex_recon.get('avg_slippage_bps'), 2)} / {_fmt_num(ex_recon.get('p95_slippage_bps'), 2)} bp`，"
                f"最大单笔偏差 `{ex_recon['max_abs_diff_quote']} USDT` (订单 `{ex_recon.get('max_diff_order_id') or 'N/A'}`)"
            )
        else:
            lines.append("- 当前窗口内无 `exchange_order_pnl` 记录，跳过双轨核对。")
        lines.append("")

    sig_dev = exe.get("signal_bar_deviation")
    if isinstance(sig_dev, Mapping):
        lines.extend([
            f"{h3} 2.5 实盘-信号 K 线偏差归因 (`signal_bar_deviation`)",
            "",
        ])
        matched_cnt = int(sig_dev.get("matched_fills") or 0)
        total_cnt = int(sig_dev.get("total_fills") or 0)
        if matched_cnt > 0:
            lines.append(
                f"- **匹配覆盖**：`{matched_cnt}/{total_cnt}` ({_fmt_pct(sig_dev.get('coverage_pct'))}) | "
                f"**状态**：`{sig_dev.get('status', 'OK')}` | "
                f"**方向归一化滑点 Avg/P50/P95**：`{_fmt_num(sig_dev.get('avg_slippage_bps'), 2)} / "
                f"{_fmt_num(sig_dev.get('p50_slippage_bps'), 2)} / {_fmt_num(sig_dev.get('p95_slippage_bps'), 2)} bp` | "
                f"**执行延迟 Avg/P95**：`{_fmt_num(sig_dev.get('avg_latency_sec'), 1)} / {_fmt_num(sig_dev.get('p95_latency_sec'), 1)} s`"
            )
            top_worst = sig_dev.get("top_worst_deviations") or []
            if top_worst:
                lines.append("")
                lines.append("| 证据 ID | 标的 | 角色 | 方向 | 信号收盘价 | 成交价 | 滑点 (bp) | 延迟 (s) |")
                lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
                for item in top_worst[:5]:
                    lat_s = _fmt_num(item.get("latency_sec"), 1)
                    lines.append(
                        f"| `{item.get('evidence_id')}` | `{item.get('symbol')}` | `{item.get('fill_role')}` | "
                        f"`{item.get('side')}` | {item.get('ref_close')} | {item.get('fill_price')} | "
                        f"{item.get('slippage_bps')} | {lat_s} |"
                    )
        else:
            lines.append(f"- 当前窗口内无匹配信号 K 线记录（`matched=0/{total_cnt}`），跳过偏差归因。")
        lines.append("")

    intent_funnel = exe.get("intent_funnel")
    if isinstance(intent_funnel, Mapping):
        lines.extend([
            f"{h3} 2.6 意图级执行漏斗与踏空率 (`intent_funnel`)",
            "",
        ])
        sub_cnt = int(intent_funnel.get("submitted_intents") or 0)
        if sub_cnt > 0:
            lines.append(
                f"- **意图汇总**：提交 `{sub_cnt}` | 首单成 `{intent_funnel.get('first_order_filled_intents', 0)}` | "
                f"追单成 `{intent_funnel.get('chased_filled_intents', 0)}` | "
                f"部分成 `{intent_funnel.get('partial_filled_intents', 0)}` | "
                f"越界/未成终止 (`entries_terminated_unfilled`) `{intent_funnel.get('entries_terminated_unfilled', 0)}` | "
                f"超时撤单 (`expired_canceled`) `{intent_funnel.get('expired_canceled', 0)}`"
            )
            lines.append(
                f"- **成交与踏空率**：意图成交率 `{_fmt_pct(intent_funnel.get('fill_rate_pct'))}` | "
                f"首单成交率 `{_fmt_pct(intent_funnel.get('first_order_fill_rate_pct'))}` | "
                f"意图踏空率 `{_fmt_pct(intent_funnel.get('missed_rate_pct'))}` | "
                f"平均追价次数 `{_fmt_num(intent_funnel.get('avg_chase_attempts'), 2)}`"
            )
        else:
            lines.append("- 当前窗口内无意图执行漏斗记录。")
        lines.append("")

    markout = exe.get("markout")
    if isinstance(markout, Mapping):
        lines.extend([
            f"{h3} 2.7 离线 1m / 5m 方向归一化 Markout (`markout`)",
            "",
        ])
        m1 = markout.get("markout_1m_bps") or {}
        m5 = markout.get("markout_5m_bps") or {}
        if int(m1.get("samples") or 0) > 0 or int(m5.get("samples") or 0) > 0:
            lines.extend([
                "| 窗口 | 样本数 | 均值 (bp) | 中位数 (bp) | 逆向选择占比 (<0) |",
                "| :--- | ---: | ---: | ---: | ---: |",
                f"| `1m` | {m1.get('samples', 0)} | {_fmt_num(m1.get('mean_bps'), 2)} | {_fmt_num(m1.get('median_bps'), 2)} | {_fmt_pct(m1.get('adverse_ratio_pct'))} |",
                f"| `5m` | {m5.get('samples', 0)} | {_fmt_num(m5.get('mean_bps'), 2)} | {_fmt_num(m5.get('median_bps'), 2)} | {_fmt_pct(m5.get('adverse_ratio_pct'))} |",
            ])
        else:
            lines.append("- 当前窗口内无离线 1m/5m Markout 参考价数据（`N/A`）。")
        lines.append("")

    # §4.3 Model & Routing
    port = mod["performance"]["portfolio"]
    by_strat = mod["performance"]["by_strategy"]
    funnel = mod["signal_funnel"]
    regime = mod["regime_routing"]
    risk = mod["risk_and_leverage"]
    sa = mod["self_audit_summary"]

    lines.extend([
        f"{h2} 3. 交易模型与路由板块 (§4.3)",
        "",
        f"{h3} 3.1 组合与分策略绩效",
        "",
        f"- **组合窗口收益**：`{_fmt_pct(port['window_return_pct'])}` | **最大回撤**：`{_fmt_pct(port['max_drawdown_pct'])}` | "
        f"**年化夏普**：`{_fmt_num(port['annualized_sharpe'], 2)}`",
        "",
        "| 范围 / 策略 | 交易笔数 | 胜率 (基线) | PF | 盈亏比 | 最大/当前连亏 | 净盈亏 (USDT) |",
        "| :--- | ---: | :--- | ---: | ---: | :--- | ---: |",
        f"| **PORTFOLIO** | {port['trade_count']} | {_fmt_pct(port['win_rate_pct'])} ({_fmt_pct(port['baseline_win_rate_pct'], 1)}) | "
        f"{_fmt_num(port['profit_factor'], 2)} | {_fmt_num(port['payoff_ratio'], 2)} | "
        f"{port['max_consecutive_losses']} / {port['current_consecutive_losses']} | {port['total_net_pnl']} |",
    ])
    for strat_id, sp in by_strat.items():
        base_s = f" ({_fmt_pct(sp['baseline_win_rate_pct'], 1)})" if sp["baseline_win_rate_pct"] is not None else ""
        lines.append(
            f"| `{strat_id}` | {sp['trade_count']} | {_fmt_pct(sp['win_rate_pct'])}{base_s} | "
            f"{_fmt_num(sp['profit_factor'], 2)} | {_fmt_num(sp['payoff_ratio'], 2)} | "
            f"{sp['max_consecutive_losses']} / {sp['current_consecutive_losses']} | {sp['total_net_pnl']} |"
        )

    lines.extend([
        "",
        f"{h3} 3.2 信号评估漏斗 (`signal_evaluations`)",
        "",
        f"- 总评估次数：`{funnel['total_evaluations']}`（时段拦截 `blocked_session={funnel['blocked_session_count']}`）",
    ])
    if funnel["status_distribution"]:
        dist_s = ", ".join(
            f"`{st}`={info['count']} ({info['pct']:.1f}%)"
            for st, info in funnel["status_distribution"].items()
        )
        lines.append(f"- 状态分布：{dist_s}")
    if funnel["top_block_reasons"]:
        top_s = ", ".join(
            f"`{item['reason']}`={item['count']} ({item['pct']:.1f}%)"
            for item in funnel["top_block_reasons"]
        )
        lines.append(f"- 拦截/未成交原因 Top 5：{top_s}")

    lines.extend([
        "",
        f"{h3} 3.3 体制识别与风险敞口",
        "",
        f"- **HMM 体制路由**：记录数 `{regime['total_records']}`，切换次数 `{regime['switch_count']}`，"
        f"平均 `min_diag_a`=`{_fmt_num(regime['avg_min_diag_a'], 4)}`",
    ])
    if regime["regime_occupancy_pct"]:
        occ_s = ", ".join(
            f"`{reg}`={info['pct']:.1f}% ({info['count']})"
            for reg, info in regime["regime_occupancy_pct"].items()
        )
        lines.append(f"- **Regime 驻留占比**：{occ_s}")
    lines.append(
        f"- **保证金与杠杆**：最低 `margin_ratio_pct`=`{_fmt_pct(risk['min_margin_ratio_pct'])}`，"
        f"最小 `min_liq_distance_pct`=`{_fmt_pct(risk['min_liq_distance_pct'])}`，"
        f"最大有效杠杆=`{_fmt_num(risk['max_effective_leverage'], 2)}x`"
    )
    if risk["leverage_tier_distribution"]:
        tier_s = ", ".join(
            f"`{t}`={info['count']} ({info['pct']:.1f}%)"
            for t, info in risk["leverage_tier_distribution"].items()
        )
        lines.append(f"- **杠杆挡位分布**：{tier_s}")

    lines.extend([
        "",
        f"{h3} 3.4 自审计事件汇总 (`self_audit_events`)",
        "",
        f"- 总事件数：`{sa['total_events']}` | `L1_WARN`=`{sa['l1_warn_count']}` | `L2_PROTECT`=`{sa['l2_protect_count']}`",
    ])
    if sa["by_rule_id"]:
        rules_s = ", ".join(f"`{r}`={c}" for r, c in list(sa["by_rule_id"].items())[:8])
        lines.append(f"- 规则分布：{rules_s}")
    lines.append("")
    return lines


def _render_markdown(
    *,
    window: str,
    window_start_ts_ms: int,
    window_end_ts_ms: int,
    account_scope: str,
    dry_run: Optional[bool],
    sections: Mapping[str, Any],
    alerts: Sequence[ReviewAlert],
) -> str:
    crit_cnt = sum(1 for a in alerts if a.level == "CRITICAL")
    warn_cnt = sum(1 for a in alerts if a.level == "WARN")
    by_dry_run = sections.get("by_dry_run") if isinstance(sections.get("by_dry_run"), Mapping) else None
    is_multi_mode = bool(dry_run is None and by_dry_run and len(by_dry_run) > 1)
    dry_label = (
        "ALL (live / sandbox 独立分区)"
        if is_multi_mode
        else ("ALL (grouped)" if dry_run is None else ("DRY_RUN" if dry_run else "LIVE"))
    )

    lines: List[str] = [
        f"# 实盘自动化定期复盘报告（窗口：{window}）",
        "",
        f"- **统计窗口**：`{_fmt_ts_utc(window_start_ts_ms)}` ~ `{_fmt_ts_utc(window_end_ts_ms)}`",
        f"- **账号范围**：`{account_scope}` | **运行模式**：`{dry_label}`",
        f"- **预警统计**：`CRITICAL={crit_cnt}` / `WARN={warn_cnt}`",
        "",
    ]

    if is_multi_mode and by_dry_run is not None:
        for mode_key, mode_title in (("live", "LIVE（实盘模式）"), ("sandbox", "SANDBOX（模拟盘模式）")):
            mode_sec = by_dry_run.get(mode_key)
            if not isinstance(mode_sec, Mapping):
                continue
            lines.append(f"## 模式分区：{mode_title}")
            lines.append("")
            lines.extend(
                _render_sections_markdown_body(
                    stab=mode_sec["stability"],
                    exe=mode_sec["execution"],
                    mod=mode_sec["model"],
                    alerts=mode_sec.get("alerts") or (),
                    go_no_go=mode_sec.get("go_no_go"),
                    h_prefix="#",
                )
            )
    else:
        lines.extend(
            _render_sections_markdown_body(
                stab=sections["stability"],
                exe=sections["execution"],
                mod=sections["model"],
                alerts=alerts,
                go_no_go=sections.get("go_no_go"),
                h_prefix="",
            )
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

_DRY_RUN_SCOPED_TABLES: Tuple[str, ...] = (
    "trade_fills",
    "funding_payments",
    "daily_account_snapshots",
    "regime_allocation_history",
    "signal_evaluations",
    "exchange_order_pnl",
    "intent_execution_outcomes",
    "fill_markouts",
)


def _detect_present_dry_runs(telemetry: Mapping[str, List[Dict[str, Any]]]) -> List[bool]:
    present: set[bool] = set()
    for tbl in _DRY_RUN_SCOPED_TABLES:
        for row in telemetry.get(tbl, ()):
            raw = row.get("dry_run")
            if raw is not None:
                try:
                    present.add(bool(int(raw)))
                except (TypeError, ValueError):
                    present.add(bool(raw))
    return [m for m in (False, True) if m in present]


def _filter_telemetry_by_dry_run(
    telemetry: Mapping[str, List[Dict[str, Any]]],
    dry_run_val: bool,
) -> Dict[str, List[Dict[str, Any]]]:
    target = 1 if dry_run_val else 0
    filtered: Dict[str, List[Dict[str, Any]]] = {
        "system_health_samples": list(telemetry.get("system_health_samples", ())),
        "account_transfers": list(telemetry.get("account_transfers", ())),
    }
    for tbl in _DRY_RUN_SCOPED_TABLES:
        rows = []
        for r in telemetry.get(tbl, ()):
            raw = r.get("dry_run")
            if raw is None:
                continue
            try:
                if int(raw) == target:
                    rows.append(r)
            except (TypeError, ValueError):
                if bool(raw) == dry_run_val:
                    rows.append(r)
        filtered[tbl] = rows
    return filtered


def _build_sections_for_mode(
    *,
    telemetry: Mapping[str, List[Dict[str, Any]]],
    audit_events: Sequence[Dict[str, Any]],
    self_audit_events: Sequence[Dict[str, Any]],
    window_ms: int,
    effective_scope: str,
    account_filter: Optional[str],
    mode_dry_run: bool = False,
    signal_bar_timeframe_ms: int = _SIGNAL_BAR_DEFAULT_TIMEFRAME_MS,
    signal_bar_lookup: Optional[Callable[..., Any]] = None,
    signal_bar_cache_dir: Optional[Union[str, Path]] = None,
    markout_price_lookup: Optional[Callable[[str, int], Optional[Any]]] = None,
) -> Tuple[Dict[str, Any], List[ReviewAlert]]:
    mode_alerts: List[ReviewAlert] = []
    stability_section = _build_stability_section(
        health_samples=telemetry["system_health_samples"],
        trade_fills=telemetry["trade_fills"],
        audit_events=audit_events,
        window_ms=window_ms,
        account_scope=effective_scope,
        account_filter=account_filter,
        alerts=mode_alerts,
    )
    execution_section = _build_execution_section(
        trade_fills=telemetry["trade_fills"],
        funding_payments=telemetry["funding_payments"],
        daily_snapshots=telemetry["daily_account_snapshots"],
        audit_events=audit_events,
        alerts=mode_alerts,
        exchange_order_pnl=telemetry.get("exchange_order_pnl", ()),
        signal_evaluations=telemetry.get("signal_evaluations", ()),
        account_transfers=telemetry.get("account_transfers", ()),
        intent_execution_outcomes=telemetry.get("intent_execution_outcomes", ()),
        fill_markouts=telemetry.get("fill_markouts", ()),
        account_scope=effective_scope,
        signal_bar_timeframe_ms=signal_bar_timeframe_ms,
        signal_bar_lookup=signal_bar_lookup,
        signal_bar_cache_dir=signal_bar_cache_dir,
        markout_price_lookup=markout_price_lookup,
    )
    model_section = _build_model_section(
        trade_fills=telemetry["trade_fills"],
        daily_snapshots=telemetry["daily_account_snapshots"],
        regime_history=telemetry["regime_allocation_history"],
        signal_evaluations=telemetry["signal_evaluations"],
        self_audit_events=self_audit_events,
        window_ms=window_ms,
        account_scope=effective_scope,
        alerts=mode_alerts,
        funding_payments=telemetry["funding_payments"],
    )
    go_no_go_section = _build_go_no_go_section(
        stability=stability_section,
        execution=execution_section,
        model=model_section,
        alerts=mode_alerts,
        window_ms=window_ms,
        mode_dry_run=mode_dry_run,
        trade_fills=telemetry["trade_fills"],
    )
    return (
        _sanitize_json(
            {
                "stability": stability_section,
                "execution": execution_section,
                "model": model_section,
                "go_no_go": go_no_go_section,
            }
        ),
        mode_alerts,
    )


def _build_kpi_summary(
    window: str,
    mode_dry_run: bool,
    mode_sections: Mapping[str, Any],
) -> Dict[str, Any]:
    return _sanitize_json(
        {
            "window": window,
            "dry_run_filter": mode_dry_run,
            "heartbeat_availability_pct": mode_sections["stability"]["heartbeat_availability_pct"],
            "loop_duration_p95_ms": mode_sections["stability"]["loop_duration_p95_ms"],
            "order_latency_p95_ms": mode_sections["stability"]["order_latency_p95_ms"],
            "rate_limit_429_total": mode_sections["stability"]["rate_limit_429_total"],
            "total_fills": mode_sections["execution"]["total_fills"],
            "net_realized_pnl": mode_sections["execution"]["cost_attribution"]["net_realized_pnl"],
            "cost_drag_pct": mode_sections["execution"]["cost_attribution"]["cost_drag_pct"],
            "window_return_pct": mode_sections["model"]["performance"]["portfolio"]["window_return_pct"],
            "max_drawdown_pct": mode_sections["model"]["performance"]["portfolio"]["max_drawdown_pct"],
            "win_rate_pct": mode_sections["model"]["performance"]["portfolio"]["win_rate_pct"],
            "profit_factor": mode_sections["model"]["performance"]["portfolio"]["profit_factor"],
            "go_no_go_verdict": (mode_sections.get("go_no_go") or {}).get("verdict"),
            "go_no_go_triggered_count": (mode_sections.get("go_no_go") or {}).get("triggered_count"),
        }
    )


def generate_review_report(
    config: ReviewConfig,
    *,
    record_run: bool = True,
    report_path: Optional[Union[str, Path]] = None,
) -> ReviewReport:
    """Generate a full periodic review report across telemetry, state, and self-audit DBs."""
    window_ms = parse_window_to_ms(config.window)
    window_end_ts_ms = int(config.now_ms) if config.now_ms is not None else int(time.time() * 1000)
    window_start_ts_ms = window_end_ts_ms - window_ms

    account_filter = _normalize_scope(config.account_scope)
    effective_scope = account_filter if account_filter is not None else "all"

    self_audit_events = _load_self_audit_events(
        config.audit_db,
        start_ts_ms=window_start_ts_ms,
        end_ts_ms=window_end_ts_ms,
        account_filter=account_filter,
    )

    mode_records: List[Tuple[bool, Dict[str, Any], List[ReviewAlert]]] = []

    if config.dry_run is not None:
        mode_dry = bool(config.dry_run)
        telemetry = _load_telemetry_data(
            config.telemetry_db,
            start_ts_ms=window_start_ts_ms,
            end_ts_ms=window_end_ts_ms,
            account_filter=account_filter,
            dry_run=mode_dry,
        )
        audit_events = _load_audit_events(
            config.state_db,
            start_ts_ms=window_start_ts_ms,
            end_ts_ms=window_end_ts_ms,
            account_filter=account_filter,
            dry_run=mode_dry,
        )
        sections, alerts = _build_sections_for_mode(
            telemetry=telemetry,
            audit_events=audit_events,
            self_audit_events=self_audit_events,
            window_ms=window_ms,
            effective_scope=effective_scope,
            account_filter=account_filter,
            mode_dry_run=mode_dry,
            signal_bar_timeframe_ms=config.signal_bar_timeframe_ms,
            signal_bar_lookup=config.signal_bar_lookup,
            signal_bar_cache_dir=config.signal_bar_cache_dir,
            markout_price_lookup=config.markout_price_lookup,
        )
        mode_records.append((mode_dry, sections, alerts))
    else:
        # P0-1: When config.dry_run is None (--dry-run all), NEVER mix live (0) and sandbox (1).
        all_telemetry = _load_telemetry_data(
            config.telemetry_db,
            start_ts_ms=window_start_ts_ms,
            end_ts_ms=window_end_ts_ms,
            account_filter=account_filter,
            dry_run=None,
        )
        present_modes = _detect_present_dry_runs(all_telemetry)
        by_dry_run: Dict[str, Any] = {}
        mode_alerts_map: Dict[str, List[ReviewAlert]] = {}

        for m_dry in present_modes:
            m_key = "sandbox" if m_dry else "live"
            m_telemetry = _filter_telemetry_by_dry_run(all_telemetry, m_dry)
            m_audit = _load_audit_events(
                config.state_db,
                start_ts_ms=window_start_ts_ms,
                end_ts_ms=window_end_ts_ms,
                account_filter=account_filter,
                dry_run=m_dry,
            )
            m_sections, m_alerts = _build_sections_for_mode(
                telemetry=m_telemetry,
                audit_events=m_audit,
                self_audit_events=self_audit_events,
                window_ms=window_ms,
                effective_scope=effective_scope,
                account_filter=account_filter,
                mode_dry_run=m_dry,
                signal_bar_timeframe_ms=config.signal_bar_timeframe_ms,
                signal_bar_lookup=config.signal_bar_lookup,
                signal_bar_cache_dir=config.signal_bar_cache_dir,
                markout_price_lookup=config.markout_price_lookup,
            )
            by_dry_run[m_key] = _sanitize_json(
                {
                    "dry_run": m_dry,
                    "stability": m_sections["stability"],
                    "execution": m_sections["execution"],
                    "model": m_sections["model"],
                    "go_no_go": m_sections["go_no_go"],
                    "warnings_count": sum(1 for a in m_alerts if a.level == "WARN"),
                    "criticals_count": sum(1 for a in m_alerts if a.level == "CRITICAL"),
                    "alerts": [a.to_dict() for a in m_alerts],
                }
            )
            mode_alerts_map[m_key] = m_alerts
            mode_records.append((m_dry, m_sections, m_alerts))

        if "live" in by_dry_run:
            # Top-level sections strictly represent LIVE when both live and sandbox exist
            sections = {
                "stability": by_dry_run["live"]["stability"],
                "execution": by_dry_run["live"]["execution"],
                "model": by_dry_run["live"]["model"],
                "go_no_go": by_dry_run["live"]["go_no_go"],
                "by_dry_run": by_dry_run,
            }
            alerts = mode_alerts_map["live"]
        elif "sandbox" in by_dry_run:
            sections = {
                "stability": by_dry_run["sandbox"]["stability"],
                "execution": by_dry_run["sandbox"]["execution"],
                "model": by_dry_run["sandbox"]["model"],
                "go_no_go": by_dry_run["sandbox"]["go_no_go"],
                "by_dry_run": by_dry_run,
            }
            alerts = mode_alerts_map["sandbox"]
        else:
            empty_audit = _load_audit_events(
                config.state_db,
                start_ts_ms=window_start_ts_ms,
                end_ts_ms=window_end_ts_ms,
                account_filter=account_filter,
                dry_run=False,
            )
            sections, alerts = _build_sections_for_mode(
                telemetry=all_telemetry,
                audit_events=empty_audit,
                self_audit_events=self_audit_events,
                window_ms=window_ms,
                effective_scope=effective_scope,
                account_filter=account_filter,
                mode_dry_run=False,
                signal_bar_timeframe_ms=config.signal_bar_timeframe_ms,
                signal_bar_lookup=config.signal_bar_lookup,
                signal_bar_cache_dir=config.signal_bar_cache_dir,
                markout_price_lookup=config.markout_price_lookup,
            )
            sections["by_dry_run"] = {}

    markdown = _render_markdown(
        window=config.window,
        window_start_ts_ms=window_start_ts_ms,
        window_end_ts_ms=window_end_ts_ms,
        account_scope=effective_scope,
        dry_run=config.dry_run,
        sections=sections,
        alerts=alerts,
    )

    report = ReviewReport(
        window_start_ts_ms=window_start_ts_ms,
        window_end_ts_ms=window_end_ts_ms,
        account_scope=effective_scope,
        dry_run=config.dry_run,
        sections=sections,
        alerts=alerts,
        markdown=markdown,
    )

    if record_run and config.telemetry_db is not None and mode_records:
        raw_tdb = str(config.telemetry_db).strip()
        if raw_tdb and raw_tdb != ":memory:" and Path(raw_tdb).is_file():
            try:
                with TelemetryStore(raw_tdb) as tstore:
                    for m_dry, m_sections, m_alerts in mode_records:
                        kpi_summary = _build_kpi_summary(config.window, m_dry, m_sections)
                        tstore.record_review_run(
                            created_ts_ms=window_end_ts_ms,
                            window_start_ts_ms=window_start_ts_ms,
                            window_end_ts_ms=window_end_ts_ms,
                            account_scope=effective_scope,
                            dry_run=m_dry,
                            report_path=str(report_path) if report_path is not None else None,
                            warnings_count=sum(1 for a in m_alerts if a.level == "WARN"),
                            criticals_count=sum(1 for a in m_alerts if a.level == "CRITICAL"),
                            kpi_summary=kpi_summary,
                        )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Review engine failed to record review_run (isolated): %s", exc)

    return report
