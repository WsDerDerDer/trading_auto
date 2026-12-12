# -*- coding: utf-8 -*-
"""Isolated SQLite Telemetry Store for Live Observability & Periodic Review (OBS-P0-1).

Implements ``state/telemetry.db`` strictly following
``docs/LIVE_OBSERVABILITY_AND_REVIEW_BLUEPRINT.md`` (§1.3, §2.2, §2.3, §3 OBS-P0-1):

- Zero-interference exception isolation: all write/maintenance methods catch
  ``Exception``, log ``logger.warning``, and never propagate errors into the
  trading execution path.
- Physical DB isolation: single persistent SQLite connection guarded by
  ``threading.RLock`` with ``check_same_thread=False``, WAL mode,
  ``synchronous=NORMAL``, ``busy_timeout=5000``, and ``temp_store=MEMORY``.
- Decimal-as-TEXT storage for all monetary, price, quantity, fee, funding, and
  PnL fields.
- Append-only / idempotent schema across 7 core tables plus ``schema_meta``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union

__all__ = [
    "DEFAULT_TELEMETRY_DB_PATH",
    "TelemetryStore",
    "allocate_entry_fee",
    "compute_markout_bps",
    "compute_slippage_bps",
]

logger = logging.getLogger(__name__)

DEFAULT_TELEMETRY_DB_PATH: Path = Path("state/telemetry.db")
SCHEMA_VERSION: str = "1"
_MAX_FEATURES_JSON_BYTES: int = 4096
_VALID_WAL_MODES = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})

DecimalLike = Union[Decimal, str, int, float]
_T = TypeVar("_T")

# ---------------------------------------------------------------------------
# DDL (100% aligned with docs/LIVE_OBSERVABILITY_AND_REVIEW_BLUEPRINT.md §2.2)
# ---------------------------------------------------------------------------

_SCHEMA_DDL_STATEMENTS: Tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    # Table 1: trade_fills
    """
    CREATE TABLE IF NOT EXISTS trade_fills (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_ms               INTEGER NOT NULL,
        account_id          TEXT NOT NULL,
        dry_run             INTEGER NOT NULL,
        exchange            TEXT NOT NULL,
        symbol              TEXT NOT NULL,
        strategy_id         TEXT,
        intent_id           TEXT NOT NULL,
        order_id            TEXT NOT NULL,
        client_order_id     TEXT,
        fill_role           TEXT NOT NULL,
        side                TEXT NOT NULL,
        direction           TEXT NOT NULL,
        order_type          TEXT,
        maker_taker         TEXT,
        qty                 TEXT NOT NULL,
        contract_size       TEXT NOT NULL DEFAULT '1',
        ref_price           TEXT,
        fill_price          TEXT NOT NULL,
        slippage_bps        REAL,
        fee_cost            TEXT NOT NULL DEFAULT '0',
        fee_currency        TEXT,
        fee_quote           TEXT NOT NULL DEFAULT '0',
        realized_pnl_gross  TEXT,
        realized_pnl_net    TEXT,
        order_latency_ms    REAL,
        chase_attempts      INTEGER DEFAULT 0,
        extra_json          TEXT NOT NULL DEFAULT '{}',
        trade_id            TEXT DEFAULT '',
        UNIQUE(account_id, order_id, fill_role)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_fills_acc_ts ON trade_fills(account_id, dry_run, ts_ms)",
    "CREATE INDEX IF NOT EXISTS idx_fills_intent ON trade_fills(intent_id)",
    "CREATE INDEX IF NOT EXISTS idx_fills_strat_ts ON trade_fills(account_id, strategy_id, ts_ms)",
    # Table 2: funding_payments
    """
    CREATE TABLE IF NOT EXISTS funding_payments (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_ms               INTEGER NOT NULL,
        account_id          TEXT NOT NULL,
        dry_run             INTEGER NOT NULL,
        exchange            TEXT NOT NULL,
        symbol              TEXT NOT NULL,
        exchange_bill_id    TEXT NOT NULL,
        funding_rate        TEXT,
        position_notional   TEXT,
        payment_quote       TEXT NOT NULL,
        currency            TEXT NOT NULL DEFAULT 'USDT',
        source              TEXT NOT NULL,
        raw_json            TEXT NOT NULL DEFAULT '{}',
        strategy_id         TEXT DEFAULT '',
        allocation_weight   TEXT DEFAULT '1',
        UNIQUE(account_id, exchange, exchange_bill_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_funding_acc_ts ON funding_payments(account_id, dry_run, ts_ms)",
    "CREATE INDEX IF NOT EXISTS idx_funding_sym_ts ON funding_payments(account_id, symbol, ts_ms)",
    # Table 3: daily_account_snapshots
    """
    CREATE TABLE IF NOT EXISTS daily_account_snapshots (
        utc_date                TEXT NOT NULL,
        account_id              TEXT NOT NULL,
        dry_run                 INTEGER NOT NULL,
        ts_ms                   INTEGER NOT NULL,
        exchange                TEXT NOT NULL,
        equity_quote            TEXT NOT NULL,
        available_balance_quote TEXT,
        unrealized_pnl_quote    TEXT,
        daily_realized_gross    TEXT NOT NULL DEFAULT '0',
        daily_fee_quote         TEXT NOT NULL DEFAULT '0',
        daily_funding_quote     TEXT NOT NULL DEFAULT '0',
        daily_realized_net      TEXT NOT NULL DEFAULT '0',
        peak_equity_quote       TEXT NOT NULL,
        drawdown_pct            REAL NOT NULL DEFAULT 0.0,
        cusum_sigma             REAL NOT NULL DEFAULT 0.0,
        underwater_days         INTEGER NOT NULL DEFAULT 0,
        margin_ratio_pct        REAL,
        min_liq_distance_pct    REAL,
        active_positions_count  INTEGER NOT NULL DEFAULT 0,
        leverage_tier           TEXT,
        effective_leverage_max  REAL,
        audit_level             TEXT NOT NULL DEFAULT 'OK',
        draining_active         INTEGER NOT NULL DEFAULT 0,
        sleeve_breakdown_json   TEXT NOT NULL DEFAULT '{}',
        PRIMARY KEY (utc_date, account_id, dry_run)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_daily_snap_acc_date ON daily_account_snapshots(account_id, dry_run, utc_date)",
    # Table 4: regime_allocation_history
    """
    CREATE TABLE IF NOT EXISTS regime_allocation_history (
        id                      INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_ms                   INTEGER NOT NULL,
        utc_date                TEXT NOT NULL,
        account_id              TEXT NOT NULL,
        dry_run                 INTEGER NOT NULL,
        symbol                  TEXT NOT NULL,
        source                  TEXT NOT NULL,
        regime                  TEXT,
        prev_regime             TEXT,
        regime_switched         INTEGER NOT NULL DEFAULT 0,
        alpha_probs_json        TEXT NOT NULL DEFAULT '{}',
        min_diag_a              REAL,
        active_strategies_json  TEXT NOT NULL DEFAULT '[]',
        strategy_weights_json   TEXT NOT NULL DEFAULT '{}',
        portfolio_weights_json  TEXT NOT NULL DEFAULT '{}',
        leverage_mult           REAL,
        rv20_ann_pct            REAL,
        manual_override         TEXT,
        reason                  TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_regime_hist_acc_sym_ts ON regime_allocation_history(account_id, symbol, ts_ms)",
    "CREATE INDEX IF NOT EXISTS idx_regime_hist_date ON regime_allocation_history(account_id, utc_date)",
    # Table 5: signal_evaluations
    """
    CREATE TABLE IF NOT EXISTS signal_evaluations (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_ms               INTEGER NOT NULL,
        bar_ts_ms           INTEGER NOT NULL,
        account_id          TEXT NOT NULL,
        dry_run             INTEGER NOT NULL,
        exchange            TEXT NOT NULL,
        symbol              TEXT NOT NULL,
        strategy_id         TEXT NOT NULL,
        strategy_name       TEXT NOT NULL,
        exec_timeframe      TEXT NOT NULL,
        close_price         TEXT NOT NULL,
        status              TEXT NOT NULL,
        direction           TEXT,
        intent_id           TEXT,
        blocked_session     INTEGER NOT NULL DEFAULT 0,
        regime_at_eval      TEXT,
        weight_at_eval      REAL,
        leverage_at_eval    REAL,
        detail              TEXT,
        features_json       TEXT NOT NULL DEFAULT '{}',
        UNIQUE(account_id, dry_run, strategy_id, symbol, bar_ts_ms)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sig_eval_acc_strat_bar ON signal_evaluations(account_id, strategy_id, bar_ts_ms)",
    "CREATE INDEX IF NOT EXISTS idx_sig_eval_status ON signal_evaluations(account_id, status, bar_ts_ms)",
    # Table 6: system_health_samples
    """
    CREATE TABLE IF NOT EXISTS system_health_samples (
        id                      INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_ms                   INTEGER NOT NULL,
        account_id              TEXT NOT NULL,
        exchange                TEXT,
        loop_duration_ms        REAL,
        reconcile_duration_ms   REAL,
        api_errors_delta        INTEGER NOT NULL DEFAULT 0,
        rate_limit_429_delta    INTEGER NOT NULL DEFAULT 0,
        ws_public_age_sec       REAL,
        ws_private_age_sec      REAL,
        ws_reconnects_delta     INTEGER NOT NULL DEFAULT 0,
        active_positions        INTEGER NOT NULL DEFAULT 0,
        account_status          TEXT NOT NULL DEFAULT 'ok',
        circuit_breaker_state   TEXT NOT NULL DEFAULT 'closed',
        audit_draining          INTEGER NOT NULL DEFAULT 0,
        process_rss_mb          REAL,
        open_fds                INTEGER
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sys_health_acc_ts ON system_health_samples(account_id, ts_ms)",
    # Table 7: review_runs
    """
    CREATE TABLE IF NOT EXISTS review_runs (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        created_ts_ms       INTEGER NOT NULL,
        window_start_ts_ms  INTEGER NOT NULL,
        window_end_ts_ms    INTEGER NOT NULL,
        account_scope       TEXT NOT NULL,
        dry_run             INTEGER NOT NULL,
        report_path         TEXT,
        warnings_count      INTEGER NOT NULL DEFAULT 0,
        criticals_count     INTEGER NOT NULL DEFAULT 0,
        kpi_summary_json    TEXT NOT NULL
    )
    """,
    # Table 8: exchange_order_pnl (Module 4 §3.4.1)
    """
    CREATE TABLE IF NOT EXISTS exchange_order_pnl (
        id                      INTEGER PRIMARY KEY AUTOINCREMENT,
        account_id              TEXT NOT NULL,
        dry_run                 INTEGER NOT NULL DEFAULT 0,
        exchange                TEXT NOT NULL,
        symbol                  TEXT NOT NULL,
        exchange_order_id       TEXT NOT NULL,
        client_order_id         TEXT,
        strategy_id             TEXT,
        cached_filled_qty       TEXT NOT NULL,
        reported_realized_pnl   TEXT NOT NULL,
        reported_fee_quote      TEXT NOT NULL DEFAULT '0',
        reported_funding_quote  TEXT NOT NULL DEFAULT '0',
        slippage_bps            TEXT,
        reported_net_pnl        TEXT NOT NULL,
        local_net_pnl           TEXT,
        pnl_diff_quote          TEXT,
        source                  TEXT NOT NULL,
        fetched_ts_ms           INTEGER NOT NULL,
        raw_json                TEXT NOT NULL DEFAULT '{}',
        UNIQUE(account_id, dry_run, exchange, symbol, exchange_order_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_ex_order_pnl_acc_ts ON exchange_order_pnl (account_id, dry_run, fetched_ts_ms)",
    # Table 9: account_transfers (P1-05)
    """
    CREATE TABLE IF NOT EXISTS account_transfers (
        transfer_id TEXT PRIMARY KEY,
        account_id  TEXT NOT NULL,
        asset       TEXT NOT NULL,
        amount      TEXT NOT NULL,
        direction   TEXT NOT NULL,
        ts_ms       INTEGER NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_transfers_acc_ts ON account_transfers(account_id, ts_ms)",
)

# P1-2: Lazy idempotent microstructure tables (created on-demand on write or explicit migration
# so legacy schema init checks remain 100% backward compatible).
_MICROSTRUCTURE_DDL_STATEMENTS: Tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS intent_execution_outcomes (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_ms               INTEGER NOT NULL,
        account_id          TEXT NOT NULL,
        dry_run             INTEGER NOT NULL,
        exchange            TEXT NOT NULL DEFAULT '',
        symbol              TEXT NOT NULL,
        strategy_id         TEXT,
        intent_id           TEXT NOT NULL,
        direction           TEXT,
        signal_price        TEXT,
        limit_price         TEXT,
        outcome             TEXT NOT NULL,
        chase_attempts      INTEGER NOT NULL DEFAULT 0,
        filled_qty          TEXT NOT NULL DEFAULT '0',
        target_qty          TEXT NOT NULL DEFAULT '0',
        fill_ratio          REAL,
        detail              TEXT,
        UNIQUE(account_id, dry_run, intent_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_intent_exec_outcomes_acc_ts ON intent_execution_outcomes(account_id, dry_run, ts_ms)",
    """
    CREATE TABLE IF NOT EXISTS fill_markouts (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_ms               INTEGER NOT NULL,
        account_id          TEXT NOT NULL,
        dry_run             INTEGER NOT NULL,
        exchange            TEXT NOT NULL DEFAULT '',
        symbol              TEXT NOT NULL,
        strategy_id         TEXT,
        intent_id           TEXT NOT NULL DEFAULT '',
        order_id            TEXT NOT NULL,
        fill_role           TEXT NOT NULL DEFAULT 'ENTRY',
        side                TEXT NOT NULL,
        fill_price          TEXT NOT NULL,
        markout_1m_price    TEXT,
        markout_1m_bps      TEXT,
        markout_5m_price    TEXT,
        markout_5m_bps      TEXT,
        source              TEXT NOT NULL DEFAULT 'offline',
        computed_ts_ms      INTEGER NOT NULL,
        UNIQUE(account_id, dry_run, order_id, fill_role)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_fill_markouts_acc_ts ON fill_markouts(account_id, dry_run, ts_ms)",
)

_LAZY_TABLES: frozenset[str] = frozenset({
    "intent_execution_outcomes",
    "fill_markouts",
})

# Table metadata for safe generic querying (whitelist against SQL injection)
_TABLE_META: Dict[str, Dict[str, Any]] = {
    "trade_fills": {
        "time_col": "ts_ms",
        "account_col": "account_id",
        "has_dry_run": True,
        "order_cols": ("ts_ms", "id"),
        "columns": frozenset({
            "id", "ts_ms", "account_id", "dry_run", "exchange", "symbol",
            "strategy_id", "intent_id", "order_id", "client_order_id",
            "fill_role", "side", "direction", "order_type", "maker_taker",
            "qty", "contract_size", "ref_price", "fill_price", "slippage_bps",
            "fee_cost", "fee_currency", "fee_quote", "realized_pnl_gross",
            "realized_pnl_net", "order_latency_ms", "chase_attempts", "extra_json",
            "trade_id",
            "markout_1m_bps", "markout_5m_bps", "markout_1m_price", "markout_5m_price",
        }),
    },
    "funding_payments": {
        "time_col": "ts_ms",
        "account_col": "account_id",
        "has_dry_run": True,
        "order_cols": ("ts_ms", "id"),
        "columns": frozenset({
            "id", "ts_ms", "account_id", "dry_run", "exchange", "symbol",
            "exchange_bill_id", "funding_rate", "position_notional",
            "payment_quote", "currency", "source", "raw_json",
            "strategy_id", "allocation_weight",
        }),
    },
    "daily_account_snapshots": {
        "time_col": "ts_ms",
        "account_col": "account_id",
        "has_dry_run": True,
        "order_cols": ("utc_date", "ts_ms"),
        "columns": frozenset({
            "utc_date", "account_id", "dry_run", "ts_ms", "exchange",
            "equity_quote", "available_balance_quote", "unrealized_pnl_quote",
            "daily_realized_gross", "daily_fee_quote", "daily_funding_quote",
            "daily_realized_net", "peak_equity_quote", "drawdown_pct",
            "cusum_sigma", "underwater_days", "margin_ratio_pct",
            "min_liq_distance_pct", "active_positions_count", "leverage_tier",
            "effective_leverage_max", "audit_level", "draining_active",
            "sleeve_breakdown_json",
        }),
    },
    "regime_allocation_history": {
        "time_col": "ts_ms",
        "account_col": "account_id",
        "has_dry_run": True,
        "order_cols": ("ts_ms", "id"),
        "columns": frozenset({
            "id", "ts_ms", "utc_date", "account_id", "dry_run", "symbol",
            "source", "regime", "prev_regime", "regime_switched",
            "alpha_probs_json", "min_diag_a", "active_strategies_json",
            "strategy_weights_json", "portfolio_weights_json",
            "leverage_mult", "rv20_ann_pct", "manual_override", "reason",
        }),
    },
    "signal_evaluations": {
        "time_col": "bar_ts_ms",
        "account_col": "account_id",
        "has_dry_run": True,
        "order_cols": ("bar_ts_ms", "id"),
        "columns": frozenset({
            "id", "ts_ms", "bar_ts_ms", "account_id", "dry_run", "exchange",
            "symbol", "strategy_id", "strategy_name", "exec_timeframe",
            "close_price", "status", "direction", "intent_id",
            "blocked_session", "regime_at_eval", "weight_at_eval",
            "leverage_at_eval", "detail", "features_json",
        }),
    },
    "system_health_samples": {
        "time_col": "ts_ms",
        "account_col": "account_id",
        "has_dry_run": False,
        "order_cols": ("ts_ms", "id"),
        "columns": frozenset({
            "id", "ts_ms", "account_id", "exchange", "loop_duration_ms",
            "reconcile_duration_ms", "api_errors_delta", "rate_limit_429_delta",
            "ws_public_age_sec", "ws_private_age_sec", "ws_reconnects_delta",
            "active_positions", "account_status", "circuit_breaker_state",
            "audit_draining", "process_rss_mb", "open_fds",
        }),
    },
    "review_runs": {
        "time_col": "created_ts_ms",
        "account_col": "account_scope",
        "has_dry_run": True,
        "order_cols": ("created_ts_ms", "id"),
        "columns": frozenset({
            "id", "created_ts_ms", "window_start_ts_ms", "window_end_ts_ms",
            "account_scope", "dry_run", "report_path", "warnings_count",
            "criticals_count", "kpi_summary_json",
        }),
    },
    "exchange_order_pnl": {
        "time_col": "fetched_ts_ms",
        "account_col": "account_id",
        "has_dry_run": True,
        "order_cols": ("fetched_ts_ms", "id"),
        "columns": frozenset({
            "id", "account_id", "dry_run", "exchange", "symbol",
            "exchange_order_id", "client_order_id", "strategy_id",
            "cached_filled_qty", "reported_realized_pnl", "reported_fee_quote",
            "reported_funding_quote", "slippage_bps", "reported_net_pnl",
            "local_net_pnl", "pnl_diff_quote", "source", "fetched_ts_ms",
            "raw_json",
        }),
    },
    "account_transfers": {
        "time_col": "ts_ms",
        "account_col": "account_id",
        "has_dry_run": False,
        "order_cols": ("ts_ms", "transfer_id"),
        "columns": frozenset({
            "transfer_id", "account_id", "asset", "amount", "direction", "ts_ms",
        }),
    },
    "intent_execution_outcomes": {
        "time_col": "ts_ms",
        "account_col": "account_id",
        "has_dry_run": True,
        "order_cols": ("ts_ms", "id"),
        "columns": frozenset({
            "id", "ts_ms", "account_id", "dry_run", "exchange", "symbol",
            "strategy_id", "intent_id", "direction", "signal_price", "limit_price",
            "outcome", "chase_attempts", "filled_qty", "target_qty", "fill_ratio",
            "detail",
        }),
    },
    "fill_markouts": {
        "time_col": "ts_ms",
        "account_col": "account_id",
        "has_dry_run": True,
        "order_cols": ("ts_ms", "id"),
        "columns": frozenset({
            "id", "ts_ms", "account_id", "dry_run", "exchange", "symbol",
            "strategy_id", "intent_id", "order_id", "fill_role", "side",
            "fill_price", "markout_1m_price", "markout_1m_bps",
            "markout_5m_price", "markout_5m_bps", "source", "computed_ts_ms",
        }),
    },
}


# ---------------------------------------------------------------------------
# Pure Decimal Calculation Utilities (Blueprint §2.3)
# ---------------------------------------------------------------------------


def _parse_decimal(value: Any) -> Optional[Decimal]:
    """Safely parse a value into a finite :class:`Decimal`, or return ``None``."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, bool):
        return None
    try:
        dec = Decimal(str(value).strip())
    except (InvalidOperation, ValueError, TypeError):
        return None
    return dec if dec.is_finite() else None


def _dec_str(value: Any, default: str = "0") -> str:
    dec = _parse_decimal(value)
    if dec is None:
        return default
    return str(dec)


def _opt_dec_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    dec = _parse_decimal(value)
    if dec is None:
        return None
    return str(dec)


def _opt_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def _utc_date_from_ms(ts_ms: int) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _dump_json(value: Any, default: str = "{}") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else default
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _truncate_features_json(value: Any, max_bytes: int = _MAX_FEATURES_JSON_BYTES) -> str:
    """Serialize ``features_json`` while guaranteeing UTF-8 byte length <= ``max_bytes``."""
    raw = _dump_json(value, default="{}")
    raw_bytes = raw.encode("utf-8")
    if len(raw_bytes) <= max_bytes:
        return raw

    # Try to shrink a JSON object by dropping the largest keys first
    parsed: Any = None
    if isinstance(value, Mapping):
        parsed = dict(value)
    else:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:  # noqa: BLE001
            parsed = None

    if isinstance(parsed, dict):
        shrunk = dict(parsed)
        shrunk["_truncated"] = True
        shrunk["_orig_bytes"] = len(raw_bytes)
        # Drop largest non-meta keys until it fits
        candidate_keys = sorted(
            [k for k in shrunk.keys() if k not in ("_truncated", "_orig_bytes")],
            key=lambda k: len(json.dumps(shrunk[k], ensure_ascii=False, default=str).encode("utf-8")),
            reverse=True,
        )
        for key in candidate_keys:
            encoded = json.dumps(shrunk, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
            if len(encoded) <= max_bytes:
                return encoded.decode("utf-8")
            shrunk.pop(key, None)
        encoded = json.dumps(shrunk, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        if len(encoded) <= max_bytes:
            return encoded.decode("utf-8")

    # Ultimate safe fallback: valid JSON strictly within max_bytes
    fallback = json.dumps(
        {"_truncated": True, "_orig_bytes": len(raw_bytes)},
        ensure_ascii=False,
        sort_keys=True,
    )
    if len(fallback.encode("utf-8")) <= max_bytes:
        return fallback
    return "{}"


def compute_slippage_bps(
    side: str,
    ref_price: Optional[Union[Decimal, str]],
    fill_price: Union[Decimal, str],
) -> Optional[float]:
    """Compute adverse slippage in basis points (Blueprint §2.3).

    Positive value = adverse slippage, negative value = price improvement.
    - ``buy``:  ``(fill_price - ref_price) / ref_price * 10000``
    - ``sell``: ``(ref_price - fill_price) / ref_price * 10000``

    Returns ``None`` if ``ref_price`` is ``None`` or ``<= 0``, or if inputs are invalid.
    """
    ref = _parse_decimal(ref_price)
    fill = _parse_decimal(fill_price)
    if ref is None or fill is None or ref <= Decimal("0"):
        return None
    side_norm = str(side or "").strip().lower()
    if side_norm == "buy":
        bps = ((fill - ref) / ref) * Decimal("10000")
    elif side_norm == "sell":
        bps = ((ref - fill) / ref) * Decimal("10000")
    else:
        return None
    return float(bps)


_MARKOUT_BUY_SIDES = frozenset({
    "buy", "b", "long", "open_long", "add_long", "close_short", "reduce_short",
})
_MARKOUT_SELL_SIDES = frozenset({
    "sell", "s", "short", "open_short", "add_short", "close_long", "reduce_long",
})


def compute_markout_bps(
    side: str,
    fill_price: Union[Decimal, str, int, float],
    future_price: Union[Decimal, str, int, float],
) -> Optional[Decimal]:
    """Compute direction-normalized post-fill markout in bps using pure Decimal.

    Positive value = favorable price drift after fill; negative value = adverse selection:
    - buy / long:  ``(future_price - fill_price) / fill_price * 10000``
    - sell / short: ``(fill_price - future_price) / fill_price * 10000``

    Returns ``None`` if inputs are missing, non-positive, or side is unrecognized.
    """
    fill = _parse_decimal(fill_price)
    fut = _parse_decimal(future_price)
    if fill is None or fut is None or fill <= Decimal("0") or fut <= Decimal("0"):
        return None
    side_norm = str(side or "").strip().lower()
    if side_norm in _MARKOUT_BUY_SIDES:
        return ((fut - fill) / fill) * Decimal("10000")
    if side_norm in _MARKOUT_SELL_SIDES:
        return ((fill - fut) / fill) * Decimal("10000")
    return None


def allocate_entry_fee(
    total_entry_fee_quote: Union[Decimal, str],
    exit_qty: Union[Decimal, str],
    total_filled_qty: Union[Decimal, str],
) -> Decimal:
    """Proportionally allocate entry fee to a partial or full exit fill (Blueprint §2.3).

    ``allocated = total_entry_fee_quote * (exit_qty / total_filled_qty)``

    Returns ``Decimal("0")`` when ``total_filled_qty <= 0`` or inputs are invalid.
    """
    total_fee = _parse_decimal(total_entry_fee_quote)
    e_qty = _parse_decimal(exit_qty)
    t_qty = _parse_decimal(total_filled_qty)
    if total_fee is None or e_qty is None or t_qty is None:
        return Decimal("0")
    if t_qty <= Decimal("0") or e_qty <= Decimal("0"):
        return Decimal("0")
    return (total_fee * e_qty) / t_qty


# ---------------------------------------------------------------------------
# TelemetryStore
# ---------------------------------------------------------------------------


class TelemetryStore:
    """Thread-safe, exception-isolated SQLite telemetry store (``state/telemetry.db``).

    Follows the single-connection + ``RLock`` + automatic reconnect-and-retry
    pattern established by :class:`exbot.audit_monitor.SelfAuditJournal`.
    """

    def __init__(self, db_path: Union[str, Path] = DEFAULT_TELEMETRY_DB_PATH) -> None:
        raw_path = str(db_path).strip()
        self._is_memory: bool = raw_path == ":memory:"
        self._dsn: str = ":memory:" if self._is_memory else str(Path(raw_path))
        self.db_path: Optional[Path] = None if self._is_memory else Path(raw_path)
        self._io_lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None

        try:
            if self.db_path is not None:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._io_lock:
                self._ensure_conn_locked()
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore SQLite init failed (isolated): %s", exc)

    def __enter__(self) -> "TelemetryStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _open_conn(self) -> sqlite3.Connection:
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            self._dsn,
            timeout=5.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        if not self._is_memory:
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA temp_store=MEMORY;")
        else:
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA temp_store=MEMORY;")

        for stmt in _SCHEMA_DDL_STATEMENTS:
            conn.execute(stmt)
        self._apply_idempotent_migrations(conn)
        conn.execute(
            "INSERT OR IGNORE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        conn.commit()
        return conn

    @staticmethod
    def _apply_idempotent_migrations(conn: sqlite3.Connection) -> None:
        """P1-05: Idempotently add new columns and indexes on existing telemetry DBs."""
        def _cols(table: str) -> set[str]:
            return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}

        fill_cols = _cols("trade_fills")
        if "trade_id" not in fill_cols:
            conn.execute("ALTER TABLE trade_fills ADD COLUMN trade_id TEXT DEFAULT ''")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_fills_acc_trade_id "
            "ON trade_fills(account_id, exchange, trade_id) "
            "WHERE trade_id IS NOT NULL AND trade_id != ''"
        )

        for col_name in ("markout_1m_bps", "markout_5m_bps", "markout_1m_price", "markout_5m_price"):
            if col_name not in fill_cols:
                conn.execute(f"ALTER TABLE trade_fills ADD COLUMN {col_name} TEXT")

        funding_cols = _cols("funding_payments")
        if "strategy_id" not in funding_cols:
            conn.execute("ALTER TABLE funding_payments ADD COLUMN strategy_id TEXT DEFAULT ''")
        if "allocation_weight" not in funding_cols:
            conn.execute("ALTER TABLE funding_payments ADD COLUMN allocation_weight TEXT DEFAULT '1'")

    @staticmethod
    def _ensure_microstructure_tables(conn: sqlite3.Connection) -> None:
        """P1-2: Idempotently create intent_execution_outcomes and fill_markouts tables."""
        for stmt in _MICROSTRUCTURE_DDL_STATEMENTS:
            conn.execute(stmt)

    def ensure_microstructure_schema(self) -> bool:
        """Idempotently ensure P1-2 microstructure tables/indexes exist (exception-isolated)."""
        return self._run_write(
            "ensure_microstructure_schema",
            lambda conn: self._ensure_microstructure_tables(conn),
        )

    def _ensure_conn_locked(self) -> sqlite3.Connection:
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
        """Close the persistent SQLite connection cleanly."""
        with self._io_lock:
            self._reset_conn_locked()

    def _run_write(self, op_name: str, fn: Callable[[sqlite3.Connection], Any]) -> bool:
        """Execute a write operation with RLock, 1x reconnect retry, and strict isolation."""
        with self._io_lock:
            for attempt in range(2):
                try:
                    conn = self._ensure_conn_locked()
                    fn(conn)
                    conn.commit()
                    return True
                except sqlite3.Error as exc:
                    self._reset_conn_locked()
                    if attempt == 1:
                        logger.warning("TelemetryStore %s failed (isolated): %s", op_name, exc)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TelemetryStore %s error (isolated): %s", op_name, exc)
                    return False
        return False

    def _run_read(self, op_name: str, fn: Callable[[sqlite3.Connection], _T], default: _T) -> _T:
        """Execute a read operation with RLock, 1x reconnect retry, and strict isolation."""
        with self._io_lock:
            for attempt in range(2):
                try:
                    conn = self._ensure_conn_locked()
                    return fn(conn)
                except sqlite3.Error as exc:
                    self._reset_conn_locked()
                    if attempt == 1:
                        logger.warning("TelemetryStore %s failed (isolated): %s", op_name, exc)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TelemetryStore %s error (isolated): %s", op_name, exc)
                    return default
        return default

    # ------------------------------------------------------------------
    # Write Methods (7 tables — strictly isolated, returning bool)
    # ------------------------------------------------------------------

    def record_trade_fill(
        self,
        *,
        ts_ms: Optional[int] = None,
        account_id: str,
        dry_run: Union[bool, int],
        exchange: str,
        symbol: str,
        intent_id: str,
        order_id: str,
        fill_role: str,
        side: str,
        direction: str,
        qty: DecimalLike,
        fill_price: DecimalLike,
        strategy_id: Optional[str] = None,
        client_order_id: Optional[str] = None,
        order_type: Optional[str] = None,
        maker_taker: Optional[str] = None,
        contract_size: DecimalLike = Decimal("1"),
        ref_price: Optional[DecimalLike] = None,
        slippage_bps: Optional[float] = None,
        fee_cost: DecimalLike = Decimal("0"),
        fee_currency: Optional[str] = None,
        fee_quote: DecimalLike = Decimal("0"),
        realized_pnl_gross: Optional[DecimalLike] = None,
        realized_pnl_net: Optional[DecimalLike] = None,
        order_latency_ms: Optional[float] = None,
        chase_attempts: int = 0,
        extra: Optional[Union[Mapping[str, Any], str]] = None,
        extra_json: Optional[Union[Mapping[str, Any], str]] = None,
        trade_id: Optional[str] = None,
    ) -> bool:
        """Idempotently record or incrementally update a trade fill (P1-05).

        Deduplicates by non-empty ``trade_id`` first; on ``(account_id, order_id, fill_role)``
        conflict, updates cumulative qty/fill_price/fee/realized_pnl only when
        ``new_qty >= existing_qty`` (exact Decimal comparison).
        """
        try:
            ts = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
            slip = _opt_float(slippage_bps)
            if slip is None and ref_price is not None:
                slip = compute_slippage_bps(side, _opt_dec_str(ref_price), _dec_str(fill_price))
            extra_payload = extra_json if extra_json is not None else extra
            clean_trade_id = str(trade_id).strip() if trade_id is not None else ""
            qty_str = _dec_str(qty, default="0")
            new_qty_dec = _parse_decimal(qty_str) or Decimal("0")
            acc_str = str(account_id)
            ex_str = str(exchange)
            oid_str = str(order_id)
            role_str = str(fill_role)
            params = (
                ts,
                acc_str,
                1 if dry_run else 0,
                ex_str,
                str(symbol),
                str(strategy_id) if strategy_id is not None else None,
                str(intent_id),
                oid_str,
                str(client_order_id) if client_order_id is not None else None,
                role_str,
                str(side).strip().lower(),
                str(direction).strip().lower(),
                str(order_type) if order_type is not None else None,
                str(maker_taker) if maker_taker is not None else None,
                qty_str,
                _dec_str(contract_size, default="1"),
                _opt_dec_str(ref_price),
                _dec_str(fill_price, default="0"),
                slip,
                _dec_str(fee_cost, default="0"),
                str(fee_currency) if fee_currency is not None else None,
                _dec_str(fee_quote, default="0"),
                _opt_dec_str(realized_pnl_gross),
                _opt_dec_str(realized_pnl_net),
                _opt_float(order_latency_ms),
                int(chase_attempts or 0),
                _dump_json(extra_payload, default="{}"),
                clean_trade_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_trade_fill param error (isolated): %s", exc)
            return False

        def _upsert_fill(conn: sqlite3.Connection) -> None:
            if clean_trade_id:
                dup = conn.execute(
                    "SELECT id FROM trade_fills WHERE account_id = ? AND exchange = ? AND trade_id = ? LIMIT 1",
                    (acc_str, ex_str, clean_trade_id),
                ).fetchone()
                if dup is not None:
                    return
            existing = conn.execute(
                "SELECT qty FROM trade_fills WHERE account_id = ? AND order_id = ? AND fill_role = ? LIMIT 1",
                (acc_str, oid_str, role_str),
            ).fetchone()
            if existing is not None:
                old_qty_dec = _parse_decimal(existing["qty"]) or Decimal("0")
                if new_qty_dec < old_qty_dec:
                    return
            conn.execute(
                """
                INSERT INTO trade_fills (
                    ts_ms, account_id, dry_run, exchange, symbol,
                    strategy_id, intent_id, order_id, client_order_id,
                    fill_role, side, direction, order_type, maker_taker,
                    qty, contract_size, ref_price, fill_price, slippage_bps,
                    fee_cost, fee_currency, fee_quote,
                    realized_pnl_gross, realized_pnl_net,
                    order_latency_ms, chase_attempts, extra_json, trade_id
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?
                )
                ON CONFLICT(account_id, order_id, fill_role) DO UPDATE SET
                    ts_ms = excluded.ts_ms,
                    qty = excluded.qty,
                    fill_price = excluded.fill_price,
                    ref_price = COALESCE(excluded.ref_price, trade_fills.ref_price),
                    slippage_bps = COALESCE(excluded.slippage_bps, trade_fills.slippage_bps),
                    fee_cost = excluded.fee_cost,
                    fee_currency = COALESCE(excluded.fee_currency, trade_fills.fee_currency),
                    fee_quote = excluded.fee_quote,
                    realized_pnl_gross = COALESCE(excluded.realized_pnl_gross, trade_fills.realized_pnl_gross),
                    realized_pnl_net = COALESCE(excluded.realized_pnl_net, trade_fills.realized_pnl_net),
                    maker_taker = COALESCE(excluded.maker_taker, trade_fills.maker_taker),
                    order_latency_ms = COALESCE(excluded.order_latency_ms, trade_fills.order_latency_ms),
                    chase_attempts = excluded.chase_attempts,
                    extra_json = excluded.extra_json,
                    trade_id = CASE
                        WHEN excluded.trade_id IS NOT NULL AND excluded.trade_id != '' THEN excluded.trade_id
                        ELSE trade_fills.trade_id
                    END
                WHERE CAST(excluded.qty AS REAL) >= CAST(trade_fills.qty AS REAL)
                """,
                params,
            )

        return self._run_write("record_trade_fill", _upsert_fill)

    def record_funding_payment(
        self,
        *,
        ts_ms: Optional[int] = None,
        account_id: str,
        dry_run: Union[bool, int],
        exchange: str,
        symbol: str,
        exchange_bill_id: str,
        payment_quote: DecimalLike,
        source: str = "exchange_bill",
        funding_rate: Optional[DecimalLike] = None,
        position_notional: Optional[DecimalLike] = None,
        currency: str = "USDT",
        raw: Optional[Union[Mapping[str, Any], str]] = None,
        raw_json: Optional[Union[Mapping[str, Any], str]] = None,
        strategy_id: Optional[str] = None,
        allocation_weight: DecimalLike = Decimal("1"),
    ) -> bool:
        """Idempotently record a funding payment (UNIQUE on account_id, exchange, exchange_bill_id)."""
        try:
            ts = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
            raw_payload = raw_json if raw_json is not None else raw
            strat_str = str(strategy_id).strip() if strategy_id is not None else ""
            alloc_str = _dec_str(allocation_weight, default="1")
            params = (
                ts,
                str(account_id),
                1 if dry_run else 0,
                str(exchange),
                str(symbol),
                str(exchange_bill_id),
                _opt_dec_str(funding_rate),
                _opt_dec_str(position_notional),
                _dec_str(payment_quote, default="0"),
                str(currency or "USDT"),
                str(source),
                _dump_json(raw_payload, default="{}"),
                strat_str,
                alloc_str,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_funding_payment param error (isolated): %s", exc)
            return False

        return self._run_write(
            "record_funding_payment",
            lambda conn: conn.execute(
                """
                INSERT OR IGNORE INTO funding_payments (
                    ts_ms, account_id, dry_run, exchange, symbol,
                    exchange_bill_id, funding_rate, position_notional,
                    payment_quote, currency, source, raw_json,
                    strategy_id, allocation_weight
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            ),
        )

    def record_account_transfer(
        self,
        *,
        transfer_id: str,
        account_id: str,
        asset: str = "USDT",
        amount: DecimalLike,
        direction: str,
        ts_ms: Optional[int] = None,
    ) -> bool:
        """Idempotently record an external account deposit/withdrawal transfer (P1-05)."""
        try:
            tid = str(transfer_id or "").strip()
            acc = str(account_id or "").strip()
            dir_clean = str(direction or "").strip().lower()
            if not tid or not acc or not dir_clean:
                raise ValueError("transfer_id, account_id, and direction must be non-empty")
            ts = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
            params = (
                tid,
                acc,
                str(asset or "USDT").strip().upper(),
                _dec_str(amount, default="0"),
                dir_clean,
                ts,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_account_transfer param error (isolated): %s", exc)
            return False

        return self._run_write(
            "record_account_transfer",
            lambda conn: conn.execute(
                """
                INSERT OR IGNORE INTO account_transfers (
                    transfer_id, account_id, asset, amount, direction, ts_ms
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                params,
            ),
        )

    def list_account_transfers(
        self,
        *,
        account_id: Optional[str] = None,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        asset: Optional[str] = None,
        direction: Optional[str] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        """List recorded account deposits/withdrawals from ``account_transfers`` (P1-05)."""
        return self.query_table(
            "account_transfers",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=account_id,
            extra_filters={
                "asset": str(asset).strip().upper() if asset is not None else None,
                "direction": str(direction).strip().lower() if direction is not None else None,
            },
            limit=limit,
            order_desc=order_desc,
        )

    def record_daily_snapshot(
        self,
        *,
        utc_date: str,
        account_id: str,
        dry_run: Union[bool, int],
        ts_ms: Optional[int] = None,
        exchange: str,
        equity_quote: DecimalLike,
        peak_equity_quote: DecimalLike,
        available_balance_quote: Optional[DecimalLike] = None,
        unrealized_pnl_quote: Optional[DecimalLike] = None,
        daily_realized_gross: DecimalLike = Decimal("0"),
        daily_fee_quote: DecimalLike = Decimal("0"),
        daily_funding_quote: DecimalLike = Decimal("0"),
        daily_realized_net: DecimalLike = Decimal("0"),
        drawdown_pct: float = 0.0,
        cusum_sigma: float = 0.0,
        underwater_days: int = 0,
        margin_ratio_pct: Optional[float] = None,
        min_liq_distance_pct: Optional[float] = None,
        active_positions_count: int = 0,
        leverage_tier: Optional[str] = None,
        effective_leverage_max: Optional[float] = None,
        audit_level: str = "OK",
        draining_active: Union[bool, int] = False,
        sleeve_breakdown: Optional[Union[Mapping[str, Any], str]] = None,
        sleeve_breakdown_json: Optional[Union[Mapping[str, Any], str]] = None,
    ) -> bool:
        """Idempotently upsert a daily account snapshot by (utc_date, account_id, dry_run)."""
        try:
            ts = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
            sleeve_payload = sleeve_breakdown_json if sleeve_breakdown_json is not None else sleeve_breakdown
            params = (
                str(utc_date),
                str(account_id),
                1 if dry_run else 0,
                ts,
                str(exchange),
                _dec_str(equity_quote, default="0"),
                _opt_dec_str(available_balance_quote),
                _opt_dec_str(unrealized_pnl_quote),
                _dec_str(daily_realized_gross, default="0"),
                _dec_str(daily_fee_quote, default="0"),
                _dec_str(daily_funding_quote, default="0"),
                _dec_str(daily_realized_net, default="0"),
                _dec_str(peak_equity_quote, default="0"),
                float(_opt_float(drawdown_pct) or 0.0),
                float(_opt_float(cusum_sigma) or 0.0),
                int(underwater_days or 0),
                _opt_float(margin_ratio_pct),
                _opt_float(min_liq_distance_pct),
                int(active_positions_count or 0),
                str(leverage_tier) if leverage_tier is not None else None,
                _opt_float(effective_leverage_max),
                str(audit_level or "OK"),
                1 if draining_active else 0,
                _dump_json(sleeve_payload, default="{}"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_daily_snapshot param error (isolated): %s", exc)
            return False

        return self._run_write(
            "record_daily_snapshot",
            lambda conn: conn.execute(
                """
                INSERT INTO daily_account_snapshots (
                    utc_date, account_id, dry_run, ts_ms, exchange,
                    equity_quote, available_balance_quote, unrealized_pnl_quote,
                    daily_realized_gross, daily_fee_quote, daily_funding_quote,
                    daily_realized_net, peak_equity_quote,
                    drawdown_pct, cusum_sigma, underwater_days,
                    margin_ratio_pct, min_liq_distance_pct, active_positions_count,
                    leverage_tier, effective_leverage_max, audit_level,
                    draining_active, sleeve_breakdown_json
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?
                )
                ON CONFLICT(utc_date, account_id, dry_run) DO UPDATE SET
                    ts_ms = excluded.ts_ms,
                    exchange = excluded.exchange,
                    equity_quote = excluded.equity_quote,
                    available_balance_quote = excluded.available_balance_quote,
                    unrealized_pnl_quote = excluded.unrealized_pnl_quote,
                    daily_realized_gross = excluded.daily_realized_gross,
                    daily_fee_quote = excluded.daily_fee_quote,
                    daily_funding_quote = excluded.daily_funding_quote,
                    daily_realized_net = excluded.daily_realized_net,
                    peak_equity_quote = excluded.peak_equity_quote,
                    drawdown_pct = excluded.drawdown_pct,
                    cusum_sigma = excluded.cusum_sigma,
                    underwater_days = excluded.underwater_days,
                    margin_ratio_pct = excluded.margin_ratio_pct,
                    min_liq_distance_pct = excluded.min_liq_distance_pct,
                    active_positions_count = excluded.active_positions_count,
                    leverage_tier = excluded.leverage_tier,
                    effective_leverage_max = excluded.effective_leverage_max,
                    audit_level = excluded.audit_level,
                    draining_active = excluded.draining_active,
                    sleeve_breakdown_json = excluded.sleeve_breakdown_json
                """,
                params,
            ),
        )

    def record_regime_allocation(
        self,
        record: Optional[Mapping[str, Any]] = None,
        *,
        ts_ms: Optional[int] = None,
        utc_date: Optional[str] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        symbol: Optional[str] = None,
        source: Optional[str] = None,
        regime: Optional[str] = None,
        prev_regime: Optional[str] = None,
        regime_switched: Union[bool, int] = False,
        alpha_probs: Optional[Union[Mapping[str, Any], str]] = None,
        alpha_probs_json: Optional[Union[Mapping[str, Any], str]] = None,
        min_diag_a: Optional[float] = None,
        active_strategies: Optional[Union[Sequence[Any], str]] = None,
        active_strategies_json: Optional[Union[Sequence[Any], str]] = None,
        strategy_weights: Optional[Union[Mapping[str, Any], str]] = None,
        strategy_weights_json: Optional[Union[Mapping[str, Any], str]] = None,
        portfolio_weights: Optional[Union[Mapping[str, Any], str]] = None,
        portfolio_weights_json: Optional[Union[Mapping[str, Any], str]] = None,
        leverage_mult: Optional[float] = None,
        rv20_ann_pct: Optional[float] = None,
        manual_override: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> bool:
        """Append a regime / allocation history record (accepts dict callback or kwargs)."""
        try:
            src_map: Mapping[str, Any] = record if isinstance(record, Mapping) else {}
            resolved_ts = (
                int(ts_ms)
                if ts_ms is not None
                else (int(src_map["ts_ms"]) if src_map.get("ts_ms") is not None else int(time.time() * 1000))
            )
            resolved_utc_date = (
                str(utc_date)
                if utc_date is not None
                else (str(src_map["utc_date"]) if src_map.get("utc_date") is not None else _utc_date_from_ms(resolved_ts))
            )
            resolved_account = str(account_id if account_id is not None else src_map.get("account_id", "default"))
            resolved_dry_run = dry_run if dry_run is not None else src_map.get("dry_run", 0)
            resolved_symbol = str(symbol if symbol is not None else src_map.get("symbol", ""))
            resolved_source = str(source if source is not None else src_map.get("source", "regime_bridge"))
            resolved_regime = regime if regime is not None else src_map.get("regime")
            resolved_prev_regime = prev_regime if prev_regime is not None else src_map.get("prev_regime")
            resolved_switched = regime_switched if regime_switched else src_map.get("regime_switched", 0)

            alpha_val = (
                alpha_probs_json
                if alpha_probs_json is not None
                else (
                    alpha_probs
                    if alpha_probs is not None
                    else src_map.get("alpha_probs_json", src_map.get("alpha_probs"))
                )
            )
            active_val = (
                active_strategies_json
                if active_strategies_json is not None
                else (
                    active_strategies
                    if active_strategies is not None
                    else src_map.get("active_strategies_json", src_map.get("active_strategies"))
                )
            )
            strat_w_val = (
                strategy_weights_json
                if strategy_weights_json is not None
                else (
                    strategy_weights
                    if strategy_weights is not None
                    else src_map.get("strategy_weights_json", src_map.get("strategy_weights"))
                )
            )
            port_w_val = (
                portfolio_weights_json
                if portfolio_weights_json is not None
                else (
                    portfolio_weights
                    if portfolio_weights is not None
                    else src_map.get("portfolio_weights_json", src_map.get("portfolio_weights"))
                )
            )

            params = (
                resolved_ts,
                resolved_utc_date,
                resolved_account,
                1 if resolved_dry_run else 0,
                resolved_symbol,
                resolved_source,
                str(resolved_regime) if resolved_regime is not None else None,
                str(resolved_prev_regime) if resolved_prev_regime is not None else None,
                1 if resolved_switched else 0,
                _dump_json(alpha_val, default="{}"),
                _opt_float(min_diag_a if min_diag_a is not None else src_map.get("min_diag_a")),
                _dump_json(active_val, default="[]"),
                _dump_json(strat_w_val, default="{}"),
                _dump_json(port_w_val, default="{}"),
                _opt_float(leverage_mult if leverage_mult is not None else src_map.get("leverage_mult")),
                _opt_float(rv20_ann_pct if rv20_ann_pct is not None else src_map.get("rv20_ann_pct")),
                (
                    str(manual_override)
                    if manual_override is not None
                    else (str(src_map["manual_override"]) if src_map.get("manual_override") is not None else None)
                ),
                (
                    str(reason)
                    if reason is not None
                    else (str(src_map["reason"]) if src_map.get("reason") is not None else None)
                ),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_regime_allocation param error (isolated): %s", exc)
            return False

        return self._run_write(
            "record_regime_allocation",
            lambda conn: conn.execute(
                """
                INSERT INTO regime_allocation_history (
                    ts_ms, utc_date, account_id, dry_run, symbol, source,
                    regime, prev_regime, regime_switched,
                    alpha_probs_json, min_diag_a,
                    active_strategies_json, strategy_weights_json, portfolio_weights_json,
                    leverage_mult, rv20_ann_pct, manual_override, reason
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?
                )
                """,
                params,
            ),
        )

    def record_signal_evaluation(
        self,
        *,
        ts_ms: Optional[int] = None,
        bar_ts_ms: int,
        account_id: str,
        dry_run: Union[bool, int],
        exchange: str,
        symbol: str,
        strategy_id: str,
        strategy_name: str,
        exec_timeframe: str,
        close_price: DecimalLike,
        status: str,
        direction: Optional[str] = None,
        intent_id: Optional[str] = None,
        blocked_session: Union[bool, int] = False,
        regime_at_eval: Optional[str] = None,
        weight_at_eval: Optional[float] = None,
        leverage_at_eval: Optional[float] = None,
        detail: Optional[str] = None,
        features: Optional[Union[Mapping[str, Any], str]] = None,
        features_json: Optional[Union[Mapping[str, Any], str]] = None,
    ) -> bool:
        """Idempotently record a closed-bar signal evaluation (<=4096B features_json)."""
        try:
            ts = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
            feat_payload = features_json if features_json is not None else features
            params = (
                ts,
                int(bar_ts_ms),
                str(account_id),
                1 if dry_run else 0,
                str(exchange),
                str(symbol),
                str(strategy_id),
                str(strategy_name),
                str(exec_timeframe),
                _dec_str(close_price, default="0"),
                str(status),
                str(direction) if direction is not None else None,
                str(intent_id) if intent_id is not None else None,
                1 if blocked_session else 0,
                str(regime_at_eval) if regime_at_eval is not None else None,
                _opt_float(weight_at_eval),
                _opt_float(leverage_at_eval),
                str(detail) if detail is not None else None,
                _truncate_features_json(feat_payload, max_bytes=_MAX_FEATURES_JSON_BYTES),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_signal_evaluation param error (isolated): %s", exc)
            return False

        return self._run_write(
            "record_signal_evaluation",
            lambda conn: conn.execute(
                """
                INSERT OR IGNORE INTO signal_evaluations (
                    ts_ms, bar_ts_ms, account_id, dry_run, exchange, symbol,
                    strategy_id, strategy_name, exec_timeframe, close_price,
                    status, direction, intent_id, blocked_session,
                    regime_at_eval, weight_at_eval, leverage_at_eval,
                    detail, features_json
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?
                )
                """,
                params,
            ),
        )

    def record_system_health_sample(
        self,
        *,
        ts_ms: Optional[int] = None,
        account_id: str,
        exchange: Optional[str] = None,
        loop_duration_ms: Optional[float] = None,
        reconcile_duration_ms: Optional[float] = None,
        api_errors_delta: int = 0,
        rate_limit_429_delta: int = 0,
        ws_public_age_sec: Optional[float] = None,
        ws_private_age_sec: Optional[float] = None,
        ws_reconnects_delta: int = 0,
        active_positions: int = 0,
        account_status: str = "ok",
        circuit_breaker_state: str = "closed",
        audit_draining: Union[bool, int] = False,
        process_rss_mb: Optional[float] = None,
        open_fds: Optional[int] = None,
    ) -> bool:
        """Append a periodic system health telemetry sample."""
        try:
            ts = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
            params = (
                ts,
                str(account_id),
                str(exchange) if exchange is not None else None,
                _opt_float(loop_duration_ms),
                _opt_float(reconcile_duration_ms),
                int(api_errors_delta or 0),
                int(rate_limit_429_delta or 0),
                _opt_float(ws_public_age_sec),
                _opt_float(ws_private_age_sec),
                int(ws_reconnects_delta or 0),
                int(active_positions or 0),
                str(account_status or "ok"),
                str(circuit_breaker_state or "closed"),
                1 if audit_draining else 0,
                _opt_float(process_rss_mb),
                int(open_fds) if open_fds is not None else None,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_system_health_sample param error (isolated): %s", exc)
            return False

        return self._run_write(
            "record_system_health_sample",
            lambda conn: conn.execute(
                """
                INSERT INTO system_health_samples (
                    ts_ms, account_id, exchange,
                    loop_duration_ms, reconcile_duration_ms,
                    api_errors_delta, rate_limit_429_delta,
                    ws_public_age_sec, ws_private_age_sec, ws_reconnects_delta,
                    active_positions, account_status, circuit_breaker_state,
                    audit_draining, process_rss_mb, open_fds
                ) VALUES (
                    ?, ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?
                )
                """,
                params,
            ),
        )

    def record_review_run(
        self,
        *,
        created_ts_ms: Optional[int] = None,
        window_start_ts_ms: int,
        window_end_ts_ms: int,
        account_scope: str,
        dry_run: Union[bool, int],
        kpi_summary: Optional[Union[Mapping[str, Any], str]] = None,
        kpi_summary_json: Optional[Union[Mapping[str, Any], str]] = None,
        report_path: Optional[str] = None,
        warnings_count: int = 0,
        criticals_count: int = 0,
    ) -> bool:
        """Append a periodic review run record."""
        try:
            ts = int(created_ts_ms) if created_ts_ms is not None else int(time.time() * 1000)
            kpi_payload = kpi_summary_json if kpi_summary_json is not None else kpi_summary
            params = (
                ts,
                int(window_start_ts_ms),
                int(window_end_ts_ms),
                str(account_scope),
                1 if dry_run else 0,
                str(report_path) if report_path is not None else None,
                int(warnings_count or 0),
                int(criticals_count or 0),
                _dump_json(kpi_payload, default="{}"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_review_run param error (isolated): %s", exc)
            return False

        return self._run_write(
            "record_review_run",
            lambda conn: conn.execute(
                """
                INSERT INTO review_runs (
                    created_ts_ms, window_start_ts_ms, window_end_ts_ms,
                    account_scope, dry_run, report_path,
                    warnings_count, criticals_count, kpi_summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            ),
        )

    def record_exchange_order_pnl(
        self,
        *,
        account_id: str,
        dry_run: Union[bool, int] = False,
        exchange: str,
        symbol: str,
        exchange_order_id: str,
        cached_filled_qty: DecimalLike,
        reported_realized_pnl: DecimalLike,
        reported_fee_quote: DecimalLike = Decimal("0"),
        reported_funding_quote: DecimalLike = Decimal("0"),
        slippage_bps: Optional[DecimalLike] = None,
        reported_net_pnl: Optional[DecimalLike] = None,
        local_net_pnl: Optional[DecimalLike] = None,
        pnl_diff_quote: Optional[DecimalLike] = None,
        client_order_id: Optional[str] = None,
        strategy_id: Optional[str] = None,
        source: str = "my_trades",
        fetched_ts_ms: Optional[int] = None,
        raw: Optional[Union[Mapping[str, Any], str]] = None,
        raw_json: Optional[Union[Mapping[str, Any], str]] = None,
    ) -> bool:
        """Upsert exchange-reported order PnL attribution with cached_filled_qty skip."""
        try:
            acc = str(account_id)
            dry_int = 1 if dry_run else 0
            exch = str(exchange)
            sym = str(symbol)
            ex_oid = str(exchange_order_id)
            qty_dec = _parse_decimal(cached_filled_qty)
            if qty_dec is None:
                qty_dec = Decimal("0")
            qty_str = str(qty_dec)

            rpnl_dec = _parse_decimal(reported_realized_pnl)
            if rpnl_dec is None:
                rpnl_dec = Decimal("0")
            rfee_dec = _parse_decimal(reported_fee_quote)
            if rfee_dec is None:
                rfee_dec = Decimal("0")
            rfund_dec = _parse_decimal(reported_funding_quote)
            if rfund_dec is None:
                rfund_dec = Decimal("0")

            if reported_net_pnl is not None:
                rnet_dec = _parse_decimal(reported_net_pnl)
                if rnet_dec is None:
                    rnet_dec = rpnl_dec - rfee_dec + rfund_dec
            else:
                rnet_dec = rpnl_dec - rfee_dec + rfund_dec

            lnet_dec = _parse_decimal(local_net_pnl) if local_net_pnl is not None else None
            if pnl_diff_quote is not None:
                diff_dec = _parse_decimal(pnl_diff_quote)
            elif lnet_dec is not None:
                diff_dec = rnet_dec - lnet_dec
            else:
                diff_dec = None

            ts = int(fetched_ts_ms) if fetched_ts_ms is not None else int(time.time() * 1000)
            raw_payload = raw_json if raw_json is not None else raw
            params = (
                acc,
                dry_int,
                exch,
                sym,
                ex_oid,
                str(client_order_id) if client_order_id is not None else None,
                str(strategy_id) if strategy_id is not None else None,
                qty_str,
                str(rpnl_dec),
                str(rfee_dec),
                str(rfund_dec),
                _opt_dec_str(slippage_bps),
                str(rnet_dec),
                str(lnet_dec) if lnet_dec is not None else None,
                str(diff_dec) if diff_dec is not None else None,
                str(source or "my_trades"),
                ts,
                _dump_json(raw_payload, default="{}"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_exchange_order_pnl param error (isolated): %s", exc)
            return False

        def _upsert_with_cache_check(conn: sqlite3.Connection) -> None:
            existing = conn.execute(
                """
                SELECT cached_filled_qty
                FROM exchange_order_pnl
                WHERE account_id = ? AND dry_run = ? AND exchange = ? AND symbol = ? AND exchange_order_id = ?
                """,
                (acc, dry_int, exch, sym, ex_oid),
            ).fetchone()
            if existing is not None:
                existing_dec = _parse_decimal(existing["cached_filled_qty"])
                if existing_dec is not None and existing_dec == qty_dec:
                    return
                if existing_dec is None and str(existing["cached_filled_qty"]) == qty_str:
                    return
            conn.execute(
                """
                INSERT INTO exchange_order_pnl (
                    account_id, dry_run, exchange, symbol, exchange_order_id,
                    client_order_id, strategy_id, cached_filled_qty,
                    reported_realized_pnl, reported_fee_quote, reported_funding_quote,
                    slippage_bps, reported_net_pnl, local_net_pnl, pnl_diff_quote,
                    source, fetched_ts_ms, raw_json
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?
                )
                ON CONFLICT(account_id, dry_run, exchange, symbol, exchange_order_id)
                DO UPDATE SET
                    client_order_id = excluded.client_order_id,
                    strategy_id = excluded.strategy_id,
                    cached_filled_qty = excluded.cached_filled_qty,
                    reported_realized_pnl = excluded.reported_realized_pnl,
                    reported_fee_quote = excluded.reported_fee_quote,
                    reported_funding_quote = excluded.reported_funding_quote,
                    slippage_bps = excluded.slippage_bps,
                    reported_net_pnl = excluded.reported_net_pnl,
                    local_net_pnl = excluded.local_net_pnl,
                    pnl_diff_quote = excluded.pnl_diff_quote,
                    source = excluded.source,
                    fetched_ts_ms = excluded.fetched_ts_ms,
                    raw_json = excluded.raw_json
                """,
                params,
            )

        return self._run_write("record_exchange_order_pnl", _upsert_with_cache_check)

    def record_intent_execution_outcome(
        self,
        *,
        ts_ms: Optional[int] = None,
        account_id: str,
        dry_run: Union[bool, int],
        symbol: str,
        intent_id: str,
        outcome: str,
        exchange: str = "",
        strategy_id: Optional[str] = None,
        direction: Optional[str] = None,
        signal_price: Optional[DecimalLike] = None,
        limit_price: Optional[DecimalLike] = None,
        chase_attempts: int = 0,
        filled_qty: DecimalLike = Decimal("0"),
        target_qty: DecimalLike = Decimal("0"),
        fill_ratio: Optional[float] = None,
        detail: Optional[str] = None,
    ) -> bool:
        """Idempotently upsert an intent-level execution funnel outcome (P1-2)."""
        try:
            acc = str(account_id or "").strip()
            iid = str(intent_id or "").strip()
            sym = str(symbol or "").strip()
            out_norm = str(outcome or "").strip().lower()
            if not acc or not iid or not out_norm:
                raise ValueError("account_id, intent_id, and outcome must be non-empty")
            ts = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
            filled_dec = _parse_decimal(filled_qty)
            if filled_dec is None:
                filled_dec = Decimal("0")
            target_dec = _parse_decimal(target_qty)
            if target_dec is None:
                target_dec = Decimal("0")

            ratio_val = _opt_float(fill_ratio)
            if ratio_val is None and target_dec > Decimal("0"):
                ratio_val = _opt_float(filled_dec / target_dec)

            params = (
                ts,
                acc,
                1 if dry_run else 0,
                str(exchange or ""),
                sym,
                str(strategy_id) if strategy_id is not None else None,
                iid,
                str(direction).strip().lower() if direction is not None else None,
                _opt_dec_str(signal_price),
                _opt_dec_str(limit_price),
                out_norm,
                max(0, int(chase_attempts or 0)),
                str(filled_dec),
                str(target_dec),
                ratio_val,
                str(detail) if detail is not None else None,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore record_intent_execution_outcome param error (isolated): %s", exc)
            return False

        def _upsert_outcome(conn: sqlite3.Connection) -> None:
            self._ensure_microstructure_tables(conn)
            conn.execute(
                """
                INSERT INTO intent_execution_outcomes (
                    ts_ms, account_id, dry_run, exchange, symbol,
                    strategy_id, intent_id, direction, signal_price, limit_price,
                    outcome, chase_attempts, filled_qty, target_qty, fill_ratio,
                    detail
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?
                )
                ON CONFLICT(account_id, dry_run, intent_id) DO UPDATE SET
                    ts_ms = excluded.ts_ms,
                    exchange = CASE WHEN excluded.exchange != '' THEN excluded.exchange ELSE intent_execution_outcomes.exchange END,
                    symbol = CASE WHEN excluded.symbol != '' THEN excluded.symbol ELSE intent_execution_outcomes.symbol END,
                    strategy_id = COALESCE(excluded.strategy_id, intent_execution_outcomes.strategy_id),
                    direction = COALESCE(excluded.direction, intent_execution_outcomes.direction),
                    signal_price = COALESCE(excluded.signal_price, intent_execution_outcomes.signal_price),
                    limit_price = COALESCE(excluded.limit_price, intent_execution_outcomes.limit_price),
                    outcome = excluded.outcome,
                    chase_attempts = excluded.chase_attempts,
                    filled_qty = excluded.filled_qty,
                    target_qty = excluded.target_qty,
                    fill_ratio = COALESCE(excluded.fill_ratio, intent_execution_outcomes.fill_ratio),
                    detail = COALESCE(excluded.detail, intent_execution_outcomes.detail)
                """,
                params,
            )

        return self._run_write("record_intent_execution_outcome", _upsert_outcome)

    def upsert_fill_markout(
        self,
        *,
        account_id: str,
        dry_run: Union[bool, int],
        order_id: str,
        symbol: str,
        side: str,
        fill_price: DecimalLike,
        ts_ms: Optional[int] = None,
        exchange: str = "",
        strategy_id: Optional[str] = None,
        intent_id: str = "",
        fill_role: str = "ENTRY",
        markout_1m_price: Optional[DecimalLike] = None,
        markout_1m_bps: Optional[DecimalLike] = None,
        markout_5m_price: Optional[DecimalLike] = None,
        markout_5m_bps: Optional[DecimalLike] = None,
        source: str = "offline",
        computed_ts_ms: Optional[int] = None,
    ) -> bool:
        """Idempotently upsert 1m/5m post-fill markout metrics (Decimal-as-TEXT, P1-2)."""
        try:
            acc = str(account_id or "").strip()
            oid = str(order_id or "").strip()
            sym = str(symbol or "").strip()
            side_norm = str(side or "").strip().lower()
            role_norm = str(fill_role or "ENTRY").strip().upper()
            if not acc or not oid or not sym:
                raise ValueError("account_id, order_id, and symbol must be non-empty")
            fill_dec = _parse_decimal(fill_price)
            if fill_dec is None or fill_dec <= Decimal("0"):
                raise ValueError("fill_price must be a positive Decimal")

            ts = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
            comp_ts = int(computed_ts_ms) if computed_ts_ms is not None else int(time.time() * 1000)

            px_1m = _parse_decimal(markout_1m_price)
            bps_1m = _parse_decimal(markout_1m_bps)
            if bps_1m is None and px_1m is not None:
                bps_1m = compute_markout_bps(side_norm, fill_dec, px_1m)

            px_5m = _parse_decimal(markout_5m_price)
            bps_5m = _parse_decimal(markout_5m_bps)
            if bps_5m is None and px_5m is not None:
                bps_5m = compute_markout_bps(side_norm, fill_dec, px_5m)

            dry_int = 1 if dry_run else 0
            px_1m_str = str(px_1m) if px_1m is not None else None
            bps_1m_str = str(bps_1m) if bps_1m is not None else None
            px_5m_str = str(px_5m) if px_5m is not None else None
            bps_5m_str = str(bps_5m) if bps_5m is not None else None

            params = (
                ts,
                acc,
                dry_int,
                str(exchange or ""),
                sym,
                str(strategy_id) if strategy_id is not None else None,
                str(intent_id or ""),
                oid,
                role_norm,
                side_norm,
                str(fill_dec),
                px_1m_str,
                bps_1m_str,
                px_5m_str,
                bps_5m_str,
                str(source or "offline"),
                comp_ts,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TelemetryStore upsert_fill_markout param error (isolated): %s", exc)
            return False

        def _upsert_markout(conn: sqlite3.Connection) -> None:
            self._ensure_microstructure_tables(conn)
            conn.execute(
                """
                INSERT INTO fill_markouts (
                    ts_ms, account_id, dry_run, exchange, symbol,
                    strategy_id, intent_id, order_id, fill_role, side,
                    fill_price, markout_1m_price, markout_1m_bps,
                    markout_5m_price, markout_5m_bps, source, computed_ts_ms
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?
                )
                ON CONFLICT(account_id, dry_run, order_id, fill_role) DO UPDATE SET
                    ts_ms = excluded.ts_ms,
                    exchange = CASE WHEN excluded.exchange != '' THEN excluded.exchange ELSE fill_markouts.exchange END,
                    symbol = excluded.symbol,
                    strategy_id = COALESCE(excluded.strategy_id, fill_markouts.strategy_id),
                    intent_id = CASE WHEN excluded.intent_id != '' THEN excluded.intent_id ELSE fill_markouts.intent_id END,
                    side = excluded.side,
                    fill_price = excluded.fill_price,
                    markout_1m_price = COALESCE(excluded.markout_1m_price, fill_markouts.markout_1m_price),
                    markout_1m_bps = COALESCE(excluded.markout_1m_bps, fill_markouts.markout_1m_bps),
                    markout_5m_price = COALESCE(excluded.markout_5m_price, fill_markouts.markout_5m_price),
                    markout_5m_bps = COALESCE(excluded.markout_5m_bps, fill_markouts.markout_5m_bps),
                    source = excluded.source,
                    computed_ts_ms = excluded.computed_ts_ms
                """,
                params,
            )
            # Best-effort mirror onto trade_fills markout columns if matching fill exists
            conn.execute(
                """
                UPDATE trade_fills
                SET markout_1m_price = COALESCE(?, markout_1m_price),
                    markout_1m_bps = COALESCE(?, markout_1m_bps),
                    markout_5m_price = COALESCE(?, markout_5m_price),
                    markout_5m_bps = COALESCE(?, markout_5m_bps)
                WHERE account_id = ? AND dry_run = ? AND order_id = ? AND fill_role = ?
                """,
                (px_1m_str, bps_1m_str, px_5m_str, bps_5m_str, acc, dry_int, oid, role_norm),
            )

        return self._run_write("upsert_fill_markout", _upsert_markout)

    # ------------------------------------------------------------------
    # Aggregation & Query Methods
    # ------------------------------------------------------------------

    def get_intent_entry_fee_summary(
        self,
        account_id: str,
        intent_id: str,
        *,
        dry_run: Optional[bool] = None,
    ) -> Tuple[Decimal, Decimal]:
        """Return ``(total_entry_fee_quote, total_entry_qty)`` for an intent's ENTRY fills."""
        def _query(conn: sqlite3.Connection) -> Tuple[Decimal, Decimal]:
            if dry_run is None:
                rows = conn.execute(
                    """
                    SELECT fee_quote, qty
                    FROM trade_fills
                    WHERE account_id = ? AND intent_id = ? AND fill_role = 'ENTRY'
                    """,
                    (str(account_id), str(intent_id)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT fee_quote, qty
                    FROM trade_fills
                    WHERE account_id = ? AND intent_id = ? AND fill_role = 'ENTRY' AND dry_run = ?
                    """,
                    (str(account_id), str(intent_id), 1 if dry_run else 0),
                ).fetchall()
            total_fee = Decimal("0")
            total_qty = Decimal("0")
            for row in rows:
                fee = _parse_decimal(row["fee_quote"])
                qty = _parse_decimal(row["qty"])
                if fee is not None:
                    total_fee += fee
                if qty is not None:
                    total_qty += qty
            return (total_fee, total_qty)

        return self._run_read(
            "get_intent_entry_fee_summary",
            _query,
            (Decimal("0"), Decimal("0")),
        )

    def sum_daily_costs(
        self,
        account_id: str,
        dry_run: bool,
        day_start_ms: int,
        day_end_ms: int,
    ) -> Dict[str, Decimal]:
        """Aggregate realized gross PnL, fees, funding, and net PnL in ``[day_start_ms, day_end_ms)``."""
        zero_result: Dict[str, Decimal] = {
            "realized_gross": Decimal("0"),
            "fee_quote": Decimal("0"),
            "funding_quote": Decimal("0"),
            "realized_net": Decimal("0"),
        }

        def _query(conn: sqlite3.Connection) -> Dict[str, Decimal]:
            acc = str(account_id)
            dry_int = 1 if dry_run else 0
            start_i = int(day_start_ms)
            end_i = int(day_end_ms)

            fill_rows = conn.execute(
                """
                SELECT realized_pnl_gross, fee_quote
                FROM trade_fills
                WHERE account_id = ? AND dry_run = ? AND ts_ms >= ? AND ts_ms < ?
                """,
                (acc, dry_int, start_i, end_i),
            ).fetchall()

            realized_gross = Decimal("0")
            fee_quote = Decimal("0")
            for row in fill_rows:
                gross = _parse_decimal(row["realized_pnl_gross"])
                fee = _parse_decimal(row["fee_quote"])
                if gross is not None:
                    realized_gross += gross
                if fee is not None:
                    fee_quote += fee

            fund_rows = conn.execute(
                """
                SELECT payment_quote
                FROM funding_payments
                WHERE account_id = ? AND dry_run = ? AND ts_ms >= ? AND ts_ms < ?
                """,
                (acc, dry_int, start_i, end_i),
            ).fetchall()

            funding_quote = Decimal("0")
            for row in fund_rows:
                pay = _parse_decimal(row["payment_quote"])
                if pay is not None:
                    funding_quote += pay

            realized_net = realized_gross - fee_quote + funding_quote
            return {
                "realized_gross": realized_gross,
                "fee_quote": fee_quote,
                "funding_quote": funding_quote,
                "realized_net": realized_net,
            }

        return self._run_read("sum_daily_costs", _query, zero_result)

    def query_table(
        self,
        table: str,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        time_col: Optional[str] = None,
        extra_filters: Optional[Mapping[str, Any]] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        """Safely query any of the 7 telemetry tables with common window & scope filters."""
        meta = _TABLE_META.get(str(table))
        if meta is None:
            logger.warning("TelemetryStore query_table rejected unknown table: %s", table)
            return []

        valid_cols: frozenset[str] = meta["columns"]
        resolved_time_col: str = meta["time_col"]
        if time_col is not None and time_col in valid_cols:
            resolved_time_col = time_col

        clauses: List[str] = []
        args: List[Any] = []

        if start_ts_ms is not None:
            clauses.append(f"{resolved_time_col} >= ?")
            args.append(int(start_ts_ms))
        if end_ts_ms is not None:
            clauses.append(f"{resolved_time_col} <= ?")
            args.append(int(end_ts_ms))
        if account_id is not None:
            clauses.append(f"{meta['account_col']} = ?")
            args.append(str(account_id))
        if dry_run is not None and meta["has_dry_run"]:
            clauses.append("dry_run = ?")
            args.append(1 if dry_run else 0)
        if extra_filters:
            for col, val in extra_filters.items():
                if val is None:
                    continue
                if col not in valid_cols:
                    logger.warning("TelemetryStore query_table ignored unknown column %s.%s", table, col)
                    continue
                clauses.append(f"{col} = ?")
                args.append(val)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        direction_sql = "DESC" if order_desc else "ASC"
        order_cols = meta["order_cols"]
        if time_col is not None and time_col in valid_cols and time_col != order_cols[0]:
            order_sql = f"{time_col} {direction_sql}, {order_cols[-1]} {direction_sql}"
        else:
            order_sql = ", ".join(f"{c} {direction_sql}" for c in order_cols)

        limit_sql = ""
        if limit is not None:
            limit_sql = " LIMIT ?"
            args.append(max(0, int(limit)))

        sql = f"SELECT * FROM {table} {where_sql} ORDER BY {order_sql}{limit_sql}"

        def _query(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            if table in _LAZY_TABLES:
                exists = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name = ?",
                    (table,),
                ).fetchone()
                if exists is None:
                    return []
            rows = conn.execute(sql, tuple(args)).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(f"query_table({table})", _query, [])

    def query_trade_fills(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        strategy_id: Optional[str] = None,
        symbol: Optional[str] = None,
        fill_role: Optional[str] = None,
        intent_id: Optional[str] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.query_table(
            "trade_fills",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=account_id,
            dry_run=dry_run,
            extra_filters={
                "strategy_id": strategy_id,
                "symbol": symbol,
                "fill_role": fill_role,
                "intent_id": intent_id,
            },
            limit=limit,
            order_desc=order_desc,
        )

    def query_funding_payments(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        symbol: Optional[str] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.query_table(
            "funding_payments",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=account_id,
            dry_run=dry_run,
            extra_filters={"symbol": symbol},
            limit=limit,
            order_desc=order_desc,
        )

    def query_daily_snapshots(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        if start_date is None and end_date is None:
            return self.query_table(
                "daily_account_snapshots",
                start_ts_ms=start_ts_ms,
                end_ts_ms=end_ts_ms,
                account_id=account_id,
                dry_run=dry_run,
                limit=limit,
                order_desc=order_desc,
            )

        clauses: List[str] = []
        args: List[Any] = []
        if start_ts_ms is not None:
            clauses.append("ts_ms >= ?")
            args.append(int(start_ts_ms))
        if end_ts_ms is not None:
            clauses.append("ts_ms <= ?")
            args.append(int(end_ts_ms))
        if start_date is not None:
            clauses.append("utc_date >= ?")
            args.append(str(start_date))
        if end_date is not None:
            clauses.append("utc_date <= ?")
            args.append(str(end_date))
        if account_id is not None:
            clauses.append("account_id = ?")
            args.append(str(account_id))
        if dry_run is not None:
            clauses.append("dry_run = ?")
            args.append(1 if dry_run else 0)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        direction_sql = "DESC" if order_desc else "ASC"
        limit_sql = ""
        if limit is not None:
            limit_sql = " LIMIT ?"
            args.append(max(0, int(limit)))

        sql = f"SELECT * FROM daily_account_snapshots {where_sql} ORDER BY utc_date {direction_sql}, ts_ms {direction_sql}{limit_sql}"
        return self._run_read(
            "query_daily_snapshots",
            lambda conn: [dict(r) for r in conn.execute(sql, tuple(args)).fetchall()],
            [],
        )

    def query_regime_history(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        symbol: Optional[str] = None,
        source: Optional[str] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.query_table(
            "regime_allocation_history",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=account_id,
            dry_run=dry_run,
            extra_filters={"symbol": symbol, "source": source},
            limit=limit,
            order_desc=order_desc,
        )

    def query_signal_evaluations(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        strategy_id: Optional[str] = None,
        symbol: Optional[str] = None,
        status: Optional[str] = None,
        use_bar_ts: bool = True,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.query_table(
            "signal_evaluations",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=account_id,
            dry_run=dry_run,
            time_col="bar_ts_ms" if use_bar_ts else "ts_ms",
            extra_filters={
                "strategy_id": strategy_id,
                "symbol": symbol,
                "status": status,
            },
            limit=limit,
            order_desc=order_desc,
        )

    def query_health_samples(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.query_table(
            "system_health_samples",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=account_id,
            dry_run=dry_run,
            limit=limit,
            order_desc=order_desc,
        )

    def query_review_runs(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        account_scope: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        limit: Optional[int] = None,
        order_desc: bool = True,
    ) -> List[Dict[str, Any]]:
        scope = account_scope if account_scope is not None else account_id
        return self.query_table(
            "review_runs",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=scope,
            dry_run=dry_run,
            limit=limit,
            order_desc=order_desc,
        )

    def query_exchange_order_pnl(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        exchange: Optional[str] = None,
        symbol: Optional[str] = None,
        strategy_id: Optional[str] = None,
        exchange_order_id: Optional[str] = None,
        source: Optional[str] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.query_table(
            "exchange_order_pnl",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=account_id,
            dry_run=dry_run,
            extra_filters={
                "exchange": exchange,
                "symbol": symbol,
                "strategy_id": strategy_id,
                "exchange_order_id": exchange_order_id,
                "source": source,
            },
            limit=limit,
            order_desc=order_desc,
        )

    def list_intent_execution_outcomes(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        strategy_id: Optional[str] = None,
        symbol: Optional[str] = None,
        intent_id: Optional[str] = None,
        outcome: Optional[str] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        """Query intent-level execution funnel outcomes from ``intent_execution_outcomes`` (P1-2)."""
        return self.query_table(
            "intent_execution_outcomes",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=account_id,
            dry_run=dry_run,
            extra_filters={
                "strategy_id": strategy_id,
                "symbol": symbol,
                "intent_id": intent_id,
                "outcome": str(outcome).strip().lower() if outcome is not None else None,
            },
            limit=limit,
            order_desc=order_desc,
        )

    def list_fill_markouts(
        self,
        *,
        start_ts_ms: Optional[int] = None,
        end_ts_ms: Optional[int] = None,
        account_id: Optional[str] = None,
        dry_run: Optional[Union[bool, int]] = None,
        strategy_id: Optional[str] = None,
        symbol: Optional[str] = None,
        fill_role: Optional[str] = None,
        order_id: Optional[str] = None,
        intent_id: Optional[str] = None,
        limit: Optional[int] = None,
        order_desc: bool = False,
    ) -> List[Dict[str, Any]]:
        """Query 1m/5m post-fill markout records from ``fill_markouts`` (P1-2)."""
        return self.query_table(
            "fill_markouts",
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            account_id=account_id,
            dry_run=dry_run,
            extra_filters={
                "strategy_id": strategy_id,
                "symbol": symbol,
                "fill_role": str(fill_role).strip().upper() if fill_role is not None else None,
                "order_id": order_id,
                "intent_id": intent_id,
            },
            limit=limit,
            order_desc=order_desc,
        )

    # ------------------------------------------------------------------
    # Maintenance Methods
    # ------------------------------------------------------------------

    def wal_checkpoint(self, mode: str = "PASSIVE") -> bool:
        """Run SQLite WAL checkpoint safely under ``_io_lock``."""
        mode_clean = str(mode or "PASSIVE").strip().upper()
        if mode_clean not in _VALID_WAL_MODES:
            mode_clean = "PASSIVE"
        if self._is_memory:
            return True

        with self._io_lock:
            for attempt in range(2):
                try:
                    conn = self._ensure_conn_locked()
                    conn.execute(f"PRAGMA wal_checkpoint({mode_clean});")
                    return True
                except sqlite3.Error as exc:
                    self._reset_conn_locked()
                    if attempt == 1:
                        logger.warning("TelemetryStore wal_checkpoint failed (isolated): %s", exc)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TelemetryStore wal_checkpoint unexpected error: %s", exc)
                    return False
        return False

    def incremental_vacuum(self, pages: int = 200) -> bool:
        """Run SQLite ``PRAGMA incremental_vacuum(N)`` safely under ``_io_lock`` (P1-05)."""
        if self._is_memory:
            return True
        page_count = max(1, int(pages))
        with self._io_lock:
            for attempt in range(2):
                try:
                    conn = self._ensure_conn_locked()
                    conn.execute(f"PRAGMA incremental_vacuum({page_count});")
                    return True
                except sqlite3.Error as exc:
                    self._reset_conn_locked()
                    if attempt == 1:
                        logger.warning("TelemetryStore incremental_vacuum failed (isolated): %s", exc)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TelemetryStore incremental_vacuum unexpected error: %s", exc)
                    return False
        return False

    def prune_old_records(
        self,
        *,
        now_ms: Optional[int] = None,
        health_days: int = 90,
        signal_days: int = 180,
    ) -> Dict[str, int]:
        """Prune expired rows from high-volume telemetry tables (ledger tables are retained)."""
        result = {"system_health_samples": 0, "signal_evaluations": 0}
        now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        health_cutoff = now - max(0, int(health_days)) * 86_400_000
        signal_cutoff = now - max(0, int(signal_days)) * 86_400_000

        with self._io_lock:
            for attempt in range(2):
                try:
                    conn = self._ensure_conn_locked()
                    cur_health = conn.execute(
                        "DELETE FROM system_health_samples WHERE ts_ms < ?",
                        (health_cutoff,),
                    )
                    cur_signal = conn.execute(
                        "DELETE FROM signal_evaluations WHERE ts_ms < ?",
                        (signal_cutoff,),
                    )
                    conn.commit()
                    return {
                        "system_health_samples": int(cur_health.rowcount or 0),
                        "signal_evaluations": int(cur_signal.rowcount or 0),
                    }
                except sqlite3.Error as exc:
                    self._reset_conn_locked()
                    if attempt == 1:
                        logger.warning("TelemetryStore prune_old_records failed (isolated): %s", exc)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TelemetryStore prune_old_records error (isolated): %s", exc)
                    return result
        return result
