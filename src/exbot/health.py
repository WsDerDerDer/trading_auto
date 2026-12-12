"""轻量级异步健康检查与 Prometheus 指标服务（P2-09 / P1-03）。

零额外第三方依赖，仅基于 Python 标准库 ``asyncio.start_server`` 实现：
- ``GET /livez``：存活性探针，仅检测进程存活、主循环心跳未超时与主 ``state_db`` 连通；
  人工 ``/pause`` 或 ``audit_draining`` 均返回 HTTP ``200``，避免 systemd/Docker 误杀重启。
- ``GET /readyz``：就绪性探针，全量检测 WS 新鲜度（``<60s``）、近窗口 API 错误率、
  4h 延迟 SLA（``<900s``）、账本无漂移以及 ``telemetry.db`` / ``self_audit.db`` 可用性，
  任一不达标返回 HTTP ``503``。
- ``GET /healthz``：保留兼容路由，返回结构化诊断字段。
- ``GET /metrics``：返回标准 Prometheus 0.0.4 文本格式指标。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Deque, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger("exbot.health")

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
JSON_CONTENT_TYPE = "application/json; charset=utf-8"

DEFAULT_HEALTH_HOST = "127.0.0.1"
DEFAULT_HEALTH_PORT = 9108

DEFAULT_WS_FRESHNESS_THRESHOLD_SEC = 60.0
DEFAULT_API_ERROR_RATE_THRESHOLD = 0.25
DEFAULT_API_ERROR_WINDOW_SEC = 300.0
DEFAULT_BAR_LAG_SLA_SEC = 900.0

SqliteCheckFn = Callable[[], bool | Awaitable[bool]]


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: Mapping[str, str]) -> str:
    if not labels:
        return ""
    parts = [f'{k}="{_escape_label_value(str(v))}"' for k, v in sorted(labels.items())]
    return "{" + ",".join(parts) + "}"


def _format_float(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


@dataclass
class _MetricFamily:
    name: str
    metric_type: str  # "gauge" | "counter"
    help_text: str
    samples: Dict[Tuple[Tuple[str, str], ...], float] = field(default_factory=dict)


class MetricsRegistry:
    """线程安全的轻量级 Prometheus 指标注册表（零第三方依赖）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._families: Dict[str, _MetricFamily] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self._ensure_family(
            "exbot_up",
            "gauge",
            "Whether exbot health status is up (1=ok, 0=unhealthy).",
        )
        self._ensure_family(
            "exbot_loop_heartbeat_timestamp_seconds",
            "gauge",
            "Unix timestamp of the latest main loop heartbeat.",
        )
        self._ensure_family(
            "exbot_active_positions",
            "gauge",
            "Current number of active open positions per account and exchange.",
        )
        self._ensure_family(
            "exbot_api_errors_total",
            "counter",
            "Total number of exchange API errors per account and exchange.",
        )
        self._ensure_family(
            "exbot_ws_freshness_seconds",
            "gauge",
            "Age in seconds since the latest WebSocket market/order update.",
        )
        self._ensure_family(
            "exbot_reconcile_duration_seconds",
            "gauge",
            "Duration in seconds of the latest account reconciliation cycle.",
        )
        self._ensure_family(
            "exbot_order_latency_seconds",
            "gauge",
            "Observed order placement latency in seconds per account.",
        )
        # Initialize core process-level gauges so /metrics always exports them.
        self._families["exbot_up"].samples[()] = 1.0
        self._families["exbot_loop_heartbeat_timestamp_seconds"].samples[()] = 0.0

    def _ensure_family(self, name: str, metric_type: str, help_text: str) -> _MetricFamily:
        fam = self._families.get(name)
        if fam is None:
            fam = _MetricFamily(name=name, metric_type=metric_type, help_text=help_text)
            self._families[name] = fam
        return fam

    def set_gauge(
        self,
        name: str,
        value: float,
        labels: Optional[Mapping[str, str]] = None,
        *,
        help_text: Optional[str] = None,
    ) -> None:
        key = tuple(sorted((str(k), str(v)) for k, v in (labels or {}).items()))
        with self._lock:
            fam = self._ensure_family(name, "gauge", help_text or f"Gauge metric {name}.")
            fam.samples[key] = float(value)

    def inc_counter(
        self,
        name: str,
        amount: float = 1.0,
        labels: Optional[Mapping[str, str]] = None,
        *,
        help_text: Optional[str] = None,
    ) -> float:
        if amount < 0:
            raise ValueError("Counter increment amount must be non-negative")
        key = tuple(sorted((str(k), str(v)) for k, v in (labels or {}).items()))
        with self._lock:
            fam = self._ensure_family(name, "counter", help_text or f"Counter metric {name}.")
            new_val = fam.samples.get(key, 0.0) + float(amount)
            fam.samples[key] = new_val
            return new_val

    def set_up(self, is_up: bool | int | float) -> None:
        self.set_gauge("exbot_up", 1.0 if bool(is_up) else 0.0)

    def set_heartbeat(self, timestamp_sec: Optional[float] = None) -> float:
        ts = time.time() if timestamp_sec is None else float(timestamp_sec)
        self.set_gauge("exbot_loop_heartbeat_timestamp_seconds", ts)
        return ts

    def set_active_positions(self, account_id: str, exchange: str, count: int | float) -> None:
        self.set_gauge(
            "exbot_active_positions",
            float(count),
            {"account_id": account_id, "exchange": exchange},
        )

    def inc_api_errors(self, account_id: str, exchange: str, amount: int | float = 1) -> float:
        return self.inc_counter(
            "exbot_api_errors_total",
            float(amount),
            {"account_id": account_id, "exchange": exchange},
        )

    def set_ws_freshness(self, account_id: str, symbol: str, age_seconds: float) -> None:
        self.set_gauge(
            "exbot_ws_freshness_seconds",
            float(age_seconds),
            {"account_id": account_id, "symbol": symbol},
        )

    def get_ws_freshness_samples(self) -> Dict[Tuple[str, str], float]:
        with self._lock:
            fam = self._families.get("exbot_ws_freshness_seconds")
            if fam is None:
                return {}
            out: Dict[Tuple[str, str], float] = {}
            for label_items, val in fam.samples.items():
                d = dict(label_items)
                out[(d.get("account_id", ""), d.get("symbol", ""))] = float(val)
            return out

    def observe_reconcile_duration(self, account_id: str, duration_seconds: float) -> None:
        self.set_gauge(
            "exbot_reconcile_duration_seconds",
            float(duration_seconds),
            {"account_id": account_id},
        )

    def observe_order_latency(self, account_id: str, latency_seconds: float) -> None:
        self.set_gauge(
            "exbot_order_latency_seconds",
            float(latency_seconds),
            {"account_id": account_id},
        )

    def render(self) -> str:
        """导出 Prometheus 0.0.4 文本格式指标。"""
        lines: list[str] = []
        with self._lock:
            for fam in self._families.values():
                lines.append(f"# HELP {fam.name} {fam.help_text}")
                lines.append(f"# TYPE {fam.name} {fam.metric_type}")
                for label_items in sorted(fam.samples.keys()):
                    val = fam.samples[label_items]
                    label_str = _format_labels(dict(label_items))
                    lines.append(f"{fam.name}{label_str} {_format_float(val)}")
        return "\n".join(lines) + "\n"


def check_sqlite_health(db_path: str | Path, timeout_sec: float = 1.0) -> bool:
    """执行轻量级 ``SELECT 1`` 探活 SQLite 数据库连通性。"""
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(db_path), timeout=timeout_sec)
        row = conn.execute("SELECT 1").fetchone()
        return row is not None and row[0] == 1
    except sqlite3.Error as exc:
        logger.warning("SQLite health check failed for %s: %s", db_path, exc)
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error as exc:
                logger.debug("Ignoring SQLite close error during health check: %s", exc)


class HealthMetricsServer:
    """基于 ``asyncio.start_server`` 的轻量级 ``/livez``、``/readyz``、``/healthz`` 与 ``/metrics`` HTTP 服务。"""

    def __init__(
        self,
        *,
        host: Optional[str] = None,
        port: Optional[int] = None,
        registry: Optional[MetricsRegistry] = None,
        sqlite_path: Optional[str | Path] = None,
        sqlite_check: Optional[SqliteCheckFn] = None,
        telemetry_db_path: Optional[str | Path] = None,
        audit_db_path: Optional[str | Path] = None,
        telemetry_db_check: Optional[SqliteCheckFn] = None,
        audit_db_check: Optional[SqliteCheckFn] = None,
        heartbeat_timeout_sec: float = 60.0,
        degraded_heartbeat_sec: Optional[float] = None,
        startup_grace_sec: float = 60.0,
        check_timeout_sec: float = 2.0,
        ws_freshness_threshold_sec: float = DEFAULT_WS_FRESHNESS_THRESHOLD_SEC,
        api_error_rate_threshold: float = DEFAULT_API_ERROR_RATE_THRESHOLD,
        api_error_window_sec: float = DEFAULT_API_ERROR_WINDOW_SEC,
        bar_lag_sla_sec: float = DEFAULT_BAR_LAG_SLA_SEC,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.host = host if host is not None else os.environ.get("EXBOT_HEALTH_HOST", DEFAULT_HEALTH_HOST)
        if port is not None:
            self.port = int(port)
        else:
            self.port = int(os.environ.get("EXBOT_HEALTH_PORT", str(DEFAULT_HEALTH_PORT)))

        self.registry = registry if registry is not None else MetricsRegistry()
        self._sqlite_path = Path(sqlite_path) if sqlite_path is not None else None
        self._sqlite_check = sqlite_check
        self._telemetry_db_path = (
            Path(telemetry_db_path)
            if telemetry_db_path is not None and str(telemetry_db_path).strip()
            else None
        )
        self._audit_db_path = (
            Path(audit_db_path)
            if audit_db_path is not None and str(audit_db_path).strip()
            else None
        )
        self._telemetry_db_check = telemetry_db_check
        self._audit_db_check = audit_db_check
        self._heartbeat_timeout_sec = float(heartbeat_timeout_sec)
        self._degraded_heartbeat_sec = (
            float(degraded_heartbeat_sec) if degraded_heartbeat_sec is not None else None
        )
        self._startup_grace_sec = max(0.0, float(startup_grace_sec))
        self._check_timeout_sec = float(check_timeout_sec)
        self._ws_freshness_threshold_sec = float(ws_freshness_threshold_sec)
        self._api_error_rate_threshold = float(api_error_rate_threshold)
        self._api_error_window_sec = max(1.0, float(api_error_window_sec))
        self._bar_lag_sla_sec = float(bar_lag_sla_sec)
        self._clock = clock if clock is not None else time.time

        self._started_at: float = self._clock()
        self._last_heartbeat_ts: Optional[float] = None
        self._accounts: Dict[str, Dict[str, Any]] = {}
        self._audit_status: Dict[str, Dict[str, Any]] = {}
        self._ws_freshness_sec: Dict[Tuple[str, str], float] = {}
        self._api_call_events: Dict[str, Deque[Tuple[float, bool]]] = {}
        self._api_error_rates: Dict[str, float] = {}
        self._bar_lag_sec: Dict[str, float] = {}
        self._ledger_drift: Dict[str, Dict[str, Any]] = {}
        self._state_lock = threading.Lock()
        self._server: Optional[asyncio.base_events.Server] = None

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._server.is_serving()

    @property
    def started_at(self) -> float:
        return self._started_at

    @property
    def startup_grace_sec(self) -> float:
        return self._startup_grace_sec

    @property
    def bound_host(self) -> str:
        if self._server and self._server.sockets:
            return str(self._server.sockets[0].getsockname()[0])
        return self.host

    @property
    def bound_port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    def record_heartbeat(self, timestamp_sec: Optional[float] = None) -> float:
        ts = self._clock() if timestamp_sec is None else float(timestamp_sec)
        with self._state_lock:
            self._last_heartbeat_ts = ts
        self.registry.set_heartbeat(ts)
        return ts

    def set_ws_freshness(self, account_id: str, symbol: str, age_seconds: float) -> None:
        age = max(0.0, float(age_seconds))
        with self._state_lock:
            self._ws_freshness_sec[(str(account_id), str(symbol))] = age
        self.registry.set_ws_freshness(str(account_id), str(symbol), age)

    def record_api_call(
        self,
        account_id: str,
        *,
        ok: bool,
        timestamp_sec: Optional[float] = None,
    ) -> None:
        now = self._clock() if timestamp_sec is None else float(timestamp_sec)
        acc = str(account_id)
        with self._state_lock:
            dq = self._api_call_events.setdefault(acc, deque())
            dq.append((now, bool(ok)))
            cutoff = now - self._api_error_window_sec
            while dq and dq[0][0] < cutoff:
                dq.popleft()

    def set_api_error_rate(self, account_id: str, error_rate: float) -> None:
        with self._state_lock:
            self._api_error_rates[str(account_id)] = max(0.0, min(1.0, float(error_rate)))

    def set_bar_lag_sec(
        self,
        account_id: str,
        lag_sec: float,
        *,
        symbol: Optional[str] = None,
    ) -> None:
        key = f"{account_id}:{symbol}" if symbol else str(account_id)
        val = max(0.0, float(lag_sec))
        with self._state_lock:
            self._bar_lag_sec[key] = val
        labels = {"account_id": str(account_id)}
        if symbol:
            labels["symbol"] = str(symbol)
        self.registry.set_gauge(
            "exbot_signal_bar_lag_seconds",
            val,
            labels,
            help_text="Observed 4h signal bar close to execution lag in seconds.",
        )

    def set_ledger_drift(
        self,
        account_id: str,
        has_drift: bool,
        *,
        detail: Optional[str] = None,
    ) -> None:
        with self._state_lock:
            self._ledger_drift[str(account_id)] = {
                "has_drift": bool(has_drift),
                "detail": detail,
            }

    def set_account_status(
        self,
        account_id: str,
        status: str,
        *,
        circuit_breaker: str = "closed",
        exchange: Optional[str] = None,
        detail: Optional[str] = None,
        execution_mode: Optional[str] = None,
        paper_equity: Optional[Any] = None,
        paper_open_positions: Optional[int] = None,
        paper_open_orders: Optional[int] = None,
    ) -> None:
        entry: Dict[str, Any] = {
            "status": status,
            "circuit_breaker": circuit_breaker,
        }
        if exchange is not None:
            entry["exchange"] = exchange
        if detail is not None:
            entry["detail"] = detail
        if execution_mode is not None:
            entry["execution_mode"] = str(execution_mode)
        if paper_equity is not None:
            entry["paper_equity"] = str(paper_equity)
        if paper_open_positions is not None:
            entry["paper_open_positions"] = int(paper_open_positions)
        if paper_open_orders is not None:
            entry["paper_open_orders"] = int(paper_open_orders)
        with self._state_lock:
            self._accounts[account_id] = entry

    def set_audit_status(
        self,
        account_id: str,
        *,
        draining_active: bool,
        draining_reason: Optional[str] = None,
        level: str = "OK",
        cusum_sigma: Optional[float] = None,
        dd_pct: Optional[float] = None,
    ) -> None:
        entry: Dict[str, Any] = {
            "draining_active": bool(draining_active),
            "draining_reason": draining_reason,
            "level": str(level or ("L2_PROTECT" if draining_active else "OK")),
        }
        if cusum_sigma is not None:
            entry["cusum_sigma"] = float(cusum_sigma)
        if dd_pct is not None:
            entry["dd_pct"] = float(dd_pct)
        with self._state_lock:
            self._audit_status[str(account_id)] = entry
        self.registry.set_gauge(
            "exbot_audit_draining",
            1.0 if draining_active else 0.0,
            {"account_id": str(account_id)},
            help_text="Whether account is in L2 self-audit draining protection (1=yes, 0=no).",
        )

    def remove_account(self, account_id: str) -> None:
        acc = str(account_id)
        with self._state_lock:
            self._accounts.pop(acc, None)
            self._audit_status.pop(acc, None)
            self._api_call_events.pop(acc, None)
            self._api_error_rates.pop(acc, None)
            self._ledger_drift.pop(acc, None)

    async def _run_single_sqlite_probe(
        self,
        db_path: Optional[Path],
        check_fn: Optional[SqliteCheckFn],
    ) -> Tuple[bool, Optional[str]]:
        try:
            if check_fn is not None:
                result = check_fn()
                if inspect.isawaitable(result):
                    ok = bool(await asyncio.wait_for(result, timeout=self._check_timeout_sec))
                else:
                    ok = bool(result)
                return ok, None
            if db_path is not None:
                ok = await asyncio.wait_for(
                    asyncio.to_thread(check_sqlite_health, db_path, self._check_timeout_sec),
                    timeout=self._check_timeout_sec,
                )
                return ok, None
            return True, None
        except (asyncio.TimeoutError, OSError, sqlite3.Error, RuntimeError, ValueError) as exc:
            logger.warning("Health check SQLite probe raised error (%s): %s", db_path, exc)
            return False, f"{type(exc).__name__}: {exc}"

    async def _run_sqlite_check(self) -> bool:
        if self._sqlite_check is not None:
            result = self._sqlite_check()
            if inspect.isawaitable(result):
                return bool(await asyncio.wait_for(result, timeout=self._check_timeout_sec))
            return bool(result)
        if self._sqlite_path is not None:
            return await asyncio.wait_for(
                asyncio.to_thread(check_sqlite_health, self._sqlite_path, self._check_timeout_sec),
                timeout=self._check_timeout_sec,
            )
        return True

    async def evaluate_liveness(self) -> Tuple[int, Dict[str, Any]]:
        """P1-03 ``GET /livez``：仅检进程存活、主循环心跳未超时与主 ``state_db`` 连通。

        人工 ``/pause`` 或 ``audit_draining`` 均返回 ``200``，防止守护编排误重启。
        """
        now = self._clock()
        with self._state_lock:
            uptime_sec = round(max(0.0, now - self._started_at), 3)
            last_hb = self._last_heartbeat_ts
            accounts_snapshot = {k: dict(v) for k, v in self._accounts.items()}
            audit_snapshot = {k: dict(v) for k, v in self._audit_status.items()}

        last_heartbeat_age_sec: Optional[float] = (
            round(max(0.0, now - last_hb), 3) if last_hb is not None else None
        )

        sqlite_ok, check_error = await self._run_single_sqlite_probe(
            self._sqlite_path, self._sqlite_check
        )

        status = "ok"
        reason: Optional[str] = None
        if not sqlite_ok:
            status = "unhealthy"
            reason = "state_db_unavailable"
        elif last_hb is None and (now - self._started_at) > self._startup_grace_sec:
            status = "startup_stalled"
            reason = "no_heartbeat_within_startup_grace"
        elif last_heartbeat_age_sec is not None and last_heartbeat_age_sec > self._heartbeat_timeout_sec:
            status = "unhealthy"
            reason = "heartbeat_timeout"

        paused_accounts = sorted(
            acc_id
            for acc_id, info in accounts_snapshot.items()
            if str(info.get("status", "")).lower() in {"paused", "halted"}
        )
        draining_accounts = sorted(
            acc_id
            for acc_id, info in audit_snapshot.items()
            if bool(info.get("draining_active", False))
        )

        alive = status == "ok"
        http_code = 200 if alive else 503
        payload: Dict[str, Any] = {
            "probe": "livez",
            "status": status,
            "alive": alive,
            "uptime_sec": uptime_sec,
            "last_heartbeat_age_sec": last_heartbeat_age_sec,
            "sqlite_ok": sqlite_ok,
            "paused_accounts": paused_accounts,
            "draining_accounts": draining_accounts,
        }
        if reason is not None:
            payload["reason"] = reason
        if check_error is not None:
            payload["error"] = check_error
        return http_code, payload

    async def evaluate_readiness(self) -> Tuple[int, Dict[str, Any]]:
        """P1-03 ``GET /readyz``：全检 WS 新鲜度、API 错误率、4h SLA、账本漂移与三库可用性。"""
        now = self._clock()
        live_code, live_payload = await self.evaluate_liveness()

        with self._state_lock:
            accounts_snapshot = {k: dict(v) for k, v in self._accounts.items()}
            audit_snapshot = {k: dict(v) for k, v in self._audit_status.items()}
            ws_samples = dict(self._ws_freshness_sec)
            explicit_err_rates = dict(self._api_error_rates)
            bar_lags = dict(self._bar_lag_sec)
            ledger_drifts = {k: dict(v) for k, v in self._ledger_drift.items()}
            cutoff = now - self._api_error_window_sec
            computed_err_rates: Dict[str, float] = {}
            for acc_id, dq in self._api_call_events.items():
                while dq and dq[0][0] < cutoff:
                    dq.popleft()
                if dq:
                    errs = sum(1 for _, ok in dq if not ok)
                    computed_err_rates[acc_id] = errs / float(len(dq))

        # 合并 MetricsRegistry 中上报的 WS 新鲜度样本（如 supervisor 直接写入 registry）
        for key, age in self.registry.get_ws_freshness_samples().items():
            ws_samples.setdefault(key, age)

        telemetry_ok, telemetry_err = await self._run_single_sqlite_probe(
            self._telemetry_db_path, self._telemetry_db_check
        )
        audit_db_ok, audit_db_err = await self._run_single_sqlite_probe(
            self._audit_db_path, self._audit_db_check
        )

        reasons: List[str] = []
        liveness_ok = live_code == 200
        if not liveness_ok:
            reasons.append(str(live_payload.get("reason") or "liveness_failed"))

        # 1. Accounts & self-audit draining check
        accounts_ok = True
        for acc_id, info in accounts_snapshot.items():
            acc_status = str(info.get("status", "ok")).lower()
            cb_state = str(info.get("circuit_breaker", "closed")).lower()
            if acc_status in {"unhealthy", "down", "error", "fatal", "degraded", "paused", "halted"}:
                accounts_ok = False
                reasons.append(f"account_{acc_id}_{acc_status}")
            elif cb_state in {"open", "tripped"}:
                accounts_ok = False
                reasons.append(f"account_{acc_id}_circuit_breaker_{cb_state}")
        for acc_id, ainfo in audit_snapshot.items():
            if bool(ainfo.get("draining_active", False)):
                accounts_ok = False
                reasons.append(f"account_{acc_id}_audit_draining")

        # 2. WS freshness (< 60s)
        max_ws_age: Optional[float] = max(ws_samples.values()) if ws_samples else None
        ws_ok = max_ws_age is None or max_ws_age < self._ws_freshness_threshold_sec
        if not ws_ok:
            reasons.append(
                f"ws_stale:{round(max_ws_age or 0.0, 2)}s>={self._ws_freshness_threshold_sec}s"
            )

        # 3. Recent-window API error rate
        merged_err_rates = dict(computed_err_rates)
        merged_err_rates.update(explicit_err_rates)
        max_err_rate: float = max(merged_err_rates.values()) if merged_err_rates else 0.0
        api_err_ok = max_err_rate <= self._api_error_rate_threshold
        if not api_err_ok:
            reasons.append(
                f"api_error_rate:{round(max_err_rate, 4)}>{self._api_error_rate_threshold}"
            )

        # 4. 4h signal bar lag SLA (< 900s)
        max_bar_lag: Optional[float] = max(bar_lags.values()) if bar_lags else None
        bar_lag_ok = max_bar_lag is None or max_bar_lag < self._bar_lag_sla_sec
        if not bar_lag_ok:
            reasons.append(
                f"bar_lag_sla_breach:{round(max_bar_lag or 0.0, 1)}s>={self._bar_lag_sla_sec}s"
            )

        # 5. Ledger drift
        drifted_accounts = sorted(
            acc_id for acc_id, dinfo in ledger_drifts.items() if bool(dinfo.get("has_drift", False))
        )
        ledger_ok = len(drifted_accounts) == 0
        if not ledger_ok:
            reasons.append(f"ledger_drift:{','.join(drifted_accounts)}")

        # 6. Secondary SQLite DBs (telemetry.db & self_audit.db)
        if not telemetry_ok:
            reasons.append("telemetry_db_unavailable")
        if not audit_db_ok:
            reasons.append("audit_db_unavailable")

        ready = (
            liveness_ok
            and accounts_ok
            and ws_ok
            and api_err_ok
            and bar_lag_ok
            and ledger_ok
            and telemetry_ok
            and audit_db_ok
        )
        http_code = 200 if ready else 503
        payload: Dict[str, Any] = {
            "probe": "readyz",
            "status": "ready" if ready else "not_ready",
            "ready": ready,
            "uptime_sec": live_payload["uptime_sec"],
            "last_heartbeat_age_sec": live_payload["last_heartbeat_age_sec"],
            "sqlite_ok": live_payload["sqlite_ok"],
            "telemetry_db_ok": telemetry_ok,
            "audit_db_ok": audit_db_ok,
            "checks": {
                "liveness": {"ok": liveness_ok, "status": live_payload["status"]},
                "accounts": {"ok": accounts_ok},
                "ws_freshness": {
                    "ok": ws_ok,
                    "max_age_sec": round(max_ws_age, 3) if max_ws_age is not None else None,
                    "threshold_sec": self._ws_freshness_threshold_sec,
                },
                "api_error_rate": {
                    "ok": api_err_ok,
                    "max_rate": round(max_err_rate, 4),
                    "threshold": self._api_error_rate_threshold,
                },
                "bar_lag_sla": {
                    "ok": bar_lag_ok,
                    "max_lag_sec": round(max_bar_lag, 3) if max_bar_lag is not None else None,
                    "threshold_sec": self._bar_lag_sla_sec,
                },
                "ledger_drift": {
                    "ok": ledger_ok,
                    "drifted_accounts": drifted_accounts,
                },
                "telemetry_db": {
                    "ok": telemetry_ok,
                    **({"error": telemetry_err} if telemetry_err else {}),
                },
                "audit_db": {
                    "ok": audit_db_ok,
                    **({"error": audit_db_err} if audit_db_err else {}),
                },
            },
            "reasons": reasons,
            "accounts": accounts_snapshot,
            "self_audit": audit_snapshot,
        }
        return http_code, payload

    async def evaluate_health(self) -> Tuple[int, Dict[str, Any]]:
        """兼容路由 ``GET /healthz``：评估服务健康状态并附带结构化诊断字段。"""
        now = self._clock()
        with self._state_lock:
            uptime_sec = round(max(0.0, now - self._started_at), 3)
            last_hb = self._last_heartbeat_ts
            accounts_snapshot = {k: dict(v) for k, v in self._accounts.items()}
            audit_snapshot = {k: dict(v) for k, v in self._audit_status.items()}

        last_heartbeat_age_sec: Optional[float] = (
            round(max(0.0, now - last_hb), 3) if last_hb is not None else None
        )

        sqlite_ok = False
        check_error: Optional[str] = None
        try:
            sqlite_ok = await self._run_sqlite_check()
        except (asyncio.TimeoutError, OSError, sqlite3.Error, RuntimeError, ValueError) as exc:
            logger.warning("Health check SQLite probe raised error: %s", exc)
            sqlite_ok = False
            check_error = f"{type(exc).__name__}: {exc}"

        telemetry_ok, _ = await self._run_single_sqlite_probe(
            self._telemetry_db_path, self._telemetry_db_check
        )
        audit_db_ok, _ = await self._run_single_sqlite_probe(
            self._audit_db_path, self._audit_db_check
        )

        status = "ok"
        reason: Optional[str] = None
        if not sqlite_ok:
            status = "unhealthy"
        elif last_hb is None and (now - self._started_at) > self._startup_grace_sec:
            status = "startup_stalled"
            reason = "no_heartbeat_within_startup_grace"
        elif last_heartbeat_age_sec is not None and last_heartbeat_age_sec > self._heartbeat_timeout_sec:
            status = "unhealthy"
        elif (
            last_heartbeat_age_sec is not None
            and self._degraded_heartbeat_sec is not None
            and last_heartbeat_age_sec > self._degraded_heartbeat_sec
        ):
            status = "degraded"

        for acc_info in accounts_snapshot.values():
            acc_status = str(acc_info.get("status", "ok")).lower()
            cb_state = str(acc_info.get("circuit_breaker", "closed")).lower()
            if acc_status in {"unhealthy", "down", "error", "fatal"}:
                status = "unhealthy"
                break
            if cb_state in {"open", "tripped"} or acc_status in {"degraded", "paused", "halted"}:
                if status == "ok":
                    status = "degraded"

        self.registry.set_up(status == "ok")
        http_code = 200 if status == "ok" else 503
        liveness_ok = bool(
            sqlite_ok
            and not (last_hb is None and (now - self._started_at) > self._startup_grace_sec)
            and not (last_heartbeat_age_sec is not None and last_heartbeat_age_sec > self._heartbeat_timeout_sec)
        )
        payload: Dict[str, Any] = {
            "probe": "healthz",
            "status": status,
            "liveness_ok": liveness_ok,
            "uptime_sec": uptime_sec,
            "last_heartbeat_age_sec": last_heartbeat_age_sec,
            "sqlite_ok": sqlite_ok,
            "telemetry_db_ok": telemetry_ok,
            "audit_db_ok": audit_db_ok,
            "accounts": accounts_snapshot,
            "self_audit": audit_snapshot,
        }
        if reason is not None:
            payload["reason"] = reason
        if check_error is not None:
            payload["error"] = check_error
        return http_code, payload

    async def start(self) -> None:
        if self._server is not None:
            return
        self._started_at = self._clock()
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self.port,
        )
        logger.info("HealthMetricsServer listening on %s:%s", self.bound_host, self.bound_port)

    async def stop(self) -> None:
        if self._server is None:
            return
        server = self._server
        self._server = None
        server.close()
        await server.wait_closed()
        logger.info("HealthMetricsServer stopped")

    async def __aenter__(self) -> "HealthMetricsServer":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not raw_line:
                return
            request_line = raw_line.decode("latin-1", errors="replace").strip()
            # Drain HTTP headers up to empty line.
            for _ in range(64):
                hdr = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not hdr or hdr in {b"\r\n", b"\n"}:
                    break

            parts = request_line.split(" ")
            if len(parts) < 2:
                await self._write_response(
                    writer,
                    400,
                    "Bad Request",
                    JSON_CONTENT_TYPE,
                    json.dumps({"error": "bad_request"}).encode("utf-8"),
                )
                return

            method = parts[0].upper()
            path = parts[1].split("?", 1)[0]

            if method not in {"GET", "HEAD"}:
                await self._write_response(
                    writer,
                    405,
                    "Method Not Allowed",
                    JSON_CONTENT_TYPE,
                    json.dumps({"error": "method_not_allowed"}).encode("utf-8"),
                    head_only=False,
                )
                return

            head_only = method == "HEAD"

            if path in {"/livez", "/readyz", "/healthz"}:
                eval_fn = (
                    self.evaluate_liveness
                    if path == "/livez"
                    else (self.evaluate_readiness if path == "/readyz" else self.evaluate_health)
                )
                try:
                    code, payload = await asyncio.wait_for(
                        eval_fn(),
                        timeout=self._check_timeout_sec + 1.0,
                    )
                except asyncio.TimeoutError:
                    code = 503
                    payload = {
                        "probe": path.lstrip("/"),
                        "status": "unhealthy",
                        "uptime_sec": round(max(0.0, self._clock() - self._started_at), 3),
                        "last_heartbeat_age_sec": None,
                        "sqlite_ok": False,
                        "accounts": {},
                        "error": "health_check_timeout",
                    }
                reason = "OK" if code == 200 else "Service Unavailable"
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                await self._write_response(
                    writer,
                    code,
                    reason,
                    JSON_CONTENT_TYPE,
                    body,
                    head_only=head_only,
                )
                return

            if path == "/metrics":
                body = self.registry.render().encode("utf-8")
                await self._write_response(
                    writer,
                    200,
                    "OK",
                    PROMETHEUS_CONTENT_TYPE,
                    body,
                    head_only=head_only,
                )
                return

            await self._write_response(
                writer,
                404,
                "Not Found",
                JSON_CONTENT_TYPE,
                json.dumps({"error": "not_found", "path": path}).encode("utf-8"),
                head_only=head_only,
            )
        except (asyncio.TimeoutError, ConnectionError, OSError) as exc:
            logger.debug("HealthMetricsServer client connection closed early: %s", exc)
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except (ConnectionError, OSError) as exc:
                logger.debug("HealthMetricsServer writer close ignored: %s", exc)

    @staticmethod
    async def _write_response(
        writer: asyncio.StreamWriter,
        status_code: int,
        reason: str,
        content_type: str,
        body: bytes,
        *,
        head_only: bool = False,
    ) -> None:
        header = (
            f"HTTP/1.1 {status_code} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("ascii")
        writer.write(header)
        if not head_only:
            writer.write(body)
        await writer.drain()


__all__ = [
    "DEFAULT_API_ERROR_RATE_THRESHOLD",
    "DEFAULT_API_ERROR_WINDOW_SEC",
    "DEFAULT_BAR_LAG_SLA_SEC",
    "DEFAULT_HEALTH_HOST",
    "DEFAULT_HEALTH_PORT",
    "DEFAULT_WS_FRESHNESS_THRESHOLD_SEC",
    "HealthMetricsServer",
    "JSON_CONTENT_TYPE",
    "MetricsRegistry",
    "PROMETHEUS_CONTENT_TYPE",
    "check_sqlite_health",
]
