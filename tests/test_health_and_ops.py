"""Wave 2 运维、监控、CI 与文档脱敏回归测试（P2-09 / P0-14 / P1-10）。"""

from __future__ import annotations

import asyncio
import configparser
import json
import re
import sqlite3
from pathlib import Path
from typing import Dict, Tuple

import pytest
import yaml

from exbot.health import (
    HealthMetricsServer,
    MetricsRegistry,
    PROMETHEUS_CONTENT_TYPE,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


async def _http_request(
    host: str,
    port: int,
    method: str = "GET",
    path: str = "/healthz",
) -> Tuple[int, Dict[str, str], str]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        req = f"{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
        writer.write(req.encode("ascii"))
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=5.0)
    finally:
        writer.close()
        await writer.wait_closed()

    head, _, body = raw.partition(b"\r\n\r\n")
    header_lines = head.decode("latin-1").split("\r\n")
    status_code = int(header_lines[0].split(" ")[1])
    headers: Dict[str, str] = {}
    for line in header_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_code, headers, body.decode("utf-8")


@pytest.mark.asyncio
async def test_healthz_ok_degraded_and_unhealthy(tmp_path: Path) -> None:
    db_file = tmp_path / "state.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    now = [1_700_000_000.0]

    server = HealthMetricsServer(
        host="127.0.0.1",
        port=0,
        sqlite_path=db_file,
        heartbeat_timeout_sec=60.0,
        degraded_heartbeat_sec=20.0,
        clock=lambda: now[0],
    )

    async with server:
        host, port = server.bound_host, server.bound_port
        assert port > 0

        # 1. Healthy state -> 200 OK
        server.record_heartbeat(now[0])
        server.set_account_status("bn_sub_trend", "ok", circuit_breaker="closed", exchange="binance")
        now[0] += 5.0

        code, headers, body = await _http_request(host, port, "GET", "/healthz")
        assert code == 200
        assert "application/json" in headers["content-type"]
        payload = json.loads(body)
        assert payload["status"] == "ok"
        assert payload["sqlite_ok"] is True
        assert payload["uptime_sec"] == pytest.approx(5.0, abs=0.01)
        assert payload["last_heartbeat_age_sec"] == pytest.approx(5.0, abs=0.01)
        assert payload["accounts"]["bn_sub_trend"]["circuit_breaker"] == "closed"

        # 2. Degraded state (account circuit breaker open) -> 503
        server.set_account_status("bn_sub_trend", "paused", circuit_breaker="open", exchange="binance")
        code, _, body = await _http_request(host, port, "GET", "/healthz")
        assert code == 503
        payload = json.loads(body)
        assert payload["status"] == "degraded"
        assert payload["accounts"]["bn_sub_trend"]["circuit_breaker"] == "open"

        # Restore account, advance clock past heartbeat timeout -> unhealthy 503
        server.set_account_status("bn_sub_trend", "ok", circuit_breaker="closed", exchange="binance")
        now[0] += 100.0
        code, _, body = await _http_request(host, port, "GET", "/healthz")
        assert code == 503
        payload = json.loads(body)
        assert payload["status"] == "unhealthy"
        assert payload["last_heartbeat_age_sec"] > 60.0


@pytest.mark.asyncio
async def test_healthz_sqlite_failure_and_timeout_return_503() -> None:
    async def slow_sqlite_check() -> bool:
        await asyncio.sleep(1.0)
        return True

    server = HealthMetricsServer(
        host="127.0.0.1",
        port=0,
        sqlite_check=slow_sqlite_check,
        check_timeout_sec=0.05,
    )
    async with server:
        code, _, body = await _http_request(server.bound_host, server.bound_port, "GET", "/healthz")
        assert code == 503
        payload = json.loads(body)
        assert payload["status"] == "unhealthy"
        assert payload["sqlite_ok"] is False
        assert "TimeoutError" in payload.get("error", "")


@pytest.mark.asyncio
async def test_metrics_prometheus_format_and_updates() -> None:
    registry = MetricsRegistry()
    server = HealthMetricsServer(host="127.0.0.1", port=0, registry=registry)

    async with server:
        host, port = server.bound_host, server.bound_port

        server.record_heartbeat(1_700_000_123.5)
        registry.set_active_positions("bn_sub_trend", "binance", 2)
        registry.inc_api_errors("bn_sub_trend", "binance", 1)
        registry.inc_api_errors("bn_sub_trend", "binance", 2)
        registry.set_ws_freshness("bn_sub_trend", "SOXL/USDT:USDT", 0.42)
        registry.observe_reconcile_duration("bn_sub_trend", 0.135)
        registry.observe_order_latency("bn_sub_trend", 0.087)

        code, headers, body = await _http_request(host, port, "GET", "/metrics")
        assert code == 200
        assert headers["content-type"] == PROMETHEUS_CONTENT_TYPE

        expected_fragments = [
            "# TYPE exbot_up gauge",
            "exbot_up 1",
            "# TYPE exbot_loop_heartbeat_timestamp_seconds gauge",
            "exbot_loop_heartbeat_timestamp_seconds 1700000123.5",
            "# TYPE exbot_active_positions gauge",
            'exbot_active_positions{account_id="bn_sub_trend",exchange="binance"} 2',
            "# TYPE exbot_api_errors_total counter",
            'exbot_api_errors_total{account_id="bn_sub_trend",exchange="binance"} 3',
            "# TYPE exbot_ws_freshness_seconds gauge",
            'exbot_ws_freshness_seconds{account_id="bn_sub_trend",symbol="SOXL/USDT:USDT"} 0.42',
            "# TYPE exbot_reconcile_duration_seconds gauge",
            'exbot_reconcile_duration_seconds{account_id="bn_sub_trend"} 0.135',
            "# TYPE exbot_order_latency_seconds gauge",
            'exbot_order_latency_seconds{account_id="bn_sub_trend"} 0.087',
        ]
        for frag in expected_fragments:
            assert frag in body, f"Missing Prometheus line: {frag}"

        # Verify dynamic metric update reflects on subsequent scrape
        registry.set_active_positions("bn_sub_trend", "binance", 5)
        registry.inc_api_errors("bn_sub_trend", "binance", 1)
        code2, _, body2 = await _http_request(host, port, "GET", "/metrics")
        assert code2 == 200
        assert 'exbot_active_positions{account_id="bn_sub_trend",exchange="binance"} 5' in body2
        assert 'exbot_api_errors_total{account_id="bn_sub_trend",exchange="binance"} 4' in body2

        # Verify 404 & 405 error paths
        code_404, _, _ = await _http_request(host, port, "GET", "/unknown")
        assert code_404 == 404
        code_405, _, _ = await _http_request(host, port, "POST", "/healthz")
        assert code_405 == 405


def test_agents_md_sanitized_and_updated() -> None:
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "i-j6c74844s8j8e3a1kitw" not in agents_md
    assert "<ECS_INSTANCE_ID>" in agents_md
    assert "exbot accounts" in agents_md
    assert "exbot multi-watch" in agents_md
    assert "/healthz" in agents_md


def test_legacy_audit_doc_archived_banner() -> None:
    audit_doc = (REPO_ROOT / "docs" / "EXECUTION_BASE_AUDIT_AND_OPTIMIZATION.md").read_text(
        encoding="utf-8"
    )
    top_lines = "\n".join(audit_doc.splitlines()[:5])
    assert "已归档" in top_lines or "ARCHIVED" in top_lines
    assert "docs/FRAMEWORK_AUDIT_AND_ITERATION_BLUEPRINT.md" in top_lines


def test_systemd_service_template_valid() -> None:
    service_path = REPO_ROOT / "deploy" / "exbot.service"
    assert service_path.is_file()

    # systemd units may repeat keys like Environment=; disable strict duplicate check
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read(service_path, encoding="utf-8")
    assert set(parser.sections()) >= {"Unit", "Service", "Install"}

    svc = parser["Service"]
    assert svc.get("KillSignal") == "SIGTERM"
    assert svc.get("TimeoutStopSec") == "30"
    assert svc.get("Restart") == "on-failure"
    assert svc.get("RestartSec") == "5"
    assert svc.get("EnvironmentFile")
    assert svc.get("ProtectSystem") == "strict"


def test_dockerfile_valid() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile
    assert "requirements.lock" in dockerfile
    assert re.search(r"^\s*USER\s+(?!root\b)\S+", dockerfile, flags=re.MULTILINE)
    assert "HEALTHCHECK" in dockerfile
    assert "/healthz" in dockerfile


def test_env_example_complete_and_safe() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    required_keys = [
        "BN_SUB_TREND_API_KEY",
        "BN_SUB_TREND_API_SECRET",
        "OKX_SUB_MR_API_KEY",
        "OKX_SUB_MR_API_SECRET",
        "OKX_SUB_MR_API_PASSPHRASE",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_USER_IDS",
        "EXBOT_HEALTH_PORT",
    ]
    for key in required_keys:
        assert f"{key}=" in env_example
    # Ensure no obvious real AWS/Telegram/hex production secrets are leaked
    assert "i-j6c74844s8j8e3a1kitw" not in env_example


def test_requirements_lock_valid() -> None:
    lock_path = REPO_ROOT / "requirements.lock"
    assert lock_path.is_file()
    lines = [
        line.strip()
        for line in lock_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(lines) >= 8
    pinned: Dict[str, str] = {}
    for line in lines:
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.*+-]+)", line)
        assert match is not None, f"Invalid pinned requirement line: {line}"
        pinned[match.group(1).lower()] = match.group(2)

    for pkg in ("ccxt", "mcp", "pyyaml", "python-dotenv", "requests", "websockets", "pytest", "pytest-asyncio"):
        assert pkg in pinned, f"Missing locked dependency: {pkg}"


def test_github_ci_workflow_valid() -> None:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    data = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    # PyYAML parses unquoted `on:` as boolean True in YAML 1.1
    triggers = data.get("on", data.get(True))
    assert isinstance(triggers, dict)
    assert "push" in triggers
    assert "pull_request" in triggers

    raw_text = ci_path.read_text(encoding="utf-8")
    assert 'pytest -m "not network"' in raw_text
    assert "ruff check" in raw_text
    assert "S110" in raw_text
    assert "BLE001" in raw_text
    assert "mypy" in raw_text
