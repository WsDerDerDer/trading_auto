# -*- coding: utf-8 -*-
"""Wave 3 Track 4 回归测试（AUD-SR-P2-01 ~ AUD-SR-P2-04）。

覆盖：
1. AUD-SR-P2-01: supervisor.py WAL TRUNCATE checkpoint 与历史审计归档通过 asyncio.to_thread
   在工作线程执行（兼容 check_same_thread=True 的主线程 IntentStore，且不阻塞异步事件循环）；
2. AUD-SR-P2-02: health.py /healthz 启动宽限期与启动卡死探测（超时无首次心跳返回 503 startup_stalled）；
3. AUD-SR-P2-03: cli.py multi-watch 与 review 默认 --state-db 路径统一 + live.py audit_state_dir
   默认锚定 state_db 同级 audit/ 目录，摆脱 CWD 依赖；
4. AUD-SR-P2-04: v4.5 示例配置 client_id_prefix <= 4 校验 + live.py 多账号启动非阻断 WARNING 提示。
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from exbot.account_context import AccountContext
from exbot.cli import build_parser
from exbot.health import HealthMetricsServer
from exbot.live import (
    AccountBackendRouter,
    emit_multi_account_startup_warnings,
    resolve_default_audit_state_dir,
    run_multi_account_daemon,
)
from exbot.risk import AccountRiskPolicy
from exbot.runner import ExecutionRunner, RunnerConfig
from exbot.store import IntentStore
from exbot.supervisor import MultiAccountSupervisor
from exexec.accounts import (
    RECOMMENDED_MAX_CLIENT_ID_PREFIX_LEN,
    AccountProfile,
    AccountRegistry,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class _MinimalBackend:
    """最小化可运行后端桩，用于构造 AccountContext 与多账号守护单测。"""

    def __init__(self, *, exchange: str = "binance", sandbox: bool = True) -> None:
        self.exchange = exchange
        self.sandbox = sandbox
        self.is_paper_backend = False

    async def load_markets(self) -> Dict[str, Any]:
        return {}

    async def fetch_balance(self) -> Dict[str, Any]:
        return {"USDT": {"free": Decimal("10000"), "total": Decimal("10000")}}

    async def fetch_positions(self, symbols: Optional[List[str]] = None) -> List[Any]:
        return []

    async def fetch_open_orders(self, symbol: Optional[str] = None) -> List[Any]:
        return []

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        return {"last": Decimal("50000")}

    async def close(self) -> None:
        return None


class _StubRouter(AccountBackendRouter):
    def __init__(self, registry: AccountRegistry, backends: Dict[str, _MinimalBackend]) -> None:
        super().__init__(registry)
        self._stub_backends = backends

    def get_backend(self, account_id: str, *, expect_sandbox: Optional[bool] = None) -> Any:
        return self._stub_backends[account_id]

    async def close_all(self) -> None:
        return None


def _make_context(store: IntentStore, account_id: str = "acc_a") -> AccountContext:
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(
            max_single_risk_quote=Decimal("100"),
            max_daily_loss_quote=Decimal("500"),
            max_open_positions=4,
        ),
        store=store,
        backend=_MinimalBackend(),
        config=RunnerConfig(shadow_mode=True),
        account_id=account_id,
    )
    return AccountContext(
        account_id=account_id,
        exchange="binance",
        environment="sandbox",
        runner=runner,
        risk_guard=runner.risk_guard,
        symbols=["BTC/USDT:USDT"],
    )


async def _http_get(host: str, port: int, path: str) -> Tuple[int, str]:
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
    return status_code, body.decode("utf-8")


# --------------------------------------------------------------------------- #
# 1. AUD-SR-P2-01: supervisor.py WAL TRUNCATE & archive offloaded via to_thread
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p2_01_maintenance_real_sqlite_runs_in_worker_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实文件型 IntentStore（主线程 check_same_thread=True）在工作线程安全完成 WAL 与归档。"""
    db_path = tmp_path / "exbot_state.sqlite"
    store = IntentStore(db_path)
    try:
        now_ms = 1_760_000_000_000
        old_ts_ms = now_ms - 40 * 86_400_000
        recent_ts_ms = now_ms - 2 * 86_400_000

        store.record_event("intent_old", "ORDER_FILLED", {"pnl": "12.5"}, ts_ms=old_ts_ms, account_id="acc_a")
        store.record_event("intent_new", "ORDER_FILLED", {"pnl": "3.0"}, ts_ms=recent_ts_ms, account_id="acc_a")

        ctx = _make_context(store, "acc_a")
        sup = MultiAccountSupervisor(contexts={"acc_a": ctx}, store=store)

        main_tid = threading.get_ident()
        observed_tids: List[int] = []
        orig_to_thread = asyncio.to_thread

        async def _tracking_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
            def _wrapped(*a: Any, **kw: Any) -> Any:
                observed_tids.append(threading.get_ident())
                return func(*a, **kw)

            return await orig_to_thread(_wrapped, *args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", _tracking_to_thread)

        await sup._run_maintenance_cycle(now_ms=now_ms)

        # WAL checkpoint + daily audit archive 均通过 asyncio.to_thread 在非主线程执行
        assert len(observed_tids) >= 2
        assert all(tid != main_tid for tid in observed_tids)

        # 验证归档文件落盘且旧记录已从 SQLite 清理、新记录保留
        archive_dir = tmp_path / "audit_archive"
        archive_files = list(archive_dir.glob("audit_events_*.jsonl"))
        assert len(archive_files) == 1
        lines = [json.loads(line) for line in archive_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1
        assert lines[0]["intent_id"] == "intent_old"

        remaining = store._conn.execute("SELECT intent_id FROM audit_events").fetchall()
        assert [r["intent_id"] for r in remaining] == ["intent_new"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_aud_sr_p2_01_maintenance_does_not_block_event_loop(tmp_path: Path) -> None:
    """慢速 WAL checkpoint 与归档 I/O 不得阻塞主事件循环中的异步心跳协程。"""
    main_tid = threading.get_ident()
    call_threads: Dict[str, int] = {}

    class _SlowStore:
        def __init__(self, db_path: Path) -> None:
            self.db_path = str(db_path)

        def wal_checkpoint(self, mode: str = "TRUNCATE") -> Tuple[int, int, int]:
            call_threads["wal"] = threading.get_ident()
            time.sleep(0.12)
            return (0, 10, 10)

        def archive_old_audit_events(self, older_than_ts_ms: int, *, archive_path: Optional[Path] = None) -> int:
            call_threads["archive"] = threading.get_ident()
            time.sleep(0.12)
            return 5

    mem_store = IntentStore(":memory:")
    try:
        ctx = _make_context(mem_store, "acc_a")
        slow_store = _SlowStore(tmp_path / "slow.sqlite")
        sup = MultiAccountSupervisor(contexts={"acc_a": ctx}, store=slow_store)  # type: ignore[arg-type]

        ticks = 0
        done = asyncio.Event()

        async def _heartbeat_ticker() -> None:
            nonlocal ticks
            while not done.is_set():
                ticks += 1
                await asyncio.sleep(0.02)

        ticker_task = asyncio.create_task(_heartbeat_ticker())
        try:
            await sup._run_maintenance_cycle(now_ms=1_760_000_000_000)
        finally:
            done.set()
            await ticker_task

        assert call_threads["wal"] != main_tid
        assert call_threads["archive"] != main_tid
        # 在 ~0.24s 阻塞 I/O 期间，异步心跳至少顺利推进多次（证明事件循环未被卡死）
        assert ticks >= 4
    finally:
        mem_store.close()


@pytest.mark.asyncio
async def test_aud_sr_p2_01_memory_store_maintenance_safe() -> None:
    """内存型 IntentStore(':memory:') 执行维护循环安全无异常。"""
    store = IntentStore(":memory:")
    try:
        ctx = _make_context(store, "acc_a")
        sup = MultiAccountSupervisor(contexts={"acc_a": ctx}, store=store)
        await sup._run_maintenance_cycle(now_ms=1_760_000_000_000)
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# 2. AUD-SR-P2-02: health.py startup_grace_sec & startup_stalled (503)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p2_02_startup_grace_and_stalled_503() -> None:
    """宽限期内未收到首次心跳保持 200 ok；超过 startup_grace_sec 仍无心跳返回 503 startup_stalled。"""
    now = [1_700_000_000.0]
    server = HealthMetricsServer(
        host="127.0.0.1",
        port=0,
        startup_grace_sec=30.0,
        heartbeat_timeout_sec=60.0,
        clock=lambda: now[0],
    )

    async with server:
        host, port = server.bound_host, server.bound_port
        assert server.started_at == pytest.approx(1_700_000_000.0)
        assert server.startup_grace_sec == pytest.approx(30.0)

        # 1. 宽限期内（25s <= 30s），未收到首次心跳仍返回 200 ok（兼容现有探活）
        now[0] += 25.0
        code, body = await _http_get(host, port, "/healthz")
        payload = json.loads(body)
        assert code == 200
        assert payload["status"] == "ok"
        assert payload["last_heartbeat_age_sec"] is None
        assert "reason" not in payload

        # 2. 超过宽限期（35s > 30s）仍未收到首次心跳 -> 503 startup_stalled
        now[0] += 10.0
        code, body = await _http_get(host, port, "/healthz")
        payload = json.loads(body)
        assert code == 503
        assert payload["status"] == "startup_stalled"
        assert payload["reason"] == "no_heartbeat_within_startup_grace"
        assert payload["last_heartbeat_age_sec"] is None
        assert payload["uptime_sec"] == pytest.approx(35.0, abs=0.01)

        # Prometheus exbot_up 指标应同步置 0
        m_code, m_body = await _http_get(host, port, "/metrics")
        assert m_code == 200
        assert "exbot_up 0" in m_body

        # 3. 收到首次心跳后立即恢复 200 ok
        server.record_heartbeat(now[0])
        now[0] += 2.0
        code, body = await _http_get(host, port, "/healthz")
        payload = json.loads(body)
        assert code == 200
        assert payload["status"] == "ok"
        assert "reason" not in payload
        assert payload["last_heartbeat_age_sec"] == pytest.approx(2.0, abs=0.01)


# --------------------------------------------------------------------------- #
# 3. AUD-SR-P2-03: cli.py unified --state-db & live.py CWD-independent audit_state_dir
# --------------------------------------------------------------------------- #


def test_aud_sr_p2_03_cli_multi_watch_and_review_state_db_unified() -> None:
    """cli.py 中 multi-watch 与 review 子命令的默认 --state-db 必须完全一致且对齐生产路径。"""
    parser = build_parser()
    mw_args = parser.parse_args(["multi-watch"])
    rv_args = parser.parse_args(["review"])
    assert mw_args.state_db == rv_args.state_db == "data/exbot_state.sqlite"


def test_aud_sr_p2_03_audit_state_dir_independent_of_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未显式传入 audit_state_dir 时，按 state_db 文件名隔离为 audit_<stem>，且不受 CWD 切换影响。"""
    db_file = tmp_path / "prod_data" / "exbot_state.sqlite"
    expected_audit_dir = db_file.resolve().parent / "audit_exbot_state"

    dir_a = tmp_path / "cwd_a"
    dir_b = tmp_path / "cwd_b"
    dir_a.mkdir()
    dir_b.mkdir()

    monkeypatch.chdir(dir_a)
    resolved_a = resolve_default_audit_state_dir(db_file)
    monkeypatch.chdir(dir_b)
    resolved_b = resolve_default_audit_state_dir(db_file)

    assert resolved_a == expected_audit_dir
    assert resolved_b == expected_audit_dir

    # 显式传入优先
    custom_dir = tmp_path / "custom_audit"
    assert resolve_default_audit_state_dir(db_file, audit_state_dir=custom_dir) == custom_dir

    # :memory: 安全回退
    mem_resolved = resolve_default_audit_state_dir(":memory:")
    assert mem_resolved.name == "state"


@pytest.mark.asyncio
async def test_aud_sr_p2_03_daemon_writes_audit_next_to_state_db_not_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_multi_account_daemon 未显式指定 audit_state_dir 时，自审库落盘在 state_db 同级 audit_<stem>/ 目录。"""
    data_dir = tmp_path / "runtime_data"
    data_dir.mkdir()
    db_path = data_dir / "exbot_state.sqlite"

    other_cwd = tmp_path / "unrelated_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    profile = AccountProfile(
        account_id="sbx_a",
        exchange="binance",
        environment="sandbox",
        client_id_prefix="sbxa",
        default_symbol="BTC/USDT:USDT",
        runner={"shadow_mode": True},
    )
    registry = AccountRegistry({"sbx_a": profile})
    router = _StubRouter(registry, {"sbx_a": _MinimalBackend()})

    await run_multi_account_daemon(
        accounts_source=registry,
        strategies_source={"strategies": []},
        state_db=db_path,
        max_iterations=1,
        poll_interval_sec=0.01,
        router_override=router,
        health_port=0,
        install_signals=False,
    )

    assert (data_dir / "audit_exbot_state" / "self_audit.db").is_file()
    assert not (other_cwd / "state" / "self_audit.db").exists()


# --------------------------------------------------------------------------- #
# 4. AUD-SR-P2-04: v4.5 config prefix <= 4 & non-blocking startup WARNINGs
# --------------------------------------------------------------------------- #


def test_aud_sr_p2_04_v45_example_config_client_id_prefix_le_4() -> None:
    """官方唯一示例模板 btc_eth_joint_single_account_v45.yaml 的 client_id_prefix 必须 <= 4 字符。"""
    cfg_path = REPO_ROOT / "configs" / "examples" / "btc_eth_joint_single_account_v45.yaml"
    assert cfg_path.is_file()
    registry = AccountRegistry.from_yaml(cfg_path)
    assert len(registry) >= 1
    for acc_id, prof in registry.profiles.items():
        assert prof.client_id_prefix, f"{acc_id} 缺少 client_id_prefix"
        assert len(prof.client_id_prefix) <= RECOMMENDED_MAX_CLIENT_ID_PREFIX_LEN


def test_aud_sr_p2_04_startup_warnings_shared_env_and_long_prefix(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """多实盘账号共用默认根目录 .env 与 client_id_prefix > 4 字符时仅输出 WARNING 不抛异常。"""
    p_live_1 = AccountProfile(
        account_id="live_a",
        exchange="binance",
        environment="live",
        env_file=".env",
        client_id_prefix="longpx",  # 6 字符 > 4
    )
    p_live_2 = AccountProfile(
        account_id="live_b",
        exchange="okx",
        environment="live",
        env_file=None,  # 为空 -> 回退默认根目录 .env
        client_id_prefix="okb1",  # 4 字符合规
    )

    with caplog.at_level(logging.WARNING, logger="exbot.live"):
        warnings = emit_multi_account_startup_warnings([p_live_1, p_live_2])

    assert len(warnings) == 2
    assert any(".env" in w and "live_a" in w and "live_b" in w for w in warnings)
    assert any("longpx" in w and "long" in w and "4" in w for w in warnings)
    assert len(caplog.records) == 2
    assert all(rec.levelno == logging.WARNING for rec in caplog.records)


def test_aud_sr_p2_04_startup_warnings_clean_when_isolated_and_short_prefix(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """独立 .secrets/*.env 与 <= 4 字符前缀不产生任何告警；单实盘或纯 sandbox 不触发共享 .env 告警。"""
    p_live_1 = AccountProfile(
        account_id="live_a",
        exchange="binance",
        environment="live",
        env_file=".secrets/live_a.env",
        client_id_prefix="bna1",
    )
    p_live_2 = AccountProfile(
        account_id="live_b",
        exchange="okx",
        environment="live",
        env_file=".secrets/live_b.env",
        client_id_prefix="okb2",
    )
    with caplog.at_level(logging.WARNING, logger="exbot.live"):
        assert emit_multi_account_startup_warnings([p_live_1, p_live_2]) == []

    # 单实盘账号（即使 env_file 为空）与双 sandbox 账号均不触发多实盘共享 .env 告警
    p_single_live = AccountProfile(
        account_id="solo_live",
        exchange="binance",
        environment="live",
        env_file=None,
        client_id_prefix="sol1",
    )
    p_sbx_1 = AccountProfile(
        account_id="sbx_1",
        exchange="binance",
        environment="sandbox",
        env_file=".env",
        client_id_prefix="sbx1",
    )
    p_sbx_2 = AccountProfile(
        account_id="sbx_2",
        exchange="binance",
        environment="sandbox",
        env_file=None,
        client_id_prefix="sbx2",
    )
    with caplog.at_level(logging.WARNING, logger="exbot.live"):
        assert emit_multi_account_startup_warnings([p_single_live]) == []
        assert emit_multi_account_startup_warnings([p_sbx_1, p_sbx_2]) == []


@pytest.mark.asyncio
async def test_aud_sr_p2_04_daemon_emits_non_blocking_prefix_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """run_multi_account_daemon 初始化阶段对超长 client_id_prefix 输出 WARNING 且正常启动完成。"""
    p1 = AccountProfile(
        account_id="sbx_long",
        exchange="binance",
        environment="sandbox",
        client_id_prefix="toolong1",  # 8 字符（合法但 > 4）
        default_symbol="BTC/USDT:USDT",
        runner={"shadow_mode": True},
    )
    registry = AccountRegistry({"sbx_long": p1})
    router = _StubRouter(registry, {"sbx_long": _MinimalBackend()})

    with caplog.at_level(logging.WARNING, logger="exbot.live"):
        res = await run_multi_account_daemon(
            accounts_source=registry,
            strategies_source={"strategies": []},
            state_db=tmp_path / "state.sqlite",
            audit_state_dir=tmp_path / "audit",
            max_iterations=1,
            poll_interval_sec=0.01,
            router_override=router,
            health_port=0,
            install_signals=False,
        )

    assert "sbx_long" in res
    assert any("toolong1" in rec.getMessage() and "tool" in rec.getMessage() for rec in caplog.records)
