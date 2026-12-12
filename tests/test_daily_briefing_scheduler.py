# -*- coding: utf-8 -*-
"""每日 06:30 定时简报调度器（daily_briefing.py）完整单元测试与静态零耦合护栏。"""

from __future__ import annotations

import ast
import asyncio
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest

from exbot.daily_briefing import (
    DailyBriefingScheduler,
    compute_next_briefing_delay_seconds,
    is_daily_briefing_ready,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 1. 自动启用判定 is_daily_briefing_ready
# --------------------------------------------------------------------------- #


def test_is_daily_briefing_ready_with_explicit_env_mapping() -> None:
    full_env = {
        "EXBOT_AI_API_BASE": "https://api.example.test/v1",
        "EXBOT_AI_API_KEY": "sk-test-123",
        "EXBOT_AI_MODEL": "gpt-4o-mini",
        "TELEGRAM_BOT_TOKEN": "123456:ABCDEF",
        "TELEGRAM_CHAT_ID": "99887766",
    }
    assert is_daily_briefing_ready(full_env) is True

    # 任一 LLM 变量缺失均关闭
    for missing_key in ("EXBOT_AI_API_BASE", "EXBOT_AI_API_KEY", "EXBOT_AI_MODEL"):
        env = dict(full_env)
        env.pop(missing_key)
        assert is_daily_briefing_ready(env) is False
        env[missing_key] = "   "
        assert is_daily_briefing_ready(env) is False

    # 任一 Telegram 变量缺失均关闭
    for missing_tg in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        env = dict(full_env)
        env.pop(missing_tg)
        assert is_daily_briefing_ready(env) is False

    # 显式关闭开关覆盖启用
    for off_val in ("0", "false", "FALSE", "off", "Off", "no", "NO"):
        env = dict(full_env)
        env["EXBOT_DAILY_REVIEW_ENABLED"] = off_val
        assert is_daily_briefing_ready(env) is False


def test_is_daily_briefing_ready_uses_os_environ_and_load_telegram_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXBOT_AI_API_BASE", "https://api.example.test/v1")
    monkeypatch.setenv("EXBOT_AI_API_KEY", "sk-test-123")
    monkeypatch.setenv("EXBOT_AI_MODEL", "gpt-test")
    monkeypatch.delenv("EXBOT_DAILY_REVIEW_ENABLED", raising=False)

    monkeypatch.setattr("exbot.daily_briefing.load_telegram_config", lambda **_: MagicMock())
    assert is_daily_briefing_ready() is True

    monkeypatch.setattr("exbot.daily_briefing.load_telegram_config", lambda **_: None)
    assert is_daily_briefing_ready() is False

    def _boom(**_: Any) -> Any:
        raise RuntimeError("bad env file")

    monkeypatch.setattr("exbot.daily_briefing.load_telegram_config", _boom)
    assert is_daily_briefing_ready() is False


# --------------------------------------------------------------------------- #
# 2. 时间与次日/当日延迟计算边界
# --------------------------------------------------------------------------- #


def test_compute_next_briefing_delay_boundaries_shanghai() -> None:
    tz = ZoneInfo("Asia/Shanghai")

    # 06:29:59 -> 当日 06:30:00 (delay = 1s)
    now_before = datetime(2026, 5, 10, 6, 29, 59, tzinfo=tz)
    delay, target = compute_next_briefing_delay_seconds(
        now=now_before,
        time_str="06:30",
        tz_name="Asia/Shanghai",
    )
    assert delay == pytest.approx(1.0)
    assert target == datetime(2026, 5, 10, 6, 30, 0, tzinfo=tz)

    # 06:30:00 -> 次日 06:30:00 (delay = 86400s)
    now_exact = datetime(2026, 5, 10, 6, 30, 0, tzinfo=tz)
    delay, target = compute_next_briefing_delay_seconds(
        now=now_exact,
        time_str="06:30",
        tz_name="Asia/Shanghai",
    )
    assert delay == pytest.approx(86400.0)
    assert target == datetime(2026, 5, 11, 6, 30, 0, tzinfo=tz)

    # 06:30:01 -> 次日 06:30:00 (delay = 86399s)
    now_after = datetime(2026, 5, 10, 6, 30, 1, tzinfo=tz)
    delay, target = compute_next_briefing_delay_seconds(
        now=now_after,
        time_str="06:30",
        tz_name="Asia/Shanghai",
    )
    assert delay == pytest.approx(86399.0)
    assert target == datetime(2026, 5, 11, 6, 30, 0, tzinfo=tz)


def test_compute_next_briefing_delay_custom_time_and_tz_conversion() -> None:
    # UTC 00:15 == Asia/Shanghai 08:15; target 08:30 Shanghai -> 900s
    now_utc = datetime(2026, 5, 10, 0, 15, 0, tzinfo=timezone.utc)
    delay, target = compute_next_briefing_delay_seconds(
        now=now_utc,
        time_str="08:30",
        tz_name="Asia/Shanghai",
    )
    assert delay == pytest.approx(900.0)
    assert target == datetime(2026, 5, 10, 8, 30, 0, tzinfo=ZoneInfo("Asia/Shanghai"))

    # 非法时间格式抛出 ValueError
    with pytest.raises(ValueError):
        compute_next_briefing_delay_seconds(now=now_utc, time_str="25:99", tz_name="UTC")


# --------------------------------------------------------------------------- #
# 3. 子进程命令构造、超时强杀、异常隔离、优雅停机
# --------------------------------------------------------------------------- #


def test_build_command_constructs_expected_cli_args() -> None:
    sched = DailyBriefingScheduler(
        window="7d",
        dry_run_mode="live",
        account="acc_main",
        config_path="configs/strategies.yaml",
        state_db="data/exbot_state.sqlite",
        telemetry_db="state/telemetry.db",
        audit_db="state/self_audit.db",
        out_dir="reports/daily",
        python_executable="/usr/bin/python3",
    )
    cmd = sched.build_command()
    assert cmd[:9] == [
        "/usr/bin/python3",
        "-m",
        "exbot.cli",
        "review",
        "--window",
        "7d",
        "--ai",
        "--tg-notify",
        "--dry-run",
    ]
    assert cmd[9] == "live"
    assert "--account" in cmd and cmd[cmd.index("--account") + 1] == "acc_main"
    assert "--config" in cmd and cmd[cmd.index("--config") + 1] == "configs/strategies.yaml"
    assert "--state-db" in cmd and cmd[cmd.index("--state-db") + 1] == "data/exbot_state.sqlite"
    assert "--telemetry-db" in cmd and cmd[cmd.index("--telemetry-db") + 1] == "state/telemetry.db"
    assert "--audit-db" in cmd and cmd[cmd.index("--audit-db") + 1] == "state/self_audit.db"
    assert "--out-dir" in cmd and cmd[cmd.index("--out-dir") + 1] == "reports/daily"

    # :memory: 路径不会被透传给子进程
    mem_sched = DailyBriefingScheduler(
        state_db=":memory:",
        telemetry_db=":memory:",
        audit_db=":memory:",
    )
    mem_cmd = mem_sched.build_command()
    assert mem_cmd[0] == sys.executable
    assert "--state-db" not in mem_cmd
    assert "--telemetry-db" not in mem_cmd
    assert "--audit-db" not in mem_cmd


class _FakeProcess:
    def __init__(
        self,
        *,
        returncode: Optional[int] = 0,
        stdout: bytes = b"ok\n",
        stderr: bytes = b"",
        hang: bool = False,
    ) -> None:
        self.pid = 42424
        self.returncode: Optional[int] = None if hang else returncode
        self._final_rc = returncode if returncode is not None else 0
        self._stdout = stdout
        self._stderr = stderr
        self._hang = hang
        self.killed = False
        self.terminated = False
        self.waited = False
        self._unblock = asyncio.Event()

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._hang:
            await self._unblock.wait()
        self.returncode = self._final_rc
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self._unblock.set()

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15
        self._unblock.set()

    async def wait(self) -> int:
        self.waited = True
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


@pytest.mark.asyncio
async def test_run_once_success_nonzero_timeout_and_exception_isolation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_cmds: List[tuple[Any, ...]] = []

    async def _exec_ok(*cmd: Any, **kwargs: Any) -> _FakeProcess:
        captured_cmds.append(cmd)
        return _FakeProcess(returncode=0)

    sched = DailyBriefingScheduler(subprocess_exec_fn=_exec_ok, timeout_seconds=5.0)
    assert await sched._run_once() is True
    assert len(captured_cmds) == 1
    assert captured_cmds[0][1:4] == ("-m", "exbot.cli", "review")

    # 非零退出码：记 warning，返回 False，不抛异常
    async def _exec_fail(*cmd: Any, **kwargs: Any) -> _FakeProcess:
        return _FakeProcess(returncode=2, stderr=b"boom error")

    sched_fail = DailyBriefingScheduler(subprocess_exec_fn=_exec_fail, timeout_seconds=5.0)
    with caplog.at_level(logging.WARNING, logger="exbot.daily_briefing"):
        assert await sched_fail._run_once() is False
    assert any("退出码非零" in rec.message for rec in caplog.records)

    # 超时强杀：必须调用 kill() + wait()，返回 False，不抛异常
    hanging_proc = _FakeProcess(hang=True)

    async def _exec_timeout(*cmd: Any, **kwargs: Any) -> _FakeProcess:
        return hanging_proc

    sched_to = DailyBriefingScheduler(subprocess_exec_fn=_exec_timeout, timeout_seconds=1.0)
    # 覆盖实例属性为更短测试超时，加速单测执行
    sched_to.timeout_seconds = 0.05
    assert await sched_to._run_once() is False
    assert hanging_proc.killed is True
    assert hanging_proc.waited is True

    # 子进程拉起抛异常：隔离捕获，返回 False
    async def _exec_raise(*cmd: Any, **kwargs: Any) -> _FakeProcess:
        raise OSError("spawn failed")

    sched_err = DailyBriefingScheduler(subprocess_exec_fn=_exec_raise, timeout_seconds=5.0)
    assert await sched_err._run_once() is False


@pytest.mark.asyncio
async def test_scheduler_start_skip_and_graceful_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 未配齐时 start() 返回 False 且不创建后台任务
    monkeypatch.setattr("exbot.daily_briefing.is_daily_briefing_ready", lambda **_: False)
    sched_off = DailyBriefingScheduler()
    assert sched_off.start() is False
    assert sched_off.is_running is False
    await sched_off.stop()

    # 配齐时 start() 创建后台任务，stop() 优雅取消并终止运行中的子进程
    monkeypatch.setattr("exbot.daily_briefing.is_daily_briefing_ready", lambda **_: True)
    started_ev = asyncio.Event()
    active_proc = _FakeProcess(hang=True)

    async def _exec_hang(*cmd: Any, **kwargs: Any) -> _FakeProcess:
        started_ev.set()
        return active_proc

    # 设置 now 在 06:29:59.99，让调度器在 0.01s 后立即触发子进程
    tz = ZoneInfo("Asia/Shanghai")
    sched_on = DailyBriefingScheduler(
        time_str="06:30",
        tz_name="Asia/Shanghai",
        timeout_seconds=30.0,
        now_fn=lambda: datetime(2026, 5, 10, 6, 29, 59, 990000, tzinfo=tz),
        subprocess_exec_fn=_exec_hang,
    )
    assert sched_on.start() is True
    assert sched_on.is_running is True

    await asyncio.wait_for(started_ev.wait(), timeout=2.0)
    await asyncio.wait_for(sched_on.stop(terminate_timeout=1.0), timeout=2.0)

    assert sched_on.is_running is False
    assert active_proc.terminated is True
    assert active_proc.waited is True


# --------------------------------------------------------------------------- #
# 4. 静态 AST 断言：热路径与调度模块零 import exbot.ai_review
# --------------------------------------------------------------------------- #


def test_zero_ai_review_imports_in_hot_path_and_scheduler() -> None:
    checked_files = (
        "src/exbot/daily_briefing.py",
        "src/exbot/supervisor.py",
        "src/exbot/live.py",
        "src/exbot/runner.py",
        "src/exbot/strategy_scanner.py",
    )
    for rel_path in checked_files:
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "ai_review" not in alias.name, (
                        f"{rel_path} must not import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "ai_review" not in mod, f"{rel_path} must not import from {mod}"
                for alias in node.names:
                    assert alias.name != "ai_review", f"{rel_path} must not import ai_review"


# --------------------------------------------------------------------------- #
# 5. 非法时区回退与实盘/模拟盘/混合模式传参断言
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad_tz", ["../UTC", "/etc/passwd", "Invalid/No_Such_Zone"])
def test_scheduler_invalid_timezone_falls_back_to_local_tz(
    bad_tz: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="exbot.daily_briefing"):
        sched = DailyBriefingScheduler(tz_name=bad_tz)
    assert sched.tz_name is None
    assert any("回退系统本地时区" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("mode", ["live", "sandbox", "all"])
def test_build_command_dry_run_modes(mode: str) -> None:
    sched = DailyBriefingScheduler(dry_run_mode=mode)
    cmd = sched.build_command()
    idx = cmd.index("--dry-run")
    assert cmd[idx + 1] == mode


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "account_specs,expected_mode",
    [
        ([("acc_live_1", "live", False), ("acc_live_2", "live", False)], "live"),
        ([("acc_sb_1", "sandbox", False), ("acc_shadow_2", "live", True)], "sandbox"),
        ([("acc_live_1", "live", False), ("acc_sb_2", "sandbox", False)], "all"),
    ],
)
async def test_supervisor_passes_dry_run_mode_to_daily_briefing_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    account_specs: list[tuple[str, str, bool]],
    expected_mode: str,
) -> None:
    from decimal import Decimal
    from exbot.account_context import AccountContext
    from exbot.risk import AccountRiskPolicy
    from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
    from exbot.store import IntentStore
    from exbot.supervisor import MultiAccountSupervisor

    captured: list[dict[str, Any]] = []

    class _SpyScheduler:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.started = False
            self.stopped = False
            captured.append({"kwargs": kwargs, "instance": self})

        def start(self) -> bool:
            self.started = True
            return True

        async def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr("exbot.supervisor.DailyBriefingScheduler", _SpyScheduler)

    store = IntentStore(tmp_path / "state.sqlite")
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("100"),
        max_daily_loss_quote=Decimal("300"),
        max_open_positions=2,
        max_leverage=Decimal("3"),
        allow_live=True,
    )
    contexts: dict[str, AccountContext] = {}
    try:
        for acc_id, env, shadow_mode in account_specs:
            runner = ExecutionRunner(
                policy=policy,
                store=store,
                backend=DryRunBackend(),
                config=RunnerConfig(
                    confirm_live=(env == "live" and not shadow_mode),
                    shadow_mode=shadow_mode,
                ),
                account_id=acc_id,
            )
            contexts[acc_id] = AccountContext(
                account_id=acc_id,
                exchange="binance",
                environment=env,
                runner=runner,
                risk_guard=runner.risk_guard,
            )

        sup = MultiAccountSupervisor(
            contexts=contexts,
            store=store,
            daily_briefing_config_path=tmp_path / "strategies.yaml",
        )
        await sup.run(poll_interval_sec=0.01, max_iterations=1)

        assert len(captured) == 1
        assert captured[0]["kwargs"]["dry_run_mode"] == expected_mode
        assert captured[0]["kwargs"]["config_path"] == tmp_path / "strategies.yaml"
        assert captured[0]["instance"].started is True
        assert captured[0]["instance"].stopped is True
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shadow_mode,sandbox,expected_mode",
    [
        (False, False, "live"),
        (True, False, "sandbox"),
        (False, True, "sandbox"),
    ],
)
async def test_run_live_daemon_passes_dry_run_mode_to_daily_briefing_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shadow_mode: bool,
    sandbox: bool,
    expected_mode: str,
) -> None:
    from decimal import Decimal
    from exbot.live import run_live_daemon
    from exbot.risk import AccountRiskPolicy
    from exbot.runner import DryRunBackend

    captured: list[dict[str, Any]] = []

    class _SpyScheduler:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.started = False
            self.stopped = False
            captured.append({"kwargs": kwargs, "instance": self})

        def start(self) -> bool:
            self.started = True
            return True

        async def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr("exbot.live.DailyBriefingScheduler", _SpyScheduler)

    class _FakeLiveBackend(DryRunBackend):
        async def load_markets(self) -> None:
            return None

        async def market_precision(self, symbol: str) -> Any:
            from exbot.runner import default_precision_for_symbol

            return default_precision_for_symbol(symbol)

        async def close(self) -> None:
            return None

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("100"),
        max_daily_loss_quote=Decimal("300"),
        max_open_positions=2,
        max_leverage=Decimal("3"),
        allow_live=True,
    )
    await run_live_daemon(
        policy=policy,
        state_db=tmp_path / "live_state.sqlite",
        symbol="BTC/USDT:USDT",
        confirm_live=True,
        sandbox=sandbox,
        shadow_mode=shadow_mode,
        poll_interval_sec=0.01,
        max_iterations=1,
        enable_telegram=False,
        install_signals=False,
        macro_events_dynamic=False,
        backend_override=_FakeLiveBackend(),  # type: ignore[arg-type]
    )

    assert len(captured) == 1
    assert captured[0]["kwargs"]["dry_run_mode"] == expected_mode
    assert captured[0]["instance"].started is True
    assert captured[0]["instance"].stopped is True
