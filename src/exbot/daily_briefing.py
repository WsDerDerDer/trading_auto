# -*- coding: utf-8 -*-
"""每日 06:30 自动化简报后台调度器（进程级隔离，热路径零耦合）。

设计约束：
1. 严禁 import ``exbot.ai_review``，避免在主交易事件循环中引入任何复盘/LLM 依赖；
2. 仅在 LLM API（``EXBOT_AI_API_BASE`` / ``EXBOT_AI_API_KEY`` / ``EXBOT_AI_MODEL``）与
   Telegram（``load_telegram_config()``）均完整配置，且 ``EXBOT_DAILY_REVIEW_ENABLED``
   未显式关闭时自动启用；否则静默跳过，绝不报错；
3. 触发时通过 ``asyncio.create_subprocess_exec(sys.executable, "-m", "exbot.cli", "review", ...)``
   在独立子进程执行，带硬超时强杀与全异常隔离，绝不阻塞或中断主交易循环。
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, Tuple, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .logging_setup import mask_secrets
from .telegram import load_telegram_config

__all__ = [
    "DEFAULT_BRIEFING_TIME",
    "DEFAULT_BRIEFING_TIMEOUT_SEC",
    "DEFAULT_BRIEFING_WINDOW",
    "ENV_DAILY_REVIEW_ENABLED",
    "ENV_DAILY_REVIEW_OUT_DIR",
    "ENV_DAILY_REVIEW_TIME",
    "ENV_DAILY_REVIEW_TIMEOUT_SEC",
    "ENV_DAILY_REVIEW_TZ",
    "ENV_DAILY_REVIEW_WINDOW",
    "DailyBriefingScheduler",
    "compute_next_briefing_delay_seconds",
    "is_daily_briefing_ready",
]

logger = logging.getLogger(__name__)

DEFAULT_BRIEFING_TIME = "06:30"
DEFAULT_BRIEFING_WINDOW = "24h"
DEFAULT_BRIEFING_TIMEOUT_SEC = 120.0

ENV_DAILY_REVIEW_ENABLED = "EXBOT_DAILY_REVIEW_ENABLED"
ENV_DAILY_REVIEW_TIME = "EXBOT_DAILY_REVIEW_TIME"
ENV_DAILY_REVIEW_TZ = "EXBOT_DAILY_REVIEW_TZ"
ENV_DAILY_REVIEW_WINDOW = "EXBOT_DAILY_REVIEW_WINDOW"
ENV_DAILY_REVIEW_OUT_DIR = "EXBOT_DAILY_REVIEW_OUT_DIR"
ENV_DAILY_REVIEW_TIMEOUT_SEC = "EXBOT_DAILY_REVIEW_TIMEOUT_SEC"

_FALSEY_VALUES = frozenset({"0", "false", "off", "no"})
_VALID_DRY_RUN_MODES = frozenset({"live", "sandbox", "all"})


def _parse_hhmm(time_str: str) -> Tuple[int, int]:
    raw = str(time_str or "").strip()
    parts = raw.split(":")
    if len(parts) != 2:
        raise ValueError(f"无效的简报时间格式（需 HH:MM）: {time_str!r}")
    try:
        hour = int(parts[0])
        minute = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"无效的简报时间格式（需 HH:MM）: {time_str!r}") from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"简报时间超出合法范围（00:00~23:59）: {time_str!r}")
    return hour, minute


def _resolve_timezone(tz_name: Optional[str], fallback_tz: Optional[Any] = None) -> Any:
    raw = str(tz_name or "").strip()
    if raw:
        return ZoneInfo(raw)
    if fallback_tz is not None:
        return fallback_tz
    return datetime.now().astimezone().tzinfo


def is_daily_briefing_ready(
    env: Optional[Mapping[str, str]] = None,
    *,
    env_path: Optional[Union[str, Path]] = None,
) -> bool:
    """判定是否自动启用每日定时简报。

    规则：
    1. 若 ``EXBOT_DAILY_REVIEW_ENABLED`` 显式设为 ``"0"`` / ``"false"`` / ``"off"`` / ``"no"``，
       直接返回 ``False``；
    2. 检查 LLM API 三个环境变量（``EXBOT_AI_API_BASE``、``EXBOT_AI_API_KEY``、
       ``EXBOT_AI_MODEL``）均非空（与 ``llm_client.py`` 保持一致）；
    3. 检查 Telegram 配置齐全（``load_telegram_config() is not None``）；
    4. 任一缺失自动静默返回 ``False``，绝不抛出异常。
    """
    source: Mapping[str, str] = os.environ if env is None else env
    raw_enabled = str(source.get(ENV_DAILY_REVIEW_ENABLED, "") or "").strip().lower()
    if raw_enabled in _FALSEY_VALUES:
        return False

    api_base = str(source.get("EXBOT_AI_API_BASE", "") or "").strip()
    api_key = str(source.get("EXBOT_AI_API_KEY", "") or "").strip()
    model = str(source.get("EXBOT_AI_MODEL", "") or "").strip()
    if not (api_base and api_key and model):
        return False

    if env is not None:
        tg_token = str(env.get("TELEGRAM_BOT_TOKEN", "") or "").strip()
        tg_chat = str(env.get("TELEGRAM_CHAT_ID", "") or "").strip()
        return bool(tg_token and tg_chat)

    try:
        return load_telegram_config(env_path=env_path) is not None
    except Exception as exc:  # noqa: BLE001
        logger.debug("检测 Telegram 配置时出现异常，自动跳过每日定时简报: %s", exc)
        return False


def compute_next_briefing_delay_seconds(
    now: Optional[datetime] = None,
    time_str: str = DEFAULT_BRIEFING_TIME,
    tz_name: Optional[str] = None,
) -> Tuple[float, datetime]:
    """计算距离下一次定时简报触发的秒数与目标时间。

    * 若当前时间 ``< 今日 HH:MM``，返回今日 ``HH:MM``；
    * 若当前时间 ``>= 今日 HH:MM``，返回明日 ``HH:MM``（避免进程午间重启误发）；
    * ``tz_name`` 为空时优先使用 ``now.tzinfo``，否则使用系统本地时区。
    """
    hour, minute = _parse_hhmm(time_str)
    fallback_tz = now.tzinfo if (now is not None and now.tzinfo is not None) else None
    tz = _resolve_timezone(tz_name, fallback_tz=fallback_tz)

    if now is None:
        cur = datetime.now(tz=tz)
    elif now.tzinfo is None:
        cur = now.replace(tzinfo=tz)
    else:
        cur = now.astimezone(tz)

    today_target = datetime(cur.year, cur.month, cur.day, hour, minute, 0, 0, tzinfo=tz)
    if cur < today_target:
        next_run = today_target
    else:
        next_day = cur.date() + timedelta(days=1)
        next_run = datetime(
            next_day.year,
            next_day.month,
            next_day.day,
            hour,
            minute,
            0,
            0,
            tzinfo=tz,
        )

    delay_sec = max(0.0, (next_run - cur).total_seconds())
    return delay_sec, next_run


def _valid_path_arg(val: Optional[Union[str, Path]]) -> Optional[str]:
    if val is None:
        return None
    text = str(val).strip()
    if not text or text == ":memory:":
        return None
    return text


class DailyBriefingScheduler:
    """每日 06:30 异步后台简报调度器（子进程隔离，零热路径阻塞）。"""

    def __init__(
        self,
        *,
        time_str: Optional[str] = None,
        tz_name: Optional[str] = None,
        window: Optional[str] = None,
        dry_run_mode: str = "all",
        account: str = "all",
        config_path: Optional[Union[str, Path]] = None,
        state_db: Optional[Union[str, Path]] = None,
        telemetry_db: Optional[Union[str, Path]] = None,
        audit_db: Optional[Union[str, Path]] = None,
        out_dir: Optional[Union[str, Path]] = None,
        timeout_seconds: Optional[float] = None,
        env_path: Optional[Union[str, Path]] = None,
        python_executable: Optional[str] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        subprocess_exec_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        raw_time = (
            time_str
            if time_str is not None
            else (os.environ.get(ENV_DAILY_REVIEW_TIME, "").strip() or DEFAULT_BRIEFING_TIME)
        )
        try:
            _parse_hhmm(raw_time)
            self.time_str: str = raw_time.strip()
        except ValueError:
            logger.warning(
                "EXBOT_DAILY_REVIEW_TIME=%r 格式无效，已回退默认 %s",
                raw_time,
                DEFAULT_BRIEFING_TIME,
            )
            self.time_str = DEFAULT_BRIEFING_TIME

        raw_tz = tz_name if tz_name is not None else (os.environ.get(ENV_DAILY_REVIEW_TZ, "").strip() or None)
        if raw_tz:
            try:
                ZoneInfo(raw_tz)
                self.tz_name: Optional[str] = raw_tz
            except (ZoneInfoNotFoundError, ValueError):
                logger.warning("EXBOT_DAILY_REVIEW_TZ=%r 无效，已回退系统本地时区", raw_tz)
                self.tz_name = None
        else:
            self.tz_name = None

        self.window: str = (
            str(window).strip()
            if window is not None and str(window).strip()
            else (os.environ.get(ENV_DAILY_REVIEW_WINDOW, "").strip() or DEFAULT_BRIEFING_WINDOW)
        )
        norm_dry = str(dry_run_mode or "all").strip().lower()
        self.dry_run_mode: str = norm_dry if norm_dry in _VALID_DRY_RUN_MODES else "all"
        self.account: str = str(account or "all").strip() or "all"
        self.config_path: Optional[str] = _valid_path_arg(config_path)
        self.state_db: Optional[str] = _valid_path_arg(state_db)
        self.telemetry_db: Optional[str] = _valid_path_arg(telemetry_db)
        self.audit_db: Optional[str] = _valid_path_arg(audit_db)
        self.out_dir: Optional[str] = _valid_path_arg(
            out_dir if out_dir is not None else os.environ.get(ENV_DAILY_REVIEW_OUT_DIR)
        )

        eff_timeout = timeout_seconds
        if eff_timeout is None:
            raw_to = os.environ.get(ENV_DAILY_REVIEW_TIMEOUT_SEC, "").strip()
            if raw_to:
                try:
                    eff_timeout = float(raw_to)
                except ValueError:
                    eff_timeout = DEFAULT_BRIEFING_TIMEOUT_SEC
            else:
                eff_timeout = DEFAULT_BRIEFING_TIMEOUT_SEC
        self.timeout_seconds: float = max(1.0, float(eff_timeout))

        self.env_path: Optional[Union[str, Path]] = env_path
        self.python_executable: str = python_executable or sys.executable
        self._now_fn: Optional[Callable[[], datetime]] = now_fn
        self._subprocess_exec_fn: Optional[Callable[..., Any]] = subprocess_exec_fn

        self._stop_event: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Task[None]] = None
        self._active_proc: Optional[Any] = None

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def build_command(self) -> List[str]:
        """构造独立子进程 CLI 命令参数列表。"""
        cmd: List[str] = [
            self.python_executable,
            "-m",
            "exbot.cli",
            "review",
            "--window",
            self.window,
            "--ai",
            "--tg-notify",
            "--dry-run",
            self.dry_run_mode,
        ]
        if self.account and self.account != "all":
            cmd.extend(["--account", self.account])
        if self.config_path:
            cmd.extend(["--config", self.config_path])
        if self.state_db:
            cmd.extend(["--state-db", self.state_db])
        if self.telemetry_db:
            cmd.extend(["--telemetry-db", self.telemetry_db])
        if self.audit_db:
            cmd.extend(["--audit-db", self.audit_db])
        if self.out_dir:
            cmd.extend(["--out-dir", self.out_dir])
        return cmd

    def start(self) -> bool:
        """在满足配置条件时启动后台调度任务；否则静默跳过并返回 ``False``。"""
        if self.is_running:
            return True
        if not is_daily_briefing_ready(env_path=self.env_path):
            logger.info(
                "定时每日简报未启用（LLM API 或 Telegram 未配齐，或 %s 已关闭），跳过后台调度",
                ENV_DAILY_REVIEW_ENABLED,
            )
            return False

        now = self._now_fn() if self._now_fn is not None else None
        delay_sec, next_run = compute_next_briefing_delay_seconds(
            now=now,
            time_str=self.time_str,
            tz_name=self.tz_name,
        )
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="exbot-daily-briefing")
        logger.info(
            "定时每日简报调度器已启动: time=%s tz=%s next_run=%s (%.1fs 后) "
            "window=%s dry_run=%s timeout=%.0fs",
            self.time_str,
            self.tz_name or str(next_run.tzinfo),
            next_run.isoformat(),
            delay_sec,
            self.window,
            self.dry_run_mode,
            self.timeout_seconds,
        )
        return True

    async def _terminate_proc(self, proc: Any, *, kill_immediately: bool = False, wait_timeout: float = 5.0) -> None:
        if proc is None or getattr(proc, "returncode", None) is not None:
            return
        try:
            if kill_immediately:
                proc.kill()
            else:
                proc.terminate()
        except ProcessLookupError:
            return
        except Exception as exc:  # noqa: BLE001
            logger.debug("终止简报子进程失败（已忽略）: %s", exc)
            return

        try:
            await asyncio.wait_for(proc.wait(), timeout=max(0.1, float(wait_timeout)))
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                return
            except Exception:  # noqa: BLE001
                return
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass

    async def _run_once(self) -> bool:
        """通过独立子进程执行一次 ``exbot review --ai --tg-notify``，带超时强杀与异常隔离。"""
        cmd = self.build_command()
        exec_fn = self._subprocess_exec_fn or asyncio.create_subprocess_exec
        proc: Optional[Any] = None
        try:
            logger.info("开始执行每日定时简报子进程: %s", " ".join(cmd))
            proc = await exec_fn(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._active_proc = proc
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.timeout_seconds,
            )
            rc = getattr(proc, "returncode", None)
            if rc == 0:
                logger.info("每日定时简报子进程执行完成 (rc=0)")
                return True
            err_tail = ""
            if stderr:
                raw_err = stderr.decode("utf-8", errors="replace") if isinstance(stderr, (bytes, bytearray)) else str(stderr)
                err_tail = mask_secrets(raw_err.strip())[-300:]
            elif stdout:
                raw_out = stdout.decode("utf-8", errors="replace") if isinstance(stdout, (bytes, bytearray)) else str(stdout)
                err_tail = mask_secrets(raw_out.strip())[-300:]
            logger.warning(
                "每日定时简报子进程退出码非零 (rc=%s，已隔离不影响主循环): %s",
                rc,
                err_tail or "-",
            )
            return False
        except asyncio.TimeoutError:
            logger.warning(
                "每日定时简报子进程超时 (%.1fs)，正在强杀子进程 (pid=%s)",
                self.timeout_seconds,
                getattr(proc, "pid", None),
            )
            await self._terminate_proc(proc, kill_immediately=True, wait_timeout=3.0)
            return False
        except asyncio.CancelledError:
            await self._terminate_proc(proc, kill_immediately=False, wait_timeout=3.0)
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "每日定时简报执行异常（已隔离，不影响主交易循环）: %s",
                mask_secrets(str(exc)),
            )
            await self._terminate_proc(proc, kill_immediately=True, wait_timeout=2.0)
            return False
        finally:
            if self._active_proc is proc:
                self._active_proc = None

    async def _loop(self) -> None:
        assert self._stop_event is not None
        min_next_anchor: Optional[datetime] = None
        while not self._stop_event.is_set():
            now = self._now_fn() if self._now_fn is not None else None
            if now is not None and min_next_anchor is not None:
                anchor_tz = min_next_anchor.tzinfo
                cmp_now = now.astimezone(anchor_tz) if (now.tzinfo is not None and anchor_tz is not None) else now
                if cmp_now < min_next_anchor:
                    now = min_next_anchor
            elif now is None and min_next_anchor is not None:
                wall_now = datetime.now(tz=min_next_anchor.tzinfo)
                if wall_now < min_next_anchor:
                    now = min_next_anchor

            delay_sec, next_run = compute_next_briefing_delay_seconds(
                now=now,
                time_str=self.time_str,
                tz_name=self.tz_name,
            )
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay_sec)
                break
            except asyncio.TimeoutError:
                if self._stop_event.is_set():
                    break
                await self._run_once()
                # 防止定时器提前数毫秒唤醒导致同一日 06:30 重复触发
                min_next_anchor = next_run + timedelta(seconds=1)

    async def stop(self, *, terminate_timeout: float = 5.0) -> None:
        """优雅取消后台调度任务，并在子进程仍在运行时及时终止回收。"""
        if self._stop_event is not None:
            self._stop_event.set()
        proc = self._active_proc
        if proc is not None and getattr(proc, "returncode", None) is None:
            await self._terminate_proc(proc, kill_immediately=False, wait_timeout=terminate_timeout)
        task = self._task
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._task = None
        self._active_proc = None
