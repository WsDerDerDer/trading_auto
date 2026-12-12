# -*- coding: utf-8 -*-
"""单账号隔离执行上下文（AccountContext，P2-04 / P2-05）。

每个 ``account_id`` 持有完全独立的运行态边界：
* 独立 :class:`~exbot.runner.ExecutionRunner` 与 :class:`~exbot.risk.RiskGuard`；
* 单一共享可重入异步操作锁 ``op_lock``（与 ``runner._exclusive()`` 共享同一锁实例，
  单账号慢请求或对账不阻塞其它账号，且彻底消除双锁竞态与重入死锁）；
* 独立私有订单流 :class:`~exbot.ws_state.PrivateAccountWsBridge`；
* 独立暂停标志 ``paused`` 与连续 API 错误熔断器 :class:`ApiErrorBreaker`。
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

from .risk import RiskGuard
from .runner import ExecutionRunner, ReentrantAsyncLock
from .ws_state import PrivateAccountWsBridge

__all__ = [
    "ReentrantAsyncLock",
    "ApiErrorBreaker",
    "AccountContext",
]

_VALID_ENVIRONMENTS = frozenset({"live", "sandbox"})


@dataclass
class ApiErrorBreaker:
    """账号级连续 API 错误熔断器。"""

    threshold: int = 5
    consecutive_errors: int = 0
    tripped: bool = False
    last_error: Optional[str] = None
    last_stage: Optional[str] = None

    def record_ok(self) -> None:
        self.consecutive_errors = 0

    def record_error(self, stage: str, error: str) -> bool:
        """记录一次 API 异常；若新触发熔断返回 ``True``。"""
        self.consecutive_errors += 1
        self.last_stage = str(stage or "unknown")
        self.last_error = str(error or "")
        if self.threshold > 0 and self.consecutive_errors >= self.threshold and not self.tripped:
            self.tripped = True
            return True
        return False

    def reset(self) -> None:
        self.consecutive_errors = 0
        self.tripped = False
        self.last_error = None
        self.last_stage = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threshold": self.threshold,
            "consecutive_errors": self.consecutive_errors,
            "tripped": self.tripped,
            "last_stage": self.last_stage,
            "last_error": self.last_error,
        }


@dataclass
class AccountContext:
    """单账号完全隔离的执行上下文（P2-04 / P2-05）。"""

    account_id: str
    exchange: str
    environment: str
    runner: ExecutionRunner
    risk_guard: Optional[RiskGuard] = None
    op_lock: Optional[Any] = None
    private_ws: Optional[PrivateAccountWsBridge] = None
    paused: bool = False
    audit_draining: bool = False
    audit_draining_reason: Optional[str] = None
    audit_monitor: Optional[Any] = None
    api_error_breaker: ApiErrorBreaker = field(default_factory=ApiErrorBreaker)
    client_id_prefix: str = ""
    symbols: List[str] = field(default_factory=list)
    price_fn: Optional[Callable[[str], Any]] = None
    atr_fn: Optional[Callable[[str], Any]] = None
    precision_by_symbol: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        acc_id = str(self.account_id or "").strip()
        if not acc_id:
            raise ValueError("AccountContext.account_id 不能为空")
        self.account_id = acc_id
        self.exchange = str(self.exchange or "").strip().lower()
        if not self.exchange:
            raise ValueError(f"AccountContext[{acc_id}].exchange 不能为空")
        env = str(self.environment or "").strip().lower()
        if env not in _VALID_ENVIRONMENTS:
            raise ValueError(
                f"AccountContext[{acc_id}].environment 必须为 live 或 sandbox，当前 {self.environment!r}"
            )
        self.environment = env

        if self.risk_guard is None:
            self.risk_guard = self.runner.risk_guard

        # P2-05: 合并 ctx.op_lock 与 runner._exclusive() 为同一锁实例，消除双锁竞态
        if self.op_lock is None:
            existing_runner_lock = getattr(self.runner, "_op_lock", None)
            self.op_lock = (
                existing_runner_lock
                if isinstance(existing_runner_lock, ReentrantAsyncLock)
                else ReentrantAsyncLock()
            )
        bind_fn = getattr(self.runner, "bind_op_lock", None)
        if callable(bind_fn):
            bind_fn(self.op_lock)

        # 同步账号标识与熔断阈值到 runner
        self.runner.account_id = self.account_id
        if self.client_id_prefix:
            self.runner.client_id_prefix = self.client_id_prefix
        if self.paused and not self.runner.paused:
            self.runner.pause(reason="context_init")
        elif self.runner.paused:
            self.paused = True

    @asynccontextmanager
    async def exclusive(self) -> Any:
        """进入与 ``runner._exclusive()`` 共享的账号级排他临界区（P2-05）。"""
        exclusive_fn = getattr(self.runner, "_exclusive", None)
        if callable(exclusive_fn):
            async with exclusive_fn():
                yield
            return
        if self.op_lock is not None:
            async with self.op_lock:
                yield
            return
        yield

    @property
    def sandbox(self) -> bool:
        return self.environment == "sandbox"

    def pause(self, *, reason: str = "manual") -> None:
        """暂停该账号开新仓与自动扫盘，不影响同进程其它账号。"""
        self.paused = True
        self.runner.pause(reason=f"{self.account_id}:{reason}")

    def enter_audit_draining(self, *, reason: str) -> None:
        """L2 自审自我保护：仅阻止开新仓，保持对账与移动止损持续运行。"""
        self.audit_draining = True
        self.audit_draining_reason = str(reason or "audit_l2_protect")

    def clear_audit_draining(self) -> None:
        """解除 L2 自审保护（通常在人工复盘确认后调用）。"""
        self.audit_draining = False
        self.audit_draining_reason = None

    def resume(self, *, reason: str = "manual", clear_audit_draining: bool = False) -> None:
        """恢复该账号运行并重置 API 熔断。

        默认 ``clear_audit_draining=False``：绝不静默解除 L2 自审保护（须通过
        ``/audit_ack`` 复盘解除）；仅当显式传入 ``clear_audit_draining=True`` 时
        才双向同步重置 ``audit_monitor`` 与 ``audit_draining``。
        """
        self.paused = False
        if clear_audit_draining:
            if self.audit_monitor is not None and callable(
                getattr(self.audit_monitor, "acknowledge_and_reset_protection", None)
            ):
                self.audit_monitor.acknowledge_and_reset_protection(
                    operator_note=f"ctx_resume:{reason}"
                )
            self.clear_audit_draining()
        else:
            if self.audit_monitor is not None and getattr(self.audit_monitor, "draining_active", False):
                self.audit_draining = True
                if not self.audit_draining_reason:
                    self.audit_draining_reason = str(
                        getattr(self.audit_monitor, "draining_reason", None) or "audit_l2_protect"
                    )
        self.api_error_breaker.reset()
        self.runner.resume(reason=f"{self.account_id}:{reason}")

    def status_snapshot(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        """返回可供 Telegram / CLI / 健康检查消费的单账号状态快照。"""
        dry_run_filter = self.sandbox
        active_cnt = self.runner.store.active_count(
            dry_run=dry_run_filter,
            account_id=self.account_id,
        )
        non_terminal = self.runner.store.list_non_terminal_intents(
            account_id=self.account_id
        )
        daily_pnl = self.runner.daily_realized_pnl(
            now_ms=now_ms,
            dry_run=dry_run_filter,
            account_id=self.account_id,
        )
        return {
            "account_id": self.account_id,
            "exchange": self.exchange,
            "environment": self.environment,
            "paused": bool(self.paused or self.runner.paused),
            "audit_draining": bool(self.audit_draining),
            "audit_draining_reason": self.audit_draining_reason,
            "active_positions": active_cnt,
            "non_terminal_intents": len(non_terminal),
            "daily_realized_pnl": str(daily_pnl),
            "symbols": list(self.symbols),
            "api_error_breaker": self.api_error_breaker.to_dict(),
            "consecutive_api_errors": self.runner.consecutive_api_errors,
            "private_ws": self.private_ws.status(now_ms) if self.private_ws is not None else None,
        }
