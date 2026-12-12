# -*- coding: utf-8 -*-
"""多账号多策略并发编排器（MultiAccountSupervisor，P2-04 / P2-05）。

职责：
1. 并发驱动多个 :class:`~exbot.account_context.AccountContext` 与多条
   :class:`~exbot.strategy_scanner.StrategyScanner`，单账号异常/阻塞绝不拖垮其它账号；
2. 强制校验 ``strategy.account_id`` 已注册且 ``strategy.environment == context.environment``；
3. 维护跨账号 :class:`~exbot.risk.PortfolioRiskGuard` 与共享 :class:`~exbot.ws_state.PublicMarketWsPool`；
4. 向 ``telegram.py`` 与 ``cli.py`` 提供按 ``account_id`` 精准控制接口：
   ``list_account_ids()``、``get_context(account_id)``、``get_status_snapshot()``、
   ``pause_account(account_id)``、``resume_account(account_id)``、``panic_account(account_id)``。
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
import time

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    resource = None  # type: ignore[assignment]
from collections import deque
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import yaml

from exexec.models import MarketPrecision

from .account_context import AccountContext
from .daily_briefing import DailyBriefingScheduler
from .intent import IntentStatus
from .reconciler import ReconcileSummary
from .risk import PortfolioRiskGuard, PortfolioRiskPolicy
from .store import IntentStore
from .strategy_scanner import StrategyScanner
from .ws_state import PublicMarketWsPool

__all__ = [
    "StrategyBinding",
    "load_strategies_config",
    "MultiAccountSupervisor",
]

logger = logging.getLogger(__name__)

_VALID_ENVIRONMENTS = frozenset({"live", "sandbox"})


def _run_sqlite_wal_checkpoint_file(db_path: str, mode: str = "TRUNCATE") -> Tuple[int, int, int]:
    """在工作线程中通过短连接执行 SQLite WAL checkpoint，避免跨线程复用主线程连接或阻塞事件循环。"""
    conn = sqlite3.connect(db_path, timeout=5.0)
    try:
        conn.execute("PRAGMA busy_timeout=5000;")
        row = conn.execute(f"PRAGMA wal_checkpoint({mode});").fetchone()
        if row is None:
            return (0, 0, 0)
        return (int(row[0]), int(row[1]), int(row[2]))
    finally:
        conn.close()


def _run_sqlite_archive_old_audit_events_file(
    db_path: str,
    older_than_ts_ms: int,
    archive_path: Path,
) -> int:
    """在工作线程中通过独立短连接归档并清理历史审计事件，避免阻塞异步事件循环。"""
    worker_store = IntentStore(db_path)
    try:
        return worker_store.archive_old_audit_events(
            older_than_ts_ms,
            archive_path=archive_path,
        )
    finally:
        worker_store.close()


@dataclass(frozen=True)
class StrategyBinding:
    """``configs/strategies.yaml`` 中的单条策略绑定配置。"""

    strategy_id: str
    account_id: str
    environment: str
    strategy_name: str
    symbol: str
    enabled: bool = True
    max_capital_quote: Optional[Decimal] = None
    scan_interval_sec: float = 60.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sid = str(self.strategy_id or "").strip()
        if not sid:
            raise ValueError("StrategyBinding.strategy_id 不能为空")
        object.__setattr__(self, "strategy_id", sid)
        acc = str(self.account_id or "").strip()
        if not acc:
            raise ValueError(f"strategies[{sid}].account_id 不能为空")
        object.__setattr__(self, "account_id", acc)
        env = str(self.environment or "").strip().lower()
        if env not in _VALID_ENVIRONMENTS:
            raise ValueError(
                f"strategies[{sid}].environment 必须为 live 或 sandbox，当前 {self.environment!r}"
            )
        object.__setattr__(self, "environment", env)
        if not str(self.strategy_name or "").strip():
            raise ValueError(f"strategies[{sid}].strategy_name 不能为空")
        if not str(self.symbol or "").strip():
            raise ValueError(f"strategies[{sid}].symbol 不能为空")
        if float(self.scan_interval_sec) <= 0:
            raise ValueError(f"strategies[{sid}].scan_interval_sec 必须 > 0")
        object.__setattr__(self, "scan_interval_sec", float(self.scan_interval_sec))
        if self.max_capital_quote is not None:
            cap = Decimal(str(self.max_capital_quote))
            if cap <= Decimal("0"):
                raise ValueError(f"strategies[{sid}].max_capital_quote 必须 > 0")
            object.__setattr__(self, "max_capital_quote", cap)


def load_strategies_config(
    source: Union[str, Path, Mapping[str, Any]],
) -> Tuple[PortfolioRiskPolicy, List[StrategyBinding]]:
    """解析 ``configs/strategies.yaml`` 或等价字典，返回 ``(PortfolioRiskPolicy, List[StrategyBinding])``。"""
    if isinstance(source, Mapping):
        raw = dict(source)
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"策略配置文件不存在: {path}")
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise ValueError(f"策略配置顶层必须是映射: {path}")
        raw = dict(loaded)

    portfolio_policy = PortfolioRiskPolicy.from_dict(raw.get("portfolio_risk"))
    raw_list = raw.get("strategies") or []
    if not isinstance(raw_list, list):
        raise ValueError("strategies 配置字段必须是列表")

    bindings: List[StrategyBinding] = []
    seen_ids: set[str] = set()
    known_keys = {
        "strategy_id",
        "enabled",
        "account_id",
        "environment",
        "strategy_name",
        "symbol",
        "max_capital_quote",
        "scan_interval_sec",
    }
    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping):
            raise ValueError(f"strategies[{idx}] 必须是映射")
        extra = {k: v for k, v in item.items() if k not in known_keys}
        binding = StrategyBinding(
            strategy_id=str(item.get("strategy_id") or ""),
            enabled=bool(item.get("enabled", True)),
            account_id=str(item.get("account_id") or ""),
            environment=str(item.get("environment") or "sandbox"),
            strategy_name=str(item.get("strategy_name") or ""),
            symbol=str(item.get("symbol") or ""),
            max_capital_quote=Decimal(str(item["max_capital_quote"]))
            if item.get("max_capital_quote") is not None
            else None,
            scan_interval_sec=float(item.get("scan_interval_sec", 60.0)),
            extra=extra,
        )
        if binding.strategy_id in seen_ids:
            raise ValueError(f"重复的 strategy_id: {binding.strategy_id!r}")
        seen_ids.add(binding.strategy_id)
        bindings.append(binding)
    return portfolio_policy, bindings


class MultiAccountSupervisor:
    """并发管理多个 :class:`AccountContext` 与多条 :class:`StrategyScanner` 的顶层编排器。"""

    def __init__(
        self,
        *,
        contexts: Mapping[str, AccountContext],
        store: Optional[IntentStore] = None,
        portfolio_risk_guard: Optional[PortfolioRiskGuard] = None,
        public_ws_pool: Optional[PublicMarketWsPool] = None,
        scanners: Optional[Sequence[StrategyScanner]] = None,
        regime_bridge: Optional[Any] = None,
        virtual_ledger: Optional[Any] = None,
        leverage_controller: Optional[Any] = None,
        notify_fn: Optional[Callable[..., Any]] = None,
        audit_monitors: Optional[Mapping[str, Any]] = None,
        audit_journal: Optional[Any] = None,
        health_server: Optional[Any] = None,
        telemetry_store: Optional[Any] = None,
        paper_digest_interval_sec: float = 0.0,
        unhealthy_accounts: Optional[Mapping[str, str]] = None,
        daily_briefing_scheduler: Optional[DailyBriefingScheduler] = None,
        daily_briefing_config_path: Optional[Union[str, Path]] = None,
        enable_daily_briefing: bool = True,
        auto_deleverage_on_margin_l2: bool = True,
    ) -> None:
        if not contexts:
            raise ValueError("MultiAccountSupervisor 至少需要一个 AccountContext")
        self._contexts: Dict[str, AccountContext] = {}
        for acc_id, ctx in contexts.items():
            if not isinstance(ctx, AccountContext):
                raise TypeError(f"contexts[{acc_id!r}] 必须是 AccountContext")
            if ctx.account_id != acc_id:
                raise ValueError(
                    f"contexts 键名 {acc_id!r} 与 ctx.account_id {ctx.account_id!r} 不一致"
                )
            if portfolio_risk_guard is not None and ctx.runner.portfolio_risk_guard is None:
                ctx.runner.portfolio_risk_guard = portfolio_risk_guard
            self._contexts[acc_id] = ctx

        first_ctx = next(iter(self._contexts.values()))
        self.store: IntentStore = store if store is not None else first_ctx.runner.store
        _get_flag = getattr(self.store, "get_runtime_flag", None)
        if callable(_get_flag):
            try:
                _global_flag = _get_flag("global")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Supervisor 读取全局 runtime_flags 失败: %s", exc)
                _global_flag = None
            for _acc_id, _ctx in self._contexts.items():
                _flag = None
                try:
                    _flag = _get_flag(_acc_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Supervisor 读取账号 %s runtime_flags 失败: %s", _acc_id, exc)
                _eff_flag = _flag if (isinstance(_flag, Mapping) and _flag.get("paused")) else (
                    _global_flag if (isinstance(_global_flag, Mapping) and _global_flag.get("paused")) else None
                )
                if _eff_flag is not None:
                    _ctx.paused = True
                    if not _ctx.runner.paused:
                        _ctx.runner._paused = True
                        _ctx.runner._pause_reason = str(_eff_flag.get("pause_reason") or "runtime_flag_paused")
        self.portfolio_risk_guard: Optional[PortfolioRiskGuard] = portfolio_risk_guard
        self.public_ws_pool: Optional[PublicMarketWsPool] = public_ws_pool
        self.regime_bridge: Optional[Any] = regime_bridge
        self.virtual_ledger: Optional[Any] = virtual_ledger
        self.leverage_controller: Optional[Any] = leverage_controller
        self.notify_fn: Optional[Callable[..., Any]] = notify_fn
        self.audit_monitors: Dict[str, Any] = dict(audit_monitors or {})
        self.audit_journal: Optional[Any] = audit_journal
        self.health_server: Optional[Any] = health_server
        self.telemetry_store: Optional[Any] = telemetry_store
        self._last_audit_daily_date: Dict[str, str] = {}
        self._last_allocator_daily_date: Dict[str, str] = {}
        self._last_margin_sample_ts_ms: Dict[str, int] = {}
        self._last_intraday_equity_sample_ts_ms: Dict[str, int] = {}
        self._margin_sample_interval_ms: int = 30_000
        self.auto_deleverage_on_margin_l2: bool = bool(auto_deleverage_on_margin_l2)
        self._last_margin_metrics: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        self._last_margin_governance: Dict[str, Any] = {}
        self._last_funding_sync_ts_ms: Dict[str, int] = {}
        self._funding_sync_interval_ms: int = 3_600_000
        self._last_reconcile_duration_ms: Dict[str, float] = {}
        self._last_health_sample_ts_ms: int = 0
        self._health_sample_interval_ms: int = 60_000
        self._health_api_errors_accum: Dict[str, int] = {}
        self._health_429_accum: Dict[str, int] = {}
        self._health_ws_reconnects_accum: Dict[str, int] = {}
        self._health_last_runner_api_errors: Dict[str, int] = {}
        self._health_last_runner_429: Dict[str, int] = {}
        self._health_last_ws_reconnects: Dict[str, int] = {}
        self._last_daily_maintenance_ts_ms: int = 0
        self._daily_maintenance_interval_ms: int = 86_400_000
        self._paper_digest_interval_sec: float = max(0.0, float(paper_digest_interval_sec or 0.0))
        self._last_paper_digest_ts: float = 0.0
        self.unhealthy_accounts: Dict[str, str] = dict(unhealthy_accounts or {})
        self._account_errors: Dict[str, Dict[str, Any]] = {}
        self._daily_briefing_scheduler: Optional[DailyBriefingScheduler] = daily_briefing_scheduler
        self._daily_briefing_config_path: Optional[Union[str, Path]] = daily_briefing_config_path
        self._enable_daily_briefing: bool = bool(enable_daily_briefing)

        for acc_id, ctx in self._contexts.items():
            if acc_id in self.audit_monitors and ctx.audit_monitor is None:
                ctx.audit_monitor = self.audit_monitors[acc_id]
            elif ctx.audit_monitor is not None and acc_id not in self.audit_monitors:
                self.audit_monitors[acc_id] = ctx.audit_monitor
            if self.audit_journal is None and ctx.audit_monitor is not None:
                self.audit_journal = getattr(ctx.audit_monitor, "journal", None)

        self._scanners_by_account: Dict[str, List[StrategyScanner]] = {
            acc_id: [] for acc_id in self._contexts
        }
        self._scanners_by_id: Dict[str, StrategyScanner] = {}

        for scanner in scanners or ():
            self.register_scanner(scanner)

    # -- 注册与查询接口（供 telegram.py 与 cli.py 调用）--------------------- #

    def register_scanner(self, scanner: StrategyScanner) -> None:
        """注册一条策略扫描器并强校验账号存在性与环境一致性。"""
        cfg = scanner.config
        acc_id = str(cfg.account_id or "").strip()
        if acc_id not in self._contexts:
            raise ValueError(
                f"策略 {cfg.strategy_id!r} 绑定了未注册账号 {acc_id!r}，"
                f"已注册账号: {', '.join(self.list_account_ids())}"
            )
        ctx = self._contexts[acc_id]
        strat_env = str(cfg.environment or "").strip().lower()
        if strat_env != ctx.environment:
            raise ValueError(
                f"策略 {cfg.strategy_id!r} 环境 ({strat_env!r}) 与绑定账号 {acc_id!r} "
                f"环境 ({ctx.environment!r}) 不一致（防串台拒启）"
            )
        if cfg.strategy_id in self._scanners_by_id:
            raise ValueError(f"重复注册 strategy_id: {cfg.strategy_id!r}")
        if self.notify_fn is not None and getattr(scanner, "notify_fn", None) is None:
            scanner.notify_fn = self.notify_fn
        self._scanners_by_id[cfg.strategy_id] = scanner
        self._scanners_by_account[acc_id].append(scanner)
        if cfg.symbol not in ctx.symbols:
            ctx.symbols.append(cfg.symbol)

    def list_account_ids(self) -> List[str]:
        """返回所有已注册账号 ID（升序）。"""
        return sorted(self._contexts.keys())

    def get_context(self, account_id: str) -> AccountContext:
        """按 ``account_id`` 获取独立 :class:`AccountContext`，不存在抛 ``KeyError``。"""
        key = str(account_id or "").strip()
        if key not in self._contexts:
            raise KeyError(
                f"未知 account_id: {account_id!r}（可选: {', '.join(self.list_account_ids())}）"
            )
        return self._contexts[key]

    def list_scanners(self, account_id: Optional[str] = None) -> List[StrategyScanner]:
        if account_id is not None:
            ctx = self.get_context(account_id)
            return list(self._scanners_by_account.get(ctx.account_id, ()))
        out: List[StrategyScanner] = []
        for acc_id in self.list_account_ids():
            out.extend(self._scanners_by_account.get(acc_id, ()))
        return out

    def get_status_snapshot(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        """聚合全账号、组合风控、公共 WS 与策略扫描器状态快照。"""
        ts = now_ms if now_ms is not None else int(time.time() * 1000)
        accounts_snap: Dict[str, Dict[str, Any]] = {}
        total_active = 0
        for acc_id in self.list_account_ids():
            ctx = self._contexts[acc_id]
            snap = ctx.status_snapshot(ts)
            mon = self.audit_monitors.get(acc_id)
            if mon is not None and hasattr(mon, "status_snapshot"):
                snap["self_audit"] = mon.status_snapshot()
            snap["strategies"] = [
                {
                    "strategy_id": s.config.strategy_id,
                    "strategy_name": s.config.strategy_name,
                    "symbol": s.config.symbol,
                    "enabled": s.enabled,
                    "environment": s.config.environment,
                }
                for s in self._scanners_by_account.get(acc_id, ())
            ]
            err_info = self._account_errors.get(acc_id)
            if err_info is not None:
                snap["error_state"] = dict(err_info)
                snap["healthy"] = False
            else:
                snap["healthy"] = True
            accounts_snap[acc_id] = snap
            total_active += int(snap["active_positions"])

        portfolio_snap: Optional[Dict[str, Any]] = None
        if self.portfolio_risk_guard is not None:
            portfolio_snap = {
                "max_total_open_positions": self.portfolio_risk_guard.policy.max_total_open_positions,
                "max_total_daily_loss_quote": str(
                    self.portfolio_risk_guard.policy.max_total_daily_loss_quote
                ),
                "kill_switch_active": self.portfolio_risk_guard.kill_switch_active,
                "kill_switch_reason": self.portfolio_risk_guard.kill_switch_reason,
                "total_active_positions": total_active,
            }

        regime_snap = (
            self.regime_bridge.status_summary()
            if (self.regime_bridge is not None and hasattr(self.regime_bridge, "status_summary"))
            else None
        )
        lev_snap = (
            self.leverage_controller.to_state_dict()
            if (self.leverage_controller is not None and hasattr(self.leverage_controller, "to_state_dict"))
            else None
        )
        vledger_snap = (
            self.virtual_ledger.summary()
            if (self.virtual_ledger is not None and hasattr(self.virtual_ledger, "summary"))
            else None
        )
        return {
            "ts_ms": ts,
            "account_ids": self.list_account_ids(),
            "accounts": accounts_snap,
            "portfolio_risk": portfolio_snap,
            "public_ws": self.public_ws_pool.status(ts) if self.public_ws_pool is not None else None,
            "regime": regime_snap,
            "dynamic_leverage": lev_snap,
            "virtual_ledger": vledger_snap,
            "unhealthy_accounts": dict(self.unhealthy_accounts),
        }

    def status(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        """``get_status_snapshot`` 简写别名。"""
        return self.get_status_snapshot(now_ms)

    # -- v3.2 统一路由熔断控制（Gate G5 平滑 DRAINING / OFF / AUTO）--------- #

    def _apply_routing_override_all(
        self,
        override_name: str,
        *,
        reason: str = "manual",
        account_id: Optional[str] = None,
        symbol: Optional[str] = None,
    ) -> Dict[str, Any]:
        from .regime_bridge import ManualRoutingOverride

        ov = ManualRoutingOverride(override_name)
        lifecycles: Dict[str, Any] = {}
        seen_bridges: set[int] = set()
        bridges = []
        target_acc = str(account_id).strip() if account_id else None
        if target_acc and target_acc.lower() == "all":
            target_acc = None
        target_sym = str(symbol).strip() if symbol else None
        if target_sym and target_sym.lower() == "all":
            target_sym = None
        if target_acc is None and self.regime_bridge is not None:
            rb_sym = getattr(self.regime_bridge, "symbol", None)
            if target_sym is None or rb_sym == target_sym:
                bridges.append((self.regime_bridge, self.virtual_ledger))
                seen_bridges.add(id(self.regime_bridge))
        for acc_id, ctx in self._contexts.items():
            if target_acc is not None and acc_id != target_acc:
                continue
            vl = getattr(ctx.runner, "virtual_ledger", None) or self.virtual_ledger
            rb_map = getattr(ctx.runner, "regime_bridges", None)
            if isinstance(rb_map, dict) and rb_map:
                for sym_k, rb_v in rb_map.items():
                    if rb_v is None or id(rb_v) in seen_bridges:
                        continue
                    rb_sym = getattr(rb_v, "symbol", sym_k)
                    if target_sym is not None and sym_k != target_sym and rb_sym != target_sym:
                        continue
                    bridges.append((rb_v, vl))
                    seen_bridges.add(id(rb_v))
            rb = getattr(ctx.runner, "regime_bridge", None)
            if rb is not None and id(rb) not in seen_bridges:
                rb_sym = getattr(rb, "symbol", None)
                if target_sym is None or rb_sym == target_sym:
                    bridges.append((rb, vl))
                    seen_bridges.add(id(rb))
        for rb, vl in bridges:
            rb.set_manual_override(ov, reason=reason)
            if vl is not None and hasattr(rb, "sync_lifecycles_to_ledger"):
                lcs = rb.sync_lifecycles_to_ledger(vl, symbol=getattr(rb, "symbol", None))
                lifecycles.update({k: v.value for k, v in lcs.items()})
        return {
            "action": override_name.lower(),
            "manual_override": ov.value,
            "reason": reason,
            "account_id": target_acc,
            "symbol": target_sym,
            "bridges_updated": len(bridges),
            "lifecycles": lifecycles,
        }

    def force_draining_all(
        self,
        *,
        reason: str = "manual",
        account_id: Optional[str] = None,
        symbol: Optional[str] = None,
    ) -> Dict[str, Any]:
        """平滑熔断：禁止新开仓，已持仓策略进入 DRAINING（支持可选 account_id / symbol 局部隔离，严守 Gate G5）。"""
        return self._apply_routing_override_all(
            "FORCE_DRAINING",
            reason=reason,
            account_id=account_id,
            symbol=symbol,
        )

    def force_off_all(
        self,
        *,
        reason: str = "manual",
        account_id: Optional[str] = None,
        symbol: Optional[str] = None,
    ) -> Dict[str, Any]:
        """强制关闭策略路由（支持可选 account_id / symbol 局部隔离，已持仓仍按 Gate G5 平滑退出）。"""
        return self._apply_routing_override_all(
            "FORCE_OFF",
            reason=reason,
            account_id=account_id,
            symbol=symbol,
        )

    def restore_auto_routing(
        self,
        *,
        reason: str = "manual",
        account_id: Optional[str] = None,
        symbol: Optional[str] = None,
    ) -> Dict[str, Any]:
        """恢复 HMM 自动状态路由（支持可选 account_id / symbol 局部恢复）。"""
        return self._apply_routing_override_all(
            "AUTO",
            reason=reason,
            account_id=account_id,
            symbol=symbol,
        )

    # -- 按账号精准控制（pause / resume / panic）--------------------------- #

    def pause_account(
        self, account_id: str, *, reason: str = "manual", operator: str = ""
    ) -> Dict[str, Any]:
        """仅暂停指定账号（支持 ``account_id="all"`` 暂停全部账号）并持久化 ``runtime_flags``（P0-08）。"""
        target_ids = (
            self.list_account_ids()
            if str(account_id).strip().lower() == "all"
            else [self.get_context(account_id).account_id]
        )
        _set_flag = getattr(self.store, "set_runtime_flag", None)
        for acc_id in target_ids:
            ctx = self._contexts[acc_id]
            ctx.pause(reason=reason)
            if callable(_set_flag):
                try:
                    _set_flag(acc_id, paused=True, pause_reason=reason, operator=operator or reason)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Supervisor 持久化 pause runtime_flags 失败 (%s): %s", acc_id, exc)
            self._sync_health_audit_state(ctx)
        return {"action": "pause", "account_ids": target_ids, "paused": True, "reason": reason}

    def pause(self, account_id: str, *, reason: str = "manual", operator: str = "") -> Dict[str, Any]:
        return self.pause_account(account_id, reason=reason, operator=operator)

    def resume_account(
        self,
        account_id: str,
        *,
        reason: str = "manual",
        clear_audit_draining: bool = False,
        operator: str = "",
    ) -> Dict[str, Any]:
        """仅恢复指定账号（支持 ``account_id="all"``）并更新 ``runtime_flags``。默认不静默解除 L2 自审保护。"""
        is_all = str(account_id).strip().lower() == "all"
        target_ids = (
            self.list_account_ids()
            if is_all
            else [self.get_context(account_id).account_id]
        )
        still_audit_draining: Dict[str, bool] = {}
        audit_draining_reasons: Dict[str, Optional[str]] = {}
        _set_flag = getattr(self.store, "set_runtime_flag", None)
        for acc_id in target_ids:
            ctx = self._contexts[acc_id]
            ctx.resume(reason=reason, clear_audit_draining=clear_audit_draining)
            if callable(_set_flag):
                try:
                    _set_flag(acc_id, paused=False, pause_reason=reason, operator=operator or reason)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Supervisor 持久化 resume runtime_flags 失败 (%s): %s", acc_id, exc)
            still_audit_draining[acc_id] = bool(ctx.audit_draining)
            audit_draining_reasons[acc_id] = ctx.audit_draining_reason
            self._sync_health_audit_state(ctx)
        if is_all and callable(_set_flag):
            try:
                _set_flag("global", paused=False, pause_reason=reason, operator=operator or reason)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Supervisor 清理全局 runtime_flags 失败: %s", exc)
        return {
            "action": "resume",
            "account_ids": target_ids,
            "paused": False,
            "reason": reason,
            "still_audit_draining": still_audit_draining,
            "audit_draining_reasons": audit_draining_reasons,
        }

    def resume(
        self,
        account_id: str,
        *,
        reason: str = "manual",
        clear_audit_draining: bool = False,
    ) -> Dict[str, Any]:
        return self.resume_account(
            account_id, reason=reason, clear_audit_draining=clear_audit_draining
        )

    async def acknowledge_audit_protection(
        self,
        account_id: str,
        *,
        operator_note: str = "manual_ack",
        scope: Optional[str] = None,
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Blocker-5: 在 ``ctx.op_lock`` 内原子双向清零 monitor 与 ctx 的 L2 保护状态。"""
        from .audit_monitor import safe_audit_invoke

        ts = now_ms if now_ms is not None else int(time.time() * 1000)
        target_ids = (
            self.list_account_ids()
            if str(account_id).strip().lower() == "all"
            else [self.get_context(account_id).account_id]
        )
        results: Dict[str, Any] = {}
        for acc_id in target_ids:
            ctx = self._contexts[acc_id]
            mon = self.audit_monitors.get(acc_id) or ctx.audit_monitor
            async with ctx.exclusive():
                prev_reason = ctx.audit_draining_reason or (
                    getattr(mon, "draining_reason", None) if mon is not None else None
                )
                ack_ev = None
                if mon is not None:
                    ack_ev = await safe_audit_invoke(
                        mon,
                        "acknowledge_and_reset_protection",
                        ts_ms=ts,
                        operator_note=operator_note,
                        scope=scope,
                    )
                if not scope or (mon is not None and not getattr(mon, "draining_active", False)):
                    ctx.clear_audit_draining()
                self._sync_health_audit_state(ctx)
                if ack_ev is not None:
                    await self._notify_audit_event(ctx, ack_ev)
                results[acc_id] = {
                    "prev_reason": prev_reason,
                    "draining_active": bool(ctx.audit_draining),
                    "draining_scopes": list(getattr(mon, "draining_scopes", ())) if mon is not None else [],
                    "scope": scope,
                    "paused": bool(ctx.paused or ctx.runner.paused),
                    "operator_note": operator_note,
                }
        return {
            "action": "audit_ack",
            "account_ids": target_ids,
            "operator_note": operator_note,
            "results": results,
        }

    def audit_status_snapshot(self, account_id: Optional[str] = None) -> Dict[str, Any]:
        """返回单账号或全账号的自审快照及最近 3 条审计事件。"""
        target_ids = (
            self.list_account_ids()
            if (not account_id or str(account_id).strip().lower() == "all")
            else [self.get_context(account_id).account_id]
        )
        accounts_out: Dict[str, Any] = {}
        for acc_id in target_ids:
            ctx = self._contexts[acc_id]
            mon = self.audit_monitors.get(acc_id) or ctx.audit_monitor
            snap = mon.status_snapshot() if mon is not None else {
                "account_id": acc_id,
                "level": "L2_PROTECT" if ctx.audit_draining else "OK",
                "draining_active": bool(ctx.audit_draining),
                "draining_reason": ctx.audit_draining_reason,
            }
            recent_events: List[Dict[str, Any]] = []
            if mon is not None and getattr(mon, "journal", None) is not None:
                try:
                    recent_events = mon.journal.query_recent(limit=3, account_id=acc_id)
                except Exception:  # noqa: BLE001
                    recent_events = []
            lev_tier = None
            lev_ctrl = getattr(ctx.runner, "leverage_controller", None)
            if lev_ctrl is not None and hasattr(lev_ctrl, "to_state_dict"):
                try:
                    lev_tier = lev_ctrl.to_state_dict().get("dd_tier")
                except Exception:  # noqa: BLE001
                    lev_tier = None
            snap["ctx_audit_draining"] = bool(ctx.audit_draining)
            snap["ctx_paused"] = bool(ctx.paused or ctx.runner.paused)
            snap["leverage_tier"] = lev_tier
            snap["recent_events"] = recent_events
            accounts_out[acc_id] = snap
        return {"accounts": accounts_out}

    @staticmethod
    def _ctx_is_dry_run(ctx: AccountContext) -> bool:
        cfg = getattr(ctx.runner, "config", None)
        return bool(ctx.sandbox or getattr(cfg, "shadow_mode", False))

    @staticmethod
    def _compute_account_health_status(ctx: AccountContext) -> Tuple[str, str]:
        cb_tripped = bool(getattr(ctx.api_error_breaker, "tripped", False))
        cb_state = "open" if cb_tripped else "closed"
        if ctx.paused or ctx.runner.paused:
            status_str = "paused"
        elif ctx.audit_draining:
            status_str = "degraded"
        else:
            status_str = "ok"
        return status_str, cb_state

    def _record_api_error_telemetry(self, ctx: AccountContext, err_text: str) -> None:
        acc_id = ctx.account_id
        self._health_api_errors_accum[acc_id] = self._health_api_errors_accum.get(acc_id, 0) + 1
        low = str(err_text or "").lower()
        if "429" in low or "rate limit" in low or "too many requests" in low:
            self._health_429_accum[acc_id] = self._health_429_accum.get(acc_id, 0) + 1

    def _extract_ws_ages_sec(
        self,
        ctx: AccountContext,
        ts_ms: int,
    ) -> Tuple[Optional[float], Optional[float], Dict[str, float]]:
        ws_pub_age: Optional[float] = None
        ws_priv_age: Optional[float] = None
        per_symbol_ages: Dict[str, float] = {}
        try:
            if self.public_ws_pool is not None and callable(getattr(self.public_ws_pool, "status", None)):
                pub_stat = self.public_ws_pool.status(ts_ms) or {}
                age_map = pub_stat.get("ticker_age_ms") or {}
                env_tag = "sandbox" if ctx.sandbox else "live"
                other_env_tag = "live" if ctx.sandbox else "sandbox"
                env_prefix = f"{ctx.exchange}:{env_tag}:"
                other_env_prefix = f"{ctx.exchange}:{other_env_tag}:"
                ex_prefix = f"{ctx.exchange}:"
                sym_set = set(ctx.symbols or ())
                ages: List[float] = []
                for k, raw_ms in age_map.items():
                    if raw_ms is None:
                        continue
                    k_str = str(k)
                    if k_str.startswith(env_prefix):
                        sym_name = k_str[len(env_prefix):]
                    elif k_str.startswith(other_env_prefix):
                        continue
                    elif k_str.startswith(ex_prefix):
                        sym_name = k_str[len(ex_prefix):]
                    else:
                        continue
                    if sym_set and sym_name not in sym_set:
                        continue
                    age_s = max(0.0, float(raw_ms) / 1000.0)
                    per_symbol_ages[sym_name] = age_s
                    ages.append(age_s)
                if ages:
                    ws_pub_age = max(ages)
        except Exception:  # noqa: BLE001
            pass

        try:
            if ctx.private_ws is not None and callable(getattr(ctx.private_ws, "status", None)):
                priv_stat = ctx.private_ws.status(ts_ms) or {}
                last_ord_ts = priv_stat.get("last_order_ts_ms")
                if last_ord_ts is not None and int(last_ord_ts) > 0:
                    ws_priv_age = max(0.0, (ts_ms - int(last_ord_ts)) / 1000.0)
        except Exception:  # noqa: BLE001
            pass

        return ws_pub_age, ws_priv_age, per_symbol_ages

    def _extract_ws_reconnect_count(self, ctx: AccountContext, ts_ms: int) -> int:
        """提取当前账号关联的公共/私有 WS 累计重连次数（兼容 reconnect_count / reconnects）。"""
        total = 0

        def _sum_reconnect_fields(obj: Any, *, filter_exchange: Optional[str] = None) -> int:
            acc = 0
            if isinstance(obj, Mapping):
                if "reconnect_count" in obj and isinstance(obj["reconnect_count"], (int, float)):
                    acc += max(0, int(obj["reconnect_count"]))
                elif "reconnects" in obj and isinstance(obj["reconnects"], (int, float)):
                    acc += max(0, int(obj["reconnects"]))
                for k, v in obj.items():
                    if k in ("reconnect_count", "reconnects"):
                        continue
                    if isinstance(v, Mapping):
                        if filter_exchange and k in ("exchanges", "by_exchange", "clients"):
                            ex_v = v.get(filter_exchange)
                            if isinstance(ex_v, Mapping):
                                acc += _sum_reconnect_fields(ex_v)
                        else:
                            acc += _sum_reconnect_fields(v, filter_exchange=filter_exchange)
                    elif isinstance(v, (list, tuple)):
                        for item in v:
                            if isinstance(item, Mapping):
                                item_ex = item.get("exchange")
                                if filter_exchange and item_ex and str(item_ex) != filter_exchange:
                                    continue
                                acc += _sum_reconnect_fields(item)
            return acc

        try:
            if self.public_ws_pool is not None:
                get_rc = getattr(self.public_ws_pool, "get_reconnect_count", None)
                if callable(get_rc):
                    if ctx.symbols:
                        for sym in ctx.symbols:
                            total += max(
                                0,
                                int(
                                    get_rc(
                                        ctx.exchange,
                                        sandbox=ctx.sandbox,
                                        symbol=sym,
                                    )
                                    or 0
                                ),
                            )
                    else:
                        total += max(
                            0,
                            int(get_rc(ctx.exchange, sandbox=ctx.sandbox) or 0),
                        )
                elif callable(getattr(self.public_ws_pool, "status", None)):
                    pub_stat = self.public_ws_pool.status(ts_ms) or {}
                    total += _sum_reconnect_fields(pub_stat, filter_exchange=ctx.exchange)
        except Exception:  # noqa: BLE001
            pass

        try:
            if ctx.private_ws is not None:
                get_priv_rc = getattr(ctx.private_ws, "get_reconnect_count", None)
                if callable(get_priv_rc):
                    total += max(0, int(get_priv_rc() or 0))
                elif callable(getattr(ctx.private_ws, "status", None)):
                    priv_stat = ctx.private_ws.status(ts_ms) or {}
                    total += _sum_reconnect_fields(priv_stat)
        except Exception:  # noqa: BLE001
            pass

        return total

    def _sync_health_ws_freshness(self, ctx: AccountContext, ts_ms: int) -> None:
        hs = self.health_server
        if hs is None or getattr(hs, "registry", None) is None:
            return
        try:
            _, ws_priv_age, per_symbol_ages = self._extract_ws_ages_sec(ctx, ts_ms)
            reg = hs.registry
            if callable(getattr(reg, "set_ws_freshness", None)):
                for sym_name, age_s in per_symbol_ages.items():
                    reg.set_ws_freshness(ctx.account_id, sym_name, age_s)
                if ws_priv_age is not None:
                    reg.set_ws_freshness(ctx.account_id, "__private__", ws_priv_age)
        except Exception:  # noqa: BLE001
            pass

    def _sync_health_audit_state(self, ctx: AccountContext) -> None:
        hs = self.health_server
        if hs is None:
            return
        try:
            if hasattr(hs, "set_audit_status"):
                mon = self.audit_monitors.get(ctx.account_id) or ctx.audit_monitor
                snap = mon.status_snapshot() if mon is not None else {}
                hs.set_audit_status(
                    ctx.account_id,
                    draining_active=bool(ctx.audit_draining),
                    draining_reason=ctx.audit_draining_reason,
                    level=str(snap.get("level", "L2_PROTECT" if ctx.audit_draining else "OK")),
                    cusum_sigma=snap.get("cusum_sigma"),
                    dd_pct=snap.get("dd_pct"),
                )
            if hasattr(hs, "set_account_status"):
                status_str, cb_state = self._compute_account_health_status(ctx)
                _rcfg = getattr(ctx.runner, "config", None)
                _is_shadow = bool(getattr(_rcfg, "shadow_mode", False))
                _shadow_exec = str(getattr(_rcfg, "shadow_execution", "intercept") or "intercept").strip().lower()
                _backend = getattr(ctx.runner, "backend", None)
                _is_paper = bool(getattr(_backend, "is_paper_backend", False))
                _exec_mode = (
                    "paper"
                    if (_is_shadow and _shadow_exec == "paper")
                    else ("shadow" if _is_shadow else "live")
                )
                _extra_hs: Dict[str, Any] = {"execution_mode": _exec_mode}
                if _is_paper and callable(getattr(_backend, "status_summary", None)):
                    try:
                        _psum = _backend.status_summary()
                        if isinstance(_psum, Mapping):
                            if _psum.get("equity") is not None:
                                _extra_hs["paper_equity"] = _psum.get("equity")
                            if "open_positions_count" in _psum:
                                _extra_hs["paper_open_positions"] = int(_psum["open_positions_count"])
                            elif isinstance(_psum.get("open_positions"), (list, tuple, dict)):
                                _extra_hs["paper_open_positions"] = len(_psum["open_positions"])
                            if "open_orders_count" in _psum:
                                _extra_hs["paper_open_orders"] = int(_psum["open_orders_count"])
                            elif isinstance(_psum.get("open_orders"), (list, tuple, dict)):
                                _extra_hs["paper_open_orders"] = len(_psum["open_orders"])
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    hs.set_account_status(
                        ctx.account_id,
                        status_str,
                        circuit_breaker=cb_state,
                        exchange=ctx.exchange,
                        **_extra_hs,
                    )
                except TypeError:
                    hs.set_account_status(
                        ctx.account_id,
                        status_str,
                        circuit_breaker=cb_state,
                        exchange=ctx.exchange,
                    )
        except Exception:  # noqa: BLE001
            pass

    async def _notify_audit_event(self, ctx: AccountContext, ev: Any) -> None:
        ev_type = f"self_audit_{ev.level.value.lower()}"
        title = ev.format_telegram()
        details = ev.to_dict()
        fn = self.notify_fn
        if not callable(fn):
            fn = getattr(ctx.runner, "_notify", None)
        if not callable(fn):
            notifier = getattr(ctx.runner, "notifier", None)
            fn = getattr(notifier, "notify", None) if notifier is not None else None
        if not callable(fn):
            return
        try:
            res = fn(ev_type, title, details)
            if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning("self_audit telegram 通知异常已隔离: %s", exc)

    async def _auto_deleverage_margin_l2(
        self,
        ctx: AccountContext,
        *,
        margin_ratio_pct: Decimal,
        ts_ms: int,
    ) -> List[Dict[str, Any]]:
        """P0-03: 当 EXEC_MARGIN_RATIO_PROTECT 触发且 Eq/MM < 5x (<500%) 时按风险贡献 50% reduceOnly 减仓。"""
        from exexec.exchanges.common import floor_to_step
        from exexec.models import ZERO, OrderRequest, Side
        from .reconciler import default_precision_for_symbol

        actions: List[Dict[str, Any]] = []
        backend = ctx.runner.backend
        fetch_pos_fn = getattr(backend, "fetch_positions", None)
        if not callable(fetch_pos_fn):
            return actions
        try:
            positions = await fetch_pos_fn()
        except Exception as exc:  # noqa: BLE001
            logger.warning("账号 %s 保证金 L2 自动减仓拉取持仓失败: %s", ctx.account_id, exc)
            return actions

        ranked: List[Tuple[Decimal, Any, Decimal, Decimal]] = []
        for pos in positions or ():
            try:
                contracts = abs(Decimal(str(getattr(pos, "contracts", 0) or 0)))
                if contracts <= ZERO:
                    continue
                sym = str(getattr(pos, "symbol", "") or "")
                if not sym:
                    continue
                mark = Decimal(str(getattr(pos, "mark_price", None) or getattr(pos, "entry_price", None) or "1"))
                raw_cs = getattr(pos, "contract_size", None)
                cs = Decimal(str(raw_cs)) if raw_cs is not None and Decimal(str(raw_cs)) > ZERO else Decimal("1")
                risk_notional = contracts * (mark if mark > ZERO else Decimal("1")) * cs
                ranked.append((risk_notional, pos, contracts, cs))
            except Exception:  # noqa: BLE001
                continue

        ranked.sort(key=lambda item: item[0], reverse=True)
        close_fn = getattr(backend, "close_position_market", None)
        place_fn = getattr(backend, "place_order", None)
        for idx, (risk_notional, pos, contracts, _cs) in enumerate(ranked):
            sym = str(getattr(pos, "symbol", ""))
            prec = (
                getattr(ctx.runner, "_cached_precision_by_symbol", {}).get(sym)
                or default_precision_for_symbol(sym)
            )
            step = prec.amount_step if prec is not None else Decimal("0.001")
            reduce_qty = floor_to_step(contracts * Decimal("0.5"), step)
            if reduce_qty <= ZERO:
                continue
            raw_side = str(getattr(pos, "side", "") or "").lower()
            if raw_side == "short" or (raw_side not in ("long", "short") and Decimal(str(getattr(pos, "contracts", 0) or 0)) < ZERO):
                exit_side = Side.BUY
                pos_side = "short" if ctx.runner.hedge_mode else None
            else:
                exit_side = Side.SELL
                pos_side = "long" if ctx.runner.hedge_mode else None
            cid = f"{ctx.runner.client_id_prefix or 'exb'}dlv{ts_ms % 1000000}{idx}"
            try:
                if callable(close_fn):
                    try:
                        res = await close_fn(sym, exit_side, reduce_qty, position_side=pos_side, client_id=cid)
                    except TypeError:
                        res = await close_fn(sym, exit_side, reduce_qty)
                elif callable(place_fn):
                    _pos_mark = Decimal(str(getattr(pos, "mark_price", None) or getattr(pos, "entry_price", None) or "0"))
                    req = OrderRequest(
                        symbol=sym,
                        side=exit_side,
                        qty=reduce_qty,
                        price=_pos_mark if _pos_mark > ZERO else ZERO,
                        post_only=False,
                        reduce_only=True,
                        order_type="market",
                        position_side=pos_side,
                        client_id=cid,
                    )
                    res = await place_fn(req)
                else:
                    continue
                action = {
                    "symbol": sym,
                    "side": str(exit_side),
                    "reduce_qty": str(reduce_qty),
                    "orig_contracts": str(contracts),
                    "risk_notional": str(risk_notional),
                    "margin_ratio_pct": str(margin_ratio_pct),
                    "order_id": getattr(res, "id", None),
                }
                actions.append(action)
                ctx.runner.store.record_event(
                    "__audit__",
                    "margin_l2_auto_deleverage",
                    action,
                    ts_ms=ts_ms,
                    account_id=ctx.account_id,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("账号 %s 保证金 L2 自动减仓 %s 失败: %s", ctx.account_id, sym, exc)
        return actions

    async def _apply_audit_result(self, ctx: AccountContext, result: Optional[Any]) -> None:
        if result is None:
            return
        from .audit_monitor import AuditLevel

        events = tuple(getattr(result, "emitted_events", ()) or ())
        for ev in events:
            await self._notify_audit_event(ctx, ev)
        should_drain = bool(getattr(result, "should_enter_draining", False))
        has_l2_event = any(getattr(ev, "level", None) == AuditLevel.L2_PROTECT for ev in events)
        if should_drain and not ctx.audit_draining:
            ctx.enter_audit_draining(
                reason=str(getattr(result, "draining_reason", None) or "audit_l2_protect")
            )
        if should_drain or has_l2_event:
            cancel_entering_fn = getattr(ctx.runner, "cancel_entering_intents", None)
            if callable(cancel_entering_fn):
                try:
                    await cancel_entering_fn(
                        reason=str(getattr(result, "draining_reason", None) or "audit_l2_protect")
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("账号 %s L2 自动撤在途单异常: %s", ctx.account_id, exc)
            if self.auto_deleverage_on_margin_l2:
                for ev in events:
                    if getattr(ev, "rule_id", None) == "EXEC_MARGIN_RATIO_PROTECT":
                        raw_mr = (getattr(ev, "metrics", None) or {}).get("margin_ratio_pct")
                        if raw_mr is not None:
                            try:
                                mr_dec = Decimal(str(raw_mr))
                            except Exception:  # noqa: BLE001
                                mr_dec = None
                            if mr_dec is not None and mr_dec < Decimal("500"):
                                await self._auto_deleverage_margin_l2(
                                    ctx,
                                    margin_ratio_pct=mr_dec,
                                    ts_ms=int(getattr(ev, "ts_ms", 0) or int(time.time() * 1000)),
                                )
                                break
        self._sync_health_audit_state(ctx)

    def get_account_margin_governance(self, account_id: str) -> Optional[Any]:
        """返回指定账号最近一次盘中分层 MMR 治理快照（P2-07A）。"""
        return self._last_margin_governance.get(str(account_id))

    async def _sample_account_margin_audit(self, ctx: AccountContext, mon: Any, ts_ms: int) -> None:
        """Blocker-1 + Major-3: 采样全仓保证金覆盖率与所有活跃腿最小强平距离。"""
        from .audit_monitor import safe_audit_invoke

        ZERO = Decimal("0")

        fetch_margin_fn = getattr(ctx.runner.backend, "fetch_margin_info", None)
        if not callable(fetch_margin_fn):
            return

        active_cnt = ctx.runner.store.active_count(
            dry_run=self._ctx_is_dry_run(ctx),
            account_id=ctx.account_id,
        )
        if active_cnt <= 0:
            self._last_margin_metrics[ctx.account_id] = (None, None)
            res = await safe_audit_invoke(
                mon,
                "record_margin_snapshot",
                ts_ms=ts_ms,
                margin_ratio_pct=None,
                min_liq_distance_pct=None,
                has_open_position=False,
            )
            await self._apply_audit_result(ctx, res)
            await self._sample_account_intraday_equity_audit(ctx, mon, ts_ms)
            return

        last_ts = self._last_margin_sample_ts_ms.get(ctx.account_id, 0)
        if last_ts > 0 and (ts_ms - last_ts) < self._margin_sample_interval_ms:
            return
        self._last_margin_sample_ts_ms[ctx.account_id] = ts_ms

        symbol = ctx.symbols[0] if ctx.symbols else "SOXL/USDT:USDT"
        minfo: Optional[Any] = None
        margin_ratio_dec: Optional[Decimal] = None
        equity_dec: Optional[Decimal] = None
        try:
            minfo = await fetch_margin_fn(symbol)
            raw_mr = getattr(minfo, "margin_ratio", None)
            if raw_mr is not None:
                val_dec = Decimal(str(raw_mr))
                if val_dec > ZERO:
                    margin_ratio_dec = val_dec
            raw_eq = getattr(minfo, "equity", None)
            if raw_eq is not None:
                eq_val = Decimal(str(raw_eq))
                if eq_val > ZERO:
                    equity_dec = eq_val
        except Exception as exc:  # noqa: BLE001
            logger.debug("账号 %s fetch_margin_info 异常: %s", ctx.account_id, exc)
            margin_ratio_dec = None

        min_liq_dist_dec: Optional[Decimal] = None
        positions: List[Any] = []
        snap_fn = getattr(ctx.runner, "get_positions_snapshot", None)
        fetch_pos_fn = getattr(ctx.runner.backend, "fetch_positions", None)
        if callable(snap_fn) or callable(fetch_pos_fn):
            try:
                raw_positions = (
                    await snap_fn(now_ms=ts_ms)
                    if callable(snap_fn)
                    else await fetch_pos_fn()
                )
                positions = list(raw_positions or ())
                dists_dec: List[Decimal] = []
                for pos in positions:
                    try:
                        contracts_dec = Decimal(str(getattr(pos, "contracts", 0) or 0))
                        if abs(contracts_dec) <= ZERO:
                            continue
                        mark_dec = Decimal(str(getattr(pos, "mark_price", 0) or 0))
                        liq_raw = getattr(pos, "liquidation_price", None)
                        if liq_raw is None or mark_dec <= ZERO:
                            continue
                        liq_dec = Decimal(str(liq_raw))
                        if liq_dec <= ZERO:
                            continue
                        dists_dec.append((abs(mark_dec - liq_dec) / mark_dec) * Decimal("100"))
                    except Exception:  # noqa: BLE001
                        continue
                if dists_dec:
                    min_liq_dist_dec = min(dists_dec)
            except Exception as exc:  # noqa: BLE001
                logger.debug("账号 %s fetch_positions 强平距离采样异常: %s", ctx.account_id, exc)

        # P2-07A: 盘中分层 MMR 治理器（全 Decimal 计算 Eq/MM、net_crypto_beta/equity 与精确强平价）
        gov_snap: Optional[Any] = None
        if equity_dec is not None and equity_dec > ZERO and positions:
            from exexec.exchanges.common import compute_account_margin_governance

            tiers_map: Dict[str, Any] = {}
            fetch_brackets_fn = getattr(ctx.runner.backend, "fetch_leverage_brackets", None)
            if callable(fetch_brackets_fn):
                try:
                    fetched_tiers = await fetch_brackets_fn()
                    if isinstance(fetched_tiers, Mapping):
                        tiers_map.update(fetched_tiers)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "账号 %s fetch_leverage_brackets 异常，降级保守分层表: %s",
                        ctx.account_id,
                        exc,
                    )
            gov_snap = compute_account_margin_governance(
                equity=equity_dec,
                positions=positions,
                tiers_by_symbol=tiers_map or None,
            )
            self._last_margin_governance[ctx.account_id] = gov_snap
            if gov_snap.margin_ratio_pct is not None and gov_snap.margin_ratio_pct > ZERO:
                margin_ratio_dec = (
                    min(margin_ratio_dec, gov_snap.margin_ratio_pct)
                    if margin_ratio_dec is not None
                    else gov_snap.margin_ratio_pct
                )
            if gov_snap.min_liq_distance_pct is not None:
                min_liq_dist_dec = (
                    min(min_liq_dist_dec, gov_snap.min_liq_distance_pct)
                    if min_liq_dist_dec is not None
                    else gov_snap.min_liq_distance_pct
                )

        margin_ratio_pct: Optional[float] = float(margin_ratio_dec) if margin_ratio_dec is not None else None
        min_liq_dist_pct: Optional[float] = float(min_liq_dist_dec) if min_liq_dist_dec is not None else None

        self._last_margin_metrics[ctx.account_id] = (margin_ratio_pct, min_liq_dist_pct)
        res = await safe_audit_invoke(
            mon,
            "record_margin_snapshot",
            ts_ms=ts_ms,
            margin_ratio_pct=margin_ratio_pct,
            min_liq_distance_pct=min_liq_dist_pct,
            has_open_position=True,
        )
        already_deleveraged = False
        if res is not None:
            for _ev in tuple(getattr(res, "emitted_events", ()) or ()):
                if getattr(_ev, "rule_id", None) == "EXEC_MARGIN_RATIO_PROTECT":
                    raw_ev_mr = (getattr(_ev, "metrics", None) or {}).get("margin_ratio_pct")
                    if raw_ev_mr is not None and Decimal(str(raw_ev_mr)) < Decimal("500"):
                        already_deleveraged = True
                        break
        await self._apply_audit_result(ctx, res)

        # P2-07A: 当分层 MMR 治理器判定 Eq/MM < 10 (margin_ratio_pct < 1000%) 时联动 L2 保护/减仓
        if (
            gov_snap is not None
            and gov_snap.eq_to_mm_ratio is not None
            and gov_snap.eq_to_mm_ratio < Decimal("10")
        ):
            if not ctx.audit_draining:
                ctx.enter_audit_draining(reason="tiered_mmr_eq_to_mm_lt_10")
            cancel_entering_fn = getattr(ctx.runner, "cancel_entering_intents", None)
            if callable(cancel_entering_fn):
                try:
                    await cancel_entering_fn(reason="tiered_mmr_eq_to_mm_lt_10")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("账号 %s 分层 MMR L2 撤在途单异常: %s", ctx.account_id, exc)
            ctx.runner.store.record_event(
                "__audit__",
                "tiered_mmr_l2_protect",
                {
                    "eq_to_mm_ratio": str(gov_snap.eq_to_mm_ratio),
                    "margin_ratio_pct": str(gov_snap.margin_ratio_pct),
                    "total_tiered_mm": str(gov_snap.total_tiered_mm),
                    "net_crypto_beta_notional": str(gov_snap.net_crypto_beta_notional),
                    "net_crypto_beta_to_equity": (
                        str(gov_snap.net_crypto_beta_to_equity)
                        if gov_snap.net_crypto_beta_to_equity is not None
                        else None
                    ),
                    "min_liq_distance_pct": (
                        str(gov_snap.min_liq_distance_pct)
                        if gov_snap.min_liq_distance_pct is not None
                        else None
                    ),
                    "liquidation_prices": {
                        k: str(v) for k, v in gov_snap.liquidation_prices.items()
                    },
                },
                ts_ms=ts_ms,
                account_id=ctx.account_id,
            )
            if (
                self.auto_deleverage_on_margin_l2
                and not already_deleveraged
                and gov_snap.eq_to_mm_ratio < Decimal("5")
                and gov_snap.margin_ratio_pct is not None
            ):
                await self._auto_deleverage_margin_l2(
                    ctx,
                    margin_ratio_pct=gov_snap.margin_ratio_pct,
                    ts_ms=ts_ms,
                )
            self._sync_health_audit_state(ctx)

        # P0-01 红线 #4: 复用 margin_sample_interval 进行分钟级日内净值回撤采样
        await self._sample_account_intraday_equity_audit(ctx, mon, ts_ms, margin_info=minfo)

    async def _sample_account_intraday_equity_audit(
        self,
        ctx: AccountContext,
        mon: Any,
        ts_ms: int,
        *,
        margin_info: Optional[Any] = None,
    ) -> None:
        """P0-01 红线 #4: 复用 margin_sample_interval 采样日内净值回撤，实时触发 dd_protect_pct L2。"""
        from .audit_monitor import safe_audit_invoke

        last_ts = self._last_intraday_equity_sample_ts_ms.get(ctx.account_id, 0)
        if last_ts > 0 and (ts_ms - last_ts) < self._margin_sample_interval_ms:
            return
        self._last_intraday_equity_sample_ts_ms[ctx.account_id] = ts_ms

        equity_val: Optional[float] = None
        if margin_info is not None:
            raw_eq = getattr(margin_info, "equity", None)
            if raw_eq is not None:
                try:
                    v = float(raw_eq)
                    if v > 0.0:
                        equity_val = v
                except (TypeError, ValueError):
                    equity_val = None
        if equity_val is None:
            fetch_bal_fn = getattr(ctx.runner.backend, "fetch_balance", None)
            if callable(fetch_bal_fn):
                try:
                    bal = await fetch_bal_fn()
                    raw_eq = getattr(bal, "total_equity", None) or getattr(bal, "equity", None) or getattr(bal, "total", None)
                    if raw_eq is not None:
                        v = float(raw_eq)
                        if v > 0.0:
                            equity_val = v
                except Exception as exc:  # noqa: BLE001
                    logger.debug("账号 %s 日内净值采样 fetch_balance 异常: %s", ctx.account_id, exc)
        if equity_val is None:
            return
        eq_res = await safe_audit_invoke(
            mon,
            "record_intraday_equity_snapshot",
            ts_ms=ts_ms,
            equity=equity_val,
        )
        await self._apply_audit_result(ctx, eq_res)

    async def _sample_account_daily_audit(self, ctx: AccountContext, mon: Any, ts_ms: int) -> None:
        """Blocker-4: 每日 UTC00 采样当前账号净值与市场公共特征。"""
        from .audit_monitor import safe_audit_invoke

        utc_dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
        utc_date = utc_dt.strftime("%Y-%m-%d")
        if self._last_audit_daily_date.get(ctx.account_id) == utc_date:
            return

        # P0-1: Strictly read from current ctx.runner; NEVER fall back to self.regime_bridge/self.leverage_controller
        rbs_map = dict(getattr(ctx.runner, "regime_bridges", None) or {})
        lcs_map = dict(getattr(ctx.runner, "leverage_controllers", None) or {})
        rb = getattr(ctx.runner, "regime_bridge", None)
        lc = getattr(ctx.runner, "leverage_controller", None)

        if rb is not None:
            snap = getattr(rb, "snapshot", None)
            if snap is None or getattr(snap, "utc_date", None) != utc_date:
                # 等待当日日线体制刷新完成；超过 UTC 00:15 仍未刷新则直接采样
                if utc_dt.hour == 0 and utc_dt.minute < 15:
                    return
        else:
            if utc_dt.hour == 0 and utc_dt.minute < 5:
                return

        # 账户级权益严格取自当前 ctx（严禁混用全局 self.virtual_ledger）
        equity_val: Optional[float] = None
        equity_dec_str: Optional[str] = None
        available_balance_dec: Optional[Any] = None
        fetch_bal_fn = getattr(ctx.runner.backend, "fetch_balance", None)
        if callable(fetch_bal_fn):
            try:
                bal = await fetch_bal_fn("USDT")
                tot = getattr(bal, "total", None)
                free_bal = getattr(bal, "free", None)
                if free_bal is not None:
                    available_balance_dec = free_bal
                if tot is not None and float(tot) > 0.0:
                    equity_val = float(tot)
                    equity_dec_str = str(tot)
            except Exception:  # noqa: BLE001
                equity_val = None
        if equity_val is None and getattr(ctx.runner, "virtual_ledger", None) is not None:
            try:
                vl_eq = float(ctx.runner.virtual_ledger.total_equity)
                if vl_eq > 0.0:
                    equity_val = vl_eq
            except Exception:  # noqa: BLE001
                equity_val = None
        if equity_val is None:
            return

        is_dry_audit = self._ctx_is_dry_run(ctx)
        active_cnt = ctx.runner.store.active_count(dry_run=is_dry_audit, account_id=ctx.account_id)
        daily_pnl = ctx.runner.daily_realized_pnl(
            now_ms=ts_ms, dry_run=is_dry_audit, account_id=ctx.account_id
        )
        has_active_exposure = bool(active_cnt > 0 or daily_pnl != Decimal("0"))

        hmm_regime: Optional[str] = None
        market_daily_ret_pct: Optional[float] = None
        if rb is not None:
            snap = getattr(rb, "snapshot", None)
            if snap is not None and getattr(snap, "regime", None) is not None:
                reg_obj = snap.regime
                hmm_regime = str(getattr(reg_obj, "value", reg_obj))
            hist_bars = getattr(rb, "_history_bars", None) or ()
            if len(hist_bars) >= 2:
                try:
                    c_prev = float(hist_bars[-2].close)
                    c_last = float(hist_bars[-1].close)
                    if c_prev > 0.0:
                        market_daily_ret_pct = (c_last / c_prev - 1.0) * 100.0
                except Exception:  # noqa: BLE001
                    market_daily_ret_pct = None

        rv20_ann_pct: Optional[float] = None
        if lc is not None and callable(getattr(lc, "_causal_annualized_vol", None)):
            try:
                rv = lc._causal_annualized_vol(ts_ms)
                if rv is not None and float(rv) > 0.0:
                    rv20_ann_pct = float(rv) * 100.0
            except Exception:  # noqa: BLE001
                rv20_ann_pct = None

        market_by_symbol: Optional[Dict[str, Any]] = None
        if len(rbs_map) > 1 or len(lcs_map) > 1:
            from .audit_monitor import SymbolDailyMarketSample

            market_by_symbol = {}
            all_syms = sorted(set(rbs_map.keys()) | set(lcs_map.keys()))
            for sym_k in all_syms:
                s_rb = rbs_map.get(sym_k)
                s_lc = lcs_map.get(sym_k)
                s_ret: Optional[float] = None
                s_reg: Optional[str] = None
                if s_rb is not None:
                    s_snap = getattr(s_rb, "snapshot", None)
                    if s_snap is not None and getattr(s_snap, "regime", None) is not None:
                        s_reg = str(getattr(s_snap.regime, "value", s_snap.regime))
                    s_hist = getattr(s_rb, "_history_bars", None) or ()
                    if len(s_hist) >= 2:
                        try:
                            cp, cl = float(s_hist[-2].close), float(s_hist[-1].close)
                            if cp > 0.0:
                                s_ret = (cl / cp - 1.0) * 100.0
                        except Exception:  # noqa: BLE001
                            s_ret = None
                s_rv20: Optional[float] = None
                if s_lc is not None and callable(getattr(s_lc, "_causal_annualized_vol", None)):
                    try:
                        rv_s = s_lc._causal_annualized_vol(ts_ms)
                        if rv_s is not None and float(rv_s) > 0.0:
                            s_rv20 = float(rv_s) * 100.0
                    except Exception:  # noqa: BLE001
                        s_rv20 = None
                market_by_symbol[sym_k] = SymbolDailyMarketSample(
                    market_daily_ret_pct=s_ret,
                    rv20_ann_pct=s_rv20,
                    hmm_regime=s_reg,
                )

        self._last_audit_daily_date[ctx.account_id] = utc_date
        if mon is not None:
            res = await safe_audit_invoke(
                mon,
                "record_daily_snapshot",
                ts_ms=ts_ms,
                equity=equity_val,
                has_active_exposure=has_active_exposure,
                market_daily_ret_pct=None if market_by_symbol else market_daily_ret_pct,
                rv20_ann_pct=None if market_by_symbol else rv20_ann_pct,
                hmm_regime=hmm_regime,
                market_by_symbol=market_by_symbol,
            )
            await self._apply_audit_result(ctx, res)

        # OBS-P0-4: 每日净值快照落盘至 telemetry.db（严格异常隔离）
        if self.telemetry_store is not None:
            try:
                day_start_ms = int(
                    utc_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000
                )
                day_end_ms = day_start_ms + 86_400_000
                is_dry = self._ctx_is_dry_run(ctx)
                costs = (
                    self.telemetry_store.sum_daily_costs(
                        ctx.account_id, is_dry, day_start_ms, day_end_ms
                    )
                    if callable(getattr(self.telemetry_store, "sum_daily_costs", None))
                    else {}
                )
                vl = getattr(ctx.runner, "virtual_ledger", None)
                sleeve_breakdown: Dict[str, Any] = {}
                unrealized_pnl: Optional[Decimal] = None
                if vl is not None:
                    if callable(getattr(vl, "summary", None)):
                        try:
                            raw_sum = vl.summary()
                            if isinstance(raw_sum, Mapping):
                                sleeve_breakdown = dict(raw_sum)
                        except Exception:  # noqa: BLE001
                            sleeve_breakdown = {}
                    mark_map = dict(getattr(ctx.runner, "_last_mark_prices", None) or {})
                    prec_map = getattr(ctx, "precision_by_symbol", None) or {}
                    u_acc = Decimal("0")
                    has_u = False
                    for pos in getattr(vl, "positions", {}).values():
                        if not getattr(pos, "is_open", False):
                            continue
                        sym_k = str(getattr(pos, "symbol", "") or "")
                        px = mark_map.get(sym_k) or getattr(pos, "entry_price", None)
                        if px is not None:
                            px_d = Decimal(str(px))
                            if px_d > Decimal("0"):
                                prec_obj = prec_map.get(sym_k)
                                raw_cs = getattr(prec_obj, "contract_size", None) if prec_obj is not None else None
                                contract_size = Decimal(str(raw_cs)) if raw_cs is not None else Decimal("1")
                                u_acc += (
                                    Decimal(str(pos.qty))
                                    * contract_size
                                    * (px_d - Decimal(str(pos.entry_price)))
                                )
                                has_u = True
                    if has_u:
                        unrealized_pnl = u_acc

                lev_tier: Optional[str] = None
                eff_lev_max: Optional[float] = None
                lc_candidates = list(lcs_map.values()) if lcs_map else ([lc] if lc is not None else [])
                for cand_lc in lc_candidates:
                    if cand_lc is not None and callable(getattr(cand_lc, "to_state_dict", None)):
                        try:
                            st = cand_lc.to_state_dict() or {}
                            if lev_tier is None and st.get("dd_tier") is not None:
                                lev_tier = str(st.get("dd_tier"))
                            for lv_k in ("effective_leverage", "last_leverage", "current_leverage", "max_leverage"):
                                lv_v = st.get(lv_k)
                                if lv_v is not None:
                                    lv_f = float(lv_v)
                                    eff_lev_max = lv_f if eff_lev_max is None else max(eff_lev_max, lv_f)
                                    break
                        except Exception:  # noqa: BLE001
                            continue

                mon_snap = mon.status_snapshot() if callable(getattr(mon, "status_snapshot", None)) else {}
                peak_eq = mon_snap.get("peak_equity")
                if peak_eq is None or float(peak_eq) <= 0.0:
                    peak_eq = equity_dec_str if equity_dec_str is not None else str(equity_val)
                margin_ratio_pct, min_liq_dist_pct = self._last_margin_metrics.get(
                    ctx.account_id, (None, None)
                )

                self.telemetry_store.record_daily_snapshot(
                    utc_date=utc_date,
                    account_id=ctx.account_id,
                    dry_run=is_dry,
                    ts_ms=ts_ms,
                    exchange=ctx.exchange,
                    equity_quote=equity_dec_str if equity_dec_str is not None else str(equity_val),
                    available_balance_quote=available_balance_dec,
                    unrealized_pnl_quote=unrealized_pnl,
                    daily_realized_gross=costs.get("realized_gross", Decimal("0")),
                    daily_fee_quote=costs.get("fee_quote", Decimal("0")),
                    daily_funding_quote=costs.get("funding_quote", Decimal("0")),
                    daily_realized_net=costs.get("realized_net", Decimal("0")),
                    peak_equity_quote=peak_eq,
                    drawdown_pct=float(mon_snap.get("dd_pct") or 0.0),
                    cusum_sigma=float(mon_snap.get("cusum_sigma") or 0.0),
                    underwater_days=int(mon_snap.get("underwater_days") or 0),
                    margin_ratio_pct=margin_ratio_pct,
                    min_liq_distance_pct=min_liq_dist_pct,
                    active_positions_count=int(active_cnt),
                    leverage_tier=lev_tier,
                    effective_leverage_max=eff_lev_max,
                    audit_level=str(
                        mon_snap.get("level") or ("L2_PROTECT" if ctx.audit_draining else "OK")
                    ),
                    draining_active=bool(mon_snap.get("draining_active", ctx.audit_draining)),
                    sleeve_breakdown=sleeve_breakdown,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "账号 %s 每日净值快照写入 telemetry_store 异常（已隔离）: %s",
                    ctx.account_id,
                    exc,
                )

    async def _refresh_account_portfolio_allocator(self, ctx: AccountContext, ts_ms: int) -> None:
        """每日 UTC 00:00 聚合分品种策略净值日收益并刷新 PortfolioRiskAllocator（严格 Opt-In / 故障隔离）。"""
        alloc = getattr(ctx.runner, "portfolio_allocator", None)
        if alloc is None or not bool(getattr(alloc, "enabled", False)):
            return
        utc_dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
        utc_date = utc_dt.strftime("%Y-%m-%d")
        if self._last_allocator_daily_date.get(ctx.account_id) == utc_date:
            return
        try:
            prev_dt = utc_dt - timedelta(days=1)
            prev_date = prev_dt.strftime("%Y-%m-%d")
            prev_day_start_ms = int(
                prev_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000
            )
            prev_day_end_ms = prev_day_start_ms + 86_400_000

            realized_dec_by_sym: Dict[str, Decimal] = {}
            list_fn = getattr(ctx.runner.store, "list_intents", None)
            if callable(list_fn):
                for rec in list_fn(account_id=ctx.account_id) or ():
                    if getattr(rec, "status", None) != IntentStatus.CLOSED:
                        continue
                    closed_ts = int(getattr(rec, "updated_ts_ms", 0) or 0)
                    if prev_day_start_ms <= closed_ts < prev_day_end_ms:
                        sym_k = str(getattr(getattr(rec, "intent", None), "symbol", "") or "")
                        pnl_raw = getattr(rec, "realized_pnl_quote", None)
                        if sym_k and pnl_raw is not None:
                            realized_dec_by_sym[sym_k] = (
                                realized_dec_by_sym.get(sym_k, Decimal("0")) + Decimal(str(pnl_raw))
                            )

            # P1-08 (supervisor side): merge previous day's per-symbol funding net into realized_by_sym
            if self.telemetry_store is not None and callable(
                getattr(self.telemetry_store, "query_funding_payments", None)
            ):
                try:
                    funding_rows = self.telemetry_store.query_funding_payments(
                        account_id=ctx.account_id,
                        dry_run=self._ctx_is_dry_run(ctx),
                        start_ts_ms=prev_day_start_ms,
                        end_ts_ms=prev_day_end_ms - 1,
                    )
                    for fp in funding_rows or ():
                        sym_k = str(fp.get("symbol") or "").strip()
                        pay_raw = fp.get("payment_quote")
                        if sym_k and pay_raw is not None:
                            realized_dec_by_sym[sym_k] = (
                                realized_dec_by_sym.get(sym_k, Decimal("0")) + Decimal(str(pay_raw))
                            )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "账号 %s PortfolioRiskAllocator 合并日度资金费失败（已隔离）: %s",
                        ctx.account_id,
                        exc,
                    )

            realized_by_sym: Dict[str, float] = {
                sym_k: float(val) for sym_k, val in realized_dec_by_sym.items()
            }

            unrealized_by_sym: Dict[str, float] = {}
            vl = getattr(ctx.runner, "virtual_ledger", None)
            mark_map = dict(getattr(ctx.runner, "_last_mark_prices", None) or {})
            if vl is not None:
                for pos in getattr(vl, "positions", {}).values():
                    if not getattr(pos, "is_open", False):
                        continue
                    sym_k = str(getattr(pos, "symbol", "") or "")
                    px = mark_map.get(sym_k) or getattr(pos, "entry_price", None)
                    if sym_k and px is not None and Decimal(str(px)) > Decimal("0"):
                        u = float(pos.qty * (Decimal(str(px)) - pos.entry_price))
                        unrealized_by_sym[sym_k] = unrealized_by_sym.get(sym_k, 0.0) + u

            eq_val: Optional[float] = None
            if vl is not None and float(getattr(vl, "total_equity", 0) or 0) > 0.0:
                eq_val = float(vl.total_equity)
            elif callable(getattr(ctx.runner.backend, "fetch_balance", None)):
                try:
                    bal = await ctx.runner.backend.fetch_balance("USDT")
                    tot = getattr(bal, "total", None)
                    if tot is not None and float(tot) > 0.0:
                        eq_val = float(tot)
                except Exception:  # noqa: BLE001
                    eq_val = None

            if eq_val is not None and eq_val > 0.0 and callable(getattr(alloc, "record_sleeve_daily_pnl", None)):
                alloc.record_sleeve_daily_pnl(
                    prev_date,
                    realized_pnl_by_symbol=realized_by_sym,
                    unrealized_pnl_by_symbol=unrealized_by_sym,
                    total_equity=eq_val,
                    persist=False,
                )
            if callable(getattr(alloc, "refresh_if_due", None)):
                alloc.refresh_if_due(ts_ms, persist=True)
            self._last_allocator_daily_date[ctx.account_id] = utc_date
        except Exception as exc:  # noqa: BLE001
            logger.warning("账号 %s PortfolioRiskAllocator 每日刷新异常（已隔离）: %s", ctx.account_id, exc)

    async def _sync_account_funding_payments(self, ctx: AccountContext, ts_ms: int) -> None:
        """OBS-P0-3: 每小时同步永续合约资金费率实际结算流水并幂等写入 telemetry.db。"""
        if self.telemetry_store is None:
            return
        last_ts = self._last_funding_sync_ts_ms.get(ctx.account_id, 0)
        if last_ts > 0 and (ts_ms - last_ts) < self._funding_sync_interval_ms:
            return
        try:
            fetch_fn = getattr(ctx.runner.backend, "fetch_funding_payments", None)
            if not callable(fetch_fn):
                inner_adapter = getattr(ctx.runner.backend, "_adapter", None)
                fetch_fn = (
                    getattr(inner_adapter, "fetch_funding_payments", None)
                    if inner_adapter is not None
                    else None
                )
            if not callable(fetch_fn):
                self._last_funding_sync_ts_ms[ctx.account_id] = ts_ms
                return

            since_ms = max(0, last_ts - 60_000) if last_ts > 0 else max(0, ts_ms - 86_400_000)
            res = fetch_fn(since_ms=since_ms)
            rows = await res if inspect.isawaitable(res) else res
            is_dry = self._ctx_is_dry_run(ctx)
            vl = getattr(ctx.runner, "virtual_ledger", None)
            vl_positions = getattr(vl, "positions", None) if vl is not None else None

            def _resolve_strategy_weights(sym_name: str) -> List[Tuple[str, Decimal]]:
                if not isinstance(vl_positions, Mapping):
                    return []
                qty_by_strat: Dict[str, Decimal] = {}
                for pos in vl_positions.values():
                    if not getattr(pos, "is_open", False):
                        continue
                    if str(getattr(pos, "symbol", "") or "") != sym_name:
                        continue
                    sid = str(getattr(pos, "strategy_id", "") or "").strip()
                    if not sid:
                        continue
                    abs_q = abs(Decimal(str(getattr(pos, "qty", "0"))))
                    if abs_q > Decimal("0"):
                        qty_by_strat[sid] = qty_by_strat.get(sid, Decimal("0")) + abs_q
                total_q = sum(qty_by_strat.values(), Decimal("0"))
                if total_q <= Decimal("0"):
                    return []
                return [
                    (sid, q / total_q)
                    for sid, q in sorted(qty_by_strat.items())
                ]

            for row in rows or ():
                if not isinstance(row, Mapping):
                    continue
                bill_id = row.get("exchange_bill_id") or row.get("bill_id") or row.get("id")
                pay_q = row.get("payment_quote")
                if bill_id is None or pay_q is None:
                    continue
                sym_name = str(row.get("symbol") or (ctx.symbols[0] if ctx.symbols else ""))
                pay_dec = Decimal(str(pay_q))
                weights = _resolve_strategy_weights(sym_name)
                if not weights:
                    self.telemetry_store.record_funding_payment(
                        ts_ms=row.get("ts_ms", ts_ms),
                        account_id=ctx.account_id,
                        dry_run=is_dry,
                        exchange=ctx.exchange,
                        symbol=sym_name,
                        exchange_bill_id=str(bill_id),
                        funding_rate=row.get("funding_rate"),
                        position_notional=row.get("position_notional"),
                        payment_quote=pay_dec,
                        currency=str(row.get("currency") or "USDT"),
                        source=str(row.get("source") or "exchange_bill"),
                        raw=row.get("raw") if "raw" in row else row,
                        strategy_id="",
                        allocation_weight=Decimal("1"),
                    )
                elif len(weights) == 1:
                    sid, w = weights[0]
                    self.telemetry_store.record_funding_payment(
                        ts_ms=row.get("ts_ms", ts_ms),
                        account_id=ctx.account_id,
                        dry_run=is_dry,
                        exchange=ctx.exchange,
                        symbol=sym_name,
                        exchange_bill_id=str(bill_id),
                        funding_rate=row.get("funding_rate"),
                        position_notional=row.get("position_notional"),
                        payment_quote=pay_dec,
                        currency=str(row.get("currency") or "USDT"),
                        source=str(row.get("source") or "exchange_bill"),
                        raw=row.get("raw") if "raw" in row else row,
                        strategy_id=sid,
                        allocation_weight=w,
                    )
                else:
                    allocated_sum = Decimal("0")
                    for idx, (sid, w) in enumerate(weights):
                        if idx == len(weights) - 1:
                            share = pay_dec - allocated_sum
                        else:
                            share = (pay_dec * w).quantize(Decimal("0.00000001"))
                            allocated_sum += share
                        self.telemetry_store.record_funding_payment(
                            ts_ms=row.get("ts_ms", ts_ms),
                            account_id=ctx.account_id,
                            dry_run=is_dry,
                            exchange=ctx.exchange,
                            symbol=sym_name,
                            exchange_bill_id=f"{bill_id}::{sid}",
                            funding_rate=row.get("funding_rate"),
                            position_notional=row.get("position_notional"),
                            payment_quote=share,
                            currency=str(row.get("currency") or "USDT"),
                            source=str(row.get("source") or "exchange_bill"),
                            raw=row.get("raw") if "raw" in row else row,
                            strategy_id=sid,
                            allocation_weight=w,
                        )
            self._last_funding_sync_ts_ms[ctx.account_id] = ts_ms
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "账号 %s 资金费率流水同步异常（已隔离）: %s",
                ctx.account_id,
                exc,
            )

    def _sample_system_health(self, ts_ms: int, loop_duration_ms: float) -> None:
        """OBS-P2-1: 每 60s 节流采样全账号及进程级 __global__ 健康指标写入 system_health_samples。"""
        if self.telemetry_store is None:
            return
        if (
            self._last_health_sample_ts_ms > 0
            and (ts_ms - self._last_health_sample_ts_ms) < self._health_sample_interval_ms
        ):
            return
        self._last_health_sample_ts_ms = ts_ms
        try:
            total_active = 0
            any_draining = False
            any_cb_open = False
            any_degraded_or_paused = False

            for acc_id, ctx in self._contexts.items():
                reconcile_ms = self._last_reconcile_duration_ms.get(acc_id)
                cur_runner_err = int(getattr(ctx.runner, "_api_errors_total", 0) or 0)
                prev_runner_err = self._health_last_runner_api_errors.get(acc_id, 0)
                runner_err_delta = max(0, cur_runner_err - prev_runner_err)
                self._health_last_runner_api_errors[acc_id] = cur_runner_err

                cur_runner_429 = int(getattr(ctx.runner, "_rate_limit_429_total", 0) or 0)
                prev_runner_429 = self._health_last_runner_429.get(acc_id, 0)
                runner_429_delta = max(0, cur_runner_429 - prev_runner_429)
                self._health_last_runner_429[acc_id] = cur_runner_429

                cur_ws_reconn = self._extract_ws_reconnect_count(ctx, ts_ms)
                prev_ws_reconn = self._health_last_ws_reconnects.get(acc_id, 0)
                ws_reconn_counter_delta = max(0, cur_ws_reconn - prev_ws_reconn)
                self._health_last_ws_reconnects[acc_id] = cur_ws_reconn

                api_err_delta = self._health_api_errors_accum.pop(acc_id, 0) + runner_err_delta
                rl_429_delta = self._health_429_accum.pop(acc_id, 0) + runner_429_delta
                ws_reconn_delta = self._health_ws_reconnects_accum.pop(acc_id, 0) + ws_reconn_counter_delta
                ws_pub_age, ws_priv_age, _ = self._extract_ws_ages_sec(ctx, ts_ms)
                try:
                    active_cnt = int(
                        ctx.runner.store.active_count(
                            dry_run=self._ctx_is_dry_run(ctx),
                            account_id=acc_id,
                        )
                    )
                except Exception:  # noqa: BLE001
                    active_cnt = 0
                status_str, cb_state = self._compute_account_health_status(ctx)
                total_active += active_cnt
                if ctx.audit_draining:
                    any_draining = True
                if cb_state == "open":
                    any_cb_open = True
                if status_str != "ok":
                    any_degraded_or_paused = True

                self.telemetry_store.record_system_health_sample(
                    ts_ms=ts_ms,
                    account_id=acc_id,
                    exchange=ctx.exchange,
                    loop_duration_ms=float(loop_duration_ms),
                    reconcile_duration_ms=reconcile_ms,
                    api_errors_delta=api_err_delta,
                    rate_limit_429_delta=rl_429_delta,
                    ws_public_age_sec=ws_pub_age,
                    ws_private_age_sec=ws_priv_age,
                    ws_reconnects_delta=ws_reconn_delta,
                    active_positions=active_cnt,
                    account_status=status_str,
                    circuit_breaker_state=cb_state,
                    audit_draining=bool(ctx.audit_draining),
                )

            process_rss_mb: Optional[float] = None
            if resource is not None:
                try:
                    raw_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    if raw_rss > 0.0:
                        if sys.platform == "darwin":
                            process_rss_mb = raw_rss / (1024.0 * 1024.0)
                        else:
                            process_rss_mb = raw_rss / 1024.0
                except Exception:  # noqa: BLE001
                    process_rss_mb = None

            open_fds: Optional[int] = None
            try:
                open_fds = len(os.listdir("/proc/self/fd"))
            except Exception:  # noqa: BLE001
                open_fds = None

            self.telemetry_store.record_system_health_sample(
                ts_ms=ts_ms,
                account_id="__global__",
                exchange=None,
                loop_duration_ms=float(loop_duration_ms),
                reconcile_duration_ms=None,
                api_errors_delta=0,
                rate_limit_429_delta=0,
                ws_public_age_sec=None,
                ws_private_age_sec=None,
                ws_reconnects_delta=0,
                active_positions=total_active,
                account_status="degraded" if any_degraded_or_paused else "ok",
                circuit_breaker_state="open" if any_cb_open else "closed",
                audit_draining=any_draining,
                process_rss_mb=process_rss_mb,
                open_fds=open_fds,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("系统健康遥测采样异常（已隔离）: %s", exc)


    async def _maybe_emit_paper_digest(self, now_sec: Optional[float] = None) -> bool:
        """定期向 Telegram 发送模拟盘净值与持仓摘要（严格异常隔离，绝不影响交易主循环）。"""
        if self._paper_digest_interval_sec <= 0.0 or not callable(self.notify_fn):
            return False

        paper_summaries: List[Dict[str, Any]] = []
        for aid, ctx in self._contexts.items():
            backend = getattr(ctx.runner, "backend", None)
            if not getattr(backend, "is_paper_backend", False):
                continue
            summary_fn = getattr(backend, "status_summary", None)
            if not callable(summary_fn):
                continue
            try:
                raw_sum = summary_fn()
                if isinstance(raw_sum, Mapping):
                    item = dict(raw_sum)
                    item.setdefault("account_id", aid)
                    paper_summaries.append(item)
            except Exception as exc:  # noqa: BLE001
                logger.warning("采集模拟盘账号 %s 摘要失败（已隔离）: %s", aid, exc)

        if not paper_summaries:
            return False

        ts_now = float(now_sec) if now_sec is not None else time.time()
        if (
            self._last_paper_digest_ts > 0.0
            and (ts_now - self._last_paper_digest_ts) < self._paper_digest_interval_sec
        ):
            return False

        def _safe_int(val: Any) -> int:
            try:
                return int(val or 0)
            except (TypeError, ValueError):
                return 0

        try:
            details: Dict[str, Any] = {}
            account_lines: List[str] = []
            for s in paper_summaries:
                aid = str(s.get("account_id") or "default")
                quote = str(s.get("quote_currency") or "USDT")
                eq = str(s.get("equity") or "0")
                ret = str(s.get("return_pct") or "0")
                dd = str(s.get("max_drawdown_pct") or "0")
                rpnl = str(s.get("realized_pnl") or "0")
                upnl = str(s.get("unrealized_pnl") or "0")
                pos_cnt = _safe_int(s.get("open_positions_count"))
                ord_cnt = _safe_int(s.get("open_orders_count"))
                account_lines.append(
                    f"{aid}: equity={eq} {quote}, ret={ret}%, max_dd={dd}%, "
                    f"rPnL={rpnl}, uPnL={upnl}, pos={pos_cnt}, orders={ord_cnt}"
                )

            if len(paper_summaries) == 1:
                s0 = paper_summaries[0]
                details.update(
                    {
                        "account_id": str(s0.get("account_id") or "default"),
                        "equity": str(s0.get("equity") or "0"),
                        "return_pct": str(s0.get("return_pct") or "0"),
                        "max_drawdown_pct": str(s0.get("max_drawdown_pct") or "0"),
                        "realized_pnl": str(s0.get("realized_pnl") or "0"),
                        "unrealized_pnl": str(s0.get("unrealized_pnl") or "0"),
                        "open_positions_count": _safe_int(s0.get("open_positions_count")),
                        "open_orders_count": _safe_int(s0.get("open_orders_count")),
                    }
                )
            else:
                details["accounts"] = "; ".join(account_lines)
                details["account_count"] = len(paper_summaries)

            self._last_paper_digest_ts = ts_now
            res = self.notify_fn("paper_digest", "模拟盘定时播报", details)
            if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                await res
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("paper_digest 定时播报构造或发送异常（已隔离）: %s", exc)
            return False

    async def _run_maintenance_cycle(self, now_ms: Optional[int] = None) -> None:
        """OBS-P2-2 / AUD-SR-P2-01: 执行每 5 分钟 WAL checkpoint 与每 24 小时归档/清理维护（工作线程异步隔离）。"""
        ts_ms = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        raw_db_path = getattr(self.store, "db_path", None)
        db_path_str = str(raw_db_path).strip() if raw_db_path else ""
        is_file_intent_store = (
            isinstance(self.store, IntentStore)
            and bool(db_path_str)
            and db_path_str != ":memory:"
        )
        try:
            if is_file_intent_store and "wal_checkpoint" not in getattr(self.store, "__dict__", {}):
                await asyncio.to_thread(_run_sqlite_wal_checkpoint_file, db_path_str, "TRUNCATE")
            elif not (isinstance(self.store, IntentStore) and db_path_str == ":memory:"):
                await asyncio.to_thread(self.store.wal_checkpoint, "TRUNCATE")
        except Exception as exc:  # noqa: BLE001
            logger.warning("定期 WAL checkpoint 失败: %s", exc)

        if self.audit_journal is not None and callable(
            getattr(self.audit_journal, "wal_checkpoint", None)
        ):
            try:
                await asyncio.to_thread(self.audit_journal.wal_checkpoint, "PASSIVE")
            except Exception as exc:  # noqa: BLE001
                logger.warning("自审数据库 WAL checkpoint 失败: %s", exc)

        if self.telemetry_store is not None and callable(
            getattr(self.telemetry_store, "wal_checkpoint", None)
        ):
            try:
                await asyncio.to_thread(self.telemetry_store.wal_checkpoint, "PASSIVE")
            except Exception as exc:  # noqa: BLE001
                logger.warning("遥测数据库 WAL checkpoint 失败: %s", exc)

        if (
            self._last_daily_maintenance_ts_ms == 0
            or (ts_ms - self._last_daily_maintenance_ts_ms) >= self._daily_maintenance_interval_ms
        ):
            self._last_daily_maintenance_ts_ms = ts_ms
            older_than_30d = ts_ms - 30 * 86_400_000
            if (
                db_path_str
                and db_path_str != ":memory:"
                and callable(getattr(self.store, "archive_old_audit_events", None))
            ):
                try:
                    utc_tag = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y%m%d")
                    archive_path = Path(db_path_str).parent / "audit_archive" / f"audit_events_{utc_tag}.jsonl"
                    if is_file_intent_store and "archive_old_audit_events" not in getattr(self.store, "__dict__", {}):
                        await asyncio.to_thread(
                            _run_sqlite_archive_old_audit_events_file,
                            db_path_str,
                            older_than_30d,
                            archive_path,
                        )
                    else:
                        await asyncio.to_thread(
                            self.store.archive_old_audit_events,
                            older_than_30d,
                            archive_path=archive_path,
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("历史审计事件归档失败（已隔离）: %s", exc)

            if self.telemetry_store is not None and callable(
                getattr(self.telemetry_store, "prune_old_records", None)
            ):
                try:
                    await asyncio.to_thread(self.telemetry_store.prune_old_records, now_ms=ts_ms)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("遥测数据库过期数据清理失败（已隔离）: %s", exc)

            if self.telemetry_store is not None and callable(
                getattr(self.telemetry_store, "incremental_vacuum", None)
            ):
                try:
                    await asyncio.to_thread(self.telemetry_store.incremental_vacuum, 200)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("遥测数据库 incremental_vacuum 失败（已隔离）: %s", exc)

            if self.telemetry_store is not None and callable(
                getattr(self.telemetry_store, "wal_checkpoint", None)
            ):
                try:
                    await asyncio.to_thread(self.telemetry_store.wal_checkpoint, "TRUNCATE")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("遥测数据库低峰 WAL TRUNCATE checkpoint 失败（已隔离）: %s", exc)

        await self._maybe_emit_paper_digest(now_sec=ts_ms / 1000.0)

    async def panic_account(
        self,
        account_id: str,
        *,
        reason: str = "panic",
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """按账号执行急停：暂停该账号并在其独立锁内撤单/市价强平全部非终态意图。

        支持 ``account_id="all"`` 对全部账号并发急停；指定单个账号时绝不影响其它账号。
        """
        ts = now_ms if now_ms is not None else int(time.time() * 1000)
        target_ids = (
            self.list_account_ids()
            if str(account_id).strip().lower() == "all"
            else [self.get_context(account_id).account_id]
        )
        results: Dict[str, Any] = {}
        total_canceled = 0
        total_exited = 0
        total_orphan_canceled = 0
        total_orphan_flattened = 0
        top_errors: List[str] = []
        _set_flag = getattr(self.store, "set_runtime_flag", None)
        for acc_id in target_ids:
            ctx = self._contexts[acc_id]
            async with ctx.exclusive():
                ctx.pause(reason=reason)
                if callable(_set_flag):
                    try:
                        _set_flag(acc_id, paused=True, pause_reason=reason, operator=reason)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("panic_account 持久化 runtime_flags 失败 (%s): %s", acc_id, exc)
                self._sync_health_audit_state(ctx)
                non_term = ctx.runner.store.list_non_terminal_intents(account_id=acc_id)
                closed_ids: List[str] = []
                errors: List[Dict[str, str]] = []
                acc_canceled = 0
                acc_exited = 0
                for rec in non_term:
                    try:
                        filled = Decimal(rec.filled_qty)
                        if filled > Decimal("0") or rec.status in (
                            IntentStatus.ACTIVE,
                            IntentStatus.CLOSING,
                        ):
                            await ctx.runner.force_exit_intent(
                                rec.intent_id,
                                reason=reason,
                                ts_ms=ts,
                                emergency=True,
                            )
                            acc_exited += 1
                        else:
                            await ctx.runner.cancel_intent(rec.intent_id)
                            acc_canceled += 1
                        closed_ids.append(rec.intent_id)
                    except Exception as exc:  # noqa: BLE001
                        err_text = str(exc)
                        errors.append({"intent_id": rec.intent_id, "error": err_text})
                        top_errors.append(f"{acc_id}/{rec.intent_id}: {err_text}")

                # P0-08 Exchange-Truth Sweep：清理完本地非终态意图后，全量清扫交易所孤儿挂单与孤儿仓位
                acc_orphan_canceled = 0
                acc_orphan_flattened = 0
                sweep_fn = getattr(ctx.runner, "exchange_truth_sweep", None)
                if callable(sweep_fn):
                    try:
                        sweep_res = await sweep_fn(
                            reason=reason,
                            ts_ms=ts,
                            symbols=ctx.symbols,
                        )
                        if isinstance(sweep_res, Mapping):
                            acc_orphan_canceled = int(sweep_res.get("orphan_canceled", 0) or 0)
                            acc_orphan_flattened = int(sweep_res.get("orphan_flattened", 0) or 0)
                            for s_err in sweep_res.get("errors") or ():
                                err_str = str(s_err)
                                errors.append({"intent_id": "__exchange_sweep__", "error": err_str})
                                top_errors.append(f"{acc_id}/sweep: {err_str}")
                    except Exception as exc:  # noqa: BLE001
                        err_text = str(exc)
                        logger.warning("panic_account Exchange-Truth Sweep 异常 (%s): %s", acc_id, exc)
                        errors.append({"intent_id": "__exchange_sweep__", "error": err_text})
                        top_errors.append(f"{acc_id}/sweep: {err_text}")

                total_canceled += acc_canceled
                total_exited += acc_exited
                total_orphan_canceled += acc_orphan_canceled
                total_orphan_flattened += acc_orphan_flattened
                results[acc_id] = {
                    "paused": True,
                    "canceled": acc_canceled,
                    "exited": acc_exited,
                    "orphan_canceled": acc_orphan_canceled,
                    "orphan_flattened": acc_orphan_flattened,
                    "handled_intents": closed_ids,
                    "errors": errors,
                }
        return {
            "action": "panic",
            "account_ids": target_ids,
            "canceled": total_canceled,
            "exited": total_exited,
            "orphan_canceled": total_orphan_canceled,
            "orphan_flattened": total_orphan_flattened,
            "errors": top_errors,
            "results": results,
        }

    async def panic(
        self,
        account_id: str,
        *,
        reason: str = "panic",
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        return await self.panic_account(account_id, reason=reason, now_ms=now_ms)

    # -- 并发调度循环 ------------------------------------------------------ #

    async def step_account(
        self,
        account_id: str,
        *,
        now_ms: Optional[int] = None,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
    ) -> ReconcileSummary:
        """执行单个账号的一轮对账与所属策略扫描（按账号独立加锁）。"""
        ctx = self.get_context(account_id)
        ts = now_ms if now_ms is not None else int(time.time() * 1000)

        loop_t0 = time.perf_counter()
        scanners_to_run: List[Any] = []
        eff_precision: Optional[Mapping[str, MarketPrecision]] = None
        mon: Optional[Any] = None
        lcs_map_step: Dict[str, Any] = {}
        async with ctx.exclusive():
            if ctx.paused or ctx.runner.paused:
                self._sync_health_audit_state(ctx)
                self._sample_system_health(ts, max(0.0, (time.perf_counter() - loop_t0) * 1000.0))
                return ReconcileSummary(
                    checked_intents=0,
                    reconciled_intents=0,
                    closed_intents=0,
                )
            eff_precision = (
                precision_by_symbol
                if precision_by_symbol is not None
                else ctx.precision_by_symbol
            )
            # P0-1：对齐 ExecutionRunner.run_loop()，对账前先清理超时 ENTERING 意图
            try:
                expire_fn = getattr(ctx.runner, "_expire_stale_entering_intents", None)
                if callable(expire_fn):
                    await expire_fn(ts)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "账号 %s 过期 ENTERING 意图清理异常: %s",
                    acc_id_safe(account_id),
                    exc,
                )

            rec_t0 = time.perf_counter()
            try:
                summary = await ctx.runner.reconcile_all(
                    precision_by_symbol=eff_precision,
                    default_precision=default_precision,
                    symbols=ctx.symbols or None,
                    ts_ms=ts,
                )
                rec_elapsed_sec = max(0.0, time.perf_counter() - rec_t0)
                self._last_reconcile_duration_ms[ctx.account_id] = rec_elapsed_sec * 1000.0
                if self.health_server is not None and getattr(self.health_server, "registry", None) is not None:
                    try:
                        reg = self.health_server.registry
                        if callable(getattr(reg, "observe_reconcile_duration", None)):
                            reg.observe_reconcile_duration(ctx.account_id, rec_elapsed_sec)
                        if callable(getattr(reg, "set_active_positions", None)):
                            active_cnt_m = ctx.runner.store.active_count(
                                dry_run=self._ctx_is_dry_run(ctx),
                                account_id=ctx.account_id,
                            )
                            reg.set_active_positions(ctx.account_id, ctx.exchange, active_cnt_m)
                    except Exception:  # noqa: BLE001
                        pass
                ctx.api_error_breaker.record_ok()
                if ctx.runner.paused and not ctx.paused:
                    ctx.pause(reason="virtual_ledger_drift")
            except Exception as exc:  # noqa: BLE001
                rec_elapsed_sec = max(0.0, time.perf_counter() - rec_t0)
                self._last_reconcile_duration_ms[ctx.account_id] = rec_elapsed_sec * 1000.0
                self._record_api_error_telemetry(ctx, str(exc))
                tripped = ctx.api_error_breaker.record_error("reconcile_all", str(exc))
                if tripped:
                    ctx.pause(reason=f"api_error_breaker:{exc}")
                self._sync_health_audit_state(ctx)
                self._sample_system_health(ts, max(0.0, (time.perf_counter() - loop_t0) * 1000.0))
                logger.warning("账号 %s 对账异常: %s", acc_id_safe(account_id), exc)
                return ReconcileSummary(
                    checked_intents=0,
                    reconciled_intents=0,
                    closed_intents=0,
                    errors=({"account_id": account_id, "stage": "reconcile_all", "error": str(exc)},),
                )

            # P0-1：对账后驱动统一 Maker 追单循环（仅将真正的 FATAL_ERROR 合入 errors / 熔断器）
            if not ctx.paused and not ctx.runner.paused:
                chase_fn = getattr(ctx.runner, "_chase_entering_intents", None)
                if callable(chase_fn):
                    try:
                        chase_errors = await chase_fn(
                            ts,
                            precision_by_symbol=eff_precision,
                            default_precision=default_precision,
                        )
                        if chase_errors:
                            first_err = str(chase_errors[0].get("error", "chase_entering_error"))
                            self._record_api_error_telemetry(ctx, first_err)
                            if ctx.api_error_breaker.record_error("chase_entering", first_err):
                                ctx.pause(reason=f"api_error_breaker:{first_err}")
                            summary = replace(
                                summary,
                                errors=summary.errors + tuple(chase_errors),
                            )
                    except Exception as exc:  # noqa: BLE001
                        self._record_api_error_telemetry(ctx, str(exc))
                        if ctx.api_error_breaker.record_error("chase_entering", str(exc)):
                            ctx.pause(reason=f"api_error_breaker:{exc}")
                        logger.warning(
                            "账号 %s ENTERING 追单异常: %s",
                            acc_id_safe(account_id),
                            exc,
                        )
                        summary = replace(
                            summary,
                            errors=summary.errors
                            + (
                                {
                                    "account_id": account_id,
                                    "stage": "chase_entering",
                                    "error": str(exc),
                                },
                            ),
                        )

            if ctx.atr_fn is not None and not ctx.paused and not ctx.runner.paused:
                try:
                    trail_errors = await ctx.runner._evaluate_trailing_stops(
                        ts,
                        precision_by_symbol=eff_precision,
                        default_precision=default_precision,
                        price_fn=ctx.price_fn,
                        atr_fn=ctx.atr_fn,
                    )
                    if trail_errors:
                        first_err = str(trail_errors[0].get("error", "trailing_stop_error"))
                        self._record_api_error_telemetry(ctx, first_err)
                        if ctx.api_error_breaker.record_error("trailing_stop", first_err):
                            ctx.pause(reason=f"api_error_breaker:{first_err}")
                        summary = replace(
                            summary,
                            errors=summary.errors + tuple(trail_errors),
                        )
                except Exception as exc:  # noqa: BLE001
                    self._record_api_error_telemetry(ctx, str(exc))
                    if ctx.api_error_breaker.record_error("trailing_stop", str(exc)):
                        ctx.pause(reason=f"api_error_breaker:{exc}")
                    logger.warning(
                        "账号 %s 追踪止损推进异常: %s",
                        acc_id_safe(account_id),
                        exc,
                    )
                    summary = replace(
                        summary,
                        errors=summary.errors
                        + ({"account_id": account_id, "stage": "trailing_stop", "error": str(exc)},),
                    )

            await self._sync_account_funding_payments(ctx, ts)
            await self._refresh_account_portfolio_allocator(ctx, ts)
            mon = self.audit_monitors.get(ctx.account_id) or ctx.audit_monitor
            if mon is not None:
                await self._sample_account_margin_audit(ctx, mon, ts)
            if mon is not None or self.telemetry_store is not None:
                await self._sample_account_daily_audit(ctx, mon, ts)
            if mon is not None and getattr(mon, "draining_active", False) and not ctx.audit_draining:
                ctx.enter_audit_draining(reason=str(getattr(mon, "draining_reason", "audit_l2_protect")))
            self._sync_health_ws_freshness(ctx, ts)
            self._sync_health_audit_state(ctx)
            if self.health_server is not None and hasattr(self.health_server, "record_heartbeat"):
                try:
                    self.health_server.record_heartbeat()
                except Exception:  # noqa: BLE001
                    pass

            # P1-1: Synchronize shared account peak equity across all leverage controllers on this account
            lcs_map_step = getattr(ctx.runner, "leverage_controllers", None) or {}
            if len(lcs_map_step) > 1:
                shared_peak = max(
                    (float(getattr(c, "peak_equity", 0.0) or 0.0) for c in lcs_map_step.values()),
                    default=0.0,
                )
                if shared_peak > 0.0:
                    for c in lcs_map_step.values():
                        sync_fn = getattr(c, "sync_peak_equity", None)
                        if callable(sync_fn):
                            sync_fn(shared_peak)

            acc_ohlcv_cache = getattr(ctx, "_ohlcv_cache", None)
            if acc_ohlcv_cache is None:
                acc_ohlcv_cache = {}
                setattr(ctx, "_ohlcv_cache", acc_ohlcv_cache)
            for scanner in self._scanners_by_account.get(ctx.account_id, ()):
                if getattr(scanner, "_ohlcv_cache", None) is None:
                    scanner._ohlcv_cache = acc_ohlcv_cache
                if mon is not None and getattr(mon, "draining_active", False) and not ctx.audit_draining:
                    _drain_reason = str(getattr(mon, "draining_reason", None) or "audit_l2_protect")
                    ctx.enter_audit_draining(reason=_drain_reason)
                    _cancel_entering_fn = getattr(ctx.runner, "cancel_entering_intents", None)
                    if callable(_cancel_entering_fn):
                        try:
                            await _cancel_entering_fn(reason=_drain_reason)
                        except Exception as _ce_exc:  # noqa: BLE001
                            logger.warning("账号 %s audit_draining 撤在途单异常: %s", ctx.account_id, _ce_exc)
                    self._sync_health_audit_state(ctx)
                if not scanner.enabled or ctx.paused or ctx.runner.paused:
                    continue
                # P0-1 / Module 2 (§3.2.2): 统一委托 runner.check_entry_gate(...)
                # 仅在无持仓时前置短路；有持仓交由 scanner.scan_and_submit 维护退出与止损。
                _has_open_pos = False
                _resolve_pos_fn = getattr(scanner, "_resolve_open_strategy_position", None)
                if callable(_resolve_pos_fn):
                    try:
                        _open_pos_chk, _ = _resolve_pos_fn(ctx.runner, scanner.config.strategy_id)
                        _has_open_pos = _open_pos_chk is not None
                    except Exception:  # noqa: BLE001
                        _has_open_pos = False
                if not _has_open_pos:
                    _gate_fn = getattr(ctx.runner, "check_entry_gate", None)
                    if callable(_gate_fn):
                        is_blk, blk_reason = _gate_fn(
                            scanner.config.symbol,
                            scanner.config.strategy_id,
                            fill_role="ENTRY",
                            now_ms=ts,
                        )
                    elif mon is not None and callable(getattr(mon, "is_entry_blocked", None)):
                        is_blk, blk_reason = mon.is_entry_blocked(
                            symbol=scanner.config.symbol,
                            strategy_id=scanner.config.strategy_id,
                        )
                    else:
                        is_blk, blk_reason = (False, None)
                    if is_blk:
                        logger.info(
                            "账号 %s 标的 %s 策略 %s 被统一门控阻断，跳过新开仓: %s",
                            ctx.account_id,
                            scanner.config.symbol,
                            scanner.config.strategy_id,
                            blk_reason,
                        )
                        continue
                scanners_to_run.append(scanner)

        # P2-05 读写锁分离：行情拉取与策略信号扫描移出 ctx.op_lock；
        # 仅在扫描命中信号后由 runner.submit_intent / update_stop_loss_price / force_exit_intent 内部获取共享排他锁。
        for scanner in scanners_to_run:
            if not scanner.enabled or ctx.paused or ctx.runner.paused:
                continue
            # P2-05 BLOCKER-2 修复：无锁扫描循环中，前置扫描器可能新触发 L2 audit_draining 或入场门控；
            # 在调用下一扫描器前必须重新校验 draining 与统一入场门控，无持仓时立即跳过。
            _draining_now = bool(ctx.audit_draining) or (
                mon is not None and bool(getattr(mon, "draining_active", False))
            )
            if _draining_now:
                _has_open_pos_post = False
                _resolve_pos_fn_post = getattr(scanner, "_resolve_open_strategy_position", None)
                if callable(_resolve_pos_fn_post):
                    try:
                        _open_pos_post, _ = _resolve_pos_fn_post(ctx.runner, scanner.config.strategy_id)
                        _has_open_pos_post = _open_pos_post is not None
                    except Exception:  # noqa: BLE001
                        _has_open_pos_post = False
                if not _has_open_pos_post:
                    logger.info(
                        "账号 %s 标的 %s 策略 %s 在无锁扫描前命中 L2 audit_draining，跳过新开仓",
                        ctx.account_id,
                        scanner.config.symbol,
                        scanner.config.strategy_id,
                    )
                    continue
                _gate_fn_post = getattr(ctx.runner, "check_entry_gate", None)
                if callable(_gate_fn_post):
                    _is_blk_post, _blk_reason_post = _gate_fn_post(
                        scanner.config.symbol,
                        scanner.config.strategy_id,
                        fill_role="ENTRY",
                        now_ms=ts,
                    )
                    if _is_blk_post and not _has_open_pos_post:
                        logger.info(
                            "账号 %s 标的 %s 策略 %s 在无锁扫描前被统一门控阻断，跳过: %s",
                            ctx.account_id,
                            scanner.config.symbol,
                            scanner.config.strategy_id,
                            _blk_reason_post,
                        )
                        continue
            try:
                await scanner.scan_and_submit(
                    ctx.runner,
                    now_ms=ts,
                    precision_by_symbol=eff_precision,
                    default_precision=default_precision,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "账号 %s 策略 %s 扫盘异常: %s",
                    ctx.account_id,
                    scanner.config.strategy_id,
                    exc,
                )
            need_post_sync = len(lcs_map_step) > 1 or (
                mon is not None and getattr(mon, "draining_active", False)
            )
            if need_post_sync:
                async with ctx.exclusive():
                    if len(lcs_map_step) > 1:
                        shared_peak = max(
                            (float(getattr(c, "peak_equity", 0.0) or 0.0) for c in lcs_map_step.values()),
                            default=0.0,
                        )
                        if shared_peak > 0.0:
                            for c in lcs_map_step.values():
                                sync_fn = getattr(c, "sync_peak_equity", None)
                                if callable(sync_fn):
                                    sync_fn(shared_peak)
                    if mon is not None and getattr(mon, "draining_active", False):
                        if not ctx.audit_draining:
                            _drain_reason = str(getattr(mon, "draining_reason", None) or "audit_l2_protect")
                            ctx.enter_audit_draining(reason=_drain_reason)
                            _cancel_entering_fn = getattr(ctx.runner, "cancel_entering_intents", None)
                            if callable(_cancel_entering_fn):
                                try:
                                    await _cancel_entering_fn(reason=_drain_reason)
                                except Exception as _ce_exc:  # noqa: BLE001
                                    logger.warning("账号 %s audit_draining 撤在途单异常: %s", ctx.account_id, _ce_exc)
                        self._sync_health_audit_state(ctx)

        self._sample_system_health(ts, max(0.0, (time.perf_counter() - loop_t0) * 1000.0))
        await self._maybe_emit_paper_digest(now_sec=ts / 1000.0)
        return summary

    async def run(
        self,
        *,
        poll_interval_sec: float = 5.0,
        max_iterations: Optional[int] = None,
        stop_event: Optional[asyncio.Event] = None,
        now_ms_fn: Optional[Callable[[], int]] = None,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
        wal_checkpoint_interval_sec: float = 300.0,
    ) -> Dict[str, List[ReconcileSummary]]:
        """并发启动所有 ``AccountContext`` 循环与共享 WS，支持优雅停机。"""
        if poll_interval_sec <= 0:
            raise ValueError("poll_interval_sec 必须 > 0")
        if max_iterations is not None and max_iterations < 1:
            raise ValueError("max_iterations 必须 >= 1")

        eff_stop = stop_event if stop_event is not None else asyncio.Event()
        results: Dict[str, Any] = {
            acc_id: (deque(maxlen=200) if max_iterations is None else [])
            for acc_id in self.list_account_ids()
        }

        if self.public_ws_pool is not None:
            await self.public_ws_pool.start()
        for ctx in self._contexts.values():
            if ctx.private_ws is not None:
                await ctx.private_ws.start()

        async def _notify_account_loop_error(
            acc_id: str,
            exc: Exception,
            consecutive_errors: int,
            backoff_sec: float,
        ) -> None:
            ctx = self._contexts[acc_id]
            fn = self.notify_fn
            if not callable(fn):
                fn = getattr(ctx.runner, "_notify", None)
            if not callable(fn):
                notifier = getattr(ctx.runner, "notifier", None)
                fn = getattr(notifier, "notify", None) if notifier is not None else None
            if not callable(fn):
                return
            try:
                res = fn(
                    "account_loop_error",
                    f"账号 {acc_id} 守护循环异常（已隔离重试）",
                    {
                        "account_id": acc_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "consecutive_errors": consecutive_errors,
                        "backoff_sec": round(backoff_sec, 3),
                    },
                )
                if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                    await res
            except Exception as notify_exc:  # noqa: BLE001
                logger.warning("账号 %s 循环异常告警发送失败（已隔离）: %s", acc_id, notify_exc)

        async def _account_loop(acc_id: str) -> None:
            iters = 0
            consecutive_errors = 0
            base_backoff_sec = min(float(poll_interval_sec), 2.0)
            max_backoff_sec = max(float(poll_interval_sec) * 4.0, 60.0)
            while not eff_stop.is_set():
                iters += 1
                ts = now_ms_fn() if now_ms_fn is not None else int(time.time() * 1000)
                try:
                    summary = await self.step_account(
                        acc_id,
                        now_ms=ts,
                        precision_by_symbol=precision_by_symbol,
                        default_precision=default_precision,
                    )
                    results[acc_id].append(summary)
                    consecutive_errors = 0
                    if acc_id in self._account_errors:
                        self._account_errors.pop(acc_id, None)
                        self._sync_health_audit_state(self._contexts[acc_id])
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    consecutive_errors += 1
                    backoff_sec = min(
                        max_backoff_sec,
                        base_backoff_sec * (2 ** (consecutive_errors - 1)),
                    )
                    ctx = self._contexts[acc_id]
                    self._account_errors[acc_id] = {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "consecutive_errors": consecutive_errors,
                        "last_error_ts_ms": ts,
                    }
                    logger.exception(
                        "账号 %s 守护循环未捕获异常（已隔离，第 %d 次，%.2fs 后退避重试）: %s",
                        acc_id,
                        consecutive_errors,
                        backoff_sec,
                        exc,
                    )
                    if self.health_server is not None and hasattr(
                        self.health_server, "set_account_status"
                    ):
                        try:
                            self.health_server.set_account_status(
                                acc_id,
                                "error",
                                exchange=ctx.exchange,
                                detail=f"{type(exc).__name__}: {exc}",
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    await _notify_account_loop_error(
                        acc_id, exc, consecutive_errors, backoff_sec
                    )
                    if max_iterations is not None and iters >= max_iterations:
                        break
                    try:
                        await asyncio.wait_for(eff_stop.wait(), timeout=backoff_sec)
                        break
                    except asyncio.TimeoutError:
                        continue
                if max_iterations is not None and iters >= max_iterations:
                    break
                try:
                    await asyncio.wait_for(eff_stop.wait(), timeout=poll_interval_sec)
                    break
                except asyncio.TimeoutError:
                    continue

        async def _maintenance_loop() -> None:
            if wal_checkpoint_interval_sec <= 0 or max_iterations is not None:
                return
            while not eff_stop.is_set():
                try:
                    await asyncio.wait_for(eff_stop.wait(), timeout=wal_checkpoint_interval_sec)
                    break
                except asyncio.TimeoutError:
                    maint_ts = now_ms_fn() if now_ms_fn is not None else int(time.time() * 1000)
                    await self._run_maintenance_cycle(maint_ts)

        briefing_scheduler: Optional[DailyBriefingScheduler] = None
        if self._enable_daily_briefing:
            if self._daily_briefing_scheduler is not None:
                briefing_scheduler = self._daily_briefing_scheduler
            else:
                dry_flags = [self._ctx_is_dry_run(c) for c in self._contexts.values()]
                if all(dry_flags):
                    briefing_dry_mode = "sandbox"
                elif not any(dry_flags):
                    briefing_dry_mode = "live"
                else:
                    briefing_dry_mode = "all"
                briefing_scheduler = DailyBriefingScheduler(
                    dry_run_mode=briefing_dry_mode,
                    config_path=self._daily_briefing_config_path,
                    state_db=getattr(self.store, "db_path", None),
                    telemetry_db=getattr(self.telemetry_store, "db_path", None),
                    audit_db=getattr(self.audit_journal, "sqlite_path", None),
                )
            briefing_scheduler.start()

        tasks = [asyncio.create_task(_account_loop(acc_id)) for acc_id in self.list_account_ids()]
        wal_task = asyncio.create_task(_maintenance_loop())
        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            if briefing_scheduler is not None:
                await briefing_scheduler.stop()
            for t in tasks:
                if not t.done():
                    t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            wal_task.cancel()
            await asyncio.gather(wal_task, return_exceptions=True)
            for ctx in self._contexts.values():
                if ctx.private_ws is not None:
                    await ctx.private_ws.stop()
            if self.public_ws_pool is not None:
                await self.public_ws_pool.stop()

        return {acc_id: list(buf) for acc_id, buf in results.items()}


def acc_id_safe(account_id: str) -> str:
    return str(account_id or "default")
