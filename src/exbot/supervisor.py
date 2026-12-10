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
import logging
from datetime import datetime, timedelta, timezone
import time
from collections import deque
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import yaml

from exexec.models import MarketPrecision

from .account_context import AccountContext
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
        self.portfolio_risk_guard: Optional[PortfolioRiskGuard] = portfolio_risk_guard
        self.public_ws_pool: Optional[PublicMarketWsPool] = public_ws_pool
        self.regime_bridge: Optional[Any] = regime_bridge
        self.virtual_ledger: Optional[Any] = virtual_ledger
        self.leverage_controller: Optional[Any] = leverage_controller
        self.notify_fn: Optional[Callable[..., Any]] = notify_fn
        self.audit_monitors: Dict[str, Any] = dict(audit_monitors or {})
        self.audit_journal: Optional[Any] = audit_journal
        self.health_server: Optional[Any] = health_server
        self._last_audit_daily_date: Dict[str, str] = {}
        self._last_allocator_daily_date: Dict[str, str] = {}
        self._last_margin_sample_ts_ms: Dict[str, int] = {}
        self._margin_sample_interval_ms: int = 30_000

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

    def pause_account(self, account_id: str, *, reason: str = "manual") -> Dict[str, Any]:
        """仅暂停指定账号（支持 ``account_id="all"`` 暂停全部账号）。"""
        target_ids = (
            self.list_account_ids()
            if str(account_id).strip().lower() == "all"
            else [self.get_context(account_id).account_id]
        )
        for acc_id in target_ids:
            self._contexts[acc_id].pause(reason=reason)
        return {"action": "pause", "account_ids": target_ids, "paused": True, "reason": reason}

    def pause(self, account_id: str, *, reason: str = "manual") -> Dict[str, Any]:
        return self.pause_account(account_id, reason=reason)

    def resume_account(
        self,
        account_id: str,
        *,
        reason: str = "manual",
        clear_audit_draining: bool = False,
    ) -> Dict[str, Any]:
        """仅恢复指定账号（支持 ``account_id="all"``）。默认不静默解除 L2 自审保护。"""
        target_ids = (
            self.list_account_ids()
            if str(account_id).strip().lower() == "all"
            else [self.get_context(account_id).account_id]
        )
        still_audit_draining: Dict[str, bool] = {}
        audit_draining_reasons: Dict[str, Optional[str]] = {}
        for acc_id in target_ids:
            ctx = self._contexts[acc_id]
            ctx.resume(reason=reason, clear_audit_draining=clear_audit_draining)
            still_audit_draining[acc_id] = bool(ctx.audit_draining)
            audit_draining_reasons[acc_id] = ctx.audit_draining_reason
            self._sync_health_audit_state(ctx)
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
            async with ctx.op_lock:  # type: ignore[union-attr]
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

    async def _apply_audit_result(self, ctx: AccountContext, result: Optional[Any]) -> None:
        if result is None:
            return
        for ev in getattr(result, "emitted_events", ()) or ():
            await self._notify_audit_event(ctx, ev)
        if getattr(result, "should_enter_draining", False) and not ctx.audit_draining:
            ctx.enter_audit_draining(
                reason=str(getattr(result, "draining_reason", None) or "audit_l2_protect")
            )
        self._sync_health_audit_state(ctx)

    async def _sample_account_margin_audit(self, ctx: AccountContext, mon: Any, ts_ms: int) -> None:
        """Blocker-1 + Major-3: 采样全仓保证金覆盖率与所有活跃腿最小强平距离。"""
        from .audit_monitor import safe_audit_invoke

        fetch_margin_fn = getattr(ctx.runner.backend, "fetch_margin_info", None)
        if not callable(fetch_margin_fn):
            return

        active_cnt = ctx.runner.store.active_count(
            dry_run=ctx.sandbox,
            account_id=ctx.account_id,
        )
        if active_cnt <= 0:
            res = await safe_audit_invoke(
                mon,
                "record_margin_snapshot",
                ts_ms=ts_ms,
                margin_ratio_pct=None,
                min_liq_distance_pct=None,
                has_open_position=False,
            )
            await self._apply_audit_result(ctx, res)
            return

        last_ts = self._last_margin_sample_ts_ms.get(ctx.account_id, 0)
        if last_ts > 0 and (ts_ms - last_ts) < self._margin_sample_interval_ms:
            return
        self._last_margin_sample_ts_ms[ctx.account_id] = ts_ms

        symbol = ctx.symbols[0] if ctx.symbols else "SOXL/USDT:USDT"
        margin_ratio_pct: Optional[float] = None
        try:
            minfo = await fetch_margin_fn(symbol)
            raw_mr = getattr(minfo, "margin_ratio", None)
            if raw_mr is not None:
                val = float(raw_mr)
                if val > 0.0:
                    margin_ratio_pct = val
        except Exception as exc:  # noqa: BLE001
            logger.debug("账号 %s fetch_margin_info 异常: %s", ctx.account_id, exc)
            margin_ratio_pct = None

        min_liq_dist_pct: Optional[float] = None
        fetch_pos_fn = getattr(ctx.runner.backend, "fetch_positions", None)
        if callable(fetch_pos_fn):
            try:
                positions = await fetch_pos_fn()
                dists: List[float] = []
                for pos in positions or ():
                    try:
                        contracts = float(getattr(pos, "contracts", 0) or 0)
                        if abs(contracts) <= 0.0:
                            continue
                        mark = float(getattr(pos, "mark_price", 0) or 0)
                        liq_raw = getattr(pos, "liquidation_price", None)
                        if liq_raw is None or mark <= 0.0:
                            continue
                        liq = float(liq_raw)
                        if liq <= 0.0:
                            continue
                        dists.append(abs(mark - liq) / mark * 100.0)
                    except (TypeError, ValueError):
                        continue
                if dists:
                    min_liq_dist_pct = min(dists)
            except Exception as exc:  # noqa: BLE001
                logger.debug("账号 %s fetch_positions 强平距离采样异常: %s", ctx.account_id, exc)

        res = await safe_audit_invoke(
            mon,
            "record_margin_snapshot",
            ts_ms=ts_ms,
            margin_ratio_pct=margin_ratio_pct,
            min_liq_distance_pct=min_liq_dist_pct,
            has_open_position=True,
        )
        await self._apply_audit_result(ctx, res)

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
        fetch_bal_fn = getattr(ctx.runner.backend, "fetch_balance", None)
        if callable(fetch_bal_fn):
            try:
                bal = await fetch_bal_fn("USDT")
                tot = getattr(bal, "total", None)
                if tot is not None and float(tot) > 0.0:
                    equity_val = float(tot)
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

        active_cnt = ctx.runner.store.active_count(dry_run=ctx.sandbox, account_id=ctx.account_id)
        daily_pnl = ctx.runner.daily_realized_pnl(
            now_ms=ts_ms, dry_run=ctx.sandbox, account_id=ctx.account_id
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
        self._last_audit_daily_date[ctx.account_id] = utc_date
        await self._apply_audit_result(ctx, res)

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

            realized_by_sym: Dict[str, float] = {}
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
                            realized_by_sym[sym_k] = realized_by_sym.get(sym_k, 0.0) + float(pnl_raw)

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
        top_errors: List[str] = []
        for acc_id in target_ids:
            ctx = self._contexts[acc_id]
            async with ctx.op_lock:  # type: ignore[union-attr]
                ctx.pause(reason=reason)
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
                total_canceled += acc_canceled
                total_exited += acc_exited
                results[acc_id] = {
                    "paused": True,
                    "canceled": acc_canceled,
                    "exited": acc_exited,
                    "handled_intents": closed_ids,
                    "errors": errors,
                }
        return {
            "action": "panic",
            "account_ids": target_ids,
            "canceled": total_canceled,
            "exited": total_exited,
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

        async with ctx.op_lock:  # type: ignore[union-attr]
            if ctx.paused or ctx.runner.paused:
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

            try:
                summary = await ctx.runner.reconcile_all(
                    precision_by_symbol=eff_precision,
                    default_precision=default_precision,
                    symbols=ctx.symbols or None,
                    ts_ms=ts,
                )
                ctx.api_error_breaker.record_ok()
                if ctx.runner.paused and not ctx.paused:
                    ctx.pause(reason="virtual_ledger_drift")
            except Exception as exc:  # noqa: BLE001
                tripped = ctx.api_error_breaker.record_error("reconcile_all", str(exc))
                if tripped:
                    ctx.pause(reason=f"api_error_breaker:{exc}")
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
                            if ctx.api_error_breaker.record_error("chase_entering", first_err):
                                ctx.pause(reason=f"api_error_breaker:{first_err}")
                            summary = replace(
                                summary,
                                errors=summary.errors + tuple(chase_errors),
                            )
                    except Exception as exc:  # noqa: BLE001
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
                        if ctx.api_error_breaker.record_error("trailing_stop", first_err):
                            ctx.pause(reason=f"api_error_breaker:{first_err}")
                        summary = replace(
                            summary,
                            errors=summary.errors + tuple(trail_errors),
                        )
                except Exception as exc:  # noqa: BLE001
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

            await self._refresh_account_portfolio_allocator(ctx, ts)
            mon = self.audit_monitors.get(ctx.account_id) or ctx.audit_monitor
            if mon is not None:
                await self._sample_account_margin_audit(ctx, mon, ts)
                await self._sample_account_daily_audit(ctx, mon, ts)
                if getattr(mon, "draining_active", False) and not ctx.audit_draining:
                    ctx.enter_audit_draining(reason=str(getattr(mon, "draining_reason", "audit_l2_protect")))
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

            for scanner in self._scanners_by_account.get(ctx.account_id, ()):
                if mon is not None and getattr(mon, "draining_active", False) and not ctx.audit_draining:
                    ctx.enter_audit_draining(
                        reason=str(getattr(mon, "draining_reason", None) or "audit_l2_protect")
                    )
                    self._sync_health_audit_state(ctx)
                if not scanner.enabled or ctx.paused or ctx.runner.paused or ctx.audit_draining:
                    continue
                # P0-1: Scoped draining check per (symbol, strategy_id) — never block healthy sibling symbols
                if mon is not None and callable(getattr(mon, "is_entry_blocked", None)):
                    is_blk, blk_reason = mon.is_entry_blocked(
                        symbol=scanner.config.symbol,
                        strategy_id=scanner.config.strategy_id,
                    )
                    if is_blk:
                        logger.info(
                            "账号 %s 标的 %s 策略 %s 处于局部 DRAINING 隔离，跳过新开仓: %s",
                            ctx.account_id,
                            scanner.config.symbol,
                            scanner.config.strategy_id,
                            blk_reason,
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
                # Re-sync shared peak equity after scan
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
                        ctx.enter_audit_draining(
                            reason=str(getattr(mon, "draining_reason", None) or "audit_l2_protect")
                        )
                    self._sync_health_audit_state(ctx)
                    break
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

        async def _account_loop(acc_id: str) -> None:
            iters = 0
            while not eff_stop.is_set():
                iters += 1
                ts = now_ms_fn() if now_ms_fn is not None else int(time.time() * 1000)
                summary = await self.step_account(
                    acc_id,
                    now_ms=ts,
                    precision_by_symbol=precision_by_symbol,
                    default_precision=default_precision,
                )
                results[acc_id].append(summary)
                if max_iterations is not None and iters >= max_iterations:
                    break
                try:
                    await asyncio.wait_for(eff_stop.wait(), timeout=poll_interval_sec)
                    break
                except asyncio.TimeoutError:
                    continue

        async def _wal_loop() -> None:
            if wal_checkpoint_interval_sec <= 0 or max_iterations is not None:
                return
            while not eff_stop.is_set():
                try:
                    await asyncio.wait_for(eff_stop.wait(), timeout=wal_checkpoint_interval_sec)
                    break
                except asyncio.TimeoutError:
                    try:
                        self.store.wal_checkpoint("TRUNCATE")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("定期 WAL checkpoint 失败: %s", exc)
                    if self.audit_journal is not None and callable(
                        getattr(self.audit_journal, "wal_checkpoint", None)
                    ):
                        try:
                            await asyncio.to_thread(self.audit_journal.wal_checkpoint, "PASSIVE")
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("自审数据库 WAL checkpoint 失败: %s", exc)

        tasks = [asyncio.create_task(_account_loop(acc_id)) for acc_id in self.list_account_ids()]
        wal_task = asyncio.create_task(_wal_loop())
        try:
            await asyncio.gather(*tasks)
        finally:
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
