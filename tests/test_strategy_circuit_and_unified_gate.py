# -*- coding: utf-8 -*-
"""Wave 1B Module 2 验收测试：持久化策略熔断、退出冷却与三点一致 L0/L1/L2 统一门控。"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import pytest

from exbot.account_context import AccountContext
from exbot.audit_monitor import (
    SelfAuditMonitor,
    normalize_audit_scope,
)
from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
from exbot.risk import AccountRiskPolicy, PortfolioRiskGuard, PortfolioRiskPolicy
from exbot.runner import (
    _COOLDOWN_EXEMPT_ROLES,
    DryRunBackend,
    ExecutionRunner,
    RunnerConfig,
)
from exbot.store import IntentRecord, IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.supervisor import MultiAccountSupervisor
from exexec.exchanges.base import GridOrderRejected
from exexec.models import MarginMode, MarketPrecision, OrderResult, OrderStatus, Side


def _prec() -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.1"),
        amount_step=Decimal("0.001"),
        min_amount=Decimal("0.001"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )


def _policy() -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("5000"),
        max_open_positions=10,
        max_leverage=Decimal("3.0"),
        allow_live=False,
    )


def _make_intent(
    intent_id: str,
    *,
    symbol: str = "BTC/USDT:USDT",
    strategy_id: str = "RBOT",
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("50000"),
    stop_loss: Decimal = Decimal("49000"),
    account_id: str = "acc_joint",
    dry_run: bool = True,
) -> TradeIntent:
    if direction == TradeDirection.SHORT and stop_loss <= entry_price:
        stop_loss = entry_price + Decimal("1000")
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol=symbol,
        market_type=MarginMode.CROSS,
        direction=direction,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=entry_price,
        stop_loss=stop_loss,
        risk_budget_quote=Decimal("100"),
        max_notional_quote=Decimal("2000"),
        leverage=Decimal("2.0"),
        dry_run=dry_run,
        account_id=account_id,
        strategy_id=strategy_id,
    )


class _SelectiveRejectBackend(DryRunBackend):
    """按策略或标志注入 GridOrderRejected（含 Post-Only 拒单与普通业务拒单）。"""

    def __init__(self, *, reject_cids_containing: str = "", reject_entries: bool = False, post_only: bool = False) -> None:
        super().__init__(fill_entries_immediately=True)
        self.reject_cids_containing = reject_cids_containing
        self.reject_entries = reject_entries
        self.post_only = post_only
        self.place_calls: int = 0

    async def place_order(self, order: Any) -> OrderResult:
        self.place_calls += 1
        cid = str(getattr(order, "client_id", "") or "")
        if (self.reject_entries and getattr(order, "role", "") == "entry") or (
            self.reject_cids_containing and self.reject_cids_containing in cid
        ):
            if self.post_only:
                raise GridOrderRejected(
                    "binance",
                    "place_order",
                    "Order would immediately match and take (Post Only)",
                    payload={"code": -5022, "reason": "post_only"},
                )
            raise GridOrderRejected(
                "binance",
                "place_order",
                "Order rejected: -4061 position side mismatch",
                payload={"code": -4061},
            )
        return await super().place_order(order)


@pytest.mark.asyncio
async def test_single_strategy_5_rejects_pauses_only_that_strategy_and_keeps_5_siblings_running(
    tmp_path: Path,
) -> None:
    """场景 1：单策略连续 5 次 GridOrderRejected 后仅该策略熔断，同账户其余 5 策略正常下单；Post-Only 不计入，门控拦截不自激递归。"""
    db_path = tmp_path / "circuit.sqlite"
    store = IntentStore(db_path)
    try:
        monitor = SelfAuditMonitor(account_id="acc_joint")
        backend = _SelectiveRejectBackend(reject_entries=True)
        runner = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=backend,
            config=RunnerConfig(
                confirm_live=False,
                shadow_mode=True,
                strategy_reject_circuit_threshold=5,
            ),
            account_id="acc_joint",
            hedge_mode=True,
            allow_virtual_subledger_concurrency=True,
            audit_monitor=monitor,
        )

        # Post-Only 拒单不计入策略熔断
        po_exc = GridOrderRejected("binance", "place_order", "Post Only order would immediately match", payload={"code": -5022, "reason": "post_only"})
        assert runner._record_strategy_rejection("BTC/USDT:USDT", "RBOT", "ENTRY", exc=po_exc) is None
        assert store.get_strategy_circuit("acc_joint", "BTC/USDT:USDT", "RBOT", "ENTRY") is None

        # 连续 5 次真实业务拒单 -> 第 5 次触发 paused=1
        for idx in range(5):
            with pytest.raises(GridOrderRejected):
                await runner.submit_intent(
                    _make_intent(f"rbot-rej-{idx}", symbol="BTC/USDT:USDT", strategy_id="RBOT"),
                    precision=_prec(),
                    reference_price=Decimal("50000"),
                    equity_quote=Decimal("10000"),
                    ts_ms=1_700_000_000_000 + idx * 1000,
                )

        snap = store.get_strategy_circuit("acc_joint", "BTC/USDT:USDT", "RBOT", "ENTRY")
        assert snap is not None
        assert snap.consecutive_rejects == 5
        assert snap.paused is True
        assert runner.paused is False

        # SelfAuditMonitor 可观测快照同步刷新
        mon_snap = monitor.status_snapshot()
        expected_scope = normalize_audit_scope("RBOT", "BTC/USDT:USDT")
        assert expected_scope in mon_snap["persisted_circuit_scopes"]

        # 第 6 次再提交被统一门控拦截返回 REJECTED，且绝不反过来递增 consecutive_rejects（防自激递归）
        blocked_rec = await runner.submit_intent(
            _make_intent("rbot-after-pause", symbol="BTC/USDT:USDT", strategy_id="RBOT"),
            precision=_prec(),
            reference_price=Decimal("50000"),
            equity_quote=Decimal("10000"),
            ts_ms=1_700_000_010_000,
        )
        assert blocked_rec.status == IntentStatus.REJECTED
        assert "strategy_circuit_paused" in str(blocked_rec.reject_reason or "")
        snap_after = store.get_strategy_circuit("acc_joint", "BTC/USDT:USDT", "RBOT", "ENTRY")
        assert snap_after is not None and snap_after.consecutive_rejects == 5

        # 关闭拒单开关后，同账户其余 5 策略（BTC 2个 + ETH 3个）全部正常下单
        backend.reject_entries = False
        siblings = [
            ("BTC/USDT:USDT", "BBSS"),
            ("BTC/USDT:USDT", "DMRR"),
            ("ETH/USDT:USDT", "RBOT"),
            ("ETH/USDT:USDT", "BBSS"),
            ("ETH/USDT:USDT", "DMRR"),
        ]
        for s_idx, (sym, sid) in enumerate(siblings):
            ref_px = Decimal("50000") if sym.startswith("BTC") else Decimal("3000")
            sl_px = Decimal("49000") if sym.startswith("BTC") else Decimal("2900")
            rec = await runner.submit_intent(
                _make_intent(
                    f"sib-{s_idx}",
                    symbol=sym,
                    strategy_id=sid,
                    entry_price=ref_px,
                    stop_loss=sl_px,
                ),
                precision=_prec(),
                reference_price=ref_px,
                equity_quote=Decimal("10000"),
                ts_ms=1_700_000_020_000 + s_idx * 1000,
            )
            assert rec.status == IntentStatus.ACTIVE, f"Sibling {sym}/{sid} should not be blocked"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_circuit_and_cooldown_survive_store_and_runner_restart(tmp_path: Path) -> None:
    """场景 2：重建 IntentStore 与 ExecutionRunner 后，持久化策略熔断与退出冷却态完整保留；人工恢复同步刷新。"""
    db_path = tmp_path / "restart.sqlite"
    store1 = IntentStore(db_path)
    try:
        for i in range(5):
            store1.record_strategy_rejection(
                "acc_restart",
                "BTC/USDT:USDT",
                "RBOT",
                "ENTRY",
                reject_code="GridOrderRejected",
                reject_detail=f"err-{i}",
                threshold=5,
                now_ts_ms=1_700_000_000_000 + i * 100,
            )
        store1.set_exit_cooldown(
            "acc_restart",
            "ETH/USDT:USDT",
            "BBSS",
            "long",
            failed_qty=Decimal("1.500"),
            cooldown_ms=60_000,
            error="rejected",
            now_ts_ms=1_700_000_001_000,
        )
    finally:
        store1.close()

    # 模拟进程重启：全新 IntentStore + SelfAuditMonitor + ExecutionRunner
    store2 = IntentStore(db_path)
    try:
        monitor2 = SelfAuditMonitor(account_id="acc_restart")
        runner2 = ExecutionRunner(
            policy=_policy(),
            store=store2,
            backend=DryRunBackend(),
            account_id="acc_restart",
            audit_monitor=monitor2,
        )
        blocked, reason = runner2.check_entry_gate("BTC/USDT:USDT", "RBOT", target_side="long")
        assert blocked is True
        assert "strategy_circuit_paused" in str(reason)
        assert normalize_audit_scope("RBOT", "BTC/USDT:USDT") in monitor2.persisted_circuit_scopes

        cd_active, rem_ms = store2.is_exit_cooldown_active(
            "acc_restart",
            "ETH/USDT:USDT",
            "BBSS",
            "long",
            requested_qty=Decimal("1.500"),
            now_ts_ms=1_700_000_030_000,
        )
        assert cd_active is True
        assert rem_ms == 31_000

        # 人工恢复后解除熔断并同步刷新 monitor 快照
        updated = runner2.resume_strategy_circuit("BTC/USDT:USDT", "RBOT", now_ms=1_700_000_040_000)
        assert updated == 1
        blocked_after, _ = runner2.check_entry_gate("BTC/USDT:USDT", "RBOT", target_side="long")
        assert blocked_after is False
        assert normalize_audit_scope("RBOT", "BTC/USDT:USDT") not in monitor2.persisted_circuit_scopes
    finally:
        store2.close()


def test_reset_strategy_rejection_only_on_positive_fill_qty(tmp_path: Path) -> None:
    """场景 3：清零铁律——仅 OPEN 受理（filled_qty=0）严禁清零计数，必须 filled_qty > 0 才清零。"""
    store = IntentStore(tmp_path / "fill_reset.sqlite")
    try:
        for i in range(3):
            store.record_strategy_rejection(
                "acc_1",
                "BTC/USDT:USDT",
                "RBOT",
                "ENTRY",
                reject_code="ERR",
                threshold=5,
                now_ts_ms=1_000 + i,
            )
        # OPEN / NEW 挂单受理（filled_qty == 0）绝不清零
        store.reset_strategy_rejection_on_fill(
            "acc_1",
            "BTC/USDT:USDT",
            "RBOT",
            "ENTRY",
            filled_qty=Decimal("0"),
            now_ts_ms=2_000,
        )
        snap_zero = store.get_strategy_circuit("acc_1", "BTC/USDT:USDT", "RBOT", "ENTRY")
        assert snap_zero is not None
        assert snap_zero.consecutive_rejects == 3
        assert snap_zero.last_fill_ts_ms == 0

        # 真实成交 filled_qty > 0 才清零并更新 last_fill_ts_ms
        store.reset_strategy_rejection_on_fill(
            "acc_1",
            "BTC/USDT:USDT",
            "RBOT",
            "ENTRY",
            filled_qty=Decimal("0.01"),
            now_ts_ms=3_000,
        )
        snap_filled = store.get_strategy_circuit("acc_1", "BTC/USDT:USDT", "RBOT", "ENTRY")
        assert snap_filled is not None
        assert snap_filled.consecutive_rejects == 0
        assert snap_filled.last_fill_ts_ms == 3_000
    finally:
        store.close()


@pytest.mark.asyncio
async def test_unified_gate_enforced_in_single_account_watch_scanner_and_supervisor_without_blocking_open_pos(
    tmp_path: Path,
) -> None:
    """场景 4：单账号 exbot watch（无 supervisor）下 strategy_scanner 与 runner.submit_intent 均受统一门控拦截；已有持仓绝不被阻断退出。"""
    store = IntentStore(tmp_path / "unified_gate.sqlite")
    try:
        for i in range(5):
            store.record_strategy_rejection(
                "acc_watch",
                "BTC/USDT:USDT",
                "RBOT",
                "ENTRY",
                threshold=5,
                now_ts_ms=1_700_000_000_000 + i,
            )
        runner = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=DryRunBackend(),
            account_id="acc_watch",
        )

        # 1) 无持仓时 strategy_scanner 直接被统一门控短路为 audit_blocked（不依赖 supervisor）
        ohlcv_called = {"n": 0}

        def _ohlcv(sym: str, tf: str, lim: int) -> List[Any]:
            ohlcv_called["n"] += 1
            return []

        scanner = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="Regime_Breakout_OI_Trend",
                strategy_id="RBOT",
                account_id="acc_watch",
                symbol="BTC/USDT:USDT",
                live=False,
            ),
            ohlcv_fn=_ohlcv,
        )
        res_flat = await scanner.scan_and_submit(runner, now_ms=1_700_000_100_000)
        assert res_flat.status == "audit_blocked"
        assert "strategy_circuit_paused" in str(res_flat.detail or "")
        assert ohlcv_called["n"] == 0

        # 2) 有持仓时 strategy_scanner 绝不返回 audit_blocked（继续进入退出/止损维护路径）
        open_intent = _make_intent("open-rbot-1", symbol="BTC/USDT:USDT", strategy_id="RBOT", account_id="acc_watch")
        store.upsert_intent(
            IntentRecord(
                intent_id=open_intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=open_intent,
                dry_run=True,
                suggested_qty="0.05",
                effective_leverage="2",
                entry_order_id="e-open-1",
                stop_order_id="sl-open-1",
                filled_qty="0.05",
                avg_entry_price="50000",
                account_id="acc_watch",
                strategy_id="RBOT",
            )
        )
        res_open = await scanner.scan_and_submit(runner, now_ms=1_700_000_100_000)
        assert res_open.status != "audit_blocked"
        assert ohlcv_called["n"] >= 1

        # 3) 多账号 supervisor 委托 runner.check_entry_gate：无持仓短路，有持仓放行交由 scanner 维护
        ctx = AccountContext(
            account_id="acc_watch",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            symbols=["BTC/USDT:USDT"],
            price_fn=lambda _sym: Decimal("50000"),
            precision_by_symbol={"BTC/USDT:USDT": _prec()},
        )
        sup = MultiAccountSupervisor(
            contexts={"acc_watch": ctx},
            store=store,
            portfolio_risk_guard=PortfolioRiskGuard(PortfolioRiskPolicy()),
            scanners=[scanner],
        )
        prev_calls = ohlcv_called["n"]
        await sup.step_account("acc_watch", now_ms=1_700_000_200_000)
        # 因为有持仓，supervisor 未前置短路，scanner 正常执行
        assert ohlcv_called["n"] > prev_calls
    finally:
        store.close()


@pytest.mark.asyncio
async def test_protective_roles_exempt_from_all_gates_and_exit_cooldown_releases_on_qty_change(
    tmp_path: Path,
) -> None:
    """场景 5 & 6：全部 _COOLDOWN_EXEMPT_ROLES 在 L0/L1/L2 阻断与 60s 冷却期间 100% 放行；常规退出数量变化立即解除冷却。"""
    store = IntentStore(tmp_path / "exempt_cd.sqlite")
    try:
        monitor = SelfAuditMonitor(account_id="acc_ex")
        monitor._draining_active = True
        monitor._draining_reason = "audit_l0_test"

        class _RejectForceExitBackend(DryRunBackend):
            def __init__(self) -> None:
                super().__init__(fill_entries_immediately=True)
                self.reject_force_exit = True
                self.force_exit_calls = 0
                self.emergency_close_calls = 0

            async def place_order(self, order: Any) -> OrderResult:
                if getattr(order, "role", "") == "force_exit":
                    self.force_exit_calls += 1
                    if self.reject_force_exit:
                        raise GridOrderRejected("binance", "place_order", "reduceOnly rejected", payload={"code": -2022})
                return await super().place_order(order)

            async def close_position_market(
                self,
                symbol: str,
                side: Side,
                qty: Decimal,
                *,
                client_id: Optional[str] = None,
                position_side: Optional[str] = None,
            ) -> OrderResult:
                self.emergency_close_calls += 1
                return OrderResult(
                    id=f"em-{self.emergency_close_calls}",
                    client_id=client_id,
                    status=OrderStatus.CLOSED,
                    side=side,
                    price=Decimal("50000"),
                    amount=qty,
                    filled=qty,
                    remaining=ZERO_DEC,
                    avg_price=Decimal("50000"),
                )

        ZERO_DEC = Decimal("0")
        backend = _RejectForceExitBackend()
        runner = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=backend,
            config=RunnerConfig(
                confirm_live=False,
                shadow_mode=True,
                exit_cooldown_ms=60_000,
                cancel_sl_before_emergency_close=False,
            ),
            account_id="acc_ex",
            audit_monitor=monitor,
        )
        # 同时施加 L0 pause + L1 shortfall + L2 strategy circuit
        runner.pause(reason="test_l0")
        runner._shortfall_blocked_legs.add(("BTC/USDT:USDT", "long"))
        for i in range(5):
            runner._record_strategy_rejection("BTC/USDT:USDT", "RBOT", "ENTRY", reject_code="ERR", now_ms=100 + i)

        # 全部 _COOLDOWN_EXEMPT_ROLES 100% 放行
        for role in _COOLDOWN_EXEMPT_ROLES:
            blk, reason = runner.check_entry_gate(
                "BTC/USDT:USDT",
                "RBOT",
                target_side="long",
                fill_role=role,
            )
            assert blk is False and reason is None, f"Protective role {role} must be exempt"

        # 创建活跃持仓意图，测试常规 force_exit 拒单写冷却 + 同量阻断 + 变数量立即解除 + emergency=True 100% 豁免
        intent = _make_intent("ex-cd-1", symbol="BTC/USDT:USDT", strategy_id="RBOT", account_id="acc_ex")
        store.upsert_intent(
            IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=True,
                suggested_qty="0.100",
                effective_leverage="2",
                entry_order_id="e-cd-1",
                stop_order_id="sl-cd-1",
                filled_qty="0.100",
                avg_entry_price="50000",
                account_id="acc_ex",
                strategy_id="RBOT",
            )
        )
        backend.orders["e-cd-1"] = OrderResult(
            id="e-cd-1", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
            price=Decimal("50000"), amount=Decimal("0.100"), filled=Decimal("0.100"),
            remaining=Decimal("0"), avg_price=Decimal("50000"),
        )
        backend.orders["sl-cd-1"] = OrderResult(
            id="sl-cd-1", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
            price=Decimal("49000"), amount=Decimal("0.100"), filled=Decimal("0"),
            remaining=Decimal("0.100"),
        )

        # 第 1 次常规退出被拒 -> 写入 exit_cooldowns (failed_qty=0.100)
        with pytest.raises(GridOrderRejected):
            await runner.force_exit_intent(
                intent.intent_id,
                reason="tp_signal",
                precision=_prec(),
                reference_price=Decimal("50500"),
                ts_ms=1_700_000_000_000,
                emergency=False,
            )
        assert backend.force_exit_calls == 1

        # 10 秒后相同数量常规退出被冷却拦截（不发单）
        await runner.force_exit_intent(
            intent.intent_id,
            reason="tp_signal_retry",
            precision=_prec(),
            reference_price=Decimal("50500"),
            ts_ms=1_700_000_010_000,
            emergency=False,
        )
        assert backend.force_exit_calls == 1

        # 常规退出冷却期间：若 requested_qty != failed_qty（例如部分成交后剩余 0.050），冷却立即自动删除解除
        active_diff, rem_diff = store.is_exit_cooldown_active(
            "acc_ex",
            "BTC/USDT:USDT",
            "RBOT",
            "long",
            requested_qty=Decimal("0.050"),
            now_ts_ms=1_700_000_015_000,
        )
        assert active_diff is False
        assert rem_diff == 0

        # 重新写入冷却后，验证 emergency=True（EMERGENCY_CLOSE）100% 豁免冷却并立即平仓
        store.set_exit_cooldown(
            "acc_ex",
            "BTC/USDT:USDT",
            "RBOT",
            "long",
            failed_qty=Decimal("0.100"),
            cooldown_ms=60_000,
            error="rejected",
            now_ts_ms=1_700_000_020_000,
        )
        closed_rec = await runner.force_exit_intent(
            intent.intent_id,
            reason="emergency_risk",
            precision=_prec(),
            reference_price=Decimal("50000"),
            ts_ms=1_700_000_025_000,
            emergency=True,
        )
        assert backend.emergency_close_calls == 1
        assert closed_rec.status == IntentStatus.CLOSED
    finally:
        store.close()
