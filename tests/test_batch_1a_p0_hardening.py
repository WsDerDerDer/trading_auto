# -*- coding: utf-8 -*-
"""Batch 1A P0 生产加固靶向单元测试（P0-01 ~ P0-04）。"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from exbot.account_context import AccountContext
from exbot.asset_profile import build_audit_config_from_mapping
from exbot.audit_monitor import AuditLevel, SelfAuditConfig, SelfAuditMonitor
from exbot.intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.live import AccountProfile, runner_config_from_profile
from exbot.risk import AccountRiskPolicy, RiskCheckContext, RiskGuard
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentRecord, IntentStore
from exbot.strategy_scanner import StrategyScannerConfig, StrategyScanner
from exbot.supervisor import MultiAccountSupervisor
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.models import (
    MarginMode,
    MarketPrecision,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Side,
)


def _prec(step: str = "0.001", tick: str = "0.1") -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal(tick),
        amount_step=Decimal(step),
        min_amount=Decimal(step),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )


def _make_intent(
    *,
    intent_id: str = "int_1a_001",
    symbol: str = "ETH/USDT:USDT",
    direction: TradeDirection = TradeDirection.LONG,
    execution_mode: ExecutionMode = ExecutionMode.BRACKET,
    entry_price: Decimal = Decimal("3000"),
    stop_loss: Decimal = Decimal("2900"),
    take_profits: tuple[TakeProfitTarget, ...] = (),
    dry_run: bool = False,
    account_id: str = "acc_1a",
    strategy_id: str = "ETH_A1_KELT_ASYM",
    position_side: Optional[str] = "long",
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol=symbol,
        market_type=MarginMode.CROSS,
        direction=direction,
        execution_mode=execution_mode,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profits=take_profits,
        risk_budget_quote=Decimal("100"),
        max_notional_quote=Decimal("5000"),
        leverage=Decimal("2"),
        dry_run=dry_run,
        account_id=account_id,
        strategy_id=strategy_id,
        position_side=position_side,
    )


# ---------------------------------------------------------------------------
# P0-01: 四条硬红线 #4 代码与配置全量落位
# ---------------------------------------------------------------------------


def test_p0_01_official_template_redline_values() -> None:
    cfg_path = Path("configs/examples/btc_eth_joint_single_account_v45.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    acct = raw["accounts"]["btc_eth_joint_prod"]
    pol = acct["policy"]
    runner_d = acct["runner"]
    audit_d = acct["audit_profile"]

    # 红线 #1~#3 严禁破坏
    for forbidden in (
        "max_account_gross_leverage",
        "max_symbol_gross_leverage",
        "correlated_group_max_leverage",
    ):
        assert forbidden not in pol
    assert Decimal(str(pol["max_single_risk_pct"])) == Decimal("0.30")
    assert acct["hedge_mode"] is True
    assert acct["allow_virtual_subledger_concurrency"] is True
    assert runner_d["chase_fallback_to_taker"] is False
    assert raw["portfolio_allocator"]["forbid_spot_ohlcv_fallback"] is True

    # 红线 #4 显式落位
    assert str(pol["max_daily_loss_pct"]) == "0.10"
    assert float(audit_d["margin_ratio_warn_pct"]) == 1200.0
    assert float(audit_d["margin_ratio_protect_pct"]) == 1000.0
    assert audit_d["bar_stale_triggers_l2"] is True
    assert int(audit_d["max_signal_bar_lag_sec"]) == 3600
    assert runner_d["allow_external_surplus_positions"] is False
    assert int(runner_d["max_consecutive_tbv_degraded_bars"]) == 3

    # 配置解析贯通验证
    audit_cfg = build_audit_config_from_mapping(audit_d)
    assert audit_cfg.margin_ratio_warn_pct == 1200.0
    assert audit_cfg.margin_ratio_protect_pct == 1000.0
    assert audit_cfg.bar_stale_triggers_l2 is True
    assert audit_cfg.max_signal_bar_lag_sec == 3600

    prof = AccountProfile(
        account_id="btc_eth_joint_prod",
        exchange="binance",
        environment="sandbox",
        runner=runner_d,
        audit_profile=audit_d,
    )
    rcfg = runner_config_from_profile(prof)
    assert rcfg.allow_external_surplus_positions is False
    assert rcfg.max_consecutive_tbv_degraded_bars == 3


def test_p0_01_risk_guard_daily_loss_includes_unrealized_and_fail_closed() -> None:
    pol = AccountRiskPolicy(
        max_single_risk_quote=Decimal("5000"),
        max_daily_loss_quote=Decimal("5000"),
        max_daily_loss_pct=Decimal("0.10"),
        max_open_positions=5,
        allow_live=True,
    )
    guard = RiskGuard(pol)
    intent = _make_intent(dry_run=False)
    ctx = RiskCheckContext(
        daily_realized_pnl=Decimal("-400"),  # -4%
        open_positions_count=1,
        market_precision=_prec(),
        reference_price=Decimal("3000"),
        account_equity_quote=Decimal("10000"),
        allocated_equity_quote=Decimal("5000"),
        hedge_mode=True,
    )

    # 1) 实盘有持仓但缺失浮亏快照 -> Fail-Closed 拦截
    res_missing = guard.validate(intent, ctx, daily_unrealized_pnl=None, has_open_positions=True)
    assert res_missing.approved is False
    assert any("Fail-Closed" in r and "daily_unrealized_pnl" in r for r in res_missing.reasons)

    # 2) 已实现 -400 + 未实现 -650 = -1050 <= -1000 (-10%) -> 触发日内亏损熔断
    res_breach = guard.validate(
        intent, ctx, daily_unrealized_pnl=Decimal("-650"), has_open_positions=True
    )
    assert res_breach.approved is False
    assert any("触发日内亏损熔断" in r for r in res_breach.reasons)

    # 3) 已实现 -400 + 未实现 -200 = -600 > -1000 -> 放行
    res_ok = guard.validate(
        intent, ctx, daily_unrealized_pnl=Decimal("-200"), has_open_positions=True
    )
    assert res_ok.approved is True


@pytest.mark.asyncio
async def test_p0_01_intraday_equity_drawdown_triggers_l2(tmp_path: Path) -> None:
    mon = SelfAuditMonitor(
        "acc_dd",
        config=SelfAuditConfig(dd_warn_pct=18.0, dd_protect_pct=30.0),
    )
    # 采样高点 10000
    r1 = mon.record_intraday_equity_snapshot(ts_ms=1_700_000_000_000, equity=10000.0)
    assert r1.should_enter_draining is False
    assert mon.draining_active is False

    # 日内回撤 31% -> 立刻 L2 保护，不等待 UTC 00:00
    r2 = mon.record_intraday_equity_snapshot(ts_ms=1_700_000_060_000, equity=6900.0)
    assert r2.should_enter_draining is True
    assert mon.draining_active is True
    assert any(ev.rule_id == "STRAT_DD_HARD_PROTECT" for ev in r2.emitted_events)


@pytest.mark.asyncio
async def test_p0_01_signal_bar_sla_warn_and_hard_pause(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "sla.sqlite")
    try:
        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=False,
        )
        backend = DryRunBackend()
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=backend,
            config=RunnerConfig(confirm_live=False, shadow_mode=True),
            account_id="acc_sla",
            hedge_mode=True,
        )
        base_close_ms = 1_700_000_000_000

        # 1) 延迟 1200s (>900s, <3600s) -> 写 signal_bar_sla_warn 告警但仍可提交
        rec_warn = await runner.submit_intent(
            _make_intent(intent_id="sla_warn_1", dry_run=True, account_id="acc_sla"),
            precision=_prec(),
            reference_price=Decimal("3000"),
            ts_ms=base_close_ms + 1_200_000,
            signal_bar_close_ts_ms=base_close_ms,
        )
        assert rec_warn.status != IntentStatus.REJECTED
        assert rec_warn.signal_bar_close_ts_ms == base_close_ms
        assert runner.paused is False
        evs_warn = store.list_events("sla_warn_1")
        assert any(e["event_type"] == "signal_bar_sla_warn" for e in evs_warn)

        # 2) 延迟 3600s (>=3600s) -> 直接拒单并 runner.pause("signal_bar_sla_breach_1h")
        rec_breach = await runner.submit_intent(
            _make_intent(intent_id="sla_breach_1", dry_run=True, account_id="acc_sla"),
            precision=_prec(),
            reference_price=Decimal("3000"),
            ts_ms=base_close_ms + 3_600_000,
            signal_bar_close_ts_ms=base_close_ms,
        )
        assert rec_breach.status == IntentStatus.REJECTED
        assert rec_breach.reject_reason == "signal_bar_sla_breach_1h"
        assert runner.paused is True
        assert runner.pause_reason == "signal_bar_sla_breach_1h"

        # 3) AuditMonitor 校验 max_signal_bar_lag_sec=3600 + bar_stale_triggers_l2=True
        mon = SelfAuditMonitor(
            "acc_sla",
            config=SelfAuditConfig(bar_stale_triggers_l2=True, max_signal_bar_lag_sec=3600.0),
        )
        bar_open_ms = base_close_ms - 14_400_000
        res = mon.record_scanner_heartbeat(
            ts_ms=base_close_ms + 3_600_000,
            strategy_id="ETH_A1_KELT_ASYM",
            bar_ts_ms=bar_open_ms,
            bar_interval_sec=14400.0,
            is_strategy_active=True,
            signal_generated=False,
            feed_ok=True,
            )
        assert res.should_enter_draining is True
        assert any(ev.rule_id == "INTEGRITY_DATA_FEED_STALE_PROTECT" for ev in res.emitted_events)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p0_01_consecutive_tbv_degraded_gt_3_pauses_runner(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "tbv.sqlite")
    try:
        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=False,
        )
        bar_ms = 14_400_000
        base_ts = 1_700_000_000_000 - (1_700_000_000_000 % bar_ms)
        ohlcv_rows: List[List[Any]] = [
            [base_ts + i * bar_ms, 3000.0, 3050.0, 2950.0, 3010.0, 100.0]
            for i in range(60)
        ]

        class _NoTbvBackend(DryRunBackend):
            async def fetch_ohlcv(self, symbol: str, timeframe: str = "4h", limit: int = 100) -> List[List[Any]]:
                return list(ohlcv_rows[-limit:])

        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=_NoTbvBackend(),
            config=RunnerConfig(
                confirm_live=False,
                shadow_mode=True,
                max_consecutive_tbv_degraded_bars=3,
            ),
            account_id="acc_tbv",
            hedge_mode=True,
        )
        scanner = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="ETH_Orderflow_Funding_Crowding",
                symbol="ETH/USDT:USDT",
                account_id="acc_tbv",
                strategy_id="TRACK_D_ETH_OFI_FUND",
                scan_interval_sec=1.0,
                live=False,
            )
        )
        assert scanner._fail_closed_no_tbv is True

        # 连续 4 根 4h bar 缺失 TBV：前 3 根降级跳过但不暂停；第 4 根触发 runner.pause(reason="consecutive_tbv_degraded_gt_3")
        for step in range(1, 5):
            next_ts = int(ohlcv_rows[-1][0]) + bar_ms
            ohlcv_rows.append([next_ts, 3000.0, 3050.0, 2950.0, 3010.0, 100.0])
            now_ms = next_ts + bar_ms + 60_000
            await scanner.scan_and_submit(runner, now_ms=now_ms, default_precision=_prec())
            if step <= 3:
                assert runner.paused is False, f"step {step} 不应触发暂停"
            else:
                assert runner.paused is True
                assert runner.pause_reason == "consecutive_tbv_degraded_gt_3"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# P0-02: 部分成交扩容 SL/TP 裸仓封堵与 client_id_prefix 对齐
# ---------------------------------------------------------------------------


def test_p0_02_store_migration_and_sl_covered_qty_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE intents (
            intent_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            dry_run INTEGER NOT NULL,
            intent_json TEXT NOT NULL,
            suggested_qty TEXT NOT NULL,
            effective_leverage TEXT NOT NULL,
            entry_order_id TEXT,
            stop_order_id TEXT,
            tp_order_ids_json TEXT NOT NULL DEFAULT '[]',
            filled_qty TEXT NOT NULL DEFAULT '0',
            avg_entry_price TEXT,
            realized_pnl TEXT NOT NULL DEFAULT '0',
            reject_reason TEXT,
            created_ts_ms INTEGER NOT NULL,
            updated_ts_ms INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    store = IntentStore(db_path)
    try:
        cols = {
            r["name"]
            for r in store._conn.execute("PRAGMA table_info(intents)").fetchall()
        }
        assert "sl_covered_qty" in cols
        assert "signal_bar_close_ts_ms" in cols

        rec = IntentRecord(
            intent_id="mig_1",
            status=IntentStatus.ACTIVE,
            intent=_make_intent(intent_id="mig_1", dry_run=True),
            dry_run=True,
            suggested_qty="1.000",
            effective_leverage="2",
            sl_covered_qty="0.300",
            signal_bar_close_ts_ms=1_700_000_014_400,
        )
        store.upsert_intent(rec)
        loaded = store.get_intent("mig_1")
        assert loaded is not None
        assert loaded.sl_covered_qty == "0.300"
        assert loaded.signal_bar_close_ts_ms == 1_700_000_014_400
    finally:
        store.close()


class _P002MockBackend:
    """支持模拟部分成交、SL/TP 扩容失败与紧急市价平仓的确定性后端。"""

    def __init__(self) -> None:
        self.orders: Dict[str, OrderResult] = {}
        self.placed_requests: List[OrderRequest] = []
        self.canceled_ids: List[str] = []
        self.emergency_closes: List[Dict[str, Any]] = []
        self.fail_next_sl_place: int = 0
        self.fail_next_tp_place: int = 0
        self.fail_emergency_close: bool = False
        self._seq: int = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq}"

    async def place_order(self, req: OrderRequest) -> OrderResult:
        self.placed_requests.append(req)
        is_sl = bool(req.stop_price is not None or (req.order_type and "stop" in req.order_type.lower()))
        if is_sl and self.fail_next_sl_place > 0:
            self.fail_next_sl_place -= 1
            raise RuntimeError("mock_sl_resize_rejected")
        if (not is_sl) and req.reduce_only and self.fail_next_tp_place > 0:
            self.fail_next_tp_place -= 1
            raise RuntimeError("mock_tp_resize_rejected")
        oid = self._next_id("sl" if is_sl else "ord")
        res = OrderResult(
            id=oid,
            client_id=req.client_id,
            symbol=req.symbol,
            side=req.side,
            price=req.price,
            amount=req.qty,
            filled=Decimal("0"),
            remaining=req.qty,
            status=OrderStatus.OPEN,
        )
        self.orders[oid] = res
        return res

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        return self.orders[order_id]

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        self.canceled_ids.append(order_id)
        old = self.orders[order_id]
        canceled = OrderResult(
            id=old.id,
            client_id=old.client_id,
            symbol=old.symbol,
            side=old.side,
            price=old.price,
            amount=old.amount,
            filled=old.filled,
            remaining=Decimal("0"),
            status=OrderStatus.CANCELED,
        )
        self.orders[order_id] = canceled
        return canceled

    async def fetch_open_orders(self, symbol: Optional[str] = None) -> List[OrderResult]:
        return [
            o
            for o in self.orders.values()
            if o.status == OrderStatus.OPEN and (symbol is None or o.symbol == symbol)
        ]

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        return []

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        position_side: Optional[str] = None,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        if self.fail_emergency_close:
            raise RuntimeError("mock_emergency_close_failed")
        oid = self._next_id("em")
        self.emergency_closes.append({"symbol": symbol, "side": side, "qty": qty, "client_id": client_id})
        res = OrderResult(
            id=oid,
            client_id=client_id,
            symbol=symbol,
            side=side,
            price=Decimal("3000"),
            amount=qty,
            filled=qty,
            remaining=Decimal("0"),
            status=OrderStatus.CLOSED,
            avg_price=Decimal("3000"),
        )
        self.orders[oid] = res
        return res


@pytest.mark.asyncio
async def test_p0_02_partial_fill_sl_resize_failure_closes_uncovered_and_retry_recovers(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "p002.sqlite")
    try:
        backend = _P002MockBackend()
        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=True,
        )
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=backend,
            config=RunnerConfig(confirm_live=True, shadow_mode=False, missing_stop_loss_policy="replace"),
            account_id="acc_p002",
            client_id_prefix="jnt1",
            hedge_mode=True,
        )
        intent = _make_intent(
            intent_id="p002_case1",
            dry_run=False,
            account_id="acc_p002",
            take_profits=(TakeProfitTarget(price=Decimal("3300"), ratio=Decimal("1")),),
        )
        entry_id = "entry_1"
        backend.orders[entry_id] = OrderResult(
            id=entry_id,
            client_id="jnt1_e1",
            symbol=intent.symbol,
            side=Side.BUY,
            price=Decimal("3000"),
            amount=Decimal("1.000"),
            filled=Decimal("0.300"),
            remaining=Decimal("0.700"),
            status=OrderStatus.OPEN,
            avg_price=Decimal("3000"),
        )
        rec = IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ENTERING,
            intent=intent,
            dry_run=False,
            suggested_qty="1.000",
            effective_leverage="2",
            entry_order_id=entry_id,
            entry_order_ids=[entry_id],
            account_id="acc_p002",
        )
        store.upsert_intent(rec)

        # Round 1: 0.3 部分成交 -> 首次挂 0.3 SL + TP，校验 client_id_prefix 与 sl_covered_qty
        r1 = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_001_000)
        assert r1.status == IntentStatus.ACTIVE
        assert r1.sl_covered_qty == "0.300"
        assert r1.stop_order_id is not None
        sl_req_1 = next(req for req in backend.placed_requests if req.stop_price is not None)
        assert sl_req_1.client_id is not None and sl_req_1.client_id.startswith("jnt1")

        # Round 2: 入场单成交至 1.0，但扩容挂 SL 抛异常且应急平仓亦失败（模拟瞬时故障）
        backend.orders[entry_id] = OrderResult(
            id=entry_id,
            client_id="jnt1_e1",
            symbol=intent.symbol,
            side=Side.BUY,
            price=Decimal("3000"),
            amount=Decimal("1.000"),
            filled=Decimal("1.000"),
            remaining=Decimal("0"),
            status=OrderStatus.CLOSED,
            avg_price=Decimal("3000"),
        )
        backend.fail_next_sl_place = 1
        backend.fail_emergency_close = True
        r2 = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_002_000)
        assert r2.filled_qty == "1.000"
        assert r2.sl_covered_qty == "0.300"  # 未 ACK，保持 0.300

        # Round 3: 下一轮对账 total_filled == prev_filled_dec == 1.0，依然触发扩容补齐 1.0 SL！
        backend.fail_emergency_close = False
        r3 = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_003_000)
        assert r3.sl_covered_qty == "1.000"
        sl_reqs = [req for req in backend.placed_requests if req.stop_price is not None]
        assert sl_reqs[-1].qty == Decimal("1.000")
        assert sl_reqs[-1].client_id is not None and sl_reqs[-1].client_id.startswith("jnt1")

        # 场景 B: 扩容失败时立即对未覆盖差额 0.700 调用紧急市价平仓
        intent2 = _make_intent(intent_id="p002_case2", dry_run=False, account_id="acc_p002")
        backend.orders["entry_2"] = OrderResult(
            id="entry_2",
            client_id="jnt1_e2",
            symbol=intent2.symbol,
            side=Side.BUY,
            price=Decimal("3000"),
            amount=Decimal("1.000"),
            filled=Decimal("1.000"),
            remaining=Decimal("0"),
            status=OrderStatus.CLOSED,
            avg_price=Decimal("3000"),
        )
        backend.orders["sl_init_2"] = OrderResult(
            id="sl_init_2",
            client_id="jnt1_sl2",
            symbol=intent2.symbol,
            side=Side.SELL,
            price=Decimal("2900"),
            amount=Decimal("0.300"),
            filled=Decimal("0"),
            remaining=Decimal("0.300"),
            status=OrderStatus.OPEN,
        )
        store.upsert_intent(
            IntentRecord(
                intent_id=intent2.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent2,
                dry_run=False,
                suggested_qty="1.000",
                effective_leverage="2",
                entry_order_id="entry_2",
                entry_order_ids=["entry_2"],
                stop_order_id="sl_init_2",
                filled_qty="0.300",
                sl_covered_qty="0.300",
                account_id="acc_p002",
            )
        )
        backend.fail_next_sl_place = 1
        backend.fail_emergency_close = False
        await runner.reconcile_intent(intent2.intent_id, precision=_prec(), ts_ms=1_700_000_004_000)
        assert len(backend.emergency_closes) == 1
        assert backend.emergency_closes[0]["qty"] == Decimal("0.700")
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p0_02_tp_resize_place_new_before_cancel_old_and_prefix(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "p002_tp.sqlite")
    try:
        backend = _P002MockBackend()
        call_order: List[str] = []
        orig_place = backend.place_order
        orig_cancel = backend.cancel_order

        async def _tracked_place(req: OrderRequest) -> OrderResult:
            call_order.append(f"place:{req.client_id}")
            return await orig_place(req)

        async def _tracked_cancel(oid: str, sym: str) -> OrderResult:
            call_order.append(f"cancel:{oid}")
            return await orig_cancel(oid, sym)

        backend.place_order = _tracked_place  # type: ignore[method-assign]
        backend.cancel_order = _tracked_cancel  # type: ignore[method-assign]

        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=True,
        )
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=backend,
            config=RunnerConfig(confirm_live=True, shadow_mode=False),
            account_id="acc_tp",
            client_id_prefix="jnt1",
            hedge_mode=True,
        )
        intent = _make_intent(
            intent_id="tp_resize_1",
            dry_run=False,
            account_id="acc_tp",
            take_profits=(TakeProfitTarget(price=Decimal("3300"), ratio=Decimal("1")),),
        )
        backend.orders["entry_tp"] = OrderResult(
            id="entry_tp",
            client_id="jnt1_etp",
            symbol=intent.symbol,
            side=Side.BUY,
            price=Decimal("3000"),
            amount=Decimal("1.000"),
            filled=Decimal("1.000"),
            remaining=Decimal("0"),
            status=OrderStatus.CLOSED,
            avg_price=Decimal("3000"),
        )
        backend.orders["sl_tp"] = OrderResult(
            id="sl_tp",
            client_id="jnt1_sltp",
            symbol=intent.symbol,
            side=Side.SELL,
            price=Decimal("2900"),
            amount=Decimal("1.000"),
            filled=Decimal("0"),
            remaining=Decimal("1.000"),
            status=OrderStatus.OPEN,
        )
        backend.orders["old_tp_1"] = OrderResult(
            id="old_tp_1",
            client_id="jnt1_oldtp",
            symbol=intent.symbol,
            side=Side.SELL,
            price=Decimal("3300"),
            amount=Decimal("0.300"),
            filled=Decimal("0"),
            remaining=Decimal("0.300"),
            status=OrderStatus.OPEN,
        )
        store.upsert_intent(
            IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=False,
                suggested_qty="1.000",
                effective_leverage="2",
                entry_order_id="entry_tp",
                entry_order_ids=["entry_tp"],
                stop_order_id="sl_tp",
                tp_order_ids=["old_tp_1"],
                filled_qty="0.300",
                sl_covered_qty="1.000",
                account_id="acc_tp",
            )
        )
        rec = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_010_000)
        assert len(rec.tp_order_ids) == 1
        assert rec.tp_order_ids[0] != "old_tp_1"
        # 验证先挂新 TP 再撤旧 TP，且携带 client_id_prefix
        tp_events = [c for c in call_order if "old_tp_1" in c or c.startswith("place:jnt1")]
        assert tp_events[0].startswith("place:jnt1")
        assert tp_events[1] == "cancel:old_tp_1"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p0_02_reconcile_all_detects_undercovered_sl_and_resizes(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "p002_all.sqlite")
    try:
        backend = _P002MockBackend()
        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=True,
        )
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=backend,
            config=RunnerConfig(confirm_live=True, shadow_mode=False, missing_stop_loss_policy="replace"),
            account_id="acc_all",
            client_id_prefix="jnt1",
            hedge_mode=True,
        )
        intent = _make_intent(intent_id="all_under_1", dry_run=False, account_id="acc_all")
        backend.orders["entry_u1"] = OrderResult(
            id="entry_u1",
            client_id="jnt1_eu1",
            symbol=intent.symbol,
            side=Side.BUY,
            price=Decimal("3000"),
            amount=Decimal("1.000"),
            filled=Decimal("1.000"),
            remaining=Decimal("0"),
            status=OrderStatus.CLOSED,
            avg_price=Decimal("3000"),
        )
        backend.orders["sl_under_1"] = OrderResult(
            id="sl_under_1",
            client_id="jnt1_slu1",
            symbol=intent.symbol,
            side=Side.SELL,
            price=Decimal("2900"),
            amount=Decimal("0.300"),
            filled=Decimal("0"),
            remaining=Decimal("0.300"),
            status=OrderStatus.OPEN,
        )
        store.upsert_intent(
            IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=False,
                suggested_qty="1.000",
                effective_leverage="2",
                entry_order_id="entry_u1",
                entry_order_ids=["entry_u1"],
                stop_order_id="sl_under_1",
                filled_qty="1.000",
                sl_covered_qty="1.000",  # 即使本地误记为 1.0，交易所活跃 SL 仅 0.3
                account_id="acc_all",
            )
        )
        await runner.reconcile_all(
            precision_by_symbol={intent.symbol: _prec()},
            symbols=[intent.symbol],
            ts_ms=1_700_000_020_000,
        )
        loaded = store.get_intent(intent.intent_id)
        assert loaded is not None
        assert loaded.sl_covered_qty == "1.000"
        assert loaded.stop_order_id != "sl_under_1"
        evs = store.list_events(intent.intent_id)
        assert any(e["event_type"] == "stop_loss_undercovered_detected" for e in evs)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# P0-03: 修复 audit_draining 冻结持仓退出与 L2 自动撤单/减仓联动
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_03_audit_draining_allows_open_position_exit_and_blocks_new_entry(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "p003_drain.sqlite")
    try:
        mon = SelfAuditMonitor("acc_p003")
        # 触发 L2 进入 draining
        mon.record_intraday_equity_snapshot(ts_ms=1_700_000_000_000, equity=10000.0)
        mon.record_intraday_equity_snapshot(ts_ms=1_700_000_060_000, equity=5000.0)
        assert mon.draining_active is True

        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=False,
        )
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=DryRunBackend(),
            config=RunnerConfig(confirm_live=False, shadow_mode=True),
            account_id="acc_p003",
            audit_monitor=mon,
        )
        ctx = AccountContext(
            account_id="acc_p003",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            audit_monitor=mon,
            symbols=["ETH/USDT:USDT"],
        )
        ctx.enter_audit_draining(reason="STRAT_DD_HARD_PROTECT")

        # 两个 scanner：flat_scanner 无仓（应被阻断），open_scanner 有仓（必须继续执行退出管理）
        flat_scanner = MagicMock()
        flat_scanner.enabled = True
        flat_scanner.config = SimpleNamespace(
            account_id="acc_p003",
            environment="sandbox",
            strategy_id="FLAT_STRAT",
            symbol="ETH/USDT:USDT",
        )
        flat_scanner._resolve_open_strategy_position = MagicMock(return_value=(None, None))
        flat_scanner.scan_and_submit = AsyncMock()

        open_scanner = MagicMock()
        open_scanner.enabled = True
        open_scanner.config = SimpleNamespace(
            account_id="acc_p003",
            environment="sandbox",
            strategy_id="OPEN_STRAT",
            symbol="ETH/USDT:USDT",
        )
        open_scanner._resolve_open_strategy_position = MagicMock(
            return_value=(SimpleNamespace(qty=Decimal("1.0")), "open_intent")
        )
        open_scanner.scan_and_submit = AsyncMock()

        sup = MultiAccountSupervisor(
            contexts={"acc_p003": ctx},
            store=store,
            scanners=[flat_scanner, open_scanner],
        )
        await sup.step_account("acc_p003", now_ms=1_700_000_120_000, default_precision=_prec())

        # 无仓新开被拒；有仓退出管理必须执行！
        flat_scanner.scan_and_submit.assert_not_awaited()
        open_scanner.scan_and_submit.assert_awaited_once()
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p0_03_l2_auto_cancels_entering_intents_and_deleveraging_under_5x(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "p003_l2.sqlite")
    try:
        backend = _P002MockBackend()
        mon = SelfAuditMonitor(
            "acc_l2",
            config=SelfAuditConfig(margin_ratio_warn_pct=1200.0, margin_ratio_protect_pct=1000.0),
        )
        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=True,
        )
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=backend,
            config=RunnerConfig(confirm_live=True, shadow_mode=False),
            account_id="acc_l2",
            client_id_prefix="jnt1",
            hedge_mode=True,
            audit_monitor=mon,
        )
        # 构造一个在途 ENTERING 挂单
        entering_intent = _make_intent(intent_id="ent_l2_1", dry_run=False, account_id="acc_l2")
        backend.orders["ent_ord_1"] = OrderResult(
            id="ent_ord_1",
            client_id="jnt1_ent1",
            symbol=entering_intent.symbol,
            side=Side.BUY,
            price=Decimal("2950"),
            amount=Decimal("0.500"),
            filled=Decimal("0"),
            remaining=Decimal("0.500"),
            status=OrderStatus.OPEN,
        )
        store.upsert_intent(
            IntentRecord(
                intent_id=entering_intent.intent_id,
                status=IntentStatus.ENTERING,
                intent=entering_intent,
                dry_run=False,
                suggested_qty="0.500",
                effective_leverage="2",
                entry_order_id="ent_ord_1",
                entry_order_ids=["ent_ord_1"],
                account_id="acc_l2",
            )
        )

        # 交易所存在两个持仓（ETH 名义更大应排在前面），保证金覆盖率跌至 400% (< 500% = 5x)
        backend.fetch_positions = AsyncMock(  # type: ignore[method-assign]
            return_value=[
                Position(
                    symbol="ETH/USDT:USDT",
                    side="long",
                    contracts=Decimal("2.000"),
                    entry_price=Decimal("3000"),
                    mark_price=Decimal("3000"),
                    liquidation_price=Decimal("2500"),
                ),
                Position(
                    symbol="BTC/USDT:USDT",
                    side="short",
                    contracts=Decimal("0.040"),
                    entry_price=Decimal("50000"),
                    mark_price=Decimal("50000"),
                    liquidation_price=Decimal("60000"),
                ),
            ]
        )
        backend.fetch_margin_info = AsyncMock(  # type: ignore[attr-defined]
            return_value=SimpleNamespace(margin_ratio=Decimal("400.0"), equity=Decimal("10000"))
        )

        ctx = AccountContext(
            account_id="acc_l2",
            exchange="binance",
            environment="live",
            runner=runner,
            audit_monitor=mon,
            symbols=["ETH/USDT:USDT", "BTC/USDT:USDT"],
        )
        sup = MultiAccountSupervisor(
            contexts={"acc_l2": ctx},
            store=store,
            auto_deleverage_on_margin_l2=True,
        )
        await sup._sample_account_margin_audit(ctx, mon, 1_700_000_000_000)

        # 1) 在途 ENTERING 意图自动撤单
        assert "ent_ord_1" in backend.canceled_ids
        ent_after = store.get_intent("ent_l2_1")
        assert ent_after is not None and ent_after.status != IntentStatus.ENTERING

        # 2) Eq/MM = 400% < 500% 自动触发按风险贡献 50% reduceOnly 减仓
        assert len(backend.emergency_closes) == 2
        assert backend.emergency_closes[0]["symbol"] == "ETH/USDT:USDT"
        assert backend.emergency_closes[0]["qty"] == Decimal("1.000")
        assert backend.emergency_closes[0]["side"] == Side.SELL
        assert backend.emergency_closes[1]["symbol"] == "BTC/USDT:USDT"
        assert backend.emergency_closes[1]["qty"] == Decimal("0.020")
        assert backend.emergency_closes[1]["side"] == Side.BUY
    finally:
        store.close()


# ---------------------------------------------------------------------------
# P0-04: 收紧自动化子账号 SURPLUS_WARNING（复现 2026-12-11 漂移场景）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_04_default_surplus_drift_pauses_runner_repro_20261211(tmp_path: Path) -> None:
    vl = PersistentVirtualLedger(
        state_path=tmp_path / "vl_20261211.json",
        symbol="ETH/USDT:USDT",
        account_id="btc_eth_joint_prod",
    )
    # 虚账记录空仓 -0.770
    vl.record_fill("ETH_TRACK_C_CRASH_SHORT", signed_qty=Decimal("-0.770"), price=Decimal("3000"), symbol="ETH/USDT:USDT")

    # 交易所实际空仓 -1.720（多开一倍）
    exch_positions = [
        Position(
            symbol="ETH/USDT:USDT",
            side="short",
            contracts=Decimal("1.720"),
            entry_price=Decimal("3000"),
            mark_price=Decimal("3000"),
        )
    ]

    # 1) 默认 allow_external_surplus_positions=False -> ok=False, auto_paused=True
    rep = vl.reconcile_with_exchange(
        exch_positions,
        symbol="ETH/USDT:USDT",
        hedge_mode=True,
        amount_step=Decimal("0.001"),
        mark_price=Decimal("3000"),
        strict_account_pause_on_drift=False,
    )
    assert rep.ok is False
    assert rep.auto_paused is True
    assert rep.drift_direction == "surplus"
    assert ("ETH/USDT:USDT", "short") in rep.surplus_legs

    # 2) Runner 默认配置下 reconcile_all 触发 pause("virtual_ledger_surplus_drift") 且不抑制 orphan_positions
    class _SurplusDriftBackend(DryRunBackend):
        async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
            return list(exch_positions)

    store = IntentStore(tmp_path / "p004.sqlite")
    try:
        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=False,
        )
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=_SurplusDriftBackend(),
            config=RunnerConfig(confirm_live=False, shadow_mode=True),
            account_id="btc_eth_joint_prod",
            hedge_mode=True,
            allow_virtual_subledger_concurrency=True,
            virtual_ledger=vl,
        )
        assert runner.config.allow_external_surplus_positions is False
        summary = await runner.reconcile_all(
            precision_by_symbol={"ETH/USDT:USDT": _prec()},
            symbols=["ETH/USDT:USDT"],
            ts_ms=1_700_000_000_000,
        )
        assert runner.paused is True
        assert runner.pause_reason == "virtual_ledger_surplus_drift"
        assert len(summary.orphan_positions) >= 1
        evs = store.list_events("__reconcile__")
        assert any(e["event_type"] == "orphan_position_detected" for e in evs)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Wave 1 QA 修复靶向回归（TBV 跨重启持久化 / 旧库 sl_covered_qty 回填 / TP 回滚告警）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_01_consecutive_tbv_degraded_persists_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "tbv_restart.sqlite"
    bar_ms = 14_400_000
    base_ts = 1_700_000_000_000 - (1_700_000_000_000 % bar_ms)
    ohlcv_rows: List[List[Any]] = [
        [base_ts + i * bar_ms, 3000.0, 3050.0, 2950.0, 3010.0, 100.0]
        for i in range(60)
    ]

    class _NoTbvBackend(DryRunBackend):
        async def fetch_ohlcv(self, symbol: str, timeframe: str = "4h", limit: int = 100) -> List[List[Any]]:
            return list(ohlcv_rows[-limit:])

    def _make_pair(store: IntentStore):
        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=False,
        )
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=_NoTbvBackend(),
            config=RunnerConfig(
                confirm_live=False,
                shadow_mode=True,
                max_consecutive_tbv_degraded_bars=3,
            ),
            account_id="acc_tbv_r",
            hedge_mode=True,
        )
        scanner = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="ETH_Orderflow_Funding_Crowding",
                symbol="ETH/USDT:USDT",
                account_id="acc_tbv_r",
                strategy_id="TRACK_D_ETH_OFI_FUND",
                scan_interval_sec=1.0,
                live=False,
            )
        )
        return runner, scanner

    # 进程 1：累计 2 根 TBV 降级 bar 后退出
    store1 = IntentStore(db_path)
    try:
        runner1, scanner1 = _make_pair(store1)
        for _ in range(2):
            next_ts = int(ohlcv_rows[-1][0]) + bar_ms
            ohlcv_rows.append([next_ts, 3000.0, 3050.0, 2950.0, 3010.0, 100.0])
            await scanner1.scan_and_submit(runner1, now_ms=next_ts + bar_ms + 60_000, default_precision=_prec())
            assert runner1.paused is False
    finally:
        store1.close()

    # 进程 2（模拟重启，全新 Store/Runner/Scanner）：再经历 2 根（第 3 根不暂停，第 4 根触发 >3 熔断）
    store2 = IntentStore(db_path)
    try:
        runner2, scanner2 = _make_pair(store2)
        next_ts_3 = int(ohlcv_rows[-1][0]) + bar_ms
        ohlcv_rows.append([next_ts_3, 3000.0, 3050.0, 2950.0, 3010.0, 100.0])
        await scanner2.scan_and_submit(runner2, now_ms=next_ts_3 + bar_ms + 60_000, default_precision=_prec())
        assert runner2.paused is False

        next_ts_4 = int(ohlcv_rows[-1][0]) + bar_ms
        ohlcv_rows.append([next_ts_4, 3000.0, 3050.0, 2950.0, 3010.0, 100.0])
        await scanner2.scan_and_submit(runner2, now_ms=next_ts_4 + bar_ms + 60_000, default_precision=_prec())
        assert runner2.paused is True
        assert runner2.pause_reason == "consecutive_tbv_degraded_gt_3"
    finally:
        store2.close()


@pytest.mark.asyncio
async def test_p0_02_legacy_zero_sl_covered_qty_backfills_without_replacing_intact_sl(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "legacy_backfill.sqlite")
    try:
        backend = _P002MockBackend()
        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=True,
        )
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=backend,
            config=RunnerConfig(confirm_live=True, shadow_mode=False, missing_stop_loss_policy="replace"),
            account_id="acc_leg",
            client_id_prefix="jnt1",
            hedge_mode=True,
        )
        intent = _make_intent(intent_id="leg_sl_1", dry_run=False, account_id="acc_leg")
        backend.orders["entry_leg"] = OrderResult(
            id="entry_leg",
            client_id="jnt1_eleg",
            symbol=intent.symbol,
            side=Side.BUY,
            price=Decimal("3000"),
            amount=Decimal("1.000"),
            filled=Decimal("1.000"),
            remaining=Decimal("0"),
            status=OrderStatus.CLOSED,
            avg_price=Decimal("3000"),
        )
        backend.orders["sl_intact"] = OrderResult(
            id="sl_intact",
            client_id="jnt1_slintact",
            symbol=intent.symbol,
            side=Side.SELL,
            price=Decimal("2900"),
            amount=Decimal("1.000"),
            filled=Decimal("0"),
            remaining=Decimal("1.000"),
            status=OrderStatus.OPEN,
        )
        store.upsert_intent(
            IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=False,
                suggested_qty="1.000",
                effective_leverage="2",
                entry_order_id="entry_leg",
                entry_order_ids=["entry_leg"],
                stop_order_id="sl_intact",
                filled_qty="1.000",
                sl_covered_qty="0",  # 旧库迁移默认值
                account_id="acc_leg",
            )
        )
        await runner.reconcile_all(
            precision_by_symbol={intent.symbol: _prec()},
            symbols=[intent.symbol],
            ts_ms=1_700_000_030_000,
        )
        rec_after = store.get_intent(intent.intent_id)
        assert rec_after is not None
        assert rec_after.stop_order_id == "sl_intact"
        assert Decimal(rec_after.sl_covered_qty) == Decimal("1.000")
        assert backend.placed_requests == []
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p0_02_tp_resize_rollback_cancel_error_records_audit_event(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "tp_rb.sqlite")
    try:
        backend = _P002MockBackend()
        place_calls = {"n": 0}
        orig_place = backend.place_order

        async def _fail_second_tp(req: OrderRequest) -> OrderResult:
            place_calls["n"] += 1
            if place_calls["n"] == 2:
                raise RuntimeError("tp2_exchange_rejected")
            return await orig_place(req)

        async def _fail_cancel(oid: str, sym: str) -> OrderResult:
            raise RuntimeError(f"cancel_boom:{oid}")

        backend.place_order = _fail_second_tp  # type: ignore[method-assign]
        backend.cancel_order = _fail_cancel  # type: ignore[method-assign]

        pol = AccountRiskPolicy(
            max_single_risk_quote=Decimal("5000"),
            max_daily_loss_quote=Decimal("5000"),
            max_open_positions=5,
            allow_live=True,
        )
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=backend,
            config=RunnerConfig(confirm_live=True, shadow_mode=False),
            account_id="acc_tprb",
            client_id_prefix="jnt1",
            hedge_mode=True,
        )
        intent = _make_intent(
            intent_id="tp_rb_1",
            dry_run=False,
            account_id="acc_tprb",
            take_profits=(
                TakeProfitTarget(price=Decimal("3200"), ratio=Decimal("0.5")),
                TakeProfitTarget(price=Decimal("3400"), ratio=Decimal("0.5")),
            ),
        )
        backend.orders["entry_rb"] = OrderResult(
            id="entry_rb",
            client_id="jnt1_erb",
            symbol=intent.symbol,
            side=Side.BUY,
            price=Decimal("3000"),
            amount=Decimal("1.000"),
            filled=Decimal("1.000"),
            remaining=Decimal("0"),
            status=OrderStatus.CLOSED,
            avg_price=Decimal("3000"),
        )
        backend.orders["sl_rb"] = OrderResult(
            id="sl_rb",
            client_id="jnt1_slrb",
            symbol=intent.symbol,
            side=Side.SELL,
            price=Decimal("2900"),
            amount=Decimal("1.000"),
            filled=Decimal("0"),
            remaining=Decimal("1.000"),
            status=OrderStatus.OPEN,
        )
        backend.orders["old_tp_rb"] = OrderResult(
            id="old_tp_rb",
            client_id="jnt1_oldrb",
            symbol=intent.symbol,
            side=Side.SELL,
            price=Decimal("3200"),
            amount=Decimal("0.300"),
            filled=Decimal("0"),
            remaining=Decimal("0.300"),
            status=OrderStatus.OPEN,
        )
        store.upsert_intent(
            IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=False,
                suggested_qty="1.000",
                effective_leverage="2",
                entry_order_id="entry_rb",
                entry_order_ids=["entry_rb"],
                stop_order_id="sl_rb",
                tp_order_ids=["old_tp_rb"],
                filled_qty="0.300",
                sl_covered_qty="1.000",
                account_id="acc_tprb",
            )
        )
        rec = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_040_000)
        assert rec.tp_order_ids == []
        evs = store.list_events(intent.intent_id)
        rb_evs = [e for e in evs if e["event_type"] == "tp_scale_up_rollback_cancel_failed"]
        assert len(rb_evs) == 2
        assert all("order_id" in e["payload"] and "error" in e["payload"] for e in rb_evs)
    finally:
        store.close()
