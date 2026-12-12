# -*- coding: utf-8 -*-
"""Wave 1B Module 3 验收测试：非对称虚拟账本漂移、缺口 SL 钳位与 15s TTL 仓位快照共享缓存。"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from typing import Any, List, Optional

import pytest

from exbot.account_context import AccountContext
from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
from exbot.reconciler import detect_position_drifts
from exbot.review import _INCIDENT_DETECTED_EVENTS, _SELF_HEAL_FAILED_OR_MANUAL_EVENTS
from exbot.risk import AccountRiskPolicy, PortfolioRiskGuard, PortfolioRiskPolicy
from exbot.runner import (
    DryRunBackend,
    ExecutionRunner,
    RunnerConfig,
    compute_safe_close_qty,
)
from exbot.store import IntentRecord, IntentStore
from exbot.supervisor import MultiAccountSupervisor
from exbot.virtual_ledger import (
    LegOwnershipStatus,
    PersistentVirtualLedger,
    compute_reconcile_tolerance,
)
from exexec.exchanges.base import GridNotSupported
from exexec.models import MarginMode, MarketPrecision, OrderResult, OrderStatus, Position, Side


def _prec(step: str = "0.001") -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.1"),
        amount_step=Decimal(step),
        min_amount=Decimal(step),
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
    account_id: str = "acc_vl",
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
        dry_run=True,
        account_id=account_id,
        strategy_id=strategy_id,
    )


@pytest.mark.asyncio
async def test_surplus_warning_does_not_pause_account_and_aligns_with_reconciler(tmp_path: Path) -> None:
    """场景 1：exchange > virtual + tol 返回 SURPLUS_WARNING，auto_paused=False，不暂停整账户，且与 reconciler 对齐无双轨告警风暴。"""
    assert "virtual_ledger_surplus_warning" in _INCIDENT_DETECTED_EVENTS
    assert "virtual_ledger_shortfall_blocked" in _SELF_HEAL_FAILED_OR_MANUAL_EVENTS

    vl = PersistentVirtualLedger(
        state_path=tmp_path / "vl_surplus.json",
        symbol="BTC/USDT:USDT",
        account_id="acc_vl",
    )
    vl.record_fill("RBOT", signed_qty=Decimal("1.000"), price=Decimal("50000"), symbol="BTC/USDT:USDT")

    # 交易所实仓 1.500 > 虚拟账本 1.000 + tol
    exch_positions = [
        Position(
            symbol="BTC/USDT:USDT",
            side="long",
            contracts=Decimal("1.500"),
            entry_price=Decimal("50000"),
            mark_price=Decimal("50000"),
        )
    ]

    # 1) 直接测试 reconciler.detect_position_drifts 补充 drift_direction / severity
    drifts = detect_position_drifts(
        exch_positions,
        {("BTC/USDT:USDT", "long"): Decimal("1.000")},
        precision_by_symbol={"BTC/USDT:USDT": _prec()},
    )
    assert len(drifts) == 1
    assert drifts[0]["drift_direction"] == "surplus"
    assert drifts[0]["severity"] == "warning"

    # 2) 测试 virtual_ledger.reconcile_with_exchange 非对称盈余语义
    rep = vl.reconcile_with_exchange(
        exch_positions,
        symbol="BTC/USDT:USDT",
        hedge_mode=True,
        amount_step=Decimal("0.001"),
        mark_price=Decimal("50000"),
        strict_account_pause_on_drift=False,
        allow_external_surplus_positions=True,
    )
    assert rep.ok is True
    assert rep.auto_paused is False
    assert rep.drift_direction == "surplus"
    assert rep.blocked_legs == ()
    assert ("BTC/USDT:USDT", "long") in rep.surplus_legs
    long_detail = [d for d in rep.leg_details if d.side == "long"][0]
    assert long_detail.status == LegOwnershipStatus.SURPLUS_WARNING

    # 3) Runner reconcile_all 连续两轮：不暂停整账户、去重仅写 1 条 virtual_ledger_surplus_warning、不触发 orphan_position_detected 双轨风暴
    class _SurplusBackend(DryRunBackend):
        async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
            return list(exch_positions)

    store = IntentStore(tmp_path / "surplus.sqlite")
    try:
        runner = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=_SurplusBackend(),
            config=RunnerConfig(
                confirm_live=False,
                shadow_mode=True,
                allow_external_surplus_positions=True,
            ),
            account_id="acc_vl",
            hedge_mode=True,
            allow_virtual_subledger_concurrency=True,
            virtual_ledger=vl,
        )
        await runner.reconcile_all(
            precision_by_symbol={"BTC/USDT:USDT": _prec()},
            symbols=["BTC/USDT:USDT"],
            ts_ms=1_700_000_000_000,
        )
        await runner.reconcile_all(
            precision_by_symbol={"BTC/USDT:USDT": _prec()},
            symbols=["BTC/USDT:USDT"],
            ts_ms=1_700_000_015_000,
        )
        assert runner.paused is False
        assert runner._shortfall_blocked_legs == set()
        evs = store.list_events("__reconcile__")
        surplus_evs = [e for e in evs if e["event_type"] == "virtual_ledger_surplus_warning"]
        orphan_evs = [e for e in evs if e["event_type"] == "orphan_position_detected"]
        assert len(surplus_evs) == 1
        assert len(orphan_evs) == 0
    finally:
        store.close()


@pytest.mark.asyncio
async def test_shortfall_blocks_only_affected_leg_and_strict_flag_pauses_account(tmp_path: Path) -> None:
    """场景 2：virtual > exchange + tol 返回 SHORTFALL_BLOCKED，仅阻断受影响 (symbol, side) 单腿新开仓；strict_account_pause_on_drift=True 暂停整账户。"""
    vl = PersistentVirtualLedger(
        state_path=tmp_path / "vl_shortfall.json",
        symbol="BTC/USDT:USDT",
        account_id="acc_sf",
    )
    vl.record_fill("RBOT", signed_qty=Decimal("1.000"), price=Decimal("50000"), symbol="BTC/USDT:USDT")

    # 交易所 BTC long 只有 0.400（短缺 0.600）
    exch_positions = [
        Position(
            symbol="BTC/USDT:USDT",
            side="long",
            contracts=Decimal("0.400"),
            entry_price=Decimal("50000"),
            mark_price=Decimal("50000"),
        )
    ]

    class _ShortfallBackend(DryRunBackend):
        async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
            return list(exch_positions)

    store = IntentStore(tmp_path / "shortfall.sqlite")
    try:
        runner = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=_ShortfallBackend(),
            config=RunnerConfig(
                confirm_live=False,
                shadow_mode=True,
                strict_account_pause_on_drift=False,
            ),
            account_id="acc_sf",
            hedge_mode=True,
            allow_virtual_subledger_concurrency=True,
            virtual_ledger=vl,
        )
        await runner.reconcile_all(
            precision_by_symbol={"BTC/USDT:USDT": _prec()},
            symbols=["BTC/USDT:USDT"],
            ts_ms=1_700_000_000_000,
        )
        # 绝不暂停整账户，仅阻断 ("BTC/USDT:USDT", "long")
        assert runner.paused is False
        assert ("BTC/USDT:USDT", "long") in runner._shortfall_blocked_legs
        sf_evs = [e for e in store.list_events("__reconcile__") if e["event_type"] == "virtual_ledger_shortfall_blocked"]
        assert len(sf_evs) == 1

        # 1) BTC LONG 新开仓被 L1 门控阻断
        rec_btc_long = await runner.submit_intent(
            _make_intent("sf-btc-long", symbol="BTC/USDT:USDT", strategy_id="BBSS", direction=TradeDirection.LONG, account_id="acc_sf"),
            precision=_prec(),
            reference_price=Decimal("50000"),
            equity_quote=Decimal("10000"),
        )
        assert rec_btc_long.status == IntentStatus.REJECTED
        assert "shortfall_leg_blocked" in str(rec_btc_long.reject_reason or "")

        # 2) 同标的反向腿 BTC SHORT 正常运行
        rec_btc_short = await runner.submit_intent(
            _make_intent("sf-btc-short", symbol="BTC/USDT:USDT", strategy_id="BBSS", direction=TradeDirection.SHORT, account_id="acc_sf"),
            precision=_prec(),
            reference_price=Decimal("50000"),
            equity_quote=Decimal("10000"),
        )
        assert rec_btc_short.status == IntentStatus.ACTIVE

        # 3) 兄弟标的 ETH LONG 正常运行
        rec_eth_long = await runner.submit_intent(
            _make_intent(
                "sf-eth-long",
                symbol="ETH/USDT:USDT",
                strategy_id="RBOT",
                direction=TradeDirection.LONG,
                entry_price=Decimal("3000"),
                stop_loss=Decimal("2900"),
                account_id="acc_sf",
            ),
            precision=_prec(),
            reference_price=Decimal("3000"),
            equity_quote=Decimal("10000"),
        )
        assert rec_eth_long.status == IntentStatus.ACTIVE

        # 4) 开启 strict_account_pause_on_drift=True 回退至保守全账号暂停语义
        runner_strict = ExecutionRunner(
            policy=_policy(),
            store=IntentStore(":memory:"),
            backend=_ShortfallBackend(),
            config=RunnerConfig(
                confirm_live=False,
                shadow_mode=True,
                strict_account_pause_on_drift=True,
            ),
            account_id="acc_sf_strict",
            hedge_mode=True,
            allow_virtual_subledger_concurrency=True,
            virtual_ledger=vl,
        )
        await runner_strict.reconcile_all(
            precision_by_symbol={"BTC/USDT:USDT": _prec()},
            symbols=["BTC/USDT:USDT"],
            ts_ms=1_700_000_000_000,
        )
        assert runner_strict.paused is True
    finally:
        store.close()


@pytest.mark.asyncio
async def test_shortfall_sl_clamping_partial_and_full_writeoff(tmp_path: Path) -> None:
    """场景 3：部分短缺（0 < Q_ex < rem_qty）时 _heal_missing_stop_loss 钳位 SL 至 min(rem_qty, Q_ex) 绝不归零；全量短缺（Q_ex == 0）安全收口不发必拒单。"""
    # 1) 纯函数 compute_safe_close_qty 校验（保护单 vs 常规减仓）
    ord_p, wo_p = compute_safe_close_qty(Decimal("1.000"), Decimal("0.425"), Decimal("0.01"), is_protective=True)
    assert ord_p == Decimal("0.42")
    assert wo_p == Decimal("0.580")

    ord_f, wo_f = compute_safe_close_qty(Decimal("1.000"), Decimal("0"), Decimal("0.01"), is_protective=True)
    assert ord_f == Decimal("0")
    assert wo_f == Decimal("1.000")

    ord_reg, wo_reg = compute_safe_close_qty(
        Decimal("1.000"), Decimal("0.600"), Decimal("0.01"), other_strategies_qty=Decimal("0.595"), is_protective=False
    )
    assert ord_reg == Decimal("0")
    assert wo_reg == Decimal("0")

    # 2) 部分短缺：rem_qty=1.000, Q_ex=0.357, step=0.01 -> 补挂 SL 钳位至 0.35 绝不归零
    placed_sl_orders: List[Any] = []

    class _PartialShortfallBackend(DryRunBackend):
        def __init__(self, ex_qty: Decimal) -> None:
            super().__init__(fill_entries_immediately=True)
            self.ex_qty = ex_qty
            self.fetch_pos_calls = 0

        async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
            self.fetch_pos_calls += 1
            if self.ex_qty <= Decimal("0"):
                return []
            return [Position(symbol="BTC/USDT:USDT", side="long", contracts=self.ex_qty, entry_price=Decimal("50000"))]

        async def place_order(self, order: Any) -> OrderResult:
            placed_sl_orders.append(order)
            return await super().place_order(order)

    store = IntentStore(tmp_path / "clamp.sqlite")
    try:
        vl = PersistentVirtualLedger(state_path=tmp_path / "vl_clamp.json", symbol="BTC/USDT:USDT", account_id="acc_cl")
        vl.record_fill("RBOT", signed_qty=Decimal("1.000"), price=Decimal("50000"), symbol="BTC/USDT:USDT", intent_id="heal-partial-1")

        backend_partial = _PartialShortfallBackend(Decimal("0.357"))
        runner = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=backend_partial,
            config=RunnerConfig(confirm_live=False, shadow_mode=True, missing_stop_loss_policy="replace"),
            account_id="acc_cl",
            hedge_mode=True,
            allow_virtual_subledger_concurrency=True,
            virtual_ledger=vl,
        )
        intent_p = _make_intent("heal-partial-1", symbol="BTC/USDT:USDT", strategy_id="RBOT", account_id="acc_cl")
        rec_p = IntentRecord(
            intent_id=intent_p.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent_p,
            dry_run=True,
            suggested_qty="1.000",
            effective_leverage="2",
            entry_order_id="e-p-1",
            stop_order_id=None,
            filled_qty="1.000",
            avg_entry_price="50000",
            account_id="acc_cl",
            strategy_id="RBOT",
        )
        store.upsert_intent(rec_p)

        healed = await runner._heal_missing_stop_loss(rec_p, _prec("0.01"), now_ms=1_700_000_000_000)
        assert healed is not None
        assert healed.stop_order_id is not None
        assert len(placed_sl_orders) == 1
        assert placed_sl_orders[0].qty == Decimal("0.35")
        assert backend_partial.fetch_pos_calls >= 1

        # 3) 全量短缺（Q_ex == 0）：安全收口，不向交易所发送必拒的 reduceOnly 单
        placed_sl_orders.clear()
        backend_zero = _PartialShortfallBackend(Decimal("0"))
        runner_zero = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=backend_zero,
            config=RunnerConfig(confirm_live=False, shadow_mode=True, missing_stop_loss_policy="replace"),
            account_id="acc_cl",
            hedge_mode=True,
            allow_virtual_subledger_concurrency=True,
            virtual_ledger=vl,
        )
        intent_z = _make_intent("heal-zero-1", symbol="BTC/USDT:USDT", strategy_id="RBOT", account_id="acc_cl")
        rec_z = IntentRecord(
            intent_id=intent_z.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent_z,
            dry_run=True,
            suggested_qty="1.000",
            effective_leverage="2",
            entry_order_id="e-z-1",
            stop_order_id=None,
            filled_qty="1.000",
            avg_entry_price="50000",
            account_id="acc_cl",
            strategy_id="RBOT",
        )
        store.upsert_intent(rec_z)
        vl.record_fill("RBOT", signed_qty=Decimal("1.000"), price=Decimal("50000"), symbol="BTC/USDT:USDT", intent_id="heal-zero-1")

        healed_z = await runner_zero._heal_missing_stop_loss(rec_z, _prec("0.01"), now_ms=1_700_000_010_000)
        assert healed_z is None
        assert len(placed_sl_orders) == 0  # 绝不发必拒单
        assert intent_z.intent_id in runner_zero._flat_sl_mismatch_intent_ids
        z_ev_types = [e["event_type"] for e in store.list_events(intent_z.intent_id)]
        assert "shortfall_external_closed_writeoff" in z_ev_types
    finally:
        store.close()


@pytest.mark.asyncio
async def test_15s_ttl_position_snapshot_shared_cache_fail_closed_and_invalidation(tmp_path: Path) -> None:
    """场景 4：6 策略并发 submit_intent 在 15s TTL 内仅触发 1 次 fetch_positions；GridNotSupported 返回 None；shortfall/平仓后缓存立即失效；supervisor 复用缓存。"""

    class _CountingPosBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=True)
            self.fetch_pos_calls = 0
            self.raise_not_supported = False
            self.positions_payload: List[Position] = [
                Position(
                    symbol="BTC/USDT:USDT",
                    side="long",
                    contracts=Decimal("0.01"),
                    entry_price=Decimal("50000"),
                    mark_price=Decimal("50000"),
                    liquidation_price=Decimal("30000"),
                )
            ]

        async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
            self.fetch_pos_calls += 1
            if self.raise_not_supported:
                raise GridNotSupported("binance", "fetch_positions")
            return list(self.positions_payload)

    store = IntentStore(tmp_path / "snap_cache.sqlite")
    try:
        backend = _CountingPosBackend()
        snap_policy = AccountRiskPolicy(
            allow_live=False,
            max_single_risk_quote=Decimal("500"),
            max_daily_loss_quote=Decimal("2000"),
            max_leverage=Decimal("5"),
            max_open_positions=20,
            max_account_gross_leverage=Decimal("3.0"),
        )
        runner = ExecutionRunner(
            policy=snap_policy,
            store=store,
            backend=backend,
            config=RunnerConfig(
                confirm_live=False,
                shadow_mode=True,
                position_snapshot_ttl_ms=15_000,
            ),
            account_id="acc_snap",
            hedge_mode=True,
            allow_virtual_subledger_concurrency=True,
        )

        # 6 策略在 15s TTL 窗口内提交意图 -> 共享快照仅触发 1 次 fetch_positions
        base_ts = 1_700_000_000_000
        strategies = [
            ("BTC/USDT:USDT", "RBOT"),
            ("BTC/USDT:USDT", "BBSS"),
            ("BTC/USDT:USDT", "DMRR"),
            ("ETH/USDT:USDT", "RBOT"),
            ("ETH/USDT:USDT", "BBSS"),
            ("ETH/USDT:USDT", "DMRR"),
        ]
        for idx, (sym, sid) in enumerate(strategies):
            ref_px = Decimal("50000") if sym.startswith("BTC") else Decimal("3000")
            sl_px = Decimal("49000") if sym.startswith("BTC") else Decimal("2900")
            rec = await runner.submit_intent(
                _make_intent(
                    f"snap-strat-{idx}",
                    symbol=sym,
                    strategy_id=sid,
                    entry_price=ref_px,
                    stop_loss=sl_px,
                    account_id="acc_snap",
                ),
                precision=_prec(),
                reference_price=ref_px,
                equity_quote=Decimal("20000"),
                open_positions_count=1,
                ts_ms=base_ts + idx * 1000,
            )
            assert rec.status == IntentStatus.ACTIVE

        assert backend.fetch_pos_calls == 1
        # 缓存为纯内存元组，不绑定 event loop 对象
        assert isinstance(runner._position_snapshot_cache, tuple)
        assert isinstance(runner._position_snapshot_cache[0], int)
        assert isinstance(runner._position_snapshot_cache[1], list)

        # supervisor 强平距离采样复用同一 15s TTL 缓存，不新增 REST 调用
        snap_sup = await runner.get_positions_snapshot(now_ms=base_ts + 10_000)
        assert snap_sup is not None and len(snap_sup) == 1
        assert backend.fetch_pos_calls == 1

        # 超过 15s TTL 后自动刷新
        snap_expired = await runner.get_positions_snapshot(now_ms=base_ts + 20_000)
        assert snap_expired is not None
        assert backend.fetch_pos_calls == 2

        # force_refresh=True 强制刷新
        snap_forced = await runner.get_positions_snapshot(force_refresh=True, now_ms=base_ts + 21_000)
        assert snap_forced is not None
        assert backend.fetch_pos_calls == 3

        # 平仓成交后缓存立即失效
        runner.invalidate_position_snapshot_cache()
        assert runner._position_snapshot_cache is None

        # Fail-Closed：GridNotSupported 返回 None（绝不返回 [] 冒充零仓）
        backend.raise_not_supported = True
        fail_closed = await runner.get_positions_snapshot(force_refresh=True, now_ms=base_ts + 22_000)
        assert fail_closed is None
    finally:
        store.close()


def test_pure_decimal_invariant_no_float_leakage(tmp_path: Path) -> None:
    """场景 5：容差公式、安全平仓钳位与对账报告全程纯 Decimal，绝无 float 渗入。"""
    tol = compute_reconcile_tolerance(
        Decimal("100.5"),
        Decimal("0.01"),
        mark_price=Decimal("2500.25"),
    )
    assert isinstance(tol, Decimal)
    assert not isinstance(tol, float)

    ord_qty, wo_qty = compute_safe_close_qty(Decimal("1.234"), Decimal("0.567"), Decimal("0.01"))
    assert isinstance(ord_qty, Decimal) and isinstance(wo_qty, Decimal)

    vl = PersistentVirtualLedger(state_path=tmp_path / "vl_dec.json", symbol="ETH/USDT:USDT")
    vl.record_fill("RBOT", signed_qty=Decimal("2.500"), price=Decimal("2500"), symbol="ETH/USDT:USDT")
    rep = vl.reconcile_with_exchange(
        [Position(symbol="ETH/USDT:USDT", side="long", contracts=Decimal("3.000"), mark_price=Decimal("2500"))],
        symbol="ETH/USDT:USDT",
        hedge_mode=True,
        amount_step=Decimal("0.001"),
        mark_price=Decimal("2500"),
        strict_account_pause_on_drift=False,
    )
    for val in (
        rep.virtual_long_qty,
        rep.virtual_short_qty,
        rep.exchange_long_qty,
        rep.exchange_short_qty,
        rep.virtual_net_qty,
        rep.exchange_net_qty,
        rep.long_drift,
        rep.short_drift,
        rep.net_drift,
        rep.amount_step,
    ):
        assert isinstance(val, Decimal)
    for detail in rep.leg_details:
        assert isinstance(detail.virtual_qty, Decimal)
        assert isinstance(detail.exchange_qty, Decimal)
        assert isinstance(detail.diff_qty, Decimal)
        assert isinstance(detail.tolerance, Decimal)
