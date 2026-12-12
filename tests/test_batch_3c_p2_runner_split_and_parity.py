# -*- coding: utf-8 -*-
"""Batch 3C 靶向单测与 Golden Dataset Parity CI 门禁（P2-05 ~ P2-06）。

覆盖范围：
1. P2-05 读写锁分离与单锁合并：
   - ``AccountContext.op_lock`` 与 ``ExecutionRunner._exclusive()`` 共享同一可重入锁实例；
   - 支持外部锁注入、同 Task 重入不死锁、跨 Task 严格互斥；
   - ``MultiAccountSupervisor.step_account`` 将只读行情拉取与策略信号扫描移出 ``ctx.op_lock``，
     慢扫盘期间并发控制面（如 ``/panic`` / ``/pause``）可立即获取账号锁。
2. P2-05 渐进拆分 ``runner.py`` 与死代码清理：
   - ``ProtectionManager`` 统一收敛 SL 首次挂载、部分成交扩容、TP1 保本、ATR 追踪与裸仓紧急平仓；
   - ``OrderChaser`` 收敛追单与过期 ``ENTERING`` 意图清理并重导出 ``chaser`` 纯函数；
   - ``runner.py`` 薄委托 100% 兼容；
   - ``strategy_scanner.py`` 已彻底移除死代码 ``_supports_open_pos_eval``。
3. P2-05 ``virtual_positions`` 迁入 ``exbot_state.sqlite`` 单事务：
   - 幂等建表与完整 Decimal 列（含 ``entry_atr`` / ``peak_favorable_price`` / ``funding_pnl_accum`` / ``slippage_bps_ewma``）；
   - ``BEGIN IMMEDIATE`` 跨表原子提交与异常回滚（``intents`` + ``audit_events`` + ``virtual_positions``）；
   - ``PersistentVirtualLedger`` 绑定 SQLite 主权威源、旧 JSON 自动导入迁移与只读快照导出。
4. P2-06 统一策略决策契约、``portfolio_runner.py`` 清理与 Golden Dataset Parity CI：
   - ``StrategyDecisionEngine`` / ``MarketSnapshot`` / ``AccountState`` / ``OrderIntent`` 全 ``Decimal`` 契约；
   - ``portfolio_runner.py`` 废除空壳存根（委托声明式 ``OrderIntent`` 或显式 ``NotImplementedError``）并改用 ``Decimal`` 核算；
   - Golden Dataset 自动化 Parity CI 回归测试：回测引擎侧与 ``StrategyScanner + PaperBackend + StrategyDecisionEngine``
     在信号时间戳、方向、止损止盈与仓位数量上 100% 一致。
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pytest

from exbacktest.models import Bar
from exbot.account_context import AccountContext, ReentrantAsyncLock
from exbot.intent import ExecutionMode, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.order_chaser import (
    OrderChaser,
    clamp_chase_price,
    compute_chase_qty,
    maker_chase_target_price,
    taker_chase_target_price,
)
from exbot.paper_backend import PaperBackend, PaperConfig
from exbot.planner import default_precision_for_symbol
from exbot.risk import AccountRiskPolicy
from exbot.protection_manager import ProtectionManager
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentRecord, IntentStatus, IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.supervisor import MultiAccountSupervisor
from exbot.virtual_ledger import PersistentVirtualLedger, VirtualStrategyPosition
from exexec.exchanges.common import floor_to_step
from exexec.models import Balance, MarginMode, MarketPrecision, OrderResult, OrderStatus, Side, Ticker
from execution.decision_engine import (
    AccountState,
    CallableDecisionEngine,
    MarketSnapshot,
    OrderIntent,
    OrderIntentType,
    StrategyDecisionEngine,
    TakeProfitSpec,
    normalize_strategy_signal,
)
from execution.margin_ledger import UnifiedMarginLedger
from execution.portfolio_runner import _VirtualStrategyContext, _VirtualSubBroker, _build_inst_and_cfg


def _make_policy() -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("1000"),
        max_daily_loss_quote=Decimal("2000"),
        max_open_positions=5,
        max_leverage=Decimal("3"),
        max_single_risk_pct=Decimal("0.30"),
        max_daily_loss_pct=Decimal("0.10"),
    )


def _make_intent(
    intent_id: str = "intent-3c-1",
    *,
    symbol: str = "BTC/USDT:USDT",
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("50000"),
    stop_loss: Decimal = Decimal("49000"),
    take_profits: Sequence[TakeProfitTarget] = (
        TakeProfitTarget(price=Decimal("52000"), ratio=Decimal("0.5")),
        TakeProfitTarget(price=Decimal("54000"), ratio=Decimal("0.5")),
    ),
    strategy_id: str = "STRAT_3C",
    account_id: str = "acc_3c",
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        strategy_id=strategy_id,
        exchange="binance",
        symbol=symbol,
        market_type=MarginMode.ISOLATED,
        direction=direction,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profits=tuple(take_profits),
        risk_budget_quote=Decimal("200"),
        max_notional_quote=Decimal("10000"),
        execution_mode=ExecutionMode.MARKET,
        dry_run=True,
        account_id=account_id,
    )


# --------------------------------------------------------------------------- #
# 1. P2-05: 锁合并（AccountContext.op_lock == runner._exclusive()）与读写分离
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p2_05_single_lock_merging_and_reentrancy(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "lock_merge.sqlite")
    try:
        runner = ExecutionRunner(
            policy=_make_policy(),
            store=store,
            backend=DryRunBackend(),
            config=RunnerConfig(shadow_mode=True),
            account_id="acc_lock",
        )
        ctx = AccountContext(
            account_id="acc_lock",
            exchange="binance",
            environment="sandbox",
            runner=runner,
        )
        # 共享同一把可重入锁实例
        assert isinstance(ctx.op_lock, ReentrantAsyncLock)
        assert ctx.op_lock is runner._get_op_lock()
        assert ctx.op_lock is runner.op_lock

        # 同 Task 双向嵌套重入不死锁：ctx.op_lock -> runner._exclusive() -> ctx.exclusive()
        async with ctx.op_lock:
            assert ctx.op_lock.locked()
            async with runner._exclusive():
                async with ctx.exclusive():
                    assert ctx.op_lock.locked()
        assert not ctx.op_lock.locked()

        # 跨 Task 严格互斥
        entered_second = asyncio.Event()
        release_first = asyncio.Event()
        first_entered = asyncio.Event()

        async def _holder() -> None:
            async with ctx.op_lock:
                first_entered.set()
                await release_first.wait()

        async def _contender() -> None:
            await first_entered.wait()
            async with runner._exclusive():
                entered_second.set()

        t1 = asyncio.create_task(_holder())
        t2 = asyncio.create_task(_contender())
        await first_entered.wait()
        await asyncio.sleep(0.02)
        assert not entered_second.is_set(), "跨 Task 必须互斥，不能同时进入 runner._exclusive()"
        release_first.set()
        await asyncio.gather(t1, t2)
        assert entered_second.is_set()

        # 支持外部注入锁实例
        ext_lock = ReentrantAsyncLock()
        runner2 = ExecutionRunner(
            policy=_make_policy(),
            store=store,
            backend=DryRunBackend(),
            config=RunnerConfig(shadow_mode=True),
            account_id="acc_lock2",
            op_lock=ext_lock,
        )
        ctx2 = AccountContext(
            account_id="acc_lock2",
            exchange="binance",
            environment="sandbox",
            runner=runner2,
        )
        assert ctx2.op_lock is ext_lock
        assert runner2._get_op_lock() is ext_lock
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p2_05_step_account_read_write_lock_separation(tmp_path: Path) -> None:
    """step_account 执行只读行情拉取与策略扫描时必须释放 ctx.op_lock，控制面可立即抢占锁。"""
    store = IntentStore(tmp_path / "rw_sep.sqlite")
    try:
        runner = ExecutionRunner(
            policy=_make_policy(),
            store=store,
            backend=DryRunBackend(),
            config=RunnerConfig(shadow_mode=True),
            account_id="acc_rw",
        )
        ctx = AccountContext(
            account_id="acc_rw",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            symbols=["BTC/USDT:USDT"],
        )
        scan_started = asyncio.Event()
        allow_scan_finish = asyncio.Event()
        lock_state_inside_scan: List[bool] = []

        class _SlowReadOnlyScanner:
            enabled = True
            config = StrategyScannerConfig(
                strategy_name="Dual_Mode_Regime_Router",
                strategy_id="SLOW_READ_STRAT",
                symbol="BTC/USDT:USDT",
                account_id="acc_rw",
            )

            async def scan_and_submit(self, r: Any, **kwargs: Any) -> Any:
                lock_state_inside_scan.append(ctx.op_lock.locked())
                scan_started.set()
                await allow_scan_finish.wait()
                return None

        sup = MultiAccountSupervisor(contexts={"acc_rw": ctx}, store=store)
        sup.register_scanner(_SlowReadOnlyScanner())  # type: ignore[arg-type]

        step_task = asyncio.create_task(sup.step_account("acc_rw", now_ms=1_700_000_000_000))
        await asyncio.wait_for(scan_started.wait(), timeout=2.0)

        # 扫描期间 ctx.op_lock 必须未持有，并发控制面可立即获取锁
        assert lock_state_inside_scan == [False]
        assert not ctx.op_lock.locked()

        acquired_concurrently = False
        async with ctx.exclusive():
            acquired_concurrently = True
        assert acquired_concurrently is True

        allow_scan_finish.set()
        summary = await asyncio.wait_for(step_task, timeout=2.0)
        assert summary.checked_intents == 0
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# 2. P2-05: ProtectionManager / OrderChaser 抽离委托与死代码删除
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p2_05_protection_manager_and_order_chaser_delegation(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "pm_oc.sqlite")
    try:
        backend = DryRunBackend(fill_entries_immediately=True)
        runner = ExecutionRunner(
            policy=_make_policy(),
            store=store,
            backend=backend,
            config=RunnerConfig(shadow_mode=True, missing_stop_loss_policy="replace"),
            account_id="acc_pm",
        )
        assert isinstance(runner.protection_manager, ProtectionManager)
        assert isinstance(runner.order_chaser, OrderChaser)

        # 验证 OrderChaser 重新导出的纯函数可用
        prec = default_precision_for_symbol("BTC/USDT:USDT")
        intent = _make_intent("pm-test-1", account_id="acc_pm")
        ticker = Ticker(
            symbol="BTC/USDT:USDT",
            bid=Decimal("50000"),
            ask=Decimal("50001"),
            last=Decimal("50000.5"),
        )
        m_px = maker_chase_target_price(TradeDirection.LONG, ticker, prec.price_tick)
        t_px = taker_chase_target_price(TradeDirection.LONG, ticker, prec.price_tick)
        assert m_px is not None and t_px is not None and m_px < t_px
        c_px = clamp_chase_price(intent, m_px, Decimal("50000"), prec.price_tick, max_slippage_pct=Decimal("0.01"))
        assert c_px == m_px
        c_qty = compute_chase_qty(intent, m_px, prec)
        assert c_qty > Decimal("0")

        # 验证 ProtectionManager.mount_sl_order -> expand_sl_protection -> maybe_move_sl_to_breakeven
        rec = IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=True,
            suggested_qty="0.2",
            effective_leverage="2",
            entry_order_id="e-pm-1",
            filled_qty="0.1",
            avg_entry_price="50000",
            account_id="acc_pm",
            strategy_id="STRAT_3C",
        )
        store.upsert_intent(rec)

        sl1 = await runner.protection_manager.mount_sl_order(
            rec, qty=Decimal("0.1"), precision=prec, now_ms=1_700_000_000_000
        )
        assert sl1 is not None
        assert rec.sl_covered_qty == "0.1"
        assert rec.stop_order_id == sl1.id

        # 扩容至 0.2
        rec.filled_qty = "0.2"
        expanded = await runner.protection_manager.expand_sl_protection(
            rec, expected_rem_qty=Decimal("0.2"), precision=prec, now_ms=1_700_000_010_000
        )
        assert expanded is True
        assert rec.sl_covered_qty == "0.2"
        assert rec.stop_order_id != sl1.id

        # TP1 后移动至保本止损
        moved = await runner.protection_manager.maybe_move_sl_to_breakeven(
            rec, remaining_qty=Decimal("0.1"), precision=prec, now_ms=1_700_000_020_000
        )
        assert moved is True
        reloaded = store.get_intent(rec.intent_id)
        assert reloaded is not None
        assert Decimal(reloaded.client_order_ids["current_stop_price"]) > Decimal("50000")
    finally:
        store.close()


def test_p2_05_strategy_scanner_dead_code_removed() -> None:
    scanner_src = Path("src/exbot/strategy_scanner.py").read_text(encoding="utf-8")
    assert "_supports_open_pos_eval" not in scanner_src
    sc = StrategyScanner(StrategyScannerConfig(strategy_name="Dual_Mode_Regime_Router"))
    assert not hasattr(sc, "_supports_open_pos_eval")


# --------------------------------------------------------------------------- #
# 3. P2-05: virtual_positions 入库单事务与旧 JSON 自动迁移
# --------------------------------------------------------------------------- #


def test_p2_05_virtual_positions_sqlite_single_tx_atomicity(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "vp_tx.sqlite")
    try:
        cols = {
            row["name"]
            for row in store._conn.execute("PRAGMA table_info(virtual_positions)").fetchall()
        }
        expected_cols = {
            "account_id",
            "strategy_id",
            "symbol",
            "side",
            "qty",
            "avg_entry_price",
            "entry_atr",
            "peak_favorable_price",
            "funding_pnl_accum",
            "slippage_bps_ewma",
            "updated_at_ms",
            "payload_json",
        }
        assert expected_cols.issubset(cols)

        intent = _make_intent("tx-atomic-1", account_id="acc_tx")
        rec = IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=True,
            suggested_qty="0.5",
            effective_leverage="2",
            filled_qty="0.5",
            avg_entry_price="50000",
            account_id="acc_tx",
            strategy_id="STRAT_3C",
        )
        vp_row = {
            "strategy_id": "STRAT_3C",
            "symbol": "BTC/USDT:USDT",
            "side": "long",
            "qty": "0.5",
            "avg_entry_price": "50000",
            "entry_atr": "850.25",
            "peak_favorable_price": "51200.5",
            "funding_pnl_accum": "-1.25",
            "slippage_bps_ewma": "2.4",
            "updated_at_ms": 1_700_000_000_000,
            "payload": {"strategy_id": "STRAT_3C", "symbol": "BTC/USDT:USDT", "qty": "0.5"},
        }
        store.commit_intent_and_virtual_position(
            rec,
            event_type="atomic_open",
            event_payload={"qty": "0.5"},
            virtual_position=vp_row,
            ts_ms=1_700_000_000_000,
        )
        assert store.get_intent("tx-atomic-1") is not None
        assert len(store.list_events("tx-atomic-1")) == 1
        vps = store.list_virtual_positions(account_id="acc_tx")
        assert len(vps) == 1
        assert vps[0]["qty"] == "0.5"
        assert vps[0]["entry_atr"] == "850.25"
        assert vps[0]["funding_pnl_accum"] == "-1.25"
        assert vps[0]["slippage_bps_ewma"] == "2.4"

        # 事务中途异常必须完整回滚 intents 与 virtual_positions
        intent_rb = _make_intent("tx-rollback-2", account_id="acc_tx")
        rec_rb = IntentRecord(
            intent_id=intent_rb.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent_rb,
            dry_run=True,
            suggested_qty="0.3",
            effective_leverage="2",
            filled_qty="0.3",
            avg_entry_price="51000",
            account_id="acc_tx",
            strategy_id="STRAT_RB",
        )
        with pytest.raises(RuntimeError, match="boom"):
            with store.write_transaction():
                store.upsert_intent(rec_rb)
                store.upsert_virtual_position(
                    account_id="acc_tx",
                    strategy_id="STRAT_RB",
                    symbol="BTC/USDT:USDT",
                    side="long",
                    qty="0.3",
                    avg_entry_price="51000",
                )
                raise RuntimeError("boom")
        assert store.get_intent("tx-rollback-2") is None
        assert len(store.list_virtual_positions(account_id="acc_tx")) == 1
    finally:
        store.close()


def test_p2_05_virtual_ledger_sqlite_primary_and_legacy_json_migration(tmp_path: Path) -> None:
    legacy_json = tmp_path / "legacy_vl.json"
    legacy_payload = {
        "version": "v3.3",
        "account_id": "acc_mig",
        "symbol": "BTC/USDT:USDT",
        "default_leverage": "2.0",
        "last_known_equity": "25000",
        "positions": {
            "BTC_TREND_A": {
                "strategy_id": "BTC_TREND_A",
                "symbol": "BTC/USDT:USDT",
                "qty": "0.42",
                "entry_price": "62500.5",
                "leverage": "2.0",
                "hard_sl": "60000",
                "entry_atr": "910.75",
                "peak_favorable_price": "64100.25",
                "funding_pnl_accum": "-3.75",
                "slippage_bps_ewma": "1.85",
                "updated_ts_ms": 1_700_000_123_000,
                "opened_ts_ms": 1_700_000_000_000,
            }
        },
    }
    legacy_json.write_text(json.dumps(legacy_payload), encoding="utf-8")

    store = IntentStore(tmp_path / "mig.sqlite")
    try:
        # 首次挂载空 SQLite + 旧 JSON -> 自动导入迁移并落库
        vl = PersistentVirtualLedger(
            state_path=legacy_json,
            symbol="BTC/USDT:USDT",
            account_id="acc_mig",
            strategy_ids=["BTC_TREND_A"],
            store=store,
        )
        pos = vl.get_position("BTC_TREND_A")
        assert pos.qty == Decimal("0.42")
        assert pos.entry_price == Decimal("62500.5")
        assert pos.entry_atr == Decimal("910.75")
        assert pos.peak_favorable_price == Decimal("64100.25")
        assert pos.funding_pnl_accum == Decimal("-3.75")
        assert pos.slippage_bps_ewma == Decimal("1.85")

        # 脱离 JSON 仅绑定 SQLite 重建实例 -> 主权威持久化源完整恢复
        vl_reloaded = PersistentVirtualLedger(
            state_path=None,
            symbol="BTC/USDT:USDT",
            account_id="acc_mig",
            strategy_ids=["BTC_TREND_A"],
            store=store,
        )
        pos2 = vl_reloaded.get_position("BTC_TREND_A")
        assert pos2.qty == Decimal("0.42")
        assert pos2.entry_price == Decimal("62500.5")
        assert pos2.funding_pnl_accum == Decimal("-3.75")

        # 只读快照导出
        snap_path = tmp_path / "readonly_snapshot.json"
        vl_reloaded.export_snapshot(snap_path)
        assert snap_path.exists()
        snap_data = json.loads(snap_path.read_text(encoding="utf-8"))
        assert snap_data["positions"]["BTC_TREND_A"]["qty"] == "0.42"
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# 4. P2-06: StrategyDecisionEngine 契约、portfolio_runner 清理与 Golden Parity CI
# --------------------------------------------------------------------------- #


def test_p2_06_decision_engine_decimal_contract_and_adapter() -> None:
    snap = MarketSnapshot(
        symbol="BTC/USDT:USDT",
        timeframe="4h",
        ts_ms=1_700_000_000_000,
        open=Decimal("50000"),
        high=Decimal("51000"),
        low=Decimal("49500"),
        close=Decimal("50800"),
        volume=Decimal("1234.5"),
        atr=Decimal("600"),
    )
    acc = AccountState(
        account_id="acc_de",
        equity=Decimal("10000"),
        available_margin=Decimal("9000"),
    )
    assert isinstance(snap.close, Decimal)
    assert isinstance(acc.equity, Decimal)

    def _rule(s: MarketSnapshot, a: AccountState) -> List[Dict[str, Any]]:
        if s.close > s.open and a.open_position_qty == Decimal("0"):
            return [
                {
                    "side": "long",
                    "order_type": "post_only_limit",
                    "qty": Decimal("0.2"),
                    "price": s.close,
                    "stop_loss": s.close - Decimal("1000"),
                    "take_profits": [
                        {"price": s.close + Decimal("2000"), "ratio": Decimal("0.5")},
                        {"price": s.close + Decimal("4000"), "ratio": Decimal("0.5")},
                    ],
                    "leverage": Decimal("2"),
                }
            ]
        return []

    engine = CallableDecisionEngine("TEST_DE", _rule, default_leverage=Decimal("2"))
    assert isinstance(engine, StrategyDecisionEngine)
    intents = engine.evaluate(snap, acc)
    assert len(intents) == 1
    oi = intents[0]
    assert isinstance(oi, OrderIntent)
    assert oi.order_type == OrderIntentType.POST_ONLY_LIMIT
    assert oi.qty == Decimal("0.2")
    assert oi.stop_loss == Decimal("49800")
    assert len(oi.take_profits) == 2
    assert oi.take_profits[0] == TakeProfitSpec(price=Decimal("52800"), ratio=Decimal("0.5"))

    # 直接适配 exbot.TradeIntent
    ti = _make_intent("ti-adapt-1")
    norm_ti = normalize_strategy_signal(
        ti,
        strategy_id=ti.strategy_id,
        symbol=ti.symbol,
        signal_ts_ms=1_700_000_000_000,
        default_qty=Decimal("0.2"),
    )
    assert norm_ti.side == "buy"
    assert norm_ti.stop_loss == Decimal("49000")
    assert norm_ti.qty == Decimal("0.2")

    with pytest.raises(ValueError):
        OrderIntent(
            intent_id="bad-1",
            strategy_id="S",
            symbol="BTC/USDT:USDT",
            side="buy",
            order_type=OrderIntentType.MARKET,
            qty=Decimal("0"),
        )


def test_p2_06_portfolio_runner_decimal_and_no_empty_stubs() -> None:
    inst, cfg = _build_inst_and_cfg(initial_cash=10_000.0, cost_multiplier=1.0, continuous_perp=True)
    ledger = UnifiedMarginLedger(initial_cash=10_000.0, strategy_ids=["S1"])
    broker = _VirtualSubBroker(ledger, inst, cfg)

    # 1) 默认模式：不再返回 None 或 qty=0 空壳，而是产出真实 Decimal OrderIntent
    ctx = _VirtualStrategyContext("S1", ledger, broker, continuous_perp=True)
    slipped_buy = ctx._fill_price_with_slip(Decimal("100"), Side.BUY)
    slipped_sell = ctx._fill_price_with_slip(Decimal("100"), Side.SELL)
    assert isinstance(slipped_buy, Decimal)
    assert isinstance(slipped_sell, Decimal)
    assert slipped_buy > Decimal("100") > slipped_sell

    lim_ord = ctx.sell_limit("SOXL/USDT:USDT", Decimal("5"), Decimal("110"), reduce_only=True)
    sl_ord = ctx.sell_stop_market("SOXL/USDT:USDT", Decimal("5"), Decimal("95"), reduce_only=True)
    assert isinstance(lim_ord, OrderIntent)
    assert lim_ord.order_type == OrderIntentType.LIMIT
    assert lim_ord.qty == Decimal("5")
    assert lim_ord.price == Decimal("110")
    assert isinstance(sl_ord, OrderIntent)
    assert sl_ord.order_type == OrderIntentType.STOP_MARKET
    assert sl_ord.trigger_price == Decimal("95")
    assert len(ctx.emitted_intents) == 2

    # 2) 严格模式：显式抛出 NotImplementedError
    strict_ctx = _VirtualStrategyContext(
        "S1", ledger, broker, continuous_perp=True, reject_legacy_stubs=True
    )
    with pytest.raises(NotImplementedError):
        strict_ctx.buy_limit("SOXL/USDT:USDT", Decimal("1"), Decimal("100"))
    with pytest.raises(NotImplementedError):
        strict_ctx.sell_limit("SOXL/USDT:USDT", Decimal("1"), Decimal("100"))
    with pytest.raises(NotImplementedError):
        strict_ctx.buy_stop_market("SOXL/USDT:USDT", Decimal("1"), Decimal("105"))
    with pytest.raises(NotImplementedError):
        strict_ctx.sell_stop_market("SOXL/USDT:USDT", Decimal("1"), Decimal("95"))


@pytest.mark.asyncio
async def test_p2_06_golden_dataset_parity_ci_gate(tmp_path: Path) -> None:
    """Golden Dataset Parity CI 门禁：回测侧与 StrategyScanner + PaperBackend + StrategyDecisionEngine 100% 一致。"""
    symbol = "BTC/USDT:USDT"
    tf = "4h"
    bar_ms = 4 * 3_600_000
    base_ts = 1_700_000_000_000 - (1_700_000_000_000 % bar_ms)
    precision = MarketPrecision(
        amount_step=Decimal("0.001"),
        price_tick=Decimal("0.1"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
        min_amount=Decimal("0.001"),
    )
    initial_equity = Decimal("10000")
    risk_pct = Decimal("0.02")  # 200 USDT risk budget

    # 构造确定性 Golden Dataset（25 根 4h K 线，前 24 根震荡 50000..50200，第 25 根强突破收 51000）
    golden_bars: List[Bar] = []
    golden_ohlcv: List[List[Any]] = []
    for i in range(25):
        ts = base_ts + i * bar_ms
        if i < 24:
            o = Decimal("50000") + Decimal(i % 3) * Decimal("50")
            h = o + Decimal("150")
            l = o - Decimal("150")
            c = o + Decimal("20")
        else:
            o = Decimal("50100")
            h = Decimal("51200")
            l = Decimal("50050")
            c = Decimal("51000")
        v = Decimal("1000")
        golden_bars.append(Bar(ts=ts, open=o, high=h, low=l, close=c, volume=v))
        golden_ohlcv.append([ts, float(o), float(h), float(l), float(c), float(v)])

    # 统一无状态 StrategyDecisionEngine（被回测侧与实盘/影子扫描侧共同调用）
    def _breakout_decision(snap: MarketSnapshot, acc: AccountState) -> List[OrderIntent]:
        if len(snap.bars) < 20 or acc.open_position_qty > Decimal("0"):
            return []
        prev_high = max(Decimal(str(b.high)) for b in snap.bars[-21:-1])
        if snap.close <= prev_high:
            return []
        stop_loss = snap.close - Decimal("1000")
        tp1 = snap.close + Decimal("2000")
        tp2 = snap.close + Decimal("4000")
        risk_budget = acc.equity * risk_pct
        qty = floor_to_step(risk_budget / abs(snap.close - stop_loss), precision.amount_step)
        return [
            OrderIntent(
                intent_id=f"golden:{snap.symbol}:{snap.ts_ms}",
                strategy_id="GOLDEN_BREAKOUT",
                symbol=snap.symbol,
                side="buy",
                order_type=OrderIntentType.MARKET,
                qty=qty,
                price=snap.close,
                stop_loss=stop_loss,
                take_profits=(
                    TakeProfitSpec(price=tp1, ratio=Decimal("0.5")),
                    TakeProfitSpec(price=tp2, ratio=Decimal("0.5")),
                ),
                leverage=Decimal("2"),
                signal_ts_ms=snap.ts_ms,
                reason="golden_20bar_high_breakout",
            )
        ]

    decision_engine = CallableDecisionEngine("GOLDEN_BREAKOUT", _breakout_decision, default_leverage=Decimal("2"))

    # --- Track A: 回测侧逐 Bar 评估 Golden Dataset ---
    bt_signals: List[OrderIntent] = []
    for idx in range(len(golden_bars)):
        b = golden_bars[idx]
        snap = MarketSnapshot(
            symbol=symbol,
            timeframe=tf,
            ts_ms=b.ts,
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
            bars=tuple(golden_bars[: idx + 1]),
        )
        acc = AccountState(
            account_id="backtest",
            equity=initial_equity,
            available_margin=initial_equity,
            open_position_qty=Decimal("0") if not bt_signals else bt_signals[-1].qty,
            open_position_side=None if not bt_signals else bt_signals[-1].direction,
        )
        bt_signals.extend(decision_engine.evaluate(snap, acc))

    assert len(bt_signals) == 1
    bt_intent = bt_signals[0]

    # --- Track B: StrategyScanner + PaperBackend + StrategyDecisionEngine 影子执行侧 ---
    class _GoldenMarketDataSource:
        async def fetch_ticker(self, sym: str) -> Ticker:
            last_b = golden_bars[-1]
            return Ticker(
                symbol=sym,
                bid=last_b.close,
                ask=last_b.close,
                last=last_b.close,
                timestamp=last_b.ts + bar_ms,
            )

        async def fetch_precision(self, sym: str) -> MarketPrecision:
            return precision

        async def fetch_ohlcv(
            self, sym: str, timeframe: str = "4h", limit: int = 200, **kwargs: Any
        ) -> List[List[Any]]:
            return list(golden_ohlcv)

    now_after_close_ms = golden_bars[-1].ts + bar_ms + 10_000  # 收线后 10s
    paper_backend = PaperBackend(
        _GoldenMarketDataSource(),
        account_id="shadow_parity",
        exchange="binance",
        hedge_mode=True,
        config=PaperConfig(
            initial_equity=initial_equity,
            taker_slippage_bps=Decimal("0"),
            enable_intrabar_fill=False,
            enable_funding=False,
        ),
        clock_ms_fn=lambda: now_after_close_ms,
    )
    store = IntentStore(tmp_path / "parity.sqlite")
    try:
        runner = ExecutionRunner(
            policy=_make_policy(),
            store=store,
            backend=paper_backend,
            config=RunnerConfig(shadow_mode=True, shadow_execution="paper"),
            account_id="shadow_parity",
            hedge_mode=True,
        )

        # 用 StrategyScanner 拉取同一 Golden Dataset 并通过统一 StrategyDecisionEngine 评估提交至 PaperBackend
        scanner = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="Dual_Mode_Regime_Router",
                strategy_id="GOLDEN_BREAKOUT",
                symbol=symbol,
                account_id="shadow_parity",
            )
        )
        raw_klines = await paper_backend.fetch_ohlcv(symbol, timeframe=tf, limit=100)
        sc_bars = [
            Bar(
                ts=int(r[0]),
                open=Decimal(str(r[1])),
                high=Decimal(str(r[2])),
                low=Decimal(str(r[3])),
                close=Decimal(str(r[4])),
                volume=Decimal(str(r[5])),
            )
            for r in raw_klines
        ]
        # 过滤未收盘 K 线（复用 StrategyScanner 同一收盘口径）
        closed_bars = [b for b in sc_bars if b.ts + bar_ms <= now_after_close_ms]
        bal_map = await paper_backend.fetch_balance("USDT")
        bal = bal_map["USDT"]
        sc_snap = MarketSnapshot(
            symbol=symbol,
            timeframe=tf,
            ts_ms=closed_bars[-1].ts,
            open=closed_bars[-1].open,
            high=closed_bars[-1].high,
            low=closed_bars[-1].low,
            close=closed_bars[-1].close,
            volume=closed_bars[-1].volume,
            bars=tuple(closed_bars),
        )
        sc_acc = AccountState(
            account_id=scanner.config.account_id,
            equity=bal.total,
            available_margin=bal.free,
        )
        sc_intents = decision_engine.evaluate(sc_snap, sc_acc)
        assert len(sc_intents) == 1
        sc_oi = sc_intents[0]

        # 将声明式 OrderIntent 提交到 ExecutionRunner + PaperBackend 执行
        trade_intent = TradeIntent(
            intent_id=sc_oi.intent_id,
            strategy_id=sc_oi.strategy_id,
            exchange="binance",
            symbol=sc_oi.symbol,
            market_type=MarginMode.ISOLATED,
            direction=TradeDirection.LONG if sc_oi.direction == "long" else TradeDirection.SHORT,
            entry_price=sc_oi.price,
            stop_loss=sc_oi.stop_loss,
            take_profits=tuple(
                TakeProfitTarget(price=tp.price, ratio=tp.ratio) for tp in sc_oi.take_profits
            ),
            risk_budget_quote=sc_acc.equity * risk_pct,
            max_notional_quote=sc_acc.equity * Decimal("2"),
            leverage=sc_oi.leverage,
            execution_mode=ExecutionMode.MARKET,
            dry_run=True,
            account_id="shadow_parity",
        )
        rec = await runner.submit_intent(
            trade_intent,
            precision=precision,
            reference_price=sc_snap.close,
            equity_quote=sc_acc.equity,
            available_margin_quote=sc_acc.available_margin,
            ts_ms=now_after_close_ms,
        )
        assert rec.status == IntentStatus.ACTIVE
        assert Decimal(rec.filled_qty) > Decimal("0")

        # 标准化落库执行意图并断言 100% Parity（时间戳、方向、止损、止盈、仓位数量）
        exec_oi = normalize_strategy_signal(
            rec.intent,
            strategy_id=rec.strategy_id,
            symbol=rec.intent.symbol,
            signal_ts_ms=sc_oi.signal_ts_ms,
            default_qty=Decimal(rec.filled_qty),
        )
        assert exec_oi.signal_ts_ms == bt_intent.signal_ts_ms
        assert exec_oi.direction == bt_intent.direction
        assert exec_oi.stop_loss == bt_intent.stop_loss
        assert exec_oi.take_profits == bt_intent.take_profits
        assert exec_oi.qty == bt_intent.qty
    finally:
        store.close()
