# -*- coding: utf-8 -*-
"""验收回归测试：虚拟子账本漂移 + 同策略重复进场（2026-12-11 生产事故 D1/D2/D3/D4）。

覆盖 4 个框架级缺陷的确定性离线验收：
1. D1: 持仓检测不再受 evaluate_open_position 能力门控；BBSS_C1 及无 evaluate_open_position
       的策略在账本已有持仓或 store 有在途意图时，均返回 already_in_position / exit_pending
       且绝不调用 generate_entry；SOXLBaseStrategy 默认提供保守 HOLD 实现。
2. D2: _sync_virtual_ledger_open 遇到账本已有不同 intent_id 的开仓时，绝不静默丢弃，
       而是记录 ledger_intent_conflict 审计事件、立即 pause()、推送告警，且不破坏原仓记录。
3. D3: 同一 (account_id, symbol, canonical_strategy_id) 仅允许 1 条非终态意图，
       同策略第二条意图在 submit_intent 阶段被拒，不同策略与平仓后再开仓不受影响。
4. D4: hedge_mode=False 下 planner / runner / BinanceAdapter 统一不发送 positionSide
       且保留 reduceOnly=True；hedge_mode=True 保持透传 positionSide 且禁传 reduceOnly。
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from exbot.intent import ExecutionMode, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.planner import build_execution_plan, resolve_order_position_side
from exbot.risk import AccountRiskPolicy, RiskCheckResult
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentRecord, IntentStatus, IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig, _strategy_registry
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.exchanges.base import Secrets
from exexec.exchanges.binance import BinanceAdapter
from exexec.models import MarginMode, MarketPrecision, OrderRequest, Side


def _soxl_precision() -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.01"),
        amount_step=Decimal("0.01"),
        min_amount=Decimal("0.01"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )


def _make_intent(
    intent_id: str,
    *,
    account_id: str = "bn_sub_trackc",
    symbol: str = "SOXL/USDT:USDT",
    strategy_id: Optional[str] = "BBSS_C1_4hEMA50_Gate",
    direction: TradeDirection = TradeDirection.SHORT,
    entry_price: Decimal = Decimal("30.00"),
    stop_loss: Decimal = Decimal("32.50"),
    tp_price: Decimal = Decimal("24.00"),
    position_side: Optional[str] = None,
    dry_run: bool = True,
) -> TradeIntent:
    if direction == TradeDirection.LONG:
        stop_loss = Decimal("28.00")
        tp_price = Decimal("34.00")
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol=symbol,
        direction=direction,
        market_type=MarginMode.CROSS,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profits=(TakeProfitTarget(price=tp_price, ratio=Decimal("1")),),
        risk_budget_quote=Decimal("10"),
        max_notional_quote=Decimal("100"),
        leverage=Decimal("1"),
        account_id=account_id,
        strategy_id=strategy_id,
        position_side=position_side,
        dry_run=dry_run,
    )


def _make_ohlcv_rows(
    *,
    end_ts_ms: int,
    tf_ms: int = 1_800_000,
    count: int = 120,
    base_px: float = 30.0,
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    start_ts = end_ts_ms - count * tf_ms
    for i in range(count):
        ts = start_ts + i * tf_ms
        o = base_px + (i % 5) * 0.05
        h = o + 0.30
        l = o - 0.30
        c = o + 0.10
        rows.append([ts, o, h, l, c, 1000.0])
    return rows


class _CaptureNotifier:
    def __init__(self) -> None:
        self.events: List[tuple[str, str, Dict[str, Any]]] = []

    async def notify(self, event_type: str, title: str, details: Dict[str, Any]) -> None:
        self.events.append((event_type, title, dict(details)))


class _MockCcxtBinanceOneWay:
    def __init__(self, *, dual_side_position: bool = False) -> None:
        self.dual_side_position = dual_side_position
        self.markets = {
            "SOXL/USDT:USDT": {
                "symbol": "SOXL/USDT:USDT",
                "type": "swap",
                "linear": True,
                "contract": True,
                "contractSize": 1,
                "precision": {"price": 0.01, "amount": 0.01},
                "limits": {"amount": {"min": 0.01}, "cost": {"min": 5}},
            }
        }
        self.created_orders: List[Dict[str, Any]] = []
        self._seq = 0
        self.logger = SimpleNamespace(handlers=[], filters=[], addFilter=lambda f: None)

    async def load_markets(self) -> Dict[str, Any]:
        return self.markets

    def market(self, symbol: str) -> Dict[str, Any]:
        return self.markets[symbol]

    def price_to_precision(self, symbol: str, price: Any) -> str:
        return f"{Decimal(str(price)):.2f}"

    def amount_to_precision(self, symbol: str, amount: Any) -> str:
        return f"{Decimal(str(amount)):.2f}"

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: str,
        price: Optional[str],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._seq += 1
        rec = {
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": amount,
            "price": price,
            "params": dict(params or {}),
        }
        self.created_orders.append(rec)
        return {
            "id": f"ord-{self._seq}",
            "clientOrderId": (params or {}).get("clientOrderId"),
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "status": "open",
            "price": float(price) if price is not None else 30.0,
            "amount": float(amount),
            "filled": 0.0,
            "timestamp": 1_796_950_000_000,
        }


# ---------------------------------------------------------------------------
# D1: 持仓发现不再被 evaluate_open_position 门控 + SOXLBaseStrategy 默认保守 HOLD
# ---------------------------------------------------------------------------


def test_d1_all_soxl_strategies_inherit_evaluate_open_position() -> None:
    """所有 SOXL 策略均具备 evaluate_open_position，不再因基类缺失而漏检。"""
    reg = _strategy_registry()
    for name, entry in reg.items():
        factory = entry["factory"]
        assert hasattr(factory, "evaluate_open_position"), f"{name} missing evaluate_open_position"
    from strategies.soxl_paradigms import MTF_SR_Flow_Reversal
    assert hasattr(MTF_SR_Flow_Reversal, "evaluate_open_position")


@pytest.mark.asyncio
async def test_d1_bbss_c1_with_open_ledger_position_returns_already_in_position(
    tmp_path: Path,
) -> None:
    """复现生产事故：BBSS_C1 账本已有 -0.77 空仓时，扫盘必须返回 already_in_position 且不发新单。"""
    store = IntentStore(str(tmp_path / "state.sqlite"))
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "virtual_ledger.json"),
        symbol="SOXL/USDT:USDT",
    )
    ledger.record_fill(
        "BBSS_C1",
        signed_qty=Decimal("-0.77"),
        price=Decimal("30.73"),
        symbol="SOXL/USDT:USDT",
        leverage=Decimal("1"),
        hard_sl=Decimal("33.73"),
        intent_id="auto-bbss-1796936400000",
        ts_ms=1_796_936_433_000,
        persist=True,
    )

    backend = DryRunBackend()
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(max_single_risk_quote=Decimal("100"), max_daily_loss_quote=Decimal("1000"), max_open_positions=3),
        store=store,
        backend=backend,
        config=RunnerConfig(shadow_mode=False),
        account_id="bn_sub_trackc",
        hedge_mode=False,
        virtual_ledger=ledger,
    )

    now_ms = 1_796_947_230_000
    rows_30m = _make_ohlcv_rows(end_ts_ms=now_ms, tf_ms=1_800_000, count=120)
    rows_4h = _make_ohlcv_rows(end_ts_ms=now_ms, tf_ms=14_400_000, count=80)

    def _ohlcv_fn(symbol: str, tf: str, limit: int) -> List[List[Any]]:
        return rows_4h[-limit:] if tf == "4h" else rows_30m[-limit:]

    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="BBSS_C1_4hEMA50_Gate",
            symbol="SOXL/USDT:USDT",
            account_id="bn_sub_trackc",
            live=False,
            scan_interval_sec=1.0,
            bar_close_align_enabled=False,
        ),
        ohlcv_fn=_ohlcv_fn,
        balance_fn=lambda asset: Decimal("100"),
        virtual_ledger=ledger,
    )

    # 验证即使策略 generate_entry 会发信号，也绝不会被调用
    gen_called = False

    class _SpyBBSS:
        def generate_entry(self, ctx: Any, bar: Any, snap: Any) -> Any:
            nonlocal gen_called
            gen_called = True
            raise AssertionError("generate_entry must NOT be called when open_pos exists")

        def evaluate_open_position(self, ctx: Any, bar: Any, snap: Any, pos: Any) -> Any:
            from strategies.soxl_common import PositionAction

            return PositionAction(action="HOLD", reason="default_hold_open_position")

    scanner._factory = lambda feed, **kw: _SpyBBSS()
    res = await scanner.scan_and_submit(
        runner,
        now_ms=now_ms,
        default_precision=_soxl_precision(),
    )

    assert res.status == "already_in_position"
    assert res.intent_id == "auto-bbss-1796936400000"
    assert not gen_called
    assert store.list_non_terminal_intents() == []


@pytest.mark.asyncio
async def test_d1_strategy_without_evaluate_open_position_still_blocks_and_holds(
    tmp_path: Path,
) -> None:
    """即使新策略完全未实现 evaluate_open_position，持仓发现仍生效并 fail-closed 返回 HOLD。"""
    store = IntentStore(str(tmp_path / "state.sqlite"))
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "virtual_ledger.json"),
        symbol="SOXL/USDT:USDT",
    )
    existing_intent = _make_intent("auto-noeval-1", strategy_id="BBSS_C1_4hEMA50_Gate")
    store.upsert_intent(
        IntentRecord(
            intent_id=existing_intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=existing_intent,
            dry_run=True,
            suggested_qty="0.77",
            filled_qty="0.77",
            avg_entry_price="30.73",
            effective_leverage="1",
            created_ts_ms=1_796_936_400_000,
            updated_ts_ms=1_796_936_433_000,
            account_id="bn_sub_trackc",
            strategy_id="BBSS_C1_4hEMA50_Gate",
        )
    )

    backend = DryRunBackend()
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(max_single_risk_quote=Decimal("100"), max_daily_loss_quote=Decimal("1000"), max_open_positions=3),
        store=store,
        backend=backend,
        config=RunnerConfig(shadow_mode=False),
        account_id="bn_sub_trackc",
        hedge_mode=False,
        virtual_ledger=ledger,
    )

    now_ms = 1_796_947_230_000
    rows_30m = _make_ohlcv_rows(end_ts_ms=now_ms, tf_ms=1_800_000, count=120)
    rows_4h = _make_ohlcv_rows(end_ts_ms=now_ms, tf_ms=14_400_000, count=80)

    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="BBSS_C1_4hEMA50_Gate",
            symbol="SOXL/USDT:USDT",
            account_id="bn_sub_trackc",
            live=False,
            scan_interval_sec=1.0,
            bar_close_align_enabled=False,
        ),
        ohlcv_fn=lambda sym, tf, limit: rows_4h[-limit:] if tf == "4h" else rows_30m[-limit:],
        balance_fn=lambda asset: Decimal("100"),
        virtual_ledger=ledger,
    )

    class _NoEvalStrategy:
        def generate_entry(self, ctx: Any, bar: Any, snap: Any) -> Any:
            raise AssertionError("generate_entry must NOT be called when store has ACTIVE intent")

    # 显式模拟旧缺陷：_supports_open_pos_eval=False 且策略无 evaluate_open_position 方法
    scanner._factory = lambda feed, **kw: _NoEvalStrategy()
    scanner._supports_open_pos_eval = False

    res = await scanner.scan_and_submit(
        runner,
        now_ms=now_ms,
        default_precision=_soxl_precision(),
    )

    assert res.status == "already_in_position"
    assert res.detail == "open_position_no_evaluator"
    assert res.intent_id == "auto-noeval-1"
    events = store.list_events("auto-noeval-1")
    assert any(ev["event_type"] == "open_position_no_evaluator_hold" for ev in events)


@pytest.mark.asyncio
async def test_d1_closing_intent_blocks_even_without_evaluate_open_position(
    tmp_path: Path,
) -> None:
    """即使 _supports_open_pos_eval=False，在途 CLOSING 意图也必须拦截为 exit_pending。"""
    store = IntentStore(str(tmp_path / "state.sqlite"))
    closing_intent = _make_intent("auto-closing-1", strategy_id="BBSS_C1_4hEMA50_Gate")
    store.upsert_intent(
        IntentRecord(
            intent_id=closing_intent.intent_id,
            status=IntentStatus.CLOSING,
            intent=closing_intent,
            dry_run=True,
            suggested_qty="0.77",
            filled_qty="0.77",
            effective_leverage="1",
            created_ts_ms=1_796_936_400_000,
            updated_ts_ms=1_796_936_500_000,
            account_id="bn_sub_trackc",
            strategy_id="BBSS_C1_4hEMA50_Gate",
        )
    )
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(max_single_risk_quote=Decimal("100"), max_daily_loss_quote=Decimal("1000"), max_open_positions=3),
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(shadow_mode=False),
        account_id="bn_sub_trackc",
        hedge_mode=False,
    )
    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="BBSS_C1_4hEMA50_Gate",
            symbol="SOXL/USDT:USDT",
            account_id="bn_sub_trackc",
            live=False,
            scan_interval_sec=1.0,
            bar_close_align_enabled=False,
        ),
        ohlcv_fn=lambda sym, tf, limit: [],
        balance_fn=lambda asset: Decimal("100"),
    )
    scanner._supports_open_pos_eval = False

    res = await scanner.scan_and_submit(runner, now_ms=1_796_947_230_000)
    assert res.status == "exit_pending"
    assert res.detail == "intent_closing_in_flight"
    assert res.intent_id == "auto-closing-1"


# ---------------------------------------------------------------------------
# D2: 账本意图冲突绝不静默丢弃 -> audit event + pause + Telegram 通知
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d2_virtual_ledger_intent_conflict_pauses_and_emits_audit_and_notify(
    tmp_path: Path,
) -> None:
    """账本持仓属于 intent A，intent B 成交同步时，必须 fail-closed 暂停并留痕告警。"""
    store = IntentStore(str(tmp_path / "state.sqlite"))
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "virtual_ledger.json"),
        symbol="SOXL/USDT:USDT",
    )
    ledger.record_fill(
        "BBSS_C1",
        signed_qty=Decimal("-0.77"),
        price=Decimal("30.73"),
        symbol="SOXL/USDT:USDT",
        leverage=Decimal("1"),
        hard_sl=Decimal("33.73"),
        intent_id="intent-A",
        ts_ms=1_796_936_433_000,
        persist=True,
    )

    notifier = _CaptureNotifier()
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(max_single_risk_quote=Decimal("100"), max_daily_loss_quote=Decimal("1000"), max_open_positions=3),
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(shadow_mode=False),
        account_id="bn_sub_trackc",
        hedge_mode=False,
        virtual_ledger=ledger,
        notifier=notifier,
    )

    intent_b = _make_intent("intent-B", strategy_id="BBSS_C1_4hEMA50_Gate")
    rec_b = IntentRecord(
        intent_id=intent_b.intent_id,
        status=IntentStatus.ACTIVE,
        intent=intent_b,
        dry_run=True,
        suggested_qty="0.95",
        filled_qty="0.95",
        avg_entry_price="30.23",
        effective_leverage="1",
        created_ts_ms=1_796_947_200_000,
        updated_ts_ms=1_796_947_300_000,
        account_id="bn_sub_trackc",
        strategy_id="BBSS_C1_4hEMA50_Gate",
    )
    store.upsert_intent(rec_b)

    assert not runner.paused
    await runner._sync_virtual_ledger_open(
        rec_b,
        open_qty=Decimal("0.95"),
        entry_price=Decimal("30.23"),
        ts_ms=1_796_947_300_000,
    )

    # 1. 必须立即暂停
    assert runner.paused is True
    # 2. 原账本记录未被静默覆盖
    pos = ledger.get_position("BBSS_C1", symbol="SOXL/USDT:USDT")
    assert pos.intent_id == "intent-A"
    assert pos.qty == Decimal("-0.77")
    # 3. 审计事件完整落库
    conflict_events = [
        ev for ev in store.list_events("intent-B") if ev["event_type"] == "ledger_intent_conflict"
    ]
    assert len(conflict_events) == 1
    payload = conflict_events[0]["payload"]
    assert payload["existing_intent_id"] == "intent-A"
    assert payload["incoming_intent_id"] == "intent-B"
    assert payload["existing_qty"] == "-0.77"
    assert payload["incoming_qty"] == "-0.95"
    pause_events = [
        ev for ev in store.list_events("__runner__") if ev["event_type"] == "runner_paused"
    ]
    assert len(pause_events) == 1
    assert "ledger_intent_conflict" in pause_events[0]["payload"]["reason"]
    # 4. Telegram 告警触发
    assert any(ev_type == "ledger_intent_conflict" for ev_type, _, _ in notifier.events)


# ---------------------------------------------------------------------------
# D3: 策略级单仓互斥（同一 account_id + symbol + canonical_strategy_id 限 1 条非终态）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d3_strategy_mutex_rejects_second_non_terminal_intent(tmp_path: Path) -> None:
    """账号配额 max_open_positions=3 下，同策略第二条非终态意图必须被拒，不同策略与平仓后放行。"""
    store = IntentStore(str(tmp_path / "state.sqlite"))
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "virtual_ledger.json"),
        symbol="SOXL/USDT:USDT",
    )
    notifier = _CaptureNotifier()
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(max_single_risk_quote=Decimal("100"), max_daily_loss_quote=Decimal("1000"), max_open_positions=3),
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(shadow_mode=False),
        account_id="bn_sub_trackc",
        hedge_mode=False,
        virtual_ledger=ledger,
        notifier=notifier,
    )
    prec = _soxl_precision()

    # 第 1 条 BBSS_C1 意图正常提交
    i1 = _make_intent("bbss-1", strategy_id="BBSS_C1_4hEMA50_Gate")
    r1 = await runner.submit_intent(
        i1,
        precision=prec,
        reference_price=Decimal("30.00"),
        ts_ms=1_796_936_400_000,
        equity_quote=Decimal("100"),
    )
    assert r1.status in (IntentStatus.ENTERING, IntentStatus.ACTIVE)

    # 第 2 条同策略意图（即使使用短别名 BBSS_C1）必须被策略互斥拦截
    i2 = _make_intent("bbss-2", strategy_id="BBSS_C1")
    r2 = await runner.submit_intent(
        i2,
        precision=prec,
        reference_price=Decimal("29.90"),
        ts_ms=1_796_947_200_000,
        equity_quote=Decimal("100"),
    )
    assert r2.status == IntentStatus.REJECTED
    assert r2.reject_reason is not None
    assert "strategy_active_intent_exists" in r2.reject_reason
    assert "bbss-1" in r2.reject_reason
    ev2 = [ev for ev in store.list_events("bbss-2") if ev["event_type"] == "rejected"]
    assert any(ev["payload"].get("stage") == "strategy_mutex" for ev in ev2)

    # 不同策略（BMOM_B2）在同一账号/标的下仍受账号级 max_open_positions=3 配额放行
    i_other = _make_intent(
        "bmom-1",
        strategy_id="BMOM_B2_Session_ORB_1h",
        direction=TradeDirection.LONG,
    )
    r_other = await runner.submit_intent(
        i_other,
        precision=prec,
        reference_price=Decimal("30.00"),
        ts_ms=1_796_947_300_000,
        equity_quote=Decimal("100"),
    )
    assert r_other.status in (IntentStatus.ENTERING, IntentStatus.ACTIVE)

    # 当 bbss-1 终态关闭且账本归零后，同策略新意图 bbss-3 允许再次提交
    r1.status = IntentStatus.CLOSED
    store.upsert_intent(r1)
    ledger.close_position("BBSS_C1", symbol="SOXL/USDT:USDT", ts_ms=1_796_948_000_000, persist=True)

    i3 = _make_intent("bbss-3", strategy_id="BBSS_C1_4hEMA50_Gate")
    r3 = await runner.submit_intent(
        i3,
        precision=prec,
        reference_price=Decimal("29.80"),
        ts_ms=1_796_949_000_000,
        equity_quote=Decimal("100"),
    )
    assert r3.status in (IntentStatus.ENTERING, IntentStatus.ACTIVE)


@pytest.mark.asyncio
async def test_d3_strategy_mutex_blocks_when_ledger_still_open_without_store_intent(
    tmp_path: Path,
) -> None:
    """即使 store 中无在途意图，只要 virtual_ledger 仍记录同策略开仓，submit_intent 也必须拒绝。"""
    store = IntentStore(str(tmp_path / "state.sqlite"))
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "virtual_ledger.json"),
        symbol="SOXL/USDT:USDT",
    )
    ledger.record_fill(
        "BBSS_C1",
        signed_qty=Decimal("-0.77"),
        price=Decimal("30.73"),
        symbol="SOXL/USDT:USDT",
        intent_id="old-intent-1",
        ts_ms=1_796_936_433_000,
        persist=True,
    )
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(max_single_risk_quote=Decimal("100"), max_daily_loss_quote=Decimal("1000"), max_open_positions=3),
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(shadow_mode=False),
        account_id="bn_sub_trackc",
        hedge_mode=False,
        virtual_ledger=ledger,
    )
    i_new = _make_intent("bbss-orphan-check", strategy_id="BBSS_C1_4hEMA50_Gate")
    rec = await runner.submit_intent(
        i_new,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=1_796_947_200_000,
        equity_quote=Decimal("100"),
    )
    assert rec.status == IntentStatus.REJECTED
    assert rec.reject_reason is not None
    assert "strategy_open_position_exists" in rec.reject_reason


# ---------------------------------------------------------------------------
# D4: positionSide 严格受 hedge_mode 门控，单向模式绝不下发 positionSide
# ---------------------------------------------------------------------------


def test_d4_resolve_order_position_side_and_planner_and_runner_unified(tmp_path: Path) -> None:
    """hedge_mode=False 且 intent.position_side='short' 时，planner 与 runner 均返回 None。"""
    intent = _make_intent("d4-oneway-1", position_side="short")
    assert intent.position_side == "short"

    # 1. 单一真源函数
    assert resolve_order_position_side(intent, hedge_mode=False) is None
    assert resolve_order_position_side(intent, hedge_mode=True) == "SHORT"

    # 2. planner 生成的全部订单（entry / SL / TP）
    risk_res = RiskCheckResult(
        approved=True,
        quantized_entry=Decimal("30.00"),
        quantized_stop_loss=Decimal("32.50"),
        suggested_qty=Decimal("1.00"),
        estimated_notional=Decimal("30.00"),
        estimated_max_loss=Decimal("2.50"),
        effective_leverage=Decimal("1"),
    )
    plan_ow = build_execution_plan(
        intent,
        risk_res,
        _soxl_precision(),
        hedge_mode=False,
    )
    ow_orders = list(plan_ow.entry_orders) + ([plan_ow.stop_loss_order] if plan_ow.stop_loss_order else []) + list(plan_ow.take_profit_orders)
    assert ow_orders and all(o.position_side is None for o in ow_orders)

    plan_hm = build_execution_plan(
        intent,
        risk_res,
        _soxl_precision(),
        hedge_mode=True,
    )
    hm_orders = list(plan_hm.entry_orders) + ([plan_hm.stop_loss_order] if plan_hm.stop_loss_order else []) + list(plan_hm.take_profit_orders)
    assert hm_orders and all(o.position_side == "SHORT" for o in hm_orders)

    # 3. runner._effective_position_side 统一口径
    store = IntentStore(str(tmp_path / "state.sqlite"))
    pol = AccountRiskPolicy(max_single_risk_quote=Decimal("100"), max_daily_loss_quote=Decimal("1000"), max_open_positions=3)
    runner_ow = ExecutionRunner(
        policy=pol,
        store=store,
        backend=DryRunBackend(),
        hedge_mode=False,
    )
    runner_hm = ExecutionRunner(
        policy=pol,
        store=store,
        backend=DryRunBackend(),
        hedge_mode=True,
    )
    assert runner_ow._effective_position_side(intent) is None
    assert runner_hm._effective_position_side(intent) == "SHORT"


@pytest.mark.asyncio
async def test_d4_binance_adapter_oneway_strips_position_side_and_keeps_reduce_only() -> None:
    """BinanceAdapter(hedge_mode=False) 收到 position_side='SHORT' 时，严禁下发 positionSide 且保留 reduceOnly。"""
    mock_ex = _MockCcxtBinanceOneWay(dual_side_position=False)
    ex_cfg = SimpleNamespace(
        id="binance",
        enabled=True,
        exchange_type="binance",
        timeout_ms=10_000,
        rate_limit_ms=50,
        default_type="swap",
        margin_mode=MarginMode.CROSS,
        leverage=1,
        hedge_mode=False,
        allow_position_mode_switch=False,
    )
    adapter = BinanceAdapter(ex_cfg, Secrets(api_key="k", secret="s"))  # type: ignore[arg-type]
    adapter._ex = mock_ex
    adapter._markets_loaded = True

    # 1. limit entry
    await adapter.create_order(
        OrderRequest(
            symbol="SOXL/USDT:USDT",
            side=Side.SELL,
            price=Decimal("30.00"),
            qty=Decimal("1.00"),
            post_only=False,
            reduce_only=False,
            position_side="SHORT",
            client_id="d4-ow-1",
        )
    )
    # 2. limit reduce-only TP
    await adapter.create_order(
        OrderRequest(
            symbol="SOXL/USDT:USDT",
            side=Side.BUY,
            price=Decimal("24.00"),
            qty=Decimal("1.00"),
            post_only=False,
            reduce_only=True,
            position_side="SHORT",
            client_id="d4-ow-2",
        )
    )
    # 3. market reduce-only close
    await adapter.create_market_order(
        "SOXL/USDT:USDT",
        Side.BUY,
        Decimal("1.00"),
        reduce_only=True,
        position_side="SHORT",
        client_id="d4-ow-3",
    )
    # 4. stop_limit reduce-only SL
    await adapter.create_stop_limit_order(
        "SOXL/USDT:USDT",
        Side.BUY,
        Decimal("1.00"),
        Decimal("32.41"),
        Decimal("32.54"),
        reduce_only=True,
        position_side="SHORT",
        client_id="d4-ow-4",
    )
    # 5. stop_market reduce-only SL
    await adapter.create_stop_market_order(
        "SOXL/USDT:USDT",
        Side.BUY,
        Decimal("1.00"),
        Decimal("32.41"),
        reduce_only=True,
        position_side="SHORT",
        client_id="d4-ow-5",
    )

    assert len(mock_ex.created_orders) == 5
    for idx, rec in enumerate(mock_ex.created_orders):
        params = rec["params"]
        assert "positionSide" not in params, f"order #{idx} leaked positionSide: {params}"
        if idx == 0:
            assert "reduceOnly" not in params
        else:
            assert params.get("reduceOnly") is True, f"order #{idx} lost reduceOnly: {params}"


@pytest.mark.asyncio
async def test_d2_virtual_ledger_close_mismatch_records_audit_event(tmp_path: Path) -> None:
    """账本属于 intent-A 时，intent-B 触发 _sync_virtual_ledger_close 不误平 A 且记录审计事件。"""
    store = IntentStore(str(tmp_path / "state.sqlite"))
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "virtual_ledger.json"),
        symbol="SOXL/USDT:USDT",
    )
    ledger.record_fill(
        "BBSS_C1",
        signed_qty=Decimal("-0.77"),
        price=Decimal("30.73"),
        symbol="SOXL/USDT:USDT",
        intent_id="intent-A",
        ts_ms=1_796_936_433_000,
        persist=True,
    )
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(
            max_single_risk_quote=Decimal("100"),
            max_daily_loss_quote=Decimal("1000"),
            max_open_positions=3,
        ),
        store=store,
        backend=DryRunBackend(),
        account_id="bn_sub_trackc",
        hedge_mode=False,
        virtual_ledger=ledger,
    )
    intent_b = _make_intent("intent-B-close", strategy_id="BBSS_C1_4hEMA50_Gate")
    rec_b = IntentRecord(
        intent_id=intent_b.intent_id,
        status=IntentStatus.CLOSED,
        intent=intent_b,
        dry_run=True,
        suggested_qty="0.95",
        filled_qty="0.95",
        effective_leverage="1",
        created_ts_ms=1_796_947_200_000,
        updated_ts_ms=1_796_947_300_000,
        account_id="bn_sub_trackc",
        strategy_id="BBSS_C1_4hEMA50_Gate",
    )
    store.upsert_intent(rec_b)

    runner._sync_virtual_ledger_close(rec_b, ts_ms=1_796_947_400_000)

    pos = ledger.get_position("BBSS_C1", symbol="SOXL/USDT:USDT")
    assert pos.is_open is True
    assert pos.intent_id == "intent-A"
    assert pos.qty == Decimal("-0.77")
    evs = [
        ev for ev in store.list_events("intent-B-close")
        if ev["event_type"] == "ledger_close_intent_mismatch"
    ]
    assert len(evs) == 1
    assert evs[0]["payload"]["ledger_intent_id"] == "intent-A"


@pytest.mark.asyncio
async def test_d4_binance_adapter_hedge_mode_keeps_position_side_and_omits_reduce_only() -> None:
    """BinanceAdapter(hedge_mode=True) 5 类订单均透传 positionSide 且严禁传 reduceOnly。"""
    mock_ex = _MockCcxtBinanceOneWay(dual_side_position=True)
    ex_cfg = SimpleNamespace(
        id="binance",
        enabled=True,
        exchange_type="binance",
        timeout_ms=10_000,
        rate_limit_ms=50,
        default_type="swap",
        margin_mode=MarginMode.CROSS,
        leverage=1,
        hedge_mode=True,
        allow_position_mode_switch=False,
    )
    adapter = BinanceAdapter(ex_cfg, Secrets(api_key="k", secret="s"))  # type: ignore[arg-type]
    adapter._ex = mock_ex
    adapter._markets_loaded = True

    await adapter.create_order(
        OrderRequest(
            symbol="SOXL/USDT:USDT",
            side=Side.SELL,
            price=Decimal("30.00"),
            qty=Decimal("1.00"),
            post_only=False,
            reduce_only=False,
            position_side="SHORT",
            client_id="d4-hdg-1",
        )
    )
    await adapter.create_order(
        OrderRequest(
            symbol="SOXL/USDT:USDT",
            side=Side.BUY,
            price=Decimal("24.00"),
            qty=Decimal("1.00"),
            post_only=False,
            reduce_only=True,
            position_side="SHORT",
            client_id="d4-hdg-2",
        )
    )
    await adapter.create_market_order(
        "SOXL/USDT:USDT",
        Side.BUY,
        Decimal("1.00"),
        reduce_only=True,
        position_side="SHORT",
        client_id="d4-hdg-3",
    )
    await adapter.create_stop_limit_order(
        "SOXL/USDT:USDT",
        Side.BUY,
        Decimal("1.00"),
        Decimal("32.41"),
        Decimal("32.54"),
        reduce_only=True,
        position_side="SHORT",
        client_id="d4-hdg-4",
    )
    await adapter.create_stop_market_order(
        "SOXL/USDT:USDT",
        Side.BUY,
        Decimal("1.00"),
        Decimal("32.41"),
        reduce_only=True,
        position_side="SHORT",
        client_id="d4-hdg-5",
    )

    assert len(mock_ex.created_orders) == 5
    for idx, rec in enumerate(mock_ex.created_orders):
        params = rec["params"]
        assert params.get("positionSide") == "SHORT", f"order #{idx} missing positionSide: {params}"
        assert "reduceOnly" not in params, f"order #{idx} leaked reduceOnly in hedge mode: {params}"


@pytest.mark.asyncio
async def test_d4_force_exit_emergency_passes_position_side_in_hedge_mode(tmp_path: Path) -> None:
    """force_exit_intent(emergency=True) 在 hedge_mode=True 透传 position_side，单向模式传 None。"""
    class _SpyCloseBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__()
            self.close_calls: List[Optional[str]] = []

        async def close_position_market(
            self,
            symbol: str,
            side: Side,
            qty: Decimal,
            *,
            client_id: Optional[str] = None,
            position_side: Optional[str] = None,
        ) -> Any:
            self.close_calls.append(position_side)
            return await super().close_position_market(
                symbol, side, qty, client_id=client_id, position_side=position_side
            )

    pol = AccountRiskPolicy(
        max_single_risk_quote=Decimal("100"),
        max_daily_loss_quote=Decimal("1000"),
        max_open_positions=3,
    )
    for hedge_mode, expected_ps in ((True, "SHORT"), (False, None)):
        store = IntentStore(str(tmp_path / f"state_{hedge_mode}.sqlite"))
        backend = _SpyCloseBackend()
        runner = ExecutionRunner(
            policy=pol,
            store=store,
            backend=backend,
            config=RunnerConfig(shadow_mode=False),
            account_id="bn_sub_trackc",
            hedge_mode=hedge_mode,
        )
        intent = _make_intent(f"em-exit-{hedge_mode}", position_side="short")
        rec = IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=True,
            suggested_qty="0.77",
            filled_qty="0.77",
            avg_entry_price="30.73",
            effective_leverage="1",
            created_ts_ms=1_796_936_400_000,
            updated_ts_ms=1_796_936_433_000,
            account_id="bn_sub_trackc",
            strategy_id="BBSS_C1_4hEMA50_Gate",
        )
        store.upsert_intent(rec)

        await runner.force_exit_intent(
            intent.intent_id,
            reason="emergency_test",
            precision=_soxl_precision(),
            ts_ms=1_796_947_500_000,
            emergency=True,
            reference_price=Decimal("30.00"),
        )
        assert backend.close_calls == [expected_ps]
