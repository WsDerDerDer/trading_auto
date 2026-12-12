# -*- coding: utf-8 -*-
"""P0-2 单元测试：
1. stop_limit_failsafe 脱离 30s WS 降频对账的快速周期独立巡检（未击穿零 REST、击穿完整四道安全阀与防重入）；
2. protection_manager.py 对 closePosition=True (amount==0) 的追踪止损与改价多级仓位回退、零空窗顺序、零数量审计事件；
3. P0-2 ↔ P1-1 并行接线契约（AdapterBackend.watch_book_ticker/watch_my_trades 透传 + _maker_executor.ticker_fn 属性注入）。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
from exbot.protection_manager import _is_close_position_order
from exbot.risk import AccountRiskPolicy
from exbot.runner import (
    AdapterBackend,
    DryRunBackend,
    ExecutionRunner,
    PlannedOrder,
    RunnerConfig,
)
from exbot.store import IntentRecord, IntentStore
from exexec.exchanges.base import GridNotSupported
from exexec.models import MarginMode, MarketPrecision, OrderResult, OrderStatus, Position, Side, Ticker

PRECISION = MarketPrecision(
    price_tick=Decimal("0.01"),
    amount_step=Decimal("0.01"),
    min_amount=Decimal("0.01"),
    min_notional=Decimal("5"),
    contract_size=Decimal("1"),
)


def _policy(*, allow_live: bool = True) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("5000"),
        max_daily_loss_quote=Decimal("10000"),
        max_open_positions=5,
        max_leverage=Decimal("5"),
        allow_live=allow_live,
    )


def _make_intent(
    intent_id: str = "p02-intent-1",
    *,
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("100"),
    stop_loss: Decimal = Decimal("95"),
    dry_run: bool = False,
    trailing_atr_mult: Optional[Decimal] = Decimal("2.0"),
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol="ETH/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=direction,
        execution_mode=ExecutionMode.BRACKET,
        stop_loss=stop_loss,
        risk_budget_quote=Decimal("500"),
        max_notional_quote=Decimal("10000"),
        entry_price=entry_price,
        take_profits=(),
        leverage=Decimal("2"),
        dry_run=dry_run,
        trailing_atr_mult=trailing_atr_mult,
        strategy_id="strat_p02",
    )


class _SpyLiveBackend:
    """非 DryRunBackend 的实盘仿真后端，记录所有 REST 调用顺序与次数。"""

    def __init__(self, *, fill_price: Decimal = Decimal("100")) -> None:
        self._seq = 0
        self.orders: Dict[str, OrderResult] = {}
        self.simulated_positions: List[Position] = []
        self.simulated_prices: Dict[str, Decimal] = {"ETH/USDT:USDT": fill_price}
        self.calls: List[str] = []
        self.placed_orders: List[PlannedOrder] = []
        self.canceled_order_ids: List[str] = []
        self.market_closes: List[Dict[str, Any]] = []
        self.fail_cancel_ids: set[str] = set()
        self.close_sl_on_cancel_ids: set[str] = set()
        self.return_zero_amount_on_new_sl: bool = False

    def _next_id(self) -> str:
        self._seq += 1
        return f"live-{self._seq:04d}"

    def reset_spy(self) -> None:
        self.calls.clear()

    async def place_order(self, order: PlannedOrder) -> OrderResult:
        self.calls.append("place_order")
        self.placed_orders.append(order)
        oid = self._next_id()
        is_entry = order.role == "entry"
        amt = ZERO_DEC if (order.role == "stop_loss" and self.return_zero_amount_on_new_sl) else order.qty
        px = order.price if order.price is not None else order.stop_price
        res = OrderResult(
            id=oid,
            client_id=order.client_id,
            status=OrderStatus.CLOSED if is_entry else OrderStatus.OPEN,
            side=order.side,
            price=px,
            amount=amt,
            filled=order.qty if is_entry else Decimal("0"),
            remaining=Decimal("0") if is_entry else amt,
            avg_price=px if is_entry else None,
            stop_price=order.stop_price,
            timestamp=1_700_000_000_000,
        )
        self.orders[oid] = res
        return res

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        self.calls.append("cancel_order")
        self.canceled_order_ids.append(order_id)
        if order_id in self.fail_cancel_ids:
            raise RuntimeError("exchange_cancel_rejected")
        cur = self.orders[order_id]
        if order_id in self.close_sl_on_cancel_ids:
            closed = OrderResult(
                id=cur.id,
                client_id=cur.client_id,
                status=OrderStatus.CLOSED,
                side=cur.side,
                price=cur.stop_price or cur.price,
                amount=cur.amount,
                filled=cur.amount,
                remaining=Decimal("0"),
                avg_price=cur.stop_price or cur.price,
                stop_price=cur.stop_price,
                timestamp=1_700_000_001_000,
            )
            self.orders[order_id] = closed
            return closed
        canceled = OrderResult(
            id=cur.id,
            client_id=cur.client_id,
            status=OrderStatus.CANCELED,
            side=cur.side,
            price=cur.price,
            amount=cur.amount,
            filled=cur.filled,
            remaining=Decimal("0"),
            avg_price=cur.avg_price,
            stop_price=cur.stop_price,
            timestamp=1_700_000_001_000,
        )
        self.orders[order_id] = canceled
        return canceled

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        self.calls.append("fetch_order")
        return self.orders[order_id]

    async def fetch_ticker(self, symbol: str) -> Ticker:
        self.calls.append("fetch_ticker")
        px = self.simulated_prices[symbol]
        return Ticker(symbol=symbol, last=px, bid=px, ask=px, timestamp=1_700_000_000_000)

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        self.calls.append("fetch_positions")
        if symbol is None:
            return list(self.simulated_positions)
        return [p for p in self.simulated_positions if p.symbol == symbol]

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        self.calls.append("fetch_open_orders")
        return [o for o in self.orders.values() if o.status == OrderStatus.OPEN]

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        self.calls.append("close_position_market")
        self.market_closes.append(
            {"symbol": symbol, "side": side, "qty": qty, "client_id": client_id, "position_side": position_side}
        )
        oid = self._next_id()
        px = self.simulated_prices.get(symbol, Decimal("94"))
        res = OrderResult(
            id=oid,
            client_id=client_id,
            status=OrderStatus.CLOSED,
            side=side,
            price=px,
            amount=qty,
            filled=qty,
            remaining=Decimal("0"),
            avg_price=px,
            timestamp=1_700_000_002_000,
        )
        self.orders[oid] = res
        return res


ZERO_DEC = Decimal("0")


class _StubWsPool:
    """可控 WS 价格池，用于测试 run_loop 在 30s 降频窗口内的零 REST 快速巡检。"""

    def __init__(self, price: Decimal) -> None:
        self.price = price

    def symbol_healthy(self, exchange: str, symbol: str, now_ms: Optional[int] = None, **_: Any) -> bool:
        return True

    def latest_price(self, exchange: str, symbol: str, now_ms: Optional[int] = None, **_: Any) -> Optional[Decimal]:
        return self.price

    def latest_ticker(self, exchange: str, symbol: str, now_ms: Optional[int] = None, **_: Any) -> Optional[Ticker]:
        return Ticker(symbol=symbol, last=self.price, bid=self.price, ask=self.price, timestamp=1_700_000_000_000)


class _StubWsBridge:
    """可控单账号 WS 桥，让 run_loop 判定 ws_healthy() == True 以进入 30s 降频对账窗口。"""

    def __init__(
        self,
        price: Optional[Decimal],
        *,
        stale: bool = False,
        bid: Optional[Decimal] = None,
        ask: Optional[Decimal] = None,
    ) -> None:
        self.price = price
        self.stale = stale
        self.bid = bid
        self.ask = ask

    def warming_up(self) -> bool:
        return False

    def healthy(self, now_ms: Optional[int] = None) -> bool:
        return not self.stale

    def is_ticker_stale(self, symbol: str, now_ms: Optional[int] = None) -> bool:
        return self.stale or self.price is None

    def latest_price(self, symbol: str, now_ms: Optional[int] = None) -> Optional[Decimal]:
        if self.stale or self.price is None:
            return None
        return self.price

    def latest_ticker(self, symbol: str) -> Optional[Ticker]:
        if self.price is None:
            return None
        b = self.bid if self.bid is not None else self.price
        a = self.ask if self.ask is not None else self.price
        return Ticker(symbol=symbol, last=self.price, bid=b, ask=a, timestamp=1_700_000_000_000)

    def cached_order(self, order_id: str, now_ms: Optional[int] = None) -> Optional[OrderResult]:
        return None

    def status(self) -> Dict[str, Any]:
        return {"healthy": not self.stale}

    async def stop(self) -> None:
        return None


def _seed_active_intent(
    runner: ExecutionRunner,
    backend: _SpyLiveBackend,
    *,
    intent_id: str = "p02-fs-1",
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("100"),
    stop_loss: Decimal = Decimal("95"),
    filled_qty: Decimal = Decimal("10"),
    sl_amount: Decimal = Decimal("10"),
    sl_raw: Optional[Dict[str, Any]] = None,
    dry_run: bool = False,
    sl_covered_qty: Optional[str] = None,
    closed_qty: str = "0",
) -> IntentRecord:
    intent = _make_intent(
        intent_id=intent_id,
        direction=direction,
        entry_price=entry_price,
        stop_loss=stop_loss,
        dry_run=dry_run,
    )
    sl_id = "sl-orig-1"
    exit_side = Side.SELL if direction == TradeDirection.LONG else Side.BUY
    backend.orders[sl_id] = OrderResult(
        id=sl_id,
        client_id="exsl-orig",
        status=OrderStatus.OPEN,
        side=exit_side,
        price=stop_loss * (Decimal("0.995") if direction == TradeDirection.LONG else Decimal("1.005")),
        amount=sl_amount,
        filled=Decimal("0"),
        remaining=sl_amount,
        stop_price=stop_loss,
        timestamp=1_700_000_000_000,
        raw=sl_raw or {},
    )
    rec = IntentRecord(
        intent_id=intent_id,
        intent=intent,
        status=IntentStatus.ACTIVE,
        dry_run=dry_run,
        suggested_qty=str(filled_qty),
        effective_leverage="2",
        entry_order_id="ent-1",
        entry_order_ids=["ent-1"],
        stop_order_id=sl_id,
        tp_order_ids=[],
        filled_qty=str(filled_qty),
        closed_qty=closed_qty,
        sl_covered_qty=sl_covered_qty if sl_covered_qty is not None else str(filled_qty),
        avg_entry_price=str(entry_price),
        created_ts_ms=1_700_000_000_000,
        updated_ts_ms=1_700_000_000_000,
    )
    backend.orders["ent-1"] = OrderResult(
        id="ent-1",
        client_id="exent-1",
        status=OrderStatus.CLOSED,
        side=Side.BUY if direction == TradeDirection.LONG else Side.SELL,
        price=entry_price,
        amount=filled_qty,
        filled=filled_qty,
        remaining=Decimal("0"),
        avg_price=entry_price,
        timestamp=1_700_000_000_000,
    )
    runner.store.upsert_intent(rec)
    return rec


# ---------------------------------------------------------------------------
# 1. stop_limit_failsafe 脱离 30s WS 降频对账：快速周期零 REST + 击穿即触发
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_loop_fast_failsafe_zero_rest_when_unbreached_and_triggers_within_30s_window() -> None:
    backend = _SpyLiveBackend(fill_price=Decimal("100"))
    ws_bridge = _StubWsBridge(price=Decimal("98"))
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=False,
            stop_limit_failsafe_pct=Decimal("0.008"),
            ws_enabled=True,
            ws_poll_interval_sec=30.0,
            ws_warmup_ms=0,
        ),
    )
    rec = _seed_active_intent(runner, backend, stop_loss=Decimal("95"), filled_qty=Decimal("10"))
    backend.simulated_positions = [
        Position(
            symbol="ETH/USDT:USDT",
            side="long",
            contracts=Decimal("10"),
            entry_price=Decimal("100"),
            mark_price=Decimal("98"),
            unrealized_pnl=Decimal("-20"),
            leverage=2,
        )
    ]

    # 注入健康 WS 桥，令 run_loop 进入 30s 对账降频模式
    async def _fake_start_ws(_symbols: Any, _scanner: Any) -> bool:
        runner._ws_bridge = ws_bridge  # type: ignore[assignment]
        return True

    runner._start_ws_bridge = _fake_start_ws  # type: ignore[method-assign]

    # 模拟 3 轮快速循环（每轮相隔 5s，均远小于 ws_poll_interval_sec=30s）：
    # - 第 1 轮 (t=0s): reconcile_due=True（首次对账）
    # - 第 2 轮 (t=5s): reconcile_due=False，WS 价格 94.50（距 95 仅 52bp < 80bp），未击穿 -> 必须零 REST 调用
    # - 第 3 轮 (t=10s): reconcile_due=False，WS 价格 94.00（击穿 95*(1-0.008)=94.24）-> 立即触发 failsafe
    base_ms = 1_700_000_000_000
    tick_idx = 0
    iter2_calls: List[str] = []

    def _now_ms() -> int:
        nonlocal tick_idx
        tick_idx += 1
        if tick_idx == 1:
            ws_bridge.price = Decimal("98")
            backend.simulated_prices["ETH/USDT:USDT"] = Decimal("98")
            return base_ms
        if tick_idx == 2:
            backend.reset_spy()
            ws_bridge.price = Decimal("94.50")
            backend.simulated_prices["ETH/USDT:USDT"] = Decimal("94.50")
            return base_ms + 5_000
        # 在进入第 3 轮前捕获第 2 轮产生的全部 REST 调用
        iter2_calls.extend(backend.calls)
        backend.reset_spy()
        ws_bridge.price = Decimal("94.00")
        backend.simulated_prices["ETH/USDT:USDT"] = Decimal("94.00")
        return base_ms + 10_000

    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=3,
        precision_by_symbol={"ETH/USDT:USDT": PRECISION},
        symbols=["ETH/USDT:USDT"],
        now_ms_fn=_now_ms,
    )

    # 第 2 轮跳过全量对账且未击穿：严格零 REST 调用
    assert iter2_calls == [], f"未击穿快速巡检不应发出任何 REST 调用，实际: {iter2_calls}"

    # 第 3 轮仍在 30s 降频窗口内（仅过 10s），但立即触发了 failsafe 市价兜底平仓
    updated = runner.store.get_intent(rec.intent_id)
    assert updated is not None
    assert updated.status == IntentStatus.CLOSED
    assert len(backend.market_closes) == 1
    assert backend.market_closes[0]["qty"] == Decimal("10")
    assert backend.market_closes[0]["side"] == Side.SELL
    assert "sl-orig-1" in backend.canceled_order_ids
    ev_types = [e["event_type"] for e in runner.store.list_events(rec.intent_id)]
    assert "sl_failsafe_market_triggered" in ev_types


@pytest.mark.asyncio
async def test_fast_failsafe_preserves_shadow_sl_filled_cancel_failed_and_reentry_guards(
    tmp_path: Path,
) -> None:
    # --- Guard A: shadow_mode=True 拦截且不撤单不平仓 ---
    backend_a = _SpyLiveBackend(fill_price=Decimal("93"))
    audit_file = tmp_path / "shadow_fs.jsonl"
    runner_a = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend_a,
        config=RunnerConfig(
            confirm_live=False,
            shadow_mode=True,
            shadow_audit_path=str(audit_file),
            stop_limit_failsafe_pct=Decimal("0.008"),
        ),
    )
    rec_a = _seed_active_intent(runner_a, backend_a, intent_id="fs-guard-shadow", stop_loss=Decimal("95"))
    runner_a._public_ws_pool = _StubWsPool(Decimal("93"))  # type: ignore[assignment]
    errs_a = await runner_a._evaluate_stop_limit_failsafe(
        1_700_000_005_000, precision_by_symbol={"ETH/USDT:USDT": PRECISION}
    )
    assert errs_a == []
    assert backend_a.canceled_order_ids == []
    assert backend_a.market_closes == []
    assert runner_a.store.get_intent(rec_a.intent_id).status == IntentStatus.ACTIVE  # type: ignore[union-attr]
    assert "sl_failsafe_shadow_intercepted" in [
        e["event_type"] for e in runner_a.store.list_events(rec_a.intent_id)
    ]

    # --- Guard B: 击穿拉单发现原生 SL 已 CLOSED -> 走 stop_loss_filled 结案，禁止重复市价平仓 ---
    backend_b = _SpyLiveBackend(fill_price=Decimal("93"))
    runner_b = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend_b,
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=False,
            stop_limit_failsafe_pct=Decimal("0.008"),
        ),
    )
    rec_b = _seed_active_intent(runner_b, backend_b, intent_id="fs-guard-sl-filled", stop_loss=Decimal("95"))
    backend_b.orders["sl-orig-1"] = OrderResult(
        id="sl-orig-1",
        client_id="exsl-orig",
        status=OrderStatus.CLOSED,
        side=Side.SELL,
        price=Decimal("94.9"),
        amount=Decimal("10"),
        filled=Decimal("10"),
        remaining=Decimal("0"),
        avg_price=Decimal("94.9"),
        stop_price=Decimal("95"),
        timestamp=1_700_000_004_000,
    )
    runner_b._public_ws_pool = _StubWsPool(Decimal("93"))  # type: ignore[assignment]
    errs_b = await runner_b._evaluate_stop_limit_failsafe(
        1_700_000_005_000, precision_by_symbol={"ETH/USDT:USDT": PRECISION}
    )
    assert errs_b == []
    assert backend_b.market_closes == []
    assert backend_b.canceled_order_ids == []
    assert runner_b.store.get_intent(rec_b.intent_id).status == IntentStatus.CLOSED  # type: ignore[union-attr]
    assert "stop_loss_filled" in [
        e["event_type"] for e in runner_b.store.list_events(rec_b.intent_id)
    ]

    # --- Guard C: 撤旧 SL 失败且仍 OPEN -> 记录 sl_failsafe_cancel_failed_paused 并暂停，严禁发市价单 ---
    backend_c = _SpyLiveBackend(fill_price=Decimal("93"))
    backend_c.fail_cancel_ids.add("sl-orig-1")
    runner_c = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend_c,
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=False,
            stop_limit_failsafe_pct=Decimal("0.008"),
        ),
    )
    rec_c = _seed_active_intent(runner_c, backend_c, intent_id="fs-guard-cancel-fail", stop_loss=Decimal("95"))
    runner_c._public_ws_pool = _StubWsPool(Decimal("93"))  # type: ignore[assignment]
    errs_c = await runner_c._evaluate_stop_limit_failsafe(
        1_700_000_005_000, precision_by_symbol={"ETH/USDT:USDT": PRECISION}
    )
    assert errs_c == []
    assert backend_c.market_closes == []
    assert runner_c.paused is True
    assert "sl_failsafe_cancel_failed_paused" in [
        e["event_type"] for e in runner_c.store.list_events(rec_c.intent_id)
    ]

    # --- Guard D: 防重入保护（_inflight_intents 存在时跳过） + _exclusive() 锁不死锁 ---
    backend_d = _SpyLiveBackend(fill_price=Decimal("93"))
    runner_d = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend_d,
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=False,
            stop_limit_failsafe_pct=Decimal("0.008"),
        ),
    )
    rec_d = _seed_active_intent(runner_d, backend_d, intent_id="fs-guard-reentry", stop_loss=Decimal("95"))
    runner_d._public_ws_pool = _StubWsPool(Decimal("93"))  # type: ignore[assignment]
    runner_d._inflight_intents.add(rec_d.intent_id)
    async with runner_d._exclusive():
        errs_d = await runner_d._evaluate_stop_limit_failsafe(
            1_700_000_005_000, precision_by_symbol={"ETH/USDT:USDT": PRECISION}
        )
    assert errs_d == []
    assert backend_d.calls == []
    assert backend_d.market_closes == []


@pytest.mark.asyncio
async def test_fast_failsafe_short_position_ws_price_breach() -> None:
    backend = _SpyLiveBackend(fill_price=Decimal("106"))
    ws_pool = _StubWsPool(Decimal("105.50"))
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend,
        public_ws_pool=ws_pool,  # type: ignore[arg-type]
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=False,
            stop_limit_failsafe_pct=Decimal("0.008"),
        ),
    )
    rec = _seed_active_intent(
        runner,
        backend,
        intent_id="fs-short-1",
        direction=TradeDirection.SHORT,
        entry_price=Decimal("100"),
        stop_loss=Decimal("105"),
        filled_qty=Decimal("8"),
    )
    # 105 * 1.008 = 105.84 -> 105.50 未击穿：零 REST
    await runner._evaluate_stop_limit_failsafe(
        1_700_000_005_000, precision_by_symbol={"ETH/USDT:USDT": PRECISION}
    )
    assert backend.calls == []

    # 106.00 >= 105.84 -> 击穿：触发平空（Side.BUY）
    ws_pool.price = Decimal("106.00")
    await runner._evaluate_stop_limit_failsafe(
        1_700_000_010_000, precision_by_symbol={"ETH/USDT:USDT": PRECISION}
    )
    assert runner.store.get_intent(rec.intent_id).status == IntentStatus.CLOSED  # type: ignore[union-attr]
    assert len(backend.market_closes) == 1
    assert backend.market_closes[0]["side"] == Side.BUY
    assert backend.market_closes[0]["qty"] == Decimal("8")


@pytest.mark.asyncio
async def test_fast_failsafe_never_uses_stale_last_mark_prices_when_ws_missing_or_expired() -> None:
    """Blocker 回归：WS 过期返回 None 且 _last_mark_prices 处于击穿区时，必须零 REST 且绝不平仓。"""
    backend = _SpyLiveBackend(fill_price=Decimal("90"))
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=False,
            stop_limit_failsafe_pct=Decimal("0.008"),
            ws_enabled=True,
        ),
    )
    rec = _seed_active_intent(
        runner,
        backend,
        intent_id="fs-stale-ws-no-trigger",
        stop_loss=Decimal("95"),
        filled_qty=Decimal("10"),
    )
    # 模拟单账号 WS 桥价格已过期（latest_price -> None），同时无时间戳的 _last_mark_prices 留在深度击穿区
    runner._ws_price_gate = True
    runner._ws_bridge = _StubWsBridge(price=Decimal("90"), stale=True)  # type: ignore[assignment]
    runner._last_mark_prices["ETH/USDT:USDT"] = Decimal("90")
    backend.reset_spy()

    errs = await runner._evaluate_stop_limit_failsafe(
        1_700_000_010_000, precision_by_symbol={"ETH/USDT:USDT": PRECISION}
    )
    assert errs == []
    assert backend.calls == []
    assert backend.market_closes == []
    assert backend.canceled_order_ids == []
    assert runner.store.get_intent(rec.intent_id).status == IntentStatus.ACTIVE  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_fast_failsafe_skips_cancel_when_sl_already_terminal_unfilled_and_closes_without_pause() -> None:
    """Minor 2：原生止损已处于 CANCELED/EXPIRED/REJECTED 且零成交时，跳过 cancel_order 直接市价平仓且不误暂停。"""
    for dead_status in (OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.REJECTED):
        backend = _SpyLiveBackend(fill_price=Decimal("93"))
        # 若代码仍对已终态 SL 发 cancel_order 将直接抛错并触发 pause()
        backend.fail_cancel_ids.add("sl-orig-1")
        ws_pool = _StubWsPool(Decimal("93"))
        runner = ExecutionRunner(
            policy=_policy(allow_live=True),
            store=IntentStore(":memory:"),
            backend=backend,
            public_ws_pool=ws_pool,  # type: ignore[arg-type]
            config=RunnerConfig(
                confirm_live=True,
                shadow_mode=False,
                stop_limit_failsafe_pct=Decimal("0.008"),
            ),
        )
        rec = _seed_active_intent(
            runner,
            backend,
            intent_id=f"fs-dead-sl-{dead_status.value}",
            stop_loss=Decimal("95"),
            filled_qty=Decimal("10"),
        )
        backend.orders["sl-orig-1"] = OrderResult(
            id="sl-orig-1",
            client_id="exsl-orig",
            status=dead_status,
            side=Side.SELL,
            price=Decimal("94.5"),
            amount=Decimal("10"),
            filled=Decimal("0"),
            remaining=Decimal("0"),
            stop_price=Decimal("95"),
            timestamp=1_700_000_002_000,
        )
        backend.reset_spy()

        errs = await runner._evaluate_stop_limit_failsafe(
            1_700_000_010_000, precision_by_symbol={"ETH/USDT:USDT": PRECISION}
        )
        assert errs == []
        assert runner.paused is False
        assert "sl-orig-1" not in backend.canceled_order_ids
        assert len(backend.market_closes) == 1
        assert backend.market_closes[0]["qty"] == Decimal("10")
        assert runner.store.get_intent(rec.intent_id).status == IntentStatus.CLOSED  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 2. protection_manager.py: closePosition=True (amount==0) 追踪止损与止损改价
# ---------------------------------------------------------------------------


def test_is_close_position_order_detection() -> None:
    o1 = OrderResult(
        id="1", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
        price=Decimal("94"), amount=Decimal("0"), filled=Decimal("0"), remaining=Decimal("0"),
        stop_price=Decimal("95"), raw={"closePosition": True},
    )
    o2 = OrderResult(
        id="2", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
        price=Decimal("94"), amount=Decimal("0"), filled=Decimal("0"), remaining=Decimal("0"),
        stop_price=Decimal("95"), raw={"info": {"closePosition": "true"}},
    )
    o3 = OrderResult(
        id="3", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
        price=Decimal("94"), amount=Decimal("0"), filled=Decimal("0"), remaining=Decimal("0"),
        stop_price=Decimal("95"), raw={},
    )
    o4 = OrderResult(
        id="4", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
        price=Decimal("94"), amount=Decimal("5"), filled=Decimal("0"), remaining=Decimal("5"),
        stop_price=Decimal("95"), raw={"closePosition": False},
    )
    assert _is_close_position_order(o1) is True
    assert _is_close_position_order(o2) is True
    assert _is_close_position_order(o3) is True
    assert _is_close_position_order(o4) is False


@pytest.mark.asyncio
async def test_trailing_stop_close_position_zero_amount_zero_gap_and_sl_covered_sync() -> None:
    backend = _SpyLiveBackend(fill_price=Decimal("112"))
    backend.return_zero_amount_on_new_sl = True
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(confirm_live=True, shadow_mode=False),
    )
    rec = _seed_active_intent(
        runner,
        backend,
        intent_id="trail-cp-1",
        entry_price=Decimal("100"),
        stop_loss=Decimal("95"),
        filled_qty=Decimal("10"),
        sl_amount=Decimal("0"),
        sl_raw={"info": {"closePosition": "true"}},
    )
    backend.reset_spy()

    updated = await runner.protection_manager.update_trailing_stop_impl(
        rec.intent_id,
        reference_price=Decimal("112"),
        atr=Decimal("2"),
        precision=PRECISION,
        ts_ms=1_700_000_010_000,
    )

    # 严格零空窗顺序：先 place_order 新 SL 并 ACK，再 cancel_order 旧 SL
    assert backend.calls == ["fetch_order", "place_order", "cancel_order"]
    assert len(backend.placed_orders) == 1
    placed = backend.placed_orders[0]
    assert placed.order_type == "stop_limit"
    assert placed.qty == Decimal("10")
    assert placed.reduce_only is True
    assert placed.stop_price == Decimal("108.00")
    assert backend.canceled_order_ids == ["sl-orig-1"]
    # 即便交易所新 SL 返回 amount=0，sl_covered_qty 也必须同步为 str(rem_qty)
    assert updated.stop_order_id != "sl-orig-1"
    assert Decimal(updated.sl_covered_qty) == Decimal("10")
    evs = [e for e in runner.store.list_events(rec.intent_id) if e["event_type"] == "stop_trailed"]
    assert len(evs) == 1
    assert evs[0]["payload"]["is_close_position"] is True
    assert evs[0]["payload"]["qty_source"] == "rec_remaining_qty"


@pytest.mark.asyncio
async def test_trailing_and_update_sl_close_position_fallback_to_exchange_positions() -> None:
    backend = _SpyLiveBackend(fill_price=Decimal("112"))
    backend.simulated_positions = [
        Position(
            symbol="ETH/USDT:USDT",
            side="long",
            contracts=Decimal("6.50"),
            entry_price=Decimal("100"),
            mark_price=Decimal("112"),
            unrealized_pnl=Decimal("78"),
            leverage=2,
        )
    ]
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(confirm_live=True, shadow_mode=False),
    )
    # 模拟本地账本/状态滞后：remaining_qty=0, sl_covered_qty="0", filled_qty="0"，仅交易所持仓有 6.50
    rec = _seed_active_intent(
        runner,
        backend,
        intent_id="trail-cp-ex-fallback",
        entry_price=Decimal("100"),
        stop_loss=Decimal("95"),
        filled_qty=Decimal("0"),
        sl_amount=Decimal("0"),
        sl_raw={"closePosition": True},
        sl_covered_qty="0",
    )
    backend.reset_spy()

    updated = await runner.protection_manager.update_stop_loss_price_impl(
        rec.intent_id,
        new_stop_price=Decimal("101.50"),
        reason="tp1_breakeven",
        precision=PRECISION,
        ts_ms=1_700_000_020_000,
    )

    assert backend.calls == ["fetch_order", "fetch_positions", "place_order", "cancel_order"]
    assert len(backend.placed_orders) == 1
    assert backend.placed_orders[0].qty == Decimal("6.50")
    assert backend.placed_orders[0].stop_price == Decimal("101.50")
    assert backend.canceled_order_ids == ["sl-orig-1"]
    assert Decimal(updated.sl_covered_qty) == Decimal("6.50")
    evs = [e for e in runner.store.list_events(rec.intent_id) if e["event_type"] == "stop_loss_updated"]
    assert len(evs) == 1
    assert evs[0]["payload"]["qty_source"] == "exchange_position"
    assert evs[0]["payload"]["is_close_position"] is True


@pytest.mark.asyncio
async def test_trailing_and_update_sl_zero_qty_emits_audit_event_without_placing_or_canceling() -> None:
    backend = _SpyLiveBackend(fill_price=Decimal("112"))
    backend.simulated_positions = []
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(confirm_live=True, shadow_mode=False),
    )
    rec = _seed_active_intent(
        runner,
        backend,
        intent_id="trail-zero-qty",
        entry_price=Decimal("100"),
        stop_loss=Decimal("95"),
        filled_qty=Decimal("0"),
        sl_amount=Decimal("0"),
        sl_raw={"closePosition": True},
        sl_covered_qty="0",
    )
    backend.reset_spy()

    await runner.protection_manager.update_trailing_stop_impl(
        rec.intent_id,
        reference_price=Decimal("112"),
        atr=Decimal("2"),
        precision=PRECISION,
        ts_ms=1_700_000_030_000,
    )
    await runner.protection_manager.update_stop_loss_price_impl(
        rec.intent_id,
        new_stop_price=Decimal("101"),
        reason="manual_tighten",
        precision=PRECISION,
        ts_ms=1_700_000_031_000,
    )

    # 绝不发 qty=0 的 stop_limit 单，也绝不撤掉原有保护单
    assert backend.placed_orders == []
    assert backend.canceled_order_ids == []
    assert runner.store.get_intent(rec.intent_id).stop_order_id == "sl-orig-1"  # type: ignore[union-attr]

    skipped_evs = [
        e for e in runner.store.list_events(rec.intent_id)
        if e["event_type"] == "trailing_stop_skipped_zero_qty"
    ]
    assert len(skipped_evs) == 2
    assert {e["payload"]["path"] for e in skipped_evs} == {
        "update_trailing_stop",
        "update_stop_loss_price",
    }
    for ev in skipped_evs:
        assert ev["payload"]["is_close_position"] is True
        assert ev["payload"]["sl_amount"] == "0"
        assert ev["payload"]["rec_remaining_qty"] == "0"


# ---------------------------------------------------------------------------
# 3. P0-2 ↔ P1-1 并行接线契约：AdapterBackend 透传 + _maker_executor.ticker_fn 注入
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adapter_backend_watch_book_ticker_and_watch_my_trades_passthrough_and_fallback() -> None:
    expected_ticker = Ticker(
        symbol="ETH/USDT:USDT",
        last=Decimal("2500"),
        bid=Decimal("2499.9"),
        ask=Decimal("2500.1"),
        timestamp=1_700_000_000_000,
    )
    expected_trades = [{"id": "t1", "price": Decimal("2500"), "qty": Decimal("1")}]

    class _FullAdapter:
        id = "binance"

        async def watch_book_ticker(self, symbol: str) -> Ticker:
            assert symbol == "ETH/USDT:USDT"
            return expected_ticker

        async def watch_my_trades(self, symbol: str) -> List[Any]:
            assert symbol == "ETH/USDT:USDT"
            return list(expected_trades)

    class _LegacyAdapter:
        id = "legacy_ex"

    full_backend = AdapterBackend(_FullAdapter())
    assert await full_backend.watch_book_ticker("ETH/USDT:USDT") == expected_ticker
    assert await full_backend.watch_my_trades("ETH/USDT:USDT") == expected_trades

    legacy_backend = AdapterBackend(_LegacyAdapter())
    with pytest.raises(GridNotSupported):
        await legacy_backend.watch_book_ticker("ETH/USDT:USDT")
    with pytest.raises(GridNotSupported):
        await legacy_backend.watch_my_trades("ETH/USDT:USDT")


@pytest.mark.asyncio
async def test_runner_injects_ws_only_ticker_fn_and_bridge_bbo_without_double_rest() -> None:
    cfg = RunnerConfig()
    assert cfg.chase_fallback_to_taker is False

    backend = _SpyLiveBackend(fill_price=Decimal("2500"))
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=backend,
        config=cfg,
    )
    # 构造时即完成纯 WS 缓存查询回调属性注入
    assert getattr(runner._maker_executor, "ticker_fn", None) == runner._fetch_ws_ticker_only

    # 1. WS 未命中时，ticker_fn 返回 None 且绝不发起 REST（避免与 MakerEntryExecutor 内部 REST 回退叠加双重请求）
    backend.reset_spy()
    assert await runner._maker_executor.ticker_fn("ETH/USDT:USDT") is None
    assert backend.calls == []

    # 2. 单账号 _ws_bridge 健康且有新鲜 BBO 时，_fetch_ticker_prefer_ws 与 _fetch_ws_ticker_only 均零 REST 命中
    runner._ws_price_gate = True
    runner._ws_bridge = _StubWsBridge(
        price=Decimal("2500"),
        bid=Decimal("2499.90"),
        ask=Decimal("2500.10"),
    )  # type: ignore[assignment]
    tk_ws = await runner._maker_executor.ticker_fn("ETH/USDT:USDT")
    assert tk_ws is not None
    assert tk_ws.bid == Decimal("2499.90")
    assert tk_ws.ask == Decimal("2500.10")
    tk_pref = await runner._fetch_ticker_prefer_ws("ETH/USDT:USDT")
    assert tk_pref is not None
    assert tk_pref.bid == Decimal("2499.90")
    assert backend.calls == []

    # 3. 替换 backend 后通过 _get_maker_executor 重建时依然注入 _fetch_ws_ticker_only
    runner.backend = DryRunBackend()
    refreshed = runner._get_maker_executor()
    assert getattr(refreshed, "ticker_fn", None) == runner._fetch_ws_ticker_only
