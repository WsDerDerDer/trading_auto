# -*- coding: utf-8 -*-
"""WebSocket 增量状态（阶段三第 10 项）离线单元测试。

覆盖：桥的缓存/过期/降级语义、runner 读价优先走 WS、run_loop 启停与 REST 降频。
"""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from typing import Any, List

import pytest

from exbot import AccountRiskPolicy, ExecutionRunner, IntentStore, ReconcileSummary, RunnerConfig
from exbot.ws_state import WsStateBridge
from exexec.models import OrderResult, OrderStatus, Side, Ticker


def _policy() -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
        allow_live=False,
    )


def _order(
    order_id: str = "o-1", *, status: OrderStatus = OrderStatus.OPEN
) -> OrderResult:
    return OrderResult(
        id=order_id,
        client_id=None,
        status=status,
        side=Side.BUY,
        price=Decimal("30.00"),
        amount=Decimal("10"),
        filled=Decimal("0"),
        remaining=Decimal("10"),
    )


class _FakeWsBackend:
    """最小 WS 后端：ticker 连续推送，orders 推一次后阻塞。"""

    def __init__(self, *, px: Decimal = Decimal("31.50"), fail_ticker: bool = False) -> None:
        self.px = px
        self.fail_ticker = fail_ticker
        self.ticker_calls = 0
        self.order_calls = 0

    def supports_ws(self) -> bool:
        return True

    async def watch_ticker(self, symbol: str) -> Ticker:
        self.ticker_calls += 1
        if self.fail_ticker:
            raise RuntimeError("ws down")
        self.px = self.px + Decimal("0.01")
        return Ticker(symbol=symbol, last=self.px, bid=self.px, ask=self.px)

    async def watch_orders(self, symbol: str) -> List[OrderResult]:
        self.order_calls += 1
        await asyncio.sleep(3600)
        return [_order()]


class _NoWsBackend:
    def supports_ws(self) -> bool:
        return False


# --------------------------------------------------------------------------- #
# WsStateBridge
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_bridge_caches_ticker_and_orders() -> None:
    backend = _FakeWsBackend()
    bridge = WsStateBridge(backend, ["SOXL/USDT:USDT"], stale_ms=5_000)
    assert bridge.supported() is True
    assert await bridge.start() is True
    try:
        for _ in range(50):
            if bridge.latest_price("SOXL/USDT:USDT") is not None:
                break
            await asyncio.sleep(0.01)
        px = bridge.latest_price("SOXL/USDT:USDT")
        assert px is not None and px > Decimal("31.50")
        assert bridge.ticker_age_ms("SOXL/USDT:USDT") is not None
        assert bridge.healthy() is True
        status = bridge.status()
        assert status["running"] is True
        assert status["symbols"] == ["SOXL/USDT:USDT"]
    finally:
        await bridge.stop()
    assert bridge.running is False


@pytest.mark.asyncio
async def test_bridge_stale_price_returns_none() -> None:
    backend = _FakeWsBackend()
    bridge = WsStateBridge(backend, ["S"], stale_ms=1_000)
    await bridge.start()
    try:
        for _ in range(50):
            if bridge.latest_price("S") is not None:
                break
            await asyncio.sleep(0.01)
        assert bridge.latest_price("S") is not None
        # 缓存仍在刷新，但按"未来时刻"读已超期 -> 返回 None，调用方回退 REST
        future = int(time.time() * 1000) + 10_000
        assert bridge.latest_price("S", future) is None
        assert bridge.ticker_age_ms("S", future) >= 10_000
    finally:
        await bridge.stop()


@pytest.mark.asyncio
async def test_bridge_degrades_when_subscription_fails() -> None:
    backend = _FakeWsBackend(fail_ticker=True)
    bridge = WsStateBridge(backend, ["S"], stale_ms=5_000)
    await bridge.start()
    try:
        for _ in range(50):
            if "ticker:S" in bridge.errors:
                break
            await asyncio.sleep(0.01)
        assert "ticker:S" in bridge.errors
        assert bridge.latest_price("S") is None
        assert bridge.healthy() is False
    finally:
        await bridge.stop()


@pytest.mark.asyncio
async def test_bridge_not_started_when_backend_unsupported() -> None:
    bridge = WsStateBridge(_NoWsBackend(), ["S"])
    assert bridge.supported() is False
    assert await bridge.start() is False
    assert bridge.running is False


@pytest.mark.asyncio
async def test_bridge_start_without_symbols_returns_false() -> None:
    bridge = WsStateBridge(_FakeWsBackend(), [])
    assert await bridge.start() is False


@pytest.mark.asyncio
async def test_bridge_caches_orders() -> None:
    class _OrderBackend(_FakeWsBackend):
        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            self.order_calls += 1
            await asyncio.sleep(0.01)
            return [_order("oid-1"), _order("oid-2")]

    backend = _OrderBackend()
    bridge = WsStateBridge(backend, ["S"], stale_ms=5_000)
    await bridge.start()
    try:
        for _ in range(50):
            if bridge.cached_order("oid-1") is not None:
                break
            await asyncio.sleep(0.01)
        assert bridge.cached_order("oid-1") is not None
        assert bridge.cached_order("oid-2") is not None
        assert bridge.cached_order("missing") is None
        assert bridge.order_events >= 2
    finally:
        await bridge.stop()


# --------------------------------------------------------------------------- #
# ExecutionRunner 接入
# --------------------------------------------------------------------------- #


def _runner(backend: Any, **cfg: Any) -> ExecutionRunner:
    return ExecutionRunner(
        policy=_policy(),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(**cfg),
    )


def test_runner_config_validates_ws_fields() -> None:
    with pytest.raises(ValueError):
        RunnerConfig(ws_poll_interval_sec=0)
    with pytest.raises(ValueError):
        RunnerConfig(ws_stale_ms=0)
    assert RunnerConfig().ws_enabled is False


@pytest.mark.asyncio
async def test_resolve_symbol_price_prefers_ws_cache() -> None:
    backend = _FakeWsBackend()
    runner = _runner(backend, ws_enabled=True, ws_stale_ms=60_000)
    assert await runner._start_ws_bridge(["S"], None) is True
    try:
        for _ in range(50):
            if runner.ws_bridge is not None and runner.ws_bridge.latest_price("S") is not None:
                break
            await asyncio.sleep(0.01)
        runner._ws_price_gate = True  # run_loop 每轮统一开闸

        rest_calls: List[str] = []

        async def _price_fn(symbol: str) -> Decimal:
            rest_calls.append(symbol)
            return Decimal("1.00")

        px, err = await runner._resolve_symbol_price("S", _price_fn, {})
        assert err is None
        assert px is not None and px > Decimal("31.50")
        assert rest_calls == []  # WS 命中时不再打 REST
    finally:
        await runner._stop_ws_bridge()
    assert runner.ws_bridge is None
    assert runner.ws_status() is None


@pytest.mark.asyncio
async def test_resolve_symbol_price_uses_rest_when_gate_closed() -> None:
    """本轮未开闸（WS 不健康）时必须统一走 REST，避免同轮混用价源。"""
    backend = _FakeWsBackend()
    runner = _runner(backend, ws_enabled=True, ws_stale_ms=60_000)
    assert await runner._start_ws_bridge(["S"], None) is True
    try:
        for _ in range(50):
            if runner.ws_bridge is not None and runner.ws_bridge.latest_price("S") is not None:
                break
            await asyncio.sleep(0.01)

        rest_calls: List[str] = []

        async def _price_fn(symbol: str) -> Decimal:
            rest_calls.append(symbol)
            return Decimal("1.00")

        px, _ = await runner._resolve_symbol_price("S", _price_fn, {})
        assert px == Decimal("1.00")
        assert rest_calls == ["S"]
    finally:
        await runner._stop_ws_bridge()


@pytest.mark.asyncio
async def test_safe_fetch_order_prefers_ws_order_cache() -> None:
    backend = _FakeWsBackend()
    runner = _runner(backend, ws_enabled=True, ws_stale_ms=60_000)
    assert await runner._start_ws_bridge(["S"], None) is True
    try:
        runner._ws_price_gate = True
        bridge = runner.ws_bridge
        assert bridge is not None
        bridge._orders["o-1"] = _order("o-1")
        bridge._order_ts_ms["o-1"] = int(time.time() * 1000)

        rest_calls: List[str] = []

        async def _fetch_order(order_id: str, symbol: str):  # type: ignore[no-untyped-def]
            rest_calls.append(order_id)
            raise AssertionError("WS 命中时不应打 REST")

        runner.backend.fetch_order = _fetch_order  # type: ignore[assignment]
        res = await runner._safe_fetch_order(
            "o-1", "S", intent_id="i-1", role="entry", now_ms=1
        )
        assert res is not None and res.id == "o-1"
        assert rest_calls == []
    finally:
        await runner._stop_ws_bridge()


@pytest.mark.asyncio
async def test_safe_fetch_order_falls_back_when_ws_order_stale() -> None:
    backend = _FakeWsBackend()
    runner = _runner(backend, ws_enabled=True, ws_stale_ms=1_000)
    assert await runner._start_ws_bridge(["S"], None) is True
    try:
        runner._ws_price_gate = True
        bridge = runner.ws_bridge
        assert bridge is not None
        bridge._orders["o-1"] = _order("o-1")
        bridge._order_ts_ms["o-1"] = int(time.time() * 1000) - 10_000

        async def _fetch_order(order_id: str, symbol: str):  # type: ignore[no-untyped-def]
            return _order("o-1", status=OrderStatus.CLOSED)

        runner.backend.fetch_order = _fetch_order  # type: ignore[assignment]
        res = await runner._safe_fetch_order(
            "o-1", "S", intent_id="i-1", role="entry", now_ms=1
        )
        assert res is not None and res.status == OrderStatus.CLOSED
    finally:
        await runner._stop_ws_bridge()


@pytest.mark.asyncio
async def test_healthy_requires_all_symbols_fresh() -> None:
    class _PartialBackend:
        def supports_ws(self) -> bool:
            return True

        async def watch_ticker(self, symbol: str) -> Ticker:
            if symbol == "B":
                await asyncio.sleep(3600)
            return Ticker(symbol=symbol, last=Decimal("10"), bid=Decimal("10"), ask=Decimal("10"))

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(3600)
            return []

    bridge = WsStateBridge(_PartialBackend(), ["A", "B"], stale_ms=1_000)
    await bridge.start()
    try:
        for _ in range(50):
            if bridge.latest_price("A") is not None:
                break
            await asyncio.sleep(0.01)
        assert bridge.latest_price("A") is not None
        assert bridge.latest_price("B") is None
        # 一个标的过期即整体不健康（不能判健康后降频 REST 对账）
        assert bridge.healthy() is False
    finally:
        await bridge.stop()


@pytest.mark.asyncio
async def test_resolve_symbol_price_falls_back_to_rest() -> None:
    backend = _FakeWsBackend(fail_ticker=True)
    runner = _runner(backend, ws_enabled=True)
    assert await runner._start_ws_bridge(["S"], None) is True
    try:
        for _ in range(50):
            if "ticker:S" in runner.ws_bridge.errors:  # type: ignore[union-attr]
                break
            await asyncio.sleep(0.01)

        async def _price_fn(_symbol: str) -> Decimal:
            return Decimal("28.00")

        px, err = await runner._resolve_symbol_price("S", _price_fn, {})
        assert err is None
        assert px == Decimal("28.00")
    finally:
        await runner._stop_ws_bridge()


@pytest.mark.asyncio
async def test_ws_bridge_disabled_by_default() -> None:
    runner = _runner(_FakeWsBackend())
    assert await runner._start_ws_bridge(["S"], None) is False
    assert runner.ws_bridge is None
    assert runner.ws_healthy() is False


@pytest.mark.asyncio
async def test_ws_bridge_not_started_for_dry_run_backend() -> None:
    from exbot import DryRunBackend

    runner = _runner(DryRunBackend(), ws_enabled=True)
    assert await runner._start_ws_bridge(["S"], None) is False
    assert runner.ws_bridge is None


@pytest.mark.asyncio
async def test_run_loop_starts_and_stops_bridge() -> None:
    backend = _FakeWsBackend()
    runner = _runner(backend, ws_enabled=True, ws_stale_ms=60_000)
    summaries = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=2,
        symbols=["S"],
    )
    assert len(summaries) == 2
    # run_loop 退出时桥必须已停止并清空
    assert runner.ws_bridge is None
    assert backend.ticker_calls >= 1
    events = [e["event_type"] for e in runner.store.list_events("__runner__")]
    assert "ws_bridge_started" in events


@pytest.mark.asyncio
async def test_run_loop_ws_disabled_keeps_rest_only() -> None:
    backend = _FakeWsBackend()
    runner = _runner(backend)
    await runner.run_loop(poll_interval_sec=0.01, max_iterations=1, symbols=["S"])
    assert runner.ws_bridge is None
    assert backend.ticker_calls == 0


@pytest.mark.asyncio
async def test_run_loop_only_throttles_reconcile_when_ws_healthy() -> None:
    """WS 健康时只降频 REST 全量对账；追价/退出/追踪止损每轮照常执行。"""
    backend = _FakeWsBackend()
    runner = _runner(backend, ws_enabled=True, ws_stale_ms=60_000, ws_poll_interval_sec=30.0)

    reconcile_calls: List[int] = []
    exit_calls: List[int] = []
    chase_calls: List[int] = []

    async def _reconcile_all(**kwargs: Any):  # type: ignore[no-untyped-def]
        reconcile_calls.append(kwargs.get("ts_ms") or 0)
        return ReconcileSummary(checked_intents=0, reconciled_intents=0, closed_intents=0)

    async def _exits(*args: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
        exit_calls.append(1)
        return [], [], False

    async def _chase(*args: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
        chase_calls.append(1)
        return []

    runner.reconcile_all = _reconcile_all  # type: ignore[assignment]
    runner._evaluate_and_execute_exits = _exits  # type: ignore[assignment]
    runner._chase_entering_intents = _chase  # type: ignore[assignment]

    now = [1_000_000]

    summaries = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=4,
        symbols=["S"],
        now_ms_fn=lambda: now[0],
    )
    assert len(summaries) == 4
    # 对账只在首轮执行（后续轮次未到 30s 间隔），但退出/追价每轮都跑。
    # 预热期内（首帧 ticker 尚未落地，warming_up() 仍为 True）不做健康判定、每轮都
    # 走 REST 对账——首帧到达需要 1~2 个 event-loop tick，故允许 1~2 次属正常。
    assert 1 <= len(reconcile_calls) <= 2
    assert len(exit_calls) == 4
    assert len(chase_calls) == 4


@pytest.mark.asyncio
async def test_run_loop_stops_bridge_when_ws_degrades() -> None:
    backend = _FakeWsBackend(fail_ticker=True)
    runner = _runner(backend, ws_enabled=True, ws_warmup_ms=0)
    await runner.run_loop(poll_interval_sec=0.01, max_iterations=2, symbols=["S"])
    # 订阅失败 -> 桥被停掉并清空，不留残留任务
    assert runner.ws_bridge is None
    events = [e["event_type"] for e in runner.store.list_events("__runner__")]
    assert "ws_bridge_degraded" in events


@pytest.mark.asyncio
async def test_run_loop_warmup_does_not_degrade_bridge() -> None:
    """刚启动还没收到推送时不得误判降级并把桥停掉。"""
    backend = _FakeWsBackend(fail_ticker=True)
    runner = _runner(backend, ws_enabled=True, ws_warmup_ms=60_000)
    await runner.run_loop(poll_interval_sec=0.01, max_iterations=2, symbols=["S"])
    # run_loop 退出时桥总会被停止；关键是没有误判降级
    events = [e["event_type"] for e in runner.store.list_events("__runner__")]
    assert "ws_bridge_degraded" not in events
    assert "ws_bridge_started" in events
