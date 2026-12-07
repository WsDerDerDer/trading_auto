# -*- coding: utf-8 -*-
"""独立审计复核后的回归测试。

覆盖审计员指出的高/中危问题：
1. API 异常熔断标志随 ``resume()`` 复位；
2. 「订单不存在」不计入 API 异常熔断，连续达到阈值后返回合成终态；
3. 紧急平仓的已实现盈亏必须包含此前已成交的止盈，并撤销残留挂单；
4. 止盈状态未拉全时不自愈裸仓（避免超额平仓）；
5. 日历时间解析：``All Day`` / ``Tentative`` / 空时间不生成错误黑窗；
6. 动态刷新：空结果按失败处理、失败后指数退避重试。
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional

import pytest

from exbot import (
    AccountRiskPolicy,
    ExecutionGuard,
    ExecutionGuardConfig,
    ExecutionRunner,
    IntentStatus,
    IntentStore,
    RunnerConfig,
    TradeIntent,
)
from exbot.guards import _parse_ff_datetime_utc, et_to_utc_ms
from exbot.store import IntentRecord
from exexec.models import (
    MarketPrecision,
    OrderResult,
    OrderStatus,
    Side,
)


def _policy() -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
        allow_live=False,
    )


def _precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )


def _intent(intent_id: str = "audit-001") -> TradeIntent:
    return TradeIntent.from_dict(
        {
            "intent_id": intent_id,
            "exchange": "binance",
            "symbol": "SOXL/USDT:USDT",
            "market_type": "cross",
            "direction": "long",
            "execution_mode": "bracket",
            "entry_price": "30.00",
            "entry_zone": None,
            "stop_loss": "27.50",
            "take_profits": [{"price": "33.00", "ratio": "1.0"}],
            "risk_budget_quote": "250",
            "max_notional_quote": "5000",
            "leverage": "2.0",
            "expires_at_ms": None,
            "dry_run": True,
        }
    )


def _record(intent_id: str = "audit-001", **over: Any) -> IntentRecord:
    base: Dict[str, Any] = {
        "intent_id": intent_id,
        "status": IntentStatus.ACTIVE,
        "intent": _intent(intent_id),
        "dry_run": True,
        "suggested_qty": "100.00",
        "effective_leverage": "2.0",
        "entry_order_id": "e-1",
        "stop_order_id": None,
        "tp_order_ids": ["tp-1"],
        "filled_qty": "100.00",
        "avg_entry_price": "30.00",
        "realized_pnl": "0",
        "created_ts_ms": 1,
        "updated_ts_ms": 1,
    }
    base.update(over)
    return IntentRecord(**base)


def _order(
    order_id: str,
    *,
    status: OrderStatus = OrderStatus.OPEN,
    filled: Decimal = Decimal("0"),
    price: Optional[Decimal] = Decimal("33.00"),
    avg_price: Optional[Decimal] = None,
) -> OrderResult:
    return OrderResult(
        id=order_id,
        client_id=None,
        status=status,
        side=Side.SELL,
        price=price,
        amount=Decimal("100"),
        filled=filled,
        remaining=Decimal("100") - filled,
        avg_price=avg_price,
    )


class _StubBackend:
    """最小后端：只实现被测路径用到的四个方法。"""

    def __init__(
        self,
        *,
        fetch_error: Optional[Exception] = None,
        orders: Optional[Dict[str, OrderResult]] = None,
    ) -> None:
        self.fetch_error = fetch_error
        self.orders = orders or {}
        self.canceled: List[str] = []
        self.closed: List[Decimal] = []

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        if self.fetch_error is not None:
            raise self.fetch_error
        return self.orders[order_id]

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        self.canceled.append(order_id)
        return _order(order_id, status=OrderStatus.CANCELED)

    async def close_position_market(
        self, symbol: str, side: Side, qty: Decimal, *, client_id: Optional[str] = None
    ) -> OrderResult:
        self.closed.append(qty)
        return OrderResult(
            id="close-1",
            client_id=client_id,
            status=OrderStatus.CLOSED,
            side=side,
            price=Decimal("28.00"),
            amount=qty,
            filled=qty,
            remaining=Decimal("0"),
            avg_price=Decimal("28.00"),
        )


def _runner(backend: Any, **cfg: Any) -> ExecutionRunner:
    return ExecutionRunner(
        policy=_policy(),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(**cfg),
    )


# --------------------------------------------------------------------------- #
# 1. 熔断器复位
# --------------------------------------------------------------------------- #


def test_resume_resets_api_error_circuit_breaker() -> None:
    runner = _runner(_StubBackend(), api_error_pause_threshold=2)
    runner._record_api_error("test", "boom")
    assert runner.paused is False
    runner._record_api_error("test", "boom")
    assert runner.paused is True
    assert runner._api_error_paused is True

    runner.resume(reason="manual")
    assert runner.paused is False
    assert runner._api_error_paused is False
    assert runner.consecutive_api_errors == 0

    # 熔断器必须能再次生效（否则永久失效）
    runner._record_api_error("test", "boom")
    runner._record_api_error("test", "boom")
    assert runner.paused is True


# --------------------------------------------------------------------------- #
# 2. not-found 分类
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_order_not_found_does_not_trip_circuit_breaker() -> None:
    backend = _StubBackend(fetch_error=Exception("binance.fetch_order 失败: Order does not exist"))
    runner = _runner(backend, api_error_pause_threshold=2, order_not_found_terminal_threshold=3)

    for _ in range(2):
        res = await runner._safe_fetch_order(
            "o-1", "SOXL/USDT:USDT", intent_id="i-1", role="entry", now_ms=1
        )
        assert res is None
    assert runner.consecutive_api_errors == 0
    assert runner.paused is False

    # 第 3 次：返回合成终态，让对账继续走到终态
    res = await runner._safe_fetch_order(
        "o-1", "SOXL/USDT:USDT", intent_id="i-1", role="entry", now_ms=1
    )
    assert res is not None
    assert res.status == OrderStatus.CANCELED
    assert res.is_terminal is True
    assert res.filled == Decimal("0")

    events = [e["event_type"] for e in runner.store.list_events("i-1")]
    assert events.count("reconcile_fetch_not_found") == 2
    assert events.count("order_assumed_terminal") == 1


@pytest.mark.asyncio
async def test_network_error_still_trips_circuit_breaker() -> None:
    backend = _StubBackend(fetch_error=TimeoutError("read timeout"))
    runner = _runner(backend, api_error_pause_threshold=2)
    await runner._safe_fetch_order("o-1", "S", intent_id="i-1", role="entry", now_ms=1)
    await runner._safe_fetch_order("o-1", "S", intent_id="i-1", role="entry", now_ms=1)
    assert runner.paused is True


@pytest.mark.asyncio
async def test_successful_fetch_clears_not_found_counter() -> None:
    backend = _StubBackend(orders={"o-1": _order("o-1")})
    runner = _runner(backend, order_not_found_terminal_threshold=1)
    runner._not_found_counts["i-1:entry:o-1"] = 5
    res = await runner._safe_fetch_order("o-1", "S", intent_id="i-1", role="entry", now_ms=1)
    assert res is not None
    assert "i-1:entry:o-1" not in runner._not_found_counts


def test_not_found_threshold_zero_never_assumes_terminal() -> None:
    runner = _runner(_StubBackend(), order_not_found_terminal_threshold=0)
    res = runner._handle_order_not_found("o-1", "S", intent_id="i-1", role="entry", now_ms=1)
    assert res is None


# --------------------------------------------------------------------------- #
# 3. 紧急平仓：盈亏累计 + 撤残留挂单
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_emergency_close_accumulates_prior_tp_pnl_and_cancels_leftovers() -> None:
    backend = _StubBackend()
    runner = _runner(backend)
    rec = _record()
    runner.store.upsert_intent(rec)

    tp_filled = _order(
        "tp-1",
        status=OrderStatus.CLOSED,
        filled=Decimal("50"),
        avg_price=Decimal("33.00"),
    )
    closed = await runner._emergency_close_unprotected(
        rec,
        qty=Decimal("50"),
        reason="stop_loss_placement_failed",
        error="boom",
        now_ms=1000,
        prior_exit_orders=[tp_filled],
    )
    assert closed is not None
    assert closed.status == IntentStatus.CLOSED
    # TP: (33-30)*50 = 150；紧急平仓: (28-30)*50 = -100 -> 合计 50
    assert Decimal(closed.realized_pnl) == Decimal("50.0000")
    # 残留挂单必须撤销：止盈 + 入场
    assert set(backend.canceled) == {"tp-1", "e-1"}


@pytest.mark.asyncio
async def test_emergency_close_without_prior_orders_keeps_old_behavior() -> None:
    backend = _StubBackend()
    runner = _runner(backend)
    rec = _record(tp_order_ids=[])
    runner.store.upsert_intent(rec)
    closed = await runner._emergency_close_unprotected(
        rec,
        qty=Decimal("50"),
        reason="missing_stop_loss_close",
        error=None,
        now_ms=1000,
    )
    assert closed is not None
    assert Decimal(closed.realized_pnl) == Decimal("-100.0000")
    assert backend.canceled == ["e-1"]


# --------------------------------------------------------------------------- #
# 4. 自愈：止盈状态不全时不动作
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_heal_skipped_when_tp_fetch_incomplete() -> None:
    backend = _StubBackend(fetch_error=TimeoutError("timeout"))
    runner = _runner(backend, missing_stop_loss_policy="close")
    rec = _record()
    runner.store.upsert_intent(rec)

    healed = await runner._heal_missing_stop_loss(rec, _precision(), now_ms=1000)
    assert healed is None
    assert backend.closed == []


@pytest.mark.asyncio
async def test_heal_closes_remaining_after_tp_partially_filled() -> None:
    backend = _StubBackend(
        orders={
            "tp-1": _order(
                "tp-1",
                status=OrderStatus.CLOSED,
                filled=Decimal("40"),
                avg_price=Decimal("33.00"),
            )
        }
    )
    runner = _runner(backend, missing_stop_loss_policy="close")
    rec = _record()
    runner.store.upsert_intent(rec)

    healed = await runner._heal_missing_stop_loss(rec, _precision(), now_ms=1000)
    assert healed is not None
    assert backend.closed == [Decimal("60.00")]
    # 40 * (33-30) + 60 * (28-30) = 120 - 120 = 0
    assert Decimal(healed.realized_pnl) == Decimal("0.0000")


# --------------------------------------------------------------------------- #
# 5. 日历时间解析
# --------------------------------------------------------------------------- #


def test_all_day_and_tentative_events_are_skipped() -> None:
    assert _parse_ff_datetime_utc("12-10-2026", "All Day") is None
    assert _parse_ff_datetime_utc("12-10-2026", "Tentative") is None
    assert _parse_ff_datetime_utc("12-10-2026", "TBA") is None
    assert _parse_ff_datetime_utc("12-10-2026", "") is None
    assert _parse_ff_datetime_utc("", "1:30pm") is None


def test_calendar_time_utc_vs_et_assumption() -> None:
    utc_ts = _parse_ff_datetime_utc("12-10-2026", "2:00pm")
    assert utc_ts is not None
    # 12-10-2026 14:00 UTC
    assert utc_ts == 1_796_911_200_000
    # 显式按美东解析：14:00 ET = 19:00 UTC（12 月为 EST，+5h）
    et_ts = _parse_ff_datetime_utc("12-10-2026", "2:00pm", assume_utc=False)
    assert et_ts == et_to_utc_ms(2026, 12, 10, 14, 0)
    assert et_ts == utc_ts + 5 * 3_600_000


# --------------------------------------------------------------------------- #
# 6. 动态刷新：空结果与退避
# --------------------------------------------------------------------------- #


def test_empty_dynamic_result_is_treated_as_failure() -> None:
    guard = ExecutionGuard(
        ExecutionGuardConfig(dynamic_refresh_enabled=True, use_default_events=False)
    )
    guard.set_dynamic_events([__import__("exbot").MacroEvent("CPI", 1_000)], fetched_ts_ms=1)
    ok, err = guard.refresh_dynamic_events(2_000, fetcher=lambda: [])
    assert ok is False
    assert err == "empty_result"
    # 动态表不得被清空
    assert len(guard.dynamic_events) == 1


def test_dynamic_refresh_failure_uses_backoff_not_full_interval() -> None:
    guard = ExecutionGuard(
        ExecutionGuardConfig(
            dynamic_refresh_enabled=True,
            dynamic_refresh_interval_ms=6 * 3_600_000,
            dynamic_refresh_retry_ms=300_000,
            use_default_events=False,
        )
    )

    def _boom() -> List[Any]:
        raise RuntimeError("429")

    ok, _ = guard.refresh_dynamic_events(1_000, fetcher=_boom)
    assert ok is False
    # 失败后 5 分钟即可重试，而不是等满 6 小时
    assert guard.needs_dynamic_refresh(1_000 + 299_000) is False
    assert guard.needs_dynamic_refresh(1_000 + 300_000) is True

    # 第二次失败 -> 退避翻倍到 10 分钟
    guard.refresh_dynamic_events(1_000 + 300_000, fetcher=_boom)
    assert guard.needs_dynamic_refresh(1_000 + 300_000 + 599_000) is False
    assert guard.needs_dynamic_refresh(1_000 + 300_000 + 600_000) is True


def test_dynamic_refresh_success_resets_backoff() -> None:
    from exbot import MacroEvent

    guard = ExecutionGuard(
        ExecutionGuardConfig(
            dynamic_refresh_enabled=True,
            dynamic_refresh_interval_ms=6 * 3_600_000,
            dynamic_refresh_retry_ms=300_000,
            use_default_events=False,
        )
    )

    def _boom() -> List[Any]:
        raise RuntimeError("429")

    guard.refresh_dynamic_events(1_000, fetcher=_boom)
    ok, err = guard.refresh_dynamic_events(2_000, fetcher=lambda: [MacroEvent("CPI", 5_000)])
    assert ok is True and err is None
    assert guard.needs_dynamic_refresh(2_000 + 5 * 3_600_000) is False
    assert guard.needs_dynamic_refresh(2_000 + 6 * 3_600_000) is True


def test_events_exhausted_detects_static_table_expiry() -> None:
    guard = ExecutionGuard(ExecutionGuardConfig())
    assert guard.events_exhausted(et_to_utc_ms(2026, 6, 1, 0, 0)) is False
    # 2030 年：内置表（至 2027）已无未来事件
    assert guard.events_exhausted(et_to_utc_ms(2030, 1, 1, 0, 0)) is True
