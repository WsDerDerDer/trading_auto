# -*- coding: utf-8 -*-
"""回测 Stop-Limit 条件单撮合回归测试（独立审计阻断项）。

审计发现：原 ``_trigger_stop_limits`` 用无方向的区间判定 ``lo <= stop <= hi``
加反向的"已穿越"判定，导致 SELL 止损单挂出后第一根 bar 就被市价平掉、
跳空低开时反而完全不触发。本文件逐条锁死方向语义。
"""

from __future__ import annotations

from decimal import Decimal
from typing import List

import pytest

from exbacktest import BacktestConfig, Bar, InstrumentConfig
from exbacktest.broker import SimulatedBroker
from exexec.models import MarginMode, MarketPrecision, OrderStatus, Side

H_MS = 3600 * 1000
SYM = "BTC/USDT:USDT"


def _fut_inst() -> InstrumentConfig:
    return InstrumentConfig(
        symbol=SYM,
        exchange="okx",
        market_type="futures",
        precision=MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.1"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.01"),
        ),
        leverage=Decimal("2"),
        margin_mode=MarginMode.ISOLATED,
        maintenance_margin_rate=Decimal("0.005"),
    )


def _bar(idx: int, o: str, h: str, l: str, c: str, v: str = "1000") -> Bar:
    return Bar(
        ts=1_700_000_000_000 + idx * H_MS,
        open=Decimal(o),
        high=Decimal(h),
        low=Decimal(l),
        close=Decimal(c),
        volume=Decimal(v),
        closed=True,
        symbol=SYM,
        timeframe="1h",
    )


def _broker_with_long(qty: str = "1") -> SimulatedBroker:
    broker = SimulatedBroker(
        {SYM: _fut_inst()},
        BacktestConfig(initial_cash=Decimal("100000")),
    )
    # 先用一根平稳 bar 建仓（多头）
    broker.step_bar(_bar(0, "100", "101", "99", "100"))
    broker.submit_market_order(SYM, Side.BUY, Decimal(qty))
    broker.step_bar(_bar(1, "100", "101", "99", "100"))
    assert broker.positions[SYM].signed_contracts > Decimal("0")
    return broker


def _stop_limit(broker: SimulatedBroker, *, stop: str, price: str, qty: str = "1"):
    return broker.submit_stop_limit_order(
        SYM,
        Side.SELL,
        Decimal(qty),
        Decimal(price),
        Decimal(stop),
        reduce_only=True,
    )


# --------------------------------------------------------------------------- #
# SELL 止损（多头）
# --------------------------------------------------------------------------- #


def test_sell_stop_limit_not_triggered_while_price_stays_above() -> None:
    broker = _broker_with_long()
    res = _stop_limit(broker, stop="90", price="89")
    assert res.stop_price == Decimal("90.0")  # 回填 stop_price（审计 #8）
    assert res.status is OrderStatus.OPEN

    # 价格全程在 95 以上：一次都不能成交
    for i in range(2, 6):
        fills = broker.step_bar(_bar(i, "100", "102", "95", "99"))
        assert fills == []
    assert broker.orders[res.id].order_type == "stop_limit"
    assert broker.positions[SYM].signed_contracts > Decimal("0")


def test_sell_stop_limit_triggers_on_downward_cross() -> None:
    broker = _broker_with_long()
    res = _stop_limit(broker, stop="90", price="89")

    fills = broker.step_bar(_bar(2, "95", "96", "88", "89"))
    assert fills, "价格下行穿过触发价必须成交"
    assert broker.positions[SYM].signed_contracts == Decimal("0")
    assert broker.orders[res.id].order_type == "limit"


def test_sell_stop_limit_triggers_on_gap_down_open() -> None:
    """跳空低开跌破触发价必须**触发**（旧实现会漏触发）。

    触发后按限价委托：限价 89 高于跳空后的市价 85，本 bar 不会成交，
    这是 Stop-Limit 的真实语义（与 Stop-Market 不同）。
    """
    broker = _broker_with_long()
    res = _stop_limit(broker, stop="90", price="89")

    fills = broker.step_bar(_bar(2, "85", "86", "84", "85"))
    assert broker.orders[res.id].order_type == "limit", "跳空低开必须触发"
    assert fills == []
    assert broker.positions[SYM].signed_contracts > Decimal("0")


def test_sell_stop_limit_gap_then_recovery_fills_at_limit() -> None:
    """触发后价格回升到限价即成交。"""
    broker = _broker_with_long()
    res = _stop_limit(broker, stop="90", price="89")
    broker.step_bar(_bar(2, "85", "86", "84", "85"))
    assert broker.orders[res.id].order_type == "limit"

    fills = broker.step_bar(_bar(3, "86", "90", "85", "89"))
    assert fills
    assert broker.positions[SYM].signed_contracts == Decimal("0")


def test_sell_stop_limit_gap_far_below_limit_price_may_not_fill() -> None:
    """Stop-Limit 触发后按限价委托：跳空远低于限价时不应成交（真实语义）。"""
    broker = _broker_with_long()
    _stop_limit(broker, stop="90", price="89")

    fills = broker.step_bar(_bar(2, "80", "81", "79", "80"))
    # 触发但限价 89 高于全 bar 区间 -> 不成交，仓位保留
    assert fills == []
    assert broker.positions[SYM].signed_contracts > Decimal("0")


def test_sell_stop_limit_not_triggered_by_upward_move() -> None:
    """无方向的区间判定会让 SELL 止损在上行时误触发——必须不触发。"""
    broker = _broker_with_long()
    res = _stop_limit(broker, stop="90", price="89")

    fills = broker.step_bar(_bar(2, "100", "110", "99", "108"))
    assert fills == []
    assert broker.orders[res.id].order_type == "stop_limit"


# --------------------------------------------------------------------------- #
# BUY 止损（空头）
# --------------------------------------------------------------------------- #


def _broker_with_short(qty: str = "1") -> SimulatedBroker:
    broker = SimulatedBroker(
        {SYM: _fut_inst()},
        BacktestConfig(initial_cash=Decimal("100000")),
    )
    broker.step_bar(_bar(0, "100", "101", "99", "100"))
    broker.submit_market_order(SYM, Side.SELL, Decimal(qty))
    broker.step_bar(_bar(1, "100", "101", "99", "100"))
    assert broker.positions[SYM].signed_contracts < Decimal("0")
    return broker


def _buy_stop_limit(broker: SimulatedBroker, *, stop: str, price: str, qty: str = "1"):
    return broker.submit_stop_limit_order(
        SYM,
        Side.BUY,
        Decimal(qty),
        Decimal(price),
        Decimal(stop),
        reduce_only=True,
    )


def test_buy_stop_limit_triggers_on_upward_cross() -> None:
    broker = _broker_with_short()
    res = _buy_stop_limit(broker, stop="110", price="111")

    fills = broker.step_bar(_bar(2, "105", "112", "104", "111"))
    assert fills, "价格上行穿过触发价必须成交"
    assert broker.orders[res.id].order_type == "limit"
    assert broker.positions[SYM].signed_contracts == Decimal("0")


def test_buy_stop_limit_triggers_on_gap_up_open() -> None:
    """跳空高开涨破触发价必须**触发**；限价 111 低于市价 115，本 bar 不成交。"""
    broker = _broker_with_short()
    res = _buy_stop_limit(broker, stop="110", price="111")

    fills = broker.step_bar(_bar(2, "115", "116", "114", "115"))
    assert broker.orders[res.id].order_type == "limit", "跳空高开必须触发"
    assert fills == []
    assert broker.positions[SYM].signed_contracts < Decimal("0")


def test_buy_stop_limit_not_triggered_by_downward_move() -> None:
    broker = _broker_with_short()
    res = _buy_stop_limit(broker, stop="110", price="111")

    fills = broker.step_bar(_bar(2, "100", "101", "90", "92"))
    assert fills == []
    assert broker.orders[res.id].order_type == "stop_limit"


# --------------------------------------------------------------------------- #
# 校验与幂等
# --------------------------------------------------------------------------- #


def test_stop_limit_rejects_invalid_prices_and_min_amount() -> None:
    broker = _broker_with_long()
    with pytest.raises(Exception):
        _stop_limit(broker, stop="0", price="89")
    with pytest.raises(Exception):
        _stop_limit(broker, stop="90", price="0")
    with pytest.raises(Exception):
        _stop_limit(broker, stop="90", price="89", qty="0.001")


def test_stop_limit_reduce_only_direction_is_enforced() -> None:
    """多头持仓下 BUY 方向的 reduce_only 止损单必须被拒。"""
    broker = _broker_with_long()
    with pytest.raises(Exception):
        _buy_stop_limit(broker, stop="110", price="111")


def test_stop_limit_duplicate_client_id_rejected() -> None:
    broker = _broker_with_long()
    broker.submit_stop_limit_order(
        SYM, Side.SELL, Decimal("1"), Decimal("89"), Decimal("90"),
        reduce_only=True, client_id="dup-1",
    )
    with pytest.raises(Exception):
        broker.submit_stop_limit_order(
            SYM, Side.SELL, Decimal("1"), Decimal("89"), Decimal("90"),
            reduce_only=True, client_id="dup-1",
        )


def test_stop_limit_triggers_only_once() -> None:
    """触发后 order_type 变为 limit，不会被重复触发或重复成交。"""
    broker = _broker_with_long(qty="2")
    res = _stop_limit(broker, stop="90", price="89", qty="2")

    fills_first: List[object] = broker.step_bar(_bar(2, "95", "96", "88", "89"))
    assert fills_first
    assert broker.positions[SYM].signed_contracts == Decimal("0")
    # 后续 bar 不应再产生成交
    assert broker.step_bar(_bar(3, "88", "89", "87", "88")) == []
    assert broker.orders[res.id].order_type == "limit"
