# -*- coding: utf-8 -*-
"""追踪止损与保本位迁移计算辅助模块（P2-02）。

从 ``runner.py`` 拆分而来，封装：
* :func:`compute_trailing_stop_price`：按 ATR 距离与激活门控计算新的追踪止损触发价；
* :func:`compute_breakeven_stop_price`：按入场均价与手续费缓冲计算保本位止损价。
"""

from __future__ import annotations

from decimal import Decimal
from typing import Optional

from exexec.exchanges.common import quantize_to_step
from exexec.models import ZERO

from .intent import TradeDirection

__all__ = [
    "compute_trailing_stop_price",
    "compute_breakeven_stop_price",
]

ONE = Decimal("1")


def compute_trailing_stop_price(
    direction: TradeDirection,
    *,
    reference_price: Decimal,
    atr: Decimal,
    current_stop: Decimal,
    trailing_atr_mult: Decimal,
    price_tick: Decimal,
    avg_entry_price: Optional[Decimal] = None,
    trailing_activation_atr_mult: Optional[Decimal] = None,
) -> Optional[Decimal]:
    """计算单向推进后的追踪止损触发价；若未满足推进条件返回 ``None``。"""
    if (
        trailing_atr_mult <= ZERO
        or atr <= ZERO
        or reference_price <= ZERO
        or current_stop <= ZERO
    ):
        return None

    act_mult = trailing_activation_atr_mult
    if direction == TradeDirection.LONG:
        if avg_entry_price is not None:
            if reference_price <= avg_entry_price:
                return None
            if (
                act_mult is not None
                and act_mult > ZERO
                and (reference_price - avg_entry_price) < act_mult * atr
            ):
                return None
        raw_trail = reference_price - trailing_atr_mult * atr
        q_trail = quantize_to_step(raw_trail, price_tick)
        if q_trail <= current_stop or q_trail >= reference_price:
            return None
        return q_trail

    if avg_entry_price is not None:
        if reference_price >= avg_entry_price:
            return None
        if (
            act_mult is not None
            and act_mult > ZERO
            and (avg_entry_price - reference_price) < act_mult * atr
        ):
            return None
    raw_trail = reference_price + trailing_atr_mult * atr
    q_trail = quantize_to_step(raw_trail, price_tick)
    if q_trail >= current_stop or q_trail <= reference_price:
        return None
    return q_trail


def compute_breakeven_stop_price(
    direction: TradeDirection,
    *,
    avg_entry_price: Decimal,
    current_stop: Decimal,
    fee_buffer: Decimal,
    price_tick: Decimal,
) -> Optional[Decimal]:
    """计算 TP1 成交后向保本位迁移的止损触发价；若当前止损已更优返回 ``None``。"""
    if avg_entry_price <= ZERO or current_stop <= ZERO:
        return None
    buf = max(ZERO, fee_buffer)
    if direction == TradeDirection.LONG:
        raw_be = avg_entry_price * (ONE + buf)
        q_be = quantize_to_step(raw_be, price_tick)
        if q_be <= current_stop:
            return None
        return q_be
    raw_be = avg_entry_price * (ONE - buf)
    q_be = quantize_to_step(raw_be, price_tick)
    if q_be <= ZERO or q_be >= current_stop:
        return None
    return q_be
