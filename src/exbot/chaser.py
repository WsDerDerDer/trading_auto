# -*- coding: utf-8 -*-
"""追价价格与仓位计算辅助模块（P2-02）。

从 ``runner.py`` 拆分而来，封装：
* :func:`maker_chase_target_price`：贴近盘口且满足 Post-Only 的 Maker 追价目标价；
* :func:`taker_chase_target_price`：退化 Taker 跨盘口普通限价目标价；
* :func:`clamp_chase_price`：按最大滑点、止损与止盈安全边界裁剪追价目标价；
* :func:`compute_chase_qty`：含 ``contract_size`` 折算的追价剩余下单数量计算。
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Mapping, Optional

from exexec.exchanges.common import floor_to_step, quantize_to_step
from exexec.models import ZERO, MarketPrecision, to_decimal

from .intent import TradeDirection, TradeIntent

__all__ = [
    "maker_chase_target_price",
    "taker_chase_target_price",
    "clamp_chase_price",
    "compute_chase_qty",
]

ONE = Decimal("1")


def _ticker_field(ticker: Any, name: str) -> Any:
    if isinstance(ticker, Mapping):
        return ticker.get(name)
    return getattr(ticker, name, None)


def maker_chase_target_price(
    direction: TradeDirection,
    ticker: Any,
    tick: Decimal,
) -> Optional[Decimal]:
    """根据最新盘口计算贴近盘口、且满足 Post-Only 的 Maker 追价目标价。"""
    bid_raw = _ticker_field(ticker, "bid")
    ask_raw = _ticker_field(ticker, "ask")
    last_raw = _ticker_field(ticker, "last")
    bid = to_decimal(bid_raw) if bid_raw is not None else None
    ask = to_decimal(ask_raw) if ask_raw is not None else None
    last = to_decimal(last_raw) if last_raw is not None else None

    raw_target: Optional[Decimal] = None
    if direction == TradeDirection.LONG:
        if bid is not None and bid > ZERO and ask is not None and ask > ZERO:
            raw_target = min(bid + tick, ask - tick)
        elif ask is not None and ask > ZERO:
            raw_target = ask - tick
        elif bid is not None and bid > ZERO:
            raw_target = bid
        elif last is not None and last > ZERO:
            raw_target = last - tick
    else:
        if bid is not None and bid > ZERO and ask is not None and ask > ZERO:
            raw_target = max(ask - tick, bid + tick)
        elif bid is not None and bid > ZERO:
            raw_target = bid + tick
        elif ask is not None and ask > ZERO:
            raw_target = ask
        elif last is not None and last > ZERO:
            raw_target = last + tick

    if raw_target is None or raw_target <= ZERO:
        return None
    q_px = quantize_to_step(raw_target, tick)
    return q_px if q_px > ZERO else None


def taker_chase_target_price(
    direction: TradeDirection,
    ticker: Any,
    tick: Decimal,
) -> Optional[Decimal]:
    """根据最新盘口计算退化 Taker（跨盘口普通限价）目标价。"""
    bid_raw = _ticker_field(ticker, "bid")
    ask_raw = _ticker_field(ticker, "ask")
    last_raw = _ticker_field(ticker, "last")
    bid = to_decimal(bid_raw) if bid_raw is not None else None
    ask = to_decimal(ask_raw) if ask_raw is not None else None
    last = to_decimal(last_raw) if last_raw is not None else None

    raw_target: Optional[Decimal] = None
    if direction == TradeDirection.LONG:
        if ask is not None and ask > ZERO:
            raw_target = ask
        elif last is not None and last > ZERO:
            raw_target = last
        elif bid is not None and bid > ZERO:
            raw_target = bid + tick
    else:
        if bid is not None and bid > ZERO:
            raw_target = bid
        elif last is not None and last > ZERO:
            raw_target = last
        elif ask is not None and ask > ZERO:
            raw_target = ask - tick

    if raw_target is None or raw_target <= ZERO:
        return None
    q_px = quantize_to_step(raw_target, tick)
    return q_px if q_px > ZERO else None


def clamp_chase_price(
    intent: TradeIntent,
    target_px: Decimal,
    base_px: Decimal,
    tick: Decimal,
    *,
    max_slippage_pct: Decimal,
    reject_on_slippage_exceeded: bool = False,
) -> Optional[Decimal]:
    """将追价目标限制在最大滑点、止损与止盈几何安全边界内。

    当 ``reject_on_slippage_exceeded=True``（AUD-EX-P1-03）且目标价突破
    ``max_slippage_pct`` 允许范围时，直接返回 ``None`` 拒绝下单而非截断挂远离盘口的无效单。
    """
    px = target_px
    if max_slippage_pct > ZERO and base_px > ZERO:
        if intent.direction == TradeDirection.LONG:
            ceil_px = floor_to_step(base_px * (ONE + max_slippage_pct), tick)
            if ceil_px <= ZERO:
                return None
            if px > ceil_px:
                if reject_on_slippage_exceeded:
                    return None
                px = ceil_px
        else:
            raw_floor = base_px * (ONE - max_slippage_pct)
            floor_px = quantize_to_step(raw_floor, tick)
            if floor_px < raw_floor:
                floor_px = floor_px + tick
            if floor_px <= ZERO:
                return None
            if px < floor_px:
                if reject_on_slippage_exceeded:
                    return None
                px = floor_px

    if intent.direction == TradeDirection.LONG:
        if px <= intent.stop_loss:
            return None
        if any(px >= tp.price for tp in intent.take_profits):
            return None
    else:
        if px >= intent.stop_loss:
            return None
        if any(px <= tp.price for tp in intent.take_profits):
            return None
    return px


def compute_chase_qty(
    intent: TradeIntent,
    target_px: Decimal,
    precision: MarketPrecision,
    *,
    already_filled: Decimal = ZERO,
    risk_budget_quote: Optional[Decimal] = None,
    available_margin_quote: Optional[Decimal] = None,
    effective_leverage: Decimal = ONE,
) -> Decimal:
    """按新追价点位重算剩余可下单数量（严格包含 ``contract_size`` 折算）。"""
    if target_px <= ZERO:
        return ZERO
    stop_dist = abs(target_px - intent.stop_loss)
    if stop_dist <= ZERO:
        return ZERO
    cs = precision.contract_size or ONE
    eff_risk = (
        risk_budget_quote
        if risk_budget_quote is not None and risk_budget_quote > ZERO
        else intent.risk_budget_quote
    )
    risk_qty = eff_risk / (stop_dist * cs)
    max_notional = intent.max_notional_quote
    if available_margin_quote is not None:
        lev = effective_leverage if effective_leverage >= ONE else ONE
        max_notional = min(max_notional, max(ZERO, available_margin_quote) * lev)
    cap_qty = max_notional / (target_px * cs)
    desired_total = floor_to_step(min(risk_qty, cap_qty), precision.amount_step)
    rem = floor_to_step(max(ZERO, desired_total - max(ZERO, already_filled)), precision.amount_step)
    return rem if rem > ZERO else ZERO
