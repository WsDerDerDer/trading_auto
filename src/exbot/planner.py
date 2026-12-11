# -*- coding: utf-8 -*-
"""交易执行计划构建器（P2-02）。

从 ``runner.py`` 拆分而来，负责：
* :class:`PlannedOrder` 与 :class:`ExecutionPlan` 结构定义；
* 拆单数量分配、Stop-Limit 保护价计算、止损/分批止盈单构造；
* 含账号前缀的确定性 ``client_id`` 派生；
* 离线/启动对账兜底精度查询 :func:`default_precision_for_symbol`。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from exexec.exchanges.common import floor_to_step, make_client_id, quantize_to_step
from exexec.models import ZERO, MarketPrecision, Side

from .intent import ExecutionMode, TradeDirection, TradeIntent
from .risk import RiskCheckResult

__all__ = [
    "DEFAULT_STOP_LIMIT_SLIPPAGE_PCT",
    "PlannedOrder",
    "ExecutionPlan",
    "default_precision_for_symbol",
    "_split_qty",
    "_stop_limit_price",
    "_build_sl_order",
    "_build_tp_orders",
    "build_execution_plan",
    "make_strategy_client_id",
    "parse_strategy_from_client_id",
]

ONE = Decimal("1")

#: 默认 Stop-Limit 止损限价滑点保护（0.20%）。
DEFAULT_STOP_LIMIT_SLIPPAGE_PCT = Decimal("0.002")

from routing.strategy_registry import DEFAULT_STRATEGY_REGISTRY, StrategyRegistry
from .asset_profile import parse_symbol_currencies

#: 精确 base 币种兜底精度配置表（P1-4：杜绝 ETHFI->ETH、RESOLV->SOL 子串误判）。
_PRECISION_PROFILE_BY_BASE: Dict[str, MarketPrecision] = {
    "SOXL": MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    ),
    "BTC": MarketPrecision(
        amount_step=Decimal("0.001"),
        price_tick=Decimal("0.1"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.001"),
    ),
    "ETH": MarketPrecision(
        amount_step=Decimal("0.001"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.001"),
    ),
    "SOL": MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    ),
    "BNB": MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    ),
    "XRP": MarketPrecision(
        amount_step=Decimal("0.1"),
        price_tick=Decimal("0.0001"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.1"),
    ),
    "DOGE": MarketPrecision(
        amount_step=Decimal("1"),
        price_tick=Decimal("0.00001"),
        min_notional=Decimal("5"),
        min_amount=Decimal("1"),
    ),
    "ADA": MarketPrecision(
        amount_step=Decimal("1"),
        price_tick=Decimal("0.0001"),
        min_notional=Decimal("5"),
        min_amount=Decimal("1"),
    ),
    "AVAX": MarketPrecision(
        amount_step=Decimal("0.1"),
        price_tick=Decimal("0.001"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.1"),
    ),
    "LINK": MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.001"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    ),
    "SUI": MarketPrecision(
        amount_step=Decimal("0.1"),
        price_tick=Decimal("0.0001"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.1"),
    ),
}

# 向后兼容别名
_PRECISION_PROFILE_BY_PREFIX: Dict[str, MarketPrecision] = _PRECISION_PROFILE_BY_BASE

_FALLBACK_GENERIC_PRECISION = MarketPrecision(
    amount_step=Decimal("0.0001"),
    price_tick=Decimal("0.1"),
    min_notional=Decimal("10"),
    min_amount=Decimal("0.0001"),
)


@dataclass(frozen=True)
class PlannedOrder:
    """待执行的单笔结构化订单。"""

    role: str  # "entry" | "stop_loss" | "take_profit" | "force_exit" | "emergency_close"
    symbol: str
    side: Side
    order_type: str  # "limit" | "market" | "stop_limit" | "stop_market"
    qty: Decimal
    price: Optional[Decimal]
    stop_price: Optional[Decimal] = None
    post_only: bool = False
    reduce_only: bool = False
    margin: bool = False
    client_id: Optional[str] = None
    time_in_force: Optional[str] = None
    position_side: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "role": self.role,
            "symbol": self.symbol,
            "side": str(self.side),
            "order_type": self.order_type,
            "qty": str(self.qty),
            "price": str(self.price) if self.price is not None else None,
            "stop_price": str(self.stop_price) if self.stop_price is not None else None,
            "post_only": self.post_only,
            "reduce_only": self.reduce_only,
            "margin": self.margin,
            "client_id": self.client_id,
        }
        if self.time_in_force is not None:
            out["time_in_force"] = self.time_in_force
        if self.position_side is not None:
            out["position_side"] = self.position_side
        return out


@dataclass(frozen=True)
class ExecutionPlan:
    """由 TradeIntent + RiskCheckResult 生成的完整执行计划。"""

    intent_id: str
    symbol: str
    direction: TradeDirection
    execution_mode: ExecutionMode
    effective_leverage: Decimal
    us_open_capped: bool
    total_qty: Decimal
    entry_orders: Tuple[PlannedOrder, ...]
    stop_loss_order: PlannedOrder
    take_profit_orders: Tuple[PlannedOrder, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent_id": self.intent_id,
            "symbol": self.symbol,
            "direction": str(self.direction),
            "execution_mode": str(self.execution_mode),
            "effective_leverage": str(self.effective_leverage),
            "us_open_capped": self.us_open_capped,
            "total_qty": str(self.total_qty),
            "entry_orders": [o.to_dict() for o in self.entry_orders],
            "stop_loss_order": self.stop_loss_order.to_dict(),
            "take_profit_orders": [o.to_dict() for o in self.take_profit_orders],
        }


def infer_precision_from_price(reference_price: Optional[Decimal]) -> MarketPrecision:
    """L4 价格量级动态推导兜底精度（防止低价币被 0.1 tick 量化归零）。"""
    if reference_price is None or reference_price <= ZERO:
        return _FALLBACK_GENERIC_PRECISION
    px = Decimal(str(reference_price))
    if px >= Decimal("1000"):
        return MarketPrecision(
            amount_step=Decimal("0.001"),
            price_tick=Decimal("0.1"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.001"),
        )
    if px >= Decimal("10"):
        return MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.01"),
        )
    if px >= Decimal("1"):
        return MarketPrecision(
            amount_step=Decimal("0.1"),
            price_tick=Decimal("0.001"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.1"),
        )
    if px >= Decimal("0.05"):
        return MarketPrecision(
            amount_step=Decimal("1"),
            price_tick=Decimal("0.0001"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("1"),
        )
    if px >= Decimal("0.001"):
        return MarketPrecision(
            amount_step=Decimal("10"),
            price_tick=Decimal("0.00001"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("10"),
        )
    return MarketPrecision(
        amount_step=Decimal("100"),
        price_tick=Decimal("0.0000001"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
        min_amount=Decimal("100"),
    )


def default_precision_for_symbol(
    symbol: str,
    *,
    overrides: Optional[Mapping[str, MarketPrecision]] = None,
    asset_profile: Optional[Any] = None,
    reference_price: Optional[Decimal] = None,
) -> MarketPrecision:
    """按标的名称提供离线/启动对账兜底精度（四级查表，杜绝子串误判）。"""
    if overrides and symbol in overrides:
        return overrides[symbol]
    if asset_profile is not None:
        pf = getattr(asset_profile, "precision_fallback", None)
        if isinstance(pf, MarketPrecision):
            return pf
        if isinstance(pf, Mapping):
            try:
                return MarketPrecision(
                    amount_step=Decimal(str(pf.get("amount_step", "0.01"))),
                    price_tick=Decimal(str(pf.get("price_tick", "0.01"))),
                    min_notional=Decimal(str(pf.get("min_notional", "5"))),
                    min_amount=Decimal(str(pf.get("min_amount", pf.get("amount_step", "0.01")))),
                )
            except Exception:
                pass
    base, _, _ = parse_symbol_currencies(symbol)
    if base and base in _PRECISION_PROFILE_BY_BASE:
        return _PRECISION_PROFILE_BY_BASE[base]
    if reference_price is not None and reference_price > ZERO:
        return infer_precision_from_price(reference_price)
    return _FALLBACK_GENERIC_PRECISION


def _split_qty(total_qty: Decimal, n: int, step: Decimal) -> List[Decimal]:
    """把总数量均匀切成 n 份并按 step 向下取整，余数按 step 量化后归入最后一笔（AUD-EX-P2-03）。"""
    q_total = floor_to_step(total_qty, step)
    if q_total <= ZERO:
        return []
    if n <= 1:
        return [q_total]
    per = floor_to_step(q_total / Decimal(n), step)
    if per <= ZERO:
        return [q_total]
    slices = [per] * (n - 1)
    rem = floor_to_step(q_total - per * Decimal(n - 1), step)
    if rem > ZERO:
        slices.append(rem)
    return slices


def _allocate_tp_qtys(
    total_qty: Decimal,
    ratios: Sequence[Decimal],
    step: Decimal,
    min_amt: Decimal,
) -> List[Tuple[int, Decimal]]:
    """按权重将 TP 总数量分配到各可行档位（AUD-EX-P2-03）。

    保证：
    * 所有返回档位数量均满足 ``q >= min_amt`` 且为 ``step`` 的整数倍；
    * 当某档因低于 ``min_amt`` 被跳过时，按权重重新分配至剩余可行档位（最大余数法），
      不盲目全部堆积至末档；
    * 分配总量严格 ``<= floor_to_step(total_qty, step) <= total_qty``。
    """
    q_total = floor_to_step(total_qty, step)
    if q_total < min_amt or not ratios:
        return []
    active: List[Tuple[int, Decimal]] = [
        (idx, r) for idx, r in enumerate(ratios) if r > ZERO
    ]
    if not active:
        return []
    total_ratio = sum((r for _, r in active), ZERO)
    if total_ratio <= ZERO:
        return []
    budget = q_total if total_ratio >= ONE else floor_to_step(q_total * total_ratio, step)
    if budget < min_amt:
        return []

    while active:
        active_sum = sum((r for _, r in active), ZERO)
        if active_sum <= ZERO:
            return []
        exact_shares: List[Tuple[int, Decimal, Decimal, Decimal]] = []
        allocated = ZERO
        for idx, ratio in active:
            exact = (budget * ratio) / active_sum
            base = floor_to_step(exact, step)
            frac = exact - base
            exact_shares.append((idx, ratio, base, frac))
            allocated += base

        rem = floor_to_step(budget - allocated, step)
        qtys: Dict[int, Decimal] = {idx: base for idx, _, base, _ in exact_shares}
        if rem >= step:
            extra_steps = int((rem / step).to_integral_value())
            # 最大余数法按步长分配尾差；余数相同时偏置靠后档位，保持无跳档场景与既有行为一致
            order = sorted(exact_shares, key=lambda item: (-item[3], -item[0]))
            for i in range(extra_steps):
                target_idx = order[i % len(order)][0]
                qtys[target_idx] = floor_to_step(qtys[target_idx] + step, step)

        infeasible = [
            (idx, ratio, qtys[idx])
            for idx, ratio, base, frac in exact_shares
            if (base + frac) < min_amt or qtys[idx] < min_amt
        ]
        if not infeasible:
            return [(idx, qtys[idx]) for idx, _ in active if qtys[idx] >= min_amt]

        # 每次剔除权重最小（同权重剔除靠后）的一档不可行档位并按权重重算
        drop_idx = min(infeasible, key=lambda item: (item[1], item[2], -item[0]))[0]
        active = [(idx, ratio) for idx, ratio in active if idx != drop_idx]

    return []


def _stop_limit_price(
    direction: TradeDirection,
    stop_price: Decimal,
    tick: Decimal,
    slippage_pct: Decimal = DEFAULT_STOP_LIMIT_SLIPPAGE_PCT,
) -> Decimal:
    """根据触发价与允许滑点比例计算 Stop-Limit 的限价委托价格。"""
    q_stop = quantize_to_step(stop_price, tick)
    if slippage_pct <= ZERO or q_stop <= ZERO:
        return q_stop
    if direction == TradeDirection.LONG:
        q_lim = floor_to_step(q_stop * (ONE - slippage_pct), tick)
        return q_lim if q_lim > ZERO else q_stop
    raw_lim = q_stop * (ONE + slippage_pct)
    q_lim = quantize_to_step(raw_lim, tick)
    if q_lim < raw_lim:
        q_lim = q_lim + tick
    return q_lim


def _scoped_prefix(default_prefix: str, account_prefix: Optional[str]) -> str:
    """若账号配置了唯一 ``client_id_prefix``，将其拼入角色前缀以防跨账号碰撞。"""
    clean = str(account_prefix or "").strip()
    if not clean:
        return default_prefix
    role_tag = default_prefix[-2:] if len(default_prefix) >= 2 else default_prefix
    return f"{clean[:6]}{role_tag}"


def _resolve_order_client_id(
    default_prefix: str,
    role: str,
    intent: TradeIntent,
    seq: int,
    *,
    extra: str,
    suffix: Optional[str] = None,
    client_id_prefix: Optional[str] = None,
) -> str:
    """当 intent.strategy_id 非空时统一派生策略级 client_id（<= 32 纯字母数字 ASCII 字符）。"""
    sid = str(getattr(intent, "strategy_id", None) or "").strip()
    if sid:
        iid_key = f"{intent.intent_id}:{suffix}" if suffix else intent.intent_id
        return make_strategy_client_id(client_id_prefix, sid, role, iid_key, seq=seq)
    prefix = _scoped_prefix(default_prefix, client_id_prefix)
    # AUD-EX-P1-05: strategy_id 缺省时将 intent_id:suffix 哈希入短摘要，避免丢弃 suffix 或按 intent_id[:4] 截断碰撞
    if suffix:
        hash_input = f"{intent.intent_id}:{suffix}"
    elif extra:
        hash_input = f"{intent.intent_id}:{extra}"
    else:
        hash_input = str(intent.intent_id or "")
    short_digest = _hashlib.sha1(hash_input.encode("utf-8")).hexdigest()[:8]
    return make_client_id(prefix, intent.symbol, seq, extra=short_digest)


def resolve_order_position_side(
    intent: TradeIntent,
    *,
    hedge_mode: bool = False,
) -> Optional[str]:
    """根据账户持仓模式解析订单的 position_side（单一真源，D4）。

    单向持仓（hedge_mode=False）下严禁下发 LONG/SHORT positionSide（否则 Binance 返回 -4061），
    始终返回 None；双向持仓（hedge_mode=True）下优先使用 intent.position_side，缺省按方向派生。
    """
    if not hedge_mode:
        return None
    raw_ps = getattr(intent, "position_side", None)
    if raw_ps is not None and str(raw_ps).strip():
        ps = str(raw_ps).strip().upper()
        if ps in ("LONG", "SHORT"):
            return ps
    return "LONG" if intent.direction == TradeDirection.LONG else "SHORT"


_resolve_order_position_side = resolve_order_position_side


def _build_sl_order(
    intent: TradeIntent,
    qty: Decimal,
    stop_price: Decimal,
    precision: MarketPrecision,
    *,
    suffix: Optional[str] = None,
    stop_limit_slippage_pct: Decimal = DEFAULT_STOP_LIMIT_SLIPPAGE_PCT,
    client_id_prefix: Optional[str] = None,
    hedge_mode: bool = False,
) -> PlannedOrder:
    exit_side = Side.SELL if intent.direction == TradeDirection.LONG else Side.BUY
    q_qty = floor_to_step(qty, precision.amount_step)
    q_stop = quantize_to_step(stop_price, precision.price_tick)
    q_limit = _stop_limit_price(
        intent.direction, q_stop, precision.price_tick, stop_limit_slippage_pct
    )
    extra = f"{intent.intent_id[:5]}{suffix}" if suffix else intent.intent_id[:8]
    cid = _resolve_order_client_id(
        "exsl",
        "stop_loss",
        intent,
        0,
        extra=extra,
        suffix=suffix,
        client_id_prefix=client_id_prefix,
    )
    return PlannedOrder(
        role="stop_loss",
        symbol=intent.symbol,
        side=exit_side,
        order_type="stop_limit",
        qty=q_qty,
        price=q_limit,
        stop_price=q_stop,
        post_only=False,
        reduce_only=True,
        margin=intent.market_type.is_margin,
        client_id=cid,
        position_side=_resolve_order_position_side(intent, hedge_mode=hedge_mode),
    )


def _build_tp_orders(
    intent: TradeIntent,
    qty: Decimal,
    precision: MarketPrecision,
    *,
    suffix: Optional[str] = None,
    client_id_prefix: Optional[str] = None,
    hedge_mode: bool = False,
) -> Tuple[PlannedOrder, ...]:
    exit_side = Side.SELL if intent.direction == TradeDirection.LONG else Side.BUY
    step = precision.amount_step
    tick = precision.price_tick
    min_amt = precision.min_amount or step
    q_total = floor_to_step(qty, step)
    tp_orders: List[PlannedOrder] = []
    allocations = _allocate_tp_qtys(
        q_total,
        [t.ratio for t in intent.take_profits],
        step,
        min_amt,
    )
    for idx, q_tp in allocations:
        tp = intent.take_profits[idx]
        q_tp_px = quantize_to_step(tp.price, tick)
        extra = f"{intent.intent_id[:4]}{suffix}" if suffix else intent.intent_id[:6]
        cid = _resolve_order_client_id(
            "extp",
            "take_profit",
            intent,
            idx,
            extra=extra,
            suffix=suffix,
            client_id_prefix=client_id_prefix,
        )
        tp_orders.append(
            PlannedOrder(
                role="take_profit",
                symbol=intent.symbol,
                side=exit_side,
                order_type="limit",
                qty=q_tp,
                price=q_tp_px,
                post_only=False,
                reduce_only=True,
                margin=intent.market_type.is_margin,
                client_id=cid,
                position_side=_resolve_order_position_side(intent, hedge_mode=hedge_mode),
            )
        )
    return tuple(tp_orders)


def build_execution_plan(
    intent: TradeIntent,
    risk_res: RiskCheckResult,
    precision: MarketPrecision,
    *,
    slices: int = 3,
    stop_limit_slippage_pct: Decimal = DEFAULT_STOP_LIMIT_SLIPPAGE_PCT,
    client_id_prefix: Optional[str] = None,
    hedge_mode: bool = False,
) -> ExecutionPlan:
    """根据通过风控预检的 :class:`RiskCheckResult` 构建确定性执行计划。"""
    if stop_limit_slippage_pct < ZERO:
        raise ValueError("stop_limit_slippage_pct 必须 >= 0")
    if not risk_res.approved or risk_res.suggested_qty <= ZERO:
        raise ValueError("风控预检未通过，无法生成 ExecutionPlan")

    entry_side = Side.BUY if intent.direction == TradeDirection.LONG else Side.SELL
    exit_side = entry_side.opposite
    is_margin = intent.market_type.is_margin
    eff_position_side = _resolve_order_position_side(intent, hedge_mode=hedge_mode)
    total_qty = risk_res.suggested_qty
    step = precision.amount_step
    tick = precision.price_tick
    min_amt = precision.min_amount or step

    entry_prefix = _scoped_prefix("exbot", client_id_prefix)
    sl_prefix = _scoped_prefix("exsl", client_id_prefix)
    tp_prefix = _scoped_prefix("extp", client_id_prefix)

    entry_orders: List[PlannedOrder] = []
    if intent.execution_mode == ExecutionMode.MARKET:
        entry_orders.append(
            PlannedOrder(
                role="entry",
                symbol=intent.symbol,
                side=entry_side,
                order_type="market",
                qty=total_qty,
                price=risk_res.quantized_entry,
                post_only=False,
                reduce_only=False,
                margin=is_margin,
                client_id=_resolve_order_client_id("exbot", "entry", intent, 0, extra=intent.intent_id[:8], client_id_prefix=client_id_prefix),
                position_side=eff_position_side,
            )
        )
    elif intent.execution_mode == ExecutionMode.IOC:
        entry_orders.append(
            PlannedOrder(
                role="entry",
                symbol=intent.symbol,
                side=entry_side,
                order_type="limit",
                qty=total_qty,
                price=risk_res.quantized_entry,
                post_only=False,
                reduce_only=False,
                margin=is_margin,
                time_in_force="IOC",
                client_id=_resolve_order_client_id("exbot", "entry", intent, 0, extra=intent.intent_id[:8], client_id_prefix=client_id_prefix),
                position_side=eff_position_side,
            )
        )
    elif intent.execution_mode == ExecutionMode.BRACKET:
        entry_orders.append(
            PlannedOrder(
                role="entry",
                symbol=intent.symbol,
                side=entry_side,
                order_type="limit",
                qty=total_qty,
                price=risk_res.quantized_entry,
                post_only=True,
                reduce_only=False,
                margin=is_margin,
                client_id=_resolve_order_client_id("exbot", "entry", intent, 0, extra=intent.intent_id[:8], client_id_prefix=client_id_prefix),
                position_side=eff_position_side,
            )
        )
    elif intent.execution_mode == ExecutionMode.DCA and intent.entry_zone is not None:
        low, high = intent.entry_zone
        parts = _split_qty(total_qty, max(1, slices), step)
        n = len(parts)
        for idx, q in enumerate(parts):
            frac = Decimal(idx) / Decimal(max(1, n - 1)) if n > 1 else Decimal("0.5")
            raw_px = (high - (high - low) * frac) if entry_side is Side.BUY else (low + (high - low) * frac)
            q_px = quantize_to_step(raw_px, tick)
            entry_orders.append(
                PlannedOrder(
                    role="entry",
                    symbol=intent.symbol,
                    side=entry_side,
                    order_type="limit",
                    qty=q,
                    price=q_px,
                    post_only=True,
                    reduce_only=False,
                    margin=is_margin,
                    client_id=_resolve_order_client_id("exbot", "entry", intent, idx, extra=intent.intent_id[:6], client_id_prefix=client_id_prefix),
                position_side=eff_position_side,
                )
            )
    else:
        parts = _split_qty(total_qty, max(1, slices), step)
        for idx, q in enumerate(parts):
            entry_orders.append(
                PlannedOrder(
                    role="entry",
                    symbol=intent.symbol,
                    side=entry_side,
                    order_type="limit",
                    qty=q,
                    price=risk_res.quantized_entry,
                    post_only=False,
                    reduce_only=False,
                    margin=is_margin,
                    client_id=_resolve_order_client_id("exbot", "entry", intent, idx, extra=intent.intent_id[:6], client_id_prefix=client_id_prefix),
                position_side=eff_position_side,
                )
            )

    sl_qty = floor_to_step(total_qty, step)
    sl_limit = _stop_limit_price(
        intent.direction,
        risk_res.quantized_stop_loss,
        tick,
        stop_limit_slippage_pct,
    )
    sl_order = PlannedOrder(
        role="stop_loss",
        symbol=intent.symbol,
        side=exit_side,
        order_type="stop_limit",
        qty=sl_qty,
        price=sl_limit,
        stop_price=risk_res.quantized_stop_loss,
        post_only=False,
        reduce_only=True,
        margin=is_margin,
        client_id=_resolve_order_client_id("exsl", "stop_loss", intent, 0, extra=intent.intent_id[:8], client_id_prefix=client_id_prefix),
        position_side=eff_position_side,
    )

    tp_orders: List[PlannedOrder] = []
    tp_allocations = _allocate_tp_qtys(
        total_qty,
        [t.ratio for t in intent.take_profits],
        step,
        min_amt,
    )
    for idx, q_tp in tp_allocations:
        tp = intent.take_profits[idx]
        q_tp_px = quantize_to_step(tp.price, tick)
        tp_orders.append(
            PlannedOrder(
                role="take_profit",
                symbol=intent.symbol,
                side=exit_side,
                order_type="limit",
                qty=q_tp,
                price=q_tp_px,
                post_only=False,
                reduce_only=True,
                margin=is_margin,
                client_id=_resolve_order_client_id("extp", "take_profit", intent, idx, extra=intent.intent_id[:6], client_id_prefix=client_id_prefix),
                position_side=eff_position_side,
            )
        )

    return ExecutionPlan(
        intent_id=intent.intent_id,
        symbol=intent.symbol,
        direction=intent.direction,
        execution_mode=intent.execution_mode,
        effective_leverage=risk_res.effective_leverage,
        us_open_capped=risk_res.us_open_capped,
        total_qty=total_qty,
        entry_orders=tuple(entry_orders),
        stop_loss_order=sl_order,
        take_profit_orders=tuple(tp_orders),
    )


# --------------------------------------------------------------------------- #
# v3.2 Strategy-Scoped Deterministic Client IDs (<= 32 ASCII chars)
# --------------------------------------------------------------------------- #

import hashlib as _hashlib
import re as _re

_ROLE_TAG_MAP: Dict[str, str] = {
    "entry": "en",
    "stop_loss": "sl",
    "sl": "sl",
    "trailing_stop": "tr",
    "take_profit": "tp",
    "tp": "tp",
    "force_exit": "fx",
    "emergency_close": "ec",
    "sl_failsafe": "sf",
}

_STRAT_TAG_TO_CANON: Dict[str, str] = {
    "rbot": "RBOT",
    "dmrr": "DMRR",
    "bbss": "BBSS",
}


def _clean_ascii(text: str) -> str:
    return _re.sub(r"[^A-Za-z0-9]", "", str(text or ""))


_BASE36_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"
_ALNUM_STRATEGY_CID_RE = _re.compile(
    r"^[a-z0-9]{1,4}S([a-z0-9]{1,8})R[a-z0-9]{2}H[0-9a-f]{8}Q[a-z0-9]{1,6}$"
)


def _encode_base36(n: int, *, max_len: int = 4) -> str:
    """将非负整数编码为定界 base36（避免 str(seq)[:3] 在 seq=100 vs 1000 时碰撞）。"""
    val = max(0, int(n))
    limit = 36 ** max_len
    if val >= limit:
        val = val % limit
    if val == 0:
        return "0"
    chars: List[str] = []
    while val > 0:
        val, rem = divmod(val, 36)
        chars.append(_BASE36_ALPHABET[rem])
    return "".join(reversed(chars))


def make_strategy_client_id(
    account_prefix: Optional[str],
    strategy_id: str,
    role: str,
    intent_id: str,
    seq: int = 0,
    *,
    registry: Optional[StrategyRegistry] = None,
) -> str:
    """Build a deterministic OKX-safe alphanumeric strategy client_id (strictly ``^[A-Za-z0-9]{1,32}$``).

    Format (AUD-EX-P0-03 / AUD-EX-P1-05):
    ``<acc1..4>S<strat1..8>R<role2>H<hash8>Q<seq_b36>`` (max 30 chars <= 32).
    All payload segments are lowercase ``[a-z0-9]`` while uppercase ``S/R/H/Q`` serve as
    unambiguous pure-alphanumeric delimiters so :func:`parse_strategy_from_client_id`
    round-trips custom strategies cleanly without underscores.
    """
    reg = registry if registry is not None else DEFAULT_STRATEGY_REGISTRY
    acc = (_clean_ascii(account_prefix or "ex").lower() or "ex")[:4]
    raw_sid = str(strategy_id or "def").strip()
    strat = reg.client_tag_for(raw_sid) if raw_sid else "def"
    strat = (_clean_ascii(strat).lower() or "def")[:8]

    rtag = _ROLE_TAG_MAP.get(str(role or "").strip().lower())
    if not rtag:
        rtag = (_clean_ascii(role).lower() or "od")[:2]
    if len(rtag) < 2:
        rtag = rtag.ljust(2, "x")

    iid_digest = _hashlib.sha1(str(intent_id or "").encode("utf-8")).hexdigest()[:8]
    seq_s = _encode_base36(seq, max_len=4)
    cid = f"{acc}S{strat}R{rtag}H{iid_digest}Q{seq_s}"
    return cid[:32]


def parse_strategy_from_client_id(
    client_id: Optional[str],
    *,
    registry: Optional[StrategyRegistry] = None,
) -> Optional[str]:
    """Extract canonical strategy ID via StrategyRegistry from a strategy client_id.

    Supports both the OKX-safe pure-alphanumeric format (``<acc>S<strat>R<role>H<hash>Q<seq>``)
    and legacy underscore-delimited IDs (``<acc>_<strat>_<role>_<hash>_<seq>``).
    """
    if not client_id:
        return None
    raw = str(client_id).strip()
    if not raw:
        return None

    strat_tag: Optional[str] = None
    if "_" in raw:
        parts = raw.split("_")
        if len(parts) >= 5 and parts[1]:
            strat_tag = parts[1].lower()
    else:
        m = _ALNUM_STRATEGY_CID_RE.match(raw)
        if m:
            strat_tag = m.group(1).lower()

    if not strat_tag:
        return None
    reg = registry if registry is not None else DEFAULT_STRATEGY_REGISTRY
    resolved = reg.resolve_from_tag(strat_tag)
    if resolved:
        return resolved
    return _STRAT_TAG_TO_CANON.get(strat_tag, strat_tag.upper())
