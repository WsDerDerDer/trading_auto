# -*- coding: utf-8 -*-
"""统一策略决策契约（StrategyDecisionEngine，P2-06）。

定义研究回测（``exbacktest``）、组合回放（``PortfolioRunner``）与实盘/影子盘扫盘
（``StrategyScanner + PaperBackend``）共享的无状态决策协议与声明式订单意图契约：

* :class:`MarketSnapshot`：标准化行情与指标快照（全部价格/成交量/ATR 为 ``Decimal``）；
* :class:`AccountState`：标准化账号权益、可用保证金与当前策略持仓状态（全 ``Decimal``）；
* :class:`OrderIntent`：声明式下单/保护/平仓意图（全 ``Decimal``，禁止 ``float`` 参与资金计算）；
* :class:`StrategyDecisionEngine`：无状态策略决策协议（``evaluate(snapshot, account) -> List[OrderIntent]``）；
* :func:`normalize_strategy_signal`：统一适配入口，将策略评估结果（``TradeIntent`` / ``dict`` / 信号对象）
  标准化为声明式 :class:`OrderIntent`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

ZERO = Decimal("0")
ONE = Decimal("1")

__all__ = [
    "OrderIntentType",
    "TakeProfitSpec",
    "MarketSnapshot",
    "AccountState",
    "OrderIntent",
    "StrategyDecisionEngine",
    "CallableDecisionEngine",
    "normalize_strategy_signal",
]


def _to_decimal(val: Any, default: Decimal = ZERO) -> Decimal:
    if val is None:
        return default
    if isinstance(val, Decimal):
        return val
    if isinstance(val, bool):
        raise TypeError(f"Boolean is not a valid Decimal value: {val!r}")
    if isinstance(val, int):
        return Decimal(val)
    return Decimal(str(val))


def _to_opt_decimal(val: Any) -> Optional[Decimal]:
    if val is None or val == "":
        return None
    return _to_decimal(val)


class OrderIntentType(str, Enum):
    """声明式订单意图类型。"""

    MARKET = "market"
    LIMIT = "limit"
    POST_ONLY_LIMIT = "post_only_limit"
    STOP_MARKET = "stop_market"
    TAKE_PROFIT_LIMIT = "take_profit_limit"
    CANCEL = "cancel"


@dataclass(frozen=True)
class TakeProfitSpec:
    """标准化分批止盈目标（全 Decimal）。"""

    price: Decimal
    ratio: Decimal = ONE

    def __post_init__(self) -> None:
        object.__setattr__(self, "price", _to_decimal(self.price))
        object.__setattr__(self, "ratio", _to_decimal(self.ratio, ONE))
        if self.price <= ZERO:
            raise ValueError(f"TakeProfitSpec.price 必须 > 0，当前 {self.price}")
        if self.ratio <= ZERO or self.ratio > ONE:
            raise ValueError(f"TakeProfitSpec.ratio 必须在 (0, 1]，当前 {self.ratio}")


@dataclass(frozen=True)
class MarketSnapshot:
    """无状态策略决策输入的标准化行情快照（全 Decimal）。"""

    symbol: str
    timeframe: str
    ts_ms: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal = ZERO
    atr: Optional[Decimal] = None
    mark_price: Optional[Decimal] = None
    bars: Tuple[Any, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.symbol or "").strip():
            raise ValueError("MarketSnapshot.symbol 不能为空")
        object.__setattr__(self, "symbol", str(self.symbol).strip())
        object.__setattr__(self, "timeframe", str(self.timeframe or "").strip())
        object.__setattr__(self, "ts_ms", int(self.ts_ms))
        object.__setattr__(self, "open", _to_decimal(self.open))
        object.__setattr__(self, "high", _to_decimal(self.high))
        object.__setattr__(self, "low", _to_decimal(self.low))
        object.__setattr__(self, "close", _to_decimal(self.close))
        object.__setattr__(self, "volume", _to_decimal(self.volume, ZERO))
        object.__setattr__(self, "atr", _to_opt_decimal(self.atr))
        mp = _to_opt_decimal(self.mark_price)
        object.__setattr__(self, "mark_price", mp if mp is not None else self.close)
        if not isinstance(self.bars, tuple):
            object.__setattr__(self, "bars", tuple(self.bars))


@dataclass(frozen=True)
class AccountState:
    """无状态策略决策输入的标准化账号与仓位状态（全 Decimal）。"""

    account_id: str
    equity: Decimal
    available_margin: Decimal
    open_position_qty: Decimal = ZERO
    open_position_side: Optional[str] = None
    avg_entry_price: Optional[Decimal] = None
    leverage: Decimal = ONE
    unrealized_pnl: Decimal = ZERO
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "account_id", str(self.account_id or "default").strip() or "default")
        object.__setattr__(self, "equity", _to_decimal(self.equity, ZERO))
        object.__setattr__(self, "available_margin", _to_decimal(self.available_margin, ZERO))
        object.__setattr__(self, "open_position_qty", _to_decimal(self.open_position_qty, ZERO))
        side_norm = str(self.open_position_side).strip().lower() if self.open_position_side else None
        if side_norm not in (None, "long", "short"):
            raise ValueError(f"AccountState.open_position_side 必须为 long/short/None，当前 {self.open_position_side!r}")
        object.__setattr__(self, "open_position_side", side_norm)
        object.__setattr__(self, "avg_entry_price", _to_opt_decimal(self.avg_entry_price))
        object.__setattr__(self, "leverage", _to_decimal(self.leverage, ONE))
        object.__setattr__(self, "unrealized_pnl", _to_decimal(self.unrealized_pnl, ZERO))


@dataclass(frozen=True)
class OrderIntent:
    """统一声明式订单意图（全 Decimal 精度）。"""

    intent_id: str
    strategy_id: str
    symbol: str
    side: str  # "buy" | "sell"
    order_type: OrderIntentType
    qty: Decimal
    price: Optional[Decimal] = None
    trigger_price: Optional[Decimal] = None
    stop_loss: Optional[Decimal] = None
    take_profits: Tuple[TakeProfitSpec, ...] = ()
    reduce_only: bool = False
    time_in_force: str = "GTC"
    leverage: Decimal = ONE
    signal_ts_ms: int = 0
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.intent_id or "").strip():
            raise ValueError("OrderIntent.intent_id 不能为空")
        if not str(self.strategy_id or "").strip():
            raise ValueError("OrderIntent.strategy_id 不能为空")
        if not str(self.symbol or "").strip():
            raise ValueError("OrderIntent.symbol 不能为空")
        side_norm = str(self.side or "").strip().lower()
        if side_norm in ("long", "buy"):
            side_norm = "buy"
        elif side_norm in ("short", "sell"):
            side_norm = "sell"
        else:
            raise ValueError(f"OrderIntent.side 必须为 buy/sell/long/short，当前 {self.side!r}")
        otype = (
            self.order_type
            if isinstance(self.order_type, OrderIntentType)
            else OrderIntentType(str(self.order_type).strip().lower())
        )
        qty_dec = _to_decimal(self.qty, ZERO)
        if otype != OrderIntentType.CANCEL and qty_dec <= ZERO:
            raise ValueError(f"OrderIntent.qty 必须 > 0，当前 {qty_dec}")

        object.__setattr__(self, "intent_id", str(self.intent_id).strip())
        object.__setattr__(self, "strategy_id", str(self.strategy_id).strip())
        object.__setattr__(self, "symbol", str(self.symbol).strip())
        object.__setattr__(self, "side", side_norm)
        object.__setattr__(self, "order_type", otype)
        object.__setattr__(self, "qty", qty_dec)
        object.__setattr__(self, "price", _to_opt_decimal(self.price))
        object.__setattr__(self, "trigger_price", _to_opt_decimal(self.trigger_price))
        object.__setattr__(self, "stop_loss", _to_opt_decimal(self.stop_loss))
        norm_tps: List[TakeProfitSpec] = []
        for tp in self.take_profits or ():
            if isinstance(tp, TakeProfitSpec):
                norm_tps.append(tp)
            elif isinstance(tp, Mapping):
                norm_tps.append(TakeProfitSpec(price=_to_decimal(tp["price"]), ratio=_to_decimal(tp.get("ratio", ONE), ONE)))
            else:
                norm_tps.append(
                    TakeProfitSpec(
                        price=_to_decimal(getattr(tp, "price")),
                        ratio=_to_decimal(getattr(tp, "ratio", ONE), ONE),
                    )
                )
        object.__setattr__(self, "take_profits", tuple(norm_tps))
        object.__setattr__(self, "reduce_only", bool(self.reduce_only))
        object.__setattr__(self, "time_in_force", str(self.time_in_force or "GTC").upper())
        object.__setattr__(self, "leverage", _to_decimal(self.leverage, ONE))
        object.__setattr__(self, "signal_ts_ms", int(self.signal_ts_ms))
        object.__setattr__(self, "reason", str(self.reason or ""))
        if not isinstance(self.metadata, dict):
            object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def id(self) -> str:
        """向后兼容别名，供期待 ``order.id`` 的策略调用方使用。"""
        return self.intent_id

    @property
    def direction(self) -> str:
        return "long" if self.side == "buy" else "short"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent_id": self.intent_id,
            "strategy_id": self.strategy_id,
            "symbol": self.symbol,
            "side": self.side,
            "direction": self.direction,
            "order_type": self.order_type.value,
            "qty": str(self.qty),
            "price": str(self.price) if self.price is not None else None,
            "trigger_price": str(self.trigger_price) if self.trigger_price is not None else None,
            "stop_loss": str(self.stop_loss) if self.stop_loss is not None else None,
            "take_profits": [
                {"price": str(tp.price), "ratio": str(tp.ratio)} for tp in self.take_profits
            ],
            "reduce_only": self.reduce_only,
            "time_in_force": self.time_in_force,
            "leverage": str(self.leverage),
            "signal_ts_ms": self.signal_ts_ms,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class StrategyDecisionEngine(Protocol):
    """无状态策略决策引擎协议（P2-06）。"""

    strategy_id: str

    def evaluate(
        self,
        snapshot: MarketSnapshot,
        account: AccountState,
    ) -> List[OrderIntent]:
        """基于标准化行情快照与账号状态输出声明式订单意图列表。"""
        ...


def normalize_strategy_signal(
    raw_signal: Any,
    *,
    strategy_id: str,
    symbol: str,
    signal_ts_ms: int,
    default_qty: Decimal = ZERO,
    default_leverage: Decimal = ONE,
    intent_id: Optional[str] = None,
) -> OrderIntent:
    """将任意策略评估结果（``OrderIntent`` / ``TradeIntent`` / ``Mapping`` / 信号对象）
    标准化为全 ``Decimal`` 声明式 :class:`OrderIntent`。
    """
    if isinstance(raw_signal, OrderIntent):
        return raw_signal

    def _get(obj: Any, *keys: str, default: Any = None) -> Any:
        for k in keys:
            if isinstance(obj, Mapping) and k in obj and obj[k] is not None:
                return obj[k]
            if hasattr(obj, k):
                v = getattr(obj, k)
                if v is not None:
                    return v
        return default

    raw_side = _get(raw_signal, "side", "direction")
    if hasattr(raw_side, "value"):
        raw_side = raw_side.value
    side_str = str(raw_side or "").strip().lower()
    if side_str in ("long", "buy"):
        side_norm = "buy"
    elif side_str in ("short", "sell"):
        side_norm = "sell"
    else:
        raise ValueError(f"无法识别策略信号方向: {raw_side!r}")

    raw_mode = _get(raw_signal, "order_type", "execution_mode", default="market")
    if hasattr(raw_mode, "value"):
        raw_mode = raw_mode.value
    mode_str = str(raw_mode).strip().lower()
    if mode_str in ("post_only_limit", "maker", "post_only", "limit_maker"):
        otype = OrderIntentType.POST_ONLY_LIMIT
    elif mode_str in ("limit",):
        otype = OrderIntentType.LIMIT
    elif mode_str in ("stop_market", "stop"):
        otype = OrderIntentType.STOP_MARKET
    elif mode_str in ("take_profit_limit", "tp_limit"):
        otype = OrderIntentType.TAKE_PROFIT_LIMIT
    elif mode_str in ("cancel",):
        otype = OrderIntentType.CANCEL
    else:
        otype = OrderIntentType.MARKET

    qty_val = _to_decimal(_get(raw_signal, "qty", "amount", "suggested_qty"), default_qty)
    price_val = _to_opt_decimal(_get(raw_signal, "price", "entry_price", "limit_price"))
    trigger_val = _to_opt_decimal(_get(raw_signal, "trigger_price", "stop_price"))
    sl_val = _to_opt_decimal(_get(raw_signal, "stop_loss", "hard_sl"))
    raw_tps = _get(raw_signal, "take_profits", default=()) or ()
    tps: List[TakeProfitSpec] = []
    for tp in raw_tps:
        if isinstance(tp, TakeProfitSpec):
            tps.append(tp)
        elif isinstance(tp, Mapping):
            tps.append(TakeProfitSpec(price=_to_decimal(tp["price"]), ratio=_to_decimal(tp.get("ratio", ONE), ONE)))
        else:
            tps.append(
                TakeProfitSpec(
                    price=_to_decimal(getattr(tp, "price")),
                    ratio=_to_decimal(getattr(tp, "ratio", ONE), ONE),
                )
            )
    if not tps:
        tp1 = _to_opt_decimal(_get(raw_signal, "tp1_price"))
        tp2 = _to_opt_decimal(_get(raw_signal, "tp2_price"))
        tp1_frac = _to_decimal(_get(raw_signal, "tp1_frac"), Decimal("0.5"))
        if tp1 is not None and tp2 is not None:
            tps.append(TakeProfitSpec(price=tp1, ratio=tp1_frac))
            tps.append(TakeProfitSpec(price=tp2, ratio=ONE - tp1_frac))
        elif tp1 is not None:
            tps.append(TakeProfitSpec(price=tp1, ratio=ONE))

    resolved_sid = str(_get(raw_signal, "strategy_id", default=strategy_id) or strategy_id)
    resolved_sym = str(_get(raw_signal, "symbol", default=symbol) or symbol)
    resolved_iid = str(
        intent_id
        or _get(raw_signal, "intent_id")
        or f"{resolved_sid}:{resolved_sym}:{signal_ts_ms}:{side_norm}"
    )
    lev_val = _to_decimal(_get(raw_signal, "leverage", "max_leverage", "target_leverage"), default_leverage)
    reduce_only = bool(_get(raw_signal, "reduce_only", default=False))
    reason = str(_get(raw_signal, "reason", default="") or "")
    metadata = _get(raw_signal, "metadata", default={})
    if not isinstance(metadata, Mapping):
        metadata = {}

    return OrderIntent(
        intent_id=resolved_iid,
        strategy_id=resolved_sid,
        symbol=resolved_sym,
        side=side_norm,
        order_type=otype,
        qty=qty_val,
        price=price_val,
        trigger_price=trigger_val,
        stop_loss=sl_val,
        take_profits=tuple(tps),
        reduce_only=reduce_only,
        leverage=lev_val,
        signal_ts_ms=int(_get(raw_signal, "signal_ts_ms", default=signal_ts_ms)),
        reason=reason,
        metadata=dict(metadata),
    )


class CallableDecisionEngine:
    """将无状态函数包装为符合 :class:`StrategyDecisionEngine` 协议的统一适配器。"""

    def __init__(
        self,
        strategy_id: str,
        fn: Callable[[MarketSnapshot, AccountState], Sequence[Any]],
        *,
        default_leverage: Decimal = ONE,
    ) -> None:
        self.strategy_id = str(strategy_id).strip()
        if not self.strategy_id:
            raise ValueError("CallableDecisionEngine.strategy_id 不能为空")
        self._fn = fn
        self._default_leverage = _to_decimal(default_leverage, ONE)

    def evaluate(
        self,
        snapshot: MarketSnapshot,
        account: AccountState,
    ) -> List[OrderIntent]:
        raw_list = self._fn(snapshot, account) or ()
        out: List[OrderIntent] = []
        for idx, raw in enumerate(raw_list):
            if isinstance(raw, OrderIntent):
                out.append(raw)
            else:
                out.append(
                    normalize_strategy_signal(
                        raw,
                        strategy_id=self.strategy_id,
                        symbol=snapshot.symbol,
                        signal_ts_ms=snapshot.ts_ms,
                        default_leverage=self._default_leverage,
                        intent_id=f"{self.strategy_id}:{snapshot.symbol}:{snapshot.ts_ms}:{idx}",
                    )
                )
        return out
