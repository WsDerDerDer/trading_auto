# -*- coding: utf-8 -*-
"""数据模型与枚举。

本模块是**唯一的**跨模块数据契约：策略、交易所适配器、引擎、CLI、状态库之间
传递的所有结构化数据都来自这里。下游实现者必须逐字遵守字段名与类型。

约定（全项目强制）：

* 价格、数量、金额一律使用 :class:`decimal.Decimal`。**禁止 float**。
  从 ccxt 拿到的数值是 float / str，必须先 ``Decimal(str(x))`` 再进入本层
  （见 :func:`to_decimal`），绝不 ``Decimal(float)``。
* 时间戳统一为 **毫秒级 Unix 时间戳（int）**，与 ccxt 的 ``timestamp`` 一致；
  ``None`` 表示交易所未提供。
* 枚举均为 ``str`` 混入（值是小写快照字符串），可直接 JSON 序列化；
  Python 3.10 没有 ``StrEnum``，因此用 ``class X(str, Enum)`` 并覆写 ``__str__``。
* 所有 dataclass 都不持有密钥，``repr`` 因而可以安全进日志。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional

__all__ = [
    # 工具函数
    "to_decimal",
    "calc_notional_quote",
    "str_mixin",
    # 枚举
    "MarginMode",
    "GridType",
    "Direction",
    "Side",
    "LevelState",
    "OrderStatus",
    "RiskAction",
    "ReconcileAction",
    # 数据类
    "GridSpec",
    "Level",
    "GridPlan",
    "OrderRequest",
    "OrderResult",
    "Balance",
    "MarginInfo",
    "Position",
    "FundingRate",
    "Fill",
    "InterestRecord",
    "MarketPrecision",
    "RiskContext",
    "RiskDecision",
    "ReconcileReport",
    "Ticker",
    "LevelAction",
    "LevelActionKind",
    # 常量
    "ZERO",
]


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #

ZERO = Decimal("0")
ONE = Decimal("1")


def to_decimal(value: Any, default: Optional[Decimal] = None) -> Optional[Decimal]:
    """把 ``Any`` 安全转换成 :class:`~decimal.Decimal`。"""
    if value is None:
        return default
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise InvalidOperation(f"to_decimal 不接受 bool: {value!r}")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.lower() in ("none", "null"):
            return default
        return Decimal(text)
    raise InvalidOperation(f"to_decimal 不支持的输入类型 {type(value).__name__}: {value!r}")


def calc_notional_quote(
    price: Decimal,
    qty: Decimal,
    contract_size: Decimal = Decimal("1"),
    is_inverse: bool = False,
) -> Decimal:
    """统一名义价值计算（计价币口径，P0-04）。

    * 现货 / 正向合约（USDT 本位）：``price * qty * contract_size``
    * 反向合约（币本位，如 BTC/USD:BTC，每张面值以 USD 计）：``qty * contract_size``
    * 任意关键输入 <= 0 时返回 ``Decimal("0")``。
    """
    dec_price = to_decimal(price)
    dec_qty = to_decimal(qty)
    dec_csize = to_decimal(contract_size, ONE)
    if dec_qty is None or dec_qty <= ZERO or dec_csize is None or dec_csize <= ZERO:
        return ZERO
    if is_inverse:
        return dec_qty * dec_csize
    if dec_price is None or dec_price <= ZERO:
        return ZERO
    return dec_price * dec_qty * dec_csize


class _StrEnum(str, Enum):
    """``str`` 混入枚举基类（Python 3.10 无 ``StrEnum``）。"""

    __str__ = str.__str__

    @classmethod
    def from_value(cls, value: Any):
        """把配置里的字符串解析成枚举成员；非法值抛 ``ValueError`` 并列出全部合法值。"""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            needle = value.strip().lower()
            for member in cls:
                if member.value == needle:
                    return member
        allowed = ", ".join(m.value for m in cls)
        raise ValueError(f"{cls.__name__} 不接受 {value!r}，合法值为: {allowed}")


def str_mixin(cls):
    """装饰器：给自定义 ``str, Enum`` 补上 ``__str__`` 与 ``from_value``。"""
    cls.__str__ = str.__str__
    if "from_value" not in cls.__dict__:
        cls.from_value = classmethod(_StrEnum.from_value.__func__)
    return cls


# --------------------------------------------------------------------------- #
# 枚举
# --------------------------------------------------------------------------- #

class MarginMode(_StrEnum):
    """账户/交易模式。"""

    SPOT = "spot"
    ISOLATED = "isolated"
    CROSS = "cross"

    @property
    def is_margin(self) -> bool:
        """是否需要借贷语义（非纯现货）。"""
        return self is not MarginMode.SPOT


class Side(_StrEnum):
    """订单方向。"""

    BUY = "buy"
    SELL = "sell"

    @property
    def opposite(self) -> "Side":
        """反向。买格成交后要在高一格挂卖，反之亦然。"""
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderStatus(_StrEnum):
    """统一订单状态，取值对齐 ccxt 的 ``order['status']``。"""

    OPEN = "open"
    CLOSED = "closed"
    CANCELED = "canceled"
    EXPIRED = "expired"
    REJECTED = "rejected"
    UNKNOWN = "unknown"

    @classmethod
    def from_ccxt(cls, value: Any) -> "OrderStatus":
        """把 ccxt ``status`` 映射为本枚举；``None``/未知 -> ``UNKNOWN``。"""
        if value is None:
            return cls.UNKNOWN
        needle = str(value).strip().lower()
        for member in cls:
            if member.value == needle:
                return member
        if needle in ("cancelled", "canceled", "mmp_canceled"):
            return cls.CANCELED
        if needle in (
            "live",
            "active",
            "ok",
            "new",
            "partially_filled",
            "partially-filled",
            "canceling",
            "cancelling",
            "pending_cancel",
            "pending",
        ):
            return cls.OPEN
        if needle in ("filled",):
            return cls.CLOSED
        if needle in ("expired_in_match",):
            return cls.EXPIRED
        return cls.UNKNOWN


class RiskAction(_StrEnum):
    """风控裁决动作。"""

    PROCEED = "proceed"
    HALT = "halt"
    FLATTEN = "flatten"
    REDUCE = "reduce"


class ReconcileAction(_StrEnum):
    """对账处置方式（``reconcile.policy`` 配置项）。"""

    ADOPT = "adopt"
    CANCEL = "cancel"
    HALT = "halt"


# --------------------------------------------------------------------------- #
# 订单
# --------------------------------------------------------------------------- #

@dataclass
class OrderRequest:
    """一次下单请求。**适配器只认这个对象**，不再看上游参数。"""

    symbol: str
    side: Side
    qty: Decimal
    price: Decimal
    post_only: bool = True
    client_id: Optional[str] = None
    margin: bool = False
    reduce_only: bool = False
    fallback: Optional[str] = None
    time_in_force: Optional[str] = None
    order_type: Optional[str] = None
    stop_price: Optional[Decimal] = None
    position_side: Optional[str] = None

    def __post_init__(self) -> None:
        self.side = Side.from_value(self.side)
        self.qty = to_decimal(self.qty)  # type: ignore[assignment]
        self.price = to_decimal(self.price)  # type: ignore[assignment]
        if self.fallback is not None:
            self.fallback = str(self.fallback).strip().lower()
        if self.time_in_force is not None:
            tif = str(self.time_in_force).strip().upper()
            if tif not in ("GTC", "IOC", "FOK", "GTX"):
                raise ValueError(f"不支持的 time_in_force: {self.time_in_force!r}")
            self.time_in_force = tif
        if self.order_type is not None:
            self.order_type = str(self.order_type).strip().lower()
        if self.stop_price is not None:
            self.stop_price = to_decimal(self.stop_price)
        if self.position_side is not None:
            ps = str(self.position_side).strip().upper()
            if not ps:
                self.position_side = None
            elif ps not in ("LONG", "SHORT", "BOTH"):
                raise ValueError(f"不支持的 position_side: {self.position_side!r}")
            else:
                self.position_side = ps

    def notional_quote(
        self,
        contract_size: Decimal = Decimal("1"),
        is_inverse: bool = False,
    ) -> Decimal:
        """名义金额（计价币口径），支持合约面值与反向合约折算。"""
        return calc_notional_quote(
            self.price,
            self.qty,
            contract_size=contract_size,
            is_inverse=is_inverse,
        )


@dataclass
class OrderResult:
    """交易所返回的订单快照（统一后的形状）。"""

    id: Optional[str]
    client_id: Optional[str]
    status: OrderStatus
    side: Side
    price: Optional[Decimal]
    amount: Decimal
    filled: Decimal
    remaining: Decimal
    avg_price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    fee_cost: Optional[Decimal] = None
    fee_currency: Optional[str] = None
    timestamp: Optional[int] = None
    symbol: Optional[str] = None
    order_type: Optional[str] = None
    time_in_force: Optional[str] = None
    reduce_only: Optional[bool] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = OrderStatus.from_ccxt(self.status) if not isinstance(self.status, OrderStatus) else self.status
        self.side = Side.from_value(self.side)
        self.amount = to_decimal(self.amount) or ZERO  # type: ignore[assignment]
        self.filled = to_decimal(self.filled) or ZERO  # type: ignore[assignment]
        self.remaining = to_decimal(self.remaining) or ZERO  # type: ignore[assignment]
        for name in ("price", "avg_price", "stop_price", "fee_cost"):
            raw = getattr(self, name)
            if raw is not None:
                setattr(self, name, to_decimal(raw))

    @property
    def is_terminal(self) -> bool:
        """是否已到终态（不会再变化）。"""
        return self.status in (
            OrderStatus.CLOSED,
            OrderStatus.CANCELED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
        )

    @property
    def is_fully_filled(self) -> bool:
        return self.amount > ZERO and self.filled >= self.amount

    @property
    def is_partially_filled(self) -> bool:
        return ZERO < self.filled < self.amount


# --------------------------------------------------------------------------- #
# 账户
# --------------------------------------------------------------------------- #

@dataclass
class Balance:
    """单币种余额。"""

    currency: str
    free: Decimal = ZERO
    used: Decimal = ZERO
    total: Decimal = ZERO
    debt: Decimal = ZERO

    def __post_init__(self) -> None:
        for name in ("free", "used", "total", "debt"):
            value = to_decimal(getattr(self, name)) or ZERO
            setattr(self, name, value)

    @property
    def net(self) -> Decimal:
        """净资产 = total - debt。"""
        return self.total - self.debt


@dataclass
class MarginInfo:
    """杠杆账户风险快照。"""

    symbol: str
    margin_mode: MarginMode
    margin_ratio: Optional[Decimal] = None
    liquidation_price: Optional[Decimal] = None
    equity: Optional[Decimal] = None
    debt_base: Optional[Decimal] = None
    debt_quote: Optional[Decimal] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    degraded: bool = False

    def __post_init__(self) -> None:
        self.margin_mode = MarginMode.from_value(self.margin_mode)
        for name in ("margin_ratio", "liquidation_price", "equity", "debt_base", "debt_quote"):
            raw = getattr(self, name)
            if raw is not None:
                setattr(self, name, to_decimal(raw))


@dataclass
class Position:
    """永续 / 交割合约持仓快照。"""

    symbol: str
    side: str                       # "long" | "short" | "net"
    contracts: Decimal = ZERO
    contract_size: Decimal = Decimal("1")
    notional: Optional[Decimal] = None
    entry_price: Optional[Decimal] = None
    mark_price: Optional[Decimal] = None
    liquidation_price: Optional[Decimal] = None
    unrealized_pnl: Optional[Decimal] = None
    leverage: Optional[Decimal] = None
    margin_mode: Optional[MarginMode] = None
    margin_ratio: Optional[Decimal] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        raw_side = str(self.side or "net").strip().lower()
        if raw_side == "both":
            raw_side = "net"
        self.side = raw_side
        self.contracts = to_decimal(self.contracts) or ZERO  # type: ignore[assignment]
        self.contract_size = to_decimal(self.contract_size) or Decimal("1")  # type: ignore[assignment]
        for name in (
            "notional",
            "entry_price",
            "mark_price",
            "liquidation_price",
            "unrealized_pnl",
            "leverage",
            "margin_ratio",
        ):
            raw = getattr(self, name)
            if raw is not None:
                setattr(self, name, to_decimal(raw))
        if self.margin_mode is not None and not isinstance(self.margin_mode, MarginMode):
            self.margin_mode = MarginMode.from_value(self.margin_mode)


@dataclass
class FundingRate:
    """永续合约资金费率快照。"""

    symbol: str
    funding_rate: Optional[Decimal] = None
    next_funding_rate: Optional[Decimal] = None
    funding_timestamp: Optional[int] = None
    mark_price: Optional[Decimal] = None
    index_price: Optional[Decimal] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("funding_rate", "next_funding_rate", "mark_price", "index_price"):
            raw = getattr(self, name)
            if raw is not None:
                setattr(self, name, to_decimal(raw))


@dataclass
class Fill:
    """一笔成交。"""

    trade_id: str
    order_id: Optional[str]
    symbol: str
    side: Side
    price: Decimal
    amount: Decimal
    fee_cost: Optional[Decimal] = None
    fee_currency: Optional[str] = None
    timestamp: Optional[int] = None

    def __post_init__(self) -> None:
        self.side = Side.from_value(self.side)
        self.price = to_decimal(self.price)  # type: ignore[assignment]
        self.amount = to_decimal(self.amount)  # type: ignore[assignment]
        if self.fee_cost is not None:
            self.fee_cost = to_decimal(self.fee_cost)

    def notional_quote(
        self,
        contract_size: Decimal = Decimal("1"),
        is_inverse: bool = False,
    ) -> Decimal:
        """成交名义金额（计价币口径），支持合约面值与反向合约折算。"""
        return calc_notional_quote(
            self.price,
            self.amount,
            contract_size=contract_size,
            is_inverse=is_inverse,
        )


@dataclass
class InterestRecord:
    """一笔借币利息（已发生）。"""

    currency: str
    amount: Decimal
    rate: Optional[Decimal] = None
    timestamp: Optional[int] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.amount = to_decimal(self.amount)  # type: ignore[assignment]
        if self.rate is not None:
            self.rate = to_decimal(self.rate)


@dataclass
class MarketPrecision:
    """交易对的精度与限额（由适配器从 ``load_markets()`` 归一化后给出）。"""

    amount_step: Decimal
    price_tick: Decimal
    min_notional: Optional[Decimal] = None
    contract_size: Decimal = Decimal("1")
    min_amount: Optional[Decimal] = None

    def __post_init__(self) -> None:
        self.amount_step = to_decimal(self.amount_step)  # type: ignore[assignment]
        self.price_tick = to_decimal(self.price_tick)  # type: ignore[assignment]
        self.contract_size = to_decimal(self.contract_size)  # type: ignore[assignment]
        if self.min_notional is not None:
            self.min_notional = to_decimal(self.min_notional)
        if self.min_amount is not None:
            self.min_amount = to_decimal(self.min_amount)


# --------------------------------------------------------------------------- #
# 行情
# --------------------------------------------------------------------------- #

@dataclass
class Ticker:
    """归一化行情快照。"""

    symbol: str
    last: Optional[Decimal] = None
    bid: Optional[Decimal] = None
    ask: Optional[Decimal] = None
    timestamp: Optional[int] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("last", "bid", "ask"):
            raw = getattr(self, name)
            if raw is not None:
                setattr(self, name, to_decimal(raw))


# --------------------------------------------------------------------------- #
# 风控与对账
# --------------------------------------------------------------------------- #

@dataclass
class RiskContext:
    """一次风控裁决所需的全部输入。"""

    symbol: str
    price: Decimal
    spec: "GridSpec"
    plan: "GridPlan"
    balances: Dict[str, Balance]
    margin: Optional[MarginInfo]
    realized_pnl_quote: Decimal = ZERO
    unrealized_pnl_quote: Decimal = ZERO
    error_streak: int = 0
    open_levels: int = 0

    def __post_init__(self) -> None:
        self.price = to_decimal(self.price)  # type: ignore[assignment]
        self.realized_pnl_quote = to_decimal(self.realized_pnl_quote) or ZERO  # type: ignore[assignment]
        self.unrealized_pnl_quote = to_decimal(self.unrealized_pnl_quote) or ZERO  # type: ignore[assignment]

    @property
    def is_out_of_range(self) -> bool:
        """价格是否已穿破网格区间。"""
        return self.price < self.spec.lower or self.price > self.spec.upper


@dataclass
class RiskDecision:
    """风控裁决结果。"""

    allow: bool
    action: RiskAction = RiskAction.PROCEED
    reason: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.action = RiskAction.from_value(self.action)

    @classmethod
    def proceed(cls, reason: str = "ok", **detail: Any) -> "RiskDecision":
        return cls(allow=True, action=RiskAction.PROCEED, reason=reason, detail=dict(detail))

    @classmethod
    def block(cls, action: RiskAction, reason: str, **detail: Any) -> "RiskDecision":
        if action is RiskAction.PROCEED:
            raise ValueError("block() 不能使用 PROCEED 动作")
        return cls(allow=False, action=action, reason=reason, detail=dict(detail))


@dataclass
class ReconcileReport:
    """一次三方对账的结果汇总。"""

    adopted: List[str] = field(default_factory=list)
    cancelled: List[str] = field(default_factory=list)
    orphans: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    halted: bool = False
    summary_text: str = ""

    @property
    def has_drift(self) -> bool:
        """本地与交易所是否存在任何不一致。"""
        return bool(self.adopted or self.cancelled or self.orphans or self.missing or self.halted)


# --------------------------------------------------------------------------- #
# 向后兼容重导出网格历史模型（P2-01）
# --------------------------------------------------------------------------- #

from .grid_models import (  # noqa: E402
    Direction,
    GridPlan,
    GridSpec,
    GridType,
    Level,
    LevelAction,
    LevelActionKind,
    LevelState,
)
