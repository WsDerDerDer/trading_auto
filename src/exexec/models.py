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


def to_decimal(value: Any, default: Optional[Decimal] = None) -> Optional[Decimal]:
    """把 ``Any`` 安全转换成 :class:`~decimal.Decimal`。

    这是全项目**唯一**允许的"外部数值 -> Decimal"入口，必须：

    * ``Decimal`` 原样返回；
    * ``int`` 用 ``Decimal(int)``（精确）；
    * ``str`` 先 strip，空串 / ``"None"`` / ``"null"`` 视为缺失；
    * ``float`` 必须走 ``Decimal(str(value))``，**不得** ``Decimal(float)``
      ——后者会引入二进制浮点噪声（实测 ``Decimal(1e-08)`` 得到
      ``1.0000000000000000209...E-8``）；
    * ``None`` 返回 ``default``（默认 ``None``）；
    * 其它类型或无法解析时抛 :class:`decimal.InvalidOperation`。

    本函数不是"容错解析器"：配置里的非法数字必须炸出来，不能静默变成 0。
    """
    if value is None:
        return default
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        # bool 是 int 的子类，但把 True 当 1 用在价格上是隐蔽 bug。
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


class _StrEnum(str, Enum):
    """``str`` 混入枚举基类（Python 3.10 无 ``StrEnum``）。

    * ``str(Member)`` 返回 **值**（``"spot"``），不是 ``"MarginMode.SPOT"``；
    * ``json.dumps`` 可直接序列化；
    * :meth:`from_value` 做大小写/空白不敏感的严格解析。
    """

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
    """装饰器：给自定义 ``str, Enum`` 补上 ``__str__`` 与 ``from_value``。

    下游新增枚举时统一写成::

        @str_mixin
        class Foo(str, Enum):
            BAR = "bar"
    """
    cls.__str__ = str.__str__
    if "from_value" not in cls.__dict__:
        cls.from_value = classmethod(_StrEnum.from_value.__func__)
    return cls


# --------------------------------------------------------------------------- #
# 枚举
# --------------------------------------------------------------------------- #

class MarginMode(_StrEnum):
    """账户/交易模式。

    * ``SPOT``     —— 纯现货，不借贷，``tdMode=cash``。
    * ``ISOLATED`` —— 逐仓杠杆（借币）。OKX ``tdMode=isolated``；Binance
      ``isIsolated=TRUE`` + ``symbol``。
    * ``CROSS``    —— 全仓杠杆（借币）。OKX ``tdMode=cross``；Binance 不带
      ``isIsolated``。
    """

    SPOT = "spot"
    ISOLATED = "isolated"
    CROSS = "cross"

    @property
    def is_margin(self) -> bool:
        """是否需要借贷语义（非纯现货）。"""
        return self is not MarginMode.SPOT


class GridType(_StrEnum):
    """网格定价方式，配置二选一。"""

    ARITHMETIC = "arithmetic"  # 等比价差：price_i = lower + i*(upper-lower)/count
    GEOMETRIC = "geometric"    # 等比比例：price_i = lower * (upper/lower)^(i/count)


class Direction(_StrEnum):
    """网格方向。

    * ``LONG_ONLY``  —— 只做多：参考价下方挂 BUY，上方挂 SELL 卖出已有底仓。
    * ``SHORT_ONLY`` —— 只做空：参考价上方挂 SELL（借币卖），下方挂 BUY 买回平空。
    * ``NEUTRAL``    —— 双边：下方 BUY、上方 SELL，两侧都可能需要借币。
    """

    LONG_ONLY = "long_only"
    SHORT_ONLY = "short_only"
    NEUTRAL = "neutral"


class Side(_StrEnum):
    """订单方向。"""

    BUY = "buy"
    SELL = "sell"

    @property
    def opposite(self) -> "Side":
        """反向。买格成交后要在高一格挂卖，反之亦然。"""
        return Side.SELL if self is Side.BUY else Side.BUY


class LevelState(_StrEnum):
    """单格（level）状态机。

    合法迁移（其余一律抛异常，见 ``strategy/grid.py`` 的 ``mark_*``）：:

        IDLE -> PENDING_OPEN -> OPEN -> FILLED
                             \\-> ERROR
        PENDING_OPEN -> CANCELLED
        IDLE -> FILLED            # 启动时发现挂单在交易所已成交
        OPEN -> CANCELLED         # 被撤单
        CANCELLED -> PENDING_OPEN # 重新挂单
        FILLED  -> 终态，不可回到 OPEN

    ``PENDING_OPEN`` 表示"已发出下单请求、尚未确认"，它是在途订单的唯一标记。
    """

    IDLE = "idle"                  # 该格当前没有挂单
    PENDING_OPEN = "pending_open"  # 下单请求在途（唯一允许持有 client_id 的状态）
    OPEN = "open"                  # 交易所确认挂单存活
    FILLED = "filled"              # 已成交（终态）
    CANCELLED = "cancelled"        # 已撤销
    ERROR = "error"                # 下单/撤单失败，需人工或对账处理


class OrderStatus(_StrEnum):
    """统一订单状态，取值对齐 ccxt 的 ``order['status']``。

    ccxt 对未知状态返回 ``None``，适配器必须映射成 ``UNKNOWN`` 而不是猜。
    """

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
        # ccxt 英美拼写不一致时兜底
        if needle in ("cancelled", "canceled"):
            return cls.CANCELED
        return cls.UNKNOWN


class RiskAction(_StrEnum):
    """风控裁决动作。

    * ``PROCEED`` —— 允许下单（``RiskDecision.detail`` 里可带预警）。
    * ``HALT``    —— 停止开新单，已有挂单保留（人工介入）。
    * ``FLATTEN`` —— 立即平仓/撤单清算。
    * ``REDUCE``  —— 只减仓，不再加仓。
    """

    PROCEED = "proceed"
    HALT = "halt"
    FLATTEN = "flatten"
    REDUCE = "reduce"


class ReconcileAction(_StrEnum):
    """对账处置方式（``reconcile.policy`` 配置项）。"""

    ADOPT = "adopt"    # 接管交易所有、本地无的孤儿单
    CANCEL = "cancel"  # 撤销孤儿单
    HALT = "halt"      # 停止交易并报告


class LevelActionKind(_StrEnum):
    """成交后的下一步动作类型（由 ``strategy/grid.py::next_action`` 返回）。"""

    PLACE = "place"  # 在某格挂单
    NOOP = "noop"    # 什么都不做（如对侧已在途 / 已达边界）


# --------------------------------------------------------------------------- #
# 网格定义
# --------------------------------------------------------------------------- #

@dataclass
class GridSpec:
    """网格的**纯参数**定义（不含任何运行期状态）。

    ``count`` 是**区间数量**：产生 ``count + 1`` 个价位（含上下界），
    即 ``levels`` 的索引范围是 ``0 .. count``。
    """

    symbol: str
    grid_type: GridType
    lower: Decimal
    upper: Decimal
    count: int
    order_size_quote: Decimal
    direction: Direction

    def __post_init__(self) -> None:
        # 只做类型矫正，不做业务校验（业务校验集中在 config.validate 与 build_ladder）。
        self.grid_type = GridType.from_value(self.grid_type)
        self.direction = Direction.from_value(self.direction)
        self.lower = to_decimal(self.lower)  # type: ignore[assignment]
        self.upper = to_decimal(self.upper)  # type: ignore[assignment]
        self.order_size_quote = to_decimal(self.order_size_quote)  # type: ignore[assignment]

    @property
    def level_count(self) -> int:
        """价位数 = ``count + 1``。"""
        return self.count + 1


@dataclass
class Level:
    """单个价位的运行期状态。

    ``index`` 与 ``price`` 在网格生命周期内**不变**；``state`` 等字段随运行演进。
    ``client_id`` 是本地下单幂等键，交易所重启后靠它把回报认回本格。
    """

    index: int
    price: Decimal
    side: Side
    state: LevelState = LevelState.IDLE
    order_id: Optional[str] = None
    filled_qty: Decimal = ZERO
    avg_fill_price: Optional[Decimal] = None
    client_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.side = Side.from_value(self.side)
        self.state = LevelState.from_value(self.state)
        self.price = to_decimal(self.price)  # type: ignore[assignment]
        self.filled_qty = to_decimal(self.filled_qty) or ZERO  # type: ignore[assignment]
        if self.avg_fill_price is not None:
            self.avg_fill_price = to_decimal(self.avg_fill_price)

    @property
    def has_order(self) -> bool:
        """该格当前是否被认为有一个挂单（在途或存活）。

        不变量：``has_order`` 为真的格**不得**再次下单。
        """
        return self.state in (LevelState.PENDING_OPEN, LevelState.OPEN)

    def notional_quote(self) -> Decimal:
        """本格名义金额 = 价格 × 已成交量（无成交量时按 0）。"""
        return self.price * self.filled_qty


@dataclass
class GridPlan:
    """一个已落地的网格：价位表 + 各格状态 + 已投入资金。

    ``prices`` 与 ``levels`` 等长，``levels[i].price == prices[i]`` 是本模块必须
    维持的不变量（由 ``strategy/grid.py::build_plan`` 保证）。
    """

    symbol: str
    spec: GridSpec
    prices: List[Decimal]
    levels: List[Level]
    invested_quote: Decimal = ZERO

    def __post_init__(self) -> None:
        self.prices = [to_decimal(p) for p in self.prices]  # type: ignore[misc]
        self.invested_quote = to_decimal(self.invested_quote) or ZERO  # type: ignore[assignment]

    @property
    def level_count(self) -> int:
        return len(self.levels)

    def level_at(self, index: int) -> Level:
        """按索引取格；越界抛 ``IndexError``（不返回 None，避免下游漏判）。"""
        if not 0 <= index < len(self.levels):
            raise IndexError(f"level index {index} 超出范围 0..{len(self.levels) - 1}")
        return self.levels[index]

    def reset_levels(self, levels: List[Level]) -> "GridPlan":
        """返回替换了 levels 的新 plan（dataclass 不可变风格的辅助方法）。"""
        return GridPlan(
            symbol=self.symbol,
            spec=self.spec,
            prices=list(self.prices),
            levels=levels,
            invested_quote=self.invested_quote,
        )


# --------------------------------------------------------------------------- #
# 订单
# --------------------------------------------------------------------------- #

@dataclass
class OrderRequest:
    """一次下单请求。**适配器只认这个对象**，不再看上游参数。

    * ``post_only=True`` 时必须映射为 OKX ``ordType=post_only`` /
      Binance ``timeInForce=GTX``；被拒后由调用方按配置降级为普通限价。
    * ``margin=True`` 表示用杠杆账户下单（OKX 必须同时带 ``tdMode``，
      Binance 必须带 ``marginMode``/``isIsolated``）。
    * ``client_id`` 必须全局唯一且符合交易所长度限制（见
      ``exchanges/common.py::make_client_id``）。
    """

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

    def notional_quote(self) -> Decimal:
        """名义金额，风控闸门用它和上限比较。"""
        return self.price * self.qty


@dataclass
class OrderResult:
    """交易所返回的订单快照（统一后的形状）。

    ``status`` 是 :class:`OrderStatus`；``remaining``/``filled`` 必须满足
    ``filled + remaining == amount``（交易所都这么保证，若不等说明解析有 bug）。
    """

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
    """单币种余额。

    ``total`` 是账户里的**权益**（含借入资产）；``debt`` 是该币种负债，
    仅杠杆模式非零。对账时务必区分"有余额"与"净资产"。
    """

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
    """杠杆账户风险快照。

    **字段可能为 None**（交易所不提供时），下游不得用 0 代替：

    * ``margin_ratio`` —— 保证金率。OKX ``mgnRatio`` 是**百分比**（如 ``150`` 表示
      150%）；Binance ``marginLevel`` 也是数值型比率。**适配器必须归一化成
      "百分比数值"**（例如 1.5 的比率 -> ``150``），风控阈值才可比。
    * ``liquidation_price`` —— 现货杠杆账户通常拿不到单一强平价，通常为 ``None``。
    * ``debt_base`` / ``debt_quote`` —— 交易对两个币种的负债。

    ``raw`` 保留交易所原始响应，便于排障。
    """

    symbol: str
    margin_mode: MarginMode
    margin_ratio: Optional[Decimal] = None
    liquidation_price: Optional[Decimal] = None
    equity: Optional[Decimal] = None
    debt_base: Optional[Decimal] = None
    debt_quote: Optional[Decimal] = None
    raw: Dict[str, Any] = field(default_factory=dict)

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
        self.side = str(self.side or "net").strip().lower()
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
    """一笔成交。

    ``trade_id`` 是幂等键：状态库以它做唯一约束，重复回放必须被忽略。
    """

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

    def notional_quote(self) -> Decimal:
        return self.price * self.amount


@dataclass
class InterestRecord:
    """一笔借币利息（**已发生**，不是估算）。

    注意交易所语义不同：

    * OKX ``interest`` 是**已计息金额**，``interestRate`` 是小时利率；
    * Binance ``interest`` 是已计利息，``interestRate`` 是日利率。

    因此 ``rate`` 只做展示，**累计利息必须累加 ``amount``**，不要用 rate 反推。
    """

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
    """交易对的精度与限额（**由适配器从 ``load_markets()`` 归一化后给出**）。

    * ``amount_step``   —— 数量步长（ccxt ``precision['amount']``，场内
      ``precisionMode == TICK_SIZE``，实测 OKX/Binance BTC/USDT 均为 4）。
    * ``price_tick``    —— 价格最小变动（ccxt ``precision['price']``）。
    * ``min_notional``  —— 最小名义金额。**可能为 None**：实测 OKX BTC/USDT
      返回 ``limits.cost.min = None``（OKX 该字段为空），此时不得编造数值，
      由适配器按 ``min_amount * price`` 兜底并在 ``notes`` 里说明。
    * ``contract_size`` —— 合约面值；现货为 ``1``。
    * ``min_amount``    —— 最小下单**数量**（ccxt ``limits.amount.min``，OKX
      的 ``minSz``）。**可能为 None**（交易所未给该限制）。放在
      ``MarketPrecision`` 里是为了让策略层（``build_plan``）在建格时就拦住
      "数量低于最小下单量"的格，而不是等适配器下单被交易所拒了才知道。
    """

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
    """归一化行情快照。``last`` 是网格触发判定用的价格。"""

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
# 风控
# --------------------------------------------------------------------------- #

@dataclass
class RiskContext:
    """一次风控裁决所需的**全部**输入（纯数据，不含引擎句柄）。

    这是风控与引擎之间的唯一接口：``risk.check_new_level(ctx)`` 不得再去
    读配置、发请求或查库。
    """

    symbol: str
    price: Decimal
    spec: GridSpec
    plan: GridPlan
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
    """风控裁决结果。

    ``allow`` 是**唯一**被引擎读取的放行信号；``action`` 只用于决定后续处置
    （停机 / 平仓 / 减仓）。``reason`` 必须写明触发的具体数值，便于复盘。
    ``detail`` 放结构化补充信息，可直接进 JSONL 事件日志。
    """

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
    """一次三方对账的结果汇总。

    各列表元素是给人看的一行描述或订单标识（适配器/状态层自行约定），
    ``summary_text`` 必须是**一行中文摘要**，直接进事件日志与 CLI 输出。
    """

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
# 策略动作
# --------------------------------------------------------------------------- #

@dataclass
class LevelAction:
    """成交后的下一步动作（``strategy/grid.py::next_action`` 的返回值）。

    ``target_index`` 在 ``kind == PLACE`` 时有效；``qty`` 复用成交数量
    （"等量反向补单"），``price`` 取目标格价格。
    """

    kind: LevelActionKind
    target_index: Optional[int] = None
    side: Optional[Side] = None
    qty: Optional[Decimal] = None
    price: Optional[Decimal] = None
    reason: str = ""

    def __post_init__(self) -> None:
        self.kind = LevelActionKind.from_value(self.kind)
        if self.side is not None:
            self.side = Side.from_value(self.side)
        if self.qty is not None:
            self.qty = to_decimal(self.qty)
        if self.price is not None:
            self.price = to_decimal(self.price)

    @classmethod
    def noop(cls, reason: str) -> "LevelAction":
        return cls(kind=LevelActionKind.NOOP, reason=reason)
