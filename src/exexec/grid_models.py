# -*- coding: utf-8 -*-
"""网格策略历史数据模型（从 :mod:`exexec.models` 解耦拆出，P2-01）。

:mod:`exexec.models` 继续重导出本模块的全部符号，保证向后兼容。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import List, Optional

from .models import ZERO, Side, _StrEnum, to_decimal

__all__ = [
    "GridType",
    "Direction",
    "LevelState",
    "LevelActionKind",
    "GridSpec",
    "Level",
    "GridPlan",
    "LevelAction",
]


class GridType(_StrEnum):
    """网格定价方式，配置二选一。"""

    ARITHMETIC = "arithmetic"  # 等差价差：price_i = lower + i*(upper-lower)/count
    GEOMETRIC = "geometric"    # 等比比例：price_i = lower * (upper/lower)^(i/count)


class Direction(_StrEnum):
    """网格方向。"""

    LONG_ONLY = "long_only"
    SHORT_ONLY = "short_only"
    NEUTRAL = "neutral"


class LevelState(_StrEnum):
    """单格（level）状态机。"""

    IDLE = "idle"
    PENDING_OPEN = "pending_open"
    OPEN = "open"
    FILLED = "filled"
    CANCELLED = "cancelled"
    ERROR = "error"


class LevelActionKind(_StrEnum):
    """成交后的下一步动作类型。"""

    PLACE = "place"
    NOOP = "noop"


@dataclass
class GridSpec:
    """网格的纯参数定义（不含任何运行期状态）。"""

    symbol: str
    grid_type: GridType
    lower: Decimal
    upper: Decimal
    count: int
    order_size_quote: Decimal
    direction: Direction

    def __post_init__(self) -> None:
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
    """单个价位的运行期状态。"""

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
        return self.state in (LevelState.PENDING_OPEN, LevelState.OPEN)

    def notional_quote(self) -> Decimal:
        return self.price * self.filled_qty


@dataclass
class GridPlan:
    """一个已落地的网格：价位表 + 各格状态 + 已投入资金。"""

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
        if not 0 <= index < len(self.levels):
            raise IndexError(f"level index {index} 超出范围 0..{len(self.levels) - 1}")
        return self.levels[index]

    def reset_levels(self, levels: List[Level]) -> "GridPlan":
        return GridPlan(
            symbol=self.symbol,
            spec=self.spec,
            prices=list(self.prices),
            levels=levels,
            invested_quote=self.invested_quote,
        )


@dataclass
class LevelAction:
    """成交后的下一步动作。"""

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
