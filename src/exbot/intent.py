# -*- coding: utf-8 -*-
"""半自动交易意图契约（TradeIntent）。

人工/AI 分析层与自动执行层之间的唯一交接契约：
* 数值字段一律使用 :class:`decimal.Decimal`，通过 :func:`exexec.models.to_decimal` 解析；
* 禁止裸仓位：必须显式给出 ``stop_loss`` 与 ``risk_budget_quote``；
* 默认 ``dry_run=True``，实盘执行需要意图与账户策略双重放行；
* 多账号/多策略扩展（P2-04）：支持 ``account_id``、``strategy_id`` 与 ``position_side``。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import yaml

from exexec.models import ZERO, MarginMode, _StrEnum, to_decimal

__all__ = [
    "ExecutionMode",
    "IntentStatus",
    "TakeProfitTarget",
    "TradeDirection",
    "TradeIntent",
]

_VALID_POSITION_SIDES = frozenset({"long", "short", "both", "net"})


class TradeDirection(_StrEnum):
    """交易方向（单边意图）。"""

    LONG = "long"
    SHORT = "short"


class ExecutionMode(_StrEnum):
    """半自动执行模式。"""

    BRACKET = "bracket"
    TWAP_CHASE = "twap_chase"
    DCA = "dca"
    IOC = "ioc"
    MARKET = "market"


class IntentStatus(_StrEnum):
    """TradeIntent 生命周期状态。"""

    PENDING = "pending"
    VALIDATED = "validated"
    REJECTED = "rejected"
    ENTERING = "entering"
    ACTIVE = "active"
    PAUSED = "paused"
    CLOSING = "closing"
    CLOSED = "closed"
    EXPIRED = "expired"


def _require_decimal(value: Any, field_name: str) -> Decimal:
    """严格解析必填 Decimal，拒绝 float 与空值。"""
    if isinstance(value, float):
        raise TypeError(f"{field_name} 不允许 float，请使用字符串或 Decimal")
    parsed = to_decimal(value)
    if parsed is None:
        raise ValueError(f"{field_name} 不能为空")
    return parsed


def _optional_decimal(value: Any, field_name: str) -> Optional[Decimal]:
    """严格解析可选 Decimal，拒绝 float。"""
    if value is None:
        return None
    if isinstance(value, float):
        raise TypeError(f"{field_name} 不允许 float，请使用字符串或 Decimal")
    return to_decimal(value)


@dataclass(frozen=True)
class TakeProfitTarget:
    """分批止盈目标。"""

    price: Decimal
    ratio: Decimal

    def __post_init__(self) -> None:
        if self.price <= ZERO:
            raise ValueError(f"止盈价格必须 > 0，当前 {self.price}")
        if self.ratio <= ZERO or self.ratio > Decimal("1"):
            raise ValueError(f"止盈比例必须在 (0, 1] 内，当前 {self.ratio}")


@dataclass(frozen=True)
class TradeIntent:
    """人工审批后签发给 Bot 的结构化交易意图。"""

    intent_id: str
    exchange: str
    symbol: str
    market_type: MarginMode
    direction: TradeDirection
    execution_mode: ExecutionMode
    stop_loss: Decimal
    risk_budget_quote: Decimal
    max_notional_quote: Decimal
    entry_price: Optional[Decimal] = None
    entry_zone: Optional[Tuple[Decimal, Decimal]] = None
    take_profits: Tuple[TakeProfitTarget, ...] = ()
    leverage: Optional[Decimal] = None
    trailing_atr_mult: Optional[Decimal] = None
    trailing_activation_atr_mult: Optional[Decimal] = None
    expires_at_ms: Optional[int] = None
    max_hold_ms: Optional[int] = None
    invalidation_price_low: Optional[Decimal] = None
    invalidation_price_high: Optional[Decimal] = None
    invalidation_max_atr: Optional[Decimal] = None
    thesis: str = ""
    macro_regime: Optional[str] = None
    dry_run: bool = True
    # P2-04 多账号与多策略归属字段（向后兼容默认值）
    account_id: str = "default"
    strategy_id: Optional[str] = None
    position_side: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.intent_id.strip():
            raise ValueError("intent_id 不能为空")
        if self.exchange.lower() not in ("okx", "binance"):
            raise ValueError(f"不支持的交易所: {self.exchange}")
        if not self.symbol.strip():
            raise ValueError("symbol 不能为空")
        if self.stop_loss <= ZERO:
            raise ValueError(f"stop_loss 必须 > 0，当前 {self.stop_loss}")
        if self.risk_budget_quote <= ZERO:
            raise ValueError(f"risk_budget_quote 必须 > 0，当前 {self.risk_budget_quote}")
        if self.max_notional_quote <= ZERO:
            raise ValueError(f"max_notional_quote 必须 > 0，当前 {self.max_notional_quote}")

        # 归一化多账号/多策略字段
        acc_id = str(self.account_id or "default").strip() or "default"
        object.__setattr__(self, "account_id", acc_id)
        if self.strategy_id is not None:
            sid = str(self.strategy_id).strip() or None
            object.__setattr__(self, "strategy_id", sid)
        if self.position_side is not None:
            ps = str(self.position_side).strip().lower() or None
            if ps is not None and ps not in _VALID_POSITION_SIDES:
                raise ValueError(
                    f"position_side 非法: {self.position_side!r}，可选: {', '.join(sorted(_VALID_POSITION_SIDES))}"
                )
            object.__setattr__(self, "position_side", ps)

        # 现货只允许做多且无杠杆
        if self.market_type == MarginMode.SPOT:
            if self.direction != TradeDirection.LONG:
                raise ValueError("现货市场不支持做空方向 (short)")
            if self.leverage is not None and self.leverage != Decimal("1"):
                raise ValueError(f"现货市场不支持杠杆 > 1，当前 {self.leverage}")
        else:
            if self.leverage is not None and self.leverage < Decimal("1"):
                raise ValueError(f"杠杆倍数必须 >= 1，当前 {self.leverage}")

        if self.execution_mode == ExecutionMode.BRACKET and self.entry_price is None:
            raise ValueError("bracket 模式必须指定 entry_price")

        if self.entry_price is not None:
            if self.entry_price <= ZERO:
                raise ValueError(f"entry_price 必须 > 0，当前 {self.entry_price}")
            self._validate_price_geometry(self.entry_price)

        if self.entry_zone is not None:
            low, high = self.entry_zone
            if low <= ZERO or high <= ZERO or low >= high:
                raise ValueError(f"entry_zone 必须满足 0 < low < high，当前 {self.entry_zone}")

        if self.trailing_atr_mult is not None and self.trailing_atr_mult <= ZERO:
            raise ValueError(f"trailing_atr_mult 必须 > 0，当前 {self.trailing_atr_mult}")

        if (
            self.trailing_activation_atr_mult is not None
            and self.trailing_activation_atr_mult <= ZERO
        ):
            raise ValueError(
                f"trailing_activation_atr_mult 必须 > 0，当前 {self.trailing_activation_atr_mult}"
            )

        if self.max_hold_ms is not None:
            if isinstance(self.max_hold_ms, bool) or not isinstance(self.max_hold_ms, int):
                raise TypeError("max_hold_ms 必须为整数毫秒，不允许 bool 或 float")
            if self.max_hold_ms <= 0:
                raise ValueError(f"max_hold_ms 必须 > 0，当前 {self.max_hold_ms}")

        if self.invalidation_price_low is not None and self.invalidation_price_low <= ZERO:
            raise ValueError(f"invalidation_price_low 必须 > 0，当前 {self.invalidation_price_low}")

        if self.invalidation_price_high is not None and self.invalidation_price_high <= ZERO:
            raise ValueError(f"invalidation_price_high 必须 > 0，当前 {self.invalidation_price_high}")

        if (
            self.invalidation_price_low is not None
            and self.invalidation_price_high is not None
            and self.invalidation_price_low >= self.invalidation_price_high
        ):
            raise ValueError(
                f"invalidation_price_low ({self.invalidation_price_low}) 必须低于 invalidation_price_high ({self.invalidation_price_high})"
            )

        if self.invalidation_max_atr is not None and self.invalidation_max_atr <= ZERO:
            raise ValueError(f"invalidation_max_atr 必须 > 0，当前 {self.invalidation_max_atr}")

        total_tp_ratio = sum((tp.ratio for tp in self.take_profits), ZERO)
        if total_tp_ratio > Decimal("1"):
            raise ValueError(f"分批止盈比例之和不能超过 1，当前 {total_tp_ratio}")

    def _validate_price_geometry(self, ref_price: Decimal) -> None:
        """校验入场价、止损价、止盈价的方向几何关系。"""
        if self.direction == TradeDirection.LONG:
            if self.stop_loss >= ref_price:
                raise ValueError(
                    f"做多止损价 ({self.stop_loss}) 必须低于入场价 ({ref_price})"
                )
            for tp in self.take_profits:
                if tp.price <= ref_price:
                    raise ValueError(
                        f"做多止盈价 ({tp.price}) 必须高于入场价 ({ref_price})"
                    )
        else:
            if self.stop_loss <= ref_price:
                raise ValueError(
                    f"做空止损价 ({self.stop_loss}) 必须高于入场价 ({ref_price})"
                )
            for tp in self.take_profits:
                if tp.price >= ref_price:
                    raise ValueError(
                        f"做空止盈价 ({tp.price}) 必须低于入场价 ({ref_price})"
                    )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TradeIntent":
        """从字典解析并校验 TradeIntent（向后兼容缺省 account_id/strategy_id/position_side）。"""
        entry_zone_raw = raw.get("entry_zone")
        entry_zone: Optional[Tuple[Decimal, Decimal]] = None
        if entry_zone_raw is not None:
            if not isinstance(entry_zone_raw, (list, tuple)) or len(entry_zone_raw) != 2:
                raise ValueError("entry_zone 必须是长度为 2 的 [low, high]")
            entry_zone = (
                _require_decimal(entry_zone_raw[0], "entry_zone[0]"),
                _require_decimal(entry_zone_raw[1], "entry_zone[1]"),
            )

        tps_raw = raw.get("take_profits") or []
        take_profits = tuple(
            TakeProfitTarget(
                price=_require_decimal(item["price"], f"take_profits[{idx}].price"),
                ratio=_require_decimal(item["ratio"], f"take_profits[{idx}].ratio"),
            )
            for idx, item in enumerate(tps_raw)
        )

        max_hold_raw = raw.get("max_hold_ms")
        if isinstance(max_hold_raw, (bool, float)):
            raise TypeError("max_hold_ms 必须为整数毫秒，不允许 bool 或 float")

        account_id_raw = raw.get("account_id")
        strategy_id_raw = raw.get("strategy_id")
        position_side_raw = raw.get("position_side")

        return cls(
            intent_id=str(raw["intent_id"]),
            exchange=str(raw["exchange"]).lower(),
            symbol=str(raw["symbol"]),
            market_type=MarginMode.from_value(raw["market_type"]),
            direction=TradeDirection.from_value(raw["direction"]),
            execution_mode=ExecutionMode.from_value(raw.get("execution_mode", "bracket")),
            entry_price=_optional_decimal(raw.get("entry_price"), "entry_price"),
            entry_zone=entry_zone,
            stop_loss=_require_decimal(raw["stop_loss"], "stop_loss"),
            take_profits=take_profits,
            risk_budget_quote=_require_decimal(raw["risk_budget_quote"], "risk_budget_quote"),
            max_notional_quote=_require_decimal(raw["max_notional_quote"], "max_notional_quote"),
            leverage=_optional_decimal(raw.get("leverage"), "leverage"),
            trailing_atr_mult=_optional_decimal(raw.get("trailing_atr_mult"), "trailing_atr_mult"),
            trailing_activation_atr_mult=_optional_decimal(
                raw.get("trailing_activation_atr_mult"), "trailing_activation_atr_mult"
            ),
            expires_at_ms=int(raw["expires_at_ms"]) if raw.get("expires_at_ms") is not None else None,
            max_hold_ms=int(max_hold_raw) if max_hold_raw is not None else None,
            invalidation_price_low=_optional_decimal(
                raw.get("invalidation_price_low"), "invalidation_price_low"
            ),
            invalidation_price_high=_optional_decimal(
                raw.get("invalidation_price_high"), "invalidation_price_high"
            ),
            invalidation_max_atr=_optional_decimal(
                raw.get("invalidation_max_atr"), "invalidation_max_atr"
            ),
            thesis=str(raw.get("thesis", "")),
            macro_regime=str(raw["macro_regime"]) if raw.get("macro_regime") is not None else None,
            dry_run=bool(raw.get("dry_run", True)),
            account_id=str(account_id_raw).strip() if account_id_raw is not None and str(account_id_raw).strip() else "default",
            strategy_id=str(strategy_id_raw).strip() if strategy_id_raw is not None and str(strategy_id_raw).strip() else None,
            position_side=str(position_side_raw).strip().lower() if position_side_raw is not None and str(position_side_raw).strip() else None,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TradeIntent":
        """从 YAML 文件加载 TradeIntent。"""
        text = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        if not isinstance(data, Mapping):
            raise ValueError(f"YAML 根节点必须是映射: {path}")
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        """序列化为纯 JSON 友好字典（Decimal 转字符串）。"""
        return {
            "intent_id": self.intent_id,
            "exchange": self.exchange,
            "symbol": self.symbol,
            "market_type": str(self.market_type),
            "direction": str(self.direction),
            "execution_mode": str(self.execution_mode),
            "entry_price": str(self.entry_price) if self.entry_price is not None else None,
            "entry_zone": [str(self.entry_zone[0]), str(self.entry_zone[1])]
            if self.entry_zone is not None
            else None,
            "stop_loss": str(self.stop_loss),
            "take_profits": [
                {"price": str(tp.price), "ratio": str(tp.ratio)}
                for tp in self.take_profits
            ],
            "risk_budget_quote": str(self.risk_budget_quote),
            "max_notional_quote": str(self.max_notional_quote),
            "leverage": str(self.leverage) if self.leverage is not None else None,
            "trailing_atr_mult": str(self.trailing_atr_mult)
            if self.trailing_atr_mult is not None
            else None,
            "trailing_activation_atr_mult": str(self.trailing_activation_atr_mult)
            if self.trailing_activation_atr_mult is not None
            else None,
            "expires_at_ms": self.expires_at_ms,
            "max_hold_ms": self.max_hold_ms,
            "invalidation_price_low": str(self.invalidation_price_low)
            if self.invalidation_price_low is not None
            else None,
            "invalidation_price_high": str(self.invalidation_price_high)
            if self.invalidation_price_high is not None
            else None,
            "invalidation_max_atr": str(self.invalidation_max_atr)
            if self.invalidation_max_atr is not None
            else None,
            "thesis": self.thesis,
            "macro_regime": self.macro_regime,
            "dry_run": self.dry_run,
            "account_id": self.account_id,
            "strategy_id": self.strategy_id,
            "position_side": self.position_side,
        }
