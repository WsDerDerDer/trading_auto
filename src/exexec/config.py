# -*- coding: utf-8 -*-
"""配置数据类与加载/校验入口。

本模块负责把 YAML 配置变成**强类型**的 :class:`BotConfig` 树，并在进入运行
之前完成全部离线校验。所有价格/金额字段在 dataclass 上统一是
:class:`decimal.Decimal`；YAML 里写成字符串或裸数字都可，解析时必须走
:func:`exexec.models.to_decimal`，**禁止 ``float()``**。

YAML 结构（必须逐字支持这些键，未知键一律报错）::

    exchange:      {name: okx|binance, sandbox: bool}
    account:       {api_key_env, secret_env, password_env?}
    market:        {symbol, margin_mode: spot|isolated|cross, leverage: int}
    grid:          {type: arithmetic|geometric, bounds: [lower, upper],
                    count: int, order_size_quote, direction: long_only|short_only|neutral}
    startup:       {init_inventory_pct: 0-100, warmup_order: market|limit|none}
    order:         {prefer_post_only: bool, fallback: limit|none,
                    max_spread_ticks: int, reduce_only_on_close: bool}
    borrow:        {mode: auto|manual|monitor_only, auto_repay: bool,
                    max_borrow_quote, interest_alert_pct}
    risk:          {max_notional_quote, max_margin_usage_pct, max_grids_per_symbol}
    margin_guard:  {warn_ratio, reduce_ratio, close_ratio}
    out_of_range:  {action: halt|flatten|hold, cooldown_sec}
    circuit_breaker: {max_daily_loss_quote, max_consecutive_errors, on_trip: halt_and_save}
    market_data:   {transport: ws_first|poll, ws_fail_threshold, ws_timeout_sec,
                    poll_interval_sec}
    reconcile:     {policy: adopt|cancel|halt}
    confirm_live:  bool
    state:         {path, event_log_path}

关键约束：

* **未知键报错**并有完整路径（如 ``grid.foo``），绝不静默忽略；
* ``load_config`` **不读环境变量、不联网**（``check`` 子命令依赖这一点）；
* :func:`resolve_secrets` 是唯一读取密钥的位置，只从环境变量（可先加载
  工作区 ``.env``）取值；异常消息里只出现变量名，绝不出现值；
* :func:`config_hash` 不含任何密钥，跨进程/跨机器稳定。
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional

import yaml

from .exchanges.common import is_contract_symbol
from .models import Direction, GridSpec, GridType, MarginMode, to_decimal

if TYPE_CHECKING:  # 仅类型注解，避免 config <-> exchanges 循环导入
    from .exchanges.base import Secrets

__all__ = [
    "ConfigError",
    "ExchangeConfig",
    "AccountConfig",
    "MarketConfig",
    "GridConfig",
    "StartupConfig",
    "OrderConfig",
    "BorrowConfig",
    "RiskConfig",
    "MarginGuardConfig",
    "OutOfRangeConfig",
    "CircuitBreakerConfig",
    "MarketDataConfig",
    "ReconcileConfig",
    "StateConfig",
    "BotConfig",
    "load_config",
    "validate_config",
    "resolve_secrets",
    "config_hash",
    # 常量（供 CLI / 测试引用，不改变既有公开 API）
    "SUPPORTED_EXCHANGES",
    "MAX_LEVERAGE",
    "MAX_GEOMETRIC_RATIO",
    "MIN_ORDER_NOTIONAL_QUOTE",
]

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

#: 当前支持的交易所 id（小写，与 ``exchanges.ADAPTERS`` 一致）。
SUPPORTED_EXCHANGES = ("okx", "binance")

#: 杠杆上限（需求硬约束：1 <= leverage <= 20）。
MAX_LEVERAGE = 20

#: 等比网格允许的最大 ``upper / lower`` 比值；超过视为配置错误。
MAX_GEOMETRIC_RATIO = Decimal("1000")

#: 离线校验时使用的每格最小名义金额（quote 计价）。
#:
#: 离线 ``check`` 拿不到 ``load_markets()`` 的 ``limits.cost.min``，因此用一个
#: **保守下限**：Binance 现货 BTC/USDT 实测 ``NOTIONAL.minNotional = 5``；
#: OKX 该字段为 ``None``（未知），离线阶段同样按 5 把关。真实下单前适配器/
#: 策略还会用交易所精度再校验一次（见 CONTRACT §14.13）。
MIN_ORDER_NOTIONAL_QUOTE = Decimal("5")

ZERO = Decimal("0")
ONE = Decimal("1")
HUNDRED = Decimal("100")

WARMUP_CHOICES: FrozenSet[str] = frozenset({"market", "limit", "none"})
FALLBACK_CHOICES: FrozenSet[str] = frozenset({"limit", "none"})
BORROW_MODE_CHOICES: FrozenSet[str] = frozenset({"auto", "manual", "monitor_only"})
OUT_OF_RANGE_CHOICES: FrozenSet[str] = frozenset({"halt", "flatten", "hold"})
ON_TRIP_CHOICES: FrozenSet[str] = frozenset({"halt_and_save"})
TRANSPORT_CHOICES: FrozenSet[str] = frozenset({"ws_first", "poll"})
RECONCILE_CHOICES: FrozenSet[str] = frozenset({"adopt", "cancel", "halt"})


class ConfigError(Exception):
    """配置缺失或非法。

    **消息里只能出现键名与变量名，绝不能出现密钥值。**
    """

    def __init__(self, message: str, *, path: Optional[str] = None,
                 key: Optional[str] = None) -> None:
        super().__init__(message)
        self.message = message
        self.path = path
        self.key = key


# --------------------------------------------------------------------------- #
# 类型矫正 / 解析辅助
# --------------------------------------------------------------------------- #
#
# 所有 helper 都在错误消息里带**完整字段路径**，这样 load_config 可以把
# 多个错误一次性列出来。dataclass 的 __post_init__ 复用同一组 helper，保证
# 直接构造对象（测试、下游代码）时字段类型依然正确。


def _require_text(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path}: 必须是字符串，当前 {type(value).__name__}")
    return value.strip()


def _optional_text(value: Any, path: str) -> Optional[str]:
    if value is None:
        return None
    return _require_text(value, path)


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{path}: 必须是布尔值 true/false，当前 {value!r}")
    return value


def _require_int(value: Any, path: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{path}: 必须是整数，当前 {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        # 允许 YAML 里被引号包起来的整数（"8"）；拒绝 "8.0" 与其它形式。
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            pass
    raise ValueError(f"{path}: 必须是整数，当前 {value!r}")


def _require_decimal(value: Any, path: str, *, optional: bool = False) -> Optional[Decimal]:
    try:
        result = to_decimal(value)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: 不是合法数字: {value!r}") from exc
    if result is None:
        if optional:
            return None
        raise ValueError(f"{path}: 不能为空")
    if not result.is_finite():
        raise ValueError(f"{path}: 必须是有限数字，当前 {result}")
    return result


def _require_enum(value: Any, path: str, enum_cls: type) -> Any:
    try:
        return enum_cls.from_value(value)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _require_choice(value: Any, path: str, allowed: FrozenSet[str]) -> str:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in allowed:
            return text
    allowed_text = ", ".join(sorted(allowed))
    raise ValueError(f"{path}: 非法值 {value!r}，合法值为: {allowed_text}")


def _dec_or_error(value: Any, path: str, errors: List[str]) -> Optional[Decimal]:
    """校验用：转 Decimal；失败时记错误并返回 None（绝不抛异常）。"""
    if value is None:
        errors.append(f"{path}: 不能为空")
        return None
    try:
        result = to_decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        errors.append(f"{path}: 必须是数字，当前 {value!r}")
        return None
    if result is None or not result.is_finite():
        errors.append(f"{path}: 必须是有限数字，当前 {value!r}")
        return None
    return result


def _int_or_error(value: Any, path: str, errors: List[str],
                  *, minimum: Optional[int] = None) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(f"{path}: 必须是整数，当前 {value!r}")
        return None
    if minimum is not None and value < minimum:
        errors.append(f"{path}: 必须 >= {minimum}，当前 {value}")
        return None
    return value


def _bool_or_error(value: Any, path: str, errors: List[str]) -> Optional[bool]:
    if not isinstance(value, bool):
        errors.append(f"{path}: 必须是布尔值 true/false，当前 {value!r}")
        return None
    return value


def _enum_or_error(value: Any, path: str, enum_cls: type,
                   errors: List[str]) -> Any:
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls.from_value(value)
    except ValueError:
        allowed = ", ".join(member.value for member in enum_cls)
        errors.append(f"{path}: 非法值 {value!r}，合法值为: {allowed}")
        return None


def _choice_or_error(value: Any, path: str, allowed: FrozenSet[str],
                     errors: List[str]) -> Optional[str]:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in allowed:
            return text
    allowed_text = ", ".join(sorted(allowed))
    errors.append(f"{path}: 非法值 {value!r}，合法值为: {allowed_text}")
    return None


# --------------------------------------------------------------------------- #
# 各配置段
# --------------------------------------------------------------------------- #

@dataclass
class ExchangeConfig:
    """``exchange:`` 段。"""

    name: str = "okx"          # 仅支持 "okx" | "binance"（小写）
    sandbox: bool = False      # OKX 走模拟盘 header；Binance 走 testnet URL

    def __post_init__(self) -> None:
        self.name = _require_text(self.name, "exchange.name").lower()
        self.sandbox = _require_bool(self.sandbox, "exchange.sandbox")


@dataclass
class AccountConfig:
    """``account:`` 段——**只存环境变量名，不存密钥本身**。"""

    api_key_env: str = "OKX_API_KEY"
    secret_env: str = "OKX_SECRET"
    password_env: Optional[str] = "OKX_PASSWORD"  # OKX 必填；Binance 用不到时设 None

    def __post_init__(self) -> None:
        self.api_key_env = _require_text(self.api_key_env, "account.api_key_env")
        self.secret_env = _require_text(self.secret_env, "account.secret_env")
        self.password_env = _optional_text(self.password_env, "account.password_env")


@dataclass
class MarketConfig:
    """``market:`` 段。"""

    symbol: str = "BTC/USDT"
    margin_mode: MarginMode = MarginMode.SPOT
    leverage: int = 1

    def __post_init__(self) -> None:
        self.symbol = _require_text(self.symbol, "market.symbol")
        self.margin_mode = _require_enum(self.margin_mode, "market.margin_mode", MarginMode)
        self.leverage = _require_int(self.leverage, "market.leverage")


@dataclass
class GridConfig:
    """``grid:`` 段。``bounds`` 在 YAML 里是二元数组。"""

    type: GridType = GridType.ARITHMETIC
    bounds: List[Decimal] = field(default_factory=lambda: [ZERO, ZERO])
    count: int = 10
    order_size_quote: Decimal = ZERO
    direction: Direction = Direction.NEUTRAL

    def __post_init__(self) -> None:
        self.type = _require_enum(self.type, "grid.type", GridType)
        if not isinstance(self.bounds, (list, tuple)):
            raise ValueError("grid.bounds: 必须是 [lower, upper] 数组")
        self.bounds = [
            _require_decimal(item, f"grid.bounds[{index}]")
            for index, item in enumerate(self.bounds)
        ]
        self.count = _require_int(self.count, "grid.count")
        self.order_size_quote = _require_decimal(
            self.order_size_quote, "grid.order_size_quote"
        )
        self.direction = _require_enum(self.direction, "grid.direction", Direction)


@dataclass
class StartupConfig:
    """``startup:`` 段——首启建仓策略。"""

    init_inventory_pct: Decimal = ZERO          # 0-100，按当前价折算底仓占比
    warmup_order: str = "none"                  # "market" | "limit" | "none"

    def __post_init__(self) -> None:
        self.init_inventory_pct = _require_decimal(
            self.init_inventory_pct, "startup.init_inventory_pct"
        )
        self.warmup_order = _require_choice(
            self.warmup_order, "startup.warmup_order", WARMUP_CHOICES
        )


@dataclass
class OrderConfig:
    """``order:`` 段——挂单偏好与撮合约束。"""

    prefer_post_only: bool = True
    fallback: str = "limit"       # "limit" | "none"
    max_spread_ticks: int = 5
    reduce_only_on_close: bool = True

    def __post_init__(self) -> None:
        self.prefer_post_only = _require_bool(
            self.prefer_post_only, "order.prefer_post_only"
        )
        self.fallback = _require_choice(self.fallback, "order.fallback", FALLBACK_CHOICES)
        self.max_spread_ticks = _require_int(
            self.max_spread_ticks, "order.max_spread_ticks"
        )
        self.reduce_only_on_close = _require_bool(
            self.reduce_only_on_close, "order.reduce_only_on_close"
        )


@dataclass
class BorrowConfig:
    """``borrow:`` 段——真借币杠杆的借贷策略。"""

    mode: str = "auto"                  # "auto" | "manual" | "monitor_only"
    auto_repay: bool = True
    max_borrow_quote: Optional[Decimal] = None
    interest_alert_pct: Decimal = Decimal("5")

    def __post_init__(self) -> None:
        self.mode = _require_choice(self.mode, "borrow.mode", BORROW_MODE_CHOICES)
        self.auto_repay = _require_bool(self.auto_repay, "borrow.auto_repay")
        self.max_borrow_quote = _require_decimal(
            self.max_borrow_quote, "borrow.max_borrow_quote", optional=True
        )
        self.interest_alert_pct = _require_decimal(
            self.interest_alert_pct, "borrow.interest_alert_pct"
        )


@dataclass
class RiskConfig:
    """``risk:`` 段——仓位/资金上限。"""

    max_notional_quote: Decimal = ZERO
    max_margin_usage_pct: Decimal = Decimal("80")
    max_grids_per_symbol: int = 1

    def __post_init__(self) -> None:
        self.max_notional_quote = _require_decimal(
            self.max_notional_quote, "risk.max_notional_quote"
        )
        self.max_margin_usage_pct = _require_decimal(
            self.max_margin_usage_pct, "risk.max_margin_usage_pct"
        )
        self.max_grids_per_symbol = _require_int(
            self.max_grids_per_symbol, "risk.max_grids_per_symbol"
        )


@dataclass
class MarginGuardConfig:
    """``margin_guard:`` 段——保证金率三档阈值（百分比数值，且 warn > reduce > close > 1）。"""

    warn_ratio: Decimal = Decimal("200")
    reduce_ratio: Decimal = Decimal("150")
    close_ratio: Decimal = Decimal("120")

    def __post_init__(self) -> None:
        self.warn_ratio = _require_decimal(self.warn_ratio, "margin_guard.warn_ratio")
        self.reduce_ratio = _require_decimal(self.reduce_ratio, "margin_guard.reduce_ratio")
        self.close_ratio = _require_decimal(self.close_ratio, "margin_guard.close_ratio")


@dataclass
class OutOfRangeConfig:
    """``out_of_range:`` 段——区间穿破处置。"""

    action: str = "halt"          # "halt" | "flatten" | "hold"
    cooldown_sec: int = 300

    def __post_init__(self) -> None:
        self.action = _require_choice(
            self.action, "out_of_range.action", OUT_OF_RANGE_CHOICES
        )
        self.cooldown_sec = _require_int(self.cooldown_sec, "out_of_range.cooldown_sec")


@dataclass
class CircuitBreakerConfig:
    """``circuit_breaker:`` 段——熔断停机。"""

    max_daily_loss_quote: Decimal = ZERO
    max_consecutive_errors: int = 5
    on_trip: str = "halt_and_save"

    def __post_init__(self) -> None:
        self.max_daily_loss_quote = _require_decimal(
            self.max_daily_loss_quote, "circuit_breaker.max_daily_loss_quote"
        )
        self.max_consecutive_errors = _require_int(
            self.max_consecutive_errors, "circuit_breaker.max_consecutive_errors"
        )
        self.on_trip = _require_choice(
            self.on_trip, "circuit_breaker.on_trip", ON_TRIP_CHOICES
        )


@dataclass
class MarketDataConfig:
    """``market_data:`` 段——WS 优先、失败降级 REST 轮询。"""

    transport: str = "ws_first"       # "ws_first" | "poll"
    ws_fail_threshold: int = 3
    ws_timeout_sec: int = 15
    poll_interval_sec: int = 2

    def __post_init__(self) -> None:
        self.transport = _require_choice(
            self.transport, "market_data.transport", TRANSPORT_CHOICES
        )
        self.ws_fail_threshold = _require_int(
            self.ws_fail_threshold, "market_data.ws_fail_threshold"
        )
        self.ws_timeout_sec = _require_int(
            self.ws_timeout_sec, "market_data.ws_timeout_sec"
        )
        self.poll_interval_sec = _require_int(
            self.poll_interval_sec, "market_data.poll_interval_sec"
        )


@dataclass
class ReconcileConfig:
    """``reconcile:`` 段——启动对账策略。"""

    policy: str = "adopt"  # "adopt" | "cancel" | "halt"

    def __post_init__(self) -> None:
        self.policy = _require_choice(self.policy, "reconcile.policy", RECONCILE_CHOICES)


@dataclass
class StateConfig:
    """``state:`` 段——SQLite 与事件日志路径。"""

    path: str = "state/exexec.db"
    event_log_path: str = "logs/events.jsonl"

    def __post_init__(self) -> None:
        self.path = _require_text(self.path, "state.path")
        self.event_log_path = _require_text(self.event_log_path, "state.event_log_path")


@dataclass
class BotConfig:
    """完整配置树。``exchange`` 段同时供适配器构造使用。"""

    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    account: AccountConfig = field(default_factory=AccountConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    startup: StartupConfig = field(default_factory=StartupConfig)
    order: OrderConfig = field(default_factory=OrderConfig)
    borrow: BorrowConfig = field(default_factory=BorrowConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    margin_guard: MarginGuardConfig = field(default_factory=MarginGuardConfig)
    out_of_range: OutOfRangeConfig = field(default_factory=OutOfRangeConfig)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    market_data: MarketDataConfig = field(default_factory=MarketDataConfig)
    reconcile: ReconcileConfig = field(default_factory=ReconcileConfig)
    state: StateConfig = field(default_factory=StateConfig)
    confirm_live: bool = False

    def __post_init__(self) -> None:
        self.confirm_live = _require_bool(self.confirm_live, "confirm_live")

    def grid_spec(self) -> GridSpec:
        """把 ``grid`` 段折叠成 :class:`exexec.models.GridSpec`。

        ``bounds[0]`` 是 lower、``bounds[1]`` 是 upper；``count`` /
        ``order_size_quote`` 原样带入。**不做业务校验**，校验在
        :func:`validate_config`。
        """
        bounds = list(self.grid.bounds)
        if len(bounds) != 2:
            raise ConfigError(
                f"grid.bounds: 必须包含 2 个价格（lower, upper），当前 {len(bounds)} 个",
                key="grid.bounds",
            )
        return GridSpec(
            symbol=self.market.symbol,
            grid_type=self.grid.type,
            lower=bounds[0],
            upper=bounds[1],
            count=self.grid.count,
            order_size_quote=self.grid.order_size_quote,
            direction=self.grid.direction,
        )

    def to_safe_dict(self) -> Dict[str, Any]:
        """序列化用于日志/``config_hash`` 的字典。

        **显式白名单**：逐字段手写，绝不 ``asdict(self)``。账户段只有环境
        变量名（本来就不含密钥），但仍按白名单输出，避免将来新增字段时把
        密钥带进日志。所有 ``Decimal`` 转成**规范化的十进制字符串**，使同一
        数值的 ``"100"`` / ``100.0`` 得到相同哈希。
        """
        return {
            "exchange": {
                "name": _text_value(self.exchange.name),
                "sandbox": bool(self.exchange.sandbox),
            },
            "account": {
                "api_key_env": _text_value(self.account.api_key_env),
                "secret_env": _text_value(self.account.secret_env),
                "password_env": _text_value(self.account.password_env),
            },
            "market": {
                "symbol": _text_value(self.market.symbol),
                "margin_mode": _enum_text(self.market.margin_mode),
                "leverage": self.market.leverage,
            },
            "grid": {
                "type": _enum_text(self.grid.type),
                "bounds": [_decimal_text(item) for item in self.grid.bounds],
                "count": self.grid.count,
                "order_size_quote": _decimal_text(self.grid.order_size_quote),
                "direction": _enum_text(self.grid.direction),
            },
            "startup": {
                "init_inventory_pct": _decimal_text(self.startup.init_inventory_pct),
                "warmup_order": _text_value(self.startup.warmup_order),
            },
            "order": {
                "prefer_post_only": bool(self.order.prefer_post_only),
                "fallback": _text_value(self.order.fallback),
                "max_spread_ticks": self.order.max_spread_ticks,
                "reduce_only_on_close": bool(self.order.reduce_only_on_close),
            },
            "borrow": {
                "mode": _text_value(self.borrow.mode),
                "auto_repay": bool(self.borrow.auto_repay),
                "max_borrow_quote": _decimal_text(self.borrow.max_borrow_quote),
                "interest_alert_pct": _decimal_text(self.borrow.interest_alert_pct),
            },
            "risk": {
                "max_notional_quote": _decimal_text(self.risk.max_notional_quote),
                "max_margin_usage_pct": _decimal_text(self.risk.max_margin_usage_pct),
                "max_grids_per_symbol": self.risk.max_grids_per_symbol,
            },
            "margin_guard": {
                "warn_ratio": _decimal_text(self.margin_guard.warn_ratio),
                "reduce_ratio": _decimal_text(self.margin_guard.reduce_ratio),
                "close_ratio": _decimal_text(self.margin_guard.close_ratio),
            },
            "out_of_range": {
                "action": _text_value(self.out_of_range.action),
                "cooldown_sec": self.out_of_range.cooldown_sec,
            },
            "circuit_breaker": {
                "max_daily_loss_quote": _decimal_text(
                    self.circuit_breaker.max_daily_loss_quote
                ),
                "max_consecutive_errors": self.circuit_breaker.max_consecutive_errors,
                "on_trip": _text_value(self.circuit_breaker.on_trip),
            },
            "market_data": {
                "transport": _text_value(self.market_data.transport),
                "ws_fail_threshold": self.market_data.ws_fail_threshold,
                "ws_timeout_sec": self.market_data.ws_timeout_sec,
                "poll_interval_sec": self.market_data.poll_interval_sec,
            },
            "reconcile": {"policy": _text_value(self.reconcile.policy)},
            "confirm_live": bool(self.confirm_live),
            "state": {
                "path": _text_value(self.state.path),
                "event_log_path": _text_value(self.state.event_log_path),
            },
        }


def _text_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    return str(value)


def _enum_text(value: Any) -> str:
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def _canonical_decimal(value: Decimal) -> str:
    """十进制规范形式：去掉多余尾零/指数，``"100"`` 与 ``"100.0"`` 同形。"""
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def _decimal_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return str(value)
        return _canonical_decimal(value)
    try:
        parsed = to_decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        return str(value)
    if parsed is None:
        return None
    if not parsed.is_finite():
        return str(parsed)
    return _canonical_decimal(parsed)


# --------------------------------------------------------------------------- #
# YAML 解析（schema 驱动，保证未知键报错 + 错误聚合）
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class _FieldSpec:
    """单个配置字段的解析规则。"""

    kind: str                       # text / optional_text / bool / int / decimal / ...
    enum: Optional[type] = None
    choices: FrozenSet[str] = frozenset()


def _field(kind: str, *, enum: Optional[type] = None,
           choices: FrozenSet[str] = frozenset()) -> _FieldSpec:
    return _FieldSpec(kind=kind, enum=enum, choices=choices)


#: 段名 -> (dataclass, {字段名: 解析规则})。键名即契约，逐字对应。
_SECTION_SPECS: Dict[str, tuple] = {
    "exchange": (
        ExchangeConfig,
        {
            "name": _field("text"),
            "sandbox": _field("bool"),
        },
    ),
    "account": (
        AccountConfig,
        {
            "api_key_env": _field("text"),
            "secret_env": _field("text"),
            "password_env": _field("optional_text"),
        },
    ),
    "market": (
        MarketConfig,
        {
            "symbol": _field("text"),
            "margin_mode": _field("enum", enum=MarginMode),
            "leverage": _field("int"),
        },
    ),
    "grid": (
        GridConfig,
        {
            "type": _field("enum", enum=GridType),
            "bounds": _field("decimal_list"),
            "count": _field("int"),
            "order_size_quote": _field("decimal"),
            "direction": _field("enum", enum=Direction),
        },
    ),
    "startup": (
        StartupConfig,
        {
            "init_inventory_pct": _field("decimal"),
            "warmup_order": _field("choice", choices=WARMUP_CHOICES),
        },
    ),
    "order": (
        OrderConfig,
        {
            "prefer_post_only": _field("bool"),
            "fallback": _field("choice", choices=FALLBACK_CHOICES),
            "max_spread_ticks": _field("int"),
            "reduce_only_on_close": _field("bool"),
        },
    ),
    "borrow": (
        BorrowConfig,
        {
            "mode": _field("choice", choices=BORROW_MODE_CHOICES),
            "auto_repay": _field("bool"),
            "max_borrow_quote": _field("optional_decimal"),
            "interest_alert_pct": _field("decimal"),
        },
    ),
    "risk": (
        RiskConfig,
        {
            "max_notional_quote": _field("decimal"),
            "max_margin_usage_pct": _field("decimal"),
            "max_grids_per_symbol": _field("int"),
        },
    ),
    "margin_guard": (
        MarginGuardConfig,
        {
            "warn_ratio": _field("decimal"),
            "reduce_ratio": _field("decimal"),
            "close_ratio": _field("decimal"),
        },
    ),
    "out_of_range": (
        OutOfRangeConfig,
        {
            "action": _field("choice", choices=OUT_OF_RANGE_CHOICES),
            "cooldown_sec": _field("int"),
        },
    ),
    "circuit_breaker": (
        CircuitBreakerConfig,
        {
            "max_daily_loss_quote": _field("decimal"),
            "max_consecutive_errors": _field("int"),
            "on_trip": _field("choice", choices=ON_TRIP_CHOICES),
        },
    ),
    "market_data": (
        MarketDataConfig,
        {
            "transport": _field("choice", choices=TRANSPORT_CHOICES),
            "ws_fail_threshold": _field("int"),
            "ws_timeout_sec": _field("int"),
            "poll_interval_sec": _field("int"),
        },
    ),
    "reconcile": (
        ReconcileConfig,
        {
            "policy": _field("choice", choices=RECONCILE_CHOICES),
        },
    ),
    "state": (
        StateConfig,
        {
            "path": _field("text"),
            "event_log_path": _field("text"),
        },
    ),
}


def _parse_field(path: str, spec: _FieldSpec, value: Any) -> Any:
    """按 schema 解析单个字段；失败抛 ``ValueError``（消息已含路径）。"""
    kind = spec.kind
    if kind == "text":
        return _require_text(value, path)
    if kind == "optional_text":
        return _optional_text(value, path)
    if kind == "bool":
        return _require_bool(value, path)
    if kind == "int":
        return _require_int(value, path)
    if kind == "decimal":
        return _require_decimal(value, path)
    if kind == "optional_decimal":
        return _require_decimal(value, path, optional=True)
    if kind == "decimal_list":
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path}: 必须是数字数组，当前 {type(value).__name__}")
        return [
            _require_decimal(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    if kind == "enum":
        if spec.enum is None:  # pragma: no cover - schema 自检
            raise AssertionError(f"{path}: schema 缺少 enum 类型")
        return _require_enum(value, path, spec.enum)
    if kind == "choice":
        return _require_choice(value, path, spec.choices)
    raise AssertionError(f"{path}: 未知字段类型 {kind!r}")  # pragma: no cover


def _parse_section(name: str, cls: type, fields: Dict[str, _FieldSpec],
                   raw: Any, errors: List[str]) -> Any:
    """解析一个配置段，返回 dataclass 实例；错误追加到 ``errors``。"""
    if raw is None:
        raw = {}
    if not isinstance(raw, MappingABC):
        errors.append(f"{name}: 必须是映射（mapping），当前 {type(raw).__name__}")
        raw = {}

    kwargs: Dict[str, Any] = {}
    for key, value in raw.items():
        key_text = str(key)
        spec = fields.get(key_text)
        if spec is None:
            errors.append(
                f"{name}.{key_text}: 未知配置键（未在契约中定义，拒绝静默忽略）"
            )
            continue
        try:
            kwargs[key_text] = _parse_field(f"{name}.{key_text}", spec, value)
        except (ValueError, TypeError, InvalidOperation) as exc:
            errors.append(str(exc))

    try:
        return cls(**kwargs)
    except (TypeError, ValueError, InvalidOperation) as exc:
        errors.append(f"{name}: {exc}")
        return cls()


# --------------------------------------------------------------------------- #
# 严格 YAML 加载：拒绝重复键（重复键等于静默覆盖，与"未知键报错"同一精神）
# --------------------------------------------------------------------------- #

def _construct_mapping_strict(loader: yaml.SafeLoader, node: yaml.MappingNode,
                              deep: bool = False) -> Dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: Dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:  # 不可哈希的键
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"配置键必须是标量，当前 {type(key).__name__}",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"重复的配置键 {key!r}（重复键会被静默覆盖，拒绝接受）",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


class _StrictSafeLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` + 重复键检测。"""


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_strict,
)


# --------------------------------------------------------------------------- #
# 入口函数
# --------------------------------------------------------------------------- #

def load_config(path: str) -> BotConfig:
    """读取 YAML 并构造 :class:`BotConfig`。

    * 文件不存在 -> ``ConfigError``（消息含绝对路径）。
    * YAML 顶层必须是 mapping；**未知键必须报错**并指出完整路径（如
      ``grid.foo``），拒绝静默忽略。
    * 所有价格/金额走 :func:`exexec.models.to_decimal` 解析，禁止 ``float()``。
    * 枚举字段用 ``MarginMode.from_value`` 等严格解析，非法值列出合法值。
    * 解析完成后**必须**调用 :func:`validate_config`；有错误则抛
      ``ConfigError``，消息为逐条错误的换行拼接。
    * 本函数**不读环境变量、不联网**（``check`` 子命令依赖这一点）。
    """
    resolved = Path(path).expanduser()
    try:
        resolved = resolved.resolve()
    except OSError:  # pragma: no cover - 极端路径问题
        pass

    if not resolved.exists():
        raise ConfigError(f"配置文件不存在: {resolved}", path=str(resolved))
    if not resolved.is_file():
        raise ConfigError(f"配置路径不是文件: {resolved}", path=str(resolved))

    try:
        text = resolved.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ConfigError(
            f"无法读取配置文件 {resolved}: {exc.strerror or exc}",
            path=str(resolved),
        ) from exc

    try:
        data = yaml.load(text, Loader=_StrictSafeLoader)
    except yaml.YAMLError as exc:
        # 只输出 problem 与行列，不输出解析出错的那一行内容（避免万一有人把
        # 密钥写进 YAML 时被异常回显）。
        problem = getattr(exc, "problem", None) or type(exc).__name__
        mark = getattr(exc, "problem_mark", None)
        where = f"，第 {mark.line + 1} 行" if mark is not None else ""
        raise ConfigError(
            f"YAML 解析失败 {resolved}{where}: {problem}", path=str(resolved)
        ) from exc

    if data is None:
        raise ConfigError(f"配置文件为空: {resolved}", path=str(resolved))
    if not isinstance(data, MappingABC):
        raise ConfigError(
            f"配置文件顶层必须是映射（mapping），当前 {type(data).__name__}: {resolved}",
            path=str(resolved),
        )

    errors: List[str] = []

    known_top_level = set(_SECTION_SPECS) | {"confirm_live"}
    for key in data:
        key_text = str(key)
        if key_text not in known_top_level:
            errors.append(f"{key_text}: 未知配置键（未在契约中定义，拒绝静默忽略）")

    sections: Dict[str, Any] = {}
    for name, (cls, fields) in _SECTION_SPECS.items():
        sections[name] = _parse_section(name, cls, fields, data.get(name, {}), errors)

    confirm_live = False
    if "confirm_live" in data:
        try:
            confirm_live = _require_bool(data["confirm_live"], "confirm_live")
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))

    config = BotConfig(confirm_live=confirm_live, **sections)
    errors.extend(validate_config(config))

    if errors:
        detail = "\n".join(f"  - {message}" for message in errors)
        raise ConfigError(
            f"配置无效 ({resolved}):\n{detail}", path=str(resolved)
        )
    return config


def validate_config(cfg: BotConfig) -> List[str]:
    """返回**全部**校验错误（空列表表示通过）。不抛异常。

    覆盖项（每条错误都指明字段路径与具体数值）：

    * ``grid.bounds``：长度 2、``lower > 0``、``lower < upper``；
    * ``grid.count >= 2``；
    * ``grid.type == geometric`` 时 ``upper/lower`` 比值在 ``(1, 1000]``；
    * ``grid.order_size_quote > 0``，且每格名义金额不低于
      :data:`MIN_ORDER_NOTIONAL_QUOTE`（离线保守下限，不联网）；
    * ``market.margin_mode != spot`` 时 ``1 <= leverage <= 20``；
    * ``borrow.mode == auto`` 时 ``max_borrow_quote`` 必填且 > 0；
    * ``margin_guard``：``warn_ratio > reduce_ratio > close_ratio > 1``；
    * ``startup.init_inventory_pct`` 在 ``0..100``；
    * 各字符串型枚举/取值合法；
    * ``state.path`` / ``state.event_log_path`` 非空；
    * ``risk.max_notional_quote > 0``，``risk.max_margin_usage_pct`` 在 ``(0, 100]``。

    额外严格项（契约未逐条列出但属同一语义）：OKX 必须配置
    ``account.password_env``；环境变量名不能为空；整型字段不能为负等。
    """
    errors: List[str] = []

    # -- exchange ---------------------------------------------------------- #
    exchange_name = (
        cfg.exchange.name.strip().lower()
        if isinstance(cfg.exchange.name, str)
        else ""
    )
    if exchange_name not in SUPPORTED_EXCHANGES:
        errors.append(
            f"exchange.name: 必须是 {' / '.join(SUPPORTED_EXCHANGES)} 之一，"
            f"当前 {cfg.exchange.name!r}"
        )
    _bool_or_error(cfg.exchange.sandbox, "exchange.sandbox", errors)

    # -- account ----------------------------------------------------------- #
    for env_field in ("api_key_env", "secret_env"):
        raw_name = getattr(cfg.account, env_field, None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            errors.append(
                f"account.{env_field}: 不能为空（必须填写环境变量名，而不是密钥本身）"
            )
    password_env = getattr(cfg.account, "password_env", None)
    if password_env is not None and not isinstance(password_env, str):
        errors.append(
            f"account.password_env: 必须是字符串或 null，当前 {password_env!r}"
        )
    elif exchange_name == "okx" and (
        not isinstance(password_env, str) or not password_env.strip()
    ):
        errors.append("account.password_env: OKX 必须配置 API passphrase 的环境变量名")

    # -- market ------------------------------------------------------------ #
    symbol = cfg.market.symbol if isinstance(cfg.market.symbol, str) else ""
    if not symbol.strip():
        errors.append("market.symbol: 不能为空")

    margin_mode = _enum_or_error(
        cfg.market.margin_mode, "market.margin_mode", MarginMode, errors
    )
    if symbol.strip() and is_contract_symbol(symbol) and margin_mode is MarginMode.SPOT:
        errors.append(
            f"market.margin_mode: 合约标的 {symbol.strip()!r} 不支持 spot 模式，"
            "请设为 isolated 或 cross"
        )
    leverage = _int_or_error(cfg.market.leverage, "market.leverage", errors)
    if leverage is not None and margin_mode is not None:
        if margin_mode.is_margin and not (1 <= leverage <= MAX_LEVERAGE):
            errors.append(
                f"market.leverage: {margin_mode} 模式必须在 1..{MAX_LEVERAGE} 之间，"
                f"当前 {leverage}"
            )
        elif not margin_mode.is_margin and leverage < 0:
            errors.append(f"market.leverage: 不能为负，当前 {leverage}")

    # -- grid -------------------------------------------------------------- #
    grid_type = _enum_or_error(cfg.grid.type, "grid.type", GridType, errors)
    _enum_or_error(cfg.grid.direction, "grid.direction", Direction, errors)

    bounds = cfg.grid.bounds
    lower: Optional[Decimal] = None
    upper: Optional[Decimal] = None
    if not isinstance(bounds, (list, tuple)):
        errors.append(f"grid.bounds: 必须是 [lower, upper] 数组，当前 {bounds!r}")
    elif len(bounds) != 2:
        errors.append(
            f"grid.bounds: 必须包含 2 个价格（lower, upper），"
            f"当前 {len(bounds)} 个: {bounds!r}"
        )
    else:
        lower = _dec_or_error(bounds[0], "grid.bounds[0] (lower)", errors)
        upper = _dec_or_error(bounds[1], "grid.bounds[1] (upper)", errors)
        if lower is not None and lower <= ZERO:
            errors.append(f"grid.bounds[0] (lower): 必须 > 0，当前 {lower}")
        if upper is not None and upper <= ZERO:
            errors.append(f"grid.bounds[1] (upper): 必须 > 0，当前 {upper}")
        if (
            lower is not None
            and upper is not None
            and lower > ZERO
            and upper > ZERO
        ):
            if lower >= upper:
                errors.append(
                    f"grid.bounds: 必须满足 lower < upper，"
                    f"当前 lower={lower}, upper={upper}"
                )
            elif grid_type is GridType.GEOMETRIC:
                ratio = upper / lower
                if ratio > MAX_GEOMETRIC_RATIO:
                    errors.append(
                        f"grid.bounds: geometric 网格的 upper/lower 比值必须 "
                        f"<= {MAX_GEOMETRIC_RATIO}，当前 {lower}..{upper} "
                        f"比值 {ratio}"
                    )

    _int_or_error(cfg.grid.count, "grid.count", errors, minimum=2)

    order_size = _dec_or_error(
        cfg.grid.order_size_quote, "grid.order_size_quote", errors
    )
    if order_size is not None:
        if order_size <= ZERO:
            errors.append(f"grid.order_size_quote: 必须 > 0，当前 {order_size}")
        elif order_size < MIN_ORDER_NOTIONAL_QUOTE:
            errors.append(
                f"grid.order_size_quote: 每格名义金额不得低于最小名义金额 "
                f"{MIN_ORDER_NOTIONAL_QUOTE}（quote 计价），当前 {order_size}"
            )

    # -- startup ----------------------------------------------------------- #
    inventory_pct = _dec_or_error(
        cfg.startup.init_inventory_pct, "startup.init_inventory_pct", errors
    )
    if inventory_pct is not None and not (ZERO <= inventory_pct <= HUNDRED):
        errors.append(
            f"startup.init_inventory_pct: 必须在 0..100 之间，当前 {inventory_pct}"
        )
    _choice_or_error(
        cfg.startup.warmup_order, "startup.warmup_order", WARMUP_CHOICES, errors
    )

    # -- order ------------------------------------------------------------- #
    _bool_or_error(cfg.order.prefer_post_only, "order.prefer_post_only", errors)
    _choice_or_error(cfg.order.fallback, "order.fallback", FALLBACK_CHOICES, errors)
    _int_or_error(cfg.order.max_spread_ticks, "order.max_spread_ticks", errors, minimum=0)
    _bool_or_error(
        cfg.order.reduce_only_on_close, "order.reduce_only_on_close", errors
    )

    # -- borrow ------------------------------------------------------------ #
    borrow_mode = _choice_or_error(
        cfg.borrow.mode, "borrow.mode", BORROW_MODE_CHOICES, errors
    )
    _bool_or_error(cfg.borrow.auto_repay, "borrow.auto_repay", errors)
    max_borrow = cfg.borrow.max_borrow_quote
    if max_borrow is None:
        if borrow_mode == "auto":
            errors.append(
                "borrow.max_borrow_quote: borrow.mode=auto 时必须配置且 > 0，当前缺失"
            )
    else:
        max_borrow_dec = _dec_or_error(
            max_borrow, "borrow.max_borrow_quote", errors
        )
        if max_borrow_dec is not None and max_borrow_dec <= ZERO:
            errors.append(
                f"borrow.max_borrow_quote: 必须 > 0，当前 {max_borrow_dec}"
            )
    interest_alert = _dec_or_error(
        cfg.borrow.interest_alert_pct, "borrow.interest_alert_pct", errors
    )
    if interest_alert is not None and interest_alert < ZERO:
        errors.append(
            f"borrow.interest_alert_pct: 必须 >= 0，当前 {interest_alert}"
        )

    # -- risk -------------------------------------------------------------- #
    max_notional = _dec_or_error(
        cfg.risk.max_notional_quote, "risk.max_notional_quote", errors
    )
    if max_notional is not None and max_notional <= ZERO:
        errors.append(f"risk.max_notional_quote: 必须 > 0，当前 {max_notional}")

    margin_usage = _dec_or_error(
        cfg.risk.max_margin_usage_pct, "risk.max_margin_usage_pct", errors
    )
    if margin_usage is not None and not (ZERO < margin_usage <= HUNDRED):
        errors.append(
            f"risk.max_margin_usage_pct: 必须在 (0, 100] 之间，当前 {margin_usage}"
        )

    _int_or_error(
        cfg.risk.max_grids_per_symbol, "risk.max_grids_per_symbol", errors, minimum=1
    )

    # -- margin_guard ------------------------------------------------------ #
    warn_ratio = _dec_or_error(
        cfg.margin_guard.warn_ratio, "margin_guard.warn_ratio", errors
    )
    reduce_ratio = _dec_or_error(
        cfg.margin_guard.reduce_ratio, "margin_guard.reduce_ratio", errors
    )
    close_ratio = _dec_or_error(
        cfg.margin_guard.close_ratio, "margin_guard.close_ratio", errors
    )
    if all(ratio is not None for ratio in (warn_ratio, reduce_ratio, close_ratio)):
        if not (warn_ratio > reduce_ratio > close_ratio > ONE):  # type: ignore[operator]
            errors.append(
                "margin_guard: 必须满足 warn_ratio > reduce_ratio > close_ratio > 1，"
                f"当前 {warn_ratio} / {reduce_ratio} / {close_ratio}"
            )

    # -- out_of_range ------------------------------------------------------ #
    _choice_or_error(
        cfg.out_of_range.action, "out_of_range.action", OUT_OF_RANGE_CHOICES, errors
    )
    _int_or_error(
        cfg.out_of_range.cooldown_sec, "out_of_range.cooldown_sec", errors, minimum=0
    )

    # -- circuit_breaker --------------------------------------------------- #
    daily_loss = _dec_or_error(
        cfg.circuit_breaker.max_daily_loss_quote,
        "circuit_breaker.max_daily_loss_quote",
        errors,
    )
    if daily_loss is not None and daily_loss < ZERO:
        errors.append(
            f"circuit_breaker.max_daily_loss_quote: 必须 >= 0，当前 {daily_loss}"
        )
    _int_or_error(
        cfg.circuit_breaker.max_consecutive_errors,
        "circuit_breaker.max_consecutive_errors",
        errors,
        minimum=1,
    )
    _choice_or_error(
        cfg.circuit_breaker.on_trip,
        "circuit_breaker.on_trip",
        ON_TRIP_CHOICES,
        errors,
    )

    # -- market_data ------------------------------------------------------- #
    _choice_or_error(
        cfg.market_data.transport,
        "market_data.transport",
        TRANSPORT_CHOICES,
        errors,
    )
    _int_or_error(
        cfg.market_data.ws_fail_threshold,
        "market_data.ws_fail_threshold",
        errors,
        minimum=1,
    )
    _int_or_error(
        cfg.market_data.ws_timeout_sec,
        "market_data.ws_timeout_sec",
        errors,
        minimum=1,
    )
    _int_or_error(
        cfg.market_data.poll_interval_sec,
        "market_data.poll_interval_sec",
        errors,
        minimum=1,
    )

    # -- reconcile --------------------------------------------------------- #
    _choice_or_error(
        cfg.reconcile.policy, "reconcile.policy", RECONCILE_CHOICES, errors
    )

    # -- state ------------------------------------------------------------- #
    state_path = cfg.state.path if isinstance(cfg.state.path, str) else ""
    if not state_path.strip():
        errors.append("state.path: 不能为空（SQLite 状态库路径）")
    event_log_path = (
        cfg.state.event_log_path if isinstance(cfg.state.event_log_path, str) else ""
    )
    if not event_log_path.strip():
        errors.append("state.event_log_path: 不能为空（JSONL 事件日志路径）")

    # -- confirm_live ------------------------------------------------------ #
    _bool_or_error(cfg.confirm_live, "confirm_live", errors)

    return errors


# --------------------------------------------------------------------------- #
# 密钥解析
# --------------------------------------------------------------------------- #

def _workspace_env_candidates() -> List[Path]:
    """``.env`` 的候选位置：当前工作目录优先，其次项目根目录。"""
    candidates: List[Path] = []
    try:
        candidates.append(Path.cwd() / ".env")
    except OSError:  # pragma: no cover - cwd 已被删除等极端情况
        pass
    project_root = Path(__file__).resolve().parents[2]
    candidates.append(project_root / ".env")

    seen = set()
    unique: List[Path] = []
    for candidate in candidates:
        try:
            key = candidate.resolve()
        except OSError:  # pragma: no cover
            key = candidate
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _load_workspace_dotenv() -> None:
    """加载第一个存在的 ``.env``，**不覆盖**已存在的环境变量。

    使用 ``python-dotenv``（项目依赖）；若运行环境缺失该库，退化到一个
    只支持 ``KEY=VALUE`` / ``export KEY=VALUE`` / 引号的基础解析器。
    """
    env_path: Optional[Path] = None
    for candidate in _workspace_env_candidates():
        if candidate.is_file():
            env_path = candidate
            break
    if env_path is None:
        return

    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - 依赖已在 pyproject 声明
        load_dotenv = None

    if load_dotenv is not None:
        load_dotenv(dotenv_path=str(env_path), override=False)
        return

    # 极简回退：只做最保守的 KEY=VALUE 解析，且不覆盖已有变量。
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:  # pragma: no cover
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ[key] = value


def resolve_secrets(cfg: BotConfig) -> "Secrets":
    """从环境变量解析密钥（可选先加载工作区 ``.env``）。

    * 优先加载工作区 ``.env``（当前目录 / 项目根），不覆盖已存在的环境变量；
    * 按 ``cfg.account`` 里的**变量名**读取；OKX 必须有 ``password_env``；
    * 缺失时抛 :class:`ConfigError`，消息里**只出现字段路径与变量名**；
    * 返回的 :class:`exexec.exchanges.base.Secrets` 其 ``repr``/``str``
      由 base.py 保证掩码。
    """
    # 延迟导入：config 与 exchanges 之间只保留 TYPE_CHECKING 依赖。
    from .exchanges.base import Secrets

    _load_workspace_dotenv()

    account = cfg.account
    exchange_name = (
        cfg.exchange.name.strip().lower()
        if isinstance(cfg.exchange.name, str)
        else ""
    )

    problems: List[str] = []

    def _read(env_name: Any, field_path: str) -> Optional[str]:
        if not isinstance(env_name, str) or not env_name.strip():
            problems.append(f"{field_path}: 未配置环境变量名")
            return None
        name = env_name.strip()
        value = os.environ.get(name, "")
        if not value.strip():
            problems.append(f"{field_path}: 环境变量 {name} 未设置或为空")
            return None
        return value

    api_key = _read(account.api_key_env, "account.api_key_env")
    secret = _read(account.secret_env, "account.secret_env")

    password: Optional[str] = None
    if exchange_name == "okx":
        password = _read(account.password_env, "account.password_env")
    elif account.password_env:
        # Binance 不需要 passphrase；配置了变量名就读（为空则不视为错误）。
        raw = os.environ.get(account.password_env.strip(), "")
        password = raw or None

    if problems:
        # 只报变量名与字段路径，绝不拼接任何环境变量的值。
        raise ConfigError(
            "密钥环境变量缺失:\n" + "\n".join(f"  - {item}" for item in problems),
            key="account",
        )

    return Secrets(
        api_key=api_key or "",
        secret=secret or "",
        password=password,
        sandbox=bool(cfg.exchange.sandbox),
    )


def config_hash(cfg: BotConfig) -> str:
    """返回稳定配置指纹（用于状态库对齐）。

    对 :meth:`BotConfig.to_safe_dict` 做规范化 JSON（``sort_keys=True``、
    固定分隔符）后取 sha256 十六进制。**不含密钥**（账户段只有变量名），
    Decimal 已规范化为字符串，因此同一配置多次/跨进程/跨机器结果相同。
    """
    payload = cfg.to_safe_dict()
    blob = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
