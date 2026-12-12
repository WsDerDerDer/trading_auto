# -*- coding: utf-8 -*-
"""回测模块数据模型与配置。

全模块强制使用 :class:`decimal.Decimal` 表示价格、数量、金额与费率（禁止 float
直接参与账务计算），与 :mod:`exexec.models` 保持一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional

from exexec.exchanges.common import is_inverse_contract_symbol, split_symbol
from exexec.models import (
    ZERO,
    Fill,
    MarginMode,
    MarketPrecision,
    Side,
    str_mixin,
    to_decimal,
)

__all__ = [
    "IntraBarPath",
    "LimitFillMode",
    "MarketFillTiming",
    "Bar",
    "FundingEvent",
    "FeeSchedule",
    "FillConfig",
    "InstrumentConfig",
    "BacktestConfig",
    "EquityPoint",
    "RoundTrip",
    "LiquidationEvent",
    "StrategyAttribution",
]


@str_mixin
class IntraBarPath(str, Enum):
    """K 线内部价格路径假设（用于多挂单/止盈止损同 bar 触发顺序判定）。"""

    HEURISTIC = "heuristic"      # 阳线 O->L->H->C，阴线 O->H->L->C
    PESSIMISTIC = "pessimistic"  # 最坏顺序（对多头挂单/止损最不利）
    OHLC = "ohlc"                # 固定 O->H->L->C
    OLHC = "olhc"                # 固定 O->L->H->C


@str_mixin
class LimitFillMode(str, Enum):
    """限价单撮合触发条件。"""

    TOUCH = "touch"                # 触价即成：BUY 当 low <= price，SELL 当 high >= price
    STRICT_CROSS = "strict_cross"  # 穿价才成：BUY 当 low < price，SELL 当 high > price（排除排队尾部）


@str_mixin
class MarketFillTiming(str, Enum):
    """市价单 / 立即成交单的执行时点。"""

    CURRENT_CLOSE = "current_close"  # 在当前已收盘 bar 的 close 成交
    NEXT_OPEN = "next_open"          # 排队到下一根 bar 的 open 成交（最严格防前视）


@dataclass(frozen=True)
class Bar:
    """标准化 OHLCV K 线。"""

    ts: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    closed: bool = True
    symbol: str = ""
    timeframe: str = ""
    quote_volume: Optional[Decimal] = None
    taker_buy_volume: Optional[Decimal] = None
    taker_buy_quote_volume: Optional[Decimal] = None

    def __post_init__(self) -> None:
        if isinstance(self.ts, bool) or not isinstance(self.ts, int) or self.ts < 0:
            raise ValueError(f"Bar.ts 必须是非负整数毫秒时间戳，当前: {self.ts!r}")
        o = to_decimal(self.open)
        h = to_decimal(self.high)
        l = to_decimal(self.low)
        c = to_decimal(self.close)
        v = to_decimal(self.volume)
        if o is None or h is None or l is None or c is None or v is None:
            raise ValueError("Bar 的 open/high/low/close/volume 不能为空")
        if o <= ZERO or h <= ZERO or l <= ZERO or c <= ZERO:
            raise ValueError(f"Bar 价格必须 > 0: O={o}, H={h}, L={l}, C={c}")
        if h < max(o, c) or l > min(o, c) or h < l:
            raise ValueError(f"Bar OHLC 不自洽: O={o}, H={h}, L={l}, C={c}")
        if v < ZERO:
            raise ValueError(f"Bar.volume 不能为负: {v}")
        object.__setattr__(self, "open", o)
        object.__setattr__(self, "high", h)
        object.__setattr__(self, "low", l)
        object.__setattr__(self, "close", c)
        object.__setattr__(self, "volume", v)
        if self.quote_volume is not None:
            qv = to_decimal(self.quote_volume)
            if qv is not None and qv < ZERO:
                raise ValueError(f"Bar.quote_volume 不能为负: {qv}")
            object.__setattr__(self, "quote_volume", qv)
        if self.taker_buy_volume is not None:
            tbv = to_decimal(self.taker_buy_volume)
            if tbv is not None and tbv < ZERO:
                raise ValueError(f"Bar.taker_buy_volume 不能为负: {tbv}")
            object.__setattr__(self, "taker_buy_volume", tbv)
        if self.taker_buy_quote_volume is not None:
            tbqv = to_decimal(self.taker_buy_quote_volume)
            if tbqv is not None and tbqv < ZERO:
                raise ValueError(f"Bar.taker_buy_quote_volume 不能为负: {tbqv}")
            object.__setattr__(self, "taker_buy_quote_volume", tbqv)


@dataclass(frozen=True)
class FundingEvent:
    """历史资金费率结算事件。"""

    ts: int
    symbol: str
    rate: Decimal
    interval_hours: Decimal = Decimal("8")

    def __post_init__(self) -> None:
        if isinstance(self.ts, bool) or not isinstance(self.ts, int) or self.ts < 0:
            raise ValueError(f"FundingEvent.ts 非法: {self.ts!r}")
        r = to_decimal(self.rate)
        ih = to_decimal(self.interval_hours)
        if r is None or ih is None or ih <= ZERO:
            raise ValueError(f"FundingEvent 参数非法: rate={self.rate}, interval={self.interval_hours}")
        object.__setattr__(self, "rate", r)
        object.__setattr__(self, "interval_hours", ih)


@dataclass(frozen=True)
class FeeSchedule:
    """手续费率配置（小数口径，如 0.0002 = 2bp = 0.02%）。"""

    maker_rate: Decimal = Decimal("0.0002")
    taker_rate: Decimal = Decimal("0.0005")

    def __post_init__(self) -> None:
        m = to_decimal(self.maker_rate)
        t = to_decimal(self.taker_rate)
        if m is None or t is None:
            raise ValueError("maker_rate / taker_rate 不能为空")
        if t < ZERO:
            raise ValueError(f"taker_rate 不能为负: {t}")
        object.__setattr__(self, "maker_rate", m)
        object.__setattr__(self, "taker_rate", t)


@dataclass(frozen=True)
class FillConfig:
    """撮合与滑点仿真参数。"""

    intra_bar_path: IntraBarPath = IntraBarPath.HEURISTIC
    limit_fill_mode: LimitFillMode = LimitFillMode.TOUCH
    market_fill_timing: MarketFillTiming = MarketFillTiming.CURRENT_CLOSE
    spread_bp: Decimal = Decimal("0")
    taker_slippage_bp: Decimal = Decimal("0")
    volume_participation_cap: Optional[Decimal] = None
    allow_same_bar_limit_tp: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "intra_bar_path", IntraBarPath.from_value(self.intra_bar_path))
        object.__setattr__(self, "limit_fill_mode", LimitFillMode.from_value(self.limit_fill_mode))
        object.__setattr__(self, "market_fill_timing", MarketFillTiming.from_value(self.market_fill_timing))
        sp = to_decimal(self.spread_bp)
        sl = to_decimal(self.taker_slippage_bp)
        if sp is None or sp < ZERO:
            raise ValueError(f"spread_bp 不能为负: {self.spread_bp}")
        if sl is None or sl < ZERO:
            raise ValueError(f"taker_slippage_bp 不能为负: {self.taker_slippage_bp}")
        object.__setattr__(self, "spread_bp", sp)
        object.__setattr__(self, "taker_slippage_bp", sl)
        if self.volume_participation_cap is not None:
            cap = to_decimal(self.volume_participation_cap)
            if cap is None or cap <= ZERO or cap > Decimal("1"):
                raise ValueError(f"volume_participation_cap 必须在 (0, 1] 内: {cap}")
            object.__setattr__(self, "volume_participation_cap", cap)

    @classmethod
    def realistic(cls) -> "FillConfig":
        """推荐的真实撮合预设：下一根开盘成交 + 2bp 价差 + 3bp Taker 滑点。"""
        return cls(
            market_fill_timing=MarketFillTiming.NEXT_OPEN,
            spread_bp=Decimal("2"),
            taker_slippage_bp=Decimal("3"),
        )

    @classmethod
    def recommended(cls) -> "FillConfig":
        """``realistic()`` 的别名。"""
        return cls.realistic()


@dataclass
class InstrumentConfig:
    """回测标的规格配置。"""

    symbol: str
    exchange: str = "okx"
    market_type: str = "spot"
    precision: MarketPrecision = field(
        default_factory=lambda: MarketPrecision(
            amount_step=Decimal("0.0001"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.0001"),
        )
    )
    is_inverse: Optional[bool] = None
    leverage: Decimal = Decimal("1")
    max_leverage: Optional[Decimal] = None
    margin_mode: MarginMode = MarginMode.SPOT
    maintenance_margin_rate: Decimal = Decimal("0.005")
    tiers: Optional[List[Dict[str, Any]]] = None
    funding_interval_hours: Decimal = Decimal("8")
    base_currency: Optional[str] = None
    quote_currency: Optional[str] = None
    settle_currency: Optional[str] = None

    def __post_init__(self) -> None:
        self.exchange = str(self.exchange).strip().lower()
        self.market_type = str(self.market_type).strip().lower()
        if self.market_type not in ("spot", "futures"):
            raise ValueError(f"market_type 必须是 'spot' 或 'futures'，当前: {self.market_type!r}")
        self.margin_mode = MarginMode.from_value(self.margin_mode)
        self.leverage = to_decimal(self.leverage) or Decimal("1")
        if self.leverage < Decimal("1"):
            raise ValueError(f"leverage 必须 >= 1，当前: {self.leverage}")
        if self.max_leverage is not None:
            ml = to_decimal(self.max_leverage)
            if ml is None or ml < Decimal("1"):
                raise ValueError(f"max_leverage 必须 >= 1，当前: {self.max_leverage}")
            self.max_leverage = ml
        self.maintenance_margin_rate = to_decimal(self.maintenance_margin_rate) or Decimal("0.005")
        if self.maintenance_margin_rate <= ZERO or self.maintenance_margin_rate >= Decimal("1"):
            raise ValueError(f"maintenance_margin_rate 必须在 (0, 1) 内，当前: {self.maintenance_margin_rate}")
        self.funding_interval_hours = to_decimal(self.funding_interval_hours) or Decimal("8")
        if self.is_inverse is None:
            self.is_inverse = is_inverse_contract_symbol(self.symbol)
        base, quote = split_symbol(self.symbol)
        if not self.base_currency:
            self.base_currency = base or "BASE"
        if not self.quote_currency:
            self.quote_currency = quote or "USDT"
        if not self.settle_currency:
            if ":" in self.symbol:
                self.settle_currency = self.symbol.split(":", 1)[1].split("-", 1)[0].strip()
            else:
                self.settle_currency = self.base_currency if self.is_inverse else self.quote_currency

    @property
    def is_futures(self) -> bool:
        return self.market_type == "futures"

    def effective_max_leverage(self) -> Decimal:
        """返回该标的允许的最大杠杆（优先显式配置，其次档位首档，默认 125）。"""
        if self.max_leverage is not None:
            return self.max_leverage
        if self.tiers:
            candidates = [
                to_decimal(t.get("max_leverage"))
                for t in self.tiers
                if t.get("max_leverage") is not None
            ]
            valid = [c for c in candidates if c is not None and c >= Decimal("1")]
            if valid:
                return max(valid)
        return Decimal("125")

    def mmr_for_notional(self, notional: Decimal) -> Decimal:
        """按持仓名义额查询维持保证金率（优先使用交易所真实档位 tiers）。"""
        if not self.tiers:
            return self.maintenance_margin_rate
        abs_notional = abs(notional)
        sorted_tiers = sorted(
            self.tiers,
            key=lambda t: to_decimal(t.get("max_notional")) or Decimal("Infinity"),
        )
        for tier in sorted_tiers:
            max_n = to_decimal(tier.get("max_notional"))
            mmr = to_decimal(tier.get("maintenance_margin_rate"))
            if mmr is None:
                continue
            if max_n is None or abs_notional <= max_n:
                return mmr
        # 超出最高档时取最后一档 mmr
        last_mmr = to_decimal(sorted_tiers[-1].get("maintenance_margin_rate"))
        return last_mmr if last_mmr is not None else self.maintenance_margin_rate


@dataclass
class BacktestConfig:
    """回测引擎总配置。"""

    initial_cash: Decimal = Decimal("10000")
    quote_currency: str = "USDT"
    initial_balances: Optional[Dict[str, Decimal]] = None
    fee_schedule: FeeSchedule = field(default_factory=FeeSchedule)
    fill_config: FillConfig = field(default_factory=FillConfig)
    check_liquidation: bool = True
    record_equity_curve: bool = True
    periods_per_year: Optional[int] = None
    trading_days_per_year: Optional[int] = None
    borrow_rate_hourly: Decimal = ZERO
    hedge_mode: bool = False
    account_id: str = "default"

    def __post_init__(self) -> None:
        self.initial_cash = to_decimal(self.initial_cash) or ZERO
        if self.initial_cash < ZERO:
            raise ValueError(f"initial_cash 不能为负: {self.initial_cash}")
        if self.initial_balances is not None:
            self.initial_balances = {
                str(k): (to_decimal(v) or ZERO)
                for k, v in self.initial_balances.items()
            }
        self.borrow_rate_hourly = to_decimal(self.borrow_rate_hourly) or ZERO
        if self.borrow_rate_hourly < ZERO:
            raise ValueError(f"borrow_rate_hourly 不能为负: {self.borrow_rate_hourly}")
        if self.periods_per_year is not None and self.periods_per_year <= 0:
            raise ValueError(f"periods_per_year 必须为正整数: {self.periods_per_year}")
        if self.trading_days_per_year is not None and self.trading_days_per_year <= 0:
            raise ValueError(f"trading_days_per_year 必须为正整数: {self.trading_days_per_year}")


@dataclass(frozen=True)
class EquityPoint:
    """单根 bar 收盘时的账户净值快照。"""

    ts: int
    equity: Decimal
    cash: Decimal
    unrealized_pnl: Decimal
    realized_pnl: Decimal
    fees_paid: Decimal
    funding_paid: Decimal
    drawdown_pct: Decimal


@dataclass(frozen=True)
class RoundTrip:
    """一笔完整开平仓（FIFO 匹配）的统计记录。"""

    symbol: str
    side: Side
    entry_ts: int
    exit_ts: int
    entry_price: Decimal
    exit_price: Decimal
    qty: Decimal
    gross_pnl: Decimal
    fees: Decimal
    net_pnl: Decimal
    strategy_id: Optional[str] = None
    account_id: Optional[str] = None
    position_side: Optional[str] = None


@dataclass(frozen=True)
class LiquidationEvent:
    """强平事件记录。"""

    ts: int
    symbol: str
    side: str
    contracts: Decimal
    liquidation_price: Decimal
    equity_before: Decimal
    maintenance_margin: Decimal
    loss: Decimal
    bankruptcy_deficit: Decimal = ZERO
    position_side: Optional[str] = None
    strategy_id: Optional[str] = None
    account_id: Optional[str] = None


@dataclass(frozen=True)
class StrategyAttribution:
    """按策略虚拟账本汇总的绩效归因记录（P2-08）。"""

    strategy_id: str
    account_id: str
    total_fills: int
    total_round_trips: int
    realized_pnl: Decimal
    fees_paid: Decimal
    net_pnl: Decimal
    turnover_quote: Decimal
    win_rate: Optional[Decimal] = None
    profit_factor: Optional[Decimal] = None
