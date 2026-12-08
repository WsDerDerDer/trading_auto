# -*- coding: utf-8 -*-
"""exbacktest —— 严谨精确的数字货币现货/永续合约事件驱动回测框架。"""

from .adapter import BacktestExchangeAdapter
from .broker import SimulatedBroker
from .data import (
    align_bars_by_ts,
    align_bars_cross_exchange,
    bars_from_csv,
    bars_from_exdata,
    bars_from_json,
    bars_to_json,
    fetch_backtest_dataset,
    funding_from_exdata,
    instrument_from_exdata,
)
from .engine import (
    AccountBacktestSpec,
    BacktestContext,
    BacktestEngine,
    BacktestStrategy,
    MultiAccountBacktestEngine,
    MultiAccountBacktestResult,
)
from .metrics import BacktestMetrics, BacktestResult, compute_metrics, infer_periods_per_year
from .models import (
    BacktestConfig,
    Bar,
    EquityPoint,
    FeeSchedule,
    FillConfig,
    FundingEvent,
    InstrumentConfig,
    IntraBarPath,
    LimitFillMode,
    LiquidationEvent,
    MarketFillTiming,
    RoundTrip,
    StrategyAttribution,
)

__all__ = [
    # models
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
    # data
    "bars_from_exdata",
    "funding_from_exdata",
    "instrument_from_exdata",
    "align_bars_by_ts",
    "align_bars_cross_exchange",
    "bars_from_csv",
    "bars_from_json",
    "bars_to_json",
    "fetch_backtest_dataset",
    # broker & adapter
    "SimulatedBroker",
    "BacktestExchangeAdapter",
    # engine & metrics
    "BacktestContext",
    "BacktestStrategy",
    "BacktestEngine",
    "AccountBacktestSpec",
    "MultiAccountBacktestEngine",
    "MultiAccountBacktestResult",
    "BacktestMetrics",
    "BacktestResult",
    "compute_metrics",
    "infer_periods_per_year",
]
