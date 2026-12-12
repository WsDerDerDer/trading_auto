# -*- coding: utf-8 -*-
"""v3.1 Unified Margin Pool, Non-Intrusive Portfolio Execution & Decision Engine Package."""

from .decision_engine import (
    AccountState,
    CallableDecisionEngine,
    MarketSnapshot,
    OrderIntent,
    OrderIntentType,
    StrategyDecisionEngine,
    TakeProfitSpec,
    normalize_strategy_signal,
)
from .margin_ledger import (
    LiquidationRecord,
    RoundTripRecord,
    UnifiedMarginLedger,
    VirtualFill,
    VirtualPosition,
)

__all__ = [
    "VirtualPosition",
    "VirtualFill",
    "RoundTripRecord",
    "LiquidationRecord",
    "UnifiedMarginLedger",
    "OrderIntentType",
    "TakeProfitSpec",
    "MarketSnapshot",
    "AccountState",
    "OrderIntent",
    "StrategyDecisionEngine",
    "CallableDecisionEngine",
    "normalize_strategy_signal",
]
