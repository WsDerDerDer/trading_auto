# -*- coding: utf-8 -*-
"""Core enums and data structures for v3.1 quantitative dynamic regime routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Tuple


class RegimeState(str, Enum):
    """Market regime states supported by 2-State and 3-State routers."""

    NORMAL = "NORMAL"
    TREND_BULL = "TREND_BULL"
    RANGE_CHOP = "RANGE_CHOP"
    BEAR_CRASH = "BEAR_CRASH"


class StrategyLifecycle(str, Enum):
    """Strict non-intrusive strategy lifecycle states (Gate G5)."""

    ACTIVE = "ACTIVE"
    DRAINING = "DRAINING"
    OFF = "OFF"


class WeightMode(str, Enum):
    """Capital allocation weighting modes across active strategies."""

    ACTIVE_EQUAL = "ACTIVE_EQUAL"
    CAUSAL_INV_VOL = "CAUSAL_INV_VOL"


class FundingProfile(str, Enum):
    """Perpetual futures 8h UTC funding rate stress profiles."""

    STANDARD = "STANDARD"
    EXTREME_NEG_BEAR = "EXTREME_NEG_BEAR"


ALL_STRATEGY_IDS: Tuple[str, ...] = ("RBOT", "DMRR", "BBSS")

STRATEGY_ID_TO_NAME: Dict[str, str] = {
    "RBOT": "Regime_Breakout_OI_Trend",
    "DMRR": "Dual_Mode_Regime_Router",
    "BBSS": "Bear_BounceShort_30m",
}

# Core v3.1-v2 RBOT_ALWAYS_ON mapping:
# - 2-State: NORMAL -> (RBOT, DMRR) 50/50, BEAR_CRASH -> (RBOT, BBSS) 50/50
#   (1h bidirectional RBOT stays always-on; 30m short-horizon channel switches mutually
#    exclusively between DMRR and BBSS; active weights always sum to 100%).
# - 3-State control: TREND_BULL -> (RBOT, DMRR), RANGE_CHOP -> (DMRR,), BEAR_CRASH -> (RBOT, BBSS).
REGIME_ACTIVE_STRATEGIES: Dict[RegimeState, Tuple[str, ...]] = {
    RegimeState.NORMAL: ("RBOT",),
    RegimeState.TREND_BULL: ("RBOT", "DMRR"),
    RegimeState.RANGE_CHOP: ("RBOT",),
    RegimeState.BEAR_CRASH: ("RBOT", "BBSS"),
}

REGIME_ACTIVE_STRATEGIES_RBOT_ALWAYS_ON: Dict[RegimeState, Tuple[str, ...]] = {
    RegimeState.NORMAL: ("RBOT",),
    RegimeState.TREND_BULL: ("RBOT", "DMRR"),
    RegimeState.RANGE_CHOP: ("RBOT",),
    RegimeState.BEAR_CRASH: ("RBOT", "BBSS"),
}

# Explicit target capital weights per regime (OPT_Base):
# NORMAL strictly caps RBOT at 50% with 50% cash buffer (never scaling single-active RBOT to 100%).
REGIME_TARGET_WEIGHTS: Dict[RegimeState, Dict[str, float]] = {
    RegimeState.NORMAL: {"RBOT": 0.50, "DMRR": 0.00, "BBSS": 0.00},
    RegimeState.TREND_BULL: {"RBOT": 0.50, "DMRR": 0.50, "BBSS": 0.00},
    RegimeState.RANGE_CHOP: {"RBOT": 0.50, "DMRR": 0.00, "BBSS": 0.00},
    RegimeState.BEAR_CRASH: {"RBOT": 0.50, "DMRR": 0.00, "BBSS": 0.50},
}


@dataclass(frozen=True)
class AllocationDecision:
    """Immutable causal routing & capital allocation decision at a given UTC timestamp."""

    as_of_ts: int
    regime: RegimeState
    active_strategies: Tuple[str, ...]
    weights: Dict[str, float]
    lifecycles: Dict[str, StrategyLifecycle] = field(default_factory=dict)
    regime_probs: Dict[str, float] = field(default_factory=dict)
    circuit_breaker_active: bool = False
    reason: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)


__all__ = [
    "ALL_STRATEGY_IDS",
    "STRATEGY_ID_TO_NAME",
    "REGIME_ACTIVE_STRATEGIES",
    "REGIME_ACTIVE_STRATEGIES_RBOT_ALWAYS_ON",
    "REGIME_TARGET_WEIGHTS",
    "RegimeState",
    "StrategyLifecycle",
    "WeightMode",
    "FundingProfile",
    "AllocationDecision",
]
