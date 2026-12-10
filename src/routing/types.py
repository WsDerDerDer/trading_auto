# -*- coding: utf-8 -*-
"""Core enums and data structures for v3.1/v4.0 quantitative dynamic regime routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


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


def _parse_regime_key(key: Any) -> RegimeState:
    if isinstance(key, RegimeState):
        return key
    return RegimeState(str(key).strip().upper())


@dataclass(frozen=True)
class RoutingPolicy:
    """Declarative regime -> active strategies & target weights policy (v4.0).

    Replaces hardcoded 3-strategy (RBOT/DMRR/BBSS) tables so any custom strategy
    portfolio can be routed cleanly through HMM/M1 routers and LiveRegimeRouterBridge.
    """

    strategy_ids: Tuple[str, ...]
    regime_active_strategies: Mapping[RegimeState, Tuple[str, ...]]
    regime_target_weights: Mapping[RegimeState, Mapping[str, float]]

    def __post_init__(self) -> None:
        sids = tuple(dict.fromkeys(str(s).strip().upper() for s in self.strategy_ids if str(s).strip()))
        if not sids:
            raise ValueError("RoutingPolicy.strategy_ids must be non-empty")
        object.__setattr__(self, "strategy_ids", sids)

        norm_active: Dict[RegimeState, Tuple[str, ...]] = {}
        for reg, acts in (self.regime_active_strategies or {}).items():
            r = _parse_regime_key(reg)
            norm_active[r] = tuple(dict.fromkeys(str(s).strip().upper() for s in acts if str(s).strip()))
        object.__setattr__(self, "regime_active_strategies", norm_active)

        norm_weights: Dict[RegimeState, Dict[str, float]] = {}
        for reg, wmap in (self.regime_target_weights or {}).items():
            r = _parse_regime_key(reg)
            row = {sid: 0.0 for sid in sids}
            for sid, w in (wmap or {}).items():
                su = str(sid).strip().upper()
                row[su] = float(w)
            norm_weights[r] = row
        object.__setattr__(self, "regime_target_weights", norm_weights)

    def active_for(self, regime: RegimeState) -> Tuple[str, ...]:
        if regime in self.regime_active_strategies:
            return self.regime_active_strategies[regime]
        if regime in self.regime_target_weights:
            return tuple(sid for sid, w in self.regime_target_weights[regime].items() if float(w) > 0.0)
        return self.regime_active_strategies.get(RegimeState.NORMAL, ())

    def weights_for(self, regime: RegimeState) -> Dict[str, float]:
        if regime in self.regime_target_weights:
            base = {sid: 0.0 for sid in self.strategy_ids}
            base.update({k: float(v) for k, v in self.regime_target_weights[regime].items()})
            return base
        active = self.active_for(regime)
        if not active:
            return {sid: 0.0 for sid in self.strategy_ids}
        eq = round(1.0 / len(active), 6)
        return {sid: (eq if sid in active else 0.0) for sid in self.strategy_ids}

    @classmethod
    def default_soxl_routing_policy(cls) -> "RoutingPolicy":
        return cls(
            strategy_ids=ALL_STRATEGY_IDS,
            regime_active_strategies=REGIME_ACTIVE_STRATEGIES,
            regime_target_weights=REGIME_TARGET_WEIGHTS,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RoutingPolicy":
        raw_weights = data.get("regime_target_weights") or data.get("weights") or {}
        raw_active = data.get("regime_active_strategies") or data.get("active") or {}
        raw_sids = list(data.get("strategy_ids") or [])

        parsed_weights: Dict[RegimeState, Dict[str, float]] = {}
        for k, v in raw_weights.items():
            if not isinstance(v, Mapping):
                continue
            reg = _parse_regime_key(k)
            row = {str(sid).strip().upper(): float(w) for sid, w in v.items()}
            parsed_weights[reg] = row
            for sid in row:
                if sid not in raw_sids:
                    raw_sids.append(sid)

        parsed_active: Dict[RegimeState, Tuple[str, ...]] = {}
        for k, v in raw_active.items():
            reg = _parse_regime_key(k)
            if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                acts = tuple(str(sid).strip().upper() for sid in v if str(sid).strip())
            else:
                acts = ()
            parsed_active[reg] = acts
            for sid in acts:
                if sid not in raw_sids:
                    raw_sids.append(sid)

        for reg, row in parsed_weights.items():
            if reg not in parsed_active:
                parsed_active[reg] = tuple(sid for sid, w in row.items() if float(w) > 0.0)

        if not raw_sids:
            return cls.default_soxl_routing_policy()

        return cls(
            strategy_ids=tuple(raw_sids),
            regime_active_strategies=parsed_active,
            regime_target_weights=parsed_weights,
        )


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
    "RoutingPolicy",
    "AllocationDecision",
]
