# -*- coding: utf-8 -*-
"""Pluggable Strategy Registry breaking the 3-strategy (RBOT/DMRR/BBSS) lock-in (v4.0).

Auto-registers the 3 built-in SOXL/perpetual strategies (RBOT, DMRR, BBSS) while
allowing arbitrary custom strategies to register their canonical ID, strategy name,
timeframe, clientOrderId tag, ATR floor parameters, and trailing stop multiplier.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple, Type


def _clean_tag(raw: str, max_len: int = 8) -> str:
    cleaned = re.sub(r"[^a-z0-9]", "", str(raw or "").strip().lower())
    return cleaned[:max_len] or "strat"


@dataclass(frozen=True)
class StrategySpec:
    """Declarative specification for a pluggable trading strategy."""

    canonical_id: str
    strategy_name: str
    timeframe: str = "1h"
    client_id_tag: str = ""
    atr_floor_timeframe: Optional[str] = None
    atr_floor_ratio: Optional[float] = None
    trailing_atr_mult: float = 1.5
    strategy_class: Optional[Type[Any]] = None
    aliases: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        cid = str(self.canonical_id or "").strip().upper()
        if not cid:
            raise ValueError("StrategySpec.canonical_id must be non-empty")
        object.__setattr__(self, "canonical_id", cid)
        if not self.strategy_name:
            object.__setattr__(self, "strategy_name", cid)
        if not self.client_id_tag:
            object.__setattr__(self, "client_id_tag", _clean_tag(cid, max_len=8))
        else:
            object.__setattr__(self, "client_id_tag", _clean_tag(self.client_id_tag, max_len=8))
        if self.aliases:
            object.__setattr__(
                self,
                "aliases",
                tuple(str(a).strip().upper() for a in self.aliases if str(a).strip()),
            )


BUILTIN_STRATEGY_SPECS: Tuple[StrategySpec, ...] = (
    StrategySpec(
        canonical_id="RBOT",
        strategy_name="Regime_Breakout_OI_Trend",
        timeframe="1h",
        client_id_tag="rbot",
        atr_floor_timeframe=None,
        atr_floor_ratio=None,
        trailing_atr_mult=1.2,
        aliases=("REGIME_BREAKOUT_OI_TREND",),
    ),
    StrategySpec(
        canonical_id="DMRR",
        strategy_name="Dual_Mode_Regime_Router",
        timeframe="30m",
        client_id_tag="dmrr",
        atr_floor_timeframe="4h",
        atr_floor_ratio=0.35,
        trailing_atr_mult=1.5,
        aliases=("DUAL_MODE_REGIME_ROUTER",),
    ),
    StrategySpec(
        canonical_id="BBSS",
        strategy_name="Bear_BounceShort_30m",
        timeframe="30m",
        client_id_tag="bbss",
        atr_floor_timeframe="1h",
        atr_floor_ratio=0.65,
        trailing_atr_mult=2.6,
        aliases=("BEAR_BOUNCESHORT_30M",),
    ),
)


class StrategyRegistry:
    """Registry mapping canonical IDs, display names, aliases, and clientOrderId tags."""

    def __init__(self, specs: Optional[Iterable[StrategySpec]] = None) -> None:
        self._by_id: Dict[str, StrategySpec] = {}
        self._by_alias: Dict[str, str] = {}
        self._by_tag: Dict[str, str] = {}
        if specs is not None:
            for spec in specs:
                self.register(spec)

    @classmethod
    def default(cls) -> "StrategyRegistry":
        return cls(BUILTIN_STRATEGY_SPECS)

    def register(self, spec: StrategySpec, *, overwrite: bool = True) -> StrategySpec:
        cid = spec.canonical_id.upper()
        if not overwrite and cid in self._by_id:
            raise ValueError(f"Strategy '{cid}' is already registered")
        self._by_id[cid] = spec
        self._by_alias[cid] = cid
        self._by_alias[spec.strategy_name.strip().upper()] = cid
        for alias in spec.aliases:
            self._by_alias[alias.strip().upper()] = cid
        if spec.client_id_tag:
            self._by_tag[spec.client_id_tag.lower()] = cid
        return spec

    def get(self, raw_id: Optional[str]) -> Optional[StrategySpec]:
        if not raw_id:
            return None
        cid = self.resolve_canonical_id(raw_id)
        return self._by_id.get(cid)

    def get_by_tag(self, tag: Optional[str]) -> Optional[StrategySpec]:
        if not tag:
            return None
        t = str(tag).strip().lower()
        cid = self._by_tag.get(t)
        if cid is not None:
            return self._by_id.get(cid)
        return None

    def resolve_canonical_id(self, raw_id: Optional[str]) -> str:
        """Resolve raw strategy id/name/alias to canonical ID.

        Order:
          1. Exact match against registered canonical_id / strategy_name / aliases.
          2. Exact match against registered client_id_tag.
          3. Legacy substring fallback for built-in v3.x names (e.g. 'v32_rbot_soxl').
          4. Preserve unknown/custom strategy IDs in uppercase (never fold or raise).
        """
        s = str(raw_id or "").strip()
        if not s:
            return ""
        su = s.upper()
        if su in self._by_id:
            return su
        if su in self._by_alias:
            return self._by_alias[su]
        sl = s.lower()
        if sl in self._by_tag:
            return self._by_tag[sl]

        # Legacy compatibility for config ids like 'v32_rbot_soxl', 'v32_bbss_btc', 'soxl_dmrr'
        for token in ("RBOT", "DMRR", "BBSS"):
            if token in self._by_id and (
                re.search(rf"(^|[_\-:]){token.lower()}($|[_\-:])", sl)
                or token.lower() in sl
            ):
                # Avoid false match if a registered custom strategy contains the substring
                return token
        return su

    def resolve_from_tag(self, tag: Optional[str]) -> Optional[str]:
        """Resolve a clientOrderId strategy tag back to a canonical strategy ID."""
        if not tag:
            return None
        t = str(tag).strip().lower()
        if not t:
            return None
        if t in self._by_tag:
            return self._by_tag[t]
        tu = t.upper()
        if tu in self._by_id:
            return tu
        return tu

    def client_tag_for(self, raw_id: Optional[str]) -> str:
        """Return deterministic lowercase tag for clientOrderId embedding."""
        cid = self.resolve_canonical_id(raw_id)
        if not cid:
            return "strat"
        spec = self._by_id.get(cid)
        if spec is not None and spec.client_id_tag:
            return spec.client_id_tag
        return _clean_tag(cid, max_len=8)

    def name_for(self, raw_id: Optional[str]) -> str:
        cid = self.resolve_canonical_id(raw_id)
        spec = self._by_id.get(cid)
        return spec.strategy_name if spec is not None else cid

    def all_specs(self) -> Tuple[StrategySpec, ...]:
        return tuple(self._by_id.values())

    def all_canonical_ids(self) -> Tuple[str, ...]:
        return tuple(self._by_id.keys())

    def __contains__(self, raw_id: object) -> bool:
        if not isinstance(raw_id, str):
            return False
        return self.resolve_canonical_id(raw_id) in self._by_id


BTC_BUILTIN_STRATEGY_SPECS: Tuple[StrategySpec, ...] = (
    StrategySpec(
        canonical_id="BTC_TREND_A",
        strategy_name="BTC_Asym_Macro_Breakout",
        timeframe="1d",
        client_id_tag="btctrend",
        atr_floor_timeframe=None,
        atr_floor_ratio=None,
        trailing_atr_mult=2.6,
        aliases=("TREND_A_ASYM_BREAKOUT", "BTC_ASYM_MACRO_BREAKOUT"),
    ),
    StrategySpec(
        canonical_id="BTC_CRISIS_C",
        strategy_name="BTC_Crisis_VolExpansion_Short",
        timeframe="4h",
        client_id_tag="btccris",
        atr_floor_timeframe=None,
        atr_floor_ratio=None,
        trailing_atr_mult=2.6,
        aliases=("C_CRISIS_VOL_SHORT", "BTC_CRISIS_VOLEXPANSION_SHORT"),
    ),
    StrategySpec(
        canonical_id="BTC_FLOW_D",
        strategy_name="Perp_Flow_Carry_Adaptive",
        timeframe="4h",
        client_id_tag="btcflow",
        atr_floor_timeframe=None,
        atr_floor_ratio=None,
        trailing_atr_mult=3.5,
        aliases=("D_PERP_FLOW_CARRY", "PERP_FLOW_CARRY_ADAPTIVE"),
    ),
)


def register_btc_builtin_specs(
    registry: Optional[StrategyRegistry] = None,
) -> StrategyRegistry:
    """Register the 3 orthogonal BTC perpetual champion strategies into ``registry``."""
    reg = registry if registry is not None else DEFAULT_STRATEGY_REGISTRY
    for spec in BTC_BUILTIN_STRATEGY_SPECS:
        reg.register(spec, overwrite=True)
    return reg


SOXL_V43_STRATEGY_SPECS: Tuple[StrategySpec, ...] = (
    StrategySpec(
        canonical_id="BMOM_B2",
        strategy_name="BMOM_B2_Session_ORB_1h",
        timeframe="1h",
        client_id_tag="bmomb2",
        atr_floor_timeframe=None,
        atr_floor_ratio=None,
        trailing_atr_mult=1.3,
        aliases=("BMOM_B2_FAST", "BMOM_B2_SESSION_ORB_1H", "BULL_SESSION_ORB_1H"),
    ),
    StrategySpec(
        canonical_id="BBSS_C1",
        strategy_name="BBSS_C1_4hEMA50_Gate",
        timeframe="30m",
        client_id_tag="bbssc1",
        atr_floor_timeframe="1h",
        atr_floor_ratio=0.65,
        trailing_atr_mult=2.6,
        aliases=("BBSS_C1_4HEMA50_GATE", "BEAR_BOUNCESHORT_30M_C1"),
    ),
)


def register_soxl_v43_specs(
    registry: Optional[StrategyRegistry] = None,
) -> StrategyRegistry:
    """Register the v4.3 SOXL Dir_V1 champion strategies (BMOM_B2, BBSS_C1) into ``registry``."""
    reg = registry if registry is not None else DEFAULT_STRATEGY_REGISTRY
    for spec in SOXL_V43_STRATEGY_SPECS:
        reg.register(spec, overwrite=True)
    return reg


ETH_BUILTIN_STRATEGY_SPECS: Tuple[StrategySpec, ...] = (
    StrategySpec(
        canonical_id="ETH_A1_KELT_ASYM",
        strategy_name="ETH_4h_Asym_Keltner_EthBtcTilt_TailCap",
        timeframe="4h",
        client_id_tag="etha1",
        atr_floor_timeframe=None,
        atr_floor_ratio=None,
        trailing_atr_mult=0.0,
        aliases=("ETH_4H_ASYM_KELTNER_ETHBTCTILT_TAILCAP",),
    ),
    StrategySpec(
        canonical_id="ETH_TRACK_C_CRASH_SHORT",
        strategy_name="ETH_Crash_Cascade_Short",
        timeframe="4h",
        client_id_tag="ethc",
        atr_floor_timeframe=None,
        atr_floor_ratio=None,
        trailing_atr_mult=2.8,
        aliases=("ETH_CRASH_CASCADE_SHORT",),
    ),
    StrategySpec(
        canonical_id="TRACK_D_ETH_OFI_FUND",
        strategy_name="ETH_Orderflow_Funding_Crowding",
        timeframe="4h",
        client_id_tag="ethd",
        atr_floor_timeframe=None,
        atr_floor_ratio=None,
        trailing_atr_mult=4.2,
        aliases=("ETH_ORDERFLOW_FUNDING_CROWDING",),
    ),
)


def register_eth_builtin_specs(
    registry: Optional[StrategyRegistry] = None,
) -> StrategyRegistry:
    """Register the 3 orthogonal ETH perpetual champion strategies (v4.5 / ETH_2.5X) into ``registry``."""
    reg = registry if registry is not None else DEFAULT_STRATEGY_REGISTRY
    for spec in ETH_BUILTIN_STRATEGY_SPECS:
        reg.register(spec, overwrite=True)
    return reg


DEFAULT_STRATEGY_REGISTRY: StrategyRegistry = StrategyRegistry.default()
register_btc_builtin_specs(DEFAULT_STRATEGY_REGISTRY)
register_soxl_v43_specs(DEFAULT_STRATEGY_REGISTRY)
register_eth_builtin_specs(DEFAULT_STRATEGY_REGISTRY)


def resolve_canonical_strategy_id(
    raw_id: Optional[str],
    registry: Optional[StrategyRegistry] = None,
) -> str:
    reg = registry if registry is not None else DEFAULT_STRATEGY_REGISTRY
    return reg.resolve_canonical_id(raw_id)


__all__ = [
    "StrategySpec",
    "StrategyRegistry",
    "BUILTIN_STRATEGY_SPECS",
    "BTC_BUILTIN_STRATEGY_SPECS",
    "SOXL_V43_STRATEGY_SPECS",
    "ETH_BUILTIN_STRATEGY_SPECS",
    "DEFAULT_STRATEGY_REGISTRY",
    "register_btc_builtin_specs",
    "register_soxl_v43_specs",
    "register_eth_builtin_specs",
    "resolve_canonical_strategy_id",
]
