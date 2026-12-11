# -*- coding: utf-8 -*-
"""v3.2 Live Regime Router Bridge (M2_1d_2State_Eq + RBOT_ALWAYS_ON 50/50).

Encapsulates :class:`~routing.m2_causal_hmm.CausalExpandingHMMRouter` for live/shadow
execution with:
- Automatic historical daily bar seed loading (TwelveData packaged JSON & simple list JSON)
  and zero-lookahead exchange 1d bar stitching (strictly dropping unclosed UTC-today bars);
- Idempotent UTC 00:00 daily refresh strictly on closed daily bars;
- Atomic JSON snapshot persistence (``tempfile -> flush + fsync -> os.replace``);
- Manual routing overrides (``AUTO`` / ``FORCE_DRAINING`` / ``FORCE_OFF``);
- Strict Gate G5 lifecycle synchronization to :class:`PersistentVirtualLedger`
  (never force-closes positions or rewrites native TP/SL).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
import inspect
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from routing.btc_causal_router import BTCCausalRegimeRouter
from routing.eth_causal_router import ETHCausalRegimeRouter
from routing.m2_causal_hmm import CausalExpandingHMMRouter
from routing.soxl_directional_router import SOXLDirectionalRegimeRouter
from routing.strategy_registry import DEFAULT_STRATEGY_REGISTRY, StrategyRegistry
from routing.types import (
    ALL_STRATEGY_IDS,
    REGIME_ACTIVE_STRATEGIES_RBOT_ALWAYS_ON,
    REGIME_TARGET_WEIGHTS,
    RegimeState,
    RoutingPolicy,
    StrategyLifecycle,
)
from strategies.macro_regime_gate import DailyBar

from .asset_profile import AssetProfile, ColdStartPolicy
from .virtual_ledger import PersistentVirtualLedger

logger = logging.getLogger(__name__)

__all__ = [
    "ManualRoutingOverride",
    "RegimeSnapshot",
    "canonical_strategy_id",
    "load_daily_bars_from_seed_json",
    "stitch_closed_daily_bars",
    "LiveRegimeRouterBridge",
]


class ManualRoutingOverride(str, Enum):
    """Operator override for live regime routing."""

    AUTO = "AUTO"
    FORCE_DRAINING = "FORCE_DRAINING"
    FORCE_OFF = "FORCE_OFF"


_NAME_TO_CANON: Dict[str, str] = {
    "RBOT": "RBOT",
    "REGIME_BREAKOUT_OI_TREND": "RBOT",
    "DMRR": "DMRR",
    "DUAL_MODE_REGIME_ROUTER": "DMRR",
    "BBSS": "BBSS",
    "BEAR_BOUNCESHORT_30M": "BBSS",
}


def canonical_strategy_id(
    raw_id: str,
    *,
    registry: Optional[StrategyRegistry] = None,
) -> str:
    """Normalize strategy ID or strategy class name via StrategyRegistry (preserving custom IDs)."""
    reg = registry if registry is not None else DEFAULT_STRATEGY_REGISTRY
    return reg.resolve_canonical_id(raw_id)


def _utc_today(now_ms: int) -> date:
    return datetime.fromtimestamp(int(now_ms) / 1000.0, tz=timezone.utc).date()


def _parse_bar_date(raw: Any) -> Optional[date]:
    """Parse a date, datetime, UTC timestamp (sec/ms), or ISO/TwelveData string into ``date``."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        if raw.tzinfo is not None:
            return raw.astimezone(timezone.utc).date()
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, (int, float)):
        if not math.isfinite(float(raw)):
            return None
        val = float(raw)
        sec = val / 1000.0 if abs(val) >= 1e11 else val
        try:
            return datetime.fromtimestamp(sec, tz=timezone.utc).date()
        except (OverflowError, OSError, ValueError):
            return None
    s = str(raw).strip()
    if not s:
        return None
    # Numeric timestamp passed as string
    try:
        num = float(s)
        if math.isfinite(num):
            sec = num / 1000.0 if abs(num) >= 1e11 else num
            return datetime.fromtimestamp(sec, tz=timezone.utc).date()
    except (ValueError, OverflowError, OSError):
        pass
    # YYYY-MM-DD or YYYY-MM-DD HH:MM:SS or ISO-8601
    if len(s) >= 10:
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            pass
    try:
        iso = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(timezone.utc).date() if dt.tzinfo is not None else dt.date()
    except ValueError:
        return None


def _coerce_to_daily_bar(item: Any) -> Optional[DailyBar]:
    """Coerce a DailyBar, Bar, ccxt OHLCV row, or dict into a validated ``DailyBar``."""
    if isinstance(item, DailyBar):
        if (
            math.isfinite(item.open)
            and math.isfinite(item.high)
            and math.isfinite(item.low)
            and math.isfinite(item.close)
            and item.close > 0.0
        ):
            return item
        return None

    b_date: Optional[date] = None
    o_raw = h_raw = l_raw = c_raw = v_raw = None

    if isinstance(item, Mapping):
        for dk in ("bar_date", "datetime", "date", "ts", "timestamp", "time"):
            if item.get(dk) is not None:
                b_date = _parse_bar_date(item.get(dk))
                if b_date is not None:
                    break
        o_raw = item.get("open")
        h_raw = item.get("high")
        l_raw = item.get("low")
        c_raw = item.get("close")
        v_raw = item.get("volume", 0.0)
    elif isinstance(item, (list, tuple)) and len(item) >= 5:
        b_date = _parse_bar_date(item[0])
        o_raw, h_raw, l_raw, c_raw = item[1], item[2], item[3], item[4]
        v_raw = item[5] if len(item) >= 6 else 0.0
    elif hasattr(item, "close") and (hasattr(item, "bar_date") or hasattr(item, "ts")):
        b_date = _parse_bar_date(getattr(item, "bar_date", None) or getattr(item, "ts", None))
        o_raw = getattr(item, "open", None)
        h_raw = getattr(item, "high", None)
        l_raw = getattr(item, "low", None)
        c_raw = getattr(item, "close", None)
        v_raw = getattr(item, "volume", 0.0)
    else:
        return None

    if b_date is None or o_raw is None or h_raw is None or l_raw is None or c_raw is None:
        return None
    try:
        o_f = float(o_raw)
        h_f = float(h_raw)
        l_f = float(l_raw)
        c_f = float(c_raw)
        v_f = float(v_raw) if v_raw not in (None, "") else 0.0
    except (TypeError, ValueError):
        return None

    if not (
        math.isfinite(o_f)
        and math.isfinite(h_f)
        and math.isfinite(l_f)
        and math.isfinite(c_f)
        and math.isfinite(v_f)
        and o_f > 0.0
        and h_f > 0.0
        and l_f > 0.0
        and c_f > 0.0
    ):
        return None

    return DailyBar(
        bar_date=b_date,
        open=o_f,
        high=h_f,
        low=l_f,
        close=c_f,
        volume=max(0.0, v_f),
    )


def load_daily_bars_from_seed_json(path: Union[str, Path]) -> List[DailyBar]:
    """Load historical daily bars from a seed JSON file.

    Natively supports:
    1. TwelveData packaged JSON format: ``payload["klines"]["1d"]``
       (also tolerates ``payload["1d"]``, ``payload["values"]``, ``payload["bars"]``);
    2. Simple list JSON format:
       ``[{"datetime": "...", "open": ..., "high": ..., "low": ..., "close": ..., "volume": ...}]``.

    Returns an empty list (with warning log) if the file does not exist or cannot be parsed.
    """
    p = Path(path)
    if not p.is_file():
        logger.warning("Daily seed JSON not found at %s; returning empty history", p)
        return []

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to parse daily seed JSON at %s: %s", p, exc)
        return []

    rows: Optional[Sequence[Any]] = None
    if isinstance(raw, list):
        rows = raw
    elif isinstance(raw, Mapping):
        klines = raw.get("klines")
        if isinstance(klines, Mapping) and isinstance(klines.get("1d"), list):
            rows = klines["1d"]
        elif isinstance(raw.get("1d"), list):
            rows = raw["1d"]
        elif isinstance(raw.get("values"), list):
            rows = raw["values"]
        elif isinstance(raw.get("bars"), list):
            rows = raw["bars"]

    if not rows:
        logger.warning("Daily seed JSON at %s contained no recognizable 1d bar rows", p)
        return []

    by_date: Dict[date, DailyBar] = {}
    for item in rows:
        bar = _coerce_to_daily_bar(item)
        if bar is not None:
            by_date[bar.bar_date] = bar

    return [by_date[d] for d in sorted(by_date)]


def stitch_closed_daily_bars(
    seed_bars: Sequence[DailyBar],
    exchange_ohlcv_1d: Sequence[Any],
    *,
    now_ms: int,
) -> List[DailyBar]:
    """Merge historical seed daily bars with exchange 1d OHLCV bars (zero look-ahead).

    - Strictly filters out any bar with ``bar_date >= utc_today(now_ms)`` so the
      unclosed current UTC day bar can NEVER leak into causal HMM fitting or inference.
    - Deduplicates by ``bar_date`` with closed exchange 1d bars overriding/extending
      seed bars on identical or newer dates.
    - Returns bars sorted in ascending ``bar_date`` order.
    """
    cutoff_today = _utc_today(now_ms)
    by_date: Dict[date, DailyBar] = {}

    for item in seed_bars or ():
        bar = _coerce_to_daily_bar(item)
        if bar is not None and bar.bar_date < cutoff_today:
            by_date[bar.bar_date] = bar

    for item in exchange_ohlcv_1d or ():
        bar = _coerce_to_daily_bar(item)
        if bar is not None and bar.bar_date < cutoff_today:
            by_date[bar.bar_date] = bar

    return [by_date[d] for d in sorted(by_date)]


@dataclass(frozen=True)
class RegimeSnapshot:
    """Persisted point-in-time HMM regime routing decision."""

    utc_date: str
    as_of_ts: int
    regime: RegimeState
    alpha_probs: Dict[str, float]
    active_strategies: Tuple[str, ...]
    weights: Dict[str, float]
    manual_override: ManualRoutingOverride = ManualRoutingOverride.AUTO
    reason: str = ""
    min_diag_A: Optional[float] = None
    regime_switched: bool = False
    prev_regime: Optional[str] = None
    account_id: str = ""
    symbol: str = ""
    gross_budget_multiplier: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "account_id": self.account_id,
            "symbol": self.symbol,
            "utc_date": self.utc_date,
            "as_of_ts": int(self.as_of_ts),
            "regime": self.regime.value,
            "alpha_probs": {k: round(float(v), 6) for k, v in self.alpha_probs.items()},
            "active_strategies": list(self.active_strategies),
            "weights": {k: round(float(v), 6) for k, v in self.weights.items()},
            "manual_override": self.manual_override.value,
            "reason": self.reason,
            "min_diag_A": round(float(self.min_diag_A), 6) if self.min_diag_A is not None else None,
            "regime_switched": bool(self.regime_switched),
            "prev_regime": self.prev_regime,
            "gross_budget_multiplier": round(float(self.gross_budget_multiplier), 4),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RegimeSnapshot":
        reg = RegimeState(str(raw.get("regime", RegimeState.NORMAL.value)).strip().upper())
        ov = ManualRoutingOverride(
            str(raw.get("manual_override", ManualRoutingOverride.AUTO.value)).strip().upper()
        )
        probs = {str(k): float(v) for k, v in (raw.get("alpha_probs") or {}).items()}
        active = tuple(str(s) for s in (raw.get("active_strategies") or ()))
        weights = {str(k): float(v) for k, v in (raw.get("weights") or {}).items()}
        raw_diag = raw.get("min_diag_A")
        min_diag_a = float(raw_diag) if raw_diag is not None else None
        raw_prev = raw.get("prev_regime")
        return cls(
            utc_date=str(raw.get("utc_date") or ""),
            as_of_ts=int(raw.get("as_of_ts") or 0),
            regime=reg,
            alpha_probs=probs,
            active_strategies=active,
            weights=weights,
            manual_override=ov,
            reason=str(raw.get("reason") or ""),
            min_diag_A=min_diag_a,
            regime_switched=bool(raw.get("regime_switched", False)),
            prev_regime=str(raw_prev) if raw_prev is not None else None,
            account_id=str(raw.get("account_id") or ""),
            symbol=str(raw.get("symbol") or ""),
            gross_budget_multiplier=float(raw.get("gross_budget_multiplier", 1.0) or 1.0),
        )


def _utc_date_str(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _active_and_weights_for_regime(
    regime: RegimeState,
    override: ManualRoutingOverride,
    *,
    routing_policy: Optional[RoutingPolicy] = None,
) -> Tuple[Tuple[str, ...], Dict[str, float]]:
    sids = routing_policy.strategy_ids if routing_policy is not None else ALL_STRATEGY_IDS
    if override != ManualRoutingOverride.AUTO:
        return (), {sid: 0.0 for sid in sids}
    if routing_policy is not None:
        return routing_policy.active_for(regime), routing_policy.weights_for(regime)
    active = REGIME_ACTIVE_STRATEGIES_RBOT_ALWAYS_ON.get(regime, ("RBOT",))
    target = REGIME_TARGET_WEIGHTS.get(regime)
    if target is not None:
        weights = {sid: float(target.get(sid, 0.0)) for sid in ALL_STRATEGY_IDS}
    else:
        w = min(0.50, 1.0 / len(active)) if active else 0.0
        weights = {sid: (w if sid in active else 0.0) for sid in ALL_STRATEGY_IDS}
    return active, weights


class LiveRegimeRouterBridge:
    """Live/shadow bridge for M2_1d_2State_Eq + RBOT_ALWAYS_ON 50/50 routing."""

    def __init__(
        self,
        *,
        daily_bars: Optional[Sequence[DailyBar]] = None,
        daily_bars_provider: Optional[Callable[..., Optional[Sequence[DailyBar]]]] = None,
        router: Optional[CausalExpandingHMMRouter] = None,
        snapshot_path: Optional[Union[str, Path]] = None,
        daily_seed_path: Optional[Union[str, Path]] = None,
        min_history_bars: int = 260,
        oos_start_ts: Optional[int] = None,
        auto_load: bool = True,
        account_id: str = "default",
        symbol: str = "SOXL/USDT:USDT",
        asset_profile: Optional[AssetProfile] = None,
        routing_policy: Optional[RoutingPolicy] = None,
        trading_days_per_year: Optional[int] = None,
        cold_start_policy: Optional[ColdStartPolicy] = None,
        fallback_weights: Optional[Mapping[str, float]] = None,
        registry: Optional[StrategyRegistry] = None,
        router_type: str = "hmm_2state",
        min_dwell_days: int = 7,
        on_snapshot_recorded: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.account_id: str = str(account_id or "default")
        self.symbol: str = str(
            symbol or (asset_profile.symbol if asset_profile is not None else "SOXL/USDT:USDT")
        )
        self.asset_profile: Optional[AssetProfile] = asset_profile
        self.routing_policy: Optional[RoutingPolicy] = routing_policy
        self.registry: StrategyRegistry = registry if registry is not None else DEFAULT_STRATEGY_REGISTRY
        self.trading_days_per_year: int = int(
            trading_days_per_year
            if trading_days_per_year is not None
            else (asset_profile.trading_days_per_year if asset_profile is not None else 252)
        )
        self._cold_start_policy_explicit: bool = (
            cold_start_policy is not None or asset_profile is not None
        )
        if isinstance(cold_start_policy, str):
            self.cold_start_policy = ColdStartPolicy(cold_start_policy.strip())
        elif cold_start_policy is not None:
            self.cold_start_policy = cold_start_policy
        elif asset_profile is not None:
            self.cold_start_policy = asset_profile.cold_start_policy
        else:
            self.cold_start_policy = ColdStartPolicy.FAIL_CLOSED
        raw_fb = (
            fallback_weights
            if fallback_weights is not None
            else (asset_profile.fallback_weights if asset_profile is not None else {})
        )
        self.fallback_weights: Dict[str, float] = {
            self.registry.resolve_canonical_id(str(k)): float(v)
            for k, v in (raw_fb or {}).items()
        }

        self.snapshot_path: Optional[Path] = (
            Path(snapshot_path) if snapshot_path is not None else None
        )
        self.daily_seed_path: Optional[Path] = (
            Path(daily_seed_path) if daily_seed_path is not None else None
        )
        self.min_history_bars: int = max(1, int(min_history_bars))
        self._oos_start_ts = oos_start_ts
        self._daily_bars_provider = daily_bars_provider
        self.router_type: str = str(router_type or "hmm_2state").strip().lower()
        self.min_dwell_days: int = max(1, int(min_dwell_days))
        self._degraded_strategies: set[str] = set()
        self._history_bars: List[DailyBar] = list(daily_bars) if daily_bars else []
        self._router: Optional[Any] = router
        if self._router is None and daily_bars:
            self._router = self._build_router(daily_bars)
        self._manual_override: ManualRoutingOverride = ManualRoutingOverride.AUTO
        self._snapshot: Optional[RegimeSnapshot] = None
        self._base_active: Optional[Tuple[str, ...]] = None
        self._base_weights: Optional[Dict[str, float]] = None
        self._base_gross_budget_multiplier: float = 1.0
        self.last_error: Optional[str] = None
        self.last_refresh_triggered: bool = False
        self.last_regime_switched: bool = False
        self._on_snapshot_recorded: Optional[Callable[[Dict[str, Any]], None]] = (
            on_snapshot_recorded
        )

        if auto_load and self.snapshot_path is not None and self.snapshot_path.exists():
            self.load_snapshot()

    @property
    def manual_override(self) -> ManualRoutingOverride:
        return self._manual_override

    @property
    def snapshot(self) -> Optional[RegimeSnapshot]:
        return self._snapshot

    @property
    def degraded_strategies(self) -> frozenset[str]:
        return frozenset(self._degraded_strategies)

    def is_strategy_degraded(self, strategy_id: str) -> bool:
        canon = canonical_strategy_id(strategy_id, registry=self.registry)
        return canon in self._degraded_strategies

    def gross_budget_multiplier(self) -> float:
        if self._snapshot is None:
            return 1.0
        val = float(getattr(self._snapshot, "gross_budget_multiplier", 1.0) or 1.0)
        return val if val > 0.0 else 1.0

    def _build_router(self, bars: Sequence[DailyBar]) -> Any:
        if self.router_type == "btc_causal_3state":
            return BTCCausalRegimeRouter(
                daily_bars=bars,
                min_dwell_days=self.min_dwell_days,
                trading_days_per_year=self.trading_days_per_year,
                routing_policy=self.routing_policy,
                min_warmup_bars=min(35, self.min_history_bars) if self.min_history_bars < 35 else 35,
            )
        if self.router_type in ("eth_causal_4state", "eth_causal"):
            return ETHCausalRegimeRouter(
                daily_bars=bars,
                min_dwell_days=self.min_dwell_days,
                trading_days_per_year=self.trading_days_per_year,
                routing_policy=self.routing_policy,
                min_warmup_bars=min(61, self.min_history_bars) if self.min_history_bars < 61 else 61,
            )
        if self.router_type in ("soxl_dir_v1", "dir_v1", "dir_v1_closegtema50"):
            return SOXLDirectionalRegimeRouter(
                daily_bars=bars,
                oos_start_ts=self._oos_start_ts,
                trading_days_per_year=self.trading_days_per_year,
                routing_policy=self.routing_policy,
            )
        return CausalExpandingHMMRouter(
            timeframe="1d",
            daily_bars=bars,
            n_states=2,
            use_hysteresis=True,
            oos_start_ts=self._oos_start_ts,
            trading_days_per_year=self.trading_days_per_year,
            routing_policy=self.routing_policy,
        )

    def _apply_degraded_overlay(
        self,
        active: Tuple[str, ...],
        weights: Dict[str, float],
    ) -> Tuple[Tuple[str, ...], Dict[str, float]]:
        if not self._degraded_strategies or self._manual_override != ManualRoutingOverride.AUTO:
            return active, weights
        adj_weights = dict(weights)
        for sid in self._degraded_strategies:
            if sid in adj_weights:
                adj_weights[sid] = 0.0
        adj_active = tuple(sid for sid in active if sid not in self._degraded_strategies)
        rem_sum = sum(max(0.0, float(adj_weights.get(sid, 0.0))) for sid in adj_active)
        if rem_sum > 1e-12:
            for sid in adj_active:
                adj_weights[sid] = round(min(1.0, max(0.0, float(adj_weights.get(sid, 0.0))) / rem_sum), 6)
            # Ensure exact sum == 1.0 on last active strategy
            if adj_active:
                other_sum = sum(adj_weights[sid] for sid in adj_active[:-1])
                adj_weights[adj_active[-1]] = round(max(0.0, min(1.0, 1.0 - other_sum)), 6)
        return adj_active, adj_weights

    def bootstrap_from_seed_and_exchange(
        self,
        exchange_ohlcv_1d: Sequence[Any] = (),
        now_ms: Optional[int] = None,
    ) -> RegimeSnapshot:
        """Auto-bootstrap HMM router from local seed JSON + closed exchange 1d bars.

        If the stitched closed daily history has at least ``min_history_bars`` bars,
        initializes the causal HMM router and refreshes immediately. Otherwise keeps
        the bridge strictly Fail-Closed (``_router is None``) and records the reason
        in ``last_error``.
        """
        ts = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        seed_bars: List[DailyBar] = list(self._history_bars)
        if self.daily_seed_path is not None:
            loaded_seed = load_daily_bars_from_seed_json(self.daily_seed_path)
            if loaded_seed:
                seed_bars = stitch_closed_daily_bars(loaded_seed, seed_bars, now_ms=ts)

        stitched = stitch_closed_daily_bars(seed_bars, exchange_ohlcv_1d, now_ms=ts)
        self._history_bars = stitched

        if len(stitched) >= self.min_history_bars:
            self._router = self._build_router(stitched)
            self.last_error = None
        else:
            self._router = None
            self.last_error = (
                f"insufficient_daily_history: got {len(stitched)} < "
                f"min_history_bars={self.min_history_bars}"
            )
            logger.warning("v3.2 regime bridge bootstrap Fail-Closed: %s", self.last_error)

        return self.refresh_if_due(ts, force=True)

    def refresh_if_due(
        self,
        as_of_ts: Optional[int] = None,
        *,
        daily_bars: Optional[Sequence[Any]] = None,
        force: bool = False,
    ) -> RegimeSnapshot:
        """Idempotently refresh regime once per UTC day using strictly closed daily bars."""
        ts = int(as_of_ts) if as_of_ts is not None else int(time.time() * 1000)
        utc_day = _utc_date_str(ts)

        if (
            not force
            and self._snapshot is not None
            and self._snapshot.utc_date == utc_day
            and (self._router is not None or (daily_bars is None and self._daily_bars_provider is None))
        ):
            self.last_refresh_triggered = False
            self.last_regime_switched = False
            return self._snapshot

        prev_snap = self._snapshot
        resolved_bars: Optional[Sequence[Any]] = daily_bars
        from_provider = False
        if resolved_bars is None and self._daily_bars_provider is not None:
            try:
                sig = inspect.signature(self._daily_bars_provider)
                if len(sig.parameters) == 0:
                    resolved_bars = self._daily_bars_provider()
                else:
                    resolved_bars = self._daily_bars_provider(ts)
                from_provider = resolved_bars is not None
            except Exception as exc:  # noqa: BLE001
                logger.warning("daily_bars_provider failed: %s", exc)
                resolved_bars = None

        if resolved_bars:
            base_bars: List[DailyBar] = list(self._history_bars)
            if not base_bars and self.daily_seed_path is not None:
                base_bars = load_daily_bars_from_seed_json(self.daily_seed_path)
            stitched = stitch_closed_daily_bars(base_bars, resolved_bars, now_ms=ts)
            self._history_bars = stitched

            # If _router is currently None, enforce min_history_bars on auto-bootstrap paths
            # (while preserving legacy daily_bars_provider-only usage with no seed path).
            enforce_min = not (from_provider and self.daily_seed_path is None and daily_bars is None)
            if self._router is None and enforce_min and len(stitched) < self.min_history_bars:
                self.last_error = (
                    f"insufficient_daily_history: got {len(stitched)} < "
                    f"min_history_bars={self.min_history_bars}"
                )
            elif stitched:
                self._router = self._build_router(stitched)
                self.last_error = None

        sids = self.routing_policy.strategy_ids if self.routing_policy is not None else ALL_STRATEGY_IDS
        min_diag_a: Optional[float] = None
        gross_budget_mult: float = 1.0
        if self._router is None:
            regime = RegimeState.NORMAL
            alpha_probs = {RegimeState.NORMAL.value: 0.0, RegimeState.BEAR_CRASH.value: 0.0}
            if self.cold_start_policy == ColdStartPolicy.FALLBACK_FIXED_WEIGHTS:
                fb_weights = self._resolve_cold_start_fallback_weights(sids)
                fb_active = tuple(sid for sid, w in fb_weights.items() if float(w) > 0.0)
                self._base_active = fb_active
                self._base_weights = dict(fb_weights)
                reason = "cold_start_fallback_fixed_weights"
                if self._manual_override == ManualRoutingOverride.AUTO:
                    weights = fb_weights
                    active = fb_active
                else:
                    active = ()
                    weights = {sid: 0.0 for sid in sids}
            else:
                reason = "fail_closed_no_router"
                active = ()
                weights = {sid: 0.0 for sid in sids}
        else:
            dec = self._router.evaluate(ts)
            regime = dec.regime
            alpha_probs = dict(dec.regime_probs)
            reason = dec.reason
            diag = getattr(dec, "diagnostics", None) or {}
            raw_min_diag = diag.get("min_diag_A")
            min_diag_a = float(raw_min_diag) if raw_min_diag is not None else None
            raw_gbm = diag.get("gross_budget_multiplier")
            if raw_gbm is not None:
                gross_budget_mult = float(raw_gbm)
            has_train_samples = "train_samples" in diag and diag.get("train_samples") is not None
            train_samples = int(diag["train_samples"]) if has_train_samples else None
            # P0-3: Seedless cross-year cold start guard when HMM reports train_samples == 0
            if (
                train_samples is not None
                and train_samples <= 0
                and str(reason) != "warmup_pre_oos"
            ):
                if (
                    self.cold_start_policy == ColdStartPolicy.FAIL_CLOSED
                    and self._cold_start_policy_explicit
                ):
                    active = ()
                    weights = {sid: 0.0 for sid in sids}
                    reason = "cold_start_unfitted_period"
                    self.last_error = (
                        f"cold_start_unfitted_period: train_samples=0 for {self.symbol} "
                        f"(history_bars={len(self._history_bars)})"
                    )
                elif self._manual_override == ManualRoutingOverride.AUTO:
                    weights = self._resolve_cold_start_fallback_weights(sids)
                    active = tuple(sid for sid, w in weights.items() if float(w) > 0.0)
                    self._base_active = active
                    self._base_weights = dict(weights)
                    reason = "cold_start_unfitted_fallback_weights"
                else:
                    active, weights = _active_and_weights_for_regime(
                        regime,
                        self._manual_override,
                        routing_policy=self.routing_policy,
                    )
            elif (
                self.router_type in ("eth_causal_4state", "eth_causal")
                and getattr(dec, "weights", None)
            ):
                dyn_weights = {str(k): float(v) for k, v in dec.weights.items()}
                dyn_active = tuple(
                    str(sid) for sid in (dec.active_strategies or ())
                    if float(dyn_weights.get(str(sid), 0.0)) > 0.0
                )
                self._base_active = dyn_active
                self._base_weights = dict(dyn_weights)
                if self._manual_override == ManualRoutingOverride.AUTO:
                    active, weights = dyn_active, dyn_weights
                else:
                    active = ()
                    weights = {sid: 0.0 for sid in dyn_weights}
            else:
                auto_active, auto_weights = _active_and_weights_for_regime(
                    regime,
                    ManualRoutingOverride.AUTO,
                    routing_policy=self.routing_policy,
                )
                self._base_active = auto_active
                self._base_weights = dict(auto_weights)
                active, weights = _active_and_weights_for_regime(
                    regime,
                    self._manual_override,
                    routing_policy=self.routing_policy,
                )
        if (
            (self._router is None and self.cold_start_policy != ColdStartPolicy.FALLBACK_FIXED_WEIGHTS)
            or str(reason).startswith("fail_closed")
            or str(reason).startswith("cold_start_unfitted_period")
        ):
            self._base_active = None
            self._base_weights = None
        self._base_gross_budget_multiplier = gross_budget_mult
        if self._degraded_strategies and self._manual_override == ManualRoutingOverride.AUTO:
            active, weights = self._apply_degraded_overlay(active, weights)
            deg_str = ",".join(sorted(self._degraded_strategies))
            reason = f"{reason}|degraded:{deg_str}"
        if self._manual_override != ManualRoutingOverride.AUTO:
            reason = f"override:{self._manual_override.value}|{reason}"

        prev_regime: Optional[RegimeState] = (
            prev_snap.regime
            if (prev_snap is not None and not str(prev_snap.reason).startswith("fail_closed"))
            else None
        )
        regime_switched = (
            self._router is not None
            and prev_regime is not None
            and regime != prev_regime
        )

        snap = RegimeSnapshot(
            utc_date=utc_day,
            as_of_ts=ts,
            regime=regime,
            alpha_probs=alpha_probs,
            active_strategies=active,
            weights=weights,
            manual_override=self._manual_override,
            reason=reason,
            min_diag_A=min_diag_a,
            regime_switched=regime_switched,
            prev_regime=prev_regime.value if prev_regime is not None else None,
            account_id=self.account_id,
            symbol=self.symbol,
            gross_budget_multiplier=gross_budget_mult,
        )
        self._snapshot = snap
        self.last_refresh_triggered = True
        self.last_regime_switched = regime_switched
        self.save_snapshot()
        self._emit_history_callback(snap, source="regime_bridge")
        return snap

    def _is_fail_closed_state(self) -> bool:
        if self._router is None and self.cold_start_policy != ColdStartPolicy.FALLBACK_FIXED_WEIGHTS:
            return True
        if self._snapshot is not None:
            rsn = str(self._snapshot.reason or "")
            if (
                rsn.startswith("fail_closed")
                or rsn.startswith("cold_start_unfitted_period")
                or "|fail_closed" in rsn
                or "|cold_start_unfitted_period" in rsn
            ):
                return True
        return False

    def _resolve_base_active_and_weights(
        self,
        regime: RegimeState,
    ) -> Tuple[Tuple[str, ...], Dict[str, float]]:
        if self._base_active is not None and self._base_weights is not None:
            return tuple(self._base_active), dict(self._base_weights)
        if (
            self._snapshot is not None
            and self._snapshot.manual_override == ManualRoutingOverride.AUTO
            and not self._degraded_strategies
            and any(float(v) > 0.0 for v in (self._snapshot.weights or {}).values())
        ):
            self._base_active = tuple(self._snapshot.active_strategies)
            self._base_weights = {str(k): float(v) for k, v in self._snapshot.weights.items()}
            return tuple(self._base_active), dict(self._base_weights)
        if self._router is None and self.cold_start_policy == ColdStartPolicy.FALLBACK_FIXED_WEIGHTS:
            sids = self.routing_policy.strategy_ids if self.routing_policy is not None else ALL_STRATEGY_IDS
            fb_weights = self._resolve_cold_start_fallback_weights(sids)
            fb_active = tuple(sid for sid, w in fb_weights.items() if float(w) > 0.0)
            self._base_active = fb_active
            self._base_weights = dict(fb_weights)
            return fb_active, fb_weights
        return _active_and_weights_for_regime(
            regime,
            ManualRoutingOverride.AUTO,
            routing_policy=self.routing_policy,
        )

    def set_manual_override(
        self,
        override: ManualRoutingOverride,
        *,
        reason: str = "manual",
        as_of_ts: Optional[int] = None,
    ) -> RegimeSnapshot:
        """Set manual override (AUTO / FORCE_DRAINING / FORCE_OFF) and persist atomically."""
        # Capture existing dynamic weights before override zeroes them if not yet cached
        if (
            self._base_weights is None
            and self._snapshot is not None
            and not self._is_fail_closed_state()
            and self._snapshot.manual_override == ManualRoutingOverride.AUTO
            and not self._degraded_strategies
            and any(float(v) > 0.0 for v in (self._snapshot.weights or {}).values())
        ):
            self._base_active = tuple(self._snapshot.active_strategies)
            self._base_weights = {str(k): float(v) for k, v in self._snapshot.weights.items()}

        self._manual_override = override
        ts = int(as_of_ts) if as_of_ts is not None else int(time.time() * 1000)
        base_regime = self._snapshot.regime if self._snapshot is not None else RegimeState.NORMAL
        base_probs = (
            dict(self._snapshot.alpha_probs)
            if self._snapshot is not None
            else {RegimeState.NORMAL.value: 1.0, RegimeState.BEAR_CRASH.value: 0.0}
        )
        utc_day = self._snapshot.utc_date if self._snapshot is not None else _utc_date_str(ts)
        sids = self.routing_policy.strategy_ids if self.routing_policy is not None else ALL_STRATEGY_IDS
        inherited_gbm = (
            float(self._snapshot.gross_budget_multiplier)
            if self._snapshot is not None
            else float(self._base_gross_budget_multiplier)
        )

        is_fc = self._is_fail_closed_state()
        if is_fc or override != ManualRoutingOverride.AUTO:
            active: Tuple[str, ...] = ()
            weight_keys = (
                list(self._base_weights.keys())
                if self._base_weights
                else (list(self._snapshot.weights.keys()) if (self._snapshot is not None and self._snapshot.weights) else list(sids))
            )
            weights: Dict[str, float] = {sid: 0.0 for sid in weight_keys}
            snap_reason = (
                f"fail_closed_override:{override.value}:{reason}"
                if is_fc
                else f"override:{override.value}:{reason}"
            )
        else:
            base_active, base_weights = self._resolve_base_active_and_weights(base_regime)
            if self._degraded_strategies:
                active, weights = self._apply_degraded_overlay(base_active, base_weights)
                deg_str = ",".join(sorted(self._degraded_strategies))
                snap_reason = f"override:{override.value}:{reason}|degraded:{deg_str}"
            else:
                active, weights = base_active, base_weights
                snap_reason = f"override:{override.value}:{reason}"

        snap = RegimeSnapshot(
            utc_date=utc_day,
            as_of_ts=ts,
            regime=base_regime,
            alpha_probs=base_probs,
            active_strategies=active,
            weights=weights,
            manual_override=override,
            reason=snap_reason,
            min_diag_A=self._snapshot.min_diag_A if self._snapshot is not None else None,
            account_id=self.account_id,
            symbol=self.symbol,
            gross_budget_multiplier=inherited_gbm,
        )
        self._snapshot = snap
        self.save_snapshot()
        self._emit_history_callback(snap, source="manual_override")
        return snap

    def set_degraded_strategies(
        self,
        degraded: Sequence[str] | set[str],
        *,
        ledger: Optional[PersistentVirtualLedger] = None,
        symbol: Optional[str] = None,
        as_of_ts: Optional[int] = None,
    ) -> Optional[RegimeSnapshot]:
        """Mark degraded strategies (e.g. missing taker_buy_volume -> BTC_FLOW_D Fail-Closed).

        Sets degraded strategy weights to 0.0, renormalizes remaining active strategy
        weights to sum to 1.0, and optionally syncs Gate G5 DRAINING/OFF lifecycles
        to ``ledger``. Passing an empty set restores normal regime weights.
        """
        # Capture existing dynamic weights before degraded overlay modifies them
        if (
            self._base_weights is None
            and self._snapshot is not None
            and not self._is_fail_closed_state()
            and self._snapshot.manual_override == ManualRoutingOverride.AUTO
            and not self._degraded_strategies
            and any(float(v) > 0.0 for v in (self._snapshot.weights or {}).values())
        ):
            self._base_active = tuple(self._snapshot.active_strategies)
            self._base_weights = {str(k): float(v) for k, v in self._snapshot.weights.items()}

        new_set = {
            canonical_strategy_id(str(s), registry=self.registry)
            for s in (degraded or ())
            if str(s).strip()
        }
        self._degraded_strategies = new_set
        if self._snapshot is not None:
            ts = int(as_of_ts) if as_of_ts is not None else int(self._snapshot.as_of_ts)
            sids = self.routing_policy.strategy_ids if self.routing_policy is not None else ALL_STRATEGY_IDS
            inherited_gbm = float(self._snapshot.gross_budget_multiplier)
            if self._is_fail_closed_state() or self._manual_override != ManualRoutingOverride.AUTO:
                adj_active: Tuple[str, ...] = ()
                weight_keys = (
                    list(self._snapshot.weights.keys())
                    if self._snapshot.weights
                    else list(sids)
                )
                adj_weights: Dict[str, float] = {sid: 0.0 for sid in weight_keys}
            else:
                base_active, base_weights = self._resolve_base_active_and_weights(
                    self._snapshot.regime
                )
                adj_active, adj_weights = self._apply_degraded_overlay(base_active, base_weights)
            base_reason = str(self._snapshot.reason).split("|degraded:")[0]
            if new_set:
                base_reason = f"{base_reason}|degraded:{','.join(sorted(new_set))}"
            snap = RegimeSnapshot(
                utc_date=self._snapshot.utc_date,
                as_of_ts=ts,
                regime=self._snapshot.regime,
                alpha_probs=dict(self._snapshot.alpha_probs),
                active_strategies=adj_active,
                weights=adj_weights,
                manual_override=self._manual_override,
                reason=base_reason,
                min_diag_A=self._snapshot.min_diag_A,
                regime_switched=False,
                prev_regime=self._snapshot.prev_regime,
                account_id=self.account_id,
                symbol=self.symbol,
                gross_budget_multiplier=inherited_gbm,
            )
            self._snapshot = snap
            self.save_snapshot()
            self._emit_history_callback(snap, source="degraded_overlay")
        if ledger is not None:
            self.sync_lifecycles_to_ledger(ledger, symbol=symbol or self.symbol)
        return self._snapshot

    def mark_strategy_degraded(
        self,
        strategy_id: str,
        degraded: bool,
        *,
        ledger: Optional[PersistentVirtualLedger] = None,
        symbol: Optional[str] = None,
        as_of_ts: Optional[int] = None,
    ) -> Optional[RegimeSnapshot]:
        canon = canonical_strategy_id(strategy_id, registry=self.registry)
        updated = set(self._degraded_strategies)
        if degraded:
            if canon in updated:
                return self._snapshot
            updated.add(canon)
        else:
            if canon not in updated:
                return self._snapshot
            updated.discard(canon)
        return self.set_degraded_strategies(
            updated,
            ledger=ledger,
            symbol=symbol,
            as_of_ts=as_of_ts,
        )

    def _resolve_cold_start_fallback_weights(self, strategy_ids: Sequence[str]) -> Dict[str, float]:
        weights: Dict[str, float] = {sid: 0.0 for sid in strategy_ids}
        if self.fallback_weights:
            for sid, w in self.fallback_weights.items():
                weights[sid] = float(w)
            return weights
        if self.routing_policy is not None:
            return self.routing_policy.weights_for(RegimeState.NORMAL)
        if strategy_ids:
            eq = min(0.50, 1.0 / len(strategy_ids))
            return {sid: eq for sid in strategy_ids}
        return weights

    def is_strategy_allowed_new_entry(self, strategy_id: str) -> bool:
        """Return True iff the strategy is ACTIVE under current regime and not overridden."""
        if self._manual_override != ManualRoutingOverride.AUTO:
            return False
        if self._snapshot is None:
            return False
        canon = canonical_strategy_id(strategy_id, registry=self.registry)
        return canon in self._snapshot.active_strategies

    def weight_for_strategy(self, strategy_id: str) -> float:
        """Return target capital allocation weight in [0, 1] for ``strategy_id``."""
        if self._manual_override != ManualRoutingOverride.AUTO or self._snapshot is None:
            return 0.0
        canon = canonical_strategy_id(strategy_id, registry=self.registry)
        return float(self._snapshot.weights.get(canon, 0.0))

    def sync_lifecycles_to_ledger(
        self,
        ledger: PersistentVirtualLedger,
        *,
        soft_halt: bool = False,
        symbol: Optional[str] = None,
    ) -> Dict[str, StrategyLifecycle]:
        """Synchronize ACTIVE / DRAINING / OFF lifecycles to virtual ledger (strict Gate G5).

        Never force-closes open positions or rewrites native TP/SL.
        """
        target_sym = symbol or self.symbol
        sids = self.routing_policy.strategy_ids if self.routing_policy is not None else ALL_STRATEGY_IDS
        active_set = (
            set(self._snapshot.active_strategies)
            if (
                self._snapshot is not None
                and self._manual_override == ManualRoutingOverride.AUTO
                and not soft_halt
            )
            else set()
        )
        result: Dict[str, StrategyLifecycle] = {}
        for sid in sids:
            pos = ledger.get_position(sid, symbol=target_sym)
            if sid in active_set:
                lc = StrategyLifecycle.ACTIVE
            elif pos.is_open:
                lc = StrategyLifecycle.DRAINING
            else:
                lc = StrategyLifecycle.OFF
            ledger.set_lifecycle(sid, lc, symbol=target_sym, persist=False)
            result[sid] = lc
        ledger.save()
        return result

    def _emit_history_callback(self, snap: RegimeSnapshot, *, source: str) -> None:
        if self._on_snapshot_recorded is None:
            return
        try:
            payload: Dict[str, Any] = {
                "ts_ms": int(snap.as_of_ts),
                "utc_date": snap.utc_date,
                "account_id": snap.account_id or self.account_id,
                "symbol": snap.symbol or self.symbol,
                "source": str(source),
                "regime": (
                    snap.regime.value
                    if isinstance(snap.regime, RegimeState)
                    else str(snap.regime)
                ),
                "prev_regime": (
                    str(snap.prev_regime) if snap.prev_regime is not None else None
                ),
                "regime_switched": bool(snap.regime_switched),
                "alpha_probs": dict(snap.alpha_probs),
                "min_diag_a": snap.min_diag_A,
                "active_strategies": list(snap.active_strategies),
                "strategy_weights": dict(snap.weights),
                "manual_override": (
                    snap.manual_override.value
                    if isinstance(snap.manual_override, ManualRoutingOverride)
                    else str(snap.manual_override)
                ),
                "reason": snap.reason,
            }
            self._on_snapshot_recorded(payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "LiveRegimeRouterBridge on_snapshot_recorded callback failed (source=%s): %s",
                source,
                exc,
            )

    def save_snapshot(self) -> None:
        if self.snapshot_path is None or self._snapshot is None:
            return
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._snapshot.to_dict(), indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.snapshot_path.parent),
            prefix=f".{self.snapshot_path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.snapshot_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def load_snapshot(self) -> Optional[RegimeSnapshot]:
        if self.snapshot_path is None or not self.snapshot_path.exists():
            return None
        raw = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Invalid regime snapshot JSON at {self.snapshot_path}")
        snap = RegimeSnapshot.from_dict(raw)
        self._snapshot = snap
        self._manual_override = snap.manual_override
        return snap

    def status_summary(self) -> Dict[str, Any]:
        snap = self._snapshot
        return {
            "manual_override": self._manual_override.value,
            "utc_date": snap.utc_date if snap else None,
            "regime": snap.regime.value if snap else None,
            "alpha_probs": dict(snap.alpha_probs) if snap else {},
            "active_strategies": list(snap.active_strategies) if snap else [],
            "weights": dict(snap.weights) if snap else {},
            "min_diag_A": snap.min_diag_A if snap else None,
            "history_bars": len(self._history_bars),
            "min_history_bars": self.min_history_bars,
            "router_type": self.router_type,
            "degraded_strategies": sorted(self._degraded_strategies),
            "last_error": self.last_error,
            "reason": snap.reason if snap else "uninitialized",
        }
