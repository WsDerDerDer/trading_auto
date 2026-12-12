# -*- coding: utf-8 -*-
"""Capital Weight Allocator: ACTIVE_EQUAL & CAUSAL_INV_VOL (60-day Shadow Equity Stream)."""

from __future__ import annotations

from bisect import bisect_left
from datetime import date, datetime, timezone
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .types import ALL_STRATEGY_IDS, WeightMode


def _ts_to_utc_date(ts_ms: int) -> date:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).date()


class WeightAllocator:
    """Computes strictly causal strategy weights across active strategies.

    Modes:
      - ``ACTIVE_EQUAL``: uniform weights across active strategies (e.g. 50/50 or 100%).
      - ``CAUSAL_INV_VOL``: inverse-volatility weights computed from each strategy's
        independent 1x Shadow Equity Stream daily returns over the past ``lookback_days``
        (default 60) strictly prior to ``utc_date(decision_ts)`` (i.e. <= t-1 day close).
        Falls back to equal weights if any active strategy has fewer than ``lookback_days``
        shadow return observations.
    """

    def __init__(
        self,
        mode: WeightMode = WeightMode.ACTIVE_EQUAL,
        *,
        shadow_daily_returns: Optional[Mapping[str, Sequence[Tuple[date, float]]]] = None,
        lookback_days: int = 60,
        vol_floor: float = 1e-4,
        max_single_strategy_weight: float = 0.50,
        strategy_ids: Optional[Sequence[str]] = None,
    ) -> None:
        self.mode = mode
        self.lookback_days = int(lookback_days)
        self.vol_floor = float(vol_floor)
        self.max_single_strategy_weight = float(max_single_strategy_weight)
        self.strategy_ids: Tuple[str, ...] = (
            tuple(dict.fromkeys(str(s).strip().upper() for s in strategy_ids if str(s).strip()))
            if strategy_ids
            else ALL_STRATEGY_IDS
        )

        self._shadow_dates: Dict[str, List[date]] = {}
        self._shadow_rets: Dict[str, List[float]] = {}
        if shadow_daily_returns is not None:
            for sid, series in shadow_daily_returns.items():
                ordered = sorted(series, key=lambda x: x[0])
                self._shadow_dates[sid] = [d for d, _ in ordered]
                self._shadow_rets[sid] = [float(r) for _, r in ordered]

    def update_shadow_daily_return(self, strategy_id: str, bar_date: date, daily_ret: float) -> None:
        """Append a strictly closed daily shadow return for online causal updates."""
        dates = self._shadow_dates.setdefault(strategy_id, [])
        rets = self._shadow_rets.setdefault(strategy_id, [])
        if dates and bar_date <= dates[-1]:
            if bar_date == dates[-1]:
                rets[-1] = float(daily_ret)
            return
        dates.append(bar_date)
        rets.append(float(daily_ret))

    def _causal_vol(self, strategy_id: str, as_of_utc_date: date) -> Optional[float]:
        """Sample std of past ``lookback_days`` daily returns strictly before ``as_of_utc_date``."""
        dates = self._shadow_dates.get(strategy_id)
        if not dates:
            return None
        # bisect_left gives count of dates strictly < as_of_utc_date (<= t-1 day close)
        end_idx = bisect_left(dates, as_of_utc_date)
        if end_idx < self.lookback_days:
            return None
        window = self._shadow_rets[strategy_id][end_idx - self.lookback_days : end_idx]
        n = len(window)
        mean_r = sum(window) / n
        var = sum((r - mean_r) ** 2 for r in window) / max(1, n - 1)
        return max(math.sqrt(max(var, 0.0)), self.vol_floor)

    def allocate(
        self,
        active_strategies: Sequence[str],
        decision_ts: int,
        *,
        universe_strategy_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, float]:
        """Return target weights across universe strategy IDs summing to 1.0 over active_strategies."""
        active = list(dict.fromkeys(active_strategies))
        universe: List[str] = list(
            dict.fromkeys(
                list(universe_strategy_ids if universe_strategy_ids is not None else self.strategy_ids)
                + active
            )
        )
        if not active:
            return {sid: 0.0 for sid in universe}

        if self.mode == WeightMode.ACTIVE_EQUAL or len(active) == 1:
            eq = min(self.max_single_strategy_weight, 1.0 / len(active))
            return {sid: (eq if sid in active else 0.0) for sid in universe}

        # CAUSAL_INV_VOL
        as_of_date = _ts_to_utc_date(decision_ts)
        vols: Dict[str, float] = {}
        for sid in active:
            v = self._causal_vol(sid, as_of_date)
            if v is None:
                # Insufficient 60-day history -> fall back to capped equal weight (P1-08)
                eq = min(self.max_single_strategy_weight, 1.0 / len(active))
                return {s: (eq if s in active else 0.0) for s in universe}
            vols[sid] = v

        inv_vols = {sid: 1.0 / vols[sid] for sid in active}
        total_inv = sum(inv_vols.values())
        if total_inv <= 0.0:
            eq = min(self.max_single_strategy_weight, 1.0 / len(active))
            return {s: (eq if s in active else 0.0) for s in universe}

        capped = self._apply_water_filling_cap(inv_vols, self.max_single_strategy_weight)
        return {sid: capped.get(sid, 0.0) for sid in universe}

    @staticmethod
    def _apply_water_filling_cap(
        raw_scores: Mapping[str, float],
        cap: float,
    ) -> Dict[str, float]:
        """Iterative water-filling projection enforcing ``w_i <= cap`` (P1-08)."""
        keys = list(raw_scores.keys())
        if not keys:
            return {}
        cap_f = max(0.0, min(1.0, float(cap)))
        if len(keys) * cap_f <= 1.0 + 1e-12:
            return {k: cap_f for k in keys}

        free = list(keys)
        locked: Dict[str, float] = {}
        weights: Dict[str, float] = {}
        while free:
            rem_budget = max(0.0, 1.0 - sum(locked.values()))
            free_sum = sum(max(0.0, float(raw_scores[k])) for k in free)
            if free_sum <= 0.0:
                eq = min(cap_f, rem_budget / len(free))
                for k in free:
                    weights[k] = eq
                break
            over: List[str] = []
            for k in free:
                w = rem_budget * (max(0.0, float(raw_scores[k])) / free_sum)
                weights[k] = w
                if w > cap_f + 1e-12:
                    over.append(k)
            if not over:
                break
            for k in over:
                locked[k] = cap_f
                free.remove(k)
        result = {k: locked[k] if k in locked else weights.get(k, 0.0) for k in keys}
        return result


__all__ = ["WeightAllocator"]
