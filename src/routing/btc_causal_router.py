# -*- coding: utf-8 -*-
"""BTC Causal Armed-Standby 3-State Regime Router (v4.1).

Strictly causal daily-bar regime router designed for 24/7 BTC/USDT perpetual
contracts, aligned 1-to-1 with ``CausalExpandingHMMRouter``'s interface:
``__init__(*, daily_bars, ...)`` + ``evaluate(decision_ts: int) -> AllocationDecision``.

Key guarantees:
  1. Strict causality: ``evaluate(decision_ts)`` filters strictly to closed
     daily bars with ``bar_date < utc_today(decision_ts)``.
  2. Deterministic restart recovery: replays EMA20/EMA60, 30d return/drawdown,
     20d realized volatility (365-day annualization), fast-path crash trigger,
     and ``min_dwell_days`` hysteresis from the filtered daily bar history on
     every evaluation, eliminating volatile memory drift across restarts.
  3. Armed-Standby Soft Tilting (``BTC_ROUTED_CONS``): keeps ``BTC_CRISIS_C``
     armed at 0.15 weight during ``TREND_BULL`` and ``RANGE_CHOP`` so 4h crash
     breakdowns are never missed, while setting ``BTC_TREND_A`` to 0.00 in
     ``BEAR_CRASH`` (Gate G5 ``ACTIVE -> DRAINING -> OFF``).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from strategies.macro_regime_gate import DailyBar

from .types import (
    AllocationDecision,
    RegimeState,
    RoutingPolicy,
    StrategyLifecycle,
)

BTC_STRATEGY_IDS: Tuple[str, ...] = ("BTC_TREND_A", "BTC_CRISIS_C", "BTC_FLOW_D")

BTC_ROUTED_CONS_WEIGHTS: Dict[RegimeState, Dict[str, float]] = {
    RegimeState.TREND_BULL: {
        "BTC_TREND_A": 0.45,
        "BTC_CRISIS_C": 0.15,
        "BTC_FLOW_D": 0.40,
    },
    RegimeState.BEAR_CRASH: {
        "BTC_TREND_A": 0.00,
        "BTC_CRISIS_C": 0.45,
        "BTC_FLOW_D": 0.55,
    },
    RegimeState.RANGE_CHOP: {
        "BTC_TREND_A": 0.25,
        "BTC_CRISIS_C": 0.15,
        "BTC_FLOW_D": 0.60,
    },
    RegimeState.NORMAL: {
        "BTC_TREND_A": 0.33,
        "BTC_CRISIS_C": 0.33,
        "BTC_FLOW_D": 0.34,
    },
}

BTC_ROUTED_CONS_POLICY: RoutingPolicy = RoutingPolicy(
    strategy_ids=BTC_STRATEGY_IDS,
    regime_active_strategies={
        RegimeState.TREND_BULL: ("BTC_TREND_A", "BTC_CRISIS_C", "BTC_FLOW_D"),
        RegimeState.BEAR_CRASH: ("BTC_CRISIS_C", "BTC_FLOW_D"),
        RegimeState.RANGE_CHOP: ("BTC_TREND_A", "BTC_CRISIS_C", "BTC_FLOW_D"),
        RegimeState.NORMAL: ("BTC_TREND_A", "BTC_CRISIS_C", "BTC_FLOW_D"),
    },
    regime_target_weights=BTC_ROUTED_CONS_WEIGHTS,
)


def _utc_today(ts_ms: int) -> date:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).date()


class BTCCausalRegimeRouter:
    """Strictly causal 3-State (+ NORMAL warmup) regime router for BTC perpetuals.

    Structural rules (locked on IS, zero lookahead):
      - ``NORMAL``     : Warmup (``< min_warmup_bars`` closed daily bars, default 35).
      - ``BEAR_CRASH`` : Fast-path crash (``dd30 <= -18%`` AND ``RV20(365d) >= 60%``,
                         0-day dwell delay), OR ``EMA20 < 0.985 * EMA60`` AND
                         ``r30 <= -5%`` (after ``min_dwell_days``).
      - ``TREND_BULL`` : ``EMA20 > 1.015 * EMA60`` AND ``r30 >= +5%`` (after ``min_dwell_days``).
      - ``RANGE_CHOP`` : All remaining days (after ``min_dwell_days``).
    """

    def __init__(
        self,
        *,
        daily_bars: Sequence[DailyBar],
        min_dwell_days: int = 7,
        trading_days_per_year: int = 365,
        routing_policy: Optional[RoutingPolicy] = None,
        min_warmup_bars: int = 35,
        fast_path_min_bars: int = 21,
        bear_exit_confirm_days: int = 3,
    ) -> None:
        by_date: Dict[date, DailyBar] = {}
        for bar in daily_bars or ():
            if bar is not None and getattr(bar, "close", 0.0) > 0:
                by_date[bar.bar_date] = bar
        self._daily_bars: List[DailyBar] = [by_date[d] for d in sorted(by_date.keys())]
        self.min_dwell_days: int = max(1, int(min_dwell_days))
        self.trading_days_per_year: int = max(1, int(trading_days_per_year))
        self.routing_policy: RoutingPolicy = (
            routing_policy if routing_policy is not None else BTC_ROUTED_CONS_POLICY
        )
        self.min_warmup_bars: int = max(31, int(min_warmup_bars))
        self.fast_path_min_bars: int = max(21, int(fast_path_min_bars))
        self.bear_exit_confirm_days: int = max(1, int(bear_exit_confirm_days))

    def evaluate(self, decision_ts: int) -> AllocationDecision:
        """Deterministically evaluate causal regime at ``decision_ts`` (ms UTC).

        Only closed daily bars with ``bar_date < utc_today(decision_ts)`` are
        visible, ensuring zero lookahead and identical state after any restart.
        """
        ts = int(decision_ts)
        cutoff_date = _utc_today(ts)
        visible: List[DailyBar] = [
            b for b in self._daily_bars if b.bar_date < cutoff_date
        ]

        n = len(visible)
        if n == 0:
            return self._build_decision(
                ts=ts,
                regime=RegimeState.NORMAL,
                reason="warmup_no_closed_bars",
                diagnostics={
                    "closed_bars": 0,
                    "dwell_days": 0,
                    "switches_total": 0,
                    "switches_14d": 0,
                    "switches_30d": 0,
                    "rv20_ann_pct": None,
                    "dd30_pct": None,
                    "r30_pct": None,
                    "ema_gap_pct": None,
                    "fast_path_triggered": False,
                },
            )

        closes = np.array([float(b.close) for b in visible], dtype=np.float64)
        dates = [b.bar_date for b in visible]

        state = RegimeState.NORMAL
        dwell_days = 0
        bear_exit_streak = 0
        ema20 = float(closes[0])
        ema60 = float(closes[0])
        alpha20 = 2.0 / 21.0
        alpha60 = 2.0 / 61.0

        switch_dates: List[date] = []
        last_rv20: Optional[float] = None
        last_dd30: Optional[float] = None
        last_r30: Optional[float] = None
        last_ema_gap: Optional[float] = None
        last_fast_path: bool = False
        last_reason: str = "warmup_cold_start"

        ann_scale = math.sqrt(float(self.trading_days_per_year))

        for i in range(n):
            c = float(closes[i])
            if i > 0:
                ema20 = alpha20 * c + (1.0 - alpha20) * ema20
                ema60 = alpha60 * c + (1.0 - alpha60) * ema60
            dwell_days += 1
            nd = i + 1
            last_fast_path = False

            # P1-08: Enable fast-path crash protection once >= 21 closed bars are available
            if nd < self.min_warmup_bars:
                if nd >= self.fast_path_min_bars:
                    px = c
                    seg21 = closes[i - 20 : i + 1]
                    rets20 = np.diff(seg21) / np.maximum(seg21[:-1], 1e-12)
                    rv20 = float(np.std(rets20, ddof=1)) * ann_scale if len(rets20) > 1 else 0.0
                    peak30 = float(np.max(closes[max(0, i - 29) : i + 1]))
                    dd30 = px / max(peak30, 1e-12) - 1.0
                    last_rv20 = rv20
                    last_dd30 = dd30
                    if dd30 <= -0.18 and rv20 >= 0.60:
                        last_fast_path = True
                        dwell_days = 0
                        bear_exit_streak = 0
                        if state != RegimeState.BEAR_CRASH:
                            state = RegimeState.BEAR_CRASH
                            switch_dates.append(dates[i])
                            last_reason = "fast_path_crash_switch_cold_start"
                        else:
                            last_reason = "fast_path_crash_hold_cold_start"
                        continue
                if state == RegimeState.NORMAL:
                    last_reason = f"warmup_bars_{nd}_of_{self.min_warmup_bars}"
                else:
                    last_reason = f"warmup_hold_{state.value}"
                continue

            px = c
            r30 = px / max(float(closes[i - 30]), 1e-12) - 1.0
            seg21 = closes[i - 20 : i + 1]
            rets20 = np.diff(seg21) / np.maximum(seg21[:-1], 1e-12)
            rv20 = float(np.std(rets20, ddof=1)) * ann_scale if len(rets20) > 1 else 0.0
            peak30 = float(np.max(closes[i - 29 : i + 1]))
            dd30 = px / max(peak30, 1e-12) - 1.0
            ema_gap = (ema20 - ema60) / max(ema60, 1e-12)

            last_rv20 = rv20
            last_dd30 = dd30
            last_r30 = r30
            last_ema_gap = ema_gap

            # Fast-path crash protection (0-day dwell delay; P1-08: reset dwell_days on sustained hits)
            if dd30 <= -0.18 and rv20 >= 0.60:
                last_fast_path = True
                dwell_days = 0
                bear_exit_streak = 0
                if state != RegimeState.BEAR_CRASH:
                    state = RegimeState.BEAR_CRASH
                    switch_dates.append(dates[i])
                    last_reason = "fast_path_crash_switch"
                else:
                    last_reason = "fast_path_crash_hold"
                continue

            if ema_gap >= 0.015 and r30 >= 0.05:
                cand = RegimeState.TREND_BULL
            elif ema_gap <= -0.015 and r30 <= -0.05:
                cand = RegimeState.BEAR_CRASH
            else:
                cand = RegimeState.RANGE_CHOP

            if state == RegimeState.BEAR_CRASH and cand != RegimeState.BEAR_CRASH:
                bear_exit_streak += 1
                if dwell_days >= self.min_dwell_days and bear_exit_streak >= self.bear_exit_confirm_days:
                    state = cand
                    dwell_days = 0
                    bear_exit_streak = 0
                    switch_dates.append(dates[i])
                    last_reason = f"causal_switch_to_{cand.value}"
                else:
                    last_reason = f"causal_hold_{state.value}"
            else:
                bear_exit_streak = 0
                if cand != state and dwell_days >= self.min_dwell_days:
                    state = cand
                    dwell_days = 0
                    switch_dates.append(dates[i])
                    last_reason = f"causal_switch_to_{cand.value}"
                else:
                    last_reason = f"causal_hold_{state.value}"

        last_bar_date = dates[-1]
        cutoff_14d = last_bar_date - timedelta(days=14)
        cutoff_30d = last_bar_date - timedelta(days=30)
        switches_14d = sum(1 for d in switch_dates if d > cutoff_14d)
        switches_30d = sum(1 for d in switch_dates if d > cutoff_30d)

        diagnostics: Dict[str, Any] = {
            "closed_bars": n,
            "last_bar_date": last_bar_date.isoformat(),
            "dwell_days": dwell_days,
            "min_dwell_days": self.min_dwell_days,
            "switches_total": len(switch_dates),
            "switches_14d": switches_14d,
            "switches_30d": switches_30d,
            "rv20_ann_pct": round(last_rv20 * 100.0, 4) if last_rv20 is not None else None,
            "dd30_pct": round(last_dd30 * 100.0, 4) if last_dd30 is not None else None,
            "r30_pct": round(last_r30 * 100.0, 4) if last_r30 is not None else None,
            "ema_gap_pct": round(last_ema_gap * 100.0, 4) if last_ema_gap is not None else None,
            "fast_path_triggered": last_fast_path,
        }
        return self._build_decision(
            ts=ts,
            regime=state,
            reason=last_reason,
            diagnostics=diagnostics,
        )

    def _build_decision(
        self,
        *,
        ts: int,
        regime: RegimeState,
        reason: str,
        diagnostics: Dict[str, Any],
    ) -> AllocationDecision:
        active = self.routing_policy.active_for(regime)
        weights = self.routing_policy.weights_for(regime)
        lifecycles = {
            sid: (StrategyLifecycle.ACTIVE if sid in active else StrategyLifecycle.OFF)
            for sid in self.routing_policy.strategy_ids
        }
        probs = {
            RegimeState.NORMAL.value: 1.0 if regime == RegimeState.NORMAL else 0.0,
            RegimeState.TREND_BULL.value: 1.0 if regime == RegimeState.TREND_BULL else 0.0,
            RegimeState.RANGE_CHOP.value: 1.0 if regime == RegimeState.RANGE_CHOP else 0.0,
            RegimeState.BEAR_CRASH.value: 1.0 if regime == RegimeState.BEAR_CRASH else 0.0,
        }
        return AllocationDecision(
            as_of_ts=ts,
            regime=regime,
            active_strategies=active,
            weights=weights,
            lifecycles=lifecycles,
            regime_probs=probs,
            circuit_breaker_active=False,
            reason=reason,
            diagnostics=diagnostics,
        )


__all__ = [
    "BTC_STRATEGY_IDS",
    "BTC_ROUTED_CONS_WEIGHTS",
    "BTC_ROUTED_CONS_POLICY",
    "BTCCausalRegimeRouter",
]
