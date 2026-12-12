# -*- coding: utf-8 -*-
"""ETH Causal 4-State Regime Router (v4.5 / ETH_2.5X / ETH_ROUTED_ACD).

Strictly causal daily-bar regime router designed for 24/7 ETH/USDT perpetual
contracts, aligned 1-to-1 with ``BTCCausalRegimeRouter``'s interface:
``__init__(*, daily_bars, ...)`` + ``evaluate(decision_ts: int) -> AllocationDecision``.

Key guarantees:
  1. Strict causality: ``evaluate(decision_ts)`` filters strictly to closed
     daily bars with ``bar_date < utc_today(decision_ts)``.
  2. Deterministic restart recovery: replays EMA20/EMA60, 30d return/drawdown,
     20d/60d realized volatility (365-day annualization), 0-day fast-path crash
     trigger (``dd30 <= -25%`` AND ``(rv20 >= 85% OR rv20/rv60 >= 1.30)``),
     and ``min_dwell_days=7`` hysteresis from the filtered daily bar history on
     every evaluation.
  3. Armed-Standby Soft Tilting (``ETH_ROUTED_ACD``): keeps all 3 orthogonal ETH
     strategies (``ETH_A1_KELT_ASYM``, ``ETH_TRACK_C_CRASH_SHORT``,
     ``TRACK_D_ETH_OFI_FUND``) active across all regimes with regime-tilted
     target weights (``45/15/40``, ``10/50/40``, ``25/15/60``, ``33/33/34``).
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

ETH_STRATEGY_IDS: Tuple[str, ...] = (
    "ETH_A1_KELT_ASYM",
    "ETH_TRACK_C_CRASH_SHORT",
    "TRACK_D_ETH_OFI_FUND",
)

ETH_ROUTED_ACD_WEIGHTS: Dict[RegimeState, Dict[str, float]] = {
    RegimeState.TREND_BULL: {
        "ETH_A1_KELT_ASYM": 0.45,
        "ETH_TRACK_C_CRASH_SHORT": 0.15,
        "TRACK_D_ETH_OFI_FUND": 0.40,
    },
    RegimeState.BEAR_CRASH: {
        "ETH_A1_KELT_ASYM": 0.10,
        "ETH_TRACK_C_CRASH_SHORT": 0.50,
        "TRACK_D_ETH_OFI_FUND": 0.40,
    },
    RegimeState.RANGE_CHOP: {
        "ETH_A1_KELT_ASYM": 0.25,
        "ETH_TRACK_C_CRASH_SHORT": 0.15,
        "TRACK_D_ETH_OFI_FUND": 0.60,
    },
    RegimeState.NORMAL: {
        "ETH_A1_KELT_ASYM": 0.33,
        "ETH_TRACK_C_CRASH_SHORT": 0.33,
        "TRACK_D_ETH_OFI_FUND": 0.34,
    },
}

ETH_ROUTED_ACD_POLICY: RoutingPolicy = RoutingPolicy(
    strategy_ids=ETH_STRATEGY_IDS,
    regime_active_strategies={
        RegimeState.TREND_BULL: ETH_STRATEGY_IDS,
        RegimeState.BEAR_CRASH: ETH_STRATEGY_IDS,
        RegimeState.RANGE_CHOP: ETH_STRATEGY_IDS,
        RegimeState.NORMAL: ETH_STRATEGY_IDS,
    },
    regime_target_weights=ETH_ROUTED_ACD_WEIGHTS,
)


def _utc_today(ts_ms: int) -> date:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).date()


class ETHCausalRegimeRouter:
    """Strictly causal 4-State regime router for ETH perpetuals (``ETH_ROUTED_ACD``)."""

    def __init__(
        self,
        *,
        daily_bars: Sequence[DailyBar],
        min_dwell_days: int = 7,
        trading_days_per_year: int = 365,
        routing_policy: Optional[RoutingPolicy] = None,
        min_warmup_bars: int = 61,
        ema_gap_thr: float = 0.025,
        r30_thr: float = 0.08,
        crash_dd30: float = -0.25,
        crash_rv20: float = 0.85,
        crash_vol_ratio: float = 1.30,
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
            routing_policy if routing_policy is not None else ETH_ROUTED_ACD_POLICY
        )
        self.min_warmup_bars: int = max(31, int(min_warmup_bars))
        self.ema_gap_thr: float = float(ema_gap_thr)
        self.r30_thr: float = float(r30_thr)
        self.crash_dd30: float = float(crash_dd30)
        self.crash_rv20: float = float(crash_rv20)
        self.crash_vol_ratio: float = float(crash_vol_ratio)
        self.fast_path_min_bars: int = max(21, int(fast_path_min_bars))
        self.bear_exit_confirm_days: int = max(1, int(bear_exit_confirm_days))

    def evaluate(self, decision_ts: int) -> AllocationDecision:
        """Deterministically evaluate causal regime at ``decision_ts`` (ms UTC)."""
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
                    "rv60_ann_pct": None,
                    "vol_ratio": None,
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
        last_rv60: Optional[float] = None
        last_vol_ratio: Optional[float] = None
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
                    seg61 = closes[max(0, i - 60) : i + 1]
                    rets60 = np.diff(seg61) / np.maximum(seg61[:-1], 1e-12)
                    rv60 = float(np.std(rets60, ddof=1)) * ann_scale if len(rets60) > 1 else rv20
                    vol_ratio = rv20 / max(rv60, 1e-6)
                    peak30 = float(np.max(closes[max(0, i - 29) : i + 1]))
                    dd30 = px / max(peak30, 1e-12) - 1.0
                    last_rv20 = rv20
                    last_rv60 = rv60
                    last_vol_ratio = vol_ratio
                    last_dd30 = dd30
                    if dd30 <= self.crash_dd30 and (rv20 >= self.crash_rv20 or vol_ratio >= self.crash_vol_ratio):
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

            seg61 = closes[max(0, i - 60) : i + 1]
            rets60 = np.diff(seg61) / np.maximum(seg61[:-1], 1e-12)
            rv60 = float(np.std(rets60, ddof=1)) * ann_scale if len(rets60) > 1 else rv20
            vol_ratio = rv20 / max(rv60, 1e-6)

            peak30 = float(np.max(closes[i - 29 : i + 1]))
            dd30 = px / max(peak30, 1e-12) - 1.0
            ema_gap = (ema20 - ema60) / max(ema60, 1e-12)

            last_rv20 = rv20
            last_rv60 = rv60
            last_vol_ratio = vol_ratio
            last_dd30 = dd30
            last_r30 = r30
            last_ema_gap = ema_gap

            # 0-day fast-path crash protection (P1-08: reset dwell_days on sustained hits)
            if dd30 <= self.crash_dd30 and (rv20 >= self.crash_rv20 or vol_ratio >= self.crash_vol_ratio):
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

            if ema_gap >= self.ema_gap_thr and r30 >= self.r30_thr:
                cand = RegimeState.TREND_BULL
            elif ema_gap <= -self.ema_gap_thr and r30 <= -self.r30_thr:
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
            "rv60_ann_pct": round(last_rv60 * 100.0, 4) if last_rv60 is not None else None,
            "vol_ratio": round(last_vol_ratio, 4) if last_vol_ratio is not None else None,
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
    "ETH_STRATEGY_IDS",
    "ETH_ROUTED_ACD_WEIGHTS",
    "ETH_ROUTED_ACD_POLICY",
    "ETHCausalRegimeRouter",
]
