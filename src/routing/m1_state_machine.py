# -*- coding: utf-8 -*-
"""M1 Causal Multi-Scale State Machine Router (Slow Daily Hysteresis + Fast 4h Circuit Breaker).

Strict Design Compliance (v3.1):
- Slow daily layer calibrated ONLY on [2010-01-01, 2020-12-31] daily bars and frozen thereafter.
- Features: DD63, Z_trend = ln(C / EMA50) / (sigma_20 * sqrt(20)), ER20.
- BEAR_CRASH: enter on (DD63 <= Q15 & Z_trend <= Q15), exit on (DD63 >= Q25 & Z_trend >= Q25).
- 3-State TREND_BULL vs RANGE_CHOP:
    enter TREND_BULL on (ER20 >= Q55 & Z_trend >= Q50),
    exit to RANGE_CHOP on (ER20 <= Q45 | Z_trend < Q40).
- Fast 4h circuit breaker (pure statistical prior):
    Z_4h = ln(C_t / C_{t-6}) / (sigma_60(r_4h) * sqrt(6)) <= -2.5
    immediately enters BEAR_CRASH and locks a 6-bar 4h cooldown;
    after cooldown expires, exit requires BOTH slow daily exit hysteresis AND Z_4h > -1.0.
- Strict causality: daily bar D is observable only for decision_ts >= UTC 00:00 of (D + 1 day);
  4h bar b is observable only for decision_ts >= b.ts + 4h.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from exbacktest.models import Bar
from strategies.macro_regime_gate import DailyBar
from strategies.soxl_data import TF_MS

from .types import (
    ALL_STRATEGY_IDS,
    REGIME_ACTIVE_STRATEGIES,
    AllocationDecision,
    RegimeState,
    RoutingPolicy,
)

CALIB_START_DATE = date(2010, 1, 1)
CALIB_END_DATE = date(2020, 12, 31)


def _daily_observable_ts(bar_date: date) -> int:
    """UTC epoch ms at 00:00:00 of (bar_date + 1 day), when daily bar is strictly closed."""
    next_day = bar_date + timedelta(days=1)
    dt = datetime(next_day.year, next_day.month, next_day.day, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


@dataclass(frozen=True)
class _DailyFeaturePoint:
    bar_date: date
    observable_ts: int
    close: float
    dd63: Optional[float]
    z_trend: Optional[float]
    er20: Optional[float]


@dataclass(frozen=True)
class _Bar4hFeaturePoint:
    close_ts: int
    close: float
    z_4h: Optional[float]


def compute_causal_daily_features(bars: Sequence[DailyBar]) -> List[_DailyFeaturePoint]:
    """Compute strictly causal DD63, Z_trend, and ER20 over sorted daily bars."""
    if not bars:
        return []
    by_date: Dict[date, DailyBar] = {b.bar_date: b for b in bars}
    ordered = [by_date[d] for d in sorted(by_date.keys())]

    n = len(ordered)
    closes = np.array([float(b.close) for b in ordered], dtype=np.float64)
    highs = np.array([float(b.high) for b in ordered], dtype=np.float64)

    # Causal log returns
    log_rets = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if closes[i] > 0.0 and closes[i - 1] > 0.0:
            log_rets[i] = math.log(closes[i] / closes[i - 1])

    # Causal EMA50 (seeded at index 49 with SMA50)
    ema50 = np.full(n, np.nan, dtype=np.float64)
    alpha50 = 2.0 / 51.0
    if n >= 50:
        ema50[49] = float(np.mean(closes[:50]))
        for i in range(50, n):
            ema50[i] = alpha50 * closes[i] + (1.0 - alpha50) * ema50[i - 1]

    sqrt20 = math.sqrt(20.0)
    out: List[_DailyFeaturePoint] = []
    for i, bar in enumerate(ordered):
        c = float(closes[i])

        # DD63: close / rolling 63-day max high - 1
        dd63: Optional[float] = None
        if i >= 62:
            peak = float(np.max(highs[i - 62 : i + 1]))
            if peak > 0.0:
                dd63 = c / peak - 1.0

        # Z_trend = ln(C / EMA50) / (sigma_20 * sqrt(20))
        z_trend: Optional[float] = None
        if i >= 49 and not math.isnan(ema50[i]) and ema50[i] > 0.0 and c > 0.0 and i >= 20:
            window_rets = log_rets[i - 19 : i + 1]
            if not np.any(np.isnan(window_rets)):
                sigma20 = float(np.std(window_rets, ddof=1))
                denom = max(sigma20, 1e-8) * sqrt20
                z_trend = math.log(c / float(ema50[i])) / denom

        # ER20: Kaufman Efficiency Ratio over 20 days
        er20: Optional[float] = None
        if i >= 20:
            net_move = abs(closes[i] - closes[i - 20])
            path_len = float(np.sum(np.abs(np.diff(closes[i - 20 : i + 1]))))
            if path_len > 0.0:
                er20 = max(0.0, min(1.0, net_move / path_len))
            else:
                er20 = 0.0

        out.append(
            _DailyFeaturePoint(
                bar_date=bar.bar_date,
                observable_ts=_daily_observable_ts(bar.bar_date),
                close=c,
                dd63=dd63,
                z_trend=z_trend,
                er20=er20,
            )
        )
    return out


def compute_causal_4h_features(bars_4h: Sequence[Bar]) -> List[_Bar4hFeaturePoint]:
    """Compute strictly causal Z_4h = ln(C_t / C_{t-6}) / (sigma_60(r_4h) * sqrt(6))."""
    if not bars_4h:
        return []
    ordered = sorted((b for b in bars_4h if b.closed), key=lambda b: b.ts)
    # Deduplicate by ts keeping latest
    dedup: List[Bar] = []
    for b in ordered:
        if dedup and dedup[-1].ts == b.ts:
            dedup[-1] = b
        else:
            dedup.append(b)

    n = len(dedup)
    closes = np.array([float(b.close) for b in dedup], dtype=np.float64)
    log_rets = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if closes[i] > 0.0 and closes[i - 1] > 0.0:
            log_rets[i] = math.log(closes[i] / closes[i - 1])

    tf_4h_ms = TF_MS["4h"]
    sqrt6 = math.sqrt(6.0)
    out: List[_Bar4hFeaturePoint] = []
    for i, bar in enumerate(dedup):
        z_4h: Optional[float] = None
        if i >= 60 and closes[i] > 0.0 and closes[i - 6] > 0.0:
            win = log_rets[i - 59 : i + 1]
            if not np.any(np.isnan(win)):
                sigma60 = float(np.std(win, ddof=1))
                denom = max(sigma60, 1e-8) * sqrt6
                z_4h = math.log(closes[i] / closes[i - 6]) / denom
        out.append(
            _Bar4hFeaturePoint(
                close_ts=bar.ts + tf_4h_ms,
                close=float(closes[i]),
                z_4h=z_4h,
            )
        )
    return out


@dataclass(frozen=True)
class M1FrozenCalibration:
    """Frozen quantile thresholds calibrated strictly on [2010-01-01, 2020-12-31] daily bars."""

    calib_start: date
    calib_end: date
    sample_count: int
    q15_dd63: float
    q25_dd63: float
    q15_z_trend: float
    q25_z_trend: float
    q40_z_trend: float
    q50_z_trend: float
    q45_er20: float
    q55_er20: float
    perturb_pct: float = 0.0

    @classmethod
    def fit_frozen(
        cls,
        daily_bars: Sequence[DailyBar],
        *,
        calib_start: date = CALIB_START_DATE,
        calib_end: date = CALIB_END_DATE,
        perturb_pct: float = 0.0,
    ) -> "M1FrozenCalibration":
        """Calibrate and freeze daily quantiles strictly within [calib_start, calib_end]."""
        in_window = [
            b for b in daily_bars if calib_start <= b.bar_date <= calib_end
        ]
        feats = compute_causal_daily_features(in_window)
        dd63_vals = [f.dd63 for f in feats if f.dd63 is not None]
        zt_vals = [f.z_trend for f in feats if f.z_trend is not None]
        er_vals = [f.er20 for f in feats if f.er20 is not None]
        if len(dd63_vals) < 30 or len(zt_vals) < 30 or len(er_vals) < 30:
            raise ValueError(
                f"Insufficient calibration samples in [{calib_start}, {calib_end}]: "
                f"dd63={len(dd63_vals)}, z_trend={len(zt_vals)}, er20={len(er_vals)}"
            )

        scale = 1.0 + float(perturb_pct)

        def _q(arr: List[float], p: float) -> float:
            p_eff = max(0.01, min(0.99, p * scale))
            return float(np.quantile(arr, p_eff))

        return cls(
            calib_start=calib_start,
            calib_end=calib_end,
            sample_count=len(dd63_vals),
            q15_dd63=_q(dd63_vals, 0.15),
            q25_dd63=_q(dd63_vals, 0.25),
            q15_z_trend=_q(zt_vals, 0.15),
            q25_z_trend=_q(zt_vals, 0.25),
            q40_z_trend=_q(zt_vals, 0.40),
            q50_z_trend=_q(zt_vals, 0.50),
            q45_er20=_q(er_vals, 0.45),
            q55_er20=_q(er_vals, 0.55),
            perturb_pct=float(perturb_pct),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calib_start": self.calib_start.isoformat(),
            "calib_end": self.calib_end.isoformat(),
            "sample_count": self.sample_count,
            "q15_dd63": round(self.q15_dd63, 6),
            "q25_dd63": round(self.q25_dd63, 6),
            "q15_z_trend": round(self.q15_z_trend, 6),
            "q25_z_trend": round(self.q25_z_trend, 6),
            "q40_z_trend": round(self.q40_z_trend, 6),
            "q50_z_trend": round(self.q50_z_trend, 6),
            "q45_er20": round(self.q45_er20, 6),
            "q55_er20": round(self.q55_er20, 6),
            "perturb_pct": self.perturb_pct,
        }


class CausalM1Router:
    """Strictly causal 2-State or 3-State M1 regime router."""

    def __init__(
        self,
        daily_bars: Sequence[DailyBar],
        bars_4h: Sequence[Bar],
        *,
        calibration: Optional[M1FrozenCalibration] = None,
        n_states: int = 2,
        z4h_enter: float = -2.5,
        z4h_exit: float = -1.0,
        cooldown_4h_bars: int = 6,
        routing_policy: Optional[RoutingPolicy] = None,
    ) -> None:
        if n_states not in (2, 3):
            raise ValueError(f"n_states must be 2 or 3, got {n_states}")
        self.n_states = int(n_states)
        self.calibration = calibration or M1FrozenCalibration.fit_frozen(daily_bars)
        self.z4h_enter = float(z4h_enter)
        self.z4h_exit = float(z4h_exit)
        self.cooldown_4h_bars = int(cooldown_4h_bars)
        self.routing_policy: Optional[RoutingPolicy] = routing_policy

        self._daily_pts = compute_causal_daily_features(daily_bars)
        self._bar4h_pts = compute_causal_4h_features(bars_4h)

        # Merge events chronologically: (event_ts, kind_order, payload)
        # kind_order: 0 = daily close, 1 = 4h close (deterministic tie-breaking)
        events: List[Tuple[int, int, Any]] = []
        for dp in self._daily_pts:
            events.append((dp.observable_ts, 0, dp))
        for bp in self._bar4h_pts:
            events.append((bp.close_ts, 1, bp))
        events.sort(key=lambda x: (x[0], x[1]))
        self._events = events

        self.reset()

    def reset(self) -> None:
        """Reset causal state machine to initial state."""
        self._cursor: int = 0
        self._last_eval_ts: Optional[int] = None
        self._state: RegimeState = (
            RegimeState.NORMAL if self.n_states == 2 else RegimeState.RANGE_CHOP
        )
        self._cooldown_remaining: int = 0
        self._latest_daily: Optional[_DailyFeaturePoint] = None
        self._latest_4h: Optional[_Bar4hFeaturePoint] = None
        self._last_reason: str = "init"
        self._circuit_breaker_triggered: bool = False

    def _slow_bear_enter(self, dp: Optional[_DailyFeaturePoint]) -> bool:
        if dp is None or dp.dd63 is None or dp.z_trend is None:
            return False
        c = self.calibration
        return dp.dd63 <= c.q15_dd63 and dp.z_trend <= c.q15_z_trend

    def _slow_bear_exit(self, dp: Optional[_DailyFeaturePoint]) -> bool:
        if dp is None or dp.dd63 is None or dp.z_trend is None:
            return True
        c = self.calibration
        return dp.dd63 >= c.q25_dd63 and dp.z_trend >= c.q25_z_trend

    def _slow_trend_bull_enter(self, dp: Optional[_DailyFeaturePoint]) -> bool:
        if dp is None or dp.er20 is None or dp.z_trend is None:
            return False
        c = self.calibration
        return dp.er20 >= c.q55_er20 and dp.z_trend >= c.q50_z_trend

    def _slow_trend_bull_exit(self, dp: Optional[_DailyFeaturePoint]) -> bool:
        if dp is None or dp.er20 is None or dp.z_trend is None:
            return False
        c = self.calibration
        return dp.er20 <= c.q45_er20 or dp.z_trend < c.q40_z_trend

    def _non_bear_state_on_exit(self) -> RegimeState:
        if self.n_states == 2:
            return RegimeState.NORMAL
        if self._slow_trend_bull_enter(self._latest_daily):
            return RegimeState.TREND_BULL
        return RegimeState.RANGE_CHOP

    def _apply_daily_event(self, dp: _DailyFeaturePoint) -> None:
        self._latest_daily = dp
        if self._state == RegimeState.BEAR_CRASH:
            # Cannot exit during 4h cooldown; must also satisfy Z_4h > z4h_exit if 4h exists
            z4h_ok = (
                self._latest_4h is None
                or self._latest_4h.z_4h is None
                or self._latest_4h.z_4h > self.z4h_exit
            )
            if self._cooldown_remaining == 0 and self._slow_bear_exit(dp) and z4h_ok:
                self._state = self._non_bear_state_on_exit()
                self._circuit_breaker_triggered = False
                self._last_reason = "slow_daily_bear_exit"
            return

        # Currently non-bear
        if self._slow_bear_enter(dp):
            self._state = RegimeState.BEAR_CRASH
            self._last_reason = "slow_daily_bear_enter"
            return

        if self.n_states == 3:
            if self._state == RegimeState.RANGE_CHOP and self._slow_trend_bull_enter(dp):
                self._state = RegimeState.TREND_BULL
                self._last_reason = "slow_daily_trend_bull_enter"
            elif self._state == RegimeState.TREND_BULL and self._slow_trend_bull_exit(dp):
                self._state = RegimeState.RANGE_CHOP
                self._last_reason = "slow_daily_range_chop_exit"

    def _apply_4h_event(self, bp: _Bar4hFeaturePoint) -> None:
        self._latest_4h = bp
        z4 = bp.z_4h

        # Fast 4h circuit breaker trigger
        if z4 is not None and z4 <= self.z4h_enter:
            self._state = RegimeState.BEAR_CRASH
            self._cooldown_remaining = self.cooldown_4h_bars
            self._circuit_breaker_triggered = True
            self._last_reason = "fast_4h_circuit_breaker"
            return

        # Decrement cooldown on subsequent 4h bars
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        # If in BEAR_CRASH and cooldown just finished (or already 0), check exit condition
        if self._state == RegimeState.BEAR_CRASH and self._cooldown_remaining == 0:
            z4h_ok = z4 is None or z4 > self.z4h_exit
            if self._slow_bear_exit(self._latest_daily) and z4h_ok:
                self._state = self._non_bear_state_on_exit()
                self._circuit_breaker_triggered = False
                self._last_reason = "post_cooldown_bear_exit"

    def evaluate(self, decision_ts: int) -> AllocationDecision:
        """Advance causal state up to decision_ts and return the routing decision."""
        ts = int(decision_ts)
        if self._last_eval_ts is not None and ts < self._last_eval_ts:
            # Non-monotonic query: reset and replay cleanly up to ts
            self.reset()

        while self._cursor < len(self._events) and self._events[self._cursor][0] <= ts:
            _, kind, payload = self._events[self._cursor]
            if kind == 0:
                self._apply_daily_event(payload)
            else:
                self._apply_4h_event(payload)
            self._cursor += 1

        self._last_eval_ts = ts
        if self.routing_policy is not None:
            active = self.routing_policy.active_for(self._state)
            weights = self.routing_policy.weights_for(self._state)
        else:
            active = REGIME_ACTIVE_STRATEGIES[self._state]
            eq_w = 1.0 / len(active)
            weights = {sid: (eq_w if sid in active else 0.0) for sid in ALL_STRATEGY_IDS}

        dp = self._latest_daily
        bp = self._latest_4h
        return AllocationDecision(
            as_of_ts=ts,
            regime=self._state,
            active_strategies=active,
            weights=weights,
            circuit_breaker_active=self._cooldown_remaining > 0 or self._circuit_breaker_triggered,
            reason=self._last_reason,
            diagnostics={
                "daily_date": dp.bar_date.isoformat() if dp is not None else None,
                "dd63": dp.dd63 if dp is not None else None,
                "z_trend": dp.z_trend if dp is not None else None,
                "er20": dp.er20 if dp is not None else None,
                "z_4h": bp.z_4h if bp is not None else None,
                "cooldown_remaining": self._cooldown_remaining,
            },
        )


__all__ = [
    "CALIB_START_DATE",
    "CALIB_END_DATE",
    "M1FrozenCalibration",
    "CausalM1Router",
    "compute_causal_daily_features",
    "compute_causal_4h_features",
]
