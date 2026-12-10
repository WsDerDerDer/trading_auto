# -*- coding: utf-8 -*-
"""ETH Causal Armed-Standby 4-State Regime Router (v4.2).

Strictly causal daily-bar regime router designed for 24/7 ETH/USDT perpetual
contracts, aligned 1-to-1 with ``BTCCausalRegimeRouter``'s interface:
``__init__(*, daily_bars, ...)`` + ``evaluate(decision_ts: int) -> AllocationDecision``.

Locked specification (Stage 4B ``locked_params_final.json``):
  1. Strict causality: ``evaluate(decision_ts)`` filters strictly to closed
     daily bars with ``bar_date < utc_today(decision_ts)``.
  2. Exact 4-state machine (P0-2):
     - ``NORMAL`` ONLY during warmup (``nd < min_warmup_bars=35``); post-warmup
       NEVER transitions back to ``NORMAL``.
     - ``dwell_days += 1`` at the start of each daily bar.
     - Fast-path crash protection (0-day dwell):
       ``(dd30 <= -0.22 and rv20 >= 0.75) or (r1 <= -0.10)`` -> immediate
       ``BEAR_CRASH`` with ``dwell_days = 0`` on switch.
     - Normal regime candidates (inclusive ``>=`` / ``<=``):
       * ``ema_gap >= 0.02 and r30 >= 0.08`` -> ``TREND_BULL``
       * ``ema_gap <= -0.02 and r30 <= -0.08`` -> ``BEAR_CRASH``
       * all remaining post-warmup days -> ``RANGE_CHOP``
     - Hysteresis: ``if cand != state and dwell_days >= min_dwell_days (7):``
       ``state = cand; dwell_days = 0``.
  3. 60-day Shadow-Equity inverse-volatility base weights (``inv_vol_floor=0.005``,
     ``max_base_weight=0.30``) multiplied by Armed-Standby ``ETH_REGIME_TILT_MATRIX``
     and normalized to sum ``1.0`` (``ETH_TREND_A1 = 0.0`` in ``BEAR_CRASH``).
  4. 48-hour extreme volatility brake (``rv48 > 1.80``) capping
     ``diagnostics["gross_budget_multiplier"]`` from ``3.0`` down to ``1.0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from strategies.macro_regime_gate import DailyBar

from .types import (
    AllocationDecision,
    RegimeState,
    RoutingPolicy,
    StrategyLifecycle,
)

ETH_STRATEGY_IDS: Tuple[str, ...] = (
    "ETH_TREND_A1",
    "ETH_CRISIS_C1",
    "ETH_BEAR_C2",
    "ETH_FLOW_D1",
    "ETH_FUND_D2",
    "ETH_XASSET_E1",
    "ETH_SQUEEZE_F1",
)

ETH_REGIME_TILT_MATRIX: Dict[RegimeState, Dict[str, float]] = {
    RegimeState.NORMAL: {
        "ETH_TREND_A1": 1.0,
        "ETH_CRISIS_C1": 1.0,
        "ETH_BEAR_C2": 1.0,
        "ETH_FLOW_D1": 1.0,
        "ETH_FUND_D2": 1.0,
        "ETH_XASSET_E1": 1.0,
        "ETH_SQUEEZE_F1": 1.0,
    },
    RegimeState.TREND_BULL: {
        "ETH_TREND_A1": 1.25,
        "ETH_CRISIS_C1": 0.60,
        "ETH_BEAR_C2": 0.80,
        "ETH_FLOW_D1": 1.10,
        "ETH_FUND_D2": 1.00,
        "ETH_XASSET_E1": 1.20,
        "ETH_SQUEEZE_F1": 1.10,
    },
    RegimeState.RANGE_CHOP: {
        "ETH_TREND_A1": 0.85,
        "ETH_CRISIS_C1": 0.85,
        "ETH_BEAR_C2": 0.85,
        "ETH_FLOW_D1": 1.15,
        "ETH_FUND_D2": 1.25,
        "ETH_XASSET_E1": 1.15,
        "ETH_SQUEEZE_F1": 0.80,
    },
    RegimeState.BEAR_CRASH: {
        "ETH_TREND_A1": 0.00,
        "ETH_CRISIS_C1": 1.15,
        "ETH_BEAR_C2": 1.15,
        "ETH_FLOW_D1": 1.35,
        "ETH_FUND_D2": 1.15,
        "ETH_XASSET_E1": 1.00,
        "ETH_SQUEEZE_F1": 1.00,
    },
}

ETH_ROUTED_DEFAULT_WEIGHTS: Dict[RegimeState, Dict[str, float]] = {
    RegimeState.NORMAL: {
        "ETH_TREND_A1": 0.1430,
        "ETH_CRISIS_C1": 0.1430,
        "ETH_BEAR_C2": 0.1430,
        "ETH_FLOW_D1": 0.1430,
        "ETH_FUND_D2": 0.1430,
        "ETH_XASSET_E1": 0.1430,
        "ETH_SQUEEZE_F1": 0.1420,
    },
    RegimeState.TREND_BULL: {
        "ETH_TREND_A1": 0.1773,
        "ETH_CRISIS_C1": 0.0851,
        "ETH_BEAR_C2": 0.1135,
        "ETH_FLOW_D1": 0.1560,
        "ETH_FUND_D2": 0.1418,
        "ETH_XASSET_E1": 0.1702,
        "ETH_SQUEEZE_F1": 0.1561,
    },
    RegimeState.RANGE_CHOP: {
        "ETH_TREND_A1": 0.1232,
        "ETH_CRISIS_C1": 0.1232,
        "ETH_BEAR_C2": 0.1232,
        "ETH_FLOW_D1": 0.1667,
        "ETH_FUND_D2": 0.1812,
        "ETH_XASSET_E1": 0.1667,
        "ETH_SQUEEZE_F1": 0.1158,
    },
    RegimeState.BEAR_CRASH: {
        "ETH_TREND_A1": 0.0000,
        "ETH_CRISIS_C1": 0.1691,
        "ETH_BEAR_C2": 0.1691,
        "ETH_FLOW_D1": 0.1985,
        "ETH_FUND_D2": 0.1691,
        "ETH_XASSET_E1": 0.1471,
        "ETH_SQUEEZE_F1": 0.1471,
    },
}

ETH_ROUTED_DEFAULT_POLICY: RoutingPolicy = RoutingPolicy(
    strategy_ids=ETH_STRATEGY_IDS,
    regime_active_strategies={
        RegimeState.NORMAL: ETH_STRATEGY_IDS,
        RegimeState.TREND_BULL: ETH_STRATEGY_IDS,
        RegimeState.RANGE_CHOP: ETH_STRATEGY_IDS,
        RegimeState.BEAR_CRASH: (
            "ETH_CRISIS_C1",
            "ETH_BEAR_C2",
            "ETH_FLOW_D1",
            "ETH_FUND_D2",
            "ETH_XASSET_E1",
            "ETH_SQUEEZE_F1",
        ),
    },
    regime_target_weights=ETH_ROUTED_DEFAULT_WEIGHTS,
)


@dataclass(frozen=True)
class ETHRouterConfig:
    """Locked ETH 4-state causal router configuration (``locked_params_final.json``)."""

    min_dwell_days: int = 7
    min_warmup_bars: int = 35
    ema_fast_days: int = 20
    ema_slow_days: int = 60
    ema_gap_thresh: float = 0.02
    r30_thresh: float = 0.08
    fast_dd30_thresh: float = -0.22
    fast_rv20_thresh: float = 0.75
    fast_1d_drop_thresh: float = -0.10
    trading_days_per_year: int = 365
    inv_vol_lookback_days: int = 60
    inv_vol_floor: float = 0.005
    max_base_weight: float = 0.30
    active_gross_budget: float = 3.0
    warmup_gross_budget: float = 1.0
    extreme_rv48_thresh: float = 1.80
    extreme_rv48_cap: float = 1.0
    max_net_leverage: float = 2.50


def _utc_today(ts_ms: int) -> date:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).date()


class ETHCausalRegimeRouter:
    """Strictly causal 4-State Armed-Standby regime router for ETH/USDT perpetuals."""

    def __init__(
        self,
        *,
        daily_bars: Sequence[DailyBar],
        hourly_closes: Optional[Sequence[Tuple[int, float]]] = None,
        strategy_daily_returns: Optional[Mapping[str, Sequence[Tuple[date, float]]]] = None,
        config: Optional[ETHRouterConfig] = None,
        min_dwell_days: Optional[int] = None,
        trading_days_per_year: Optional[int] = None,
        routing_policy: Optional[RoutingPolicy] = None,
        min_warmup_bars: Optional[int] = None,
    ) -> None:
        base_cfg = config if config is not None else ETHRouterConfig()
        self.config = ETHRouterConfig(
            min_dwell_days=(
                max(1, int(min_dwell_days))
                if min_dwell_days is not None
                else max(1, int(base_cfg.min_dwell_days))
            ),
            min_warmup_bars=(
                max(31, int(min_warmup_bars))
                if min_warmup_bars is not None
                else max(31, int(base_cfg.min_warmup_bars))
            ),
            ema_fast_days=int(base_cfg.ema_fast_days),
            ema_slow_days=int(base_cfg.ema_slow_days),
            ema_gap_thresh=float(base_cfg.ema_gap_thresh),
            r30_thresh=float(base_cfg.r30_thresh),
            fast_dd30_thresh=float(base_cfg.fast_dd30_thresh),
            fast_rv20_thresh=float(base_cfg.fast_rv20_thresh),
            fast_1d_drop_thresh=float(base_cfg.fast_1d_drop_thresh),
            trading_days_per_year=(
                max(1, int(trading_days_per_year))
                if trading_days_per_year is not None
                else max(1, int(base_cfg.trading_days_per_year))
            ),
            inv_vol_lookback_days=max(2, int(base_cfg.inv_vol_lookback_days)),
            inv_vol_floor=float(base_cfg.inv_vol_floor),
            max_base_weight=float(base_cfg.max_base_weight),
            active_gross_budget=float(base_cfg.active_gross_budget),
            warmup_gross_budget=float(base_cfg.warmup_gross_budget),
            extreme_rv48_thresh=float(base_cfg.extreme_rv48_thresh),
            extreme_rv48_cap=float(base_cfg.extreme_rv48_cap),
            max_net_leverage=float(base_cfg.max_net_leverage),
        )
        self.min_dwell_days: int = self.config.min_dwell_days
        self.trading_days_per_year: int = self.config.trading_days_per_year
        self.min_warmup_bars: int = self.config.min_warmup_bars
        self.routing_policy: RoutingPolicy = (
            routing_policy if routing_policy is not None else ETH_ROUTED_DEFAULT_POLICY
        )

        by_date: Dict[date, DailyBar] = {}
        for bar in daily_bars or ():
            if bar is not None and getattr(bar, "close", 0.0) > 0:
                by_date[bar.bar_date] = bar
        self._daily_bars: List[DailyBar] = [by_date[d] for d in sorted(by_date.keys())]

        # Optional strictly causal 1h closes [(close_ts_ms, close_price), ...] for 48h rv48 brake
        self._hourly_closes: List[Tuple[int, float]] = []
        if hourly_closes:
            by_ts: Dict[int, float] = {}
            for ts_item, px_item in hourly_closes:
                px_f = float(px_item)
                if math.isfinite(px_f) and px_f > 0.0:
                    by_ts[int(ts_item)] = px_f
            self._hourly_closes = [(t, by_ts[t]) for t in sorted(by_ts.keys())]

        # Optional per-strategy daily shadow returns for 60d inverse-volatility base weights
        self._strategy_daily_returns: Dict[str, List[Tuple[date, float]]] = {}
        if strategy_daily_returns:
            for sid, rows in strategy_daily_returns.items():
                by_d: Dict[date, float] = {}
                for d_item, r_item in rows or ():
                    r_f = float(r_item)
                    if math.isfinite(r_f):
                        by_d[d_item] = r_f
                self._strategy_daily_returns[str(sid)] = [
                    (d, by_d[d]) for d in sorted(by_d.keys())
                ]

    def _compute_rv48(self, decision_ts: int) -> Optional[float]:
        """Compute strictly causal 48h annualized realized volatility from closed 1h bars."""
        if not self._hourly_closes:
            return None
        vis = [px for ts_ms, px in self._hourly_closes if ts_ms <= decision_ts]
        if len(vis) < 13:
            return None
        seg = np.array(vis[-49:], dtype=np.float64)
        log_rets = np.diff(np.log(np.maximum(seg, 1e-12)))
        if len(log_rets) < 12:
            return None
        return float(np.std(log_rets, ddof=1) * math.sqrt(8760.0))

    def _compute_base_weights(self, cutoff_date: date, strategy_ids: Sequence[str]) -> Dict[str, float]:
        """Compute 60-day Shadow-Equity inverse-volatility base weights (capped at 0.30)."""
        n_s = len(strategy_ids)
        if n_s == 0:
            return {}
        equal_w = 1.0 / float(n_s)
        if not self._strategy_daily_returns:
            return {sid: equal_w for sid in strategy_ids}

        lb = self.config.inv_vol_lookback_days
        floor = self.config.inv_vol_floor
        cap = self.config.max_base_weight

        raw_inv: Dict[str, float] = {}
        any_valid = False
        for sid in strategy_ids:
            series = self._strategy_daily_returns.get(sid)
            if not series:
                raw_inv[sid] = 1.0 / floor
                continue
            vis = [r for d, r in series if d < cutoff_date]
            if len(vis) < lb:
                # Warmup before 60d shadow history -> equal weights
                return {s: equal_w for s in strategy_ids}
            window = np.array(vis[-lb:], dtype=np.float64)
            std_val = float(np.std(window, ddof=1)) if len(window) > 1 else floor
            if not math.isfinite(std_val) or std_val < floor:
                std_val = floor
            raw_inv[sid] = 1.0 / std_val
            any_valid = True

        if not any_valid:
            return {sid: equal_w for sid in strategy_ids}

        tot = sum(raw_inv.values())
        if tot <= 1e-12:
            return {sid: equal_w for sid in strategy_ids}

        w = {sid: raw_inv[sid] / tot for sid in strategy_ids}
        # Apply single-strategy cap (0.30) and renormalize
        w = {sid: min(cap, val) for sid, val in w.items()}
        tot2 = sum(w.values())
        if tot2 <= 1e-12:
            return {sid: equal_w for sid in strategy_ids}
        return {sid: val / tot2 for sid, val in w.items()}

    def _compute_tilted_weights(
        self,
        regime: RegimeState,
        cutoff_date: date,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Combine 60d inverse-vol base weights with Armed-Standby regime tilt matrix."""
        sids = self.routing_policy.strategy_ids
        base_w = self._compute_base_weights(cutoff_date, sids)
        tilt_map = ETH_REGIME_TILT_MATRIX.get(regime, ETH_REGIME_TILT_MATRIX[RegimeState.NORMAL])

        tilted: Dict[str, float] = {}
        for sid in sids:
            tilt = float(tilt_map.get(sid, 1.0))
            tilted[sid] = max(0.0, float(base_w.get(sid, 0.0)) * tilt)

        total = sum(tilted.values())
        if total <= 1e-12:
            fallback = self.routing_policy.weights_for(regime)
            return base_w, fallback

        norm: Dict[str, float] = {}
        active_sids = [sid for sid in sids if tilted[sid] > 0.0]
        for sid in sids:
            norm[sid] = round(tilted[sid] / total, 6) if tilted[sid] > 0.0 else 0.0
        if active_sids:
            other_sum = sum(norm[sid] for sid in active_sids[:-1])
            norm[active_sids[-1]] = round(max(0.0, 1.0 - other_sum), 6)
        return base_w, norm

    def evaluate(self, decision_ts: int) -> AllocationDecision:
        """Deterministically evaluate causal ETH regime at ``decision_ts`` (ms UTC).

        Only closed daily bars with ``bar_date < utc_today(decision_ts)`` are
        visible, ensuring zero lookahead and identical state after any restart.
        """
        ts = int(decision_ts)
        cutoff_date = _utc_today(ts)
        visible: List[DailyBar] = [
            b for b in self._daily_bars if b.bar_date < cutoff_date
        ]
        rv48 = self._compute_rv48(ts)
        extreme_rv48_active = (
            rv48 is not None and rv48 > self.config.extreme_rv48_thresh
        )

        n = len(visible)
        if n == 0:
            base_w, weights = self._compute_tilted_weights(RegimeState.NORMAL, cutoff_date)
            return self._build_decision(
                ts=ts,
                regime=RegimeState.NORMAL,
                reason="warmup_no_closed_bars",
                weights=weights,
                diagnostics={
                    "closed_bars": 0,
                    "dwell_days": 0,
                    "min_dwell_days": self.min_dwell_days,
                    "switches_total": 0,
                    "switches_14d": 0,
                    "switches_30d": 0,
                    "rv20_ann_pct": None,
                    "rv48_ann_pct": round(rv48 * 100.0, 4) if rv48 is not None else None,
                    "extreme_rv48_active": extreme_rv48_active,
                    "gross_budget_multiplier": self.config.warmup_gross_budget,
                    "dd30_pct": None,
                    "r1_pct": None,
                    "r30_pct": None,
                    "ema_gap_pct": None,
                    "fast_path_triggered": False,
                    "base_weights": {k: round(v, 6) for k, v in base_w.items()},
                },
            )

        closes = np.array([float(b.close) for b in visible], dtype=np.float64)
        dates = [b.bar_date for b in visible]

        state = RegimeState.NORMAL
        dwell_days = 0
        ema_fast = float(closes[0])
        ema_slow = float(closes[0])
        alpha_fast = 2.0 / (float(self.config.ema_fast_days) + 1.0)
        alpha_slow = 2.0 / (float(self.config.ema_slow_days) + 1.0)

        switch_dates: List[date] = []
        last_rv20: Optional[float] = None
        last_dd30: Optional[float] = None
        last_r1: Optional[float] = None
        last_r30: Optional[float] = None
        last_ema_gap: Optional[float] = None
        last_fast_path: bool = False
        last_reason: str = "warmup_cold_start"

        ann_scale = math.sqrt(float(self.trading_days_per_year))

        for i in range(n):
            c = float(closes[i])
            if i > 0:
                ema_fast = alpha_fast * c + (1.0 - alpha_fast) * ema_fast
                ema_slow = alpha_slow * c + (1.0 - alpha_slow) * ema_slow
            dwell_days += 1
            nd = i + 1
            last_fast_path = False

            if nd < self.min_warmup_bars:
                last_reason = f"warmup_bars_{nd}_of_{self.min_warmup_bars}"
                continue

            px = c
            r1 = px / max(float(closes[i - 1]), 1e-12) - 1.0
            r30 = px / max(float(closes[i - 30]), 1e-12) - 1.0
            seg21 = closes[i - 20 : i + 1]
            rets20 = np.diff(seg21) / np.maximum(seg21[:-1], 1e-12)
            rv20 = float(np.std(rets20, ddof=1)) * ann_scale if len(rets20) > 1 else 0.0
            peak30 = float(np.max(closes[i - 29 : i + 1]))
            dd30 = px / max(peak30, 1e-12) - 1.0
            ema_gap = (ema_fast - ema_slow) / max(ema_slow, 1e-12)

            last_rv20 = rv20
            last_dd30 = dd30
            last_r1 = r1
            last_r30 = r30
            last_ema_gap = ema_gap

            # Fast-path crash protection (0-day dwell delay)
            if (
                dd30 <= self.config.fast_dd30_thresh
                and rv20 >= self.config.fast_rv20_thresh
            ) or (r1 <= self.config.fast_1d_drop_thresh):
                last_fast_path = True
                if state != RegimeState.BEAR_CRASH:
                    state = RegimeState.BEAR_CRASH
                    dwell_days = 0
                    switch_dates.append(dates[i])
                    last_reason = "fast_path_crash_switch"
                else:
                    last_reason = "fast_path_crash_hold"
                continue

            # Post-warmup regime candidates (inclusive >= / <=, never returns to NORMAL)
            if ema_gap >= self.config.ema_gap_thresh and r30 >= self.config.r30_thresh:
                cand = RegimeState.TREND_BULL
            elif ema_gap <= -self.config.ema_gap_thresh and r30 <= -self.config.r30_thresh:
                cand = RegimeState.BEAR_CRASH
            else:
                cand = RegimeState.RANGE_CHOP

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

        base_w, weights = self._compute_tilted_weights(state, cutoff_date)
        gross_budget = (
            self.config.warmup_gross_budget
            if state == RegimeState.NORMAL
            else self.config.active_gross_budget
        )
        if extreme_rv48_active:
            gross_budget = min(gross_budget, self.config.extreme_rv48_cap)

        diagnostics: Dict[str, Any] = {
            "closed_bars": n,
            "last_bar_date": last_bar_date.isoformat(),
            "dwell_days": dwell_days,
            "min_dwell_days": self.min_dwell_days,
            "switches_total": len(switch_dates),
            "switches_14d": switches_14d,
            "switches_30d": switches_30d,
            "rv20_ann_pct": round(last_rv20 * 100.0, 4) if last_rv20 is not None else None,
            "rv48_ann_pct": round(rv48 * 100.0, 4) if rv48 is not None else None,
            "extreme_rv48_active": extreme_rv48_active,
            "gross_budget_multiplier": round(float(gross_budget), 4),
            "dd30_pct": round(last_dd30 * 100.0, 4) if last_dd30 is not None else None,
            "r1_pct": round(last_r1 * 100.0, 4) if last_r1 is not None else None,
            "r30_pct": round(last_r30 * 100.0, 4) if last_r30 is not None else None,
            "ema_gap_pct": round(last_ema_gap * 100.0, 4) if last_ema_gap is not None else None,
            "fast_path_triggered": last_fast_path,
            "base_weights": {k: round(v, 6) for k, v in base_w.items()},
        }
        return self._build_decision(
            ts=ts,
            regime=state,
            reason=last_reason,
            weights=weights,
            diagnostics=diagnostics,
        )

    def _build_decision(
        self,
        *,
        ts: int,
        regime: RegimeState,
        reason: str,
        weights: Dict[str, float],
        diagnostics: Dict[str, Any],
    ) -> AllocationDecision:
        active = tuple(
            sid
            for sid in self.routing_policy.strategy_ids
            if float(weights.get(sid, 0.0)) > 0.0
        )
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
            regime=regime,
            regime_probs=probs,
            active_strategies=active,
            weights=weights,
            lifecycles=lifecycles,
            reason=reason,
            as_of_ts=ts,
            diagnostics=diagnostics,
        )


__all__ = [
    "ETH_STRATEGY_IDS",
    "ETH_REGIME_TILT_MATRIX",
    "ETH_ROUTED_DEFAULT_WEIGHTS",
    "ETH_ROUTED_DEFAULT_POLICY",
    "ETHRouterConfig",
    "ETHCausalRegimeRouter",
]
