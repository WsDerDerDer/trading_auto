# -*- coding: utf-8 -*-
"""v4.3 SOXL Directional 3-Regime Causal Router (``Dir_V1_CloseGtEMA50``).

Combines:
1. Causal 2-State Expanding HMM (:class:`~routing.m2_causal_hmm.CausalExpandingHMMRouter`)
   for volatility/crash detection (``NORMAL`` vs ``BEAR_CRASH``).
2. Frozen 2010-2020 M1 ``ER20`` / ``Z_trend`` hysteresis filter on ``NORMAL``
   to separate ``TREND_BULL`` from ``RANGE_CHOP`` (cash-preserving chop avoidance).
3. Strictly causal daily trend-direction liberation (observable at ``bar_date + 1d
   00:00 UTC``): when the 2-State HMM flags ``BEAR_CRASH`` solely due to elevated
   volatility while ``daily close > EMA50`` AND ``daily EMA20 > EMA50``, liberates
   those High-Vol Bull days to ``TREND_BULL``.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any, List, Optional, Sequence, Tuple

from routing.m1_state_machine import M1FrozenCalibration, compute_causal_daily_features
from routing.m2_causal_hmm import CausalExpandingHMMRouter
from routing.types import AllocationDecision, RegimeState, RoutingPolicy
from strategies.macro_regime_gate import DailyBar

__all__ = [
    "SOXL_FROZEN_2010_2020_M1_CALIBRATION",
    "default_soxl_v43_routing_policy",
    "SOXLDirectionalRegimeRouter",
]

# Official SOXL daily M1 quantiles frozen strictly on [2010-01-01, 2020-12-31] (2,661 samples).
# Used as a zero-look-ahead prior whenever 2010-2020 seed history is unavailable and no
# sufficient pre-OOS calibration window exists.
SOXL_FROZEN_2010_2020_M1_CALIBRATION = M1FrozenCalibration(
    calib_start=date(2010, 1, 1),
    calib_end=date(2020, 12, 31),
    sample_count=2661,
    q15_dd63=-0.3482590650691032,
    q25_dd63=-0.25444837204442605,
    q15_z_trend=-0.5313946082656305,
    q25_z_trend=-0.2497495610130881,
    q40_z_trend=0.08180611691720302,
    q50_z_trend=0.2932565779630256,
    q45_er20=0.18486660264604265,
    q55_er20=0.22936003334498756,
    perturb_pct=0.0,
)


def _obs_ts_for_daily_bar(bar_date: date) -> int:
    """Strictly causal observability timestamp: ``(bar_date + 1 day) 00:00:00 UTC``."""
    dt = datetime.combine(bar_date + timedelta(days=1), time(0, 0), tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def default_soxl_v43_routing_policy() -> RoutingPolicy:
    """Frozen v4.3 SOXL champion routing policy (``0_DirV1_Base``).

    - ``TREND_BULL``: ``RBOT 0.50 + BMOM_B2 0.50``
    - ``RANGE_CHOP``: ``0.00`` (strict cash preservation)
    - ``BEAR_CRASH``: ``RBOT 0.50 + BBSS_C1 0.50``
    - ``NORMAL``: ``RBOT 0.50`` (defensive fallback)
    """
    return RoutingPolicy(
        strategy_ids=("RBOT", "BMOM_B2", "BBSS_C1"),
        regime_active_strategies={
            RegimeState.TREND_BULL: ("RBOT", "BMOM_B2"),
            RegimeState.RANGE_CHOP: (),
            RegimeState.BEAR_CRASH: ("RBOT", "BBSS_C1"),
            RegimeState.NORMAL: ("RBOT",),
        },
        regime_target_weights={
            RegimeState.TREND_BULL: {"RBOT": 0.50, "BMOM_B2": 0.50, "BBSS_C1": 0.00},
            RegimeState.RANGE_CHOP: {"RBOT": 0.00, "BMOM_B2": 0.00, "BBSS_C1": 0.00},
            RegimeState.BEAR_CRASH: {"RBOT": 0.50, "BMOM_B2": 0.00, "BBSS_C1": 0.50},
            RegimeState.NORMAL: {"RBOT": 0.50, "BMOM_B2": 0.00, "BBSS_C1": 0.00},
        },
    )


class SOXLDirectionalRegimeRouter:
    """Production ``Dir_V1_CloseGtEMA50`` causal router for SOXL perpetuals."""

    def __init__(
        self,
        daily_bars: Sequence[DailyBar],
        *,
        oos_start_ts: Optional[int] = None,
        trading_days_per_year: int = 252,
        routing_policy: Optional[RoutingPolicy] = None,
        m1_calibration: Optional[M1FrozenCalibration] = None,
        hmm_router: Optional[CausalExpandingHMMRouter] = None,
        liberation_confirm_days: int = 2,
        liberation_ema50_band_pct: float = 0.0,
    ) -> None:
        self._daily_bars: List[DailyBar] = sorted(
            list(daily_bars), key=lambda b: b.bar_date
        )
        self.policy: RoutingPolicy = (
            routing_policy
            if routing_policy is not None
            else default_soxl_v43_routing_policy()
        )
        self.hmm_2s: CausalExpandingHMMRouter = (
            hmm_router
            if hmm_router is not None
            else CausalExpandingHMMRouter(
                timeframe="1d",
                daily_bars=self._daily_bars,
                n_states=2,
                use_hysteresis=True,
                oos_start_ts=oos_start_ts,
                trading_days_per_year=trading_days_per_year,
                routing_policy=self.policy,
            )
        )
        if m1_calibration is not None:
            self.calib = m1_calibration
        else:
            try:
                self.calib = M1FrozenCalibration.fit_frozen(self._daily_bars)
            except ValueError:
                # Strictly causal fallback when 2010-2020 seed history is absent:
                # 1) If oos_start_ts is set, fit ONLY on bars strictly before oos_start_date.
                # 2) Otherwise (or if pre-OOS samples < 30), use the frozen 2010-2020 SOXL prior
                #    so future bars can NEVER leak into M1 quantile calibration (P1-1).
                fitted_pre_oos: Optional[M1FrozenCalibration] = None
                if oos_start_ts is not None and self._daily_bars:
                    causal_end = (
                        datetime.fromtimestamp(oos_start_ts / 1000.0, tz=timezone.utc).date()
                        - timedelta(days=1)
                    )
                    if self._daily_bars[0].bar_date <= causal_end:
                        try:
                            fitted_pre_oos = M1FrozenCalibration.fit_frozen(
                                self._daily_bars,
                                calib_start=self._daily_bars[0].bar_date,
                                calib_end=causal_end,
                            )
                        except ValueError:
                            fitted_pre_oos = None
                self.calib = (
                    fitted_pre_oos
                    if fitted_pre_oos is not None
                    else SOXL_FROZEN_2010_2020_M1_CALIBRATION
                )
        self._daily_pts = compute_causal_daily_features(self._daily_bars)

        # Precompute strictly causal daily EMA20 & EMA50 aligned to daily_bars
        closes = [float(b.close) for b in self._daily_bars]
        ema20: List[float] = []
        ema50: List[float] = []
        a20, a50 = 2.0 / 21.0, 2.0 / 51.0
        for i, c in enumerate(closes):
            if i == 0:
                ema20.append(c)
                ema50.append(c)
            else:
                ema20.append(a20 * c + (1.0 - a20) * ema20[-1])
                ema50.append(a50 * c + (1.0 - a50) * ema50[-1])

        self.liberation_confirm_days: int = max(1, int(liberation_confirm_days))
        self.liberation_ema50_band_pct: float = max(0.0, float(liberation_ema50_band_pct))
        self._ema_pts: List[Tuple[int, float, float, float]] = [
            (_obs_ts_for_daily_bar(b.bar_date), closes[i], ema20[i], ema50[i])
            for i, b in enumerate(self._daily_bars)
        ]
        self.reset()

    def reset(self) -> None:
        self.hmm_2s.reset()
        self._m1_cursor: int = 0
        self._ema_cursor: int = 0
        self._non_bear_state: RegimeState = RegimeState.RANGE_CHOP
        self._last_ts: Optional[int] = None
        self._cur_close: Optional[float] = None
        self._cur_ema20: Optional[float] = None
        self._cur_ema50: Optional[float] = None
        self._high_vol_bull_streak: int = 0

    def _advance(self, ts: int) -> None:
        c = self.calib
        while (
            self._m1_cursor < len(self._daily_pts)
            and self._daily_pts[self._m1_cursor].observable_ts <= ts
        ):
            dp = self._daily_pts[self._m1_cursor]
            if dp.er20 is not None and dp.z_trend is not None:
                if self._non_bear_state == RegimeState.RANGE_CHOP:
                    if dp.er20 >= c.q55_er20 and dp.z_trend >= c.q50_z_trend:
                        self._non_bear_state = RegimeState.TREND_BULL
                else:
                    if dp.er20 <= c.q45_er20 or dp.z_trend < c.q40_z_trend:
                        self._non_bear_state = RegimeState.RANGE_CHOP
            self._m1_cursor += 1

        while (
            self._ema_cursor < len(self._ema_pts)
            and self._ema_pts[self._ema_cursor][0] <= ts
        ):
            _, cl, e20, e50 = self._ema_pts[self._ema_cursor]
            self._cur_close = cl
            self._cur_ema20 = e20
            self._cur_ema50 = e50
            if cl > e50 * (1.0 + self.liberation_ema50_band_pct) and e20 > e50:
                self._high_vol_bull_streak += 1
            else:
                self._high_vol_bull_streak = 0
            self._ema_cursor += 1

    def evaluate(self, as_of_ts: int) -> AllocationDecision:
        ts = int(as_of_ts)
        if self._last_ts is not None and ts < self._last_ts:
            self.reset()
        self._last_ts = ts
        self._advance(ts)
        dec2 = self.hmm_2s.evaluate(ts)

        cl, e20, e50 = self._cur_close, self._cur_ema20, self._cur_ema50
        has_ema = cl is not None and e20 is not None and e50 is not None
        liberated_high_vol_bull = False

        if dec2.regime == RegimeState.BEAR_CRASH:
            state = RegimeState.BEAR_CRASH
            if has_ema and self._high_vol_bull_streak >= self.liberation_confirm_days:
                state = RegimeState.TREND_BULL
                liberated_high_vol_bull = True
        else:
            state = self._non_bear_state

        diag: dict[str, Any] = dict(dec2.diagnostics or {})
        diag.update(
            {
                "hmm_2state_regime": dec2.regime.value,
                "liberated_high_vol_bull": liberated_high_vol_bull,
                "high_vol_bull_streak": int(self._high_vol_bull_streak),
                "liberation_confirm_days": int(self.liberation_confirm_days),
                "daily_close": round(cl, 4) if cl is not None else None,
                "daily_ema20": round(e20, 4) if e20 is not None else None,
                "daily_ema50": round(e50, 4) if e50 is not None else None,
            }
        )

        return AllocationDecision(
            as_of_ts=ts,
            regime=state,
            active_strategies=self.policy.active_for(state),
            weights=self.policy.weights_for(state),
            regime_probs=dict(dec2.regime_probs or {}),
            circuit_breaker_active=dec2.circuit_breaker_active,
            reason=f"Dir_V1_CloseGtEMA50_{state.value}",
            diagnostics=diag,
        )
