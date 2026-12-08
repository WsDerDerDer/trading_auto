# -*- coding: utf-8 -*-
"""Slow Daily Macro Regime Gate (Zero-Lookahead, Zero Fitted Parameters, Stateless).

Uses strictly closed daily bars of native unleveraged semiconductor index ``SOXX``
(fallback: ``SOXL``) and optional ``QQQ``/``SPY`` diagnostics.
Strict causality: ONLY bars with ``bar_date < current_utc_date`` are visible.
No double-shrinkage: enabled strategies run at 1.0x sub-account capital; disabled at 0.0x.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple


class MacroRegime(str, Enum):
    BULL = "BULL"
    BEAR = "BEAR"
    NEUTRAL = "NEUTRAL"


@dataclass(frozen=True)
class DailyBar:
    """Strictly closed daily OHLCV bar indexed by trading date (YYYY-MM-DD)."""

    bar_date: date
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class MacroGateConfig:
    """Fixed physical parameters (textbook slow trend & drawdown thresholds, 0 ML fitting)."""

    ema_fast: int = 50
    ema_slow: int = 200
    drawdown_window: int = 60
    momentum_window: int = 20
    # Native 1x SOXX drawdown threshold (-15%). If degraded to 3x SOXL, use -35%.
    bear_dd60_threshold_soxx: float = -0.15
    bear_dd60_threshold_soxl: float = -0.35
    # Whether BBSS is allowed in NEUTRAL transitional regimes (default False: off).
    bbss_in_neutral: bool = False
    # Never force-close open positions by default (natural SL/TP exit).
    close_bbss_on_gate_off: bool = False


@dataclass(frozen=True)
class MacroGateDecision:
    """Stateless routing decision for a given UTC date."""

    as_of_utc_date: date
    source_symbol: str
    last_closed_bar_date: Optional[date]
    regime: MacroRegime
    rbot_weight: float
    dmrr_weight: float
    bbss_weight: float
    dmrr_macro_regime: Optional[str]
    close_bbss_on_gate_off: bool
    reason: str
    diagnostics: Dict[str, Optional[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class _CausalDailyPoint:
    bar_date: date
    close: float
    ema_fast: Optional[float]
    ema_slow: Optional[float]
    dd_window: Optional[float]
    mom_window: Optional[float]


def _normalize_utc_date(ts: date | datetime | int) -> date:
    if isinstance(ts, int):
        return datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).date()
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            raise ValueError("current_utc_date datetime must be timezone-aware (UTC).")
        return ts.astimezone(timezone.utc).date()
    return ts


def _compute_causal_series(
    bars: Sequence[DailyBar],
    cfg: MacroGateConfig,
) -> List[_CausalDailyPoint]:
    if not bars:
        return []
    by_date: Dict[date, DailyBar] = {b.bar_date: b for b in bars}
    ordered = [by_date[d] for d in sorted(by_date.keys())]

    alpha_fast = 2.0 / (cfg.ema_fast + 1.0)
    alpha_slow = 2.0 / (cfg.ema_slow + 1.0)

    ema_fast: Optional[float] = None
    ema_slow: Optional[float] = None
    closes: List[float] = []
    highs: List[float] = []
    points: List[_CausalDailyPoint] = []

    for i, bar in enumerate(ordered):
        c = float(bar.close)
        h = float(bar.high)
        closes.append(c)
        highs.append(h)

        if i + 1 == cfg.ema_fast:
            ema_fast = sum(closes[-cfg.ema_fast :]) / cfg.ema_fast
        elif i + 1 > cfg.ema_fast and ema_fast is not None:
            ema_fast = alpha_fast * c + (1.0 - alpha_fast) * ema_fast

        if i + 1 == cfg.ema_slow:
            ema_slow = sum(closes[-cfg.ema_slow :]) / cfg.ema_slow
        elif i + 1 > cfg.ema_slow and ema_slow is not None:
            ema_slow = alpha_slow * c + (1.0 - alpha_slow) * ema_slow

        if i + 1 >= cfg.drawdown_window:
            peak_h = max(highs[i + 1 - cfg.drawdown_window : i + 1])
            dd = (c / peak_h - 1.0) if peak_h > 0.0 else None
        else:
            dd = None

        if i >= cfg.momentum_window and closes[i - cfg.momentum_window] > 0.0:
            mom = c / closes[i - cfg.momentum_window] - 1.0
        else:
            mom = None

        points.append(
            _CausalDailyPoint(
                bar_date=bar.bar_date,
                close=c,
                ema_fast=ema_fast,
                ema_slow=ema_slow,
                dd_window=dd,
                mom_window=mom,
            )
        )
    return points


class DailySeriesIndex:
    """Pre-indexed causal daily series enforcing ``bar_date < current_utc_date``."""

    def __init__(self, symbol: str, bars: Sequence[DailyBar], config: MacroGateConfig) -> None:
        self.symbol = symbol.upper()
        self.config = config
        self._points: Tuple[_CausalDailyPoint, ...] = tuple(_compute_causal_series(bars, config))
        self._dates: Tuple[date, ...] = tuple(p.bar_date for p in self._points)

    def latest_strictly_before(self, current_utc_date: date | datetime | int) -> Optional[_CausalDailyPoint]:
        d = _normalize_utc_date(current_utc_date)
        idx = bisect_left(self._dates, d) - 1
        if idx < 0:
            return None
        pt = self._points[idx]
        assert pt.bar_date < d, f"Causality violation: {pt.bar_date} >= {d}"
        return pt


class MacroRegimeGate:
    """100% stateless slow daily bull/bear regime gate."""

    def __init__(
        self,
        soxx_daily: Optional[Sequence[DailyBar]] = None,
        soxl_daily: Optional[Sequence[DailyBar]] = None,
        qqq_daily: Optional[Sequence[DailyBar]] = None,
        spy_daily: Optional[Sequence[DailyBar]] = None,
        config: Optional[MacroGateConfig] = None,
    ) -> None:
        self.config = config or MacroGateConfig()
        self._soxx = DailySeriesIndex("SOXX", soxx_daily, self.config) if soxx_daily else None
        self._soxl = DailySeriesIndex("SOXL", soxl_daily, self.config) if soxl_daily else None
        self._qqq = DailySeriesIndex("QQQ", qqq_daily, self.config) if qqq_daily else None
        self._spy = DailySeriesIndex("SPY", spy_daily, self.config) if spy_daily else None
        if self._soxx is None and self._soxl is None:
            raise ValueError("MacroRegimeGate requires at least soxx_daily or soxl_daily.")

    def evaluate(self, current_utc_date: date | datetime | int) -> MacroGateDecision:
        d = _normalize_utc_date(current_utc_date)
        primary_idx = self._soxx
        pt = primary_idx.latest_strictly_before(d) if primary_idx is not None else None
        is_degraded_soxl = False

        if pt is None or pt.ema_slow is None:
            if self._soxl is not None:
                fallback_pt = self._soxl.latest_strictly_before(d)
                if fallback_pt is not None and fallback_pt.ema_slow is not None:
                    primary_idx = self._soxl
                    pt = fallback_pt
                    is_degraded_soxl = True

        source_symbol = primary_idx.symbol if primary_idx is not None else "NONE"
        diag: Dict[str, Optional[float]] = {}

        if pt is None or pt.ema_fast is None or pt.ema_slow is None:
            return MacroGateDecision(
                as_of_utc_date=d,
                source_symbol=source_symbol,
                last_closed_bar_date=pt.bar_date if pt else None,
                regime=MacroRegime.NEUTRAL,
                rbot_weight=1.0,
                dmrr_weight=1.0,
                bbss_weight=1.0 if self.config.bbss_in_neutral else 0.0,
                dmrr_macro_regime=None,
                close_bbss_on_gate_off=self.config.close_bbss_on_gate_off,
                reason="insufficient_warmup",
                diagnostics=diag,
            )

        dd_thresh = (
            self.config.bear_dd60_threshold_soxl
            if is_degraded_soxl
            else self.config.bear_dd60_threshold_soxx
        )
        diag.update(
            {
                "close_1d": pt.close,
                "ema50_1d": pt.ema_fast,
                "ema200_1d": pt.ema_slow,
                "dd60_1d": pt.dd_window,
                "mom20_1d": pt.mom_window,
            }
        )

        # 1. BULL: slow dual-EMA bullish alignment -> BBSS OFF, DMRR risk_on
        if pt.close > pt.ema_fast and pt.ema_fast > pt.ema_slow:
            return MacroGateDecision(
                as_of_utc_date=d,
                source_symbol=source_symbol,
                last_closed_bar_date=pt.bar_date,
                regime=MacroRegime.BULL,
                rbot_weight=1.0,
                dmrr_weight=1.0,
                bbss_weight=0.0,
                dmrr_macro_regime="risk_on",
                close_bbss_on_gate_off=self.config.close_bbss_on_gate_off,
                reason="close>ema50 and ema50>ema200",
                diagnostics=diag,
            )

        # 2. BEAR: below EMA50 AND (death cross OR deep 60d drawdown) -> BBSS ON, DMRR risk_off_broad
        is_death_cross = pt.ema_fast < pt.ema_slow
        is_deep_dd = pt.dd_window is not None and pt.dd_window <= dd_thresh
        if pt.close < pt.ema_fast and (is_death_cross or is_deep_dd):
            reason = "close<ema50 and " + (
                "ema50<ema200+deep_dd60"
                if (is_death_cross and is_deep_dd)
                else ("ema50<ema200" if is_death_cross else "deep_dd60")
            )
            return MacroGateDecision(
                as_of_utc_date=d,
                source_symbol=source_symbol,
                last_closed_bar_date=pt.bar_date,
                regime=MacroRegime.BEAR,
                rbot_weight=1.0,
                dmrr_weight=1.0,
                bbss_weight=1.0,
                dmrr_macro_regime="risk_off_broad",
                close_bbss_on_gate_off=self.config.close_bbss_on_gate_off,
                reason=reason,
                diagnostics=diag,
            )

        # 3. NEUTRAL: transitional / wide range
        return MacroGateDecision(
            as_of_utc_date=d,
            source_symbol=source_symbol,
            last_closed_bar_date=pt.bar_date,
            regime=MacroRegime.NEUTRAL,
            rbot_weight=1.0,
            dmrr_weight=1.0,
            bbss_weight=1.0 if self.config.bbss_in_neutral else 0.0,
            dmrr_macro_regime=None,
            close_bbss_on_gate_off=self.config.close_bbss_on_gate_off,
            reason="transitional_neutral",
            diagnostics=diag,
        )


__all__ = [
    "MacroRegime",
    "DailyBar",
    "MacroGateConfig",
    "MacroGateDecision",
    "DailySeriesIndex",
    "MacroRegimeGate",
]
