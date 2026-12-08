# -*- coding: utf-8 -*-
"""Unit tests for M1 Causal Multi-Scale State Machine (slow daily + fast 4h circuit breaker)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import math
from typing import List

import numpy as np

from exbacktest.models import Bar
from routing.m1_state_machine import CausalM1Router, M1FrozenCalibration
from routing.types import REGIME_ACTIVE_STRATEGIES, RegimeState
from strategies.macro_regime_gate import DailyBar
from strategies.soxl_data import SYMBOL, TF_MS


def _build_calm_daily(start: date, n_days: int, base_price: float = 20.0) -> List[DailyBar]:
    out: List[DailyBar] = []
    p = base_price
    d = start
    for i in range(n_days):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        # Gentle upward drift with small oscillation
        ret = 0.001 + 0.006 * math.sin(i * 0.2)
        op = p
        cl = op * math.exp(ret)
        out.append(DailyBar(bar_date=d, open=op, high=max(op, cl) * 1.01, low=min(op, cl) * 0.99, close=cl))
        p = cl
        d += timedelta(days=1)
    return out


def test_m1_frozen_calibration_ignores_post_2020_data() -> None:
    """Calibration must strictly use [2010-01-01, 2020-12-31] and ignore 2021+ data."""
    daily_pre = _build_calm_daily(date(2019, 1, 2), 480)
    daily_with_2021_crash = list(daily_pre)
    p = daily_pre[-1].close
    d = date(2021, 1, 4)
    for _ in range(100):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        p = max(0.5, p * 0.95)
        daily_with_2021_crash.append(DailyBar(bar_date=d, open=p * 1.02, high=p * 1.03, low=p * 0.97, close=p))
        d += timedelta(days=1)

    c1 = M1FrozenCalibration.fit_frozen(daily_pre)
    c2 = M1FrozenCalibration.fit_frozen(daily_with_2021_crash)
    assert c1 == c2
    assert c1.calib_end == date(2020, 12, 31)


def test_m1_fast_4h_circuit_breaker_and_cooldown() -> None:
    """Z_4h <= -2.5 must trigger BEAR_CRASH immediately and lock for 6 4h bars."""
    daily = _build_calm_daily(date(2019, 1, 2), 600)
    calib = M1FrozenCalibration.fit_frozen(daily)

    # Create 80 calm 4h bars in early 2021, then a sharp 6-bar crash (Z_4h << -2.5), then recovery
    start_dt = datetime(2021, 2, 1, 0, 0, tzinfo=timezone.utc)
    bars_4h: List[Bar] = []
    p = 30.0
    for i in range(95):
        ts = int((start_dt + timedelta(hours=4 * i)).timestamp() * 1000)
        if i < 65:
            # Tiny calm oscillation so sigma_60 is small
            ret = 0.002 if (i % 2 == 0) else -0.0018
        elif i == 65:
            # Flash crash: -12% in a single 4h bar -> Z_4h far below -2.5
            ret = -0.12
        else:
            # Immediate rebound back up
            ret = 0.025 if i < 72 else 0.003
        op = p
        cl = max(1.0, op * math.exp(ret))
        bars_4h.append(
            Bar(
                ts=ts,
                open=Decimal(f"{op:.4f}"),
                high=Decimal(f"{max(op, cl) * 1.002:.4f}"),
                low=Decimal(f"{min(op, cl) * 0.998:.4f}"),
                close=Decimal(f"{cl:.4f}"),
                volume=Decimal("1000"),
                symbol=SYMBOL,
                timeframe="4h",
                closed=True,
            )
        )
        p = cl

    router = CausalM1Router(daily, bars_4h, calibration=calib, n_states=2)

    # Before crash (bar 64) -> NORMAL -> {RBOT, DMRR}
    dec_pre = router.evaluate(bars_4h[64].ts + TF_MS["4h"])
    assert dec_pre.regime == RegimeState.NORMAL
    assert dec_pre.active_strategies == ("RBOT", "DMRR")

    # Crash bar (bar 65) -> BEAR_CRASH immediately, cooldown = 6, active = {RBOT, BBSS}
    dec_crash = router.evaluate(bars_4h[65].ts + TF_MS["4h"])
    assert dec_crash.regime == RegimeState.BEAR_CRASH
    assert dec_crash.active_strategies == ("RBOT", "BBSS")
    assert dec_crash.diagnostics["cooldown_remaining"] == 6
    assert dec_crash.diagnostics["z_4h"] <= -2.5

    # Bars 66..70 (5 bars after crash): cooldown must STILL keep it locked in BEAR_CRASH
    for k in range(66, 71):
        dec_cd = router.evaluate(bars_4h[k].ts + TF_MS["4h"])
        assert dec_cd.regime == RegimeState.BEAR_CRASH
        assert dec_cd.diagnostics["cooldown_remaining"] == 6 - (k - 65)

    # Bar 71 (6th bar after crash): cooldown reaches 0, rebound pushes Z_4h > -1.0, calm daily -> exits to NORMAL
    dec_exit = router.evaluate(bars_4h[71].ts + TF_MS["4h"])
    assert dec_exit.diagnostics["cooldown_remaining"] == 0
    assert dec_exit.regime == RegimeState.NORMAL
    assert dec_exit.active_strategies == ("RBOT", "DMRR")


def test_m1_3state_regime_strategy_mapping() -> None:
    """Verify 3-State regime-to-strategy mapping matches v3.1 spec."""
    assert REGIME_ACTIVE_STRATEGIES[RegimeState.TREND_BULL] == ("RBOT", "DMRR")
    assert REGIME_ACTIVE_STRATEGIES[RegimeState.RANGE_CHOP] == ("DMRR",)
    assert REGIME_ACTIVE_STRATEGIES[RegimeState.BEAR_CRASH] == ("RBOT", "BBSS")
    assert REGIME_ACTIVE_STRATEGIES[RegimeState.NORMAL] == ("RBOT", "DMRR")
