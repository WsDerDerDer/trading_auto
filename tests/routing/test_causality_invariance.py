# -*- coding: utf-8 -*-
"""Causality & Truncation Invariance Tests (< 1e-12) for both M1 and M2 routers."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import math
from typing import List, Tuple

import numpy as np
import pytest

from exbacktest.models import Bar
from routing.m1_state_machine import CausalM1Router, M1FrozenCalibration
from routing.m2_causal_hmm import CausalExpandingHMMRouter
from strategies.macro_regime_gate import DailyBar
from strategies.soxl_data import SYMBOL, TF_MS


def _make_synthetic_daily_and_4h(
    start_date: date = date(2018, 1, 2),
    n_days: int = 1200,
    seed: int = 123,
    post_shock_start: date | None = None,
) -> Tuple[List[DailyBar], List[Bar]]:
    """Generate synthetic daily and 4h OHLC bars with optional extreme future mutation."""
    rng = np.random.default_rng(seed)
    daily: List[DailyBar] = []
    bars_4h: List[Bar] = []

    price = 20.0
    cur_date = start_date
    for i in range(n_days):
        # Skip weekends
        while cur_date.weekday() >= 5:
            cur_date += timedelta(days=1)

        if post_shock_start is not None and cur_date >= post_shock_start:
            # Extreme adversarial future mutation
            ret = -0.18 if (i % 2 == 0) else 0.22
        else:
            # Alternating calm/crash regimes
            if 350 <= i < 420 or 800 <= i < 860:
                ret = float(rng.normal(-0.015, 0.055))
            else:
                ret = float(rng.normal(0.0015, 0.022))

        open_p = price
        close_p = max(0.5, open_p * math.exp(ret))
        high_p = max(open_p, close_p) * (1.0 + abs(float(rng.normal(0.0, 0.012))))
        low_p = min(open_p, close_p) * max(0.5, 1.0 - abs(float(rng.normal(0.0, 0.012))))
        daily.append(
            DailyBar(
                bar_date=cur_date,
                open=open_p,
                high=high_p,
                low=low_p,
                close=close_p,
                volume=100_000.0,
            )
        )

        # Two 4h bars per trading day (12:00 and 16:00 UTC)
        day_dt = datetime(cur_date.year, cur_date.month, cur_date.day, tzinfo=timezone.utc)
        mid_p = math.sqrt(open_p * close_p)
        for slot, (bo, bc) in enumerate(((open_p, mid_p), (mid_p, close_p))):
            ts_ms = int((day_dt + timedelta(hours=12 + 4 * slot)).timestamp() * 1000)
            bh = max(bo, bc) * 1.005
            bl = min(bo, bc) * 0.995
            bars_4h.append(
                Bar(
                    ts=ts_ms,
                    open=Decimal(f"{bo:.4f}"),
                    high=Decimal(f"{bh:.4f}"),
                    low=Decimal(f"{bl:.4f}"),
                    close=Decimal(f"{bc:.4f}"),
                    volume=Decimal("50000"),
                    symbol=SYMBOL,
                    timeframe="4h",
                    closed=True,
                )
            )

        price = close_p
        cur_date += timedelta(days=1)

    return daily, bars_4h


@pytest.mark.parametrize("n_states", [2, 3])
def test_m1_truncation_and_future_mutation_invariance(n_states: int) -> None:
    """M1 state and feature diagnostics up to T must be invariant (<1e-12) to future data."""
    cutoff_date = date(2021, 9, 15)
    cutoff_ts = int(datetime(2021, 9, 15, 20, 0, tzinfo=timezone.utc).timestamp() * 1000)

    daily_full, bars4_full = _make_synthetic_daily_and_4h(n_days=1200, seed=7)
    daily_mut, bars4_mut = _make_synthetic_daily_and_4h(
        n_days=1200, seed=7, post_shock_start=date(2021, 9, 16)
    )
    daily_trunc = [b for b in daily_full if b.bar_date <= cutoff_date]
    bars4_trunc = [b for b in bars4_full if b.ts + TF_MS["4h"] <= cutoff_ts]

    calib = M1FrozenCalibration.fit_frozen(
        daily_full, calib_start=date(2018, 1, 1), calib_end=date(2020, 12, 31)
    )
    calib_trunc = M1FrozenCalibration.fit_frozen(
        daily_trunc, calib_start=date(2018, 1, 1), calib_end=date(2020, 12, 31)
    )
    assert abs(calib.q15_dd63 - calib_trunc.q15_dd63) < 1e-12
    assert abs(calib.q55_er20 - calib_trunc.q55_er20) < 1e-12

    r_full = CausalM1Router(daily_full, bars4_full, calibration=calib, n_states=n_states)
    r_trunc = CausalM1Router(daily_trunc, bars4_trunc, calibration=calib_trunc, n_states=n_states)
    r_mut = CausalM1Router(daily_mut, bars4_mut, calibration=calib, n_states=n_states)

    # Probe 40 timestamps throughout 2021 up to cutoff_ts
    probe_ts = [b.ts + TF_MS["4h"] for b in bars4_trunc if b.ts >= int(datetime(2021, 1, 4, tzinfo=timezone.utc).timestamp() * 1000)][::5]
    assert len(probe_ts) >= 20

    for ts in probe_ts:
        d_full = r_full.evaluate(ts)
        d_trunc = r_trunc.evaluate(ts)
        d_mut = r_mut.evaluate(ts)
        assert d_full.regime == d_trunc.regime == d_mut.regime
        assert d_full.weights == d_trunc.weights == d_mut.weights
        for key in ("dd63", "z_trend", "er20", "z_4h"):
            v1 = d_full.diagnostics[key]
            v2 = d_trunc.diagnostics[key]
            v3 = d_mut.diagnostics[key]
            if v1 is None:
                assert v2 is None and v3 is None
            else:
                assert abs(v1 - v2) < 1e-12
                assert abs(v1 - v3) < 1e-12


@pytest.mark.parametrize("timeframe,n_states", [("1d", 2), ("1d", 3), ("4h", 2)])
def test_m2_hmm_truncation_and_future_mutation_invariance(timeframe: str, n_states: int) -> None:
    """M2 HMM filtered probabilities alpha_t up to T must be invariant (<1e-12) to future bars."""
    cutoff_date = date(2021, 9, 15)
    cutoff_ts = int(datetime(2021, 9, 15, 20, 0, tzinfo=timezone.utc).timestamp() * 1000)
    oos_start = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)

    daily_full, bars4_full = _make_synthetic_daily_and_4h(n_days=1200, seed=19)
    daily_mut, bars4_mut = _make_synthetic_daily_and_4h(
        n_days=1200, seed=19, post_shock_start=date(2021, 9, 16)
    )
    daily_trunc = [b for b in daily_full if b.bar_date <= cutoff_date]
    bars4_trunc = [b for b in bars4_full if b.ts + TF_MS["4h"] <= cutoff_ts]

    seeds = (42, 43, 44)
    r_full = CausalExpandingHMMRouter(
        timeframe=timeframe,
        daily_bars=daily_full if timeframe == "1d" else None,
        bars_4h=bars4_full if timeframe == "4h" else None,
        n_states=n_states,
        seeds=seeds,
        oos_start_ts=oos_start,
    )
    r_trunc = CausalExpandingHMMRouter(
        timeframe=timeframe,
        daily_bars=daily_trunc if timeframe == "1d" else None,
        bars_4h=bars4_trunc if timeframe == "4h" else None,
        n_states=n_states,
        seeds=seeds,
        oos_start_ts=oos_start,
    )
    r_mut = CausalExpandingHMMRouter(
        timeframe=timeframe,
        daily_bars=daily_mut if timeframe == "1d" else None,
        bars_4h=bars4_mut if timeframe == "4h" else None,
        n_states=n_states,
        seeds=seeds,
        oos_start_ts=oos_start,
    )

    probe_ts = [b.ts + TF_MS["4h"] for b in bars4_trunc if b.ts >= oos_start][::8]
    assert len(probe_ts) >= 15

    for ts in probe_ts:
        d_full = r_full.evaluate(ts)
        d_trunc = r_trunc.evaluate(ts)
        d_mut = r_mut.evaluate(ts)
        assert d_full.regime == d_trunc.regime == d_mut.regime
        assert d_full.regime_probs.keys() == d_trunc.regime_probs.keys() == d_mut.regime_probs.keys()
        for k in d_full.regime_probs:
            assert abs(d_full.regime_probs[k] - d_trunc.regime_probs[k]) < 1e-12
            assert abs(d_full.regime_probs[k] - d_mut.regime_probs[k]) < 1e-12
