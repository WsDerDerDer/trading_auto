# -*- coding: utf-8 -*-
"""Unit tests for M2 Pure-Numpy Diagonal Gaussian HMM Router."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import math
from typing import List

import numpy as np

from routing.m2_causal_hmm import (
    CausalExpandingHMMRouter,
    DiagonalGaussianHMM,
    align_hmm_states_deterministic,
)
from routing.types import RegimeState
from strategies.macro_regime_gate import DailyBar


def test_forward_filter_probabilities_sum_to_one_and_strictly_causal() -> None:
    """_forward_filter_log_space must produce valid simplex rows summing to 1 with zero future bleed."""
    rng = np.random.default_rng(77)
    X1 = rng.normal(loc=[0.5, -0.5], scale=[0.4, 0.4], size=(120, 2))
    X2 = rng.normal(loc=[-1.2, 1.4], scale=[0.8, 0.7], size=(80, 2))
    X = np.vstack([X1, X2])

    hmm = DiagonalGaussianHMM.fit(X, n_states=2, seed=42, max_iter=150, tol=1e-4)
    alpha_full, ll_full = hmm._forward_filter_log_space(X)
    assert alpha_full.shape == (200, 2)
    assert math.isfinite(ll_full)
    row_sums = np.sum(alpha_full, axis=1)
    assert np.all(np.abs(row_sums - 1.0) < 1e-12)
    assert np.all(alpha_full >= 0.0) and np.all(alpha_full <= 1.0)

    # Mutate X[100:] drastically -> alpha[0:100] must be identical (< 1e-12)
    X_mut = X.copy()
    X_mut[100:] = 99.0
    alpha_mut, _ = hmm._forward_filter_log_space(X_mut)
    max_diff = float(np.max(np.abs(alpha_full[:100] - alpha_mut[:100])))
    assert max_diff < 1e-12


def test_deterministic_label_alignment_invariant_to_state_permutation() -> None:
    """CrashScore_k = -mu_k + sigma_k^- must assign BEAR_CRASH/TREND_BULL/RANGE_CHOP deterministically."""
    # 3 distinct synthetic states:
    # State 0: strong bull (+1% mean, low downside)
    # State 1: crash (-3% mean, huge downside)
    # State 2: chop (~0% mean, moderate downside)
    T = 300
    r = np.zeros(T, dtype=np.float64)
    alpha = np.zeros((T, 3), dtype=np.float64)
    r[:100] = 0.012
    alpha[:100, 0] = 1.0
    r[100:200] = -0.035
    alpha[100:200, 1] = 1.0
    r[200:] = np.where(np.arange(100) % 2 == 0, 0.004, -0.004)
    alpha[200:, 2] = 1.0

    s2r, _ = align_hmm_states_deterministic(alpha, r, n_states=3)
    assert s2r[0] == RegimeState.TREND_BULL
    assert s2r[1] == RegimeState.BEAR_CRASH
    assert s2r[2] == RegimeState.RANGE_CHOP

    # Permute columns (0->2, 1->0, 2->1) and verify exact same semantic labels follow the data
    perm = [1, 2, 0]
    alpha_perm = alpha[:, perm]
    s2r_perm, _ = align_hmm_states_deterministic(alpha_perm, r, n_states=3)
    assert s2r_perm[0] == RegimeState.BEAR_CRASH
    assert s2r_perm[1] == RegimeState.RANGE_CHOP
    assert s2r_perm[2] == RegimeState.TREND_BULL


def test_m2_hysteresis_vs_map_mode() -> None:
    """Verify M2-1d runs cleanly in both hysteresis (0.65/0.35) and MAP modes."""
    rng = np.random.default_rng(11)
    daily: List[DailyBar] = []
    p = 25.0
    d = date(2019, 1, 2)
    for i in range(650):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        if 200 <= i < 260 or 540 <= i < 590:
            ret = float(rng.normal(-0.025, 0.06))
        else:
            ret = float(rng.normal(0.002, 0.018))
        op = p
        cl = max(0.5, op * math.exp(ret))
        daily.append(
            DailyBar(
                bar_date=d,
                open=op,
                high=max(op, cl) * 1.015,
                low=min(op, cl) * 0.985,
                close=cl,
            )
        )
        p = cl
        d += timedelta(days=1)

    oos_start = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    r_hyst = CausalExpandingHMMRouter(
        timeframe="1d",
        daily_bars=daily,
        n_states=2,
        use_hysteresis=True,
        seeds=(42, 43, 44),
        oos_start_ts=oos_start,
    )
    r_map = CausalExpandingHMMRouter(
        timeframe="1d",
        daily_bars=daily,
        n_states=2,
        use_hysteresis=False,
        seeds=(42, 43, 44),
        oos_start_ts=oos_start,
    )

    hyst_switches = 0
    map_switches = 0
    prev_h = None
    prev_m = None
    for b in daily:
        if b.bar_date < date(2021, 1, 4):
            continue
        ts = int(datetime(b.bar_date.year, b.bar_date.month, b.bar_date.day, 23, 59, tzinfo=timezone.utc).timestamp() * 1000)
        dh = r_hyst.evaluate(ts)
        dm = r_map.evaluate(ts)
        assert abs(sum(dh.regime_probs.values()) - 1.0) < 1e-12
        assert abs(sum(dm.regime_probs.values()) - 1.0) < 1e-12
        if prev_h is not None and dh.regime != prev_h:
            hyst_switches += 1
        if prev_m is not None and dm.regime != prev_m:
            map_switches += 1
        prev_h = dh.regime
        prev_m = dm.regime

    # Hysteresis should have <= switches than raw MAP
    assert hyst_switches <= map_switches


def test_m2_warmup_pre_oos_zero_fit_invariance() -> None:
    """P1-2: Evaluating ts < oos_start_ts must NOT initialize cursor or trigger any EM fit."""
    rng = np.random.default_rng(31)
    daily: List[DailyBar] = []
    p = 20.0
    d = date(2019, 1, 2)
    for i in range(600):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        ret = float(rng.normal(0.001, 0.025))
        op = p
        cl = max(0.5, op * math.exp(ret))
        daily.append(
            DailyBar(
                bar_date=d,
                open=op,
                high=max(op, cl) * 1.01,
                low=min(op, cl) * 0.99,
                close=cl,
            )
        )
        p = cl
        d += timedelta(days=1)

    oos_start = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    router = CausalExpandingHMMRouter(
        timeframe="1d",
        daily_bars=daily,
        n_states=2,
        seeds=(42, 43),
        oos_start_ts=oos_start,
    )

    # Probe multiple timestamps strictly before oos_start_ts (warmup period)
    for pre_dt in (
        datetime(2020, 10, 20, 16, 0, tzinfo=timezone.utc),
        datetime(2020, 11, 15, 16, 0, tzinfo=timezone.utc),
        datetime(2020, 12, 31, 23, 59, tzinfo=timezone.utc),
    ):
        pre_ts = int(pre_dt.timestamp() * 1000)
        dec = router.evaluate(pre_ts)
        assert dec.regime == RegimeState.NORMAL
        assert dec.reason == "warmup_pre_oos"
        assert dec.regime_probs == {}
        assert router._initialized_cursor is False
        assert len(router._period_models) == 0

    # First evaluation at/after oos_start_ts initializes cursor and fits 2021 model only
    first_oos_ts = int(datetime(2021, 1, 4, 20, 0, tzinfo=timezone.utc).timestamp() * 1000)
    dec_oos = router.evaluate(first_oos_ts)
    assert router._initialized_cursor is True
    assert (2021, 0) in router._period_models
    assert len(router._period_models) == 1
    assert abs(sum(dec_oos.regime_probs.values()) - 1.0) < 1e-12


def test_m2_transition_matrix_persistence_hard_constraint() -> None:
    """P0-3: Multi-seed EM selection must enforce min(diag(A)) >= 0.50 even on period-2 alternating data."""
    # Construct strongly alternating period-2 daily series that encourages anti-persistent A
    daily: List[DailyBar] = []
    p = 30.0
    d = date(2019, 1, 2)
    for i in range(600):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        # Strict period-2 alternating big/small bars
        if i % 2 == 0:
            ret = 0.035
            hi_mul, lo_mul = 1.04, 0.96
        else:
            ret = -0.033
            hi_mul, lo_mul = 1.005, 0.995
        op = p
        cl = max(1.0, op * math.exp(ret))
        daily.append(
            DailyBar(
                bar_date=d,
                open=op,
                high=max(op, cl) * hi_mul,
                low=min(op, cl) * lo_mul,
                close=cl,
            )
        )
        p = cl
        d += timedelta(days=1)

    oos_start = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    router = CausalExpandingHMMRouter(
        timeframe="1d",
        daily_bars=daily,
        n_states=2,
        seeds=(42, 43, 44),
        min_diag_persistence=0.50,
        oos_start_ts=oos_start,
    )
    dec = router.evaluate(int(datetime(2021, 1, 10, 20, 0, tzinfo=timezone.utc).timestamp() * 1000))
    fitted = router._period_models[(2021, 0)]
    assert fitted is not None
    assert float(np.min(np.diag(fitted.model.A))) >= 0.50
    assert dec.diagnostics["min_diag_A"] >= 0.50
    # Verify rows of A still sum to 1.0
    assert np.all(np.abs(np.sum(fitted.model.A, axis=1) - 1.0) < 1e-12)
