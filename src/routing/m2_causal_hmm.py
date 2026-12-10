# -*- coding: utf-8 -*-
"""M2 Causal Expanding-Window Diagonal-Covariance Gaussian HMM Router (v3.1-v2).

Pure ``numpy`` + ``scipy.special.logsumexp`` implementation (zero ``hmmlearn`` /
``sklearn`` dependencies).

Strict Design Compliance (v3.1-v2):
- Diagonal-covariance Gaussian HMM fitted via Baum-Welch EM on past training windows only.
- OOS inference strictly uses log-space online forward filtering
  (``_forward_filter_log_space``) — NEVER forward-backward smoothing or Viterbi.
- Same-frequency non-overlapping models:
    * ``M2-1d``: daily bars, yearly expanding retrain (2010..(Y-1) -> Y), evaluated once/day.
      Features:
        - x1 = ln(C_t / C_{t-1})
        - x2_rel = ln((Parkinson_t + 1e-6) / (EMA_252(Parkinson)_{t-1} + 1e-6))
        - x_trend = ln(C_t / EMA_50(C)_t) / (max(sigma_20, 1e-6) * sqrt(20))
        - x3 (3-State only) = ln(EMA_20(C)_t / EMA_20(C)_{t-1})
    * ``M2-4h``: 4h bars (zero-range residual bars ``high <= low`` filtered out),
      semi-annual expanding retrain, evaluated once/4h.
      Features:
        - x1 = ln(C_t / C_{t-1})
        - x2_rv_rel = ln((std_6(r_4h) + 1e-6) / (EMA_120(std_6)_{t-1} + 1e-6))
        - x3_mom6 = ln(C_t / C_{t-6})
        - x4 (3-State only) = ln(EMA_20(C)_t / EMA_20(C)_{t-1})
  Mean & std strictly fitted and frozen on the current training window.
- 10 fixed seeds (42..51), max_iter=200, tol=1e-4; reject non-converged,
  degenerate (<5% single-state occupancy), or period-2 anti-persistent
  (``min(diag(A)) < 0.50``) models; choose highest log-likelihood among valid seeds
  (deterministic diagonal regularization fallback with warning if all seeds fail).
- Deterministic label alignment via training-window forward-filtered alpha_t(k):
    CrashScore_k = -mu_k + sigma_k_minus -> argmax is BEAR_CRASH;
    remaining 2 states (3-State): higher mu_k is TREND_BULL, lower is RANGE_CHOP.
- Pre-OOS warmup guard: when ``oos_start_ts`` is set and ``ts < oos_start_ts``,
  returns neutral default decision without initializing cursor or fitting EM.
- Cross-period boundary handoff: run forward filter on training window with newly
  fitted model and pass terminal alpha_{T_train} as prior for the first OOS bar.
- Probability hysteresis: enter BEAR_CRASH at alpha >= 0.65, exit at alpha <= 0.35
  (also supports ``use_hysteresis=False`` MAP mode).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

from exbacktest.models import Bar
from strategies.macro_regime_gate import DailyBar
from strategies.soxl_data import TF_MS

from .types import (
    ALL_STRATEGY_IDS,
    REGIME_ACTIVE_STRATEGIES,
    REGIME_TARGET_WEIGHTS,
    AllocationDecision,
    RegimeState,
    RoutingPolicy,
)

logger = logging.getLogger(__name__)

LOG_2PI = math.log(2.0 * math.pi)
PARKINSON_SCALE = math.sqrt(1.0 / (4.0 * math.log(2.0)))
DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(42, 52))


def _daily_observable_ts(bar_date: date) -> int:
    next_day = bar_date + timedelta(days=1)
    dt = datetime(next_day.year, next_day.month, next_day.day, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _period_key_for_ts(ts_ms: int, timeframe: str) -> Tuple[int, int]:
    """Return expanding-retrain period key: (year, 0) for 1d; (year, half) for 4h."""
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    if timeframe == "1d":
        return (dt.year, 0)
    half = 1 if dt.month <= 6 else 2
    return (dt.year, half)


def _period_start_ts(period_key: Tuple[int, int], timeframe: str) -> int:
    year, half = period_key
    if timeframe == "1d":
        dt = datetime(year, 1, 1, tzinfo=timezone.utc)
    else:
        month = 1 if half == 1 else 7
        dt = datetime(year, month, 1, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _regularize_transition_matrix(A: np.ndarray, min_diag: float) -> np.ndarray:
    """Deterministically blend A toward I so min(diag(A_reg)) >= max(min_diag, 0.55)."""
    K = A.shape[0]
    d_min = float(np.min(np.diag(A)))
    target = min(0.95, max(float(min_diag), 0.55))
    if d_min >= target:
        return A.copy()
    lam = (target - d_min) / max(1.0 - d_min, 1e-12)
    lam = max(0.0, min(1.0, lam))
    A_reg = (1.0 - lam) * A + lam * np.eye(K, dtype=np.float64)
    A_reg /= np.sum(A_reg, axis=1, keepdims=True)
    return A_reg


@dataclass
class DiagonalGaussianHMM:
    """Pure numpy + logsumexp Diagonal-Covariance Gaussian HMM."""

    n_states: int
    pi: np.ndarray  # (K,)
    A: np.ndarray  # (K, K)
    means: np.ndarray  # (K, D)
    vars_: np.ndarray  # (K, D)
    log_likelihood: float = -math.inf
    converged: bool = False
    n_iter: int = 0
    seed: int = 42

    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        """Compute log B[t, k] for X of shape (T, D) -> (T, K)."""
        diff = X[:, None, :] - self.means[None, :, :]
        log_det = np.sum(np.log(self.vars_) + LOG_2PI, axis=1)  # (K,)
        maha = np.sum((diff ** 2) / self.vars_[None, :, :], axis=2)  # (T, K)
        return -0.5 * (log_det[None, :] + maha)

    def _forward_filter_log_space(
        self,
        X: np.ndarray,
        init_prior: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Strictly causal online log-space forward filtering (zero backward pass).

        Args:
            X: Standardized feature matrix of shape (T, D).
            init_prior: Optional previous filtered distribution alpha_{t-1} of shape (K,).
                When provided, the prior for X[0] is ``init_prior @ A``.
                When None, uses ``self.pi``.

        Returns:
            ``(alpha, total_log_likelihood)`` where ``alpha`` has shape (T, K) with
            each row summing to 1.0, strictly conditioned on X[0..t].
        """
        T = X.shape[0]
        K = self.n_states
        if T == 0:
            return np.zeros((0, K), dtype=np.float64), 0.0

        log_B = self._log_emission(X)
        log_A = np.log(np.clip(self.A, 1e-300, 1.0))

        if init_prior is not None:
            p0 = np.clip(init_prior @ self.A, 1e-300, 1.0)
            p0 = p0 / np.sum(p0)
            log_prior = np.log(p0)
        else:
            log_prior = np.log(np.clip(self.pi, 1e-300, 1.0))

        log_alpha = np.empty((T, K), dtype=np.float64)
        total_ll = 0.0

        u0 = log_prior + log_B[0]
        c0 = float(logsumexp(u0))
        log_alpha[0] = u0 - c0
        total_ll += c0

        for t in range(1, T):
            log_pred = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)
            ut = log_pred + log_B[t]
            ct = float(logsumexp(ut))
            log_alpha[t] = ut - ct
            total_ll += ct

        alpha = np.exp(log_alpha)
        alpha /= np.sum(alpha, axis=1, keepdims=True)
        return alpha, total_ll

    def filter_step(self, x_t: np.ndarray, prev_alpha: Optional[np.ndarray]) -> np.ndarray:
        """Single-step strictly causal online forward filter update."""
        X_1 = np.asarray(x_t, dtype=np.float64).reshape(1, -1)
        alpha, _ = self._forward_filter_log_space(X_1, init_prior=prev_alpha)
        return alpha[0]

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        *,
        n_states: int,
        seed: int = 42,
        max_iter: int = 200,
        tol: float = 1e-4,
        min_covar: float = 1e-4,
    ) -> "DiagonalGaussianHMM":
        """Fit a diagonal-covariance Gaussian HMM via Baum-Welch EM in log space."""
        X = np.asarray(X, dtype=np.float64)
        T, D = X.shape
        K = int(n_states)
        if T < max(10, K * 3):
            raise ValueError(f"Insufficient training samples T={T} for K={K} HMM.")

        rng = np.random.default_rng(int(seed))

        idx = rng.choice(T, size=K, replace=False)
        means = X[idx].copy()
        base_var = np.maximum(np.var(X, axis=0), min_covar)
        vars_ = np.tile(base_var, (K, 1))

        diag_p = 0.85
        off_p = (1.0 - diag_p) / max(1, K - 1)
        A = np.full((K, K), off_p, dtype=np.float64)
        np.fill_diagonal(A, diag_p)
        A = A + rng.uniform(0.0, 0.05, size=(K, K))
        A /= np.sum(A, axis=1, keepdims=True)

        pi = rng.uniform(0.5, 1.5, size=K)
        pi /= np.sum(pi)

        model = cls(
            n_states=K,
            pi=pi,
            A=A,
            means=means,
            vars_=vars_,
            seed=int(seed),
        )

        prev_ll = -math.inf
        converged = False
        n_iter = 0

        for it in range(1, max_iter + 1):
            n_iter = it
            log_B = model._log_emission(X)
            # Per-step max shift prevents underflow while allowing fast C-level matmul scaling
            max_log_B = np.max(log_B, axis=1)  # (T,)
            B_scaled = np.exp(log_B - max_log_B[:, None])  # (T, K) in (0, 1]

            A_cur = model.A
            pi_cur = model.pi

            # Rabiner scaled forward pass (mathematically identical to log-space forward)
            alpha_s = np.empty((T, K), dtype=np.float64)
            c_lin = np.empty(T, dtype=np.float64)

            u0 = pi_cur * B_scaled[0]
            s0 = float(np.sum(u0))
            if s0 <= 1e-300 or not math.isfinite(s0):
                break
            c_lin[0] = s0
            alpha_s[0] = u0 / s0

            valid_pass = True
            for t in range(1, T):
                ut = (alpha_s[t - 1] @ A_cur) * B_scaled[t]
                st = float(np.sum(ut))
                if st <= 1e-300 or not math.isfinite(st):
                    valid_pass = False
                    break
                c_lin[t] = st
                alpha_s[t] = ut / st

            if not valid_pass:
                break

            ll = float(np.sum(max_log_B + np.log(c_lin)))
            if not math.isfinite(ll):
                break

            # Scaled backward pass (strictly inside training EM only)
            beta_s = np.ones((T, K), dtype=np.float64)
            for t in range(T - 2, -1, -1):
                inv_c = 1.0 / c_lin[t + 1]
                beta_s[t] = (A_cur @ (B_scaled[t + 1] * beta_s[t + 1])) * inv_c

            # Posterior gamma[t, k]
            gamma = alpha_s * beta_s
            gamma_sum = np.sum(gamma, axis=1, keepdims=True)
            gamma = gamma / np.maximum(gamma_sum, 1e-300)

            # Expected transition counts xi_sum[i, j] in one BLAS matmul
            weighted_b_beta = (B_scaled[1:] * beta_s[1:]) / c_lin[1:, None]  # (T-1, K)
            xi_sum = (alpha_s[:-1].T @ weighted_b_beta) * A_cur

            # M-step
            new_pi = np.clip(gamma[0], 1e-12, 1.0)
            new_pi /= np.sum(new_pi)

            new_A = np.clip(xi_sum, 1e-12, None)
            new_A /= np.sum(new_A, axis=1, keepdims=True)

            nk = np.maximum(np.sum(gamma, axis=0), 1e-12)
            new_means = (gamma.T @ X) / nk[:, None]
            diff = X[:, None, :] - new_means[None, :, :]
            new_vars = np.sum(gamma[:, :, None] * (diff ** 2), axis=0) / nk[:, None]
            new_vars = np.maximum(new_vars, min_covar)

            model.pi = new_pi
            model.A = new_A
            model.means = new_means
            model.vars_ = new_vars
            model.log_likelihood = ll

            if it > 1 and abs(ll - prev_ll) < tol:
                converged = True
                break
            prev_ll = ll

        model.converged = converged
        model.n_iter = n_iter
        return model


@dataclass(frozen=True)
class _FittedPeriodModel:
    period_key: Tuple[int, int]
    model: DiagonalGaussianHMM
    feat_mean: np.ndarray
    feat_std: np.ndarray
    state_to_regime: Dict[int, RegimeState]
    regime_to_state: Dict[RegimeState, int]
    train_terminal_alpha: np.ndarray
    train_samples: int
    selected_seed: int
    valid_seed_count: int
    min_diag_A: float
    persistence_fallback: bool = False


def _extract_causal_1d_features(
    timestamps: Sequence[int],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    *,
    n_states: int,
    vol_ema_span: int = 252,
) -> Tuple[List[int], np.ndarray]:
    """Build strictly causal M2-1d feature matrix (T_valid, D) and aligned observable timestamps.

    Features (all strictly causal):
      - x1 = ln(C_t / C_{t-1})
      - x2_rel = ln((Parkinson_t + 1e-6) / (EMA_252(Parkinson)_{t-1} + 1e-6))
      - x_trend = ln(C_t / EMA_50(C)_t) / (max(sigma_20, 1e-6) * sqrt(20))
      - x3 (3-State only) = ln(EMA_20(C)_t / EMA_20(C)_{t-1})
    """
    dim = 4 if n_states == 3 else 3
    n = len(closes)
    if n < 50:
        return [], np.zeros((0, dim), dtype=np.float64)

    c = np.asarray(closes, dtype=np.float64)
    h = np.asarray(highs, dtype=np.float64)
    l = np.asarray(lows, dtype=np.float64)

    # Causal log returns
    log_rets = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if c[i] > 0.0 and c[i - 1] > 0.0:
            log_rets[i] = math.log(c[i] / c[i - 1])

    # Causal Parkinson volatility & EMA_252(Parkinson)
    park = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if h[i] > 0.0 and l[i] > 0.0:
            hl_ratio = max(1.0, h[i] / l[i])
            park[i] = PARKINSON_SCALE * math.log(hl_ratio)

    ema_park252 = np.empty(n, dtype=np.float64)
    alpha_252 = 2.0 / (max(2, int(vol_ema_span)) + 1.0)
    ema_park252[0] = park[0]
    for i in range(1, n):
        ema_park252[i] = alpha_252 * park[i] + (1.0 - alpha_252) * ema_park252[i - 1]

    # Causal EMA_50(C) seeded at index 49 with SMA_50
    ema50 = np.full(n, np.nan, dtype=np.float64)
    alpha_50 = 2.0 / 51.0
    ema50[49] = float(np.mean(c[:50]))
    for i in range(50, n):
        ema50[i] = alpha_50 * c[i] + (1.0 - alpha_50) * ema50[i - 1]

    # Causal EMA_20(C)
    ema20 = np.empty(n, dtype=np.float64)
    alpha_20 = 2.0 / 21.0
    ema20[0] = c[0]
    for i in range(1, n):
        ema20[i] = alpha_20 * c[i] + (1.0 - alpha_20) * ema20[i - 1]

    sqrt20 = math.sqrt(20.0)
    obs_ts: List[int] = []
    rows: List[List[float]] = []

    for i in range(49, n):
        if (
            math.isnan(log_rets[i])
            or math.isnan(ema50[i])
            or ema50[i] <= 0.0
            or c[i] <= 0.0
            or h[i] <= 0.0
            or l[i] <= 0.0
        ):
            continue
        win_rets = log_rets[i - 19 : i + 1]
        if np.any(np.isnan(win_rets)):
            continue

        x1 = float(log_rets[i])
        x2_rel = math.log((park[i] + 1e-6) / (ema_park252[i - 1] + 1e-6))
        sigma_20 = float(np.std(win_rets, ddof=1))
        x_trend = math.log(c[i] / float(ema50[i])) / (max(sigma_20, 1e-6) * sqrt20)

        if n_states == 3:
            if ema20[i] <= 0.0 or ema20[i - 1] <= 0.0:
                continue
            x3 = math.log(ema20[i] / ema20[i - 1])
            rows.append([x1, x2_rel, x_trend, x3])
        else:
            rows.append([x1, x2_rel, x_trend])
        obs_ts.append(int(timestamps[i]))

    if not rows:
        return [], np.zeros((0, dim), dtype=np.float64)
    return obs_ts, np.asarray(rows, dtype=np.float64)


def _extract_causal_4h_features(
    timestamps: Sequence[int],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    *,
    n_states: int,
) -> Tuple[List[int], np.ndarray]:
    """Build strictly causal M2-4h feature matrix (T_valid, D) and aligned observable timestamps.

    Zero-range residual bars (``high <= low``) are filtered out prior to feature computation.
    Features (all strictly causal, smoothing out 4h vs 2.5h US equity session bar length):
      - x1 = ln(C_t / C_{t-1})
      - x2_rv_rel = ln((std_6(r_4h) + 1e-6) / (EMA_120(std_6)_{t-1} + 1e-6))
      - x3_mom6 = ln(C_t / C_{t-6})
      - x4 (3-State only) = ln(EMA_20(C)_t / EMA_20(C)_{t-1})
    """
    dim = 4 if n_states == 3 else 3
    valid_ts: List[int] = []
    valid_c: List[float] = []
    for ts, hi, lo, cl in zip(timestamps, highs, lows, closes):
        if hi <= lo or cl <= 0.0 or hi <= 0.0 or lo <= 0.0:
            continue
        valid_ts.append(int(ts))
        valid_c.append(float(cl))

    n = len(valid_c)
    if n < 8:
        return [], np.zeros((0, dim), dtype=np.float64)

    c = np.asarray(valid_c, dtype=np.float64)
    log_rets = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        log_rets[i] = math.log(c[i] / c[i - 1])

    # 6-bar (~3 trading days) rolling realized volatility
    std6 = np.full(n, np.nan, dtype=np.float64)
    for i in range(6, n):
        win = log_rets[i - 5 : i + 1]
        if not np.any(np.isnan(win)):
            std6[i] = float(np.std(win, ddof=1))

    # Causal EMA_120(std_6)
    ema_std6 = np.full(n, np.nan, dtype=np.float64)
    alpha_120 = 2.0 / 121.0
    if not math.isnan(std6[6]):
        ema_std6[6] = std6[6]
    for i in range(7, n):
        if math.isnan(std6[i]):
            ema_std6[i] = ema_std6[i - 1]
        elif math.isnan(ema_std6[i - 1]):
            ema_std6[i] = std6[i]
        else:
            ema_std6[i] = alpha_120 * std6[i] + (1.0 - alpha_120) * ema_std6[i - 1]

    # Causal EMA_20(C) for 3-state
    ema20 = np.empty(n, dtype=np.float64)
    alpha_20 = 2.0 / 21.0
    ema20[0] = c[0]
    for i in range(1, n):
        ema20[i] = alpha_20 * c[i] + (1.0 - alpha_20) * ema20[i - 1]

    obs_ts: List[int] = []
    rows: List[List[float]] = []
    for i in range(7, n):
        if math.isnan(log_rets[i]) or math.isnan(std6[i]) or math.isnan(ema_std6[i - 1]):
            continue
        x1 = float(log_rets[i])
        x2_rv_rel = math.log((std6[i] + 1e-6) / (ema_std6[i - 1] + 1e-6))
        x3_mom6 = math.log(c[i] / c[i - 6])
        if n_states == 3:
            if ema20[i] <= 0.0 or ema20[i - 1] <= 0.0:
                continue
            x4 = math.log(ema20[i] / ema20[i - 1])
            rows.append([x1, x2_rv_rel, x3_mom6, x4])
        else:
            rows.append([x1, x2_rv_rel, x3_mom6])
        obs_ts.append(valid_ts[i])

    if not rows:
        return [], np.zeros((0, dim), dtype=np.float64)
    return obs_ts, np.asarray(rows, dtype=np.float64)


def align_hmm_states_deterministic(
    alpha_train: np.ndarray,
    raw_log_returns: np.ndarray,
    *,
    n_states: int,
) -> Tuple[Dict[int, RegimeState], Dict[RegimeState, int]]:
    """Deterministic label alignment using training-window forward-filtered alpha_t(k).

    CrashScore_k = -mu_k + sigma_k_minus, where sigma_k_minus is the downside semi-std.
    Largest CrashScore_k -> BEAR_CRASH.
    2-State: remaining state -> NORMAL.
    3-State: among remaining two, larger mu_k -> TREND_BULL, smaller -> RANGE_CHOP.
    """
    K = int(n_states)
    mu = np.zeros(K, dtype=np.float64)
    sigma_neg = np.zeros(K, dtype=np.float64)
    crash_score = np.zeros(K, dtype=np.float64)

    downside = np.minimum(0.0, raw_log_returns)
    downside_sq = downside ** 2

    for k in range(K):
        w = alpha_train[:, k]
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            mu[k] = 0.0
            sigma_neg[k] = 0.0
        else:
            mu[k] = float(np.sum(w * raw_log_returns) / w_sum)
            sigma_neg[k] = math.sqrt(max(0.0, float(np.sum(w * downside_sq) / w_sum)))
        crash_score[k] = -mu[k] + sigma_neg[k]

    bear_k = int(np.argmax(crash_score))
    state_to_regime: Dict[int, RegimeState] = {bear_k: RegimeState.BEAR_CRASH}
    remaining = [k for k in range(K) if k != bear_k]

    if K == 2:
        state_to_regime[remaining[0]] = RegimeState.NORMAL
    else:
        remaining.sort(key=lambda k: (-mu[k], k))
        state_to_regime[remaining[0]] = RegimeState.TREND_BULL
        state_to_regime[remaining[1]] = RegimeState.RANGE_CHOP

    regime_to_state = {reg: k for k, reg in state_to_regime.items()}
    return state_to_regime, regime_to_state


class CausalExpandingHMMRouter:
    """Strictly causal expanding-window M2 HMM router (1d yearly / 4h semi-annual)."""

    def __init__(
        self,
        *,
        timeframe: str = "1d",
        daily_bars: Optional[Sequence[DailyBar]] = None,
        bars_4h: Optional[Sequence[Bar]] = None,
        n_states: int = 2,
        use_hysteresis: bool = True,
        enter_bear_prob: float = 0.65,
        exit_bear_prob: float = 0.35,
        seeds: Sequence[int] = DEFAULT_SEEDS,
        max_iter: int = 200,
        tol: float = 1e-4,
        min_occupancy: float = 0.05,
        min_diag_persistence: float = 0.50,
        min_train_samples: int = 60,
        oos_start_ts: Optional[int] = None,
        trading_days_per_year: int = 252,
        routing_policy: Optional[RoutingPolicy] = None,
    ) -> None:
        if timeframe not in ("1d", "4h"):
            raise ValueError(f"timeframe must be '1d' or '4h', got {timeframe!r}")
        if n_states not in (2, 3):
            raise ValueError(f"n_states must be 2 or 3, got {n_states}")

        self.timeframe = timeframe
        self.n_states = int(n_states)
        self.use_hysteresis = bool(use_hysteresis)
        self.enter_bear_prob = float(enter_bear_prob)
        self.exit_bear_prob = float(exit_bear_prob)
        self.seeds = tuple(int(s) for s in seeds)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.min_occupancy = float(min_occupancy)
        self.min_diag_persistence = float(min_diag_persistence)
        self.min_train_samples = int(min_train_samples)
        self.oos_start_ts = int(oos_start_ts) if oos_start_ts is not None else None
        self.trading_days_per_year = max(2, int(trading_days_per_year))
        self.routing_policy: Optional[RoutingPolicy] = routing_policy

        obs_ts: List[int]
        highs: List[float]
        lows: List[float]
        closes: List[float]

        if timeframe == "1d":
            if not daily_bars:
                raise ValueError("M2-1d requires daily_bars.")
            by_date = {b.bar_date: b for b in daily_bars}
            ordered = [by_date[d] for d in sorted(by_date.keys())]
            obs_ts = [_daily_observable_ts(b.bar_date) for b in ordered]
            highs = [float(b.high) for b in ordered]
            lows = [float(b.low) for b in ordered]
            closes = [float(b.close) for b in ordered]
            self._obs_ts, self._raw_X = _extract_causal_1d_features(
                obs_ts,
                highs,
                lows,
                closes,
                n_states=self.n_states,
                vol_ema_span=self.trading_days_per_year,
            )
        else:
            if not bars_4h:
                raise ValueError("M2-4h requires bars_4h.")
            ordered_4h = sorted((b for b in bars_4h if b.closed), key=lambda b: b.ts)
            dedup: List[Bar] = []
            for b in ordered_4h:
                if dedup and dedup[-1].ts == b.ts:
                    dedup[-1] = b
                else:
                    dedup.append(b)
            tf_ms = TF_MS["4h"]
            obs_ts = [b.ts + tf_ms for b in dedup]
            highs = [float(b.high) for b in dedup]
            lows = [float(b.low) for b in dedup]
            closes = [float(b.close) for b in dedup]
            self._obs_ts, self._raw_X = _extract_causal_4h_features(
                obs_ts, highs, lows, closes, n_states=self.n_states
            )

        self._period_models: Dict[Tuple[int, int], Optional[_FittedPeriodModel]] = {}
        self.reset()

    def reset(self) -> None:
        """Reset online causal filtering cursor and regime state (keeps fitted period cache)."""
        self._cursor: int = 0
        self._initialized_cursor: bool = False
        self._last_eval_ts: Optional[int] = None
        self._current_period: Optional[Tuple[int, int]] = None
        self._current_alpha: Optional[np.ndarray] = None
        self._state: RegimeState = (
            RegimeState.NORMAL if self.n_states == 2 else RegimeState.RANGE_CHOP
        )
        self._last_probs: Dict[str, float] = {}
        self._last_reason: str = "init"

    def get_period_diagnostics(self) -> Dict[str, Any]:
        """Return per-period and aggregate HMM diagnostics (including min(diag(A)))."""
        periods: Dict[str, Dict[str, Any]] = {}
        min_diags: List[float] = []
        fallback_count = 0
        for pkey in sorted(self._period_models.keys()):
            fm = self._period_models[pkey]
            label = f"{pkey[0]}" if self.timeframe == "1d" else f"{pkey[0]}H{pkey[1]}"
            if fm is None:
                periods[label] = {"fitted": False}
                continue
            min_diags.append(fm.min_diag_A)
            if fm.persistence_fallback:
                fallback_count += 1
            periods[label] = {
                "fitted": True,
                "train_samples": fm.train_samples,
                "selected_seed": fm.selected_seed,
                "valid_seed_count": fm.valid_seed_count,
                "min_diag_A": round(fm.min_diag_A, 6),
                "diag_A": [round(float(x), 6) for x in np.diag(fm.model.A)],
                "persistence_fallback": fm.persistence_fallback,
            }
        return {
            "timeframe": self.timeframe,
            "n_states": self.n_states,
            "periods_fitted": len(min_diags),
            "overall_min_diag_A": round(min(min_diags), 6) if min_diags else None,
            "persistence_fallback_count": fallback_count,
            "periods": periods,
        }

    def _fit_period_model(self, period_key: Tuple[int, int]) -> Optional[_FittedPeriodModel]:
        """Fit expanding-window HMM strictly on bars with observable_ts <= period_start_ts.

        For M2-1d predicting year Y, period_start_ts is YYYY-01-01T00:00:00Z, which includes
        the prior Dec 31 daily close (observable at YYYY-01-01T00:00:00Z) and strictly excludes
        all year-Y daily bars (observable >= YYYY-01-02T00:00:00Z).
        """
        if period_key in self._period_models:
            return self._period_models[period_key]

        p_start = _period_start_ts(period_key, self.timeframe)
        train_end_idx = bisect_right(self._obs_ts, p_start)

        if train_end_idx < self.min_train_samples:
            self._period_models[period_key] = None
            return None

        raw_train = self._raw_X[:train_end_idx]
        feat_mean = np.mean(raw_train, axis=0)
        feat_std = np.std(raw_train, axis=0, ddof=1)
        feat_std = np.where(feat_std > 1e-8, feat_std, 1.0)
        X_train_std = (raw_train - feat_mean) / feat_std

        valid_candidates: List[Tuple[float, DiagonalGaussianHMM, np.ndarray]] = []
        persistent_fallback: List[Tuple[float, DiagonalGaussianHMM, np.ndarray]] = []
        all_fallback: List[Tuple[float, DiagonalGaussianHMM, np.ndarray]] = []

        for seed in self.seeds:
            try:
                hmm = DiagonalGaussianHMM.fit(
                    X_train_std,
                    n_states=self.n_states,
                    seed=seed,
                    max_iter=self.max_iter,
                    tol=self.tol,
                )
                alpha_tr, ll_tr = hmm._forward_filter_log_space(X_train_std, init_prior=None)
                if not math.isfinite(ll_tr) or np.any(np.isnan(alpha_tr)):
                    continue
                occ = np.mean(alpha_tr, axis=0)
                min_occ = float(np.min(occ))
                min_diag = float(np.min(np.diag(hmm.A)))

                all_fallback.append((ll_tr, hmm, alpha_tr))
                if min_diag >= self.min_diag_persistence:
                    persistent_fallback.append((ll_tr, hmm, alpha_tr))
                    if hmm.converged and min_occ >= self.min_occupancy:
                        valid_candidates.append((ll_tr, hmm, alpha_tr))
            except Exception:
                continue

        persistence_fallback_used = False
        if valid_candidates:
            pool = valid_candidates
        elif persistent_fallback:
            pool = persistent_fallback
        elif all_fallback:
            pool = all_fallback
            persistence_fallback_used = True
        else:
            self._period_models[period_key] = None
            return None

        pool.sort(key=lambda item: (-item[0], item[1].seed))
        _, best_hmm, best_alpha_tr = pool[0]

        if persistence_fallback_used:
            raw_min_diag = float(np.min(np.diag(best_hmm.A)))
            logger.warning(
                "M2-%s (%d-state) period %s: all %d seeds violated min(diag(A)) >= %.2f "
                "(best raw min_diag=%.4f); applying deterministic diagonal regularization.",
                self.timeframe,
                self.n_states,
                period_key,
                len(self.seeds),
                self.min_diag_persistence,
                raw_min_diag,
            )
            best_hmm.A = _regularize_transition_matrix(best_hmm.A, self.min_diag_persistence)
            best_alpha_tr, best_ll_reg = best_hmm._forward_filter_log_space(
                X_train_std, init_prior=None
            )
            best_hmm.log_likelihood = best_ll_reg

        min_diag_final = float(np.min(np.diag(best_hmm.A)))

        s2r, r2s = align_hmm_states_deterministic(
            best_alpha_tr, raw_train[:, 0], n_states=self.n_states
        )
        terminal_alpha = best_alpha_tr[-1].copy()

        fitted = _FittedPeriodModel(
            period_key=period_key,
            model=best_hmm,
            feat_mean=feat_mean,
            feat_std=feat_std,
            state_to_regime=s2r,
            regime_to_state=r2s,
            train_terminal_alpha=terminal_alpha,
            train_samples=train_end_idx,
            selected_seed=best_hmm.seed,
            valid_seed_count=len(valid_candidates),
            min_diag_A=min_diag_final,
            persistence_fallback=persistence_fallback_used,
        )
        self._period_models[period_key] = fitted
        return fitted

    def _update_regime_from_alpha(
        self,
        alpha: np.ndarray,
        fitted: _FittedPeriodModel,
    ) -> None:
        probs = {
            reg.value: float(alpha[idx])
            for idx, reg in fitted.state_to_regime.items()
        }
        self._last_probs = probs
        bear_idx = fitted.regime_to_state[RegimeState.BEAR_CRASH]
        p_bear = float(alpha[bear_idx])

        if not self.use_hysteresis:
            best_k = int(np.argmax(alpha))
            self._state = fitted.state_to_regime[best_k]
            self._last_reason = "hmm_map"
            return

        if self._state == RegimeState.BEAR_CRASH:
            if p_bear <= self.exit_bear_prob:
                if self.n_states == 2:
                    self._state = RegimeState.NORMAL
                else:
                    bull_p = float(alpha[fitted.regime_to_state[RegimeState.TREND_BULL]])
                    chop_p = float(alpha[fitted.regime_to_state[RegimeState.RANGE_CHOP]])
                    self._state = (
                        RegimeState.TREND_BULL if bull_p >= chop_p else RegimeState.RANGE_CHOP
                    )
                self._last_reason = "hmm_hysteresis_bear_exit"
        else:
            if p_bear >= self.enter_bear_prob:
                self._state = RegimeState.BEAR_CRASH
                self._last_reason = "hmm_hysteresis_bear_enter"
            elif self.n_states == 3:
                bull_p = float(alpha[fitted.regime_to_state[RegimeState.TREND_BULL]])
                chop_p = float(alpha[fitted.regime_to_state[RegimeState.RANGE_CHOP]])
                self._state = (
                    RegimeState.TREND_BULL if bull_p >= chop_p else RegimeState.RANGE_CHOP
                )
                self._last_reason = "hmm_non_bear_argmax"
            else:
                self._state = RegimeState.NORMAL
                self._last_reason = "hmm_normal"

    def evaluate(self, decision_ts: int) -> AllocationDecision:
        """Advance strictly causal forward filtering up to decision_ts and return decision."""
        ts = int(decision_ts)
        if self._last_eval_ts is not None and ts < self._last_eval_ts:
            self.reset()

        # P1-2 Warmup guard: strictly refuse to initialize cursor or fit EM before oos_start_ts
        if self.oos_start_ts is not None and ts < self.oos_start_ts:
            self._last_eval_ts = ts
            default_state = RegimeState.NORMAL if self.n_states == 2 else RegimeState.RANGE_CHOP
            if self.routing_policy is not None:
                active = self.routing_policy.active_for(default_state)
                weights = self.routing_policy.weights_for(default_state)
            else:
                active = REGIME_ACTIVE_STRATEGIES[default_state]
                target_w = REGIME_TARGET_WEIGHTS.get(default_state)
                if target_w is not None:
                    weights = {sid: float(target_w.get(sid, 0.0)) for sid in ALL_STRATEGY_IDS}
                else:
                    eq_w = min(0.50, 1.0 / len(active))
                    weights = {sid: (eq_w if sid in active else 0.0) for sid in ALL_STRATEGY_IDS}
            return AllocationDecision(
                as_of_ts=ts,
                regime=default_state,
                active_strategies=active,
                weights=weights,
                regime_probs={},
                circuit_breaker_active=False,
                reason="warmup_pre_oos",
                diagnostics={
                    "timeframe": self.timeframe,
                    "period_key": None,
                    "selected_seed": None,
                    "valid_seed_count": 0,
                    "train_samples": 0,
                    "min_diag_A": None,
                    "persistence_fallback": False,
                },
            )

        if not self._initialized_cursor:
            # Jump cursor to the start of the first OOS period to avoid fitting unused pre-OOS years.
            # Because each period model hands off cleanly from its own train_terminal_alpha,
            # skipping earlier pre-OOS periods is mathematically identical and strictly causal.
            anchor_ts = self.oos_start_ts if self.oos_start_ts is not None else ts
            start_pkey = _period_key_for_ts(anchor_ts, self.timeframe)
            start_boundary = _period_start_ts(start_pkey, self.timeframe)
            self._cursor = bisect_right(self._obs_ts, start_boundary)
            self._initialized_cursor = True
            # Initialize boundary state from the period's training terminal alpha if available
            init_fitted = self._fit_period_model(start_pkey)
            if init_fitted is not None:
                self._current_period = start_pkey
                self._current_alpha = init_fitted.train_terminal_alpha.copy()
                self._update_regime_from_alpha(self._current_alpha, init_fitted)

        while self._cursor < len(self._obs_ts) and self._obs_ts[self._cursor] <= ts:
            bar_obs_ts = self._obs_ts[self._cursor]
            pkey = _period_key_for_ts(bar_obs_ts - 1, self.timeframe)
            fitted = self._fit_period_model(pkey)

            if fitted is not None:
                x_raw = self._raw_X[self._cursor]
                x_std = (x_raw - fitted.feat_mean) / fitted.feat_std
                if self._current_period != pkey:
                    self._current_period = pkey
                    prev_alpha = fitted.train_terminal_alpha
                else:
                    prev_alpha = self._current_alpha

                self._current_alpha = fitted.model.filter_step(x_std, prev_alpha)
                self._update_regime_from_alpha(self._current_alpha, fitted)

            self._cursor += 1

        self._last_eval_ts = ts
        if self.routing_policy is not None:
            active = self.routing_policy.active_for(self._state)
            weights = self.routing_policy.weights_for(self._state)
        else:
            active = REGIME_ACTIVE_STRATEGIES[self._state]
            target_w = REGIME_TARGET_WEIGHTS.get(self._state)
            if target_w is not None:
                weights = {sid: float(target_w.get(sid, 0.0)) for sid in ALL_STRATEGY_IDS}
            else:
                eq_w = min(0.50, 1.0 / len(active))
                weights = {sid: (eq_w if sid in active else 0.0) for sid in ALL_STRATEGY_IDS}

        cur_fitted = (
            self._period_models.get(self._current_period)
            if self._current_period is not None
            else None
        )
        return AllocationDecision(
            as_of_ts=ts,
            regime=self._state,
            active_strategies=active,
            weights=weights,
            regime_probs=dict(self._last_probs),
            circuit_breaker_active=False,
            reason=self._last_reason,
            diagnostics={
                "timeframe": self.timeframe,
                "period_key": self._current_period,
                "selected_seed": cur_fitted.selected_seed if cur_fitted else None,
                "valid_seed_count": cur_fitted.valid_seed_count if cur_fitted else 0,
                "train_samples": cur_fitted.train_samples if cur_fitted else 0,
                "min_diag_A": cur_fitted.min_diag_A if cur_fitted else None,
                "persistence_fallback": cur_fitted.persistence_fallback if cur_fitted else False,
            },
        )


__all__ = [
    "DEFAULT_SEEDS",
    "DiagonalGaussianHMM",
    "CausalExpandingHMMRouter",
    "align_hmm_states_deterministic",
]
