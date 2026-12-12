# -*- coding: utf-8 -*-
"""量化回测稳健性校验模块（纯 Python 标准库，零 numpy/scipy 依赖）。

提供：
1. 严格非年化 Deflated Sharpe Ratio（DSR，Bailey & López de Prado 2014）；
2. CSCV 等切片 Probability of Backtest Overfitting（PBO，Bailey et al. 2017）。
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import random
import statistics
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

__all__ = [
    "DSRResult",
    "PBOResult",
    "build_cscv_score_matrix",
    "compute_deflated_sharpe_ratio",
    "compute_pbo_cscv",
]

# 欧拉-马歇罗尼常数 γ
_EULER_GAMMA = 0.5772156649015329
_SQRT2 = math.sqrt(2.0)

# Acklam 9 位精度标准正态逆 CDF 有理逼近系数（相对误差 < 1.15e-9）
_ACKLAM_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)
_ACKLAM_P_LOW = 0.02425
_ACKLAM_P_HIGH = 1.0 - _ACKLAM_P_LOW


def _norm_cdf(z: float) -> float:
    """标准正态分布累计分布函数 Φ(z)。"""
    return 0.5 * (1.0 + math.erf(z / _SQRT2))


def _norm_ppf(p: float) -> float:
    """标准正态分布逆 CDF Φ⁻¹(p)，采用 Acklam 9 位精度有理逼近。"""
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        raise ValueError(f"p 必须位于开区间 (0, 1) 内: {p!r}")

    if p < _ACKLAM_P_LOW:
        q = math.sqrt(-2.0 * math.log(p))
        num = (
            ((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q + _ACKLAM_C[4]) * q
            + _ACKLAM_C[5]
        )
        den = (((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1.0
        return num / den

    if p <= _ACKLAM_P_HIGH:
        q = p - 0.5
        r = q * q
        num = (
            ((((_ACKLAM_A[0] * r + _ACKLAM_A[1]) * r + _ACKLAM_A[2]) * r + _ACKLAM_A[3]) * r + _ACKLAM_A[4]) * r
            + _ACKLAM_A[5]
        ) * q
        den = (
            ((((_ACKLAM_B[0] * r + _ACKLAM_B[1]) * r + _ACKLAM_B[2]) * r + _ACKLAM_B[3]) * r + _ACKLAM_B[4]) * r
            + 1.0
        )
        return num / den

    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = -(
        ((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q + _ACKLAM_C[4]) * q
        + _ACKLAM_C[5]
    )
    den = (((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1.0
    return num / den


def _clean_float(val: float, digits: int = 6) -> Optional[float]:
    if not math.isfinite(val):
        return None
    return round(float(val), digits)


@dataclass(frozen=True)
class DSRResult:
    """严格非年化 Deflated Sharpe Ratio（DSR）计算结果。"""

    dsr_prob: float
    z_score: float
    raw_sharpe: float
    expected_max_sharpe: float
    sharpe_std_error: float
    sample_count: int
    n_trials: int
    skewness: float
    excess_kurtosis: float
    trial_sr_std: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dsr_prob": _clean_float(self.dsr_prob, 6),
            "z_score": _clean_float(self.z_score, 6),
            "raw_sharpe": _clean_float(self.raw_sharpe, 6),
            "expected_max_sharpe": _clean_float(self.expected_max_sharpe, 6),
            "sharpe_std_error": _clean_float(self.sharpe_std_error, 6),
            "sample_count": self.sample_count,
            "n_trials": self.n_trials,
            "skewness": _clean_float(self.skewness, 6),
            "excess_kurtosis": _clean_float(self.excess_kurtosis, 6),
            "trial_sr_std": _clean_float(self.trial_sr_std, 6),
        }


@dataclass(frozen=True)
class PBOResult:
    """CSCV 等切片 Probability of Backtest Overfitting（PBO）计算结果。"""

    pbo: float
    median_logit: float
    prob_oos_loss: float
    n_candidates: int
    n_slices: int
    combinations_evaluated: int
    total_combinations: int
    sampled: bool
    high_overfit_risk: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pbo": _clean_float(self.pbo, 6),
            "median_logit": _clean_float(self.median_logit, 6),
            "prob_oos_loss": _clean_float(self.prob_oos_loss, 6),
            "n_candidates": self.n_candidates,
            "n_slices": self.n_slices,
            "combinations_evaluated": self.combinations_evaluated,
            "total_combinations": self.total_combinations,
            "sampled": self.sampled,
            "high_overfit_risk": self.high_overfit_risk,
        }


def compute_deflated_sharpe_ratio(
    period_returns: Sequence[float],
    *,
    n_trials: int = 1,
    risk_free_per_period: float = 0.0,
    trial_sr_variance: Optional[float] = None,
) -> Optional[DSRResult]:
    """基于同频单期收益序列计算严格非年化 Deflated Sharpe Ratio（DSR）。

    严禁接受外部年化 ``sharpe_ratio``，避免年化缩放因子与样本标准误量纲错配。
    """
    rf = float(risk_free_per_period)
    if not math.isfinite(rf):
        return None

    rets: List[float] = []
    for raw_r in period_returns:
        r = float(raw_r)
        if math.isfinite(r):
            rets.append(r)

    t_count = len(rets)
    if t_count < 10:
        return None

    mean_r = sum(rets) / t_count
    diffs = [r - mean_r for r in rets]
    var_r = sum(d * d for d in diffs) / (t_count - 1)
    std_r = math.sqrt(var_r)
    if not math.isfinite(std_r) or std_r <= 1e-12:
        return None

    sr_raw = (mean_r - rf) / std_r
    m3 = sum(d * d * d for d in diffs) / t_count
    m4 = sum(d * d * d * d for d in diffs) / t_count
    skew = m3 / (std_r ** 3)
    kappa = m4 / (std_r ** 4)
    excess_kurt = kappa - 3.0

    eff_trials = max(1, int(n_trials))
    if eff_trials == 1:
        trial_sr_std = 0.0
        sr_star = 0.0
    else:
        if (
            trial_sr_variance is not None
            and math.isfinite(float(trial_sr_variance))
            and float(trial_sr_variance) > 0.0
        ):
            trial_sr_std = math.sqrt(float(trial_sr_variance))
        else:
            trial_sr_std = 1.0 / math.sqrt(t_count - 1)
        p1 = 1.0 - (1.0 / eff_trials)
        p2 = 1.0 - (1.0 / (eff_trials * math.e))
        sr_star = trial_sr_std * (
            (1.0 - _EULER_GAMMA) * _norm_ppf(p1) + _EULER_GAMMA * _norm_ppf(p2)
        )

    se_numerator = max(
        1e-12,
        1.0 - skew * sr_raw + ((kappa - 1.0) / 4.0) * (sr_raw * sr_raw),
    )
    sr_se = math.sqrt(se_numerator / (t_count - 1))
    z_score = (sr_raw - sr_star) / sr_se
    dsr_prob = max(0.0, min(1.0, _norm_cdf(z_score)))

    return DSRResult(
        dsr_prob=dsr_prob,
        z_score=z_score,
        raw_sharpe=sr_raw,
        expected_max_sharpe=sr_star,
        sharpe_std_error=sr_se,
        sample_count=t_count,
        n_trials=eff_trials,
        skewness=skew,
        excess_kurtosis=excess_kurt,
        trial_sr_std=trial_sr_std,
    )


def build_cscv_score_matrix(
    candidate_bar_returns: Sequence[Sequence[float]],
    *,
    n_slices: int = 16,
    metric: Literal["sharpe", "mean_return"] = "sharpe",
    purge_bars: int = 0,
    embargo_bars: int = 0,
) -> List[List[float]]:
    """将多候选等长 bar 收益序列按等长切片聚合为 N × S CSCV 绩效矩阵（支持切片边界 Purge + Embargo）。"""
    if metric not in ("sharpe", "mean_return"):
        raise ValueError(f"不支持的 CSCV metric: {metric!r}（仅支持 'sharpe' 或 'mean_return'）")
    if purge_bars < 0 or embargo_bars < 0:
        raise ValueError(f"purge_bars ({purge_bars}) 与 embargo_bars ({embargo_bars}) 不能为负")

    n_candidates = len(candidate_bar_returns)
    s_slices = int(n_slices)
    if n_candidates < 2 or s_slices < 4 or (s_slices % 2) != 0:
        return []

    lengths = {len(seq) for seq in candidate_bar_returns}
    if len(lengths) != 1:
        return []

    m_bars = next(iter(lengths))
    slice_len = m_bars // s_slices
    eff_slice_len = slice_len - int(purge_bars) - int(embargo_bars)
    min_slice_len = 2 if metric == "sharpe" else 1
    if eff_slice_len < min_slice_len:
        return []

    offset = m_bars % s_slices
    matrix: List[List[float]] = []

    for seq in candidate_bar_returns:
        row: List[float] = []
        for s_idx in range(s_slices):
            start = offset + s_idx * slice_len + int(embargo_bars)
            end = offset + (s_idx + 1) * slice_len - int(purge_bars)
            sl: List[float] = []
            for raw_v in seq[start:end]:
                v = float(raw_v)
                if not math.isfinite(v):
                    return []
                sl.append(v)

            n_eff = len(sl)
            mean_s = sum(sl) / n_eff
            if metric == "mean_return":
                row.append(mean_s)
            else:
                var_s = sum((x - mean_s) ** 2 for x in sl) / (n_eff - 1)
                std_s = math.sqrt(var_s)
                if std_s <= 1e-12:
                    row.append(0.0)
                else:
                    row.append(mean_s / std_s)
        matrix.append(row)

    return matrix


def compute_pbo_cscv(
    score_matrix: Sequence[Sequence[float]],
    *,
    max_combinations: int = 2000,
    seed: int = 42,
) -> Optional[PBOResult]:
    """基于 N × S 切片绩效矩阵执行 CSCV，计算过拟合概率 PBO。"""
    n_candidates = len(score_matrix)
    if n_candidates < 2 or max_combinations <= 0:
        return None

    row_lengths = {len(row) for row in score_matrix}
    if len(row_lengths) != 1:
        return None
    n_slices = next(iter(row_lengths))
    if n_slices < 4 or (n_slices % 2) != 0:
        return None

    mat: List[List[float]] = []
    for row in score_matrix:
        clean_row: List[float] = []
        for raw_v in row:
            v = float(raw_v)
            if not math.isfinite(v):
                return None
            clean_row.append(v)
        mat.append(clean_row)

    half = n_slices // 2
    total_combinations = math.comb(n_slices, half)

    if total_combinations <= max_combinations:
        combo_iter: Iterable[Tuple[int, ...]] = itertools.combinations(range(n_slices), half)
        sampled = False
    else:
        rng = random.Random(seed)
        seen: Set[Tuple[int, ...]] = set()
        sampled_combos: List[Tuple[int, ...]] = []
        while len(sampled_combos) < max_combinations:
            combo = tuple(sorted(rng.sample(range(n_slices), half)))
            if combo not in seen:
                seen.add(combo)
                sampled_combos.append(combo)
        combo_iter = sampled_combos
        sampled = True

    all_slices = tuple(range(n_slices))
    logits: List[float] = []
    oos_loss_count = 0

    for train_idx in combo_iter:
        train_set = set(train_idx)
        test_idx = tuple(s for s in all_slices if s not in train_set)

        best_i = 0
        best_is = -math.inf
        for i in range(n_candidates):
            row = mat[i]
            is_mean = sum(row[s] for s in train_idx) / half
            if is_mean > best_is:
                best_is = is_mean
                best_i = i

        oos_scores = [sum(mat[i][s] for s in test_idx) / half for i in range(n_candidates)]
        winner_oos = oos_scores[best_i]
        if winner_oos <= 0.0:
            oos_loss_count += 1

        # 1-indexed 升序平均并列秩（midrank），确保全相等时 ω_c = 0.5, λ_c = 0.0
        less_count = 0
        equal_count = 0
        for val in oos_scores:
            if val < winner_oos:
                less_count += 1
            elif val == winner_oos:
                equal_count += 1
        midrank = less_count + (equal_count + 1) / 2.0
        omega_c = midrank / (n_candidates + 1)
        logit_c = math.log(omega_c / (1.0 - omega_c))
        logits.append(logit_c)

    evaluated = len(logits)
    if evaluated == 0:
        return None

    pbo = sum(1 for lam in logits if lam <= 0.0) / evaluated
    median_logit = float(statistics.median(logits))
    prob_oos_loss = oos_loss_count / evaluated

    return PBOResult(
        pbo=pbo,
        median_logit=median_logit,
        prob_oos_loss=prob_oos_loss,
        n_candidates=n_candidates,
        n_slices=n_slices,
        combinations_evaluated=evaluated,
        total_combinations=total_combinations,
        sampled=sampled,
        high_overfit_risk=pbo > 0.50,
    )
