# -*- coding: utf-8 -*-
"""滚动 Walk-Forward 样本外验证、滚动切片评估与复利 Monte Carlo 回撤审计。"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import random
import statistics
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from exbacktest.validation.plateau import PlateauCandidate, rank_plateau_candidates
from exbacktest.validation.robustness import (
    DSRResult,
    PBOResult,
    build_cscv_score_matrix,
    compute_deflated_sharpe_ratio,
    compute_pbo_cscv,
)
from exbacktest.validation.runner import (
    EvalSummary,
    EvaluatorFn,
    _eval_one_task,
    evaluate_grid,
)
from exbacktest.validation.spec import (
    GatePolicy,
    GridPoint,
    ObjectiveSpec,
    ParamGrid,
    TimeRange,
    WalkForwardFold,
    serialize_param_value,
)

__all__ = [
    "FoldResult",
    "MonteCarloSummary",
    "SliceEvalResult",
    "WalkForwardResult",
    "compute_monte_carlo_drawdown",
    "run_rolling_slices",
    "run_walk_forward",
]


@dataclass(frozen=True)
class FoldResult:
    """单个 Walk-Forward 折叠的 IS 选参与 OOS 验收结果。"""

    fold: WalkForwardFold
    status: str  # "ok" | "no_valid_is_candidate"
    is_valid_candidates: int
    selected_candidate: Optional[PlateauCandidate]
    oos_standard: Optional[EvalSummary]
    oos_stress: Optional[EvalSummary]
    oos_is_return_ratio: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fold": self.fold.to_dict(),
            "status": self.status,
            "is_valid_candidates": self.is_valid_candidates,
            "selected_candidate": (
                self.selected_candidate.to_dict()
                if self.selected_candidate is not None
                else None
            ),
            "oos_standard": (
                self.oos_standard.to_dict() if self.oos_standard is not None else None
            ),
            "oos_stress": (
                self.oos_stress.to_dict() if self.oos_stress is not None else None
            ),
            "oos_is_return_ratio": (
                round(self.oos_is_return_ratio, 4)
                if self.oos_is_return_ratio is not None
                and math.isfinite(self.oos_is_return_ratio)
                else None
            ),
        }


@dataclass(frozen=True)
class MonteCarloSummary:
    """基于 OOS 交易收益率序列的 Bootstrap 重采样回撤分布。"""

    iterations: int
    seed: int
    trade_count: int
    compounding: bool
    p50_max_dd_pct: float
    p95_max_dd_pct: float
    p99_max_dd_pct: float
    prob_net_loss: float
    block_size: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iterations": self.iterations,
            "seed": self.seed,
            "trade_count": self.trade_count,
            "compounding": self.compounding,
            "block_size": self.block_size,
            "p50_max_dd_pct": round(self.p50_max_dd_pct, 4),
            "p95_max_dd_pct": round(self.p95_max_dd_pct, 4),
            "p99_max_dd_pct": round(self.p99_max_dd_pct, 4),
            "prob_net_loss": round(self.prob_net_loss, 4),
        }


@dataclass(frozen=True)
class SliceEvalResult:
    """固定参数在单个滚动时间切片上的标准/压力表现。"""

    window: TimeRange
    standard: EvalSummary
    stress: EvalSummary

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window": self.window.to_dict(),
            "standard": self.standard.to_dict(),
            "stress": self.stress.to_dict(),
        }


@dataclass(frozen=True)
class WalkForwardResult:
    """Walk-Forward 样本外验证汇总结果。"""

    folds: Tuple[FoldResult, ...]
    valid_fold_count: int
    total_fold_count: int
    stitched_oos_return_pct: float
    stitched_oos_stress_return_pct: float
    positive_oos_fold_ratio: float
    positive_oos_stress_fold_ratio: float
    median_oos_is_return_ratio: Optional[float]
    parameter_stability: Dict[str, Dict[str, Any]]
    monte_carlo: Optional[MonteCarloSummary]
    verdict: str  # "PASS" | "WARN" | "FAIL" | "INSUFFICIENT_SAMPLE"
    verdict_reasons: Tuple[str, ...]
    block_bootstrap: Optional[MonteCarloSummary] = None
    dsr: Optional[DSRResult] = None
    cscv_pbo: Optional[PBOResult] = None
    oos_trade_count: int = 0
    dd_gate_degraded_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_fold_count": self.total_fold_count,
            "valid_fold_count": self.valid_fold_count,
            "stitched_oos_return_pct": round(self.stitched_oos_return_pct, 4),
            "stitched_oos_stress_return_pct": round(
                self.stitched_oos_stress_return_pct, 4
            ),
            "positive_oos_fold_ratio": round(self.positive_oos_fold_ratio, 4),
            "positive_oos_stress_fold_ratio": round(
                self.positive_oos_stress_fold_ratio, 4
            ),
            "median_oos_is_return_ratio": (
                round(self.median_oos_is_return_ratio, 4)
                if self.median_oos_is_return_ratio is not None
                and math.isfinite(self.median_oos_is_return_ratio)
                else None
            ),
            "parameter_stability": self.parameter_stability,
            "monte_carlo": (
                self.monte_carlo.to_dict() if self.monte_carlo is not None else None
            ),
            "block_bootstrap": (
                self.block_bootstrap.to_dict()
                if self.block_bootstrap is not None
                else None
            ),
            "dsr": self.dsr.to_dict() if self.dsr is not None else None,
            "cscv_pbo": self.cscv_pbo.to_dict() if self.cscv_pbo is not None else None,
            "oos_trade_count": self.oos_trade_count,
            "dd_gate_degraded_reason": self.dd_gate_degraded_reason,
            "verdict": self.verdict,
            "verdict_reasons": list(self.verdict_reasons),
            "folds": [f.to_dict() for f in self.folds],
        }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_monte_carlo_drawdown(
    trade_returns: Sequence[float],
    *,
    iterations: int = 1000,
    seed: int = 42,
    compounding: bool = True,
    block_size: int = 1,
) -> Optional[MonteCarloSummary]:
    """对单笔交易收益率（按交易前权益归一化 ``pnl_i / pre_eq_i``）做有放回 Bootstrap。

    支持 i.i.d. 单笔抽样（``block_size=1``）与 Circular Block Bootstrap（``block_size>1`` 或
    ``block_size=0`` 自动取 ``max(1, round(n ** (1/3)))``），保留收益自相关与连亏聚集效应。
    默认采用几何复利路径 ``eq = max(0.0, eq * max(0.0, 1.0 + r))``。
    """
    if block_size < 0:
        raise ValueError(f"block_size 不能为负: {block_size}")

    returns = [float(r) for r in trade_returns if math.isfinite(float(r))]
    n = len(returns)
    if n == 0 or iterations <= 0:
        return None

    if block_size == 0:
        eff_block = max(1, int(round(n ** (1.0 / 3.0))))
    else:
        eff_block = min(n, int(block_size))

    rng = random.Random(seed)
    max_dds: List[float] = []
    loss_count = 0

    for _ in range(iterations):
        eq = 1.0
        peak = 1.0
        worst_dd = 0.0
        if eff_block == 1:
            for _ in range(n):
                r = returns[rng.randrange(n)]
                if compounding:
                    eq = max(0.0, eq * max(0.0, 1.0 + r))
                else:
                    eq = max(0.0, eq + r)
                if eq > peak:
                    peak = eq
                elif peak > 0.0:
                    dd = (peak - eq) / peak * 100.0
                    if dd > worst_dd:
                        worst_dd = dd
        else:
            sampled = 0
            while sampled < n:
                start = rng.randrange(n)
                take = min(eff_block, n - sampled)
                for offset in range(take):
                    r = returns[(start + offset) % n]
                    if compounding:
                        eq = max(0.0, eq * max(0.0, 1.0 + r))
                    else:
                        eq = max(0.0, eq + r)
                    if eq > peak:
                        peak = eq
                    elif peak > 0.0:
                        dd = (peak - eq) / peak * 100.0
                        if dd > worst_dd:
                            worst_dd = dd
                sampled += take
        max_dds.append(worst_dd)
        if eq < 1.0:
            loss_count += 1

    max_dds.sort()
    return MonteCarloSummary(
        iterations=iterations,
        seed=seed,
        trade_count=n,
        compounding=compounding,
        p50_max_dd_pct=_percentile(max_dds, 0.50),
        p95_max_dd_pct=_percentile(max_dds, 0.95),
        p99_max_dd_pct=_percentile(max_dds, 0.99),
        prob_net_loss=loss_count / iterations,
        block_size=eff_block,
    )


def _compound_returns_pct(returns_pct: Sequence[float]) -> float:
    eq = 1.0
    for r in returns_pct:
        if not math.isfinite(r):
            return -100.0
        factor = 1.0 + (r / 100.0)
        if factor <= 0.0:
            return -100.0
        eq *= factor
    return (eq - 1.0) * 100.0


def _geometric_daily_return(total_return_pct: float, days: float) -> Optional[float]:
    if not math.isfinite(total_return_pct) or days <= 0.0:
        return None
    factor = 1.0 + total_return_pct / 100.0
    if factor <= 0.0:
        return -1.0
    return (factor ** (1.0 / days)) - 1.0


def run_walk_forward(
    *,
    grid: ParamGrid,
    folds: Sequence[WalkForwardFold],
    evaluator: EvaluatorFn,
    gate: GatePolicy,
    objective: ObjectiveSpec,
    std_penalty: float = 0.50,
    max_neighbor_fail_ratio: float = 0.40,
    is_min_round_trips: Optional[int] = None,
    oos_min_round_trips: Optional[int] = None,
    mc_iterations: int = 1000,
    mc_seed: int = 42,
    mc_block_size: int = 0,
    purge_bars: int = 0,
    embargo_bars: int = 0,
    cscv_slices: int = 8,
    executor: Optional[ProcessPoolExecutor] = None,
) -> WalkForwardResult:
    """执行严格因果的 Walk-Forward 滚动样本外验证（含带成本 Block Bootstrap、DSR 与 CSCV-PBO 强制门控）。"""
    fold_results: List[FoldResult] = []
    oos_std_returns: List[float] = []
    oos_stress_returns: List[float] = []
    oos_is_ratios: List[float] = []
    oos_trade_returns: List[float] = []
    oos_stress_trade_returns: List[float] = []
    oos_std_bar_returns: List[float] = []
    oos_stress_bar_returns: List[float] = []
    cand_bar_returns_by_coords: Dict[Tuple[int, ...], List[float]] = {}
    cand_fold_scores_by_coords: Dict[Tuple[int, ...], List[float]] = {}
    oos_trade_count = 0
    selected_param_history: Dict[str, List[Any]] = {name: [] for name in grid.axis_names}
    any_oos_liquidation = False
    oos_dd_breach_folds: List[int] = []
    oos_min_rt = oos_min_round_trips if oos_min_round_trips is not None else 1

    for fold in folds:
        is_evals = evaluate_grid(
            grid=grid,
            window=fold.is_window,
            evaluator=evaluator,
            gate=gate,
            objective=objective,
            stress=False,
            min_round_trips_override=is_min_round_trips,
            executor=executor,
        )
        for ev in is_evals:
            cand_fold_scores_by_coords.setdefault(ev.coords, []).append(ev.raw_score)
            if ev.bar_returns:
                cand_bar_returns_by_coords.setdefault(ev.coords, []).extend(ev.bar_returns)

        # 单次全量排序，避免重复调用 rank_plateau_candidates
        all_accepted = rank_plateau_candidates(
            is_evals,
            grid,
            std_penalty=std_penalty,
            max_neighbor_fail_ratio=max_neighbor_fail_ratio,
            top_k=0,
        )

        if not all_accepted:
            fold_results.append(
                FoldResult(
                    fold=fold,
                    status="no_valid_is_candidate",
                    is_valid_candidates=0,
                    selected_candidate=None,
                    oos_standard=None,
                    oos_stress=None,
                    oos_is_return_ratio=None,
                )
            )
            continue

        chosen = all_accepted[0]
        for k in grid.axis_names:
            selected_param_history[k].append(serialize_param_value(chosen.params[k]))

        # OOS 标准与压力评估：若有进程池则直接复用，主进程无需重复初始化 Feed
        oos_tasks = [
            (
                evaluator,
                GridPoint(coords=chosen.coords, params=dict(chosen.params)),
                fold.oos_window,
                False,
                gate,
                objective,
                oos_min_rt,
            ),
            (
                evaluator,
                GridPoint(coords=chosen.coords, params=dict(chosen.params)),
                fold.oos_window,
                True,
                gate,
                objective,
                oos_min_rt,
            ),
        ]
        if executor is not None:
            oos_std, oos_stress = list(executor.map(_eval_one_task, oos_tasks))
        else:
            oos_std = _eval_one_task(oos_tasks[0])
            oos_stress = _eval_one_task(oos_tasks[1])

        if oos_std.liquidation_count > 0 or oos_stress.liquidation_count > 0:
            any_oos_liquidation = True

        dd_limit = float(gate.max_drawdown_pct)
        stress_dd_limit = (
            float(gate.max_stress_drawdown_pct)
            if gate.max_stress_drawdown_pct is not None
            else dd_limit * 1.15
        )
        if (
            (math.isfinite(oos_std.max_drawdown_pct) and oos_std.max_drawdown_pct > dd_limit)
            or (
                gate.require_stress_pass
                and math.isfinite(oos_stress.max_drawdown_pct)
                and oos_stress.max_drawdown_pct > stress_dd_limit
            )
        ):
            oos_dd_breach_folds.append(fold.fold_id)

        oos_std_returns.append(oos_std.total_return_pct)
        oos_stress_returns.append(oos_stress.total_return_pct)
        oos_trade_returns.extend(oos_std.round_trip_returns)
        oos_stress_trade_returns.extend(oos_stress.round_trip_returns)
        if oos_std.bar_returns:
            oos_std_bar_returns.extend(oos_std.bar_returns)
        if oos_stress.bar_returns:
            oos_stress_bar_returns.extend(oos_stress.bar_returns)
        oos_trade_count += max(
            int(oos_stress.total_round_trips),
            len(oos_stress.round_trip_returns),
        )

        # 使用几何日收益率计算 OOS/IS 衰减比（避免复利策略跨时长线性缩放偏差）
        is_days = max(
            1e-9,
            (fold.is_window.eval_end_ts - fold.is_window.eval_start_ts) / 86_400_000.0,
        )
        oos_days = max(
            1e-9,
            (fold.oos_window.eval_end_ts - fold.oos_window.eval_start_ts) / 86_400_000.0,
        )
        is_geo = _geometric_daily_return(chosen.center_eval.total_return_pct, is_days)
        oos_geo = _geometric_daily_return(oos_std.total_return_pct, oos_days)
        ratio: Optional[float] = (
            (oos_geo / is_geo)
            if (is_geo is not None and oos_geo is not None and is_geo > 1e-9)
            else None
        )
        if ratio is not None and math.isfinite(ratio):
            oos_is_ratios.append(ratio)

        fold_results.append(
            FoldResult(
                fold=fold,
                status="ok",
                is_valid_candidates=len(all_accepted),
                selected_candidate=chosen,
                oos_standard=oos_std,
                oos_stress=oos_stress,
                oos_is_return_ratio=ratio,
            )
        )

    total_folds = len(folds)
    valid_folds = len(oos_std_returns)
    stitched_std = _compound_returns_pct(oos_std_returns) if valid_folds > 0 else 0.0
    stitched_stress = (
        _compound_returns_pct(oos_stress_returns) if valid_folds > 0 else 0.0
    )
    pos_std_ratio = (
        sum(1 for r in oos_std_returns if math.isfinite(r) and r > 0.0) / valid_folds
        if valid_folds > 0
        else 0.0
    )
    pos_stress_ratio = (
        sum(1 for r in oos_stress_returns if math.isfinite(r) and r > 0.0) / valid_folds
        if valid_folds > 0
        else 0.0
    )
    med_ratio = float(statistics.median(oos_is_ratios)) if oos_is_ratios else None

    stability: Dict[str, Dict[str, Any]] = {}
    for name, vals in selected_param_history.items():
        counts = Counter(vals)
        if counts:
            mode_val, mode_cnt = counts.most_common(1)[0]
            stability[name] = {
                "mode": mode_val,
                "mode_ratio": round(mode_cnt / len(vals), 4),
                "unique_count": len(counts),
                "counts": dict(counts),
            }
        else:
            stability[name] = {
                "mode": None,
                "mode_ratio": 0.0,
                "unique_count": 0,
                "counts": {},
            }

    mc = compute_monte_carlo_drawdown(
        oos_trade_returns,
        iterations=mc_iterations,
        seed=mc_seed,
        compounding=True,
    )
    # P2-02: Block Bootstrap 切换为带成本的 oos_stress 交易收益率序列
    block_bs = compute_monte_carlo_drawdown(
        oos_stress_trade_returns,
        iterations=mc_iterations,
        seed=mc_seed,
        compounding=True,
        block_size=mc_block_size,
    )
    dd_gate_degraded_reason: Optional[str] = None
    if block_bs is None and valid_folds > 0:
        dd_gate_degraded_reason = "oos_stress 交易收益率样本为空，block_bs 不可用，已降级为 OOS 实测最大回撤门控"

    # P2-02: 自动计算非年化 DSR（优先带成本 oos_stress 逐 bar 收益，其次 oos_std，最后回退逐笔收益）
    dsr_series: Sequence[float] = ()
    for cand_seq in (
        oos_stress_bar_returns,
        oos_std_bar_returns,
        oos_stress_trade_returns,
        oos_trade_returns,
    ):
        if len(cand_seq) >= 10:
            dsr_series = cand_seq
            break
    dsr_res: Optional[DSRResult] = (
        compute_deflated_sharpe_ratio(dsr_series, n_trials=grid.total_candidates())
        if dsr_series
        else None
    )

    # P2-02: 自动计算 CSCV-PBO（含切片边界 Purge + Embargo）
    cscv_pbo: Optional[PBOResult] = None
    sorted_coords = sorted(cand_bar_returns_by_coords.keys())
    if len(sorted_coords) >= 2:
        aligned_series = [cand_bar_returns_by_coords[c] for c in sorted_coords]
        if len({len(s) for s in aligned_series}) == 1:
            max_even = max(4, int(cscv_slices) - (int(cscv_slices) % 2))
            for s_try in range(max_even, 3, -2):
                mat = build_cscv_score_matrix(
                    aligned_series,
                    n_slices=s_try,
                    metric="sharpe",
                    purge_bars=max(0, int(purge_bars)),
                    embargo_bars=max(0, int(embargo_bars)),
                )
                if mat:
                    cscv_pbo = compute_pbo_cscv(mat, seed=mc_seed)
                    break
    if cscv_pbo is None and len(cand_fold_scores_by_coords) >= 2:
        score_coords = sorted(cand_fold_scores_by_coords.keys())
        score_rows = [cand_fold_scores_by_coords[c] for c in score_coords]
        min_len = min((len(r) for r in score_rows), default=0)
        even_len = min_len - (min_len % 2)
        if even_len >= 4:
            trimmed = [r[:even_len] for r in score_rows]
            cscv_pbo = compute_pbo_cscv(trimmed, seed=mc_seed)

    # 综合判定（Fail-Closed）
    reasons: List[str] = []
    dd_limit_stress = (
        float(gate.max_stress_drawdown_pct)
        if gate.max_stress_drawdown_pct is not None
        else float(gate.max_drawdown_pct)
    )
    if total_folds == 0:
        verdict = "FAIL"
        reasons.append("数据时间跨度不足，无法生成任何 Walk-Forward 折叠")
    elif valid_folds == 0:
        verdict = "FAIL"
        reasons.append("所有 IS 折叠均无通过门禁的高原候选参数")
    elif any_oos_liquidation and gate.require_zero_liquidations:
        verdict = "FAIL"
        reasons.append("OOS 样本外阶段触发强平")
    elif stitched_std <= 0.0 or (gate.require_stress_pass and stitched_stress <= 0.0):
        verdict = "FAIL"
        if stitched_std <= 0.0:
            reasons.append(f"OOS 拼接标准净收益为负 ({stitched_std:.2f}%)")
        if gate.require_stress_pass and stitched_stress <= 0.0:
            reasons.append(f"OOS 拼接压力净收益为负 ({stitched_stress:.2f}%)")
    else:
        warn_flags: List[str] = []
        if valid_folds < total_folds:
            warn_flags.append(f"部分 IS 折叠无合格高原 ({valid_folds}/{total_folds})")
        if oos_dd_breach_folds:
            warn_flags.append(f"部分 OOS 折叠回撤超门禁 (folds={oos_dd_breach_folds})")
        if pos_std_ratio < 0.5:
            warn_flags.append(f"正收益 OOS 折叠占比偏低 ({pos_std_ratio:.0%})")
        if med_ratio is not None and med_ratio < 0.3:
            warn_flags.append(f"OOS/IS 收益衰减显著 (中位数={med_ratio:.2f})")
        # P2-02: 回撤门控切换为带成本 oos_stress 的 block_bs.p95_max_dd_pct（不可用时显式降级并标注原因）
        if block_bs is not None:
            if block_bs.p95_max_dd_pct > dd_limit_stress:
                warn_flags.append(
                    f"Block Bootstrap (oos_stress) P95 回撤超门禁 "
                    f"({block_bs.p95_max_dd_pct:.2f}%>{dd_limit_stress:.2f}%)"
                )
        elif dd_gate_degraded_reason is not None:
            warn_flags.append(dd_gate_degraded_reason)

        if warn_flags:
            verdict = "WARN"
            reasons.extend(warn_flags)
        else:
            verdict = "PASS"
            reasons.append("OOS 标准与压力拼接收益均为正，无强平且稳定性达标")

    # P2-02: 统计门控强制通电（DSR / CSCV-PBO / INSUFFICIENT_SAMPLE 直接否决 verdict）
    if (gate.min_dsr is not None or gate.max_pbo is not None) and valid_folds > 0:
        ok_rob, rob_reasons = gate.check_robustness(
            dsr_prob=dsr_res.dsr_prob if dsr_res is not None else None,
            pbo=cscv_pbo.pbo if cscv_pbo is not None else None,
            sample_count=oos_trade_count,
        )
        if not ok_rob:
            is_insuff = any("INSUFFICIENT_SAMPLE" in r for r in rob_reasons)
            if is_insuff:
                if verdict != "FAIL":
                    verdict = "INSUFFICIENT_SAMPLE"
            else:
                verdict = "FAIL"
            reasons.extend(rob_reasons)

    return WalkForwardResult(
        folds=tuple(fold_results),
        valid_fold_count=valid_folds,
        total_fold_count=total_folds,
        stitched_oos_return_pct=stitched_std,
        stitched_oos_stress_return_pct=stitched_stress,
        positive_oos_fold_ratio=pos_std_ratio,
        positive_oos_stress_fold_ratio=pos_stress_ratio,
        median_oos_is_return_ratio=med_ratio,
        parameter_stability=stability,
        monte_carlo=mc,
        verdict=verdict,
        verdict_reasons=tuple(reasons),
        block_bootstrap=block_bs,
        dsr=dsr_res,
        cscv_pbo=cscv_pbo,
        oos_trade_count=oos_trade_count,
        dd_gate_degraded_reason=dd_gate_degraded_reason,
    )


def run_rolling_slices(
    *,
    params: Mapping[str, Any],
    coords: Tuple[int, ...],
    slices: Sequence[TimeRange],
    evaluator: EvaluatorFn,
    gate: GatePolicy,
    objective: ObjectiveSpec,
    min_round_trips_override: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> List[SliceEvalResult]:
    """用固定冻结参数跑所有滚动切片（标准 + 压力模式，支持复用进程池）。"""
    tasks = []
    for sl in slices:
        tasks.append(
            (
                evaluator,
                GridPoint(coords=coords, params=dict(params)),
                sl,
                False,
                gate,
                objective,
                min_round_trips_override,
            )
        )
        tasks.append(
            (
                evaluator,
                GridPoint(coords=coords, params=dict(params)),
                sl,
                True,
                gate,
                objective,
                min_round_trips_override,
            )
        )

    if executor is not None and tasks:
        evals = list(executor.map(_eval_one_task, tasks))
    else:
        evals = [_eval_one_task(t) for t in tasks]

    out: List[SliceEvalResult] = []
    for idx, sl in enumerate(slices):
        out.append(
            SliceEvalResult(
                window=sl,
                standard=evals[2 * idx],
                stress=evals[2 * idx + 1],
            )
        )
    return out
