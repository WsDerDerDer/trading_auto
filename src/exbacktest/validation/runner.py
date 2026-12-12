# -*- coding: utf-8 -*-
"""参数稳健性验证执行器：支持单进程确定性执行与多进程并行复用 Feed。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from exbacktest.metrics import BacktestResult, compute_metrics
import json
from exbacktest.validation.comparison import (
    RunComparisonResult,
    ValidationFingerprint,
    build_validation_fingerprint,
    compare_validation_runs,
)
from exbacktest.validation.robustness import (
    build_cscv_score_matrix,
    compute_deflated_sharpe_ratio,
    compute_pbo_cscv,
)
from exbacktest.validation.spec import (
    GatePolicy,
    GridPoint,
    ObjectiveSpec,
    ParamGrid,
    TimeRange,
    ValidationConfig,
    serialize_param_value,
)

__all__ = [
    "AblationComparison",
    "EvalSummary",
    "StressCheckResult",
    "assemble_validation_report",
    "build_run_fingerprint",
    "evaluate_grid",
    "extract_bar_returns",
    "finalize_script_validation_run",
    "run_derivatives_ablation",
    "run_stress_checks",
    "summarize_backtest_result",
]


def _clean_float(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


@dataclass(frozen=True)
class EvalSummary:
    """单次回测的精简、可序列化评估摘要。"""

    coords: Tuple[int, ...]
    params: Dict[str, Any]
    window_name: str
    mode: str  # "standard" | "stress"
    total_return_pct: float
    max_drawdown_pct: float
    profit_factor: Optional[float]
    calmar_ratio: Optional[float]
    sharpe_ratio: Optional[float]
    win_rate_pct: Optional[float]
    total_round_trips: int
    liquidation_count: int
    initial_equity: float
    final_equity: float
    round_trip_pnls: Tuple[float, ...]
    round_trip_returns: Tuple[float, ...]
    passed_gate: bool
    gate_reasons: Tuple[str, ...]
    raw_score: float
    elapsed_sec: float
    bar_returns: Tuple[float, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coords": list(self.coords),
            "params": {k: serialize_param_value(v) for k, v in self.params.items()},
            "window_name": self.window_name,
            "mode": self.mode,
            "total_return_pct": _clean_float(self.total_return_pct, 4),
            "max_drawdown_pct": _clean_float(self.max_drawdown_pct, 4),
            "profit_factor": _clean_float(self.profit_factor, 4),
            "calmar_ratio": _clean_float(self.calmar_ratio, 4),
            "sharpe_ratio": _clean_float(self.sharpe_ratio, 4),
            "win_rate_pct": _clean_float(self.win_rate_pct, 2),
            "total_round_trips": self.total_round_trips,
            "liquidation_count": self.liquidation_count,
            "initial_equity": _clean_float(self.initial_equity, 2),
            "final_equity": _clean_float(self.final_equity, 2),
            "passed_gate": self.passed_gate,
            "gate_reasons": list(self.gate_reasons),
            "raw_score": _clean_float(self.raw_score, 6),
            "elapsed_sec": _clean_float(self.elapsed_sec, 4),
        }


@dataclass(frozen=True)
class StressCheckResult:
    """单个高原候选点在标准模式 vs 严苛压力模式下的对比结果。"""

    coords: Tuple[int, ...]
    params: Dict[str, Any]
    standard_eval: EvalSummary
    stress_eval: EvalSummary
    stress_retention_ratio: Optional[float]
    passed_stress_gate: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coords": list(self.coords),
            "params": {k: serialize_param_value(v) for k, v in self.params.items()},
            "standard": self.standard_eval.to_dict(),
            "stress": self.stress_eval.to_dict(),
            "stress_retention_ratio": _clean_float(self.stress_retention_ratio, 4),
            "passed_stress_gate": self.passed_stress_gate,
        }


@dataclass(frozen=True)
class AblationComparison:
    """衍生品开关 2 点消融对照（严禁纳入寻优，仅作归因核验）。"""

    param_name: str
    params: Dict[str, Any]
    with_enabled: EvalSummary
    with_disabled: EvalSummary
    delta_return_pct: float
    delta_max_dd_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "param_name": self.param_name,
            "params": {k: serialize_param_value(v) for k, v in self.params.items()},
            "with_enabled": self.with_enabled.to_dict(),
            "with_disabled": self.with_disabled.to_dict(),
            "delta_return_pct": _clean_float(self.delta_return_pct, 4),
            "delta_max_dd_pct": _clean_float(self.delta_max_dd_pct, 4),
        }


def _compute_round_trip_returns(
    result: BacktestResult,
    initial_equity: float,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """计算逐笔交易净盈亏与按交易前权益归一化的复利百分比收益率。

    按交易平仓顺序递推交易前权益 ``pre_eq_i = initial_equity + sum_{j<i} net_pnl_j``，
    避免复利策略盈利翻倍后将放大后的绝对盈亏除以初始权益，导致 Monte Carlo 回撤严重虚高。
    """
    ordered = sorted(result.round_trips, key=lambda rt: (rt.exit_ts, rt.entry_ts))
    pnls: List[float] = []
    rets: List[float] = []
    running_eq = float(initial_equity)

    for rt in ordered:
        pnl = float(rt.net_pnl)
        pnls.append(pnl)
        if running_eq > 1e-9:
            r = max(-1.0, pnl / running_eq)
        else:
            r = -1.0 if pnl < 0.0 else 0.0
        rets.append(r)
        running_eq = max(0.0, running_eq + pnl)

    return tuple(pnls), tuple(rets)


def extract_bar_returns(
    result: BacktestResult,
    *,
    eval_start_ts: Optional[int] = None,
) -> Tuple[float, ...]:
    """从 ``BacktestResult.equity_curve`` 提取评估窗口内的逐 bar 单期收益率序列（供 DSR/CSCV 使用）。"""
    curve = result.equity_curve
    if eval_start_ts is not None and curve:
        filtered = [pt for pt in curve if pt.ts >= eval_start_ts]
        if len(filtered) >= 2:
            curve = filtered
    if len(curve) < 2:
        return ()

    rets: List[float] = []
    for prev_pt, cur_pt in zip(curve[:-1], curve[1:]):
        prev_eq = float(prev_pt.equity)
        cur_eq = float(cur_pt.equity)
        if math.isfinite(prev_eq) and math.isfinite(cur_eq) and prev_eq > 1e-12:
            rets.append((cur_eq - prev_eq) / prev_eq)
        else:
            rets.append(0.0)
    return tuple(rets)


def summarize_backtest_result(
    *,
    coords: Tuple[int, ...],
    params: Mapping[str, Any],
    window_name: str,
    mode: str,
    result: BacktestResult,
    gate: GatePolicy,
    objective: ObjectiveSpec,
    elapsed_sec: float,
    min_round_trips_override: Optional[int] = None,
    eval_start_ts: Optional[int] = None,
) -> EvalSummary:
    """将 ``BacktestResult`` 转为 ``EvalSummary`` 并执行硬门禁与打分。

    若提供 ``eval_start_ts`` 且 ``result.equity_curve`` 包含预热期平直点，
    会自动剥离预热段重新计算年化收益、Calmar 与 Sharpe，防止 30 天预热期稀释绩效指标。
    """
    m = result.metrics
    if eval_start_ts is not None and result.equity_curve:
        eval_curve = [pt for pt in result.equity_curve if pt.ts >= eval_start_ts]
        if len(eval_curve) >= 2 and len(eval_curve) < len(result.equity_curve):
            m = compute_metrics(
                initial_equity=m.initial_equity,
                final_equity=m.final_equity,
                equity_curve=eval_curve,
                fills=result.fills,
                round_trips=result.round_trips,
                liquidations=result.liquidations,
                total_fees_quote=m.total_fees_quote,
                total_funding_quote=m.total_funding_quote,
                total_slippage_quote=m.total_slippage_quote,
                turnover_quote=m.turnover_quote,
                periods_per_year=m.periods_per_year,
                bankruptcy_deficit=m.bankruptcy_deficit,
                total_fees_base=m.total_fees_base,
                total_funding_base=m.total_funding_base,
            )

    if mode == "stress":
        passed, reasons = gate.check_stress(
            m, min_round_trips_override=min_round_trips_override
        )
    else:
        passed, reasons = gate.check_standard(
            m, min_round_trips_override=min_round_trips_override
        )

    score = objective.score(m)
    pf_val = (
        float(m.profit_factor)
        if (m.profit_factor is not None and m.profit_factor.is_finite())
        else None
    )
    wr_val = (
        float(m.win_rate * Decimal("100"))
        if (m.win_rate is not None and m.win_rate.is_finite())
        else None
    )
    init_eq = float(m.initial_equity) if m.initial_equity.is_finite() else 0.0
    fin_eq = float(m.final_equity) if m.final_equity.is_finite() else 0.0
    ret_pct = float(m.total_return_pct) if m.total_return_pct.is_finite() else float("nan")
    dd_pct = float(m.max_drawdown_pct) if m.max_drawdown_pct.is_finite() else float("nan")
    rt_pnls, rt_rets = _compute_round_trip_returns(result, init_eq)
    bar_rets = extract_bar_returns(result, eval_start_ts=eval_start_ts)

    return EvalSummary(
        coords=tuple(coords),
        params=dict(params),
        window_name=window_name,
        mode=mode,
        total_return_pct=ret_pct,
        max_drawdown_pct=dd_pct,
        profit_factor=pf_val,
        calmar_ratio=m.calmar_ratio,
        sharpe_ratio=m.sharpe_ratio,
        win_rate_pct=wr_val,
        total_round_trips=int(m.total_round_trips),
        liquidation_count=int(m.liquidation_count),
        initial_equity=init_eq,
        final_equity=fin_eq,
        round_trip_pnls=rt_pnls,
        round_trip_returns=rt_rets,
        passed_gate=passed,
        gate_reasons=tuple(reasons),
        raw_score=score,
        elapsed_sec=elapsed_sec,
        bar_returns=bar_rets,
    )


EvaluatorFn = Callable[[Dict[str, Any], TimeRange, bool], BacktestResult]


def _eval_one_task(
    args: Tuple[
        EvaluatorFn,
        GridPoint,
        TimeRange,
        bool,
        GatePolicy,
        ObjectiveSpec,
        Optional[int],
    ],
) -> EvalSummary:
    evaluator, point, window, stress, gate, objective, min_rt = args
    t0 = time.perf_counter()
    result = evaluator(dict(point.params), window, stress)
    elapsed = time.perf_counter() - t0
    return summarize_backtest_result(
        coords=point.coords,
        params=point.params,
        window_name=window.name,
        mode="stress" if stress else "standard",
        result=result,
        gate=gate,
        objective=objective,
        elapsed_sec=elapsed,
        min_round_trips_override=min_rt,
        eval_start_ts=window.eval_start_ts,
    )


def evaluate_grid(
    *,
    grid: ParamGrid,
    window: TimeRange,
    evaluator: EvaluatorFn,
    gate: GatePolicy,
    objective: ObjectiveSpec,
    stress: bool = False,
    min_round_trips_override: Optional[int] = None,
    max_workers: Optional[int] = None,
    worker_initializer: Optional[Callable[..., None]] = None,
    worker_initargs: Tuple[Any, ...] = (),
    executor: Optional[ProcessPoolExecutor] = None,
) -> List[EvalSummary]:
    """在指定时间窗口上评估整个参数网格（支持单进程或外部复用进程池）。"""
    points = list(grid.iter_candidates())
    tasks = [
        (evaluator, pt, window, stress, gate, objective, min_round_trips_override)
        for pt in points
    ]

    if executor is not None:
        summaries = list(executor.map(_eval_one_task, tasks))
    elif max_workers is not None and max_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=worker_initializer,
            initargs=worker_initargs,
        ) as pool:
            summaries = list(pool.map(_eval_one_task, tasks))
    else:
        summaries = [_eval_one_task(t) for t in tasks]

    summaries.sort(key=lambda s: s.coords)
    return summaries


def run_stress_checks(
    *,
    candidates: Sequence[EvalSummary],
    window: TimeRange,
    evaluator: EvaluatorFn,
    gate: GatePolicy,
    objective: ObjectiveSpec,
    min_round_trips_override: Optional[int] = None,
    executor: Optional[ProcessPoolExecutor] = None,
) -> List[StressCheckResult]:
    """对 Top-K 高原候选点执行严苛压力测试（NEXT_OPEN + PESSIMISTIC + SL-First）。"""
    tasks = [
        (
            evaluator,
            GridPoint(coords=c.coords, params=dict(c.params)),
            window,
            True,
            gate,
            objective,
            min_round_trips_override,
        )
        for c in candidates
    ]
    if executor is not None and tasks:
        stress_evals = list(executor.map(_eval_one_task, tasks))
    else:
        stress_evals = [_eval_one_task(t) for t in tasks]

    results: List[StressCheckResult] = []
    for std_ev, str_ev in zip(candidates, stress_evals):
        retention: Optional[float] = None
        if (
            math.isfinite(std_ev.total_return_pct)
            and math.isfinite(str_ev.total_return_pct)
            and std_ev.total_return_pct > 0
        ):
            retention = str_ev.total_return_pct / std_ev.total_return_pct
        results.append(
            StressCheckResult(
                coords=std_ev.coords,
                params=dict(std_ev.params),
                standard_eval=std_ev,
                stress_eval=str_ev,
                stress_retention_ratio=retention,
                passed_stress_gate=str_ev.passed_gate,
            )
        )
    return results


def run_derivatives_ablation(
    *,
    base_params: Mapping[str, Any],
    coords: Tuple[int, ...],
    window: TimeRange,
    evaluator: EvaluatorFn,
    gate: GatePolicy,
    objective: ObjectiveSpec,
    param_name: str = "enable_derivatives",
    stress: bool = False,
    executor: Optional[ProcessPoolExecutor] = None,
) -> AblationComparison:
    """对给定参数组运行衍生品开关 2 点消融实验（支持复用进程池）。"""
    p_on = dict(base_params)
    p_on[param_name] = True
    p_off = dict(base_params)
    p_off[param_name] = False

    tasks = [
        (evaluator, GridPoint(coords=coords, params=p_on), window, stress, gate, objective, None),
        (evaluator, GridPoint(coords=coords, params=p_off), window, stress, gate, objective, None),
    ]
    if executor is not None:
        ev_on, ev_off = list(executor.map(_eval_one_task, tasks))
    else:
        ev_on = _eval_one_task(tasks[0])
        ev_off = _eval_one_task(tasks[1])

    return AblationComparison(
        param_name=param_name,
        params=dict(base_params),
        with_enabled=ev_on,
        with_disabled=ev_off,
        delta_return_pct=ev_on.total_return_pct - ev_off.total_return_pct,
        delta_max_dd_pct=ev_on.max_drawdown_pct - ev_off.max_drawdown_pct,
    )


def build_run_fingerprint(
    *,
    bars: Optional[Sequence[Any]] = None,
    funding_events: Optional[Sequence[Any]] = None,
    config: Optional[ValidationConfig] = None,
    cost_params: Optional[Mapping[str, Any]] = None,
    maker_fee: Any = None,
    taker_fee: Any = None,
    slippage_bp: Any = None,
    spread_bp: Any = None,
    funding_enabled: Optional[bool] = None,
    initial_equity: Any = None,
    leverage: Any = None,
    fill_config: Any = None,
    fee_schedule: Any = None,
    source_paths: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    source_code: Optional[str] = None,
    repo_root: Optional[Union[str, Path]] = None,
    git_commit: Optional[str] = None,
    symbol: str = "",
    timeframe: str = "",
) -> ValidationFingerprint:
    """在验证编排阶段根据 bars、ValidationConfig 与成本参数自动构建确定性指纹。"""
    extra_cost: Dict[str, Any] = {}
    resolved_fill = fill_config
    if config is not None:
        if resolved_fill is None:
            resolved_fill = config.stress_fill_config
        else:
            extra_cost["stress_fill_config"] = config.stress_fill_config

    return build_validation_fingerprint(
        bars=bars,
        funding_events=funding_events,
        cost_params=cost_params,
        maker_fee=maker_fee,
        taker_fee=taker_fee,
        slippage_bp=slippage_bp,
        spread_bp=spread_bp,
        funding_enabled=funding_enabled,
        initial_equity=initial_equity,
        leverage=leverage,
        fill_config=resolved_fill,
        fee_schedule=fee_schedule,
        extra_cost_params=extra_cost or None,
        source_paths=source_paths,
        source_code=source_code,
        repo_root=repo_root,
        git_commit=git_commit,
        symbol=symbol,
        timeframe=timeframe,
    )


def assemble_validation_report(
    *,
    strategy_name: str,
    symbol: str,
    exec_timeframe: str,
    full_window: TimeRange,
    config: ValidationConfig,
    grid_evals: Sequence[EvalSummary],
    plateau_candidates: Sequence[Any],
    stress_checks: Sequence[StressCheckResult],
    ablation: Optional[AblationComparison],
    walk_forward: Optional[Any],
    rolling_slices: Sequence[Any],
    recommended_candidate: Optional[StressCheckResult],
    overall_verdict: str,
    verdict_reasons: Sequence[str],
    snapshot_path: Optional[str] = None,
    snapshot_sha256: Optional[str] = None,
    git_commit: Optional[str] = None,
    generated_at_utc: str = "",
    dsr: Optional[Any] = None,
    cscv_pbo: Optional[Any] = None,
    block_bootstrap: Optional[Any] = None,
    fingerprint: Optional[ValidationFingerprint] = None,
    bars: Optional[Sequence[Any]] = None,
    funding_events: Optional[Sequence[Any]] = None,
    cost_params: Optional[Mapping[str, Any]] = None,
    maker_fee: Any = None,
    taker_fee: Any = None,
    slippage_bp: Any = None,
    spread_bp: Any = None,
    funding_enabled: Optional[bool] = None,
    initial_equity: Any = None,
    leverage: Any = None,
    fill_config: Any = None,
    fee_schedule: Any = None,
    source_paths: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    source_code: Optional[str] = None,
    repo_root: Optional[Union[str, Path]] = None,
) -> Any:
    """编排并组装 ``ValidationReport``，当提供 bars/cost/spec 参数时自动计算并填充 ``fingerprint``。"""
    from exbacktest.validation.report import ValidationReport

    resolved_fp = fingerprint
    if resolved_fp is None and (
        bars is not None
        or cost_params is not None
        or any(
            v is not None
            for v in (
                maker_fee,
                taker_fee,
                slippage_bp,
                spread_bp,
                funding_enabled,
                initial_equity,
                leverage,
                fill_config,
                fee_schedule,
                source_paths,
                source_code,
            )
        )
    ):
        resolved_fp = build_run_fingerprint(
            bars=bars,
            funding_events=funding_events,
            config=config,
            cost_params=cost_params,
            maker_fee=maker_fee,
            taker_fee=taker_fee,
            slippage_bp=slippage_bp,
            spread_bp=spread_bp,
            funding_enabled=funding_enabled,
            initial_equity=initial_equity,
            leverage=leverage,
            fill_config=fill_config,
            fee_schedule=fee_schedule,
            source_paths=source_paths,
            source_code=source_code,
            repo_root=repo_root,
            git_commit=git_commit,
            symbol=symbol,
            timeframe=exec_timeframe,
        )

    resolved_dsr = dsr if dsr is not None else getattr(walk_forward, "dsr", None)
    resolved_pbo = cscv_pbo if cscv_pbo is not None else getattr(walk_forward, "cscv_pbo", None)
    resolved_bb = (
        block_bootstrap
        if block_bootstrap is not None
        else getattr(walk_forward, "block_bootstrap", None)
    )

    # 若外部未显式提供 DSR/PBO，尽量基于推荐候选与网格 bar_returns 自动补算
    if resolved_dsr is None and recommended_candidate is not None:
        cand_series = (
            recommended_candidate.stress_eval.bar_returns
            or recommended_candidate.standard_eval.bar_returns
            or recommended_candidate.stress_eval.round_trip_returns
            or recommended_candidate.standard_eval.round_trip_returns
        )
        if len(cand_series) >= 10:
            resolved_dsr = compute_deflated_sharpe_ratio(
                cand_series,
                n_trials=config.grid.total_candidates(),
            )
    if resolved_pbo is None and len(grid_evals) >= 2:
        aligned = [e.bar_returns for e in grid_evals if e.bar_returns]
        if len(aligned) >= 2 and len({len(s) for s in aligned}) == 1:
            for s_try in (16, 12, 8, 6, 4):
                mat = build_cscv_score_matrix(
                    aligned,
                    n_slices=s_try,
                    metric="sharpe",
                    purge_bars=int(config.split.purge_bars or 0),
                    embargo_bars=int(config.split.embargo_bars or 0),
                )
                if mat:
                    resolved_pbo = compute_pbo_cscv(mat, seed=config.mc_seed)
                    break

    # P2-02: 统计验证门控真正通电 —— DSR / CSCV-PBO / INSUFFICIENT_SAMPLE 直接否决 overall_verdict
    final_verdict = overall_verdict
    final_reasons = list(verdict_reasons)
    gate = config.gate
    if gate.min_dsr is not None or gate.max_pbo is not None:
        sample_count: Optional[int] = None
        if walk_forward is not None and getattr(walk_forward, "oos_trade_count", None) is not None:
            sample_count = int(walk_forward.oos_trade_count)
        elif recommended_candidate is not None:
            sample_count = int(recommended_candidate.stress_eval.total_round_trips)
        elif grid_evals:
            sample_count = max(int(e.total_round_trips) for e in grid_evals)

        ok_rob, rob_reasons = gate.check_robustness(
            dsr_prob=resolved_dsr.dsr_prob if resolved_dsr is not None else None,
            pbo=resolved_pbo.pbo if resolved_pbo is not None else None,
            sample_count=sample_count,
        )
        if not ok_rob:
            is_insuff = any("INSUFFICIENT_SAMPLE" in r for r in rob_reasons)
            if is_insuff:
                if final_verdict != "FAIL":
                    final_verdict = "INSUFFICIENT_SAMPLE"
            else:
                final_verdict = "FAIL"
            for r in rob_reasons:
                if r not in final_reasons:
                    final_reasons.append(r)

    return ValidationReport(
        strategy_name=strategy_name,
        symbol=symbol,
        exec_timeframe=exec_timeframe,
        full_window=full_window,
        config=config,
        grid_evals=tuple(grid_evals),
        plateau_candidates=tuple(plateau_candidates),
        stress_checks=tuple(stress_checks),
        ablation=ablation,
        walk_forward=walk_forward,
        rolling_slices=tuple(rolling_slices),
        recommended_candidate=recommended_candidate,
        overall_verdict=final_verdict,
        verdict_reasons=tuple(final_reasons),
        snapshot_path=snapshot_path,
        snapshot_sha256=snapshot_sha256,
        git_commit=git_commit,
        generated_at_utc=generated_at_utc,
        dsr=resolved_dsr,
        cscv_pbo=resolved_pbo,
        block_bootstrap=resolved_bb,
        fingerprint=resolved_fp,
    )


def finalize_script_validation_run(
    payload: Dict[str, Any],
    *,
    script_name: str,
    symbol: str,
    timeframe: str,
    bars: Optional[Sequence[Any]] = None,
    funding_events: Optional[Sequence[Any]] = None,
    cost_params: Optional[Mapping[str, Any]] = None,
    fill_config: Any = None,
    fee_schedule: Any = None,
    initial_equity: Any = None,
    leverage: Any = None,
    source_paths: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    repo_root: Optional[Union[str, Path]] = None,
    baseline_path: Optional[Union[str, Path]] = None,
    strict_compare: bool = False,
) -> Tuple[Dict[str, Any], Optional[RunComparisonResult]]:
    """统一收口研究脚本输出：注入标准 ValidationFingerprint 并可选执行 compare_validation_runs 基线回归。"""
    fp = build_run_fingerprint(
        bars=bars,
        funding_events=funding_events,
        cost_params=cost_params,
        fill_config=fill_config,
        fee_schedule=fee_schedule,
        initial_equity=initial_equity,
        leverage=leverage,
        source_paths=source_paths,
        repo_root=repo_root,
        symbol=symbol,
        timeframe=timeframe,
    )
    meta = dict(payload.get("meta") or {})
    meta.setdefault("script_name", script_name)
    meta.setdefault("symbol", symbol)
    meta.setdefault("exec_timeframe", timeframe)
    payload["meta"] = meta
    payload["fingerprint"] = fp.to_dict()

    comparison: Optional[RunComparisonResult] = None
    if baseline_path is not None:
        bpath = Path(baseline_path)
        baseline_obj = json.loads(bpath.read_text(encoding="utf-8"))
        comparison = compare_validation_runs(
            baseline_obj,
            payload,
            strict=strict_compare,
        )
        payload["baseline_comparison"] = comparison.to_dict()
    return payload, comparison
