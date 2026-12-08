# -*- coding: utf-8 -*-
"""策略参数稳健性验证模块（``exbacktest.validation``）。

提供低维粗网格高原扫描（Plateau Analysis）、Fail-Closed 硬门禁、严苛压力测试复核、
衍生品 2 点消融、严格因果 Walk-Forward 样本外验证与 Monte Carlo 回撤审计。
"""

from .plateau import PlateauCandidate, rank_plateau_candidates
from .report import (
    ValidationReport,
    compute_file_sha256,
    detect_git_commit,
    render_candidate_yaml,
    render_markdown_report,
    save_validation_artifacts,
)
from .runner import (
    AblationComparison,
    EvalSummary,
    StressCheckResult,
    evaluate_grid,
    run_derivatives_ablation,
    run_stress_checks,
    summarize_backtest_result,
)
from .spec import (
    DAY_MS,
    DEFAULT_STRESS_FILL_CONFIG,
    FORBIDDEN_GRID_PARAM_NAMES,
    GatePolicy,
    GridPoint,
    GridSampler,
    ObjectiveSpec,
    ParamAxis,
    ParamGrid,
    ParamSampler,
    SplitMode,
    SplitSpec,
    TimeRange,
    ValidationConfig,
    WalkForwardFold,
    ms_to_utc_iso,
    parse_grid_specs,
    serialize_param_value,
)
from .walkforward import (
    FoldResult,
    MonteCarloSummary,
    SliceEvalResult,
    WalkForwardResult,
    compute_monte_carlo_drawdown,
    run_rolling_slices,
    run_walk_forward,
)

__all__ = [
    "DAY_MS",
    "DEFAULT_STRESS_FILL_CONFIG",
    "FORBIDDEN_GRID_PARAM_NAMES",
    "AblationComparison",
    "EvalSummary",
    "FoldResult",
    "GatePolicy",
    "GridPoint",
    "GridSampler",
    "MonteCarloSummary",
    "ObjectiveSpec",
    "ParamAxis",
    "ParamGrid",
    "ParamSampler",
    "PlateauCandidate",
    "SliceEvalResult",
    "SplitMode",
    "SplitSpec",
    "StressCheckResult",
    "TimeRange",
    "ValidationConfig",
    "ValidationReport",
    "WalkForwardFold",
    "WalkForwardResult",
    "compute_file_sha256",
    "compute_monte_carlo_drawdown",
    "detect_git_commit",
    "evaluate_grid",
    "ms_to_utc_iso",
    "parse_grid_specs",
    "rank_plateau_candidates",
    "render_candidate_yaml",
    "render_markdown_report",
    "run_derivatives_ablation",
    "run_rolling_slices",
    "run_stress_checks",
    "run_walk_forward",
    "save_validation_artifacts",
    "serialize_param_value",
    "summarize_backtest_result",
]
