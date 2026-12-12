# -*- coding: utf-8 -*-
"""CLI 入口：对 STRATEGY_REGISTRY 中的策略执行参数稳健性验证（高原扫描 + 压力门禁 + Walk-Forward）。"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import inspect
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, get_args, get_origin, get_type_hints

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exbacktest.engine import BacktestEngine  # noqa: E402
from exbacktest.metrics import BacktestResult  # noqa: E402
from exbacktest.validation import (  # noqa: E402
    DEFAULT_STRESS_FILL_CONFIG,
    FORBIDDEN_GRID_PARAM_NAMES,
    GatePolicy,
    ObjectiveSpec,
    SplitMode,
    SplitSpec,
    TimeRange,
    ValidationConfig,
    assemble_validation_report,
    compare_validation_runs,
    compute_file_sha256,
    detect_git_commit,
    evaluate_grid,
    parse_grid_specs,
    rank_plateau_candidates,
    run_derivatives_ablation,
    run_rolling_slices,
    run_stress_checks,
    run_walk_forward,
    save_validation_artifacts,
)
from exexec.models import MarginMode  # noqa: E402
from strategies.soxl_common import build_soxl_instrument_and_config  # noqa: E402
from strategies.soxl_data import (  # noqa: E402
    DEFAULT_SNAPSHOT_PATH,
    SYMBOL,
    TF_MS,
    CausalMarketFeed,
    EvalWindow,
    SOXLSnapshot,
    load_soxl_snapshot,
)
from strategies.soxl_paradigms import STRATEGY_REGISTRY  # noqa: E402

# 禁止通过 --grid 注入覆盖的策略框架保留参数
_RESERVED_STRATEGY_PARAMS: Set[str] = {
    "self",
    "feed",
    "symbol",
    "eval_start_ts",
    "eval_end_decision_ts",
    "pessimistic_sl_first",
    "risk_budget",
    "execution_guard",
    "exchange_stop_loss",
}

# Worker 进程级只读缓存：避免每个参数组合重复反序列化快照与重算多周期技术指标
_WORKER_STATE: Dict[str, Any] = {}


def _init_worker_from_snapshot(
    snap: SOXLSnapshot,
    strategy_name: str,
    initial_cash: Decimal,
    leverage: Decimal,
) -> None:
    feed = CausalMarketFeed.from_snapshot(snap)
    _WORKER_STATE.clear()
    _WORKER_STATE["snapshot"] = snap
    _WORKER_STATE["feed"] = feed
    _WORKER_STATE["strategy_name"] = strategy_name
    _WORKER_STATE["initial_cash"] = initial_cash
    _WORKER_STATE["leverage"] = leverage


def _init_worker(
    snapshot_path_str: str,
    strategy_name: str,
    initial_cash_str: str,
    leverage_str: str,
) -> None:
    snap = load_soxl_snapshot(Path(snapshot_path_str))
    _init_worker_from_snapshot(
        snap,
        strategy_name,
        Decimal(initial_cash_str),
        Decimal(leverage_str),
    )


def _evaluate_in_worker(
    params: Dict[str, Any],
    window: TimeRange,
    stress: bool,
) -> BacktestResult:
    snap: SOXLSnapshot = _WORKER_STATE["snapshot"]
    feed: CausalMarketFeed = _WORKER_STATE["feed"]
    strategy_name: str = _WORKER_STATE["strategy_name"]
    initial_cash: Decimal = _WORKER_STATE["initial_cash"]
    leverage: Decimal = _WORKER_STATE["leverage"]

    info = STRATEGY_REGISTRY[strategy_name]
    factory = info["factory"]
    exec_tf: str = info["exec_timeframe"]

    fill_cfg = DEFAULT_STRESS_FILL_CONFIG if stress else None
    inst, cfg = build_soxl_instrument_and_config(
        snap,
        fill_config=fill_cfg,
        initial_cash=initial_cash,
        leverage=leverage,
        margin_mode=MarginMode.CROSS,
    )
    eval_win = EvalWindow(
        name=window.name,
        label=window.name,
        eval_start_ts=window.eval_start_ts,
        eval_end_decision_ts=window.eval_end_ts,
        warmup_start_ts=window.warmup_start_ts,
    )
    window_bars, _ = eval_win.filter_bars(snap.bars_by_tf[exec_tf], exec_tf)
    engine = BacktestEngine(
        {SYMBOL: inst},
        cfg,
        funding_events={SYMBOL: snap.funding_events},
    )
    strat = factory(
        feed,
        symbol=SYMBOL,
        eval_start_ts=eval_win.eval_start_ts,
        eval_end_decision_ts=eval_win.eval_end_decision_ts,
        pessimistic_sl_first=stress,
        **params,
    )
    return engine.run(strat, {SYMBOL: window_bars})


def _unwrap_optional_type(ann: Any) -> Optional[type]:
    if ann in (Decimal, int, float, bool, str):
        return ann
    origin = get_origin(ann)
    if origin is not None:
        args = [a for a in get_args(ann) if a is not type(None)]
        if len(args) == 1 and args[0] in (Decimal, int, float, bool, str):
            return args[0]
    return None


def _inspect_strategy_params(strategy_name: str) -> Tuple[Set[str], Dict[str, type]]:
    """提取策略可调参数集合及精确类型提示（结合默认值与 Optional 类型注解）。"""
    factory = STRATEGY_REGISTRY[strategy_name]["factory"]
    sig = inspect.signature(factory.__init__)
    try:
        ann_hints = get_type_hints(factory.__init__)
    except Exception:
        ann_hints = {}

    allowed: Set[str] = set()
    hints: Dict[str, type] = {}
    for name, p in sig.parameters.items():
        if name in _RESERVED_STRATEGY_PARAMS:
            continue
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        allowed.add(name)
        if p.default is not inspect.Parameter.empty and p.default is not None:
            hints[name] = type(p.default)
        elif name in ann_hints:
            unwrapped = _unwrap_optional_type(ann_hints[name])
            if unwrapped is not None:
                hints[name] = unwrapped
    return allowed, hints


def _validate_cli_params(
    *,
    strategy_name: str,
    grid_axis_names: Tuple[str, ...],
    ablate_derivatives: bool,
    ablation_param: str,
) -> None:
    allowed, hints = _inspect_strategy_params(strategy_name)
    for name in grid_axis_names:
        if name in _RESERVED_STRATEGY_PARAMS:
            raise ValueError(f"参数 {name!r} 为策略框架保留参数，禁止通过 --grid 覆盖")
        if name not in allowed:
            raise ValueError(
                f"策略 {strategy_name!r} 不支持参数 {name!r}；可用参数: {sorted(allowed)}"
            )

    if ablate_derivatives:
        if ablation_param not in allowed:
            raise ValueError(
                f"策略 {strategy_name!r} 不支持消融参数 {ablation_param!r}（已拒绝静默跳过）；"
                f"可用参数: {sorted(allowed)}"
            )
        if ablation_param not in FORBIDDEN_GRID_PARAM_NAMES and hints.get(ablation_param) is not bool:
            raise ValueError(
                f"消融参数 {ablation_param!r} 必须为衍生品开关或布尔开关参数，实际类型: {hints.get(ablation_param)}"
            )


def _combine_verdict(
    *,
    recommended: Any,
    stress_checks: Any,
    wf_result: Any,
    gate: GatePolicy,
) -> Tuple[str, Tuple[str, ...]]:
    reasons: List[str] = []
    if not stress_checks:
        return "FAIL", ("全量窗口无通过硬门禁与高原检测的候选参数",)
    if recommended is None:
        first_fail = stress_checks[0]
        reasons.append(
            "所有高原候选均未通过严苛压力测试门禁（最优候选失败原因: "
            + ";".join(first_fail.stress_eval.gate_reasons)
            + "）"
        )
        return "FAIL", tuple(reasons)
    if gate.require_stress_pass and not recommended.passed_stress_gate:
        reasons.append(
            "推荐高原参数未通过严苛压力测试门禁: "
            + ";".join(recommended.stress_eval.gate_reasons)
        )
        return "FAIL", tuple(reasons)

    if wf_result is not None:
        if wf_result.verdict == "FAIL":
            reasons.append("Walk-Forward 样本外验证 FAIL: " + "；".join(wf_result.verdict_reasons))
            return "FAIL", tuple(reasons)
        if wf_result.verdict == "WARN":
            reasons.append("全量高原与压力测试通过，但 Walk-Forward 提示风险: " + "；".join(wf_result.verdict_reasons))
            return "WARN", tuple(reasons)

    return "PASS", ("全量高原检测、严苛压力测试与 Walk-Forward 样本外验证均通过",)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="策略参数稳健性验证 CLI（低维粗网格高原扫描 + 压力门禁 + Walk-Forward）"
    )
    p.add_argument(
        "--strategy",
        required=True,
        choices=sorted(STRATEGY_REGISTRY.keys()),
        help="STRATEGY_REGISTRY 中的策略名",
    )
    p.add_argument(
        "--snapshot",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help="本地快照 JSON 路径",
    )
    p.add_argument(
        "--grid",
        nargs="+",
        required=True,
        help="低维参数网格，例如 atr_sl_mult=1.8,2.0,2.2 cooldown_bars=6,10,14",
    )
    p.add_argument("--allow-large-grid", action="store_true", help="放宽维度/组合上限")
    p.add_argument("--wf-mode", choices=[m.value for m in SplitMode], default="rolling_wf")
    p.add_argument("--wf-is-days", type=float, default=60.0)
    p.add_argument("--wf-oos-days", type=float, default=30.0)
    p.add_argument("--wf-step-days", type=float, default=30.0)
    p.add_argument("--allow-overlapping-oos", action="store_true", help="显式允许 OOS 窗口重叠")
    p.add_argument("--warmup-days", type=float, default=30.0)
    p.add_argument("--purge-bars", type=int, default=4)
    p.add_argument("--skip-wf", action="store_true", help="跳过 Walk-Forward 仅跑全量高原与压力验证")
    p.add_argument("--min-trades", type=int, default=15, help="全量窗口最低 round-trips 门禁")
    p.add_argument("--is-min-trades", type=int, default=8, help="Walk-Forward IS 折叠最低 round-trips 门禁")
    p.add_argument("--max-dd", type=Decimal, default=Decimal("60.0"), help="最大回撤硬门禁(%)")
    p.add_argument("--min-pf", type=Decimal, default=Decimal("1.05"), help="最低 Profit Factor 门禁")
    p.add_argument("--top-k", type=int, default=5, help="进入压力测试的 Top-K 高原候选数")
    p.add_argument("--std-penalty", type=float, default=0.50, help="高原邻域标准差惩罚系数")
    p.add_argument("--max-neighbor-fail", type=float, default=0.40, help="高原邻域最大允许门禁失败率")
    p.add_argument("--ablate-derivatives", action="store_true", help="对 Top-1 候选做衍生品开关 2 点消融")
    p.add_argument("--ablation-param", default="enable_enhanced_factors", help="消融开关参数名")
    p.add_argument("--initial-cash", type=Decimal, default=Decimal("10000"))
    p.add_argument("--leverage", type=Decimal, default=Decimal("5"))
    p.add_argument("--workers", type=int, default=1, help="并行 worker 进程数（1=单进程确定性执行）")
    p.add_argument("--mc-iterations", type=int, default=1000)
    p.add_argument("--mc-seed", type=int, default=42)
    p.add_argument("--embargo-bars", type=int, default=0, help="相邻折叠/切片 Embargo 隔离 bar 数")
    p.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "validation")
    p.add_argument("--stem", type=str, default=None, help="输出文件名前缀")
    p.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="可选基线验证报告 JSON 路径（传入时执行 compare_validation_runs 基线回归比对）",
    )
    p.add_argument(
        "--strict-compare",
        action="store_true",
        help="基线比对发现指纹不一致时直接报错退出",
    )
    p.add_argument(
        "--fail-on-verdict",
        action="store_true",
        help="当综合结论为 FAIL 或 INSUFFICIENT_SAMPLE 时返回退出码 2（便于 CI 门禁集成）",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    _, type_hints = _inspect_strategy_params(args.strategy)
    grid = parse_grid_specs(
        args.grid,
        type_hints=type_hints,
        allow_large_grid=args.allow_large_grid,
    )
    _validate_cli_params(
        strategy_name=args.strategy,
        grid_axis_names=grid.axis_names,
        ablate_derivatives=args.ablate_derivatives,
        ablation_param=args.ablation_param,
    )

    split = SplitSpec(
        mode=SplitMode(args.wf_mode),
        is_days=args.wf_is_days,
        oos_days=args.wf_oos_days,
        step_days=args.wf_step_days,
        warmup_days=args.warmup_days,
        purge_bars=args.purge_bars,
        embargo_bars=args.embargo_bars,
        allow_overlapping_oos=args.allow_overlapping_oos,
    )
    gate = GatePolicy(
        min_round_trips=args.min_trades,
        max_drawdown_pct=args.max_dd,
        min_profit_factor=args.min_pf,
    )
    objective = ObjectiveSpec()
    val_cfg = ValidationConfig(
        grid=grid,
        split=split,
        gate=gate,
        objective=objective,
        top_k_plateau=args.top_k,
        plateau_std_penalty=args.std_penalty,
        max_neighbor_fail_ratio=args.max_neighbor_fail,
        mc_iterations=args.mc_iterations,
        mc_seed=args.mc_seed,
        max_workers=args.workers,
    )

    # 主进程仅加载一次快照以确定数据起止边界
    snap = load_soxl_snapshot(args.snapshot)
    exec_tf: str = STRATEGY_REGISTRY[args.strategy]["exec_timeframe"]
    bars = [b for b in snap.bars_by_tf[exec_tf] if b.closed]
    if not bars:
        raise RuntimeError(f"快照中无 {exec_tf} 已收盘 K 线")

    bar_ms = TF_MS[exec_tf]
    data_start_ts = bars[0].ts
    data_end_ts = bars[-1].ts + bar_ms
    warmup_ms = int(round(args.warmup_days * 86_400_000))
    full_eval_start = data_start_ts + warmup_ms
    if full_eval_start >= data_end_ts:
        raise RuntimeError("快照总时长不足以覆盖 warmup_days")

    full_window = TimeRange(
        name="FULL",
        eval_start_ts=full_eval_start,
        eval_end_ts=data_end_ts,
        warmup_start_ts=data_start_ts,
    )

    pool: Optional[ProcessPoolExecutor] = None
    try:
        if args.workers > 1:
            pool = ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(
                    str(args.snapshot),
                    args.strategy,
                    str(args.initial_cash),
                    str(args.leverage),
                ),
            )
        else:
            # 单进程直接复用主进程内存快照，绝不二次读盘
            _init_worker_from_snapshot(
                snap, args.strategy, args.initial_cash, args.leverage
            )

        # Stage 1: 全量粗网格扫描
        grid_evals = evaluate_grid(
            grid=grid,
            window=full_window,
            evaluator=_evaluate_in_worker,
            gate=gate,
            objective=objective,
            stress=False,
            executor=pool,
        )

        # Stage 2: 参数高原检测
        all_plateaus = rank_plateau_candidates(
            grid_evals,
            grid,
            std_penalty=args.std_penalty,
            max_neighbor_fail_ratio=args.max_neighbor_fail,
            top_k=0,
            include_rejected=True,
        )
        accepted_plateaus = [c for c in all_plateaus if c.accepted][: args.top_k]

        # Stage 3: Top-K 严苛压力测试
        stress_checks = run_stress_checks(
            candidates=[c.center_eval for c in accepted_plateaus],
            window=full_window,
            evaluator=_evaluate_in_worker,
            gate=gate,
            objective=objective,
            executor=pool,
        )

        # Fail-Closed 推荐选点：若要求通过压力门禁且无一通过，强制 recommended=None
        passing_stress = [s for s in stress_checks if s.passed_stress_gate]
        if gate.require_stress_pass:
            recommended = passing_stress[0] if passing_stress else None
        else:
            recommended = (
                passing_stress[0]
                if passing_stress
                else (stress_checks[0] if stress_checks else None)
            )

        # 可选：衍生品 2 点消融（复用进程池，不在主进程二次读盘）
        ablation = None
        if args.ablate_derivatives and recommended is not None:
            ablation = run_derivatives_ablation(
                base_params=recommended.params,
                coords=recommended.coords,
                window=full_window,
                evaluator=_evaluate_in_worker,
                gate=gate,
                objective=objective,
                param_name=args.ablation_param,
                executor=pool,
            )

        # Stage 4: Walk-Forward 样本外验证（OOS 同样通过 pool 分发）
        wf_result = None
        if not args.skip_wf:
            folds = split.generate_folds(data_start_ts, data_end_ts, bar_ms)
            wf_result = run_walk_forward(
                grid=grid,
                folds=folds,
                evaluator=_evaluate_in_worker,
                gate=gate,
                objective=objective,
                std_penalty=args.std_penalty,
                max_neighbor_fail_ratio=args.max_neighbor_fail,
                is_min_round_trips=args.is_min_trades,
                oos_min_round_trips=1,
                mc_iterations=args.mc_iterations,
                mc_seed=args.mc_seed,
                purge_bars=int(split.purge_bars or 0),
                embargo_bars=int(split.embargo_bars or 0),
                executor=pool,
            )

        # 滚动切片验证（仅在存在合格推荐参数时运行，复用 pool）
        rolling_slices = []
        if recommended is not None:
            slices = split.generate_slices(data_start_ts, data_end_ts)
            rolling_slices = run_rolling_slices(
                params=recommended.params,
                coords=recommended.coords,
                slices=slices,
                evaluator=_evaluate_in_worker,
                gate=gate,
                objective=objective,
                executor=pool,
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    verdict, reasons = _combine_verdict(
        recommended=recommended,
        stress_checks=stress_checks,
        wf_result=wf_result,
        gate=gate,
    )

    report = assemble_validation_report(
        strategy_name=args.strategy,
        symbol=SYMBOL,
        exec_timeframe=exec_tf,
        full_window=full_window,
        config=val_cfg,
        grid_evals=tuple(grid_evals),
        plateau_candidates=tuple(all_plateaus),
        stress_checks=tuple(stress_checks),
        ablation=ablation,
        walk_forward=wf_result,
        rolling_slices=tuple(rolling_slices),
        recommended_candidate=recommended,
        overall_verdict=verdict,
        verdict_reasons=reasons,
        snapshot_path=str(args.snapshot),
        snapshot_sha256=compute_file_sha256(args.snapshot),
        git_commit=detect_git_commit(ROOT),
        bars=snapshot.bars_by_tf.get(exec_tf),
        funding_events=snapshot.funding_events,
        initial_equity=args.initial_cash,
        leverage=args.leverage,
        fill_config=val_cfg.stress_fill_config,
        source_paths=[Path(__file__)],
        repo_root=ROOT,
    )

    stem = args.stem or f"{args.strategy.lower()}_validation"
    paths = save_validation_artifacts(report, args.output_dir, stem)
    print(f"[{report.overall_verdict}] {'；'.join(report.verdict_reasons)}")
    for k, p in paths.items():
        print(f"  {k}: {p}")

    if args.baseline_json is not None:
        baseline_obj = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        cmp_res = compare_validation_runs(
            baseline_obj,
            report,
            strict=args.strict_compare,
        )
        cmp_path = args.output_dir / f"{stem}_baseline_comparison.json"
        cmp_path.write_text(
            json.dumps(cmp_res.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  baseline_comparison ({cmp_res.verdict}): {cmp_path}")

    if args.fail_on_verdict and report.overall_verdict in ("FAIL", "INSUFFICIENT_SAMPLE"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
