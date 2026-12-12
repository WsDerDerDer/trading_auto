# -*- coding: utf-8 -*-
"""参数稳健性验证报告与静态冻结候选配置生成器。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from exbacktest.validation.comparison import ValidationFingerprint
from exbacktest.validation.plateau import PlateauCandidate
from exbacktest.validation.robustness import DSRResult, PBOResult
from exbacktest.validation.runner import (
    AblationComparison,
    EvalSummary,
    StressCheckResult,
)
from exbacktest.validation.spec import (
    ParamGrid,
    TimeRange,
    ValidationConfig,
    serialize_param_value,
)
from exbacktest.validation.walkforward import (
    MonteCarloSummary,
    SliceEvalResult,
    WalkForwardResult,
)

__all__ = [
    "ValidationReport",
    "compute_file_sha256",
    "detect_git_commit",
    "render_candidate_yaml",
    "render_markdown_report",
    "save_validation_artifacts",
]


def compute_file_sha256(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_git_commit(repo_root: Optional[Path] = None) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return out.decode("utf-8").strip() or None
    except Exception:
        return None


@dataclass(frozen=True)
class ValidationReport:
    """完整的参数稳健性验证审计报告对象。"""

    strategy_name: str
    symbol: str
    exec_timeframe: str
    full_window: TimeRange
    config: ValidationConfig
    grid_evals: Tuple[EvalSummary, ...]
    plateau_candidates: Tuple[PlateauCandidate, ...]
    stress_checks: Tuple[StressCheckResult, ...]
    ablation: Optional[AblationComparison]
    walk_forward: Optional[WalkForwardResult]
    rolling_slices: Tuple[SliceEvalResult, ...]
    recommended_candidate: Optional[StressCheckResult]
    overall_verdict: str  # "PASS" | "WARN" | "FAIL" | "INSUFFICIENT_SAMPLE"
    verdict_reasons: Tuple[str, ...]
    snapshot_path: Optional[str] = None
    snapshot_sha256: Optional[str] = None
    git_commit: Optional[str] = None
    generated_at_utc: str = ""
    dsr: Optional[DSRResult] = None
    cscv_pbo: Optional[PBOResult] = None
    block_bootstrap: Optional[MonteCarloSummary] = None
    fingerprint: Optional[ValidationFingerprint] = None

    def __post_init__(self) -> None:
        if not self.generated_at_utc:
            object.__setattr__(
                self,
                "generated_at_utc",
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )

    def robustness_warnings(self) -> Tuple[str, ...]:
        """返回稳健性统计告警（PBO > 0.50 高过拟合风险及可选 DSR/PBO 门禁越界）。"""
        warnings: List[str] = []
        if self.cscv_pbo is not None and self.cscv_pbo.pbo > 0.50:
            warnings.append(
                f"高过拟合风险告警: CSCV PBO={self.cscv_pbo.pbo:.4f}>0.50"
            )
        gate = self.config.gate
        if gate.min_dsr is not None or gate.max_pbo is not None:
            ok_rob, rob_reasons = gate.check_robustness(
                dsr_prob=self.dsr.dsr_prob if self.dsr is not None else None,
                pbo=self.cscv_pbo.pbo if self.cscv_pbo is not None else None,
            )
            if not ok_rob:
                warnings.extend(rob_reasons)
        return tuple(warnings)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "meta": {
                "strategy_name": self.strategy_name,
                "symbol": self.symbol,
                "exec_timeframe": self.exec_timeframe,
                "snapshot_path": self.snapshot_path,
                "snapshot_sha256": self.snapshot_sha256,
                "git_commit": self.git_commit,
                "generated_at_utc": self.generated_at_utc,
            },
            "fingerprint": (
                self.fingerprint.to_dict() if self.fingerprint is not None else None
            ),
            "overall_verdict": self.overall_verdict,
            "verdict_reasons": list(self.verdict_reasons),
            "robustness_warnings": list(self.robustness_warnings()),
            "full_window": self.full_window.to_dict(),
            "config": self.config.to_dict(),
            "recommended_candidate": (
                self.recommended_candidate.to_dict()
                if self.recommended_candidate is not None
                else None
            ),
            "plateau_candidates": [c.to_dict() for c in self.plateau_candidates],
            "stress_checks": [s.to_dict() for s in self.stress_checks],
            "ablation": self.ablation.to_dict() if self.ablation is not None else None,
            "walk_forward": (
                self.walk_forward.to_dict() if self.walk_forward is not None else None
            ),
            "dsr": self.dsr.to_dict() if self.dsr is not None else None,
            "cscv_pbo": self.cscv_pbo.to_dict() if self.cscv_pbo is not None else None,
            "block_bootstrap": (
                self.block_bootstrap.to_dict()
                if self.block_bootstrap is not None
                else None
            ),
            "rolling_slices": [s.to_dict() for s in self.rolling_slices],
            "grid_evals": [e.to_dict() for e in self.grid_evals],
        }


def _fmt_pf(pf: Optional[float]) -> str:
    return f"{pf:.2f}" if (pf is not None and math.isfinite(pf)) else "N/A"


def _fmt_pct(val: float, signed: bool = True, digits: int = 2) -> str:
    if not math.isfinite(val):
        return "N/A"
    return f"{val:+.{digits}f}%" if signed else f"{val:.{digits}f}%"


def _fmt_params(params: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={serialize_param_value(v)}" for k, v in params.items())


def _render_plateau_matrix_md(
    grid: ParamGrid,
    evals: Sequence[EvalSummary],
    plateau_by_coords: Mapping[Tuple[int, ...], PlateauCandidate],
) -> List[str]:
    """渲染任意维度（1D / 2D / 3D / 4D+）的参数高原分布矩阵，绝不静默丢弃高维点。"""
    lines: List[str] = []
    by_coords = {e.coords: e for e in evals}
    ndim = len(grid.axes)

    if ndim == 1:
        ax0 = grid.axes[0]
        lines.append(f"| `{ax0.name}` | 净收益% | 最大回撤% | PF | 轮次 | 原始分 | 高原分 | 状态 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for i, v0 in enumerate(ax0.values):
            ev = by_coords.get((i,))
            pc = plateau_by_coords.get((i,))
            if ev is None:
                continue
            p_str = f"{pc.plateau_score:.3f}" if pc else "—"
            status = (
                "PASS (Plateau)"
                if (pc and pc.accepted)
                else ("CLIFF" if (pc and pc.is_cliff_edge) else "GATE_FAIL")
            )
            lines.append(
                f"| `{serialize_param_value(v0)}` | {_fmt_pct(ev.total_return_pct)} | "
                f"{_fmt_pct(ev.max_drawdown_pct, signed=False)} | {_fmt_pf(ev.profit_factor)} | "
                f"{ev.total_round_trips} | {ev.raw_score:.3f} | {p_str} | {status} |"
            )
        return lines

    ax_row = grid.axes[-2]
    ax_col = grid.axes[-1]

    def _render_2d_slice(fixed_prefix: Tuple[int, ...]) -> None:
        header = [f"`{ax_row.name}` \\ `{ax_col.name}`"] + [
            f"`{serialize_param_value(vc)}`" for vc in ax_col.values
        ]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|---" + "|---:" * len(ax_col.values) + "|")
        for r_idx, vr in enumerate(ax_row.values):
            row_cells = [f"`{serialize_param_value(vr)}`"]
            for c_idx in range(len(ax_col.values)):
                key = fixed_prefix + (r_idx, c_idx)
                ev = by_coords.get(key)
                pc = plateau_by_coords.get(key)
                if ev is None:
                    row_cells.append("—")
                elif not ev.passed_gate:
                    row_cells.append(f"FAIL ({_fmt_pct(ev.total_return_pct, digits=1)})")
                elif pc and pc.is_cliff_edge:
                    row_cells.append(f"CLIFF ({_fmt_pct(ev.total_return_pct, digits=1)})")
                else:
                    ps = f"P={pc.plateau_score:.2f}" if pc else f"S={ev.raw_score:.2f}"
                    row_cells.append(
                        f"**{_fmt_pct(ev.total_return_pct, digits=1)}** ({ps})"
                    )
            lines.append("| " + " | ".join(row_cells) + " |")

    if ndim == 2:
        _render_2d_slice(())
    else:
        prefix_axes = grid.axes[:-2]
        for prefix_coords in itertools.product(*(range(len(a.values)) for a in prefix_axes)):
            label_parts = [
                f"`{ax.name} = {serialize_param_value(ax.values[idx])}`"
                for ax, idx in zip(prefix_axes, prefix_coords)
            ]
            lines.append(f"\n#### 切片 {' , '.join(label_parts)}\n")
            _render_2d_slice(prefix_coords)

    return lines


def render_candidate_yaml(report: ValidationReport) -> str:
    """生成只读的静态冻结参数草案（Fail-Closed：FAIL 或未过压力门禁绝不输出推荐参数）。"""
    rec = report.recommended_candidate
    gate = report.config.gate
    allow_rec = (
        rec is not None
        and report.overall_verdict not in ("FAIL", "INSUFFICIENT_SAMPLE")
        and (rec.passed_stress_gate or not gate.require_stress_pass)
    )
    safe_rec = rec if allow_rec else None

    audit_meta: Dict[str, Any] = {
        "strategy_name": report.strategy_name,
        "symbol": report.symbol,
        "exec_timeframe": report.exec_timeframe,
        "generated_at_utc": report.generated_at_utc,
        "snapshot_sha256": report.snapshot_sha256,
        "git_commit": report.git_commit,
    }
    if report.fingerprint is not None:
        audit_meta["code_hash"] = report.fingerprint.code_hash
        audit_meta["data_content_hash"] = report.fingerprint.data_content_hash
        audit_meta["cost_model_hash"] = report.fingerprint.cost_model_hash

    payload: Dict[str, Any] = {
        "status": "DRAFT_REQUIRES_MANUAL_REVIEW",
        "overall_verdict": report.overall_verdict,
        "verdict_reasons": list(report.verdict_reasons),
        "audit_metadata": audit_meta,
        "recommended_params": (
            {k: serialize_param_value(v) for k, v in safe_rec.params.items()}
            if safe_rec is not None
            else None
        ),
    }
    if safe_rec is not None:
        payload["full_window_summary"] = {
            "standard_return_pct": round(safe_rec.standard_eval.total_return_pct, 4),
            "standard_max_dd_pct": round(safe_rec.standard_eval.max_drawdown_pct, 4),
            "stress_return_pct": round(safe_rec.stress_eval.total_return_pct, 4),
            "stress_max_dd_pct": round(safe_rec.stress_eval.max_drawdown_pct, 4),
            "passed_stress_gate": safe_rec.passed_stress_gate,
        }
    if report.walk_forward is not None:
        payload["walk_forward_summary"] = {
            "verdict": report.walk_forward.verdict,
            "stitched_oos_return_pct": round(
                report.walk_forward.stitched_oos_return_pct, 4
            ),
            "stitched_oos_stress_return_pct": round(
                report.walk_forward.stitched_oos_stress_return_pct, 4
            ),
            "positive_oos_fold_ratio": round(
                report.walk_forward.positive_oos_fold_ratio, 4
            ),
        }
    rob_warnings = report.robustness_warnings()
    if rob_warnings:
        payload["robustness_warnings"] = list(rob_warnings)

    header = (
        "# 自动生成的候选参数冻结草案（仅供人工审核，严禁直接热加载到 exbot 实盘）\n"
        "# 请核对 overall_verdict、高原热力图与 Walk-Forward OOS 报告后再手工写入配置。\n"
    )
    return header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)


def render_markdown_report(report: ValidationReport) -> str:
    """渲染完整的 Markdown 审计报告（动态递增章节编号，无跳号）。"""
    sec = 1
    lines: List[str] = [
        f"# 策略参数稳健性验证报告 — `{report.strategy_name}`",
        "",
        f"- **标的 / 执行周期**：`{report.symbol}` / `{report.exec_timeframe}`",
        f"- **全量评估窗口**：`{report.full_window.name}` (`{report.full_window.to_dict()['eval_start_iso']}` ~ `{report.full_window.to_dict()['eval_end_iso']}`)",
        f"- **综合结论**：**`{report.overall_verdict}`**（{'；'.join(report.verdict_reasons)}）",
        f"- **审计指纹**：`generated_at={report.generated_at_utc}` | `git={report.git_commit or 'N/A'}` | `snapshot_sha256={(report.snapshot_sha256 or 'N/A')[:12]}`",
    ]
    if report.fingerprint is not None:
        fp = report.fingerprint
        lines.append(
            f"- **回测数据指纹**：`code_hash={(fp.code_hash or 'N/A')[:12]}` | "
            f"`contentHash={(fp.data_content_hash or 'N/A')[:12]}` | "
            f"`cost_model_hash={(fp.cost_model_hash or 'N/A')[:12]}` | "
            f"`bars={fp.bar_count}`"
        )
    lines.extend(
        [
            "",
            f"## {sec}. 推荐高原参数与压力测试核验",
            "",
        ]
    )
    sec += 1

    plateau_by_coords = {c.coords: c for c in report.plateau_candidates}
    if report.stress_checks:
        lines.append(
            "| 排名 | 候选参数 | 边界 | 标准收益% | 标准回撤% | 标准 PF | 严苛压力收益% | 压力回撤% | 压力 PF | 压力保留率 | 压力门禁 |"
        )
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for idx, sc in enumerate(report.stress_checks, start=1):
            ret_ratio = (
                f"{sc.stress_retention_ratio:.2f}x"
                if sc.stress_retention_ratio is not None
                and math.isfinite(sc.stress_retention_ratio)
                else "N/A"
            )
            pc = plateau_by_coords.get(sc.coords)
            b_flag = "是" if (pc and pc.is_boundary) else "否"
            lines.append(
                f"| {idx} | `{_fmt_params(sc.params)}` | {b_flag} | "
                f"{_fmt_pct(sc.standard_eval.total_return_pct)} | "
                f"{_fmt_pct(sc.standard_eval.max_drawdown_pct, signed=False)} | "
                f"{_fmt_pf(sc.standard_eval.profit_factor)} | "
                f"{_fmt_pct(sc.stress_eval.total_return_pct)} | "
                f"{_fmt_pct(sc.stress_eval.max_drawdown_pct, signed=False)} | "
                f"{_fmt_pf(sc.stress_eval.profit_factor)} | {ret_ratio} | "
                f"{'**PASS**' if sc.passed_stress_gate else '**FAIL**'} |"
            )
    else:
        lines.append("本次网格扫描无通过硬门禁与高原检测的候选参数。")

    lines.extend(["", f"## {sec}. 参数高原分布矩阵（全量评估窗口）", ""])
    sec += 1
    lines.extend(
        _render_plateau_matrix_md(report.config.grid, report.grid_evals, plateau_by_coords)
    )

    if report.ablation is not None:
        ab = report.ablation
        lines.extend(
            [
                "",
                f"## {sec}. 衍生品开关消融对照（`{ab.param_name}`，未参与寻优）",
                "",
                "| 口径 | 净收益% | 最大回撤% | PF | 轮次 | 门禁 |",
                "|---|---:|---:|---:|---:|---|",
                f"| `{ab.param_name}=True` | {_fmt_pct(ab.with_enabled.total_return_pct)} | "
                f"{_fmt_pct(ab.with_enabled.max_drawdown_pct, signed=False)} | {_fmt_pf(ab.with_enabled.profit_factor)} | "
                f"{ab.with_enabled.total_round_trips} | {'PASS' if ab.with_enabled.passed_gate else 'FAIL'} |",
                f"| `{ab.param_name}=False` | {_fmt_pct(ab.with_disabled.total_return_pct)} | "
                f"{_fmt_pct(ab.with_disabled.max_drawdown_pct, signed=False)} | {_fmt_pf(ab.with_disabled.profit_factor)} | "
                f"{ab.with_disabled.total_round_trips} | {'PASS' if ab.with_disabled.passed_gate else 'FAIL'} |",
                "",
                f"收益归因差值（On - Off）：`{ab.delta_return_pct:+.2f} pp`，回撤差值：`{ab.delta_max_dd_pct:+.2f} pp`。",
            ]
        )
        sec += 1

    if report.walk_forward is not None:
        wf = report.walk_forward
        lines.extend(
            [
                "",
                f"## {sec}. Walk-Forward 滚动样本外验证",
                "",
                f"- **Walk-Forward 结论**：**`{wf.verdict}`**（{'；'.join(wf.verdict_reasons)}）",
                f"- **有效折叠**：`{wf.valid_fold_count} / {wf.total_fold_count}` | **OOS 拼接标准收益**：`{wf.stitched_oos_return_pct:+.2f}%` | **OOS 拼接压力收益**：`{wf.stitched_oos_stress_return_pct:+.2f}%`",
                f"- **正收益 OOS 占比**：标准 `{wf.positive_oos_fold_ratio:.0%}` / 压力 `{wf.positive_oos_stress_fold_ratio:.0%}` | **OOS/IS 几何衰减中位数**：`{f'{wf.median_oos_is_return_ratio:.2f}' if wf.median_oos_is_return_ratio is not None else 'N/A'}`",
                "",
                "| Fold | IS 区间 | OOS 区间 | IS 高原选中参数 | IS 收益% | OOS 标准收益% (回撤%) | OOS 压力收益% (回撤%) | OOS/IS 比 |",
                "|---:|---|---|---|---:|---:|---:|---:|",
            ]
        )
        sec += 1
        for fr in wf.folds:
            is_d = fr.fold.is_window.to_dict()
            oos_d = fr.fold.oos_window.to_dict()
            is_rng = f"{is_d['eval_start_iso'][:10]}~{is_d['eval_end_iso'][:10]}"
            oos_rng = f"{oos_d['eval_start_iso'][:10]}~{oos_d['eval_end_iso'][:10]}"
            if fr.selected_candidate is None or fr.oos_standard is None or fr.oos_stress is None:
                lines.append(
                    f"| {fr.fold.fold_id} | {is_rng} | {oos_rng} | *无合格高原* | — | — | — | — |"
                )
            else:
                ratio_s = (
                    f"{fr.oos_is_return_ratio:.2f}"
                    if fr.oos_is_return_ratio is not None
                    else "N/A"
                )
                lines.append(
                    f"| {fr.fold.fold_id} | {is_rng} | {oos_rng} | "
                    f"`{_fmt_params(fr.selected_candidate.params)}` | "
                    f"{_fmt_pct(fr.selected_candidate.center_eval.total_return_pct)} | "
                    f"{_fmt_pct(fr.oos_standard.total_return_pct)} ({fr.oos_standard.max_drawdown_pct:.1f}%) | "
                    f"{_fmt_pct(fr.oos_stress.total_return_pct)} ({fr.oos_stress.max_drawdown_pct:.1f}%) | "
                    f"{ratio_s} |"
                )

        if wf.monte_carlo is not None:
            mc = wf.monte_carlo
            mode_lbl = "复利几何" if mc.compounding else "固定本金"
            lines.extend(
                [
                    "",
                    f"**OOS Monte Carlo 回撤审计**（`mode={mode_lbl}`, `block_size={mc.block_size}`, `iterations={mc.iterations}`, `seed={mc.seed}`, `trades={mc.trade_count}`）："
                    f"P50 最大回撤 `{mc.p50_max_dd_pct:.2f}%`，P95 最大回撤 **`{mc.p95_max_dd_pct:.2f}%`**，"
                    f"P99 最大回撤 `{mc.p99_max_dd_pct:.2f}%`，期末亏损概率 `{mc.prob_net_loss:.1%}`。",
                ]
            )
        if wf.block_bootstrap is not None:
            bb = wf.block_bootstrap
            bb_mode = "复利几何" if bb.compounding else "固定本金"
            lines.extend(
                [
                    "",
                    f"**OOS Circular Block Bootstrap 回撤审计**（`mode={bb_mode}`, `block_size={bb.block_size}`, `iterations={bb.iterations}`, `seed={bb.seed}`, `trades={bb.trade_count}`）："
                    f"P50 最大回撤 `{bb.p50_max_dd_pct:.2f}%`，P95 最大回撤 **`{bb.p95_max_dd_pct:.2f}%`**，"
                    f"P99 最大回撤 `{bb.p99_max_dd_pct:.2f}%`，期末亏损概率 `{bb.prob_net_loss:.1%}`。",
                ]
            )

    if report.rolling_slices:
        lines.extend(
            [
                "",
                f"## {sec}. 推荐参数滚动子周期切片检验",
                "",
                "| 切片 | 区间 | 标准收益% | 标准回撤% | 压力收益% | 压力回撤% | 轮次 |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        sec += 1
        for sl in report.rolling_slices:
            wd = sl.window.to_dict()
            lines.append(
                f"| `{sl.window.name}` | {wd['eval_start_iso'][:10]}~{wd['eval_end_iso'][:10]} | "
                f"{_fmt_pct(sl.standard.total_return_pct)} | {sl.standard.max_drawdown_pct:.2f}% | "
                f"{_fmt_pct(sl.stress.total_return_pct)} | {sl.stress.max_drawdown_pct:.2f}% | "
                f"{sl.standard.total_round_trips} |"
            )

    if (
        report.dsr is not None
        or report.cscv_pbo is not None
        or report.block_bootstrap is not None
    ):
        lines.extend(["", f"## {sec}. 统计稳健性审计（DSR / CSCV PBO / Block Bootstrap）", ""])
        sec += 1
        if report.dsr is not None:
            d = report.dsr
            lines.append(
                f"- **非年化 Deflated Sharpe Ratio (DSR)**：`dsr_prob={d.dsr_prob:.4f}` | "
                f"`z={d.z_score:.3f}` | `raw_sharpe={d.raw_sharpe:.4f}` | "
                f"`SR*={d.expected_max_sharpe:.4f}` | `n_trials={d.n_trials}` | `T={d.sample_count}` | "
                f"`skew={d.skewness:.3f}` | `excess_kurt={d.excess_kurtosis:.3f}`"
            )
        if report.cscv_pbo is not None:
            p = report.cscv_pbo
            lines.append(
                f"- **CSCV PBO（回测过拟合概率）**：`PBO={p.pbo:.2%}` | "
                f"`median_logit={p.median_logit:.4f}` | `prob_oos_loss={p.prob_oos_loss:.2%}` | "
                f"`candidates={p.n_candidates}` | `slices={p.n_slices}` | "
                f"`combos={p.combinations_evaluated}/{p.total_combinations}`"
            )
            if p.pbo > 0.50:
                lines.append(
                    f"- **高过拟合风险告警**：CSCV PBO = `{p.pbo:.2%}` > `50.00%`，样本内最优参数在样本外大概率跑输中位数，建议缩减参数自由度或拒绝上线。"
                )
        if report.block_bootstrap is not None:
            bb = report.block_bootstrap
            bb_mode = "复利几何" if bb.compounding else "固定本金"
            lines.append(
                f"- **Circular Block Bootstrap 回撤审计**（`mode={bb_mode}`, `block_size={bb.block_size}`, `iterations={bb.iterations}`, `trades={bb.trade_count}`）："
                f"P50 `{bb.p50_max_dd_pct:.2f}%` / P95 **`{bb.p95_max_dd_pct:.2f}%`** / "
                f"P99 `{bb.p99_max_dd_pct:.2f}%` / 亏损概率 `{bb.prob_net_loss:.1%}`"
            )

    lines.extend(
        [
            "",
            f"## {sec}. 候选参数冻结草案（需人工复核后上线）",
            "",
            "```yaml",
            render_candidate_yaml(report).rstrip(),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def save_validation_artifacts(
    report: ValidationReport,
    output_dir: Path,
    stem: str,
) -> Dict[str, Path]:
    """将验证报告落盘为 JSON（严格 RFC 8259 allow_nan=False）、Markdown 与 YAML 候选草案。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"
    yaml_path = output_dir / f"{stem}_candidate.yaml"

    json_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    yaml_path.write_text(render_candidate_yaml(report), encoding="utf-8")

    return {
        "json": json_path,
        "markdown": md_path,
        "yaml": yaml_path,
    }
