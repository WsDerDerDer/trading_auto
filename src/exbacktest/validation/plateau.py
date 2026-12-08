# -*- coding: utf-8 -*-
"""参数高原（Plateau）检测：邻域平滑打分，系统性淘汰孤立过拟合尖峰与局部低谷。"""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

from exbacktest.validation.runner import EvalSummary
from exbacktest.validation.spec import ParamGrid, serialize_param_value

__all__ = [
    "PlateauCandidate",
    "rank_plateau_candidates",
]


@dataclass(frozen=True)
class PlateauCandidate:
    """单个候选点及其 1-hop 邻域稳健性评估结果。"""

    coords: Tuple[int, ...]
    params: Dict[str, Any]
    center_eval: EvalSummary
    neighbor_count: int
    neighbor_pass_count: int
    neighbor_fail_ratio: float
    neighbor_median_score: float
    neighbor_min_score: float
    region_std_score: float
    plateau_score: float
    is_cliff_edge: bool
    is_boundary: bool = False
    rejected_reason: Optional[str] = None

    @property
    def accepted(self) -> bool:
        return (not self.is_cliff_edge) and (self.rejected_reason is None)

    def to_dict(self) -> Dict[str, Any]:
        pf = self.center_eval.profit_factor
        return {
            "coords": list(self.coords),
            "params": {k: serialize_param_value(v) for k, v in self.params.items()},
            "center_raw_score": round(self.center_eval.raw_score, 6),
            "center_return_pct": (
                round(self.center_eval.total_return_pct, 4)
                if math.isfinite(self.center_eval.total_return_pct)
                else None
            ),
            "center_max_dd_pct": (
                round(self.center_eval.max_drawdown_pct, 4)
                if math.isfinite(self.center_eval.max_drawdown_pct)
                else None
            ),
            "center_pf": (
                round(pf, 4) if (pf is not None and math.isfinite(pf)) else None
            ),
            "center_round_trips": self.center_eval.total_round_trips,
            "neighbor_count": self.neighbor_count,
            "neighbor_pass_count": self.neighbor_pass_count,
            "neighbor_fail_ratio": round(self.neighbor_fail_ratio, 4),
            "neighbor_median_score": round(self.neighbor_median_score, 6),
            "neighbor_min_score": round(self.neighbor_min_score, 6),
            "region_std_score": round(self.region_std_score, 6),
            "plateau_score": round(self.plateau_score, 6),
            "is_cliff_edge": self.is_cliff_edge,
            "is_boundary": self.is_boundary,
            "accepted": self.accepted,
            "rejected_reason": self.rejected_reason,
        }


def rank_plateau_candidates(
    evals: Sequence[EvalSummary],
    grid: ParamGrid,
    *,
    std_penalty: float = 0.50,
    max_neighbor_fail_ratio: float = 0.40,
    top_k: int = 5,
    include_rejected: bool = False,
) -> List[PlateauCandidate]:
    """对网格评估结果执行高原检测与稳健排序。

    核心防尖峰与防低谷机制：
      1. 中心点未通过 ``GatePolicy`` 直接淘汰。
      2. 取 1-hop 邻域点：若邻域门禁失败率 ``> max_neighbor_fail_ratio``，判定为
         悬崖边缘/孤立尖峰（``is_cliff_edge=True``）并淘汰。
      3. 保守位置基准 ``base = min(center_raw_score, median(neighbor_scores))``，
         再减去无偏样本标准差惩罚：
         ``plateau_score = min(center, median(neighbors)) - std_penalty * stdev([center] + neighbors)``。
         - 孤立尖峰（中心极高、邻域很低）被 ``median(neighbors)`` 与大标准差压低；
         - 局部低谷（中心偏低、邻域偏高）被 ``center`` 本身封顶，绝无法借邻居高分反超自身表现；
         - 使用无偏样本标准差 ``stdev`` 消除小样本角落点的 ``pstdev`` 偏差，并在同分时优先内部完整邻域点。
    """
    if std_penalty < 0:
        raise ValueError(f"std_penalty 不能为负: {std_penalty}")
    if not (0.0 <= max_neighbor_fail_ratio <= 1.0):
        raise ValueError(f"max_neighbor_fail_ratio 必须在 [0, 1]: {max_neighbor_fail_ratio}")

    by_coords: Dict[Tuple[int, ...], EvalSummary] = {ev.coords: ev for ev in evals}
    accepted_list: List[PlateauCandidate] = []
    rejected_list: List[PlateauCandidate] = []

    for ev in evals:
        boundary = grid.is_boundary(ev.coords)
        if not ev.passed_gate:
            if include_rejected:
                rejected_list.append(
                    PlateauCandidate(
                        coords=ev.coords,
                        params=dict(ev.params),
                        center_eval=ev,
                        neighbor_count=0,
                        neighbor_pass_count=0,
                        neighbor_fail_ratio=1.0,
                        neighbor_median_score=ev.raw_score,
                        neighbor_min_score=ev.raw_score,
                        region_std_score=0.0,
                        plateau_score=ev.raw_score,
                        is_cliff_edge=False,
                        is_boundary=boundary,
                        rejected_reason="center_failed_gate:" + ";".join(ev.gate_reasons),
                    )
                )
            continue

        nbr_coords = [c for c in grid.neighbors_1hop(ev.coords) if c in by_coords]
        nbr_evals = [by_coords[c] for c in nbr_coords]
        n_total = len(nbr_evals)

        if n_total == 0:
            cand = PlateauCandidate(
                coords=ev.coords,
                params=dict(ev.params),
                center_eval=ev,
                neighbor_count=0,
                neighbor_pass_count=0,
                neighbor_fail_ratio=0.0,
                neighbor_median_score=ev.raw_score,
                neighbor_min_score=ev.raw_score,
                region_std_score=0.0,
                plateau_score=ev.raw_score,
                is_cliff_edge=False,
                is_boundary=False,
                rejected_reason=None,
            )
            accepted_list.append(cand)
            continue

        n_pass = sum(1 for ne in nbr_evals if ne.passed_gate)
        fail_ratio = (n_total - n_pass) / n_total

        nbr_scores = [
            ne.raw_score if ne.passed_gate else min(0.0, ne.raw_score)
            for ne in nbr_evals
        ]
        nbr_median = float(statistics.median(nbr_scores))
        nbr_min = float(min(nbr_scores))
        region_scores = [ev.raw_score] + nbr_scores
        region_std = (
            float(statistics.stdev(region_scores)) if len(region_scores) >= 2 else 0.0
        )
        conservative_base = min(ev.raw_score, nbr_median)
        p_score = round(conservative_base - std_penalty * region_std, 6)

        is_cliff = fail_ratio > max_neighbor_fail_ratio
        rej_reason = (
            f"cliff_edge:neighbor_fail_ratio={fail_ratio:.2f}>{max_neighbor_fail_ratio:.2f}"
            if is_cliff
            else None
        )

        cand = PlateauCandidate(
            coords=ev.coords,
            params=dict(ev.params),
            center_eval=ev,
            neighbor_count=n_total,
            neighbor_pass_count=n_pass,
            neighbor_fail_ratio=fail_ratio,
            neighbor_median_score=nbr_median,
            neighbor_min_score=nbr_min,
            region_std_score=region_std,
            plateau_score=p_score,
            is_cliff_edge=is_cliff,
            is_boundary=boundary,
            rejected_reason=rej_reason,
        )
        if cand.accepted:
            accepted_list.append(cand)
        elif include_rejected:
            rejected_list.append(cand)

    # 排序键：高原分降序 -> 邻域失败率升序 -> 优先内部完整邻域点 -> 中心分降序 -> 坐标升序
    accepted_list.sort(
        key=lambda c: (
            -c.plateau_score,
            c.neighbor_fail_ratio,
            1 if c.is_boundary else 0,
            -c.center_eval.raw_score,
            c.coords,
        )
    )

    if top_k > 0:
        accepted_list = accepted_list[:top_k]

    if include_rejected:
        rejected_list.sort(key=lambda c: (-c.plateau_score, c.coords))
        return accepted_list + rejected_list
    return accepted_list
