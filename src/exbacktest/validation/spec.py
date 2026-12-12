# -*- coding: utf-8 -*-
"""策略参数稳健性验证模块：核心数据契约与防过拟合约束。

本模块仅服务于离线研究与参数稳健性体检，严禁反向依赖 ``exbot`` 实盘层。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import Enum
import itertools
import math
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

from exbacktest.metrics import BacktestMetrics
from exbacktest.models import FillConfig, IntraBarPath, MarketFillTiming
from exexec.models import ZERO

__all__ = [
    "DAY_MS",
    "DEFAULT_STRESS_FILL_CONFIG",
    "FORBIDDEN_GRID_PARAM_NAMES",
    "GatePolicy",
    "GridPoint",
    "GridSampler",
    "ObjectiveSpec",
    "ParamAxis",
    "ParamGrid",
    "ParamSampler",
    "SplitMode",
    "SplitSpec",
    "TimeRange",
    "ValidationConfig",
    "WalkForwardFold",
    "ms_to_utc_iso",
    "parse_grid_specs",
    "serialize_param_value",
]

DAY_MS = 86_400_000

# 衍生品数据受交易所 API 限制仅约 30 天历史，默认禁止纳入连续网格寻优，
# 仅允许在 Stage 3 做独立的 2 点开/关消融对照。
FORBIDDEN_GRID_PARAM_NAMES = frozenset(
    {
        "enable_derivatives",
        "enable_enhanced_factors",
        "derivatives_weight",
        "crowding_brake_ratio",
        "crowding_brake_cap",
    }
)

DEFAULT_STRESS_FILL_CONFIG = FillConfig(
    intra_bar_path=IntraBarPath.PESSIMISTIC,
    market_fill_timing=MarketFillTiming.NEXT_OPEN,
    spread_bp=Decimal("2"),
    taker_slippage_bp=Decimal("3"),
)


def ms_to_utc_iso(ts_ms: int) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def serialize_param_value(val: Any) -> Any:
    """将参数值转为 JSON/YAML 友好的保精度表示（Decimal 保持字符串）。"""
    if isinstance(val, Decimal):
        return str(val)
    if isinstance(val, (bool, int, float, str)) or val is None:
        return val
    return str(val)


def _is_finite_decimal(val: Optional[Decimal]) -> bool:
    return val is not None and val.is_finite()


def _dedup_key(val: Any) -> Tuple[str, Any]:
    """统一去重键：区分 bool 与数值，同时将等价数值（如 int(1) 与 Decimal('1.0')）判重。"""
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, (int, Decimal)):
        d = Decimal(val)
        if not d.is_finite():
            raise ValueError(f"参数轴取值必须为有限数: {val!r}")
        return ("num", d.normalize())
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"参数轴取值必须为有限数: {val!r}")
        return ("num", Decimal(str(val)).normalize())
    return (type(val).__name__, val)


@dataclass(frozen=True)
class ParamAxis:
    """单个离散参数轴。"""

    name: str
    values: Tuple[Any, ...]

    def __post_init__(self) -> None:
        clean_name = self.name.strip()
        if not clean_name:
            raise ValueError("ParamAxis.name 不能为空")
        object.__setattr__(self, "name", clean_name)

        vals = tuple(self.values)
        if not vals:
            raise ValueError(f"ParamAxis({clean_name!r}) 至少需要 1 个取值")

        seen = set()
        for v in vals:
            key = _dedup_key(v)
            if key in seen:
                raise ValueError(f"ParamAxis({clean_name!r}) 包含重复或数值等价取值: {v!r}")
            seen.add(key)
        object.__setattr__(self, "values", vals)

    def __len__(self) -> int:
        return len(self.values)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "values": [serialize_param_value(v) for v in self.values],
        }


@dataclass(frozen=True)
class GridPoint:
    """网格中的一个候选参数组合及其多维离散坐标。"""

    coords: Tuple[int, ...]
    params: Dict[str, Any]

    def params_serialized(self) -> Dict[str, Any]:
        return {k: serialize_param_value(v) for k, v in self.params.items()}


class ParamSampler(Protocol):
    """候选参数采样器协议（预留扩展插槽，支持未来接入 Random/Optuna 采样器）。"""

    def iter_candidates(self) -> Iterator[GridPoint]:
        ...

    def total_candidates(self) -> int:
        ...


@dataclass(frozen=True)
class ParamGrid:
    """受控的低维粗粒度参数网格（默认限制维度 <= 3 且总组合 <= 120）。"""

    axes: Tuple[ParamAxis, ...]
    max_dims: int = 3
    max_combos: int = 120
    allow_large_grid: bool = False
    allow_derivatives_tuning: bool = False

    def __post_init__(self) -> None:
        axes = tuple(self.axes)
        if not axes:
            raise ValueError("ParamGrid 至少需要 1 个参数轴")
        names = [a.name for a in axes]
        if len(set(names)) != len(names):
            raise ValueError(f"ParamGrid 包含重复参数名: {names}")

        if not self.allow_derivatives_tuning:
            forbidden = [n for n in names if n in FORBIDDEN_GRID_PARAM_NAMES]
            if forbidden:
                raise ValueError(
                    f"衍生品相关参数 {forbidden} 默认禁止进入网格寻优（仅作独立消融对照）；"
                    f"如确需测试请显式设置 allow_derivatives_tuning=True"
                )

        if not self.allow_large_grid:
            if len(axes) > self.max_dims:
                raise ValueError(
                    f"参数维度 {len(axes)} 超过防过拟合上限 max_dims={self.max_dims}；"
                    f"请冻结次要参数或显式设置 allow_large_grid=True"
                )
            total = 1
            for a in axes:
                total *= len(a.values)
            if total > self.max_combos:
                raise ValueError(
                    f"网格组合数 {total} 超过防过拟合上限 max_combos={self.max_combos}；"
                    f"请放宽步长或显式设置 allow_large_grid=True"
                )
        object.__setattr__(self, "axes", axes)

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(len(a.values) for a in self.axes)

    @property
    def axis_names(self) -> Tuple[str, ...]:
        return tuple(a.name for a in self.axes)

    def total_candidates(self) -> int:
        total = 1
        for n in self.shape:
            total *= n
        return total

    def iter_candidates(self) -> Iterator[GridPoint]:
        index_ranges = [range(len(a.values)) for a in self.axes]
        for coords in itertools.product(*index_ranges):
            params = {
                axis.name: axis.values[idx]
                for axis, idx in zip(self.axes, coords)
            }
            yield GridPoint(coords=coords, params=params)

    def is_boundary(self, coords: Tuple[int, ...]) -> bool:
        """判断坐标是否位于任意非退化维度（长度 > 1）的边界上。"""
        return any(
            size > 1 and (c == 0 or c == size - 1)
            for c, size in zip(coords, self.shape)
        )

    def neighbors_1hop(self, coords: Tuple[int, ...]) -> List[Tuple[int, ...]]:
        """返回曼哈顿距离为 1 的所有合法直接邻域坐标。"""
        if len(coords) != len(self.axes):
            raise ValueError(f"坐标维度 {len(coords)} 与网格维度 {len(self.axes)} 不一致")
        out: List[Tuple[int, ...]] = []
        for dim, (c, size) in enumerate(zip(coords, self.shape)):
            if c - 1 >= 0:
                nxt = list(coords)
                nxt[dim] = c - 1
                out.append(tuple(nxt))
            if c + 1 < size:
                nxt = list(coords)
                nxt[dim] = c + 1
                out.append(tuple(nxt))
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "axes": [a.to_dict() for a in self.axes],
            "shape": list(self.shape),
            "total_candidates": self.total_candidates(),
        }


# 保持语义清晰：GridSampler 是 ParamGrid 的别名（满足 ParamSampler 协议）
GridSampler = ParamGrid


def _coerce_cli_value(raw: str, hint: Optional[type] = None) -> Any:
    s = raw.strip()
    if hint is Decimal:
        val = Decimal(s)
        if not val.is_finite():
            raise ValueError(f"非有限 Decimal 参数值: {raw!r}")
        return val
    if hint is int:
        return int(s)
    if hint is float:
        val = float(s)
        if not math.isfinite(val):
            raise ValueError(f"非有限 float 参数值: {raw!r}")
        return val
    if hint is bool:
        low = s.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise ValueError(f"无法解析布尔值: {raw!r}")
    if hint is str:
        return s

    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if "." not in s and "e" not in low:
            return int(s)
    except ValueError:
        pass
    try:
        d = Decimal(s)
        if not d.is_finite():
            raise ValueError(f"非有限数值参数: {raw!r}")
        return d
    except InvalidOperation:
        return s


def parse_grid_specs(
    specs: Sequence[str],
    *,
    type_hints: Optional[Mapping[str, type]] = None,
    max_dims: int = 3,
    max_combos: int = 120,
    allow_large_grid: bool = False,
    allow_derivatives_tuning: bool = False,
) -> ParamGrid:
    """解析 CLI 参数网格字符串，例如 ``['atr_sl_mult=1.8,2.0,2.2', 'cooldown_bars=6,12']``。"""
    hints = dict(type_hints or {})
    axes: List[ParamAxis] = []
    for item in specs:
        if "=" not in item:
            raise ValueError(f"网格参数格式错误（应为 name=v1,v2,...）: {item!r}")
        name, raw_vals = item.split("=", 1)
        name = name.strip()
        parts = [p.strip() for p in raw_vals.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"网格参数 {name!r} 缺少取值")
        hint = hints.get(name)
        vals = tuple(_coerce_cli_value(p, hint) for p in parts)
        # 无显式类型提示且同一轴混有 int 与 Decimal 时，统一提升为 Decimal 保持类型一致
        if hint is None and any(isinstance(v, Decimal) for v in vals) and any(
            type(v) is int for v in vals
        ):
            vals = tuple(Decimal(v) if type(v) is int else v for v in vals)
        axes.append(ParamAxis(name=name, values=vals))
    return ParamGrid(
        axes=tuple(axes),
        max_dims=max_dims,
        max_combos=max_combos,
        allow_large_grid=allow_large_grid,
        allow_derivatives_tuning=allow_derivatives_tuning,
    )


class SplitMode(str, Enum):
    ROLLING_WF = "rolling_wf"
    ANCHORED_WF = "anchored_wf"
    ROLLING_SLICES = "rolling_slices"


@dataclass(frozen=True)
class TimeRange:
    """UTC 毫秒级评估时间窗口（预热段与评估段严格分离）。"""

    name: str
    eval_start_ts: int
    eval_end_ts: int
    warmup_start_ts: int

    def __post_init__(self) -> None:
        if self.warmup_start_ts > self.eval_start_ts:
            raise ValueError(
                f"TimeRange({self.name!r}) warmup_start_ts ({self.warmup_start_ts}) "
                f"> eval_start_ts ({self.eval_start_ts})"
            )
        if self.eval_start_ts >= self.eval_end_ts:
            raise ValueError(
                f"TimeRange({self.name!r}) eval_start_ts ({self.eval_start_ts}) "
                f">= eval_end_ts ({self.eval_end_ts})"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "eval_start_ts": self.eval_start_ts,
            "eval_start_iso": ms_to_utc_iso(self.eval_start_ts),
            "eval_end_ts": self.eval_end_ts,
            "eval_end_iso": ms_to_utc_iso(self.eval_end_ts),
            "warmup_start_ts": self.warmup_start_ts,
            "warmup_start_iso": ms_to_utc_iso(self.warmup_start_ts),
        }


@dataclass(frozen=True)
class WalkForwardFold:
    """单个 Walk-Forward 折叠：IS（样本内选参）+ Purge 隔离带 + OOS（样本外验收）+ Embargo 缓冲带。"""

    fold_id: int
    is_window: TimeRange
    oos_window: TimeRange
    purge_ms: int
    embargo_ms: int = 0

    def __post_init__(self) -> None:
        if self.purge_ms < 0:
            raise ValueError(f"purge_ms 不能为负: {self.purge_ms}")
        if self.embargo_ms < 0:
            raise ValueError(f"embargo_ms 不能为负: {self.embargo_ms}")
        if self.oos_window.eval_start_ts < self.is_window.eval_end_ts + self.purge_ms:
            raise ValueError(
                f"Fold {self.fold_id} 存在跨窗泄漏："
                f"oos.eval_start_ts={self.oos_window.eval_start_ts} < "
                f"is.eval_end_ts + purge_ms={self.is_window.eval_end_ts + self.purge_ms}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "purge_ms": self.purge_ms,
            "embargo_ms": self.embargo_ms,
            "is_window": self.is_window.to_dict(),
            "oos_window": self.oos_window.to_dict(),
        }


@dataclass(frozen=True)
class SplitSpec:
    """时间切分配置（默认禁止 OOS 窗口重叠，支持动态 purge_bars=max(4, p95_holding_bars) 与 embargo_bars）。"""

    mode: SplitMode = SplitMode.ROLLING_WF
    is_days: float = 60.0
    oos_days: float = 30.0
    step_days: float = 30.0
    warmup_days: float = 30.0
    purge_bars: Optional[int] = None
    allow_overlapping_oos: bool = False
    p95_holding_bars: Optional[int] = None
    embargo_bars: int = 0

    def __post_init__(self) -> None:
        if self.is_days <= 0 or self.oos_days <= 0 or self.step_days <= 0:
            raise ValueError("is_days / oos_days / step_days 必须 > 0")
        if self.warmup_days < 0:
            raise ValueError("warmup_days 不能为负")
        if self.p95_holding_bars is not None and self.p95_holding_bars < 0:
            raise ValueError("p95_holding_bars 不能为负")
        if self.embargo_bars < 0:
            raise ValueError("embargo_bars 不能为负")
        if self.purge_bars is None:
            resolved_purge = (
                max(4, int(math.ceil(self.p95_holding_bars)))
                if self.p95_holding_bars is not None
                else 4
            )
            object.__setattr__(self, "purge_bars", resolved_purge)
        elif self.purge_bars < 0:
            raise ValueError("purge_bars 不能为负")
        if (
            self.mode in (SplitMode.ROLLING_WF, SplitMode.ANCHORED_WF)
            and not self.allow_overlapping_oos
            and self.step_days < self.oos_days
        ):
            raise ValueError(
                f"Walk-Forward 要求 step_days ({self.step_days}) >= oos_days ({self.oos_days}) "
                f"以防止 OOS 窗口重叠造成收益与交易双重计数；如确需重叠请显式设置 allow_overlapping_oos=True"
            )

    def resolve_purge_bars(self, p95_holding_bars: Optional[float] = None) -> int:
        """计算生效的 purge_bars：若传入 p95_holding_bars，则取 max(4, purge_bars, ceil(p95_holding_bars))。"""
        base = int(self.purge_bars) if self.purge_bars is not None else 4
        if p95_holding_bars is not None and math.isfinite(p95_holding_bars) and p95_holding_bars > 0:
            return max(4, base, int(math.ceil(p95_holding_bars)))
        return base

    def generate_folds(
        self,
        data_start_ts: int,
        data_end_ts: int,
        bar_ms: int,
        *,
        p95_holding_bars: Optional[float] = None,
    ) -> List[WalkForwardFold]:
        """在 ``[data_start_ts, data_end_ts]`` 内生成严格无前视泄漏的 Walk-Forward 折叠（含 Purge + Embargo）。"""
        if bar_ms <= 0:
            raise ValueError(f"bar_ms 必须 > 0: {bar_ms}")
        warmup_ms = int(round(self.warmup_days * DAY_MS))
        is_ms = int(round(self.is_days * DAY_MS))
        oos_ms = int(round(self.oos_days * DAY_MS))
        step_ms = int(round(self.step_days * DAY_MS))
        eff_purge_bars = self.resolve_purge_bars(p95_holding_bars)
        purge_ms = eff_purge_bars * int(bar_ms)
        embargo_ms = int(self.embargo_bars) * int(bar_ms)

        first_eval_start = data_start_ts + warmup_ms
        folds: List[WalkForwardFold] = []
        fold_id = 1
        cursor = first_eval_start

        while True:
            if self.mode is SplitMode.ANCHORED_WF:
                is_start = first_eval_start
                is_end = cursor + is_ms
            else:
                is_start = cursor
                is_end = is_start + is_ms

            oos_start = is_end + purge_ms
            oos_end = oos_start + oos_ms
            if oos_end > data_end_ts:
                break

            is_warmup = max(data_start_ts, is_start - warmup_ms)
            oos_warmup = max(data_start_ts, oos_start - warmup_ms)
            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    is_window=TimeRange(
                        name=f"F{fold_id}_IS",
                        eval_start_ts=is_start,
                        eval_end_ts=is_end,
                        warmup_start_ts=is_warmup,
                    ),
                    oos_window=TimeRange(
                        name=f"F{fold_id}_OOS",
                        eval_start_ts=oos_start,
                        eval_end_ts=oos_end,
                        warmup_start_ts=oos_warmup,
                    ),
                    purge_ms=purge_ms,
                    embargo_ms=embargo_ms,
                )
            )
            fold_id += 1
            # 相邻折叠 OOS 边界施加 embargo_ms 隔离（不破坏 allow_overlapping_oos=False 时的无重叠约束）
            cursor += step_ms + (embargo_ms if not self.allow_overlapping_oos else 0)

        return folds

    def generate_slices(
        self,
        data_start_ts: int,
        data_end_ts: int,
        *,
        slice_days: Optional[float] = None,
        step_days: Optional[float] = None,
    ) -> List[TimeRange]:
        """生成固定长度的滚动时间切片（用于评估参数在不同子周期上的稳定性）。"""
        warmup_ms = int(round(self.warmup_days * DAY_MS))
        win_ms = int(round((slice_days if slice_days is not None else self.oos_days) * DAY_MS))
        stp_ms = int(round((step_days if step_days is not None else self.step_days) * DAY_MS))
        if win_ms <= 0 or stp_ms <= 0:
            raise ValueError("slice_days 与 step_days 必须 > 0")

        slices: List[TimeRange] = []
        idx = 1
        cur = data_start_ts + warmup_ms
        while cur + win_ms <= data_end_ts:
            slices.append(
                TimeRange(
                    name=f"S{idx}",
                    eval_start_ts=cur,
                    eval_end_ts=cur + win_ms,
                    warmup_start_ts=max(data_start_ts, cur - warmup_ms),
                )
            )
            idx += 1
            cur += stp_ms
        return slices

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "is_days": self.is_days,
            "oos_days": self.oos_days,
            "step_days": self.step_days,
            "warmup_days": self.warmup_days,
            "purge_bars": self.purge_bars,
            "p95_holding_bars": self.p95_holding_bars,
            "embargo_bars": self.embargo_bars,
            "allow_overlapping_oos": self.allow_overlapping_oos,
        }


@dataclass(frozen=True)
class GatePolicy:
    """Fail-Closed 硬门禁策略：任何非有限数值或风控越界一律淘汰，绝不抛异常崩溃。"""

    require_zero_liquidations: bool = True
    min_round_trips: int = 15
    max_drawdown_pct: Decimal = Decimal("50.0")
    min_profit_factor: Decimal = Decimal("1.05")
    min_return_pct: Optional[Decimal] = Decimal("0")
    require_stress_pass: bool = True
    min_stress_return_pct: Decimal = Decimal("0")
    min_stress_profit_factor: Decimal = Decimal("1.00")
    max_stress_drawdown_pct: Optional[Decimal] = None
    min_dsr: Optional[float] = 0.95
    max_pbo: Optional[float] = 0.35
    min_stat_samples: int = 30

    def __post_init__(self) -> None:
        if self.min_dsr is not None:
            if not math.isfinite(self.min_dsr) or not (0.0 <= self.min_dsr <= 1.0):
                raise ValueError(f"min_dsr 必须在 [0, 1] 之间: {self.min_dsr!r}")
        if self.max_pbo is not None:
            if not math.isfinite(self.max_pbo) or not (0.0 <= self.max_pbo <= 1.0):
                raise ValueError(f"max_pbo 必须在 [0, 1] 之间: {self.max_pbo!r}")
        if self.min_stat_samples < 0:
            raise ValueError(f"min_stat_samples 不能为负: {self.min_stat_samples!r}")

    def check_robustness(
        self,
        *,
        dsr_prob: Optional[float] = None,
        pbo: Optional[float] = None,
        sample_count: Optional[int] = None,
    ) -> Tuple[bool, List[str]]:
        """校验 DSR / CSCV-PBO 统计稳健性门禁（默认强制 min_dsr=0.95, max_pbo=0.35, 样本 < 30 返 INSUFFICIENT_SAMPLE）。"""
        reasons: List[str] = []
        if self.min_dsr is None and self.max_pbo is None:
            return True, reasons
        if sample_count is not None and sample_count < self.min_stat_samples:
            reasons.append(f"INSUFFICIENT_SAMPLE(trades={sample_count}<{self.min_stat_samples})")
            return False, reasons
        if self.min_dsr is not None:
            if dsr_prob is None or not math.isfinite(dsr_prob):
                reasons.append("dsr=None")
            elif dsr_prob < self.min_dsr:
                reasons.append(f"dsr={dsr_prob:.4f}<{self.min_dsr:.4f}")
        if self.max_pbo is not None:
            if pbo is None or not math.isfinite(pbo):
                reasons.append("pbo=None")
            elif pbo > self.max_pbo:
                reasons.append(f"pbo={pbo:.4f}>{self.max_pbo:.4f}")
        return (len(reasons) == 0), reasons

    def _check_finite_core(self, metrics: BacktestMetrics, prefix: str) -> List[str]:
        bad: List[str] = []
        if not _is_finite_decimal(metrics.final_equity):
            bad.append(f"{prefix}non_finite_final_equity")
        if not _is_finite_decimal(metrics.total_return_pct):
            bad.append(f"{prefix}non_finite_return_pct")
        if not _is_finite_decimal(metrics.max_drawdown_pct):
            bad.append(f"{prefix}non_finite_max_dd_pct")
        if metrics.profit_factor is not None and not metrics.profit_factor.is_finite():
            bad.append(f"{prefix}non_finite_profit_factor")
        return bad

    def check_standard(
        self,
        metrics: BacktestMetrics,
        *,
        min_round_trips_override: Optional[int] = None,
    ) -> Tuple[bool, List[str]]:
        reasons = self._check_finite_core(metrics, prefix="")
        if reasons:
            return False, reasons

        min_rt = (
            min_round_trips_override
            if min_round_trips_override is not None
            else self.min_round_trips
        )
        if self.require_zero_liquidations and metrics.liquidation_count > 0:
            reasons.append(f"liquidation_count={metrics.liquidation_count}>0")
        if metrics.final_equity <= ZERO:
            reasons.append(f"final_equity={metrics.final_equity}<=0")
        if metrics.total_round_trips < min_rt:
            reasons.append(f"round_trips={metrics.total_round_trips}<{min_rt}")
        if metrics.max_drawdown_pct > self.max_drawdown_pct:
            reasons.append(
                f"max_dd={metrics.max_drawdown_pct:.2f}%>{self.max_drawdown_pct:.2f}%"
            )
        if self.min_return_pct is not None and metrics.total_return_pct < self.min_return_pct:
            reasons.append(
                f"return={metrics.total_return_pct:.2f}%<{self.min_return_pct:.2f}%"
            )
        if metrics.profit_factor is None:
            if not (metrics.total_round_trips > 0 and metrics.total_return_pct > ZERO):
                reasons.append("profit_factor=None(no_positive_edge)")
        elif metrics.profit_factor < self.min_profit_factor:
            reasons.append(
                f"pf={metrics.profit_factor:.3f}<{self.min_profit_factor:.3f}"
            )
        return (len(reasons) == 0), reasons

    def check_stress(
        self,
        metrics: BacktestMetrics,
        *,
        min_round_trips_override: Optional[int] = None,
    ) -> Tuple[bool, List[str]]:
        reasons = self._check_finite_core(metrics, prefix="stress_")
        if reasons:
            return False, reasons

        if self.require_zero_liquidations and metrics.liquidation_count > 0:
            reasons.append(f"stress_liquidation_count={metrics.liquidation_count}>0")
        if metrics.final_equity <= ZERO:
            reasons.append(f"stress_final_equity={metrics.final_equity}<=0")
        min_rt = (
            min_round_trips_override
            if min_round_trips_override is not None
            else max(1, self.min_round_trips // 2)
        )
        if metrics.total_round_trips < min_rt:
            reasons.append(f"stress_round_trips={metrics.total_round_trips}<{min_rt}")
        dd_cap = (
            self.max_stress_drawdown_pct
            if self.max_stress_drawdown_pct is not None
            else (self.max_drawdown_pct * Decimal("1.15"))
        )
        if metrics.max_drawdown_pct > dd_cap:
            reasons.append(
                f"stress_max_dd={metrics.max_drawdown_pct:.2f}%>{dd_cap:.2f}%"
            )
        if metrics.total_return_pct < self.min_stress_return_pct:
            reasons.append(
                f"stress_return={metrics.total_return_pct:.2f}%<{self.min_stress_return_pct:.2f}%"
            )
        if metrics.profit_factor is None:
            if not (metrics.total_round_trips > 0 and metrics.total_return_pct > ZERO):
                reasons.append("stress_profit_factor=None")
        elif metrics.profit_factor < self.min_stress_profit_factor:
            reasons.append(
                f"stress_pf={metrics.profit_factor:.3f}<{self.min_stress_profit_factor:.3f}"
            )
        return (len(reasons) == 0), reasons

    def to_dict(self) -> Dict[str, Any]:
        return {
            "require_zero_liquidations": self.require_zero_liquidations,
            "min_round_trips": self.min_round_trips,
            "max_drawdown_pct": str(self.max_drawdown_pct),
            "min_profit_factor": str(self.min_profit_factor),
            "min_return_pct": (
                str(self.min_return_pct) if self.min_return_pct is not None else None
            ),
            "require_stress_pass": self.require_stress_pass,
            "min_stress_return_pct": str(self.min_stress_return_pct),
            "min_stress_profit_factor": str(self.min_stress_profit_factor),
            "max_stress_drawdown_pct": (
                str(self.max_stress_drawdown_pct)
                if self.max_stress_drawdown_pct is not None
                else None
            ),
            "min_dsr": self.min_dsr,
            "max_pbo": self.max_pbo,
            "min_stat_samples": self.min_stat_samples,
        }


@dataclass(frozen=True)
class ObjectiveSpec:
    """平滑压缩型复合打分函数（抗高收益饱和、抗 NaN/Inf、对称负收益惩罚）。

    使用 ``tanh`` 平滑压缩 RoMaD（``total_return_pct / max(max_drawdown_pct, 1.0)``）
    与净收益，避免短窗年化 Calmar 爆炸及硬截断导致的权重失效；负收益一律钳位 ``<= 0``。
    """

    pf_cap: float = 4.0
    romad_scale: float = 10.0
    return_scale_pct: float = 200.0
    romad_weight: float = 0.50
    pf_weight: float = 0.35
    return_weight: float = 0.15

    def __post_init__(self) -> None:
        if self.pf_cap <= 1.0 or self.romad_scale <= 0 or self.return_scale_pct <= 0:
            raise ValueError("ObjectiveSpec 尺度参数必须为合法正数")
        if self.romad_weight < 0 or self.pf_weight < 0 or self.return_weight < 0:
            raise ValueError("ObjectiveSpec 权重不能为负")
        if (self.romad_weight + self.pf_weight + self.return_weight) <= 0:
            raise ValueError("ObjectiveSpec 权重和必须 > 0")

    def score(self, metrics: BacktestMetrics) -> float:
        if not (
            _is_finite_decimal(metrics.total_return_pct)
            and _is_finite_decimal(metrics.max_drawdown_pct)
            and _is_finite_decimal(metrics.final_equity)
        ):
            return -1.0

        ret_pct = float(metrics.total_return_pct)
        dd_pct = float(metrics.max_drawdown_pct)
        if not (math.isfinite(ret_pct) and math.isfinite(dd_pct)):
            return -1.0
        if metrics.final_equity <= ZERO or metrics.liquidation_count > 0:
            return -1.0

        # RoMaD = 净收益 / 最大回撤（不依赖易在短窗爆炸的年化指数）
        romad = ret_pct / max(dd_pct, 1.0)
        romad_term = math.tanh(romad / self.romad_scale)

        # Profit Factor：以 1.0 为中性点归一化到 [-1, 1]
        if metrics.profit_factor is not None:
            if not metrics.profit_factor.is_finite():
                return -1.0
            pf_raw = float(metrics.profit_factor)
            if not math.isfinite(pf_raw):
                return -1.0
        elif metrics.total_round_trips > 0 and ret_pct > 0:
            pf_raw = self.pf_cap
        else:
            pf_raw = 0.0

        pf_clamped = max(0.0, min(self.pf_cap, pf_raw))
        if pf_clamped >= 1.0:
            pf_term = (pf_clamped - 1.0) / (self.pf_cap - 1.0)
        else:
            pf_term = pf_clamped - 1.0  # [-1.0, 0.0)

        # 对称收益项：正收益按 tanh 平滑压缩，负收益按 [-100%, 0] 映射到 [-1, 0]
        if ret_pct >= 0.0:
            ret_term = math.tanh(ret_pct / self.return_scale_pct)
        else:
            ret_term = max(-1.0, ret_pct / 100.0)

        w_sum = self.romad_weight + self.pf_weight + self.return_weight
        total = (
            self.romad_weight * romad_term
            + self.pf_weight * pf_term
            + self.return_weight * ret_term
        ) / w_sum

        # 硬不变量：净收益 <= 0 时不允许得正分
        if ret_pct <= 0.0:
            total = min(0.0, total)

        return round(float(total), 6)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pf_cap": self.pf_cap,
            "romad_scale": self.romad_scale,
            "return_scale_pct": self.return_scale_pct,
            "romad_weight": self.romad_weight,
            "pf_weight": self.pf_weight,
            "return_weight": self.return_weight,
        }


@dataclass(frozen=True)
class ValidationConfig:
    """完整的参数稳健性验证配置。"""

    grid: ParamGrid
    split: SplitSpec = field(default_factory=SplitSpec)
    gate: GatePolicy = field(default_factory=GatePolicy)
    objective: ObjectiveSpec = field(default_factory=ObjectiveSpec)
    stress_fill_config: FillConfig = field(default_factory=lambda: DEFAULT_STRESS_FILL_CONFIG)
    top_k_plateau: int = 5
    plateau_std_penalty: float = 0.50
    max_neighbor_fail_ratio: float = 0.40
    mc_iterations: int = 1000
    mc_seed: int = 42
    max_workers: Optional[int] = None

    def __post_init__(self) -> None:
        if self.top_k_plateau <= 0:
            raise ValueError(f"top_k_plateau 必须 > 0: {self.top_k_plateau}")
        if self.plateau_std_penalty < 0:
            raise ValueError(f"plateau_std_penalty 不能为负: {self.plateau_std_penalty}")
        if not (0.0 <= self.max_neighbor_fail_ratio <= 1.0):
            raise ValueError(
                f"max_neighbor_fail_ratio 必须在 [0, 1]: {self.max_neighbor_fail_ratio}"
            )
        if self.mc_iterations < 0:
            raise ValueError(f"mc_iterations 不能为负: {self.mc_iterations}")
        if self.max_workers is not None and self.max_workers <= 0:
            raise ValueError(f"max_workers 必须 > 0: {self.max_workers}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grid": self.grid.to_dict(),
            "split": self.split.to_dict(),
            "gate": self.gate.to_dict(),
            "objective": self.objective.to_dict(),
            "top_k_plateau": self.top_k_plateau,
            "plateau_std_penalty": self.plateau_std_penalty,
            "max_neighbor_fail_ratio": self.max_neighbor_fail_ratio,
            "mc_iterations": self.mc_iterations,
            "mc_seed": self.mc_seed,
            "max_workers": self.max_workers,
        }
