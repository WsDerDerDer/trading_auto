# -*- coding: utf-8 -*-
"""回测数据指纹与跨版本对比护栏（纯 Python 标准库实现）。

提供确定性的代码哈希、行情数据内容哈希（``data_content_hash``）、成本口径哈希
（``cost_model_hash``）以及严格的跨版本可比性校验，防止因数据切片变更或费率/滑点
口径漂移导致的假提升（Fake Improvement）。
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "RunComparisonResult",
    "ValidationFingerprint",
    "build_validation_fingerprint",
    "compare_validation_runs",
    "compute_code_hash",
    "compute_cost_model_hash",
    "compute_data_content_hash",
]

_DELTA_EPS = 1e-6


def _normalize_number_str(val: Any) -> str:
    """将任意有限数值（Decimal / int / float / 数字字符串）规范化为无科学计数、无尾零的字符串。"""
    if isinstance(val, bool):
        raise TypeError(f"数值规范化不接受 bool 类型: {val!r}")
    if isinstance(val, Decimal):
        d = val
    elif isinstance(val, int):
        d = Decimal(val)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"数值必须为有限数: {val!r}")
        d = Decimal(str(val))
    elif isinstance(val, str):
        text = val.strip()
        if not text:
            raise ValueError("空字符串无法转换为数值")
        try:
            d = Decimal(text)
        except InvalidOperation as exc:
            raise ValueError(f"非法数值字符串: {val!r}") from exc
    else:
        try:
            d = Decimal(str(val))
        except InvalidOperation as exc:
            raise ValueError(f"无法转换为数值: {val!r}") from exc

    if not d.is_finite():
        raise ValueError(f"数值必须为有限数: {val!r}")
    if d == 0:
        return "0"
    rendered = format(d.normalize(), "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered


def _to_finite_float(val: Any) -> Optional[float]:
    """安全转为有限 float，非有限或无法转换时返回 None。"""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def _clean_delta(
    candidate_val: Optional[float],
    baseline_val: Optional[float],
    digits: int = 6,
) -> Optional[float]:
    if candidate_val is None or baseline_val is None:
        return None
    if not (math.isfinite(candidate_val) and math.isfinite(baseline_val)):
        return None
    return round(candidate_val - baseline_val, digits)


def _canonical_json_value(val: Any) -> Any:
    """将任意 Python 对象转为确定性、键有序的 JSON 兼容值。"""
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, Enum):
        return _canonical_json_value(val.value)
    if isinstance(val, (Decimal, int, float)):
        return _normalize_number_str(val)
    if isinstance(val, str):
        return val
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, Mapping):
        return {
            str(k): _canonical_json_value(v)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(val, (list, tuple)):
        return [_canonical_json_value(v) for v in val]
    if isinstance(val, (set, frozenset)):
        items = [_canonical_json_value(v) for v in val]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    if is_dataclass(val) and not isinstance(val, type):
        return {
            f.name: _canonical_json_value(getattr(val, f.name))
            for f in sorted(fields(val), key=lambda f: f.name)
        }
    to_dict_fn = getattr(val, "to_dict", None)
    if callable(to_dict_fn):
        return _canonical_json_value(to_dict_fn())
    return str(val)


def _extract_bar_tuple(bar: Any) -> Tuple[int, str, str, str, str, str, str, str]:
    """从 Bar 对象、dict 或 6 元组提取规范化 OHLCV 与可选 symbol/timeframe。"""
    if isinstance(bar, Mapping):
        ts_raw = bar.get("ts_ms", bar.get("ts", bar.get("timestamp")))
        o_raw = bar.get("open", bar.get("o"))
        h_raw = bar.get("high", bar.get("h"))
        l_raw = bar.get("low", bar.get("l"))
        c_raw = bar.get("close", bar.get("c"))
        v_raw = bar.get("volume", bar.get("v"))
        sym = str(bar.get("symbol") or "")
        tf = str(bar.get("timeframe") or "")
    elif isinstance(bar, (tuple, list)) and len(bar) >= 6:
        ts_raw, o_raw, h_raw, l_raw, c_raw, v_raw = bar[:6]
        sym = str(bar[6]) if len(bar) > 6 and bar[6] is not None else ""
        tf = str(bar[7]) if len(bar) > 7 and bar[7] is not None else ""
    else:
        ts_raw = getattr(bar, "ts_ms", getattr(bar, "ts", getattr(bar, "timestamp", None)))
        o_raw = getattr(bar, "open", None)
        h_raw = getattr(bar, "high", None)
        l_raw = getattr(bar, "low", None)
        c_raw = getattr(bar, "close", None)
        v_raw = getattr(bar, "volume", None)
        sym = str(getattr(bar, "symbol", "") or "")
        tf = str(getattr(bar, "timeframe", "") or "")

    if ts_raw is None or isinstance(ts_raw, bool):
        raise ValueError(f"Bar 缺少合法时间戳字段: {bar!r}")
    ts_ms = int(ts_raw)
    if any(x is None for x in (o_raw, h_raw, l_raw, c_raw, v_raw)):
        raise ValueError(f"Bar 缺少 OHLCV 必要字段: {bar!r}")

    return (
        ts_ms,
        _normalize_number_str(o_raw),
        _normalize_number_str(h_raw),
        _normalize_number_str(l_raw),
        _normalize_number_str(c_raw),
        _normalize_number_str(v_raw),
        sym,
        tf,
    )


def _extract_funding_tuple(ev: Any) -> Tuple[int, str, str, str]:
    """从 FundingEvent 对象、dict 或元组提取规范化资金费率记录。"""
    if isinstance(ev, Mapping):
        ts_raw = ev.get("ts_ms", ev.get("ts", ev.get("timestamp")))
        sym = str(ev.get("symbol") or "")
        rate_raw = ev.get("rate", ev.get("funding_rate"))
        interval_raw = ev.get("interval_hours", 8)
    elif isinstance(ev, (tuple, list)) and len(ev) >= 2:
        ts_raw = ev[0]
        if len(ev) == 2:
            sym = ""
            rate_raw = ev[1]
            interval_raw = 8
        elif len(ev) == 3:
            sym = str(ev[1] or "")
            rate_raw = ev[2]
            interval_raw = 8
        else:
            sym = str(ev[1] or "")
            rate_raw = ev[2]
            interval_raw = ev[3]
    else:
        ts_raw = getattr(ev, "ts_ms", getattr(ev, "ts", getattr(ev, "timestamp", None)))
        sym = str(getattr(ev, "symbol", "") or "")
        rate_raw = getattr(ev, "rate", getattr(ev, "funding_rate", None))
        interval_raw = getattr(ev, "interval_hours", 8)

    if ts_raw is None or isinstance(ts_raw, bool):
        raise ValueError(f"FundingEvent 缺少合法时间戳: {ev!r}")
    if rate_raw is None:
        raise ValueError(f"FundingEvent 缺少 rate 字段: {ev!r}")

    return (
        int(ts_raw),
        sym,
        _normalize_number_str(rate_raw),
        _normalize_number_str(interval_raw),
    )


def compute_code_hash(
    *,
    source_paths: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    source_code: Optional[str] = None,
    repo_root: Optional[Union[str, Path]] = None,
    git_commit: Optional[str] = None,
) -> str:
    """计算策略/代码内容哈希（优先策略源码/目录 SHA-256，其次 git HEAD，缺失时回退 ``"unknown"``）。"""
    if source_code is not None and source_code != "":
        normalized_src = source_code.replace("\r\n", "\n").replace("\r", "\n")
        return hashlib.sha256(normalized_src.encode("utf-8")).hexdigest()

    if source_paths is not None:
        if isinstance(source_paths, (str, Path)):
            raw_paths: Sequence[Union[str, Path]] = [source_paths]
        else:
            raw_paths = source_paths

        collected: List[Tuple[str, Path]] = []
        for item in raw_paths:
            p = Path(item)
            if not p.exists():
                continue
            if p.is_file():
                collected.append((p.name, p))
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if not child.is_file():
                        continue
                    if "__pycache__" in child.parts or child.suffix == ".pyc":
                        continue
                    rel = child.relative_to(p).as_posix()
                    collected.append((f"{p.name}/{rel}", child))

        if collected:
            collected.sort(key=lambda pair: (pair[0], str(pair[1])))
            hasher = hashlib.sha256()
            for rel_label, file_path in collected:
                hasher.update(rel_label.encode("utf-8"))
                hasher.update(b"\x00")
                with file_path.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(65536), b""):
                        hasher.update(chunk)
                hasher.update(b"\x00")
            return hasher.hexdigest()

    if git_commit is not None and str(git_commit).strip():
        return str(git_commit).strip()

    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root is not None else None,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        commit = out.decode("utf-8").strip()
        if commit:
            return commit
    except Exception:
        pass

    return "unknown"


def compute_data_content_hash(
    bars: Sequence[Any],
    *,
    funding_events: Optional[Sequence[Any]] = None,
    symbol: str = "",
    timeframe: str = "",
) -> str:
    """对 K 线序列与可选资金费率/标的/周期计算确定性 SHA-256 内容指纹。"""
    resolved_symbol = str(symbol or "").strip()
    resolved_timeframe = str(timeframe or "").strip()

    normalized_bars: List[List[Any]] = []
    for bar in bars:
        ts_ms, o_s, h_s, l_s, c_s, v_s, b_sym, b_tf = _extract_bar_tuple(bar)
        if not resolved_symbol and b_sym:
            resolved_symbol = b_sym.strip()
        if not resolved_timeframe and b_tf:
            resolved_timeframe = b_tf.strip()
        normalized_bars.append([ts_ms, o_s, h_s, l_s, c_s, v_s])

    normalized_funding: List[List[Any]] = []
    if funding_events is not None:
        for ev in funding_events:
            f_ts, f_sym, f_rate, f_iv = _extract_funding_tuple(ev)
            normalized_funding.append([f_ts, f_sym, f_rate, f_iv])

    payload = {
        "schema_version": "1.0",
        "symbol": resolved_symbol,
        "timeframe": resolved_timeframe,
        "bar_count": len(normalized_bars),
        "bars": normalized_bars,
        "funding": normalized_funding,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_cost_model_hash(
    cost_params: Optional[Mapping[str, Any]] = None,
    *,
    maker_fee: Any = None,
    taker_fee: Any = None,
    slippage_bp: Any = None,
    spread_bp: Any = None,
    funding_enabled: Optional[bool] = None,
    initial_equity: Any = None,
    leverage: Any = None,
    fill_config: Any = None,
    fee_schedule: Any = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> str:
    """对费率、滑点、资金费率开关、初始资金、杠杆与撮合配置计算确定性 SHA-256 指纹。"""
    merged: Dict[str, Any] = {}
    if cost_params is not None:
        for k, v in cost_params.items():
            merged[str(k)] = v

    if fee_schedule is not None:
        m_rate = getattr(fee_schedule, "maker_rate", None)
        t_rate = getattr(fee_schedule, "taker_rate", None)
        if m_rate is not None and "maker_fee" not in merged:
            merged["maker_fee"] = m_rate
        if t_rate is not None and "taker_fee" not in merged:
            merged["taker_fee"] = t_rate

    if fill_config is not None:
        merged["fill_config"] = _canonical_json_value(fill_config)

    explicit_fields = {
        "maker_fee": maker_fee,
        "taker_fee": taker_fee,
        "slippage_bp": slippage_bp,
        "spread_bp": spread_bp,
        "funding_enabled": funding_enabled,
        "initial_equity": initial_equity,
        "leverage": leverage,
    }
    for key, val in explicit_fields.items():
        if val is not None:
            merged[key] = val

    if extra is not None:
        for k, v in extra.items():
            merged[str(k)] = v

    canonical = _canonical_json_value(merged)
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ValidationFingerprint:
    """不可变回测验证指纹：锁定代码版本、行情数据内容与交易成本口径。"""

    code_hash: str
    data_content_hash: str
    cost_model_hash: str
    symbol: str = ""
    timeframe: str = ""
    bar_count: int = 0
    start_ts_ms: int = 0
    end_ts_ms: int = 0
    schema_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code_hash": self.code_hash,
            "data_content_hash": self.data_content_hash,
            "cost_model_hash": self.cost_model_hash,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_count": int(self.bar_count),
            "start_ts_ms": int(self.start_ts_ms),
            "end_ts_ms": int(self.end_ts_ms),
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ValidationFingerprint":
        if not isinstance(data, Mapping):
            raise TypeError(f"ValidationFingerprint.from_dict 需要 Mapping，当前: {type(data)!r}")
        return cls(
            code_hash=str(data.get("code_hash") or ""),
            data_content_hash=str(data.get("data_content_hash") or ""),
            cost_model_hash=str(data.get("cost_model_hash") or ""),
            symbol=str(data.get("symbol") or ""),
            timeframe=str(data.get("timeframe") or ""),
            bar_count=int(data.get("bar_count") or 0),
            start_ts_ms=int(data.get("start_ts_ms") or 0),
            end_ts_ms=int(data.get("end_ts_ms") or 0),
            schema_version=str(data.get("schema_version") or "1.0"),
        )


def build_validation_fingerprint(
    *,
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
    extra_cost_params: Optional[Mapping[str, Any]] = None,
    source_paths: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
    source_code: Optional[str] = None,
    repo_root: Optional[Union[str, Path]] = None,
    git_commit: Optional[str] = None,
    code_hash: Optional[str] = None,
    data_content_hash: Optional[str] = None,
    cost_model_hash: Optional[str] = None,
    symbol: str = "",
    timeframe: str = "",
    bar_count: Optional[int] = None,
    start_ts_ms: Optional[int] = None,
    end_ts_ms: Optional[int] = None,
    schema_version: str = "1.0",
) -> ValidationFingerprint:
    """构建完整的 ``ValidationFingerprint``，自动推导起止时间戳与各类 SHA-256 哈希。"""
    resolved_symbol = str(symbol or "").strip()
    resolved_timeframe = str(timeframe or "").strip()
    inferred_count = 0
    inferred_start = 0
    inferred_end = 0

    if bars is not None:
        inferred_count = len(bars)
        if inferred_count > 0:
            first_t = _extract_bar_tuple(bars[0])
            last_t = _extract_bar_tuple(bars[-1])
            inferred_start = first_t[0]
            inferred_end = last_t[0]
            if not resolved_symbol and first_t[6]:
                resolved_symbol = first_t[6].strip()
            if not resolved_timeframe and first_t[7]:
                resolved_timeframe = first_t[7].strip()

    resolved_code_hash = (
        str(code_hash)
        if code_hash
        else compute_code_hash(
            source_paths=source_paths,
            source_code=source_code,
            repo_root=repo_root,
            git_commit=git_commit,
        )
    )
    if data_content_hash:
        resolved_data_hash = str(data_content_hash)
    elif bars is not None:
        resolved_data_hash = compute_data_content_hash(
            bars,
            funding_events=funding_events,
            symbol=resolved_symbol,
            timeframe=resolved_timeframe,
        )
    else:
        resolved_data_hash = ""

    resolved_cost_hash = (
        str(cost_model_hash)
        if cost_model_hash
        else compute_cost_model_hash(
            cost_params,
            maker_fee=maker_fee,
            taker_fee=taker_fee,
            slippage_bp=slippage_bp,
            spread_bp=spread_bp,
            funding_enabled=funding_enabled,
            initial_equity=initial_equity,
            leverage=leverage,
            fill_config=fill_config,
            fee_schedule=fee_schedule,
            extra=extra_cost_params,
        )
    )

    return ValidationFingerprint(
        code_hash=resolved_code_hash,
        data_content_hash=resolved_data_hash,
        cost_model_hash=resolved_cost_hash,
        symbol=resolved_symbol,
        timeframe=resolved_timeframe,
        bar_count=inferred_count if bar_count is None else int(bar_count),
        start_ts_ms=inferred_start if start_ts_ms is None else int(start_ts_ms),
        end_ts_ms=inferred_end if end_ts_ms is None else int(end_ts_ms),
        schema_version=schema_version,
    )


def _extract_fingerprint_and_scope(
    run: Any,
) -> Tuple[Optional[ValidationFingerprint], str, str]:
    """从 ValidationReport 对象或 dict 中提取指纹、symbol 与 timeframe。"""
    if isinstance(run, Mapping):
        raw_fp = run.get("fingerprint")
        meta = run.get("meta") if isinstance(run.get("meta"), Mapping) else {}
        if raw_fp is None:
            raw_fp = meta.get("fingerprint")
        if isinstance(raw_fp, ValidationFingerprint):
            fp: Optional[ValidationFingerprint] = raw_fp
        elif isinstance(raw_fp, Mapping):
            fp = ValidationFingerprint.from_dict(raw_fp)
        else:
            fp = None
        sym = str(
            (fp.symbol if fp and fp.symbol else "")
            or meta.get("symbol")
            or run.get("symbol")
            or ""
        ).strip()
        tf = str(
            (fp.timeframe if fp and fp.timeframe else "")
            or meta.get("exec_timeframe")
            or meta.get("timeframe")
            or run.get("exec_timeframe")
            or run.get("timeframe")
            or ""
        ).strip()
        return fp, sym, tf

    raw_fp = getattr(run, "fingerprint", None)
    if isinstance(raw_fp, ValidationFingerprint):
        fp = raw_fp
    elif isinstance(raw_fp, Mapping):
        fp = ValidationFingerprint.from_dict(raw_fp)
    else:
        fp = None
    sym = str(
        (fp.symbol if fp and fp.symbol else "")
        or getattr(run, "symbol", "")
        or ""
    ).strip()
    tf = str(
        (fp.timeframe if fp and fp.timeframe else "")
        or getattr(run, "exec_timeframe", "")
        or getattr(run, "timeframe", "")
        or ""
    ).strip()
    return fp, sym, tf


def _extract_eval_metrics_from_mapping(ev: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    return {
        "sharpe_ratio": _to_finite_float(ev.get("sharpe_ratio")),
        "total_return_pct": _to_finite_float(ev.get("total_return_pct")),
        "max_drawdown_pct": _to_finite_float(ev.get("max_drawdown_pct")),
        "win_rate_pct": _to_finite_float(ev.get("win_rate_pct")),
        "profit_factor": _to_finite_float(ev.get("profit_factor")),
        "calmar_ratio": _to_finite_float(ev.get("calmar_ratio")),
    }


def _extract_eval_metrics_from_obj(ev: Any) -> Dict[str, Optional[float]]:
    return {
        "sharpe_ratio": _to_finite_float(getattr(ev, "sharpe_ratio", None)),
        "total_return_pct": _to_finite_float(getattr(ev, "total_return_pct", None)),
        "max_drawdown_pct": _to_finite_float(getattr(ev, "max_drawdown_pct", None)),
        "win_rate_pct": _to_finite_float(getattr(ev, "win_rate_pct", None)),
        "profit_factor": _to_finite_float(getattr(ev, "profit_factor", None)),
        "calmar_ratio": _to_finite_float(getattr(ev, "calmar_ratio", None)),
    }


def _extract_run_metrics(run: Any) -> Dict[str, Optional[float]]:
    """从 ValidationReport 对象或 dict 中统一提取核心绩效与稳健性指标。"""
    metrics: Dict[str, Optional[float]] = {
        "sharpe_ratio": None,
        "total_return_pct": None,
        "max_drawdown_pct": None,
        "win_rate_pct": None,
        "profit_factor": None,
        "calmar_ratio": None,
        "dsr_prob": None,
        "pbo": None,
    }

    if isinstance(run, Mapping):
        eval_src: Optional[Mapping[str, Any]] = None
        rec = run.get("recommended_candidate")
        if isinstance(rec, Mapping):
            std = rec.get("standard") or rec.get("standard_eval")
            eval_src = std if isinstance(std, Mapping) else rec
        if eval_src is None:
            stress_checks = run.get("stress_checks")
            if isinstance(stress_checks, Sequence) and stress_checks:
                first_sc = stress_checks[0]
                if isinstance(first_sc, Mapping):
                    std = first_sc.get("standard") or first_sc.get("standard_eval")
                    eval_src = std if isinstance(std, Mapping) else first_sc
        if eval_src is None:
            grid_evals = run.get("grid_evals")
            if isinstance(grid_evals, Sequence) and grid_evals:
                passed = [
                    e for e in grid_evals
                    if isinstance(e, Mapping) and e.get("passed_gate")
                ]
                pool = passed or [e for e in grid_evals if isinstance(e, Mapping)]
                if pool:
                    eval_src = max(
                        pool,
                        key=lambda e: _to_finite_float(e.get("raw_score")) or float("-inf"),
                    )
        if eval_src is None and isinstance(run.get("metrics"), Mapping):
            eval_src = run["metrics"]

        if eval_src is not None:
            metrics.update(_extract_eval_metrics_from_mapping(eval_src))

        dsr_obj = run.get("dsr")
        if isinstance(dsr_obj, Mapping):
            metrics["dsr_prob"] = _to_finite_float(dsr_obj.get("dsr_prob"))
        elif dsr_obj is not None:
            metrics["dsr_prob"] = _to_finite_float(getattr(dsr_obj, "dsr_prob", None))

        pbo_obj = run.get("cscv_pbo")
        if isinstance(pbo_obj, Mapping):
            metrics["pbo"] = _to_finite_float(pbo_obj.get("pbo"))
        elif pbo_obj is not None:
            metrics["pbo"] = _to_finite_float(getattr(pbo_obj, "pbo", None))
        return metrics

    # Object path (ValidationReport)
    eval_obj: Any = None
    rec_obj = getattr(run, "recommended_candidate", None)
    if rec_obj is not None:
        eval_obj = getattr(rec_obj, "standard_eval", rec_obj)
    if eval_obj is None:
        stress_checks = getattr(run, "stress_checks", None) or ()
        if stress_checks:
            eval_obj = getattr(stress_checks[0], "standard_eval", stress_checks[0])
    if eval_obj is None:
        grid_evals = getattr(run, "grid_evals", None) or ()
        if grid_evals:
            passed = [e for e in grid_evals if getattr(e, "passed_gate", False)]
            pool = passed or list(grid_evals)
            eval_obj = max(
                pool,
                key=lambda e: _to_finite_float(getattr(e, "raw_score", None)) or float("-inf"),
            )

    if eval_obj is not None:
        metrics.update(_extract_eval_metrics_from_obj(eval_obj))

    dsr_obj = getattr(run, "dsr", None)
    if dsr_obj is not None:
        metrics["dsr_prob"] = _to_finite_float(getattr(dsr_obj, "dsr_prob", None))

    pbo_obj = getattr(run, "cscv_pbo", None)
    if pbo_obj is not None:
        metrics["pbo"] = _to_finite_float(getattr(pbo_obj, "pbo", None))

    return metrics


def _decide_verdict(
    *,
    sharpe_delta: Optional[float],
    return_delta: Optional[float],
    max_drawdown_delta: Optional[float],
    dsr_delta: Optional[float],
    pbo_delta: Optional[float],
) -> str:
    """在口径完全一致前提下，根据核心风险收益与稳健性增量判定 improved / regressed / neutral。"""
    score = 0
    if sharpe_delta is not None:
        if sharpe_delta > _DELTA_EPS:
            score += 2
        elif sharpe_delta < -_DELTA_EPS:
            score -= 2

    if return_delta is not None:
        if return_delta > _DELTA_EPS:
            score += 2
        elif return_delta < -_DELTA_EPS:
            score -= 2

    if max_drawdown_delta is not None:
        # 回撤越低越好：delta < 0 代表改善
        if max_drawdown_delta < -_DELTA_EPS:
            score += 1
        elif max_drawdown_delta > _DELTA_EPS:
            score -= 1

    if dsr_delta is not None:
        if dsr_delta > _DELTA_EPS:
            score += 1
        elif dsr_delta < -_DELTA_EPS:
            score -= 1

    if pbo_delta is not None:
        # 过拟合概率越低越好：delta < 0 代表改善
        if pbo_delta < -_DELTA_EPS:
            score += 1
        elif pbo_delta > _DELTA_EPS:
            score -= 1

    if score > 0:
        return "improved"
    if score < 0:
        return "regressed"
    return "neutral"


def _fmt_opt(val: Optional[float], *, signed: bool = False, digits: int = 4, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    fmt = f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"
    return f"{fmt}{suffix}"


def _short_hash(val: Optional[str], length: int = 12) -> str:
    if not val:
        return "N/A"
    return val[:length]


@dataclass(frozen=True)
class RunComparisonResult:
    """跨版本回测对比护栏结果。"""

    comparable: bool
    verdict: str  # "improved" | "regressed" | "neutral" | "incomparable"
    mismatch_reasons: Tuple[str, ...]
    baseline_fingerprint: Optional[ValidationFingerprint]
    candidate_fingerprint: Optional[ValidationFingerprint]
    baseline_metrics: Dict[str, Optional[float]]
    candidate_metrics: Dict[str, Optional[float]]
    sharpe_delta: Optional[float]
    return_delta: Optional[float]
    max_drawdown_delta: Optional[float]
    win_rate_delta: Optional[float]
    dsr_delta: Optional[float]
    pbo_delta: Optional[float]
    profit_factor_delta: Optional[float] = None
    code_changed: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "comparable": self.comparable,
            "verdict": self.verdict,
            "mismatch_reasons": list(self.mismatch_reasons),
            "code_changed": self.code_changed,
            "baseline_fingerprint": (
                self.baseline_fingerprint.to_dict()
                if self.baseline_fingerprint is not None
                else None
            ),
            "candidate_fingerprint": (
                self.candidate_fingerprint.to_dict()
                if self.candidate_fingerprint is not None
                else None
            ),
            "baseline_metrics": dict(self.baseline_metrics),
            "candidate_metrics": dict(self.candidate_metrics),
            "deltas": {
                "sharpe_delta": self.sharpe_delta,
                "return_delta": self.return_delta,
                "max_drawdown_delta": self.max_drawdown_delta,
                "win_rate_delta": self.win_rate_delta,
                "dsr_delta": self.dsr_delta,
                "pbo_delta": self.pbo_delta,
                "profit_factor_delta": self.profit_factor_delta,
            },
        }

    def render_markdown(self) -> str:
        """渲染 Markdown 格式的跨版本回测对比审计报告。"""
        base_fp = self.baseline_fingerprint
        cand_fp = self.candidate_fingerprint
        lines: List[str] = [
            "## 回测跨版本对比审计报告",
            "",
            f"- **可比性校验**：{'`PASS (comparable)`' if self.comparable else '**`FAIL (incomparable)`**'}",
            f"- **对比结论**：**`{self.verdict}`**",
        ]
        if self.code_changed is not None:
            lines.append(
                f"- **代码变更**：`{'是' if self.code_changed else '否'}`"
            )

        if self.mismatch_reasons:
            lines.extend(["", "### 口径不一致告警（护栏已拦截）", ""])
            for reason in self.mismatch_reasons:
                lines.append(f"- {reason}")

        lines.extend(
            [
                "",
                "### 指纹核验",
                "",
                "| 维度 | Baseline | Candidate | 一致 |",
                "|---|---|---|---|",
                f"| `symbol` | `{base_fp.symbol if base_fp else 'N/A'}` | `{cand_fp.symbol if cand_fp else 'N/A'}` | {'是' if (base_fp and cand_fp and base_fp.symbol == cand_fp.symbol) else '否'} |",
                f"| `timeframe` | `{base_fp.timeframe if base_fp else 'N/A'}` | `{cand_fp.timeframe if cand_fp else 'N/A'}` | {'是' if (base_fp and cand_fp and base_fp.timeframe == cand_fp.timeframe) else '否'} |",
                f"| `code_hash` | `{_short_hash(base_fp.code_hash if base_fp else None)}` | `{_short_hash(cand_fp.code_hash if cand_fp else None)}` | {'是' if (base_fp and cand_fp and base_fp.code_hash == cand_fp.code_hash) else '否'} |",
                f"| `data_content_hash` | `{_short_hash(base_fp.data_content_hash if base_fp else None)}` | `{_short_hash(cand_fp.data_content_hash if cand_fp else None)}` | {'是' if (base_fp and cand_fp and base_fp.data_content_hash and base_fp.data_content_hash == cand_fp.data_content_hash) else '否'} |",
                f"| `cost_model_hash` | `{_short_hash(base_fp.cost_model_hash if base_fp else None)}` | `{_short_hash(cand_fp.cost_model_hash if cand_fp else None)}` | {'是' if (base_fp and cand_fp and base_fp.cost_model_hash and base_fp.cost_model_hash == cand_fp.cost_model_hash) else '否'} |",
                f"| `bar_count` | `{base_fp.bar_count if base_fp else 'N/A'}` | `{cand_fp.bar_count if cand_fp else 'N/A'}` | {'是' if (base_fp and cand_fp and base_fp.bar_count == cand_fp.bar_count) else '否'} |",
                "",
                "### 核心指标对比（Candidate - Baseline）",
                "",
                "| 指标 | Baseline | Candidate | Delta |",
                "|---|---:|---:|---:|",
                f"| Sharpe Ratio | {_fmt_opt(self.baseline_metrics.get('sharpe_ratio'))} | {_fmt_opt(self.candidate_metrics.get('sharpe_ratio'))} | {_fmt_opt(self.sharpe_delta, signed=True)} |",
                f"| Total Return (%) | {_fmt_opt(self.baseline_metrics.get('total_return_pct'), digits=2, suffix='%')} | {_fmt_opt(self.candidate_metrics.get('total_return_pct'), digits=2, suffix='%')} | {_fmt_opt(self.return_delta, signed=True, digits=2, suffix=' pp')} |",
                f"| Max Drawdown (%) | {_fmt_opt(self.baseline_metrics.get('max_drawdown_pct'), digits=2, suffix='%')} | {_fmt_opt(self.candidate_metrics.get('max_drawdown_pct'), digits=2, suffix='%')} | {_fmt_opt(self.max_drawdown_delta, signed=True, digits=2, suffix=' pp')} |",
                f"| Win Rate (%) | {_fmt_opt(self.baseline_metrics.get('win_rate_pct'), digits=2, suffix='%')} | {_fmt_opt(self.candidate_metrics.get('win_rate_pct'), digits=2, suffix='%')} | {_fmt_opt(self.win_rate_delta, signed=True, digits=2, suffix=' pp')} |",
                f"| Profit Factor | {_fmt_opt(self.baseline_metrics.get('profit_factor'), digits=3)} | {_fmt_opt(self.candidate_metrics.get('profit_factor'), digits=3)} | {_fmt_opt(self.profit_factor_delta, signed=True, digits=3)} |",
                f"| DSR Prob | {_fmt_opt(self.baseline_metrics.get('dsr_prob'))} | {_fmt_opt(self.candidate_metrics.get('dsr_prob'))} | {_fmt_opt(self.dsr_delta, signed=True)} |",
                f"| CSCV PBO | {_fmt_opt(self.baseline_metrics.get('pbo'))} | {_fmt_opt(self.candidate_metrics.get('pbo'))} | {_fmt_opt(self.pbo_delta, signed=True)} |",
            ]
        )
        return "\n".join(lines)


def compare_validation_runs(
    baseline: Any,
    candidate: Any,
    *,
    strict: bool = False,
) -> RunComparisonResult:
    """对比两次回测验证运行（支持 ``ValidationReport`` 或 ``report.to_dict()`` 字典）。

    严格校验 ``data_content_hash``、``cost_model_hash``、``symbol`` 与 ``timeframe``：
    任一维度不一致或缺失指纹时强制 ``comparable=False`` 且 ``verdict="incomparable"``，
    绝不允许在数据或费率漂移时产出 ``"improved"`` 假提升；当 ``strict=True`` 时直接抛出 ``ValueError``。
    """
    base_fp, base_sym, base_tf = _extract_fingerprint_and_scope(baseline)
    cand_fp, cand_sym, cand_tf = _extract_fingerprint_and_scope(candidate)

    mismatch_reasons: List[str] = []
    if base_fp is None:
        mismatch_reasons.append("baseline 缺失验证指纹 (fingerprint)")
    if cand_fp is None:
        mismatch_reasons.append("candidate 缺失验证指纹 (fingerprint)")

    if base_fp is not None and cand_fp is not None:
        if not base_fp.data_content_hash or not cand_fp.data_content_hash:
            mismatch_reasons.append("data_content_hash 缺失，无法确认行情数据一致")
        elif base_fp.data_content_hash != cand_fp.data_content_hash:
            mismatch_reasons.append(
                f"data_content_hash 不一致: baseline={_short_hash(base_fp.data_content_hash)} "
                f"vs candidate={_short_hash(cand_fp.data_content_hash)}"
            )

        if not base_fp.cost_model_hash or not cand_fp.cost_model_hash:
            mismatch_reasons.append("cost_model_hash 缺失，无法确认费率/滑点口径一致")
        elif base_fp.cost_model_hash != cand_fp.cost_model_hash:
            mismatch_reasons.append(
                f"cost_model_hash 不一致: baseline={_short_hash(base_fp.cost_model_hash)} "
                f"vs candidate={_short_hash(cand_fp.cost_model_hash)}"
            )

        if base_sym != cand_sym:
            mismatch_reasons.append(
                f"symbol 不一致: baseline={base_sym!r} vs candidate={cand_sym!r}"
            )
        if base_tf != cand_tf:
            mismatch_reasons.append(
                f"timeframe 不一致: baseline={base_tf!r} vs candidate={cand_tf!r}"
            )

    comparable = len(mismatch_reasons) == 0
    if not comparable and strict:
        raise ValueError("回测运行不可比: " + "; ".join(mismatch_reasons))

    base_metrics = _extract_run_metrics(baseline)
    cand_metrics = _extract_run_metrics(candidate)

    sharpe_delta = _clean_delta(cand_metrics["sharpe_ratio"], base_metrics["sharpe_ratio"])
    return_delta = _clean_delta(cand_metrics["total_return_pct"], base_metrics["total_return_pct"])
    max_drawdown_delta = _clean_delta(
        cand_metrics["max_drawdown_pct"], base_metrics["max_drawdown_pct"]
    )
    win_rate_delta = _clean_delta(cand_metrics["win_rate_pct"], base_metrics["win_rate_pct"])
    dsr_delta = _clean_delta(cand_metrics["dsr_prob"], base_metrics["dsr_prob"])
    pbo_delta = _clean_delta(cand_metrics["pbo"], base_metrics["pbo"])
    profit_factor_delta = _clean_delta(
        cand_metrics["profit_factor"], base_metrics["profit_factor"]
    )

    if not comparable:
        verdict = "incomparable"
    else:
        verdict = _decide_verdict(
            sharpe_delta=sharpe_delta,
            return_delta=return_delta,
            max_drawdown_delta=max_drawdown_delta,
            dsr_delta=dsr_delta,
            pbo_delta=pbo_delta,
        )

    code_changed: Optional[bool] = None
    if base_fp is not None and cand_fp is not None and base_fp.code_hash and cand_fp.code_hash:
        code_changed = base_fp.code_hash != cand_fp.code_hash

    return RunComparisonResult(
        comparable=comparable,
        verdict=verdict,
        mismatch_reasons=tuple(mismatch_reasons),
        baseline_fingerprint=base_fp,
        candidate_fingerprint=cand_fp,
        baseline_metrics=base_metrics,
        candidate_metrics=cand_metrics,
        sharpe_delta=sharpe_delta,
        return_delta=return_delta,
        max_drawdown_delta=max_drawdown_delta,
        win_rate_delta=win_rate_delta,
        dsr_delta=dsr_delta,
        pbo_delta=pbo_delta,
        profit_factor_delta=profit_factor_delta,
        code_changed=code_changed,
    )
