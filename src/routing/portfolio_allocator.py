# -*- coding: utf-8 -*-
"""Portfolio-level Risk Allocator for Single-Account BTC v4.1 + ETH v4.2 Joint Portfolio.

Implements the locked Phase J2/J3 & Stage P1-Review specification:
  - Strictly opt-in (``enabled: False`` by default); zero impact on standalone SOXL / BTC / ETH.
  - Strict data source (P0-2): consumes ONLY per-symbol strategy-sleeve daily equity returns
    ``r_{sym,t} = (realized_pnl_{sym,t} + delta_unrealized_pnl_{sym,t}) / sleeve_allocated_equity_{sym,t-1}``
    plus an optional historical sleeve-return seed file. NEVER silently falls back to spot OHLCV returns.
  - Strict causality: every evaluation at ``as_of_ts_ms`` uses ONLY completed daily returns
    with ``bar_date < utc_today(as_of_ts_ms)``.
  - Weekly (7d / Sunday UTC) constrained 90d inverse-volatility weights:
    ``w_btc in [0.30, 0.50]``, ``w_eth in [0.50, 0.70]``, ``w_btc + w_eth == 1.0``.
  - Daily (00:00 UTC) portfolio risk overlay (strictly ``<= 1.0`` de-risking only):
      * 20d realized portfolio vol targeting (``target_annual_vol=0.50``, clip ``[0.65, 1.00]``,
        quantized to ``0.05`` step)
      * 60d BTC/ETH sleeve daily-return correlation cap (``rho_60d > 0.55 -> 0.85x``)
      * ``overlay_mult = min(vol_mult, corr_mult) <= 1.0``
  - Cold-start safe fallback: ``w_btc = 0.50, w_eth = 0.50, overlay_mult = 1.00``.
  - Atomic JSON persistence (``tempfile -> flush + fsync -> os.replace``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)

__all__ = [
    "PortfolioRiskAllocatorConfig",
    "PortfolioAllocationSnapshot",
    "PortfolioRiskAllocator",
    "generate_seed_sleeve_returns_file",
]


def _is_valid_date_str(val: str) -> bool:
    try:
        date.fromisoformat(str(val).strip())
        return True
    except ValueError:
        return False


def _utc_date_from_ms(ts_ms: int) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _sample_std(values: Sequence[float]) -> Optional[float]:
    n = len(values)
    if n < 2:
        return None
    mean_v = sum(values) / n
    var_v = sum((x - mean_v) ** 2 for x in values) / (n - 1)
    return math.sqrt(max(0.0, var_v))


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = min(len(xs), len(ys))
    if n < 2:
        return None
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    cov = 0.0
    vx = 0.0
    vy = 0.0
    for i in range(n):
        dx = xs[i] - mx
        dy = ys[i] - my
        cov += dx * dy
        vx += dx * dx
        vy += dy * dy
    denom = math.sqrt(vx * vy)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


@dataclass(frozen=True)
class PortfolioRiskAllocatorConfig:
    """Locked configuration schema for :class:`PortfolioRiskAllocator`."""

    enabled: bool = False
    account_id: str = "default"
    btc_symbol: str = "BTC/USDT:USDT"
    eth_symbol: str = "ETH/USDT:USDT"

    # Weekly 90d constrained inverse-volatility weights
    rebalance_period_days: int = 7
    rebalance_weekday_utc: int = 6  # 6 = Sunday UTC
    inv_vol_window_days: int = 90
    inv_vol_min_periods_days: int = 10
    btc_weight_min: float = 0.30
    btc_weight_max: float = 0.50
    eth_weight_min: float = 0.50
    eth_weight_max: float = 0.70
    warmup_btc_weight: float = 0.50

    # Daily 20d portfolio realized-vol targeting (strictly <= 1.0)
    portfolio_vol_window_days: int = 20
    portfolio_vol_min_periods_days: int = 5
    portfolio_target_annual_vol: float = 0.50
    vol_mult_min: float = 0.65
    vol_mult_max: float = 1.00
    vol_mult_step: float = 0.05

    # Daily dual-window (15d/60d) BTC/ETH sleeve correlation de-risking (P1-08)
    corr_window_days: int = 60
    corr_min_periods_days: int = 20
    corr_short_window_days: int = 15
    corr_short_min_periods_days: int = 10
    corr_threshold: float = 0.55
    corr_high_mult: float = 0.85
    overlay_mult_floor: float = 0.50

    trading_days_per_year: int = 365
    refresh_utc_hhmm: str = "00:00"
    seed_sleeve_returns_path: Optional[str] = None
    state_path: Optional[str] = None
    forbid_spot_ohlcv_fallback: bool = True

    def __post_init__(self) -> None:
        if not str(self.btc_symbol or "").strip() or not str(self.eth_symbol or "").strip():
            raise ValueError("btc_symbol and eth_symbol must be non-empty")
        if self.btc_symbol == self.eth_symbol:
            raise ValueError("btc_symbol and eth_symbol must be distinct")
        if self.rebalance_period_days < 1:
            raise ValueError("rebalance_period_days must be >= 1")
        if not (0 <= self.rebalance_weekday_utc <= 6):
            raise ValueError("rebalance_weekday_utc must be in [0, 6]")
        if self.inv_vol_window_days < 2 or self.inv_vol_min_periods_days < 2:
            raise ValueError("inv_vol_window_days and inv_vol_min_periods_days must be >= 2")
        if not (
            math.isfinite(self.btc_weight_min)
            and math.isfinite(self.btc_weight_max)
            and 0.0 < self.btc_weight_min <= self.btc_weight_max <= 1.0
        ):
            raise ValueError("btc_weight_min/max invalid")
        if not (
            math.isfinite(self.eth_weight_min)
            and math.isfinite(self.eth_weight_max)
            and 0.0 < self.eth_weight_min <= self.eth_weight_max <= 1.0
        ):
            raise ValueError("eth_weight_min/max invalid")
        # AUD-SC-P2-05: 交叉权重可行域校验（确保存在满足 w_btc + w_eth == 1.0 的可行解）
        if self.btc_weight_min + self.eth_weight_min > 1.0 + 1e-9:
            raise ValueError(
                f"Infeasible weight bounds: btc_weight_min ({self.btc_weight_min}) + "
                f"eth_weight_min ({self.eth_weight_min}) = "
                f"{self.btc_weight_min + self.eth_weight_min:.6f} > 1.0"
            )
        if self.btc_weight_max + self.eth_weight_max < 1.0 - 1e-9:
            raise ValueError(
                f"Infeasible weight bounds: btc_weight_max ({self.btc_weight_max}) + "
                f"eth_weight_max ({self.eth_weight_max}) = "
                f"{self.btc_weight_max + self.eth_weight_max:.6f} < 1.0"
            )
        if not (math.isfinite(self.warmup_btc_weight) and 0.0 < self.warmup_btc_weight < 1.0):
            raise ValueError("warmup_btc_weight must be in (0, 1)")
        if self.portfolio_vol_window_days < 2 or self.portfolio_vol_min_periods_days < 2:
            raise ValueError("portfolio_vol_window_days/min_periods_days must be >= 2")
        if self.portfolio_target_annual_vol <= 0.0:
            raise ValueError("portfolio_target_annual_vol must be > 0")
        if not (0.0 < self.vol_mult_min <= self.vol_mult_max <= 1.0):
            raise ValueError("vol_mult_min/max must satisfy 0 < min <= max <= 1.0")
        if self.vol_mult_step <= 0.0 or self.vol_mult_step > 1.0:
            raise ValueError("vol_mult_step must be in (0, 1]")
        if self.corr_window_days < 2 or self.corr_min_periods_days < 2:
            raise ValueError("corr_window_days/min_periods_days must be >= 2")
        if self.corr_short_window_days < 2 or self.corr_short_min_periods_days < 2:
            raise ValueError("corr_short_window_days/corr_short_min_periods_days must be >= 2")
        if not (-1.0 <= self.corr_threshold <= 1.0):
            raise ValueError("corr_threshold must be in [-1, 1]")
        if not (0.0 < self.corr_high_mult <= 1.0):
            raise ValueError("corr_high_mult must be in (0, 1]")
        if not (0.0 < self.overlay_mult_floor <= 1.0):
            raise ValueError("overlay_mult_floor must be in (0, 1]")
        if self.trading_days_per_year < 1:
            raise ValueError("trading_days_per_year must be >= 1")

    @property
    def warmup_eth_weight(self) -> float:
        return round(1.0 - float(self.warmup_btc_weight), 10)

    @classmethod
    def from_dict(
        cls,
        raw: Optional[Mapping[str, Any]],
        *,
        account_id: str = "default",
    ) -> "PortfolioRiskAllocatorConfig":
        if not isinstance(raw, Mapping):
            return cls(enabled=False, account_id=account_id)

        def _parse_bool(v: Any, default: bool) -> bool:
            if v is None:
                return default
            if isinstance(v, bool):
                return v
            if isinstance(v, str):
                low = v.strip().lower()
                if low in {"true", "1", "yes", "on"}:
                    return True
                if low in {"false", "0", "no", "off", ""}:
                    return False
            return bool(v)

        # Support both flat keys and nested locked_params style keys
        vol_cfg = raw.get("vol_targeting") if isinstance(raw.get("vol_targeting"), Mapping) else {}
        corr_cfg = raw.get("corr_cap") if isinstance(raw.get("corr_cap"), Mapping) else {}
        inv_cfg = raw.get("inv_vol") if isinstance(raw.get("inv_vol"), Mapping) else {}

        def _pick(key: str, alt_map: Mapping[str, Any], alt_key: Optional[str], default: Any) -> Any:
            if key in raw and raw[key] is not None:
                return raw[key]
            if alt_key and alt_key in alt_map and alt_map[alt_key] is not None:
                return alt_map[alt_key]
            if key in alt_map and alt_map[key] is not None:
                return alt_map[key]
            return default

        raw_state = raw.get("state_path")
        state_path = (
            str(raw_state).replace("{account_id}", str(account_id)).strip()
            if raw_state not in (None, "")
            else None
        )
        raw_seed = raw.get("seed_sleeve_returns_path")
        seed_path = str(raw_seed).strip() if raw_seed not in (None, "") else None

        return cls(
            enabled=_parse_bool(raw.get("enabled"), False),
            account_id=str(raw.get("account_id") or account_id),
            btc_symbol=str(raw.get("btc_symbol") or "BTC/USDT:USDT"),
            eth_symbol=str(raw.get("eth_symbol") or "ETH/USDT:USDT"),
            rebalance_period_days=int(_pick("rebalance_period_days", inv_cfg, "rebalance_period_days", 7)),
            rebalance_weekday_utc=int(_pick("rebalance_weekday_utc", inv_cfg, "rebalance_weekday_utc", 6)),
            inv_vol_window_days=int(_pick("inv_vol_window_days", inv_cfg, "window_days", 90)),
            inv_vol_min_periods_days=int(_pick("inv_vol_min_periods_days", inv_cfg, "min_periods_days", 10)),
            btc_weight_min=float(_pick("btc_weight_min", inv_cfg, "btc_min", 0.30)),
            btc_weight_max=float(_pick("btc_weight_max", inv_cfg, "btc_max", 0.50)),
            eth_weight_min=float(_pick("eth_weight_min", inv_cfg, "eth_min", 0.50)),
            eth_weight_max=float(_pick("eth_weight_max", inv_cfg, "eth_max", 0.70)),
            warmup_btc_weight=float(_pick("warmup_btc_weight", inv_cfg, "warmup_btc_weight", 0.50)),
            portfolio_vol_window_days=int(_pick("portfolio_vol_window_days", vol_cfg, "window_days", 20)),
            portfolio_vol_min_periods_days=int(_pick("portfolio_vol_min_periods_days", vol_cfg, "min_periods_days", 5)),
            portfolio_target_annual_vol=float(_pick("portfolio_target_annual_vol", vol_cfg, "target_annual_vol", 0.50)),
            vol_mult_min=float(_pick("vol_mult_min", vol_cfg, "mult_min", 0.65)),
            vol_mult_max=float(_pick("vol_mult_max", vol_cfg, "mult_max", 1.00)),
            vol_mult_step=float(_pick("vol_mult_step", vol_cfg, "step", 0.05)),
            corr_window_days=int(_pick("corr_window_days", corr_cfg, "window_days", 60)),
            corr_min_periods_days=int(_pick("corr_min_periods_days", corr_cfg, "min_periods_days", 20)),
            corr_short_window_days=int(_pick("corr_short_window_days", corr_cfg, "short_window_days", 15)),
            corr_short_min_periods_days=int(
                _pick("corr_short_min_periods_days", corr_cfg, "short_min_periods_days", 10)
            ),
            corr_threshold=float(_pick("corr_threshold", corr_cfg, "threshold", 0.55)),
            corr_high_mult=float(_pick("corr_high_mult", corr_cfg, "high_corr_mult", 0.85)),
            overlay_mult_floor=float(_pick("overlay_mult_floor", vol_cfg, "overlay_mult_floor", 0.50)),
            trading_days_per_year=int(raw.get("trading_days_per_year", 365)),
            refresh_utc_hhmm=str(raw.get("refresh_utc_hhmm") or "00:00"),
            seed_sleeve_returns_path=seed_path,
            state_path=state_path,
            forbid_spot_ohlcv_fallback=_parse_bool(raw.get("forbid_spot_ohlcv_fallback"), True),
        )


@dataclass(frozen=True)
class PortfolioAllocationSnapshot:
    """Immutable point-in-time allocation & overlay snapshot."""

    as_of_ts_ms: int
    utc_date: str
    w_btc: float
    w_eth: float
    overlay_mult: float
    vol_mult: float
    corr_mult: float
    weights: Dict[str, float] = field(default_factory=dict)
    rv_20d: Optional[float] = None
    rho_60d: Optional[float] = None
    rho_15d: Optional[float] = None
    last_rebalance_date: Optional[str] = None
    is_cold_start: bool = False
    history_days: int = 0
    source: str = "cold_start_fallback"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "as_of_ts_ms": int(self.as_of_ts_ms),
            "utc_date": str(self.utc_date),
            "w_btc": round(float(self.w_btc), 8),
            "w_eth": round(float(self.w_eth), 8),
            "overlay_mult": round(float(self.overlay_mult), 8),
            "vol_mult": round(float(self.vol_mult), 8),
            "corr_mult": round(float(self.corr_mult), 8),
            "weights": {k: round(float(v), 8) for k, v in self.weights.items()},
            "rv_20d": round(float(self.rv_20d), 8) if self.rv_20d is not None else None,
            "rho_60d": round(float(self.rho_60d), 8) if self.rho_60d is not None else None,
            "rho_15d": round(float(self.rho_15d), 8) if self.rho_15d is not None else None,
            "last_rebalance_date": self.last_rebalance_date,
            "is_cold_start": bool(self.is_cold_start),
            "history_days": int(self.history_days),
            "source": str(self.source),
            "reason": str(self.reason),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PortfolioAllocationSnapshot":
        raw_w = raw.get("weights") if isinstance(raw.get("weights"), Mapping) else {}
        return cls(
            as_of_ts_ms=int(raw.get("as_of_ts_ms", 0)),
            utc_date=str(raw.get("utc_date", "")),
            w_btc=float(raw.get("w_btc", 0.50)),
            w_eth=float(raw.get("w_eth", 0.50)),
            overlay_mult=float(raw.get("overlay_mult", 1.0)),
            vol_mult=float(raw.get("vol_mult", 1.0)),
            corr_mult=float(raw.get("corr_mult", 1.0)),
            weights={str(k): float(v) for k, v in raw_w.items()},
            rv_20d=float(raw["rv_20d"]) if raw.get("rv_20d") is not None else None,
            rho_60d=float(raw["rho_60d"]) if raw.get("rho_60d") is not None else None,
            rho_15d=float(raw["rho_15d"]) if raw.get("rho_15d") is not None else None,
            last_rebalance_date=(
                str(raw["last_rebalance_date"])
                if raw.get("last_rebalance_date") is not None
                else None
            ),
            is_cold_start=bool(raw.get("is_cold_start", False)),
            history_days=int(raw.get("history_days", 0)),
            source=str(raw.get("source", "restored")),
            reason=str(raw.get("reason", "")),
        )


class PortfolioRiskAllocator:
    """Strictly causal portfolio-level weight & risk overlay allocator (BTC v4.1 + ETH v4.2).

    Data source policy (Stage P1-Review P0-2):
      - Consumes ONLY per-symbol strategy-sleeve daily equity returns
        (from live virtual ledger / intent PnL aggregation and/or optional seed file).
      - NEVER falls back to spot OHLCV returns.
      - When sleeve return history is insufficient, deterministically falls back to
        ``(w_btc=warmup_btc_weight, w_eth=1-warmup_btc_weight, overlay_mult=1.00)``.
    """

    def __init__(
        self,
        config: Optional[PortfolioRiskAllocatorConfig] = None,
        *,
        auto_load: bool = True,
        on_snapshot_recorded: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.config: PortfolioRiskAllocatorConfig = config or PortfolioRiskAllocatorConfig()
        self.state_path: Optional[Path] = (
            Path(self.config.state_path) if self.config.state_path else None
        )
        self._btc_daily_returns: Dict[str, float] = {}
        self._eth_daily_returns: Dict[str, float] = {}
        self._seed_loaded_count: int = 0
        self._live_recorded_count: int = 0

        self._current_w_btc: float = float(self.config.warmup_btc_weight)
        self._last_rebalance_date: Optional[str] = None
        self._last_refresh_date: Optional[str] = None
        self._last_sleeve_unrealized: Dict[str, float] = {}
        self._last_sleeve_equity: Dict[str, float] = {}
        # AUD-SC-P2-05: 记录最近一次 record_sleeve_daily_pnl 的日期及前一日基线，实现同日幂等覆盖
        self._last_pnl_date: Optional[str] = None
        self._last_pnl_prev_unrealized: Dict[str, float] = {}
        self._last_pnl_prev_equity: Dict[str, float] = {}
        self._snapshot: Optional[PortfolioAllocationSnapshot] = None
        self._on_snapshot_recorded: Optional[Callable[[Dict[str, Any]], None]] = (
            on_snapshot_recorded
        )

        if auto_load:
            if self.config.seed_sleeve_returns_path:
                self.load_seed_sleeve_returns(self.config.seed_sleeve_returns_path)
            if self.state_path is not None and self.state_path.exists():
                self.load()

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    @property
    def snapshot(self) -> Optional[PortfolioAllocationSnapshot]:
        return self._snapshot

    # -- Seed & Sleeve Return Ingestion (P0-2) ------------------------------ #

    def load_seed_sleeve_returns(self, path: Union[str, Path]) -> int:
        """Load historical strategy-sleeve daily returns from a JSON or CSV seed file.

        Supported JSON layouts:
          1. List of records: ``[{"date": "2025-01-01", "btc_ret": 0.01, "eth_ret": -0.02}, ...]``
          2. Dict of maps: ``{"btc_daily_returns": {"2025-01-01": 0.01}, "eth_daily_returns": {...}}``
          3. Dict with ``records`` list.
        """
        p = Path(path)
        if not p.is_file():
            logger.warning(
                "PortfolioRiskAllocator seed_sleeve_returns_path 不存在 (%s)，将使用冷启动固定权重兜底",
                p,
            )
            return 0
        loaded = 0
        try:
            if p.suffix.lower() == ".csv":
                import csv

                with p.open("r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        d_str = str(row.get("date") or row.get("utc_date") or "").strip()
                        if not _is_valid_date_str(d_str):
                            continue
                        rb = row.get("btc_ret") if row.get("btc_ret") not in (None, "") else row.get("btc_daily_ret")
                        re = row.get("eth_ret") if row.get("eth_ret") not in (None, "") else row.get("eth_daily_ret")
                        if rb is None or re is None:
                            continue
                        fb, fe = float(rb), float(re)
                        if math.isfinite(fb) and math.isfinite(fe):
                            self._btc_daily_returns.setdefault(d_str, fb)
                            self._eth_daily_returns.setdefault(d_str, fe)
                            loaded += 1
            else:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        if not isinstance(item, Mapping):
                            continue
                        d_str = str(item.get("date") or item.get("utc_date") or "").strip()
                        if not _is_valid_date_str(d_str):
                            continue
                        rb = item.get("btc_ret") if item.get("btc_ret") is not None else item.get("btc_daily_ret")
                        re = item.get("eth_ret") if item.get("eth_ret") is not None else item.get("eth_daily_ret")
                        if rb is None or re is None:
                            continue
                        fb, fe = float(rb), float(re)
                        if math.isfinite(fb) and math.isfinite(fe):
                            self._btc_daily_returns.setdefault(d_str, fb)
                            self._eth_daily_returns.setdefault(d_str, fe)
                            loaded += 1
                elif isinstance(raw, Mapping):
                    if isinstance(raw.get("records"), list):
                        for item in raw["records"]:
                            if not isinstance(item, Mapping):
                                continue
                            d_str = str(item.get("date") or item.get("utc_date") or "").strip()
                            if not _is_valid_date_str(d_str):
                                continue
                            rb = item.get("btc_ret") if item.get("btc_ret") is not None else item.get("btc_daily_ret")
                            re = item.get("eth_ret") if item.get("eth_ret") is not None else item.get("eth_daily_ret")
                            if rb is None or re is None:
                                continue
                            fb, fe = float(rb), float(re)
                            if math.isfinite(fb) and math.isfinite(fe):
                                self._btc_daily_returns.setdefault(d_str, fb)
                                self._eth_daily_returns.setdefault(d_str, fe)
                                loaded += 1
                    else:
                        btc_map = raw.get("btc_daily_returns") or raw.get(self.config.btc_symbol) or {}
                        eth_map = raw.get("eth_daily_returns") or raw.get(self.config.eth_symbol) or {}
                        if isinstance(btc_map, Mapping) and isinstance(eth_map, Mapping):
                            for d_str in sorted(set(btc_map.keys()) & set(eth_map.keys())):
                                if not _is_valid_date_str(str(d_str)):
                                    continue
                                fb = float(btc_map[d_str])
                                fe = float(eth_map[d_str])
                                if math.isfinite(fb) and math.isfinite(fe):
                                    self._btc_daily_returns.setdefault(str(d_str), fb)
                                    self._eth_daily_returns.setdefault(str(d_str), fe)
                                    loaded += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("加载 PortfolioRiskAllocator 种子文件失败 (%s): %s", p, exc)
            return 0
        self._seed_loaded_count += loaded
        return loaded

    def validate_seed_file(self, *, strict: bool = False) -> bool:
        """Validate cold-start ``seed_sleeve_returns_path`` before startup (P1-08).

        Logs a clear ``WARNING`` when the seed file is missing or contains no valid
        return rows. When ``strict=True``, raises ``FileNotFoundError`` / ``ValueError``.
        """
        raw_path = self.config.seed_sleeve_returns_path
        if not raw_path:
            msg = (
                "PortfolioRiskAllocator seed_sleeve_returns_path 未配置，"
                "将使用冷启动固定权重兜底直至积累足够实盘日收益"
            )
            logger.warning(msg)
            if strict:
                raise ValueError(msg)
            return False
        p = Path(raw_path)
        if not p.is_file():
            msg = (
                f"PortfolioRiskAllocator seed_sleeve_returns_path 不存在 ({p})，"
                "将使用冷启动固定权重兜底；可通过 generate_seed_sleeve_returns_file 生成种子文件"
            )
            logger.warning(msg)
            if strict:
                raise FileNotFoundError(msg)
            return False
        probe = PortfolioRiskAllocator(
            PortfolioRiskAllocatorConfig(
                enabled=self.config.enabled,
                account_id=self.config.account_id,
                btc_symbol=self.config.btc_symbol,
                eth_symbol=self.config.eth_symbol,
                seed_sleeve_returns_path=None,
                state_path=None,
            ),
            auto_load=False,
        )
        n_loaded = probe.load_seed_sleeve_returns(p)
        if n_loaded <= 0:
            msg = f"PortfolioRiskAllocator 种子文件无有效收益记录 ({p})"
            logger.warning(msg)
            if strict:
                raise ValueError(msg)
            return False
        return True

    def record_daily_sleeve_returns(
        self,
        utc_date: str,
        *,
        btc_return: float,
        eth_return: float,
        persist: bool = True,
    ) -> None:
        """Record completed UTC daily strategy-sleeve equity returns for BTC and ETH."""
        d_str = str(utc_date).strip()
        if not _is_valid_date_str(d_str):
            raise ValueError(f"Invalid utc_date: {utc_date!r}")
        rb = float(btc_return)
        re = float(eth_return)
        if not (math.isfinite(rb) and math.isfinite(re)):
            raise ValueError(f"Non-finite sleeve returns: btc={btc_return!r}, eth={eth_return!r}")
        is_new_day = d_str not in self._btc_daily_returns or d_str not in self._eth_daily_returns
        self._btc_daily_returns[d_str] = rb
        self._eth_daily_returns[d_str] = re
        if is_new_day:
            self._live_recorded_count += 1
        if persist and self.state_path is not None:
            self.save()

    def record_sleeve_daily_pnl(
        self,
        utc_date: str,
        *,
        realized_pnl_by_symbol: Mapping[str, float],
        unrealized_pnl_by_symbol: Mapping[str, float],
        prev_sleeve_equity_by_symbol: Optional[Mapping[str, float]] = None,
        total_equity: Optional[float] = None,
        persist: bool = True,
    ) -> Tuple[float, float]:
        """Compute & record P0-2 sleeve daily returns from per-symbol realized & unrealized PnL.

        Formula (Stage P1-Review P0-2):
          ``r_{sym,t} = (realized_pnl_{sym,t} + (unrealized_pnl_{sym,t} - unrealized_pnl_{sym,t-1})) / sleeve_allocated_equity_{sym,t-1}``
        """
        d_str = str(utc_date).strip()
        if not _is_valid_date_str(d_str):
            raise ValueError(f"Invalid utc_date: {utc_date!r}")

        cfg = self.config
        btc_sym = cfg.btc_symbol
        eth_sym = cfg.eth_symbol

        # AUD-SC-P2-05: 同一 utc_date 重复调用时复用前一日基线进行幂等覆盖，
        # 避免第二次调用把当日 unrealized 当成前一日基线导致 delta_unreal 被清零或重复累加。
        same_day_overwrite = self._last_pnl_date == d_str
        if same_day_overwrite:
            base_unreal_map = self._last_pnl_prev_unrealized
            base_equity_map = self._last_pnl_prev_equity
        else:
            base_unreal_map = dict(self._last_sleeve_unrealized)
            base_equity_map = dict(self._last_sleeve_equity)
            if self._last_pnl_date is None or d_str > self._last_pnl_date:
                self._last_pnl_prev_unrealized = base_unreal_map
                self._last_pnl_prev_equity = base_equity_map
                self._last_pnl_date = d_str

        def _calc_sym_ret(sym: str, fallback_w: float) -> float:
            realized = float(realized_pnl_by_symbol.get(sym, 0.0) or 0.0)
            unreal = float(unrealized_pnl_by_symbol.get(sym, 0.0) or 0.0)
            prev_unreal = float(base_unreal_map.get(sym, 0.0))
            delta_unreal = unreal - prev_unreal

            prev_eq: Optional[float] = None
            if prev_sleeve_equity_by_symbol is not None and sym in prev_sleeve_equity_by_symbol:
                cand = float(prev_sleeve_equity_by_symbol[sym])
                if math.isfinite(cand) and cand > 1e-9:
                    prev_eq = cand
            if prev_eq is None and sym in base_equity_map:
                cand = float(base_equity_map[sym])
                if math.isfinite(cand) and cand > 1e-9:
                    prev_eq = cand
            if prev_eq is None and total_equity is not None and float(total_equity) > 1e-9:
                prev_eq = float(total_equity) * fallback_w

            if self._last_pnl_date == d_str:
                self._last_sleeve_unrealized[sym] = unreal
                if total_equity is not None and float(total_equity) > 1e-9:
                    w_cur, _ov_cur = self.get_allocation(sym)
                    # P1-08: Fix nominal sleeve equity denominator to total_equity * w_cur
                    # (exclude overlay_mult to eliminate de-risking denominator positive feedback).
                    self._last_sleeve_equity[sym] = max(1e-9, float(total_equity) * w_cur)

            if prev_eq is None or prev_eq <= 1e-9:
                return 0.0
            ret = (realized + delta_unreal) / prev_eq
            return ret if math.isfinite(ret) else 0.0

        w_btc_fb = self._current_w_btc
        w_eth_fb = 1.0 - w_btc_fb
        r_btc = _calc_sym_ret(btc_sym, w_btc_fb)
        r_eth = _calc_sym_ret(eth_sym, w_eth_fb)
        self.record_daily_sleeve_returns(
            utc_date,
            btc_return=r_btc,
            eth_return=r_eth,
            persist=persist,
        )
        return r_btc, r_eth

    # -- Strictly Causal Evaluation ----------------------------------------- #

    def _is_rebalance_due(self, utc_today: str, *, force_rebalance: bool = False) -> bool:
        if force_rebalance or self._last_rebalance_date is None:
            return True
        cur_d = date.fromisoformat(utc_today)
        last_d = date.fromisoformat(self._last_rebalance_date)
        if cur_d <= last_d:
            return False
        if (cur_d - last_d).days >= self.config.rebalance_period_days:
            return True
        if cur_d.weekday() == self.config.rebalance_weekday_utc:
            return True
        return False

    def _quantize_vol_mult(self, raw_mult: float) -> float:
        cfg = self.config
        clipped = min(cfg.vol_mult_max, max(cfg.vol_mult_min, raw_mult))
        step = cfg.vol_mult_step
        q = round(clipped / step) * step
        q = min(cfg.vol_mult_max, max(cfg.vol_mult_min, q))
        return round(q, 10)

    def evaluate(
        self,
        as_of_ts_ms: int,
        *,
        force_rebalance: bool = False,
    ) -> PortfolioAllocationSnapshot:
        """Compute strictly causal portfolio weights and overlay multiplier at ``as_of_ts_ms``.

        Strictly filters ``bar_date < utc_today(as_of_ts_ms)`` so intraday / same-day
        incomplete returns NEVER leak into allocation decisions.
        """
        cfg = self.config
        utc_today = _utc_date_from_ms(as_of_ts_ms)

        # Strictly causal filter: completed UTC days strictly before utc_today
        common_dates = sorted(
            d
            for d in (set(self._btc_daily_returns.keys()) & set(self._eth_daily_returns.keys()))
            if d < utc_today
        )
        hist_n = len(common_dates)

        # 1. Weekly 90d constrained inverse-volatility weights
        is_cold_start = False
        reasons: List[str] = []
        if hist_n < cfg.inv_vol_min_periods_days:
            is_cold_start = True
            w_btc = float(cfg.warmup_btc_weight)
            w_eth = round(1.0 - w_btc, 10)
            self._current_w_btc = w_btc
            reasons.append(f"invvol_warmup({hist_n}<{cfg.inv_vol_min_periods_days})")
        elif self._is_rebalance_due(utc_today, force_rebalance=force_rebalance):
            win_dates = common_dates[-cfg.inv_vol_window_days :]
            rb_win = [self._btc_daily_returns[d] for d in win_dates]
            re_win = [self._eth_daily_returns[d] for d in win_dates]
            std_b = _sample_std(rb_win)
            std_e = _sample_std(re_win)
            if std_b is not None and std_e is not None and math.isfinite(std_b) and math.isfinite(std_e):
                inv_b = 1.0 / max(std_b, 1e-6)
                inv_e = 1.0 / max(std_e, 1e-6)
                raw_wb = inv_b / (inv_b + inv_e)
                w_btc = min(cfg.btc_weight_max, max(cfg.btc_weight_min, raw_wb))
                w_eth = round(1.0 - w_btc, 10)
                w_eth = min(cfg.eth_weight_max, max(cfg.eth_weight_min, w_eth))
                w_btc = round(1.0 - w_eth, 10)
                self._current_w_btc = w_btc
                self._last_rebalance_date = utc_today
                reasons.append(f"invvol_rebal(w_btc={w_btc:.4f},n={len(win_dates)})")
            else:
                w_btc = float(self._current_w_btc)
                w_eth = round(1.0 - w_btc, 10)
                reasons.append("invvol_hold_invalid_std")
        else:
            w_btc = float(self._current_w_btc)
            w_eth = round(1.0 - w_btc, 10)
            reasons.append(f"invvol_hold(last={self._last_rebalance_date})")

        # 2. Daily 20d portfolio realized-vol targeting (strictly <= 1.0)
        rv_20d: Optional[float] = None
        vol_mult = 1.0
        if hist_n >= cfg.portfolio_vol_min_periods_days:
            vol_dates = common_dates[-cfg.portfolio_vol_window_days :]
            rp_win = [
                w_btc * self._btc_daily_returns[d] + w_eth * self._eth_daily_returns[d]
                for d in vol_dates
            ]
            std_p = _sample_std(rp_win)
            if std_p is not None and math.isfinite(std_p):
                rv_20d = std_p * math.sqrt(float(cfg.trading_days_per_year))
                if rv_20d > 1e-9:
                    vol_mult = self._quantize_vol_mult(cfg.portfolio_target_annual_vol / rv_20d)
                else:
                    vol_mult = cfg.vol_mult_max
                reasons.append(f"rv20={rv_20d:.3f}->m_vol={vol_mult:.2f}")
            else:
                reasons.append("rv20=warmup")
        else:
            reasons.append(f"rv20_warmup({hist_n}<{cfg.portfolio_vol_min_periods_days})")

        # 3. Daily dual-window (15d / 60d) BTC/ETH sleeve correlation de-risking (P1-08)
        rho_60d: Optional[float] = None
        rho_15d: Optional[float] = None
        corr_mult = 1.0
        if hist_n >= cfg.corr_short_min_periods_days:
            short_dates = common_dates[-cfg.corr_short_window_days :]
            rb_s = [self._btc_daily_returns[d] for d in short_dates]
            re_s = [self._eth_daily_returns[d] for d in short_dates]
            rho_s = _pearson_corr(rb_s, re_s)
            if rho_s is not None and math.isfinite(rho_s):
                rho_15d = rho_s

        if hist_n >= cfg.corr_min_periods_days:
            corr_dates = common_dates[-cfg.corr_window_days :]
            rb_c = [self._btc_daily_returns[d] for d in corr_dates]
            re_c = [self._eth_daily_returns[d] for d in corr_dates]
            rho = _pearson_corr(rb_c, re_c)
            if rho is not None and math.isfinite(rho):
                rho_60d = rho

        rho_candidates = [r for r in (rho_15d, rho_60d) if r is not None]
        if rho_candidates:
            eff_rho = max(rho_candidates)
            corr_mult = cfg.corr_high_mult if eff_rho > cfg.corr_threshold else 1.0
            r15_s = f"{rho_15d:.3f}" if rho_15d is not None else "na"
            r60_s = f"{rho_60d:.3f}" if rho_60d is not None else "na"
            reasons.append(f"rho15={r15_s},rho60={r60_s}->m_corr={corr_mult:.2f}")
        else:
            reasons.append(f"rho_warmup({hist_n}<{min(cfg.corr_short_min_periods_days, cfg.corr_min_periods_days)})")

        # P1-08: Floored product overlay_mult = max(overlay_mult_floor, vol_mult * corr_mult)
        overlay_mult = round(
            min(1.0, max(cfg.overlay_mult_floor, vol_mult * corr_mult)),
            10,
        )

        if is_cold_start:
            source = "cold_start_fallback"
        elif self._seed_loaded_count > 0 and self._live_recorded_count > 0:
            source = "seed_plus_live"
        elif self._seed_loaded_count > 0:
            source = "seed_sleeve_returns"
        else:
            source = "live_sleeve_returns"

        snap = PortfolioAllocationSnapshot(
            as_of_ts_ms=int(as_of_ts_ms),
            utc_date=utc_today,
            w_btc=w_btc,
            w_eth=w_eth,
            overlay_mult=overlay_mult,
            vol_mult=vol_mult,
            corr_mult=corr_mult,
            weights={
                cfg.btc_symbol: w_btc,
                cfg.eth_symbol: w_eth,
            },
            rv_20d=rv_20d,
            rho_60d=rho_60d,
            rho_15d=rho_15d,
            last_rebalance_date=self._last_rebalance_date,
            is_cold_start=is_cold_start,
            history_days=hist_n,
            source=source,
            reason=";".join(reasons),
        )
        self._snapshot = snap
        self._last_refresh_date = utc_today
        return snap

    def _emit_history_callback(self, snap: PortfolioAllocationSnapshot) -> None:
        if self._on_snapshot_recorded is None:
            return
        try:
            payload: Dict[str, Any] = {
                "ts_ms": int(snap.as_of_ts_ms),
                "utc_date": str(snap.utc_date),
                "account_id": str(self.config.account_id),
                "symbol": "PORTFOLIO",
                "source": "portfolio_allocator",
                "portfolio_weights": dict(snap.weights),
                "leverage_mult": float(snap.overlay_mult),
                "rv20_ann_pct": (
                    round(float(snap.rv_20d) * 100.0, 4)
                    if snap.rv_20d is not None
                    else None
                ),
                "reason": str(snap.reason),
            }
            self._on_snapshot_recorded(payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "PortfolioRiskAllocator on_snapshot_recorded callback failed: %s",
                exc,
            )

    def refresh_if_due(
        self,
        as_of_ts_ms: int,
        *,
        force: bool = False,
        persist: bool = True,
    ) -> PortfolioAllocationSnapshot:
        """Refresh allocation snapshot once per UTC day (or when forced) and persist atomically."""
        utc_today = _utc_date_from_ms(as_of_ts_ms)
        if not force and self._snapshot is not None and self._last_refresh_date == utc_today:
            return self._snapshot
        snap = self.evaluate(as_of_ts_ms, force_rebalance=force)
        if persist and self.state_path is not None:
            self.save()
        self._emit_history_callback(snap)
        return snap

    def get_allocation(self, symbol: str) -> Tuple[float, float]:
        """Return ``(symbol_weight, overlay_mult)`` for ``symbol``.

        Raises ``KeyError`` if ``symbol`` is not managed by this allocator so callers
        can cleanly isolate non-managed symbols via fallback to static ``capital_weight``.
        """
        cfg = self.config
        sym = str(symbol or "").strip()
        if sym not in (cfg.btc_symbol, cfg.eth_symbol):
            raise KeyError(f"Symbol {sym!r} is not managed by PortfolioRiskAllocator")

        if self._snapshot is None:
            w = float(cfg.warmup_btc_weight) if sym == cfg.btc_symbol else float(cfg.warmup_eth_weight)
            return w, 1.0

        w = float(self._snapshot.weights[sym])
        ov = float(self._snapshot.overlay_mult)
        if not (math.isfinite(w) and 0.0 < w <= 1.0):
            raise ValueError(f"Invalid portfolio weight for {sym}: {w!r}")
        if not (math.isfinite(ov) and 0.0 < ov <= 1.0):
            raise ValueError(f"Invalid portfolio overlay_mult: {ov!r}")
        return w, ov

    # -- Atomic JSON Persistence -------------------------------------------- #

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "account_id": self.config.account_id,
            "btc_symbol": self.config.btc_symbol,
            "eth_symbol": self.config.eth_symbol,
            "current_w_btc": float(self._current_w_btc),
            "last_rebalance_date": self._last_rebalance_date,
            "last_refresh_date": self._last_refresh_date,
            "seed_loaded_count": int(self._seed_loaded_count),
            "live_recorded_count": int(self._live_recorded_count),
            "last_sleeve_unrealized": {k: float(v) for k, v in self._last_sleeve_unrealized.items()},
            "last_sleeve_equity": {k: float(v) for k, v in self._last_sleeve_equity.items()},
            "last_pnl_date": self._last_pnl_date,
            "last_pnl_prev_unrealized": {k: float(v) for k, v in self._last_pnl_prev_unrealized.items()},
            "last_pnl_prev_equity": {k: float(v) for k, v in self._last_pnl_prev_equity.items()},
            "btc_daily_returns": {k: float(v) for k, v in sorted(self._btc_daily_returns.items())},
            "eth_daily_returns": {k: float(v) for k, v in sorted(self._eth_daily_returns.items())},
            "snapshot": self._snapshot.to_dict() if self._snapshot is not None else None,
        }

    def save(self) -> Optional[Path]:
        """Atomically persist allocator state via tempfile + flush + fsync + os.replace."""
        if self.state_path is None:
            return None
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_state_dict(), ensure_ascii=False, indent=2, sort_keys=True)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.state_path.parent),
                prefix=f".{self.state_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(str(tmp_path), str(self.state_path))
            return self.state_path
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def load(self) -> bool:
        """Restore allocator state deterministically from ``self.state_path``."""
        if self.state_path is None or not self.state_path.is_file():
            return False
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return False

        raw_btc = raw.get("btc_daily_returns")
        if isinstance(raw_btc, Mapping):
            for k, v in raw_btc.items():
                if _is_valid_date_str(str(k)):
                    fv = float(v)
                    if math.isfinite(fv):
                        self._btc_daily_returns[str(k)] = fv

        raw_eth = raw.get("eth_daily_returns")
        if isinstance(raw_eth, Mapping):
            for k, v in raw_eth.items():
                if _is_valid_date_str(str(k)):
                    fv = float(v)
                    if math.isfinite(fv):
                        self._eth_daily_returns[str(k)] = fv

        if raw.get("current_w_btc") is not None:
            wb = float(raw["current_w_btc"])
            if math.isfinite(wb) and 0.0 < wb < 1.0:
                self._current_w_btc = wb

        self._last_rebalance_date = (
            str(raw["last_rebalance_date"])
            if raw.get("last_rebalance_date") is not None
            else None
        )
        self._last_refresh_date = (
            str(raw["last_refresh_date"])
            if raw.get("last_refresh_date") is not None
            else None
        )
        self._live_recorded_count = int(raw.get("live_recorded_count", self._live_recorded_count))

        raw_unr = raw.get("last_sleeve_unrealized")
        if isinstance(raw_unr, Mapping):
            self._last_sleeve_unrealized = {str(k): float(v) for k, v in raw_unr.items() if math.isfinite(float(v))}
        raw_eq = raw.get("last_sleeve_equity")
        if isinstance(raw_eq, Mapping):
            self._last_sleeve_equity = {str(k): float(v) for k, v in raw_eq.items() if math.isfinite(float(v))}
        self._last_pnl_date = (
            str(raw["last_pnl_date"])
            if raw.get("last_pnl_date") is not None
            else None
        )
        raw_prev_unr = raw.get("last_pnl_prev_unrealized")
        if isinstance(raw_prev_unr, Mapping):
            self._last_pnl_prev_unrealized = {
                str(k): float(v) for k, v in raw_prev_unr.items() if math.isfinite(float(v))
            }
        raw_prev_eq = raw.get("last_pnl_prev_equity")
        if isinstance(raw_prev_eq, Mapping):
            self._last_pnl_prev_equity = {
                str(k): float(v) for k, v in raw_prev_eq.items() if math.isfinite(float(v))
            }

        raw_snap = raw.get("snapshot")
        if isinstance(raw_snap, Mapping):
            self._snapshot = PortfolioAllocationSnapshot.from_dict(raw_snap)
        return True


def generate_seed_sleeve_returns_file(
    btc_returns: Mapping[str, float],
    eth_returns: Mapping[str, float],
    output_path: Union[str, Path],
) -> Path:
    """Generate a validated cold-start seed JSON file from historical sleeve daily returns (P1-08)."""
    common_dates = sorted(
        d
        for d in (set(btc_returns.keys()) & set(eth_returns.keys()))
        if _is_valid_date_str(str(d))
    )
    records: List[Dict[str, Any]] = []
    for d_str in common_dates:
        rb = float(btc_returns[d_str])
        re = float(eth_returns[d_str])
        if math.isfinite(rb) and math.isfinite(re):
            records.append({"date": str(d_str), "btc_ret": rb, "eth_ret": re})
    if not records:
        raise ValueError("No valid overlapping finite daily returns to write to seed file")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"version": 1, "records": records}, ensure_ascii=False, indent=2)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(str(tmp_path), str(out_path))
        return out_path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                logger.debug("清理临时种子文件失败: %s", tmp_path)
        raise
