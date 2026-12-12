# -*- coding: utf-8 -*-
"""exbot 自动策略信号扫描器（StrategyScanner）。

职责：
1. 在 ``ExecutionRunner.run_loop`` 中定期拉取已收盘多周期 K 线（严格过滤未收盘 bar，
   遵循 ``docs/lessons.md`` D2）；
2. 构造因果市场视图 :class:`~strategies.soxl_data.CausalMarketFeed`，调用
   ``STRATEGY_REGISTRY`` 中已验证的策略（``Regime_Breakout_OI_Trend``、
   ``Dual_Mode_Regime_Router``）评估最新已收盘 bar；
3. 当策略产出 ``_EntryPlan`` 时，按当前账户权益与 :class:`AccountRiskPolicy`
   封装为确定性的 :class:`TradeIntent`（幂等 ``intent_id``），并交由
   ``runner.submit_intent()`` 走完三重实盘门控、风控预检、下单与原生止损挂载。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from exbacktest.models import Bar
from exexec.exchanges.common import floor_to_step, quantize_to_step, split_symbol
from exexec.models import ZERO, MarginMode, MarketPrecision, Side, to_decimal

from strategies.soxl_data import CausalMarketFeed, TF_MS


def _strategy_registry() -> Dict[str, Dict[str, Any]]:
    from strategies.soxl_paradigms import STRATEGY_REGISTRY
    from strategies.btc_perp_strategies import BTC_STRATEGY_REGISTRY
    from strategies.eth_perp_strategies import ETH_STRATEGY_REGISTRY

    merged = dict(STRATEGY_REGISTRY)
    merged.update(BTC_STRATEGY_REGISTRY)
    merged.update(ETH_STRATEGY_REGISTRY)
    return merged

from .intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent

__all__ = [
    "StrategyScannerConfig",
    "ScanResult",
    "StrategyScanner",
    "bars_from_ohlcv_rows",
]

logger = logging.getLogger(__name__)

ONE = Decimal("1")
_SIGNAL_EVAL_SKIP_STATUSES = frozenset({"already_evaluated", "throttled", "disabled"})
_MAX_SIGNAL_FEATURES_BYTES = 4096

_STRATEGY_SLUGS: Dict[str, str] = {
    "Dual_Mode_Regime_Router": "dmrr",
    "Regime_Breakout_OI_Trend": "rbot",
    "Bear_BounceShort_30m": "bbss",
    "BMOM_B2_Session_ORB_1h": "bmomb2",
    "BBSS_C1_4hEMA50_Gate": "bbssc1",
}

_STRATEGY_TIMEFRAMES: Dict[str, Tuple[str, ...]] = {
    "Dual_Mode_Regime_Router": ("30m", "1h", "4h"),
    "Regime_Breakout_OI_Trend": ("1h", "4h"),
    "Bear_BounceShort_30m": ("30m", "1h", "4h"),
    "BMOM_B2_Session_ORB_1h": ("30m", "1h", "4h"),
    "BBSS_C1_4hEMA50_Gate": ("30m", "1h", "4h"),
}

_STRATEGY_TRAIL_ACTIVATION_ATR_MULT: Dict[str, Decimal] = {
    "Dual_Mode_Regime_Router": Decimal("1.5"),
    "Regime_Breakout_OI_Trend": Decimal("1.2"),
    "Bear_BounceShort_30m": Decimal("2.6"),
    "BMOM_B2_Session_ORB_1h": Decimal("1.4"),
    "BBSS_C1_4hEMA50_Gate": Decimal("2.6"),
}


def bars_from_ohlcv_rows(
    rows: Sequence[Sequence[Any]],
    *,
    symbol: str,
    timeframe: str,
    now_ms: int,
    clock_buffer_ms: int = 1500,
    time_offset_ms: int = 0,
) -> List[Bar]:
    """将 CCXT ``fetch_ohlcv`` 行列表转换为严格已收盘、按 ``ts`` 升序去重的 ``Bar`` 列表。

    P1-09: 使用交易所时钟偏移 ``time_offset_ms`` 与 ``clock_buffer_ms``（默认 1500ms）
    缓冲严格过滤未收盘 bar，防止跨秒时钟漂移误用未收线 K 线。
    """
    tf_ms = TF_MS[timeframe]
    effective_now_ms = int(now_ms) + int(time_offset_ms) - max(0, int(clock_buffer_ms))
    by_ts: Dict[int, Bar] = {}
    for row in rows:
        if len(row) < 6:
            continue
        ts = int(row[0])
        if ts + tf_ms > effective_now_ms:
            # 未收盘 bar 仍在变化，严禁用于信号评估（docs/lessons.md D2 / P1-09）
            continue
        o = Decimal(str(row[1]))
        h = Decimal(str(row[2]))
        l = Decimal(str(row[3]))
        c = Decimal(str(row[4]))
        v = Decimal(str(row[5]))
        if o <= ZERO or h <= ZERO or l <= ZERO or c <= ZERO:
            continue
        tbv: Optional[Decimal] = None
        if len(row) >= 7 and row[6] is not None:
            raw_tbv = Decimal(str(row[6]))
            if raw_tbv >= ZERO:
                tbv = raw_tbv
        by_ts[ts] = Bar(
            ts=ts,
            open=o,
            high=h,
            low=l,
            close=c,
            volume=max(ZERO, v),
            symbol=symbol,
            timeframe=timeframe,
            closed=True,
            quote_volume=max(ZERO, v) * c,
            taker_buy_volume=tbv,
        )
    return [by_ts[k] for k in sorted(by_ts.keys())]


@dataclass(frozen=True)
class StrategyScannerConfig:
    """自动策略信号扫描器配置。"""

    strategy_name: str = "Dual_Mode_Regime_Router"
    symbol: str = "SOXL/USDT:USDT"
    exchange: str = "binance"
    market_type: MarginMode = MarginMode.CROSS
    execution_mode: ExecutionMode = ExecutionMode.BRACKET
    live: bool = False
    enabled: bool = True
    scan_interval_sec: float = 60.0
    kline_limit: int = 400
    equity_fallback: Decimal = Decimal("20")
    #: 固定最大分配资金封顶（计价币）。设置后扫盘权益取「账户权益」与该值的较小者，
    #: 避免策略按账户全部余额下单（审计 P2-1）。
    max_capital_quote: Optional[Decimal] = None
    trailing_atr_mult: Optional[Decimal] = Decimal("2.0")
    trailing_activation_atr_mult: Optional[Decimal] = None
    entry_ttl_ms: Optional[int] = None
    max_hold_ms: Optional[int] = None
    macro_regime: Optional[str] = None
    enable_derivatives: bool = False
    cooldown_bars: Optional[int] = None
    atr_sl_mult: Optional[Decimal] = None
    enable_enhanced_factors: Optional[bool] = None
    smooth_leverage: Optional[bool] = None
    max_leverage: Optional[float] = None
    max_risk_per_trade: Optional[float] = None
    # P2-05 多策略并发调度归属字段
    strategy_id: str = "default"
    account_id: str = "default"
    environment: str = "sandbox"
    enable_funding: bool = False
    asset_profile: Optional[Any] = None
    #: 是否启用 K 线收盘边界对齐与短窗重试（收盘后 +delay_sec 唤醒，最多重试 max_retries 次）。
    bar_close_align_enabled: bool = False
    bar_close_delay_sec: float = 2.0
    bar_close_retry_sec: float = 2.0
    bar_close_max_retries: int = 5
    #: 影子/纸面模式的固定本金（计价币）。在 ``shadow=True``（runner.shadow_mode）或
    #: ``live=False``（sandbox/dry-run）时生效，直接作为扫盘权益，不再读取交易所余额——
    #: 用于「无实盘资金 / 指定本金模拟」。实盘（live=True 且 shadow=False）下被忽略，
    #: 权益仍以交易所真实净值为准（fail-closed）。
    shadow_equity: Optional[Decimal] = None
    #: 是否处于 runner 影子模式（shadow_mode=true）。仅影响权益与执行语义，不改变数据源。
    shadow: bool = False
    #: 影子执行策略："intercept"（默认，静态 shadow_equity）| "paper"（从 PaperBackend 读取动态权益）。
    shadow_execution: str = "intercept"
    #: AUD-SC-P1-05: 主周期 OHLCV 最大允许陈旧秒数（None 时默认为 2.5 * bar_sec）。
    max_ohlcv_staleness_sec: Optional[float] = None
    #: P0-07: 禁止合约策略静默回退现货 OHLCV（None 时合约策略默认 True）。
    forbid_spot_ohlcv_fallback: Optional[bool] = None
    #: P1-09: 未收盘 bar 过滤安全缓冲（毫秒），防止本地时钟略快于交易所导致误读未收线 bar。
    clock_buffer_ms: int = 1500
    #: P0-07: 是否显式要求 taker_buy_base_volume 扩展 K 线（None 时按策略元数据自动判定）。
    require_tbv: Optional[bool] = None

    def __post_init__(self) -> None:
        registry = _strategy_registry()
        if self.strategy_name not in registry:
            valid = ", ".join(sorted(registry.keys()))
            raise ValueError(f"未知策略 {self.strategy_name!r}，可选: {valid}")
        factory = registry[self.strategy_name]["factory"]
        if not hasattr(factory, "generate_entry"):
            raise ValueError(f"策略 {self.strategy_name!r} 未实现 generate_entry 接口，不支持实时扫盘")
        if not self.symbol.strip():
            raise ValueError("symbol 不能为空")
        if self.scan_interval_sec <= 0:
            raise ValueError("scan_interval_sec 必须 > 0")
        if self.bar_close_delay_sec < 0:
            raise ValueError("bar_close_delay_sec 必须 >= 0")
        if self.bar_close_retry_sec <= 0:
            raise ValueError("bar_close_retry_sec 必须 > 0")
        if self.bar_close_max_retries < 1:
            raise ValueError("bar_close_max_retries 必须 >= 1")
        if self.kline_limit < 60:
            raise ValueError("kline_limit 必须 >= 60")
        if self.max_ohlcv_staleness_sec is not None:
            ms_sec = float(self.max_ohlcv_staleness_sec)
            if ms_sec <= 0.0:
                raise ValueError("max_ohlcv_staleness_sec 必须 > 0")
            object.__setattr__(self, "max_ohlcv_staleness_sec", ms_sec)
        if self.equity_fallback <= ZERO:
            raise ValueError("equity_fallback 必须 > 0")
        norm_shadow_exec = (
            str(self.shadow_execution or "intercept").strip().lower()
            if self.shadow_execution is not None
            else "intercept"
        )
        if norm_shadow_exec not in ("intercept", "paper"):
            raise ValueError(
                f"shadow_execution 必须是 'intercept' 或 'paper'，当前 {self.shadow_execution!r}"
            )
        object.__setattr__(self, "shadow_execution", norm_shadow_exec)
        if self.shadow_equity is not None:
            se = Decimal(str(self.shadow_equity))
            if se <= ZERO:
                raise ValueError("shadow_equity 必须 > 0")
            object.__setattr__(self, "shadow_equity", se)
        if self.max_capital_quote is not None:
            cap = Decimal(str(self.max_capital_quote))
            if cap <= ZERO:
                raise ValueError("max_capital_quote 必须 > 0")
            object.__setattr__(self, "max_capital_quote", cap)
        if self.trailing_atr_mult is not None and self.trailing_atr_mult <= ZERO:
            raise ValueError("trailing_atr_mult 必须 > 0")
        if (
            self.trailing_activation_atr_mult is not None
            and self.trailing_activation_atr_mult <= ZERO
        ):
            raise ValueError("trailing_activation_atr_mult 必须 > 0")
        if self.max_leverage is not None:
            ml = float(self.max_leverage)
            if ml <= 0.0:
                raise ValueError("max_leverage 必须 > 0")
            object.__setattr__(self, "max_leverage", ml)
        if self.max_risk_per_trade is not None:
            mr = float(self.max_risk_per_trade)
            if not (0.0 < mr <= 1.0):
                raise ValueError("max_risk_per_trade 必须在 (0, 1] 范围内")
            object.__setattr__(self, "max_risk_per_trade", mr)
        sid = str(self.strategy_id or "default").strip() or "default"
        acc = str(self.account_id or "default").strip() or "default"
        env = str(self.environment or "sandbox").strip().lower()
        if env not in ("live", "sandbox"):
            raise ValueError(f"environment 必须为 live 或 sandbox，当前 {self.environment!r}")
        object.__setattr__(self, "strategy_id", sid)
        object.__setattr__(self, "account_id", acc)
        object.__setattr__(self, "environment", env)


@dataclass(frozen=True)
class ScanResult:
    """单次扫盘评估结果。"""

    status: str  # "disabled" | "paused" | "throttled" | "max_positions" | "daily_loss_limit" | "kill_switch" | "insufficient_bars" | "already_evaluated" | "already_submitted" | "no_signal" | "invalid_geometry" | "submitted" | "rejected" | "error"
    strategy_name: str
    symbol: str
    exec_timeframe: str
    bar_ts: Optional[int] = None
    intent_id: Optional[str] = None
    direction: Optional[str] = None
    detail: Optional[str] = None


class _LiveStrategyContext:
    """满足 ``SOXLBaseStrategy.generate_entry`` 所需的只读上下文适配器。"""

    def __init__(self, symbol: str, equity: Decimal, precision: MarketPrecision) -> None:
        self._symbol = symbol
        self._equity = equity
        self.instrument = SimpleNamespace(symbol=symbol, precision=precision)
        self.broker = SimpleNamespace(_inst=lambda _sym: self.instrument)

    def equity(self) -> Decimal:
        return self._equity

    def position(self, _symbol: str) -> None:
        return None


class StrategyScanner:
    """周期性扫描策略信号并自动提交 ``TradeIntent`` 到 ``ExecutionRunner``。"""

    def __init__(
        self,
        config: StrategyScannerConfig,
        *,
        ohlcv_fn: Optional[Callable[[str, str, int], Any]] = None,
        balance_fn: Optional[Callable[[str], Any]] = None,
        regime_bridge: Optional[Any] = None,
        virtual_ledger: Optional[Any] = None,
        leverage_controller: Optional[Any] = None,
        daily_bars_provider: Optional[Callable[..., Any]] = None,
        notify_fn: Optional[Callable[..., Any]] = None,
        audit_monitor: Optional[Any] = None,
        asset_profile: Optional[Any] = None,
        portfolio_allocator: Optional[Any] = None,
        telemetry_store: Optional[Any] = None,
        ohlcv_cache: Optional[Dict[Tuple[str, str, int, int, bool], List[List[Any]]]] = None,
    ) -> None:
        self.config = config
        self.enabled: bool = bool(config.enabled)
        self._ohlcv_fn = ohlcv_fn
        self._balance_fn = balance_fn
        self.regime_bridge = regime_bridge
        self.virtual_ledger = virtual_ledger
        self.leverage_controller = leverage_controller
        self.daily_bars_provider = daily_bars_provider
        self.notify_fn = notify_fn
        self.audit_monitor = audit_monitor
        self.asset_profile = asset_profile if asset_profile is not None else config.asset_profile
        self.portfolio_allocator = portfolio_allocator
        self.telemetry_store = telemetry_store
        self._last_scan_ts_ms: Optional[int] = None
        self._last_eval_bar_ts: Optional[int] = None
        self._tbv_degraded_streak_by_key: Dict[str, int] = {}
        self._tbv_last_counted_bar_ts_by_key: Dict[str, int] = {}
        self._bar_close_retry_bucket_ts: Optional[int] = None
        self._bar_close_retry_count: int = 0
        self._ohlcv_cache: Optional[Dict[Tuple[str, str, int, int, bool], List[List[Any]]]] = ohlcv_cache
        self._last_exit_bar_ts: Optional[int] = None
        self._last_orb_date: Optional[Any] = None
        self._last_result: Optional[ScanResult] = None
        self._last_signal_snapshot: Optional[Dict[str, Any]] = None

        entry = _strategy_registry()[config.strategy_name]
        self.exec_timeframe: str = str(entry["exec_timeframe"])
        self._factory = entry["factory"]
        self._registry_entry: Dict[str, Any] = dict(entry)
        reg_tfs = entry.get("timeframes")
        if reg_tfs:
            self._timeframes: Tuple[str, ...] = tuple(reg_tfs)
        else:
            self._timeframes = _STRATEGY_TIMEFRAMES.get(
                config.strategy_name, (self.exec_timeframe,)
            )
        _meta_tbv = bool(entry.get("requires_taker_buy_volume", False)) or (
            str(self.config.strategy_name or "") in ("BTC_FLOW_D", "TRACK_D_ETH_OFI_FUND")
            or str(self.config.strategy_id or "") in ("BTC_FLOW_D", "TRACK_D_ETH_OFI_FUND")
        )
        self._requires_tbv: bool = (
            bool(self.config.require_tbv)
            if self.config.require_tbv is not None
            else _meta_tbv
        )
        self._fail_closed_no_tbv: bool = bool(
            entry.get("fail_closed_without_taker_buy_volume", False)
        )
        self._requires_funding: bool = bool(entry.get("requires_funding_rate", False))
        self._fail_closed_no_funding: bool = bool(
            entry.get("fail_closed_without_funding_rate", False)
        )
        self._min_funding_history: int = int(entry.get("min_funding_history", 45) or 45)
        self._funding_stale_max_hours: int = int(entry.get("funding_stale_max_hours", 16) or 16)
        self._reference_symbols: Tuple[str, ...] = tuple(
            entry.get("reference_symbols") or entry.get("requires_reference_symbols") or ()
        )
        self._reference_timeframes: Tuple[str, ...] = tuple(
            entry.get("reference_timeframes") or ("1d",)
        )
        self._fail_closed_no_ref_bars: bool = bool(
            entry.get("fail_closed_without_reference_bars", False)
        )
        self._ref_bars_stale_max_hours: int = int(entry.get("ref_bars_stale_max_hours", 48) or 48)
        self._min_kline_limit: int = int(entry.get("kline_limit", 0) or 0)
        self._funding_cache_rows: List[Dict[str, Any]] = []
        self._funding_cache_ts_ms: Optional[int] = None
        self._data_degradation_reasons: Dict[str, set[str]] = {}
        # AUD-SC-P2-03: SOFT_HALT 告警去重/冷却状态 (symbol, strategy_key) -> alert snapshot
        self._soft_halt_notify_state: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._soft_halt_notify_cooldown_ms: int = 6 * 3_600_000

    def _is_v32_enabled(self) -> bool:
        return (
            self.regime_bridge is not None
            or self.virtual_ledger is not None
            or self.leverage_controller is not None
        )

    @staticmethod
    def _mode_badge(runner: Any) -> str:
        cfg = getattr(runner, "config", None)
        if cfg is not None and hasattr(cfg, "shadow_mode"):
            return "[SHADOW]" if bool(cfg.shadow_mode) else "[LIVE]"
        return "[SHADOW]"

    async def _emit_v32_notify(
        self,
        runner: Any,
        event_type: str,
        title: str,
        details: Mapping[str, Any],
    ) -> None:
        fn = self.notify_fn
        if not callable(fn):
            fn = getattr(runner, "_notify", None)
        if not callable(fn):
            notifier = getattr(runner, "notifier", None)
            fn = getattr(notifier, "notify", None) if notifier is not None else None
        if not callable(fn):
            return
        try:
            res = fn(event_type, title, details)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning("v3.2 Telegram 通知回调异常 (%s): %s", event_type, exc)

    @staticmethod
    def _timeframe_to_sec(tf: str) -> float:
        s = str(tf or "").strip().lower()
        if not s:
            return 3600.0
        try:
            if s.endswith("m"):
                return float(int(s[:-1])) * 60.0
            if s.endswith("h"):
                return float(int(s[:-1])) * 3600.0
            if s.endswith("d"):
                return float(int(s[:-1])) * 86400.0
            if s.endswith("s"):
                return float(int(s[:-1]))
        except ValueError:
            pass
        return 3600.0

    async def _emit_audit_scanner_heartbeat(
        self,
        runner: Any,
        *,
        now_ms: int,
        bar_ts_ms: Optional[int],
        is_strategy_active: bool,
        signal_generated: bool,
        feed_ok: bool,
    ) -> None:
        mon = self.audit_monitor if self.audit_monitor is not None else getattr(runner, "audit_monitor", None)
        if mon is None:
            return
        interval_sec = self._timeframe_to_sec(self.exec_timeframe)
        if interval_sec >= 86400.0:
            # Major-2: external 1d feed is excluded from scanner heartbeat
            return
        try:
            from .audit_monitor import normalize_audit_strategy_id, safe_audit_invoke

            raw_sid = (
                self.config.strategy_id
                if self.config.strategy_id != "default"
                else self.config.strategy_name
            )
            sid = normalize_audit_strategy_id(raw_sid)
            res = await safe_audit_invoke(
                mon,
                "record_scanner_heartbeat",
                ts_ms=int(now_ms),
                strategy_id=sid,
                bar_ts_ms=int(bar_ts_ms) if bar_ts_ms is not None else None,
                bar_interval_sec=interval_sec,
                is_strategy_active=bool(is_strategy_active),
                signal_generated=bool(signal_generated),
                feed_ok=bool(feed_ok),
                symbol=self.config.symbol,
            )
            if res is not None:
                for ev in getattr(res, "emitted_events", ()) or ():
                    await self._emit_v32_notify(
                        runner,
                        f"self_audit_{ev.level.value.lower()}",
                        ev.format_telegram(),
                        ev.to_dict(),
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("audit scanner heartbeat isolated: %s", exc)

    @staticmethod
    def _sanitize_feature_value(val: Any, *, depth: int = 0) -> Any:
        """递归清理特征值，排除历史 K 线数组与非有限浮点，保证 JSON 紧凑安全。"""
        if depth > 4:
            return None
        if val is None or isinstance(val, (bool, int, str)):
            return val
        if isinstance(val, float):
            return val if math.isfinite(val) else None
        if isinstance(val, Decimal):
            return str(val) if val.is_finite() else None
        if isinstance(val, Bar):
            return None
        if isinstance(val, Mapping):
            out: Dict[str, Any] = {}
            for k, v in val.items():
                if isinstance(v, Bar):
                    continue
                if isinstance(v, (list, tuple)) and len(v) > 16:
                    continue
                out[str(k)] = StrategyScanner._sanitize_feature_value(v, depth=depth + 1)
            return out
        if isinstance(val, (list, tuple)):
            if len(val) > 16:
                return None
            return [
                StrategyScanner._sanitize_feature_value(x, depth=depth + 1)
                for x in val
                if not isinstance(x, Bar)
            ]
        return str(val)

    @classmethod
    def _build_compact_signal_features(
        cls,
        snapshot: Optional[Mapping[str, Any]],
        *,
        session_label: Optional[str] = None,
        max_bytes: int = _MAX_SIGNAL_FEATURES_BYTES,
    ) -> Dict[str, Any]:
        """构造精简的 features 字典（<= 4KB），仅保留 metrics、评分与时段标签。"""
        features: Dict[str, Any] = {}
        if isinstance(snapshot, Mapping):
            metrics = snapshot.get("metrics")
            if isinstance(metrics, Mapping):
                features["metrics"] = cls._sanitize_feature_value(metrics)
            long_score = snapshot.get("long_score")
            if isinstance(long_score, (list, tuple)) and len(long_score) == 2:
                features["long_score"] = [int(long_score[0]), int(long_score[1])]
            short_score = snapshot.get("short_score")
            if isinstance(short_score, (list, tuple)) and len(short_score) == 2:
                features["short_score"] = [int(short_score[0]), int(short_score[1])]
            snap_session = snapshot.get("session_label")
            if snap_session is not None:
                features["session_label"] = str(snap_session)
        if "session_label" not in features and session_label is not None:
            features["session_label"] = str(session_label)

        encoded = json.dumps(features, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        if len(encoded) <= max_bytes:
            return features

        trimmed = dict(features)
        trimmed["_truncated"] = True
        trimmed["_orig_bytes"] = len(encoded)
        metrics_obj = trimmed.get("metrics")
        if isinstance(metrics_obj, dict):
            metrics_copy = dict(metrics_obj)
            trimmed["metrics"] = metrics_copy
            for key in sorted(
                list(metrics_copy.keys()),
                key=lambda k: len(
                    json.dumps(metrics_copy[k], ensure_ascii=False, default=str).encode("utf-8")
                ),
                reverse=True,
            ):
                if (
                    len(json.dumps(trimmed, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
                    <= max_bytes
                ):
                    return trimmed
                metrics_copy.pop(key, None)
        if (
            len(json.dumps(trimmed, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
            <= max_bytes
        ):
            return trimmed
        trimmed.pop("metrics", None)
        if (
            len(json.dumps(trimmed, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
            <= max_bytes
        ):
            return trimmed
        return {"_truncated": True, "_orig_bytes": len(encoded)}

    def _record_signal_evaluation(
        self,
        result: ScanResult,
        *,
        now_ms: int,
        runner: Any = None,
        latest_bar: Optional[Bar] = None,
        regime_at_eval: Optional[str] = None,
        weight_at_eval: Optional[float] = None,
        leverage_at_eval: Optional[float] = None,
    ) -> None:
        """异常完全隔离地将新收盘 bar 评估结果写入 TelemetryStore.signal_evaluations。"""
        if self.telemetry_store is None:
            return
        try:
            if result.bar_ts is None or result.status in _SIGNAL_EVAL_SKIP_STATUSES:
                return

            bar_ts_ms = int(result.bar_ts)
            snap: Optional[Mapping[str, Any]] = (
                self._last_signal_snapshot
                if isinstance(self._last_signal_snapshot, Mapping)
                else None
            )
            if snap is not None and snap.get("bar_ts") is not None and int(snap["bar_ts"]) != bar_ts_ms:
                snap = None

            runner_cfg = getattr(runner, "config", None) if runner is not None else None
            if runner_cfg is not None and hasattr(runner_cfg, "shadow_mode"):
                dry_run = bool(runner_cfg.shadow_mode) or (not self.config.live)
            else:
                dry_run = not self.config.live

            raw_close: Any = None
            if latest_bar is not None and getattr(latest_bar, "close", None) is not None:
                raw_close = latest_bar.close
            elif snap is not None and snap.get("close") is not None:
                raw_close = snap.get("close")
            close_price_str = str(Decimal(str(raw_close))) if raw_close is not None else "0"

            if snap is not None and "blocked_session" in snap:
                blocked_session = bool(snap["blocked_session"])
                session_label = snap.get("session_label")
            else:
                eff_prof = self.asset_profile
                if eff_prof is None and runner is not None:
                    runner_profs = getattr(runner, "asset_profiles", None)
                    if isinstance(runner_profs, Mapping):
                        eff_prof = runner_profs.get(self.config.symbol)
                is_24x7 = bool(getattr(eff_prof, "is_24x7", False))
                blocked_session, session_label = self._session_status(bar_ts_ms, is_24x7=is_24x7)

            strat_key = (
                self.config.strategy_id
                if self.config.strategy_id != "default"
                else self.config.strategy_name
            )

            eff_regime = regime_at_eval
            if eff_regime is None and self.regime_bridge is not None:
                rb_snap = getattr(self.regime_bridge, "snapshot", None)
                rb_reg = getattr(rb_snap, "regime", None) if rb_snap is not None else None
                if rb_reg is not None:
                    eff_regime = str(getattr(rb_reg, "value", rb_reg))
            if eff_regime is None and self.config.macro_regime is not None:
                eff_regime = str(self.config.macro_regime)

            eff_weight: Optional[float] = weight_at_eval
            if eff_weight is None and self.regime_bridge is not None and callable(
                getattr(self.regime_bridge, "weight_for_strategy", None)
            ):
                try:
                    w_val = float(self.regime_bridge.weight_for_strategy(strat_key))
                    if math.isfinite(w_val):
                        eff_weight = w_val
                except Exception:  # noqa: BLE001
                    eff_weight = None
            elif eff_weight is not None:
                w_f = float(eff_weight)
                eff_weight = w_f if math.isfinite(w_f) else None

            eff_leverage: Optional[float] = leverage_at_eval
            if eff_leverage is None and self.leverage_controller is not None:
                try:
                    last_dec = getattr(self.leverage_controller, "last_decision", None)
                    if last_dec is not None and getattr(last_dec, "leverage_multiplier", None) is not None:
                        lv = float(last_dec.leverage_multiplier)
                        if math.isfinite(lv):
                            eff_leverage = lv
                    elif callable(getattr(self.leverage_controller, "to_state_dict", None)):
                        ls = self.leverage_controller.to_state_dict() or {}
                        ld = ls.get("last_decision") or {}
                        if ld.get("leverage_multiplier") is not None:
                            lv = float(ld["leverage_multiplier"])
                            if math.isfinite(lv):
                                eff_leverage = lv
                except Exception:  # noqa: BLE001
                    eff_leverage = None
            elif eff_leverage is not None:
                l_f = float(eff_leverage)
                eff_leverage = l_f if math.isfinite(l_f) else None

            features = self._build_compact_signal_features(
                snap,
                session_label=str(session_label) if session_label is not None else None,
            )

            self.telemetry_store.record_signal_evaluation(
                ts_ms=int(now_ms),
                bar_ts_ms=bar_ts_ms,
                account_id=str(self.config.account_id),
                dry_run=dry_run,
                exchange=str(self.config.exchange),
                symbol=str(result.symbol or self.config.symbol),
                strategy_id=str(self.config.strategy_id),
                strategy_name=str(result.strategy_name or self.config.strategy_name),
                exec_timeframe=str(result.exec_timeframe or self.exec_timeframe),
                close_price=close_price_str,
                status=str(result.status),
                direction=str(result.direction) if result.direction is not None else None,
                intent_id=str(result.intent_id) if result.intent_id is not None else None,
                blocked_session=blocked_session,
                regime_at_eval=eff_regime,
                weight_at_eval=eff_weight,
                leverage_at_eval=eff_leverage,
                detail=str(result.detail) if result.detail is not None else None,
                features=features,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("telemetry record_signal_evaluation isolated error: %s", exc)

    def _finalize_scan_result(
        self,
        result: ScanResult,
        *,
        now_ms: int,
        runner: Any = None,
        latest_bar: Optional[Bar] = None,
        regime_at_eval: Optional[str] = None,
        weight_at_eval: Optional[float] = None,
        leverage_at_eval: Optional[float] = None,
    ) -> ScanResult:
        """统一收口扫盘结果：保存 ``_last_result`` 并隔离写入信号漏斗遥测。"""
        self._last_result = result
        self._record_signal_evaluation(
            result,
            now_ms=now_ms,
            runner=runner,
            latest_bar=latest_bar,
            regime_at_eval=regime_at_eval,
            weight_at_eval=weight_at_eval,
            leverage_at_eval=leverage_at_eval,
        )
        return result

    @property
    def last_result(self) -> Optional[ScanResult]:
        return self._last_result

    @property
    def last_scan_ts_ms(self) -> Optional[int]:
        return self._last_scan_ts_ms

    @property
    def last_eval_bar_ts(self) -> Optional[int]:
        return self._last_eval_bar_ts

    @property
    def signal_snapshot(self) -> Optional[Dict[str, Any]]:
        return self._last_signal_snapshot

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def status_summary(self) -> Dict[str, Any]:
        last_scan_iso: Optional[str] = None
        if self._last_scan_ts_ms is not None:
            last_scan_iso = datetime.fromtimestamp(
                self._last_scan_ts_ms / 1000.0, tz=timezone.utc
            ).strftime("%Y-%m-%d %H:%M:%S UTC")
        return {
            "enabled": self.enabled,
            "strategy_name": self.config.strategy_name,
            "symbol": self.config.symbol,
            "exec_timeframe": self.exec_timeframe,
            "live": self.config.live,
            "last_scan_iso": last_scan_iso,
            "last_eval_bar_ts": self._last_eval_bar_ts,
            "last_status": self._last_result.status if self._last_result else None,
            "last_intent_id": self._last_result.intent_id if self._last_result else None,
            "signal_summary": (
                self._last_signal_snapshot.get("summary_line")
                if self._last_signal_snapshot
                else None
            ),
            "signal_snapshot": self._last_signal_snapshot,
        }

    @staticmethod
    def _session_status(ts_ms: int, *, is_24x7: bool = False) -> Tuple[bool, str]:
        if is_24x7:
            return False, "24/7 连续交易"
        from strategies.soxl_paradigms import _is_blocked_session, _is_weekend_utc
        from exbot.guards import to_et_datetime

        if not _is_blocked_session(ts_ms):
            return False, "允许交易时段"
        dt_et = to_et_datetime(ts_ms)
        hm = dt_et.hour * 60 + dt_et.minute
        if _is_weekend_utc(ts_ms) or dt_et.weekday() == 5 or (dt_et.weekday() == 6 and hm < 20 * 60):
            return True, "周末休市过滤 (流动性稀疏)"
        return True, "美股盘后过滤 (16:00-20:00 ET)"

    @staticmethod
    def _fmt_num(val: Optional[float], digits: int = 2) -> str:
        if val is None:
            return "-"
        return f"{val:.{digits}f}"

    def _compute_signal_snapshot(self, latest_bar: Bar, snap: Any) -> Dict[str, Any]:
        ts_ms = int(latest_bar.ts)
        dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
        dt_bj = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone(timedelta(hours=8)))
        is_24x7 = bool(getattr(self.asset_profile, "is_24x7", False))
        blocked, session_label = self._session_status(ts_ms, is_24x7=is_24x7)
        close_px = float(latest_bar.close)
        open_px = float(latest_bar.open)

        payload: Dict[str, Any] = {
            "strategy_name": self.config.strategy_name,
            "symbol": self.config.symbol,
            "exec_timeframe": self.exec_timeframe,
            "bar_ts": ts_ms,
            "bar_time_utc": dt_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "bar_time_bj": dt_bj.strftime("%m-%d %H:%M BJ"),
            "close": close_px,
            "open": open_px,
            "blocked_session": blocked,
            "session_label": session_label,
            "long_conditions": [],
            "short_conditions": [],
            "long_score": (0, 0),
            "short_score": (0, 0),
            "metrics": {},
            "notes": [],
        }

        if self.config.strategy_name in ("Dual30mV3", "Dual30mV3_BO"):
            channel_bars = 32
            t30 = snap.technicals("30m", groups=["trend", "momentum", "volatility", "volume"]) or {}
            t1 = snap.technicals("1h", groups=["trend", "momentum", "volatility"]) or {}
            t4 = snap.technicals("4h", groups=["trend", "momentum", "volatility"]) or {}
            bars30 = snap.bars("30m", limit=channel_bars + 2)
            chan_hi: Optional[float] = None
            chan_lo: Optional[float] = None
            if len(bars30) >= channel_bars + 1:
                prior = bars30[-(channel_bars + 1) : -1]
                chan_hi = float(max(b.high for b in prior))
                chan_lo = float(min(b.low for b in prior))

            atr_30 = (t30.get("volatility") or {}).get("atr14")
            e20_30 = (t30.get("trend") or {}).get("ema20")
            e50_30 = (t30.get("trend") or {}).get("ema50")
            vol_ratio = ((t30.get("volume") or {}).get("vol20") or {}).get("ratio")

            atr_1h = (t1.get("volatility") or {}).get("atr14")
            e20_1 = (t1.get("trend") or {}).get("ema20")
            e50_1 = (t1.get("trend") or {}).get("ema50")

            tr4 = t4.get("trend") or {}
            mom4 = t4.get("momentum") or {}
            vol4 = t4.get("volatility") or {}
            e20_4 = tr4.get("ema20")
            e50_4 = tr4.get("ema50")
            rsi4 = mom4.get("rsi14")
            macd4_hist = (mom4.get("macd") or {}).get("hist")
            atr_pctile_4h = vol4.get("atr_pctile")

            eff_atr: Optional[float] = None
            if atr_30 is not None and atr_30 > 0:
                eff_atr = max(float(atr_30), 0.65 * float(atr_1h)) if (atr_1h is not None and atr_1h > 0) else float(atr_30)

            payload["metrics"] = {
                "30m": {"ema20": e20_30, "ema50": e50_30, "atr14": atr_30, "vol_ratio": vol_ratio},
                "1h": {"ema20": e20_1, "ema50": e50_1, "atr14": atr_1h},
                "4h": {"ema20": e20_4, "ema50": e50_4, "rsi14": rsi4, "macd_hist": macd4_hist, "atr_pctile": atr_pctile_4h},
                "eff_atr": eff_atr,
                "channel": {"lo": chan_lo, "hi": chan_hi, "bars": channel_bars},
            }

            body = abs(close_px - open_px)
            body_ok = atr_30 is not None and atr_30 > 0 and body <= 2.6 * float(atr_30)
            stop_width_pct = (
                (2.4 * eff_atr / close_px * 100.0)
                if (eff_atr is not None and eff_atr > 0 and close_px > 0)
                else None
            )
            stop_width_ok = stop_width_pct is not None and stop_width_pct <= 8.5
            vr = vol_ratio if vol_ratio is not None else 1.0

            bull_30 = e20_30 is not None and e50_30 is not None and e20_30 > e50_30
            bear_30 = e20_30 is not None and e50_30 is not None and e20_30 < e50_30
            bull_1h = e20_1 is not None and e50_1 is not None and e20_1 > e50_1
            bear_1h = e20_1 is not None and e50_1 is not None and e20_1 < e50_1
            bull_4h = (e20_4 is not None and e50_4 is not None and e20_4 > e50_4) or (macd4_hist is not None and macd4_hist > 0)
            bear_4h = (e20_4 is not None and e50_4 is not None and e20_4 < e50_4) or (macd4_hist is not None and macd4_hist < 0)

            long_bo = chan_hi is not None and close_px > chan_hi and close_px > open_px
            short_bo = chan_lo is not None and close_px < chan_lo and close_px < open_px

            long_conds = [
                {"label": "时段过滤", "met": not blocked, "current": session_label, "target": "非周末/非盘后"},
                {"label": "止损宽度门控", "met": stop_width_ok, "current": f"{stop_width_pct:.2f}%" if stop_width_pct is not None else "-", "target": "2.4*eff_atr/close <= 8.5%"},
                {"label": "K线实体<=2.6ATR", "met": body_ok, "current": self._fmt_num(body), "target": f"<= {self._fmt_num(2.6 * atr_30 if atr_30 else None)}"},
                {"label": "30m EMA多头", "met": bull_30, "current": f"E20={self._fmt_num(e20_30)}/E50={self._fmt_num(e50_30)}", "target": "E20 > E50"},
                {"label": "1h/4h 多头共振", "met": bull_1h and bull_4h, "current": f"1h={bull_1h}, 4h={bull_4h}", "target": "1h & 4h 多头"},
                {"label": "bo30 32bar突破", "met": long_bo, "current": f"${close_px:.2f}", "target": f"> ${self._fmt_num(chan_hi)}"},
                {"label": "放量>=1.15x", "met": vr >= 1.15, "current": f"{vr:.2f}x", "target": ">= 1.15x"},
                {"label": "4h RSI<59", "met": rsi4 is not None and rsi4 < 59.0, "current": self._fmt_num(rsi4, 1), "target": "< 59.0"},
            ]
            short_conds = [
                {"label": "时段过滤", "met": not blocked, "current": session_label, "target": "非周末/非盘后"},
                {"label": "止损宽度门控", "met": stop_width_ok, "current": f"{stop_width_pct:.2f}%" if stop_width_pct is not None else "-", "target": "2.4*eff_atr/close <= 8.5%"},
                {"label": "K线实体<=2.6ATR", "met": body_ok, "current": self._fmt_num(body), "target": f"<= {self._fmt_num(2.6 * atr_30 if atr_30 else None)}"},
                {"label": "30m EMA空头", "met": bear_30, "current": f"E20={self._fmt_num(e20_30)}/E50={self._fmt_num(e50_30)}", "target": "E20 < E50"},
                {"label": "1h/4h 空头共振", "met": bear_1h and bear_4h, "current": f"1h={bear_1h}, 4h={bear_4h}", "target": "1h & 4h 空头"},
                {"label": "bo30 32bar跌破", "met": short_bo, "current": f"${close_px:.2f}", "target": f"< ${self._fmt_num(chan_lo)}"},
                {"label": "放量>=1.20x", "met": vr >= 1.20, "current": f"{vr:.2f}x", "target": ">= 1.20x"},
                {"label": "4h RSI>35", "met": rsi4 is not None and rsi4 > 35.0, "current": self._fmt_num(rsi4, 1), "target": "> 35.0"},
            ]
            l_met = sum(1 for c in long_conds if c["met"])
            s_met = sum(1 for c in short_conds if c["met"])
            payload["long_conditions"] = long_conds
            payload["short_conditions"] = short_conds
            payload["long_score"] = (l_met, len(long_conds))
            payload["short_score"] = (s_met, len(short_conds))
            ch_txt = f"[{chan_lo:.2f}, {chan_hi:.2f}]" if (chan_lo is not None and chan_hi is not None) else "[-]"
            sess_tag = "⏸️时段过滤" if blocked else "🟢时段可交易"
            payload["summary_line"] = (
                f"${close_px:.2f} | 30m通道{ch_txt} | 多 {l_met}/{len(long_conds)} · 空 {s_met}/{len(short_conds)} | {sess_tag}"
            )
            return payload

        if self.config.strategy_name == "Regime_Breakout_OI_Trend":
            channel_bars = 8
            try:
                cb_param = inspect.signature(self._factory).parameters.get("channel_bars")
                if cb_param is not None and isinstance(cb_param.default, int):
                    channel_bars = cb_param.default
            except (TypeError, ValueError):
                pass
            t1 = snap.technicals("1h", groups=["trend", "momentum", "volatility", "volume"]) or {}
            t4 = snap.technicals("4h", groups=["trend", "momentum", "volatility"]) or {}
            bars1 = snap.bars("1h", limit=channel_bars + 2)
            chan_hi: Optional[float] = None
            chan_lo: Optional[float] = None
            if len(bars1) >= channel_bars + 1:
                prior = bars1[-(channel_bars + 1) : -1]
                chan_hi = float(max(b.high for b in prior))
                chan_lo = float(min(b.low for b in prior))

            vol1 = t1.get("volatility") or {}
            tr1 = t1.get("trend") or {}
            mom1 = t1.get("momentum") or {}
            v20_1 = (t1.get("volume") or {}).get("vol20") or {}
            adx1_d = tr1.get("adx14") or {}
            atr_1h = vol1.get("atr14")
            e20_1 = tr1.get("ema20")
            e50_1 = tr1.get("ema50")
            adx1 = adx1_d.get("adx")
            dip1 = adx1_d.get("di_plus")
            dim1 = adx1_d.get("di_minus")
            rsi1 = mom1.get("rsi14")
            vol_ratio = v20_1.get("ratio")

            tr4 = t4.get("trend") or {}
            mom4 = t4.get("momentum") or {}
            vol4 = t4.get("volatility") or {}
            adx4_d = tr4.get("adx14") or {}
            e20_4 = tr4.get("ema20")
            e50_4 = tr4.get("ema50")
            adx4 = adx4_d.get("adx")
            dip4 = adx4_d.get("di_plus")
            dim4 = adx4_d.get("di_minus")
            rsi4 = mom4.get("rsi14")
            macd4_hist = (mom4.get("macd") or {}).get("hist")
            atr_4h = vol4.get("atr14")

            payload["metrics"] = {
                "1h": {
                    "ema20": e20_1,
                    "ema50": e50_1,
                    "adx14": adx1,
                    "di_plus": dip1,
                    "di_minus": dim1,
                    "rsi14": rsi1,
                    "atr14": atr_1h,
                    "vol_ratio": vol_ratio,
                },
                "4h": {
                    "ema20": e20_4,
                    "ema50": e50_4,
                    "adx14": adx4,
                    "di_plus": dip4,
                    "di_minus": dim4,
                    "rsi14": rsi4,
                    "macd_hist": macd4_hist,
                    "atr14": atr_4h,
                },
                "channel": {"lo": chan_lo, "hi": chan_hi, "bars": channel_bars},
            }

            body = abs(close_px - open_px)
            body_ok = atr_1h is not None and atr_1h > 0 and body <= 2.6 * atr_1h
            stop_width_pct = (
                (2.1 * atr_1h / close_px * 100.0)
                if (atr_1h is not None and atr_1h > 0 and close_px > 0)
                else None
            )
            stop_width_ok = stop_width_pct is not None and stop_width_pct <= 8.5
            vr = vol_ratio if vol_ratio is not None else 1.0

            bull_1h = e20_1 is not None and e50_1 is not None and e20_1 > e50_1
            bull_4h = (
                (e20_4 is not None and e50_4 is not None and e20_4 > e50_4)
                or (macd4_hist is not None and macd4_hist > 0)
            )
            long_breakout = chan_hi is not None and close_px > chan_hi and close_px > open_px
            long_rsi_ok = rsi4 is not None and rsi1 is not None and rsi4 < 62.0 and rsi1 < 72.0

            long_conds = [
                {
                    "label": "允许交易时段",
                    "met": not blocked,
                    "current": session_label,
                    "target": "非周末/非盘后",
                },
                {
                    "label": f"突破{channel_bars}h上轨并收阳",
                    "met": bool(long_breakout),
                    "current": f"${close_px:.2f} ({'阳' if close_px > open_px else '阴/平'})",
                    "target": f"> ${chan_hi:.2f}" if chan_hi is not None else "-",
                },
                {
                    "label": "1h量能放大",
                    "met": vr >= 1.15,
                    "current": f"{vr:.2f}x",
                    "target": ">= 1.15x",
                },
                {
                    "label": "1h多头排列",
                    "met": bool(bull_1h),
                    "current": f"E20={self._fmt_num(e20_1)}/E50={self._fmt_num(e50_1)}",
                    "target": "E20>E50",
                },
                {
                    "label": "4h多头共振",
                    "met": bool(bull_4h),
                    "current": f"E20={self._fmt_num(e20_4)}/E50={self._fmt_num(e50_4)} MACD={self._fmt_num(macd4_hist, 3)}",
                    "target": "E20>E50 或 MACD>0",
                },
                {
                    "label": "动量未超买&不过热",
                    "met": bool(long_rsi_ok and body_ok),
                    "current": f"4hRSI={self._fmt_num(rsi4, 1)} 1hRSI={self._fmt_num(rsi1, 1)}",
                    "target": "4h<62 & 1h<72 & 实体<=2.6ATR",
                },
                {
                    "label": "止损宽度门控",
                    "met": bool(stop_width_ok),
                    "current": f"{stop_width_pct:.2f}%" if stop_width_pct is not None else "-",
                    "target": "2.1*ATR_1h/close <= 8.5%",
                },
            ]

            bear_1h = e20_1 is not None and e50_1 is not None and e20_1 < e50_1
            bear_4h = (
                (e20_4 is not None and e50_4 is not None and e20_4 < e50_4)
                or (adx4 is not None and adx4 >= 20.0 and dim4 is not None and dip4 is not None and dim4 > dip4)
                or (macd4_hist is not None and macd4_hist < 0)
            )
            not_bull_surge = not (macd4_hist is not None and macd4_hist > 0 and rsi4 is not None and rsi4 > 40.0)
            short_breakdown = chan_lo is not None and close_px < chan_lo and close_px < open_px
            short_rsi_ok = rsi4 is not None and rsi4 > 35.0

            short_conds = [
                {
                    "label": "允许交易时段",
                    "met": not blocked,
                    "current": session_label,
                    "target": "非周末/非盘后",
                },
                {
                    "label": f"跌破{channel_bars}h下轨并收阴",
                    "met": bool(short_breakdown),
                    "current": f"${close_px:.2f} ({'阴' if close_px < open_px else '阳/平'})",
                    "target": f"< ${chan_lo:.2f}" if chan_lo is not None else "-",
                },
                {
                    "label": "1h量能放大",
                    "met": vr >= 1.10,
                    "current": f"{vr:.2f}x",
                    "target": ">= 1.10x",
                },
                {
                    "label": "1h空头排列",
                    "met": bool(bear_1h),
                    "current": f"E20={self._fmt_num(e20_1)}/E50={self._fmt_num(e50_1)}",
                    "target": "E20 < E50",
                },
                {
                    "label": "4h空头共振",
                    "met": bool(bear_4h),
                    "current": f"E20={self._fmt_num(e20_4)}/E50={self._fmt_num(e50_4)} MACD={self._fmt_num(macd4_hist, 3)}",
                    "target": "E20<E50 / ADX空 / MACD<0",
                },
                {
                    "label": "非多头反抽&未超卖",
                    "met": bool(not_bull_surge and short_rsi_ok and body_ok),
                    "current": f"4hRSI={self._fmt_num(rsi4, 1)} MACD={self._fmt_num(macd4_hist, 3)}",
                    "target": "4hRSI>35 & 非反抽 & 实体<=2.6ATR",
                },
                {
                    "label": "止损宽度门控",
                    "met": bool(stop_width_ok),
                    "current": f"{stop_width_pct:.2f}%" if stop_width_pct is not None else "-",
                    "target": "2.1*ATR_1h/close <= 8.5%",
                },
            ]

            l_met = sum(1 for c in long_conds if c["met"])
            s_met = sum(1 for c in short_conds if c["met"])
            payload["long_conditions"] = long_conds
            payload["short_conditions"] = short_conds
            payload["long_score"] = (l_met, len(long_conds))
            payload["short_score"] = (s_met, len(short_conds))
            ch_txt = f"[{chan_lo:.2f}, {chan_hi:.2f}]" if (chan_lo is not None and chan_hi is not None) else "[-]"
            sess_tag = "⏸️时段过滤" if blocked else "🟢时段可交易"
            payload["summary_line"] = (
                f"${close_px:.2f} | {channel_bars}h通道{ch_txt} | 多 {l_met}/{len(long_conds)} · 空 {s_met}/{len(short_conds)} | {sess_tag}"
            )
            return payload

        if self.config.strategy_name == "BMOM_B2_Session_ORB_1h":
            # v4.3 P0-1: 美盘 ORB 只读信号快照（复用策略冻结参数与 OR 提取静态方法，口径一致）
            from exbot.guards import to_et_datetime
            from strategies.soxl_bull_orb import BMOM_B2_Session_ORB_1h as _BMOM

            OR_SRC_CN = {
                "1h_0930_et": "1h 09:30ET bar",
                "30m_0930_1030_et": "30m 09:30+10:00拼装",
                "1h_0900_fallback": "1h 09:00兜底",
            }
            t1 = snap.technicals("1h", groups=["trend", "momentum", "volatility", "volume"]) or {}
            t4 = snap.technicals("4h", groups=["trend", "momentum"]) or {}
            bars1 = snap.bars("1h", limit=16)
            atr_1h = (t1.get("volatility") or {}).get("atr14")
            e20_1 = (t1.get("trend") or {}).get("ema20")
            e50_1 = (t1.get("trend") or {}).get("ema50")
            vol_ratio = ((t1.get("volume") or {}).get("vol20") or {}).get("ratio") or 1.0
            tr4 = t4.get("trend") or {}
            mom4 = t4.get("momentum") or {}
            e20_4 = tr4.get("ema20")
            e50_4 = tr4.get("ema50")
            rsi4 = mom4.get("rsi14")
            macd4_hist = (mom4.get("macd") or {}).get("hist")

            dt_et = to_et_datetime(ts_ms)
            today_et = dt_et.date()
            minutes = dt_et.hour * 60 + dt_et.minute
            in_entry_window = 10 * 60 <= minutes < 15 * 60     # us_cash_only 入场窗口
            in_hold_window = 9 * 60 + 30 <= minutes < 16 * 60  # 持仓窗口
            weekend_blocked = dt_et.weekday() == 5 or (dt_et.weekday() == 6 and dt_et.hour < 20)
            traded_today = getattr(self, "_last_orb_date", None) == today_et

            or_res = None
            if len(bars1) >= 6:
                try:
                    or_res = _BMOM._extract_opening_range(latest_bar, bars1, snap, today_et)
                except Exception:  # noqa: BLE001
                    or_res = None
            or_high = float(or_res[0]) if or_res else None
            or_low = float(or_res[1]) if or_res else None
            or_src = OR_SRC_CN.get(str(or_res[2]) if or_res else "", "-")

            orb_width_ok = False
            if or_high is not None and or_low is not None and atr_1h and float(atr_1h) > 0:
                orb_w = or_high - or_low
                orb_width_ok = 0.25 * float(atr_1h) <= orb_w <= 2.40 * float(atr_1h)

            rng = max(float(latest_bar.high) - float(latest_bar.low), 1e-9)
            close_pos = (close_px - float(latest_bar.low)) / rng
            breakout_ok = bool(
                or_high is not None
                and close_px > or_high
                and close_px > open_px
                and close_pos >= 0.52
            )
            chase_ok = bool(
                or_high is not None and atr_1h and float(atr_1h) > 0
                and (close_px - or_high) <= 1.35 * float(atr_1h)
            )

            payload["metrics"] = {
                "1h": {"ema20": e20_1, "ema50": e50_1, "atr14": atr_1h, "vol_ratio": vol_ratio},
                "4h": {"ema20": e20_4, "ema50": e50_4, "rsi14": rsi4, "macd_hist": macd4_hist},
                "orb": {"low": or_low, "high": or_high, "source": or_src},
                "et_session": {
                    "et_time": dt_et.strftime("%a %H:%M ET"),
                    "entry_window": in_entry_window,
                    "hold_window": in_hold_window,
                },
            }

            long_conds = [
                {"label": "美盘入场窗口", "met": in_entry_window and not weekend_blocked,
                 "current": dt_et.strftime("%a %H:%M ET"),
                 "target": "10:00-15:00 ET (持仓 09:30-16:00 ET)"},
                {"label": "当日ORB未交易", "met": not traded_today,
                 "current": "已交易" if traded_today else "未交易",
                 "target": "每美东交易日最多1笔"},
                {"label": "4h EMA多头总闸", "met": bool(e20_4 is not None and e50_4 is not None and float(e20_4) > float(e50_4)),
                 "current": f"E20={self._fmt_num(e20_4)}/E50={self._fmt_num(e50_4)}",
                 "target": "4h E20 > E50"},
                {"label": "4h RSI带宽", "met": bool(rsi4 is not None and 44.0 <= float(rsi4) <= 82.0),
                 "current": self._fmt_num(rsi4, 1), "target": "44 ≤ RSI4 ≤ 82"},
                {"label": "1h收盘≥EMA20", "met": bool(e20_1 is not None and close_px >= float(e20_1)),
                 "current": f"${close_px:.2f} vs EMA20={self._fmt_num(e20_1)}",
                 "target": "close ≥ 1h EMA20"},
                {"label": "ORB宽度门控", "met": orb_width_ok,
                 "current": (
                     f"[{or_low:.2f},{or_high:.2f}]={float(or_high) - float(or_low):.2f}"
                     if (or_high is not None and or_low is not None)
                     else "OR不可用"
                 ),
                 "target": "0.25~2.40 × ATR1h"},
                {"label": "ORB向上突破", "met": breakout_ok,
                 "current": f"close_pos={close_pos:.2f}",
                 "target": "close>OR高 & 阳线 & 实体位≥52%"},
                {"label": "突破未过热", "met": chase_ok,
                 "current": f"距OR高{(close_px - or_high):+.2f}" if or_high is not None else "-",
                 "target": "close-OR高 ≤ 1.35×ATR1h"},
                {"label": "量能确认(加分)", "met": bool(vol_ratio >= 1.10),
                 "current": f"{vol_ratio:.2f}x", "target": "≥1.10x"},
            ]
            l_met = sum(1 for c in long_conds if c["met"])
            payload["long_conditions"] = long_conds
            payload["short_conditions"] = []
            payload["long_score"] = (l_met, len(long_conds))
            payload["short_score"] = (0, 0)

            orb_txt = f"ORB[{or_low:.2f},{or_high:.2f}]({or_src})" if or_res else "ORB待形成"
            sess_txt = "美盘可入场" if in_entry_window else ("持仓时段" if in_hold_window else "非美盘时段")
            if traded_today:
                sess_txt += "·当日已交易"
            payload["notes"].append("纯多美盘ORB特种兵 | 突破09:30-10:30 ET开盘区间后持有")
            if not in_hold_window:
                payload["notes"].append(f"⏸️ 非美盘持仓时段 (当前 {dt_et.strftime('%H:%M ET')})")
            payload["summary_line"] = f"${close_px:.2f} | {orb_txt} | {sess_txt} | 多 {l_met}/{len(long_conds)}"
            return payload

        if self.config.strategy_name == "Dual_Mode_Regime_Router":
            t30 = snap.technicals("30m", groups=["trend", "momentum", "volatility", "volume"]) or {}
            t1 = snap.technicals("1h", groups=["trend", "momentum", "volatility", "volume"]) or {}
            t4 = snap.technicals("4h", groups=["trend", "momentum", "volatility"]) or {}
            tr30 = t30.get("trend") or {}
            mom30 = t30.get("momentum") or {}
            vol30 = t30.get("volatility") or {}
            tr1 = t1.get("trend") or {}
            mom1 = t1.get("momentum") or {}
            tr4 = t4.get("trend") or {}
            mom4 = t4.get("momentum") or {}
            vol4 = t4.get("volatility") or {}

            e20_30, e50_30 = tr30.get("ema20"), tr30.get("ema50")
            rsi30 = mom30.get("rsi14")
            atr30 = vol30.get("atr14")
            vol_ratio = ((t30.get("volume") or {}).get("vol20") or {}).get("ratio")
            e20_1, e50_1 = tr1.get("ema20"), tr1.get("ema50")
            macd1_hist = (mom1.get("macd") or {}).get("hist")
            e20_4, e50_4 = tr4.get("ema20"), tr4.get("ema50")
            adx4_d = tr4.get("adx14") or {}
            adx4 = adx4_d.get("adx")
            dip4 = adx4_d.get("di_plus")
            dim4 = adx4_d.get("di_minus")
            rsi4 = mom4.get("rsi14")
            macd4_hist = (mom4.get("macd") or {}).get("hist")
            atr4 = vol4.get("atr14")
            bw_pct4 = vol4.get("bandwidth_pctile")

            spread_atr = (
                abs(e20_4 - e50_4) / atr4
                if (e20_4 is not None and e50_4 is not None and atr4 and atr4 > 0)
                else 0.0
            )
            is_chop = bw_pct4 is not None and bw_pct4 >= 80.0 and (adx4 is None or adx4 < 23.0)
            is_range = (not is_chop) and adx4 is not None and adx4 < 24.0 and spread_atr < 1.2
            is_trend = (not is_chop) and (not is_range)
            regime_txt = "高波震荡(观望)" if is_chop else ("震荡态(观望)" if is_range else "趋势态")

            strong_bear_macro = bool(
                e20_4 is not None and e50_4 is not None and e20_4 < e50_4
                and adx4 is not None and adx4 >= 26.0
                and dim4 is not None and dip4 is not None and dim4 > dip4
            )
            strong_bull_macro = bool(
                e20_4 is not None and e50_4 is not None and e20_4 > e50_4
                and adx4 is not None and adx4 >= 26.0
                and dip4 is not None and dim4 is not None and dip4 > dim4
            )

            eff_atr = (
                max(float(atr30), 0.35 * float(atr4))
                if (atr30 is not None and atr30 > 0 and atr4 is not None and atr4 > 0)
                else (float(atr30) if (atr30 is not None and atr30 > 0) else None)
            )
            sl_mult_f = float(self.config.atr_sl_mult) if self.config.atr_sl_mult is not None else 2.2
            stop_width_pct = (
                (sl_mult_f * eff_atr / close_px * 100.0)
                if (eff_atr is not None and close_px > 0)
                else None
            )
            stop_width_ok = stop_width_pct is not None and stop_width_pct <= 8.5
            body = abs(close_px - open_px)
            body_ok = atr30 is not None and atr30 > 0 and body <= 2.6 * float(atr30)

            bars30 = snap.bars("30m", limit=34)
            chan_lo = float(min(b.low for b in bars30[-33:-1])) if len(bars30) >= 33 else None

            payload["metrics"] = {
                "30m": {"ema20": e20_30, "ema50": e50_30, "rsi14": rsi30, "atr14": atr30, "vol_ratio": vol_ratio},
                "1h": {"ema20": e20_1, "ema50": e50_1, "macd_hist": macd1_hist},
                "4h": {"ema20": e20_4, "ema50": e50_4, "adx14": adx4, "rsi14": rsi4, "macd_hist": macd4_hist, "atr14": atr4, "bw_pct": bw_pct4},
                "eff_atr": eff_atr,
                "regime": regime_txt,
            }

            long_bear_ok = (not strong_bear_macro) or (
                (rsi4 is not None and rsi4 <= 36.0)
                or (e20_1 is not None and e50_1 is not None and e20_1 > e50_1)
            )
            long_conds = [
                {"label": "时段过滤", "met": not blocked, "current": session_label, "target": "非周末/非盘后"},
                {"label": "4h 趋势态", "met": is_trend, "current": f"ADX={self._fmt_num(adx4, 1)} 距={spread_atr:.2f}ATR", "target": "非chop且ADX>=24或距>=1.2"},
                {"label": "止损宽度<=8.5%", "met": stop_width_ok, "current": f"{stop_width_pct:.2f}%" if stop_width_pct is not None else "-", "target": f"{sl_mult_f:.2f}*eff_atr/close <= 8.5%"},
                {"label": "K线实体<=2.6ATR", "met": body_ok, "current": self._fmt_num(body), "target": f"<= {self._fmt_num(2.6 * atr30 if atr30 else None)}"},
                {"label": "4h 多头动量与逆势门控", "met": bool(macd4_hist is not None and macd4_hist > 0 and rsi4 is not None and rsi4 < 59.0 and long_bear_ok), "current": f"MACD={self._fmt_num(macd4_hist, 3)} RSI={self._fmt_num(rsi4, 1)}", "target": "MACD>0 & RSI<59 & 非强空"},
                {"label": "30m 收阳反弹(需叠加S/R位)", "met": close_px > open_px, "current": f"${close_px:.2f} vs ${open_px:.2f}", "target": "close > open (S/R-Flip)"},
            ]
            bear_4h_ok = bool(
                (e20_4 is not None and e50_4 is not None and e20_4 < e50_4)
                or (macd4_hist is not None and macd4_hist < 0)
            )
            short_sr_macro_ok = bool(
                macd4_hist is not None and macd4_hist < 0
                and rsi4 is not None and rsi4 > 39.0
                and ((not strong_bull_macro) or rsi4 >= 64.0)
            )
            short_bo_macro_ok = bool(bear_4h_ok and rsi4 is not None and rsi4 > 35.0)
            short_bo_ok = (
                is_trend
                and short_bo_macro_ok
                and chan_lo is not None
                and close_px < chan_lo
                and close_px < open_px
                and (vol_ratio or 1.0) >= 1.15
                and e20_30 is not None and e50_30 is not None and e20_30 < e50_30
                and e20_1 is not None and e50_1 is not None and e20_1 < e50_1
            )
            short_conds = [
                {"label": "时段过滤", "met": not blocked, "current": session_label, "target": "非周末/非盘后"},
                {"label": "4h 趋势态", "met": is_trend, "current": f"ADX={self._fmt_num(adx4, 1)} 距={spread_atr:.2f}ATR", "target": "非chop且ADX>=24或距>=1.2"},
                {"label": "止损宽度<=8.5%", "met": stop_width_ok, "current": f"{stop_width_pct:.2f}%" if stop_width_pct is not None else "-", "target": f"{sl_mult_f:.2f}*eff_atr/close <= 8.5%"},
                {"label": "K线实体<=2.6ATR", "met": body_ok, "current": self._fmt_num(body), "target": f"<= {self._fmt_num(2.6 * atr30 if atr30 else None)}"},
                {"label": "4h 空头动量(SR/bo30)", "met": bool(short_sr_macro_ok or short_bo_macro_ok), "current": f"MACD={self._fmt_num(macd4_hist, 3)} RSI={self._fmt_num(rsi4, 1)}", "target": "SR:MACD<0&RSI>39 | bo30:空&RSI>35"},
                {"label": "30m 收阴或bo30破位", "met": bool(close_px < open_px or short_bo_ok), "current": f"${close_px:.2f} (bo30<{self._fmt_num(chan_lo)})", "target": "S/R-Flip收阴 或 bo30空头破位"},
            ]
            l_met = sum(1 for c in long_conds if c["met"])
            s_met = sum(1 for c in short_conds if c["met"])
            payload["long_conditions"] = long_conds
            payload["short_conditions"] = short_conds
            payload["long_score"] = (l_met, len(long_conds))
            payload["short_score"] = (s_met, len(short_conds))
            payload["notes"].append(f"4h 状态: {regime_txt} (均线距={spread_atr:.2f}ATR)")
            if strong_bear_macro:
                payload["notes"].append("宏观约束: 4h 强空头(ADX>=26), 限制逆势做多")
            elif strong_bull_macro:
                payload["notes"].append("宏观约束: 4h 强多头(ADX>=26), 限制逆势做空")
            sess_tag = "⏸️时段过滤" if blocked else "🟢时段可交易"
            payload["summary_line"] = (
                f"${close_px:.2f} | {regime_txt} | {sess_tag} | 多 {l_met}/{len(long_conds)} · 空 {s_met}/{len(short_conds)}"
            )
            return payload

        if self.config.strategy_name in ("Bear_BounceShort_30m", "BBSS_C1_4hEMA50_Gate"):
            from exbot.guards import to_et_datetime

            t30 = snap.technicals("30m", groups=["trend", "momentum", "volatility"]) or {}
            t1 = snap.technicals("1h", groups=["trend"]) or {}
            t4 = snap.technicals("4h", groups=["trend"]) or {}
            tr30 = t30.get("trend") or {}
            mom30 = t30.get("momentum") or {}
            vol30 = t30.get("volatility") or {}
            tr1 = t1.get("trend") or {}
            tr4 = t4.get("trend") or {}

            ema20_30 = tr30.get("ema20")
            rsi30 = mom30.get("rsi14")
            atr30 = vol30.get("atr14")
            pct_b = (vol30.get("bollinger20") or {}).get("pct_b")
            bbz30 = ((float(pct_b) - 0.5) * 4.0) if pct_b is not None else None
            kcz30 = (
                (close_px - float(ema20_30)) / float(atr30)
                if (ema20_30 is not None and atr30 is not None and float(atr30) > 0)
                else None
            )
            e20_1, e50_1 = tr1.get("ema20"), tr1.get("ema50")
            e20_4, e50_4 = tr4.get("ema20"), tr4.get("ema50")

            is_4h_bear = bool(e20_4 is not None and e50_4 is not None and float(e20_4) < float(e50_4))
            is_1h_bear = bool(e20_1 is not None and e50_1 is not None and float(e20_1) < float(e50_1))
            dt_et = to_et_datetime(ts_ms)
            weekend_blocked = dt_et.weekday() == 5 or (dt_et.weekday() == 6 and dt_et.hour < 20)
            in_us_cash = 10 <= dt_et.hour < 18

            bars30 = snap.bars("30m", limit=26)
            prev_lo24 = float(min(b.low for b in bars30[-25:-1])) if len(bars30) >= 25 else None
            p1_ok = bool(
                prev_lo24 is not None
                and atr30 is not None and float(atr30) > 0
                and ema20_30 is not None
                and float(latest_bar.low) < prev_lo24
                and close_px > prev_lo24
                and close_px > open_px
                and (close_px - open_px) <= 1.4 * float(atr30)
                and close_px < float(ema20_30)
            )
            rng = max(float(latest_bar.high) - float(latest_bar.low), 1e-9)
            up_wick = (float(latest_bar.high) - max(open_px, close_px)) / rng
            p2_ok = bool(
                in_us_cash
                and is_4h_bear
                and float(e20_4) <= close_px < float(e50_4)
                and (
                    (bbz30 is not None and bbz30 > 1.35)
                    or (kcz30 is not None and kcz30 > 1.35)
                    or (rsi30 is not None and float(rsi30) > 62.0)
                )
                and (close_px < open_px or up_wick >= 0.30)
            )

            payload["metrics"] = {
                "30m": {"ema20": ema20_30, "rsi14": rsi30, "atr14": atr30, "bbz": bbz30, "kcz": kcz30},
                "1h": {"ema20": e20_1, "ema50": e50_1},
                "4h": {"ema20": e20_4, "ema50": e50_4},
                "prev_lo24": prev_lo24,
            }
            short_conds = [
                {"label": "非周末流动性过滤", "met": not weekend_blocked, "current": dt_et.strftime("%a %H:%M ET"), "target": "非周六/周日<20ET"},
                {"label": "4h 空头总闸", "met": is_4h_bear, "current": f"E20={self._fmt_num(e20_4)}/E50={self._fmt_num(e50_4)}", "target": "4h E20 < E50"},
                {"label": "1h 空头共振(加分)", "met": is_1h_bear, "current": f"E20={self._fmt_num(e20_1)}/E50={self._fmt_num(e50_1)}", "target": "1h E20 < E50"},
                {"label": "P1: 24bar假跌破弱阳陷阱", "met": p1_ok, "current": f"low={float(latest_bar.low):.2f} vs lo24={self._fmt_num(prev_lo24)}", "target": "刺破收回+弱阳压EMA20下"},
                {"label": "P2: 美盘4h供给带超买拒收", "met": p2_ok, "current": f"BBz={self._fmt_num(bbz30)} RSI={self._fmt_num(rsi30, 1)}", "target": "10-18ET & 4h带内超买拒收"},
            ]
            s_met = sum(1 for c in short_conds if c["met"])
            payload["long_conditions"] = []
            payload["short_conditions"] = short_conds
            payload["long_score"] = (0, 0)
            payload["short_score"] = (s_met, len(short_conds))
            gate_txt = "4h空头(允许做空)" if is_4h_bear else "4h非空头(观望)"
            payload["notes"].append(f"纯空熊市特种兵 | {gate_txt}")

            if self.config.strategy_name == "BBSS_C1_4hEMA50_Gate":
                # v4.3 P0-2: 时标不变 4h EMA50 熊转牛结构门控（只读快照，供信号视图展示拦截原因）
                from strategies.soxl_bear_short_c1 import extract_causal_4h_state

                st4 = extract_causal_4h_state(snap)
                if st4 is not None:
                    gate_blocked = bool(st4["above_50_consec"] and st4["ema20_rising"])
                    short_conds.insert(
                        0,
                        {
                            "label": "C1门控: 4h未熊转牛",
                            "met": not gate_blocked,
                            "current": (
                                f"4hEMA50={float(st4['ema50_4h']):.2f} | "
                                f"连续{int(st4['eff_consec'])}bar站上={st4['above_50_consec']} | "
                                f"EMA{int(st4['eff_ema_fast'])}上翘={st4['ema20_rising']}"
                            ),
                            "target": "未连续站上EMA50，或EMA20未上翘",
                        },
                    )
                    s_met = sum(1 for c in short_conds if c["met"])
                    payload["short_score"] = (s_met, len(short_conds))
                    payload["metrics"]["c1_gate"] = {
                        "density_scale": st4["density_scale"],
                        "eff_ema_fast": st4["eff_ema_fast"],
                        "eff_ema_slow": st4["eff_ema_slow"],
                        "eff_consec": st4["eff_consec"],
                        "above_50_consec": st4["above_50_consec"],
                        "ema20_rising": st4["ema20_rising"],
                        "blocked": gate_blocked,
                    }
                    payload["notes"].append(
                        f"C1 密度缩放 {st4['density_scale']}x → 4h EMA{st4['eff_ema_fast']}/EMA{st4['eff_ema_slow']} "
                        f"(consec={st4['eff_consec']})｜熊转牛拦截: {'是 (禁止新空单)' if gate_blocked else '否'}"
                    )
                    gate_txt = (
                        "C1门控拦截新空单"
                        if gate_blocked
                        else ("4h空头(允许做空)" if is_4h_bear else "4h非空头(观望)")
                    )
            payload["summary_line"] = f"${close_px:.2f} | {gate_txt} | 空 {s_met}/{len(short_conds)}"
            return payload

        # Generic fallback for other strategies
        t_exec = snap.technicals(self.exec_timeframe, groups=["trend", "momentum", "volatility", "volume"]) or {}
        t4 = snap.technicals("4h", groups=["trend", "momentum", "volatility"]) or {}
        tr4 = t4.get("trend") or {}
        mom4 = t4.get("momentum") or {}
        vol4 = t4.get("volatility") or {}
        e20_4 = tr4.get("ema20")
        e50_4 = tr4.get("ema50")
        atr_4h = vol4.get("atr14")
        adx4 = (tr4.get("adx14") or {}).get("adx")
        rsi4 = mom4.get("rsi14")
        rsi_exec = (t_exec.get("momentum") or {}).get("rsi14")
        atr_exec = (t_exec.get("volatility") or {}).get("atr14")
        spread_atr = (
            abs(e20_4 - e50_4) / atr_4h
            if (e20_4 is not None and e50_4 is not None and atr_4h and atr_4h > 0)
            else None
        )
        payload["metrics"] = {
            self.exec_timeframe: {"rsi14": rsi_exec, "atr14": atr_exec},
            "4h": {"ema20": e20_4, "ema50": e50_4, "adx14": adx4, "rsi14": rsi4, "atr14": atr_4h},
        }
        regime_txt = "趋势态" if (adx4 is not None and adx4 >= 22.0) else "震荡/过渡态"
        if spread_atr is not None:
            regime_txt += f" (均线距={spread_atr:.2f}ATR)"
        payload["notes"].append(f"4h 状态: {regime_txt}")
        sess_tag = "⏸️时段过滤" if blocked else "🟢时段可交易"
        payload["summary_line"] = f"${close_px:.2f} | {regime_txt} | {sess_tag}"
        return payload

    @staticmethod
    def _resolve_exchange_time_offset_ms(runner: Any) -> int:
        """Read calibrated exchange clock offset (ms) from backend/adapter/ccxt options (P1-09)."""
        backend = getattr(runner, "backend", None)
        candidates = (
            backend,
            getattr(backend, "adapter", None),
            getattr(backend, "exchange", None),
            getattr(getattr(backend, "adapter", None), "exchange", None),
            getattr(getattr(backend, "adapter", None), "_exchange", None),
        )
        for obj in candidates:
            if obj is None:
                continue
            for attr in ("time_offset_ms", "time_difference_ms"):
                raw = getattr(obj, attr, None)
                if raw is not None:
                    try:
                        return int(raw)
                    except (TypeError, ValueError):
                        continue
            opts = getattr(obj, "options", None)
            if isinstance(opts, Mapping) and opts.get("timeDifference") is not None:
                try:
                    return int(opts["timeDifference"])
                except (TypeError, ValueError):
                    continue
        return 0

    @staticmethod
    def _compute_bar_close_window(
        now_ms: int,
        exec_tf_ms: int,
        *,
        clock_offset_ms: int = 0,
    ) -> Tuple[int, int, int, int]:
        """使用交易所时钟偏移校准 K 线收线桶切点（P0-3）。

        返回 ``(aligned_now_ms, cur_bucket_ts, expected_closed_bar_ts, elapsed_since_close_ms)``：
        - ``aligned_now_ms = int(now_ms) + int(clock_offset_ms)``
        - ``cur_bucket_ts = (aligned_now_ms // exec_tf_ms) * exec_tf_ms``
        - ``expected_closed_bar_ts = cur_bucket_ts - exec_tf_ms``
        - ``elapsed_since_close_ms = aligned_now_ms - cur_bucket_ts``
        """
        aligned_now_ms = int(now_ms) + int(clock_offset_ms)
        tf_ms = max(1, int(exec_tf_ms))
        cur_bucket_ts = (aligned_now_ms // tf_ms) * tf_ms
        expected_closed_bar_ts = cur_bucket_ts - tf_ms
        elapsed_since_close_ms = aligned_now_ms - cur_bucket_ts
        return aligned_now_ms, cur_bucket_ts, expected_closed_bar_ts, elapsed_since_close_ms

    async def refresh_signal_snapshot(
        self,
        runner: Any,
        *,
        now_ms: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """按需拉取最新已收盘 K 线并刷新市场信号快照（只读，不提交下单也不改写扫盘节流状态）。"""
        ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
        bars_by_tf: Dict[str, List[Bar]] = {}
        _time_offset_ms = self._resolve_exchange_time_offset_ms(runner)
        for tf in self._timeframes:
            raw_rows = await self._fetch_ohlcv(runner, tf)
            bars_by_tf[tf] = bars_from_ohlcv_rows(
                raw_rows,
                symbol=self.config.symbol,
                timeframe=tf,
                now_ms=ts_now,
                clock_buffer_ms=self.config.clock_buffer_ms,
                time_offset_ms=_time_offset_ms,
            )
        exec_bars = bars_by_tf.get(self.exec_timeframe, [])
        if not exec_bars:
            return self._last_signal_snapshot
        latest_bar = exec_bars[-1]

        def _compute_sync() -> Dict[str, Any]:
            feed = CausalMarketFeed(
                bars_by_tf=bars_by_tf,
                enable_derivatives=self.config.enable_derivatives,
                enable_funding=False,
            )
            snap = feed.snapshot_for_bar(latest_bar, self.exec_timeframe)
            return self._compute_signal_snapshot(latest_bar, snap)

        self._last_signal_snapshot = await asyncio.to_thread(_compute_sync)
        return self._last_signal_snapshot

    def _make_intent_id(self, bar_ts: int, *, suffix: str = "") -> str:
        acc_slug = re.sub(r"[^a-z0-9_-]+", "", self.config.account_id.lower()) or "default"
        if self.config.strategy_id and self.config.strategy_id != "default":
            strat_slug = re.sub(r"[^a-z0-9_-]+", "", self.config.strategy_id.lower()) or "strat"
        else:
            strat_slug = str(
                self._registry_entry.get("slug")
                or _STRATEGY_SLUGS.get(self.config.strategy_name, "strat")
            )
        sym_slug = re.sub(r"[^a-z0-9]+", "", self.config.symbol.lower()) or "sym"
        base = f"auto-{acc_slug}-{strat_slug}-{sym_slug}-{self.exec_timeframe}-{bar_ts}"
        return f"{base}-{suffix}" if suffix else base

    async def _fetch_ohlcv(
        self,
        runner: Any,
        tf: str,
        *,
        symbol: Optional[str] = None,
        limit: Optional[int] = None,
        now_ms: Optional[int] = None,
    ) -> List[List[Any]]:
        eff_sym = symbol if symbol is not None else self.config.symbol
        eff_limit = int(
            limit
            if limit is not None
            else max(int(self.config.kline_limit), int(self._min_kline_limit))
        )
        use_tbv = bool(self._requires_tbv and eff_sym == self.config.symbol)
        cache_key: Optional[Tuple[str, str, int, int, bool]] = None
        expected_closed_ts: Optional[int] = None
        if self._ohlcv_cache is not None and self._ohlcv_fn is None and now_ms is not None:
            tf_ms = TF_MS.get(tf)
            if tf_ms:
                cur_bucket = (int(now_ms) // tf_ms) * tf_ms
                expected_closed_ts = cur_bucket - tf_ms
                cache_key = (eff_sym, tf, cur_bucket, eff_limit, use_tbv)
                cached = self._ohlcv_cache.get(cache_key)
                if cached is not None:
                    return list(cached)

        rows: Optional[List[List[Any]]] = None
        if self._ohlcv_fn is not None:
            res = self._ohlcv_fn(eff_sym, tf, eff_limit)
            if inspect.isawaitable(res):
                res = await res
            return list(res or [])
        def _filter_supported_kwargs(fn: Any, candidates: Mapping[str, Any]) -> Dict[str, Any]:
            if not candidates:
                return {}
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):
                return {}
            params = sig.parameters
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                return dict(candidates)
            return {k: v for k, v in candidates.items() if k in params}

        if self.config.forbid_spot_ohlcv_fallback is not None:
            eff_forbid_spot = bool(self.config.forbid_spot_ohlcv_fallback)
        else:
            runner_cfg_forbid = getattr(
                getattr(runner, "config", None), "forbid_spot_ohlcv_fallback", None
            )
            if runner_cfg_forbid is not None:
                eff_forbid_spot = bool(runner_cfg_forbid)
            else:
                # P0-07: 合约策略默认 True
                eff_forbid_spot = bool(
                    ":" in eff_sym or self.config.market_type != MarginMode.SPOT
                )

        tbv_degraded = False
        if use_tbv:
            ext_fn = getattr(runner.backend, "fetch_ohlcv_extended", None)
            if callable(ext_fn):
                ext_extra = _filter_supported_kwargs(
                    ext_fn,
                    {
                        "forbid_spot_fallback": eff_forbid_spot,
                        "require_tbv": True,
                    },
                )
                try:
                    rows = list(
                        await ext_fn(
                            eff_sym,
                            timeframe=tf,
                            limit=eff_limit,
                            **ext_extra,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    if "spot_ohlcv_fallback_forbidden" in str(exc):
                        raise
                    tbv_degraded = True
                    logger.warning(
                        "fetch_ohlcv_extended(%s, %s) 失败，回退标准 fetch_ohlcv: %s",
                        eff_sym,
                        tf,
                        exc,
                    )
            else:
                tbv_degraded = True
        if rows is None:
            if use_tbv:
                tbv_degraded = True
            fetch_fn = getattr(runner.backend, "fetch_ohlcv", None)
            if not callable(fetch_fn):
                raise RuntimeError("当前执行后端不支持 fetch_ohlcv，无法运行自动策略扫盘")
            fetch_extra = _filter_supported_kwargs(
                fetch_fn,
                {"forbid_spot_fallback": eff_forbid_spot},
            )
            rows = list(
                await fetch_fn(
                    eff_sym,
                    timeframe=tf,
                    limit=eff_limit,
                    **fetch_extra,
                )
            )
        # AUD-SC-P1-06: When use_tbv=True falls back to standard fetch_ohlcv or returns < 7 columns,
        # never write the degraded frame into self._ohlcv_cache.
        if use_tbv and rows and any((not isinstance(r, (list, tuple)) or len(r) < 7) for r in rows if r):
            tbv_degraded = True
        # 仅当返回数据已包含最新目标收盘 bar 且未发生 TBV 降级时写入共享缓存，防止交易所落盘延迟或缺列数据污染同账号其他策略
        if (
            cache_key is not None
            and self._ohlcv_cache is not None
            and expected_closed_ts is not None
            and rows
            and not tbv_degraded
        ):
            try:
                max_row_ts = max(int(r[0]) for r in rows if r)
            except (TypeError, ValueError, IndexError):
                max_row_ts = -1
            if max_row_ts >= expected_closed_ts:
                if len(self._ohlcv_cache) >= 64:
                    self._ohlcv_cache.clear()
                self._ohlcv_cache[cache_key] = list(rows)
        return rows

    async def _resolve_equity(self, runner: Any) -> Decimal:
        """解析扫盘可用权益，并按 ``max_capital_quote`` 做资金隔离封顶（审计 P2-1）。"""
        _runner_cfg = getattr(runner, "config", None)
        _runner_backend = getattr(runner, "backend", None)
        _runner_shadow_exec = getattr(_runner_cfg, "shadow_execution", None) or self.config.shadow_execution
        if (
            str(_runner_shadow_exec).strip().lower() == "paper"
            and bool(getattr(_runner_backend, "is_paper_backend", False))
        ):
            _, quote_ccy_p = split_symbol(self.config.symbol)
            ccy_p = quote_ccy_p or "USDT"
            paper_eq: Optional[Decimal] = None
            try:
                fetch_bal = getattr(_runner_backend, "fetch_balance", None)
                if callable(fetch_bal):
                    balances = await fetch_bal(ccy_p)
                    if isinstance(balances, Mapping):
                        bal = balances.get(ccy_p) or balances.get(ccy_p.upper()) or balances.get("USDT")
                        if bal is not None:
                            tot = getattr(bal, "total", None)
                            free = getattr(bal, "free", None)
                            chosen = tot if (tot is not None and tot > ZERO) else free
                            if chosen is not None and chosen > ZERO:
                                paper_eq = Decimal(str(chosen))
            except Exception as exc:  # noqa: BLE001
                logger.warning("PaperBackend 动态权益查询失败，回退 shadow_equity: %s", exc)
            if paper_eq is None or paper_eq <= ZERO:
                paper_eq = (
                    self.config.shadow_equity
                    if self.config.shadow_equity is not None
                    else self.config.equity_fallback
                )
            cap_paper = self.config.max_capital_quote
            if cap_paper is not None and paper_eq > cap_paper:
                paper_eq = cap_paper
            return paper_eq

        if self.config.shadow_equity is not None and (
            self.config.shadow or not self.config.live
        ):
            # 影子/纸面模式：使用配置的固定本金，不读取交易所余额（本金与实盘账户解耦）。
            cap_shadow = self.config.max_capital_quote
            eff_shadow = self.config.shadow_equity
            if cap_shadow is not None and eff_shadow > cap_shadow:
                eff_shadow = cap_shadow
            return eff_shadow
        _, quote_ccy = split_symbol(self.config.symbol)
        ccy = quote_ccy or "USDT"
        equity: Optional[Decimal] = None
        try:
            if self._balance_fn is not None:
                res = self._balance_fn(ccy)
                if inspect.isawaitable(res):
                    res = await res
                if res is not None:
                    val = Decimal(str(res))
                    if not val.is_finite() or val <= ZERO:
                        # AUD-SC-P2-01: balance_fn 显式返回 <= 0 时立即 fail-closed，
                        # 严禁穿透回退到 backend.fetch_balance() 或 equity_fallback。
                        logger.warning(
                            "AUD-SC-P2-01: balance_fn(%s) 返回非正余额 (%s)，fail-closed 返回 0",
                            ccy,
                            val,
                        )
                        return ZERO
                    equity = val
            if equity is None:
                fetch_bal = getattr(runner.backend, "fetch_balance", None)
                if callable(fetch_bal):
                    balances = await fetch_bal(ccy)
                    if isinstance(balances, Mapping):
                        bal = balances.get(ccy) or balances.get(ccy.upper())
                        if bal is not None:
                            tot = getattr(bal, "total", None)
                            free = getattr(bal, "free", None)
                            chosen = tot if (tot is not None and tot > ZERO) else free
                            if chosen is not None and chosen > ZERO:
                                equity = Decimal(str(chosen))
        except Exception as exc:  # noqa: BLE001
            if self.config.live:
                rec_err = getattr(runner, "_record_api_error", None)
                if callable(rec_err):
                    rec_err("scanner_fetch_balance", str(exc))
                raise RuntimeError(f"实盘余额查询失败，禁止回退 equity_fallback: {exc}") from exc
            logger.debug("获取实时余额失败，回退默认值: %s", exc)
        if equity is None or equity <= ZERO:
            if self.config.live:
                msg = f"实盘账户权益无效 ({equity})，禁止回退 equity_fallback (fail-closed)"
                rec_err = getattr(runner, "_record_api_error", None)
                if callable(rec_err):
                    rec_err("scanner_fetch_balance", msg)
                raise RuntimeError(msg)
            equity = self.config.equity_fallback
        cap = self.config.max_capital_quote
        if cap is not None and equity > cap:
            return cap
        return equity

    @staticmethod
    def _warm_prev_rsi(strategy: Any, feed: CausalMarketFeed, prev_bar: Bar, exec_tf: str) -> None:
        snap_prev = feed.snapshot_for_bar(prev_bar, exec_tf)
        if hasattr(strategy, "_prev_rsi_30m"):
            t30 = snap_prev.technicals("30m", groups=["momentum"])
            strategy._prev_rsi_30m = ((t30 or {}).get("momentum") or {}).get("rsi14")
        if hasattr(strategy, "_prev_rsi_1h"):
            t1 = snap_prev.technicals("1h", groups=["momentum"])
            strategy._prev_rsi_1h = ((t1 or {}).get("momentum") or {}).get("rsi14")
        if hasattr(strategy, "_prev_rsi_4h"):
            t4 = snap_prev.technicals("4h", groups=["momentum"])
            strategy._prev_rsi_4h = ((t4 or {}).get("momentum") or {}).get("rsi14")

    async def _resolve_maker_entry_price(
        self,
        runner: Any,
        *,
        direction: TradeDirection,
        signal_close: Decimal,
        precision: MarketPrecision,
    ) -> Decimal:
        entry_px = quantize_to_step(signal_close, precision.price_tick)
        fetch_ticker = getattr(getattr(runner, "backend", None), "fetch_ticker", None)
        if not callable(fetch_ticker):
            return entry_px
        try:
            ticker = await fetch_ticker(self.config.symbol)
        except Exception:  # noqa: BLE001
            return entry_px
        tick = precision.price_tick
        if direction == TradeDirection.LONG:
            ask = getattr(ticker, "ask", None)
            if ask is not None and ask > ZERO:
                maker_cap = quantize_to_step(ask - tick, tick)
                if maker_cap > ZERO:
                    entry_px = min(entry_px, maker_cap)
        else:
            bid = getattr(ticker, "bid", None)
            if bid is not None and bid > ZERO:
                maker_floor = quantize_to_step(bid + tick, tick)
                if maker_floor > ZERO:
                    entry_px = max(entry_px, maker_floor)
        return entry_px

    def _build_intent_from_plan(
        self,
        *,
        intent_id: str,
        plan: Any,
        entry_bar: Bar,
        precision: MarketPrecision,
        equity: Decimal,
        runner: Any,
        now_ms: int,
        entry_price_override: Optional[Decimal] = None,
        leverage_override: Optional[Decimal] = None,
        notional_override: Optional[Decimal] = None,
        collapse_tp_override: bool = False,
    ) -> Optional[TradeIntent]:
        direction = TradeDirection.LONG if plan.side is Side.BUY else TradeDirection.SHORT
        raw_entry = entry_price_override if entry_price_override is not None else entry_bar.close
        entry_px = quantize_to_step(raw_entry, precision.price_tick)
        sl_px = quantize_to_step(plan.hard_sl, precision.price_tick)
        if entry_px <= ZERO or sl_px <= ZERO:
            return None
        if direction == TradeDirection.LONG and sl_px >= entry_px:
            return None
        if direction == TradeDirection.SHORT and sl_px <= entry_px:
            return None

        plan_lev = getattr(plan.sizing, "target_leverage", Decimal("1")) or Decimal("1")
        if leverage_override is not None and leverage_override > ZERO:
            plan_lev = leverage_override
        notional_lev = min(plan_lev, runner.policy.max_leverage)
        eff_lev = min(max(plan_lev, Decimal("1")), runner.policy.max_leverage)
        policy_max_notional = quantize_to_step(equity * runner.policy.max_leverage, Decimal("0.01"))
        if notional_override is not None and notional_override > ZERO:
            # AUD-SC-P1-08: Use explicit notional_override directly (quantized) capped only by
            # hard policy max_leverage (not equity * 4-decimal-truncated effective_leverage).
            max_notional = min(
                quantize_to_step(notional_override, Decimal("0.01")),
                policy_max_notional,
            )
        else:
            max_notional = quantize_to_step(equity * notional_lev, Decimal("0.01"))
        if max_notional <= ZERO:
            # AUD-SC-P2-02: max_notional <= 0 时 fail-closed 跳过开仓，移除 30.00 USDT 硬编码兜底
            logger.warning(
                "AUD-SC-P2-02: max_notional <= 0 (%s, equity=%s, notional_override=%s)，跳过开仓",
                max_notional,
                equity,
                notional_override,
            )
            return None

        stop_dist_pct = abs(entry_px - sl_px) / entry_px
        risk_budget = (
            runner.policy.effective_single_risk_quote(equity)
            if callable(getattr(runner.policy, "effective_single_risk_quote", None))
            else runner.policy.max_single_risk_quote
        )
        risk_notional = (
            risk_budget / stop_dist_pct
            if stop_dist_pct > ZERO
            else max_notional
        )
        est_notional = min(max_notional, risk_notional)

        tps: List[TakeProfitTarget] = []
        tp1_frac = getattr(plan, "tp1_frac", ZERO) or ZERO
        tp1_raw = getattr(plan, "tp1_price", None)
        tp2_raw = getattr(plan, "tp2_price", None)

        def _valid_tp(px: Decimal) -> bool:
            if px <= ZERO:
                return False
            return px > entry_px if direction == TradeDirection.LONG else px < entry_px

        disable_split = bool(collapse_tp_override) or (equity < Decimal("50"))
        if not disable_split and ZERO < tp1_frac < ONE:
            min_leg = precision.min_notional or Decimal("5")
            cs = precision.contract_size or Decimal("1")
            est_qty = floor_to_step(
                est_notional / (entry_px * cs),
                precision.amount_step,
            )
            leg1_qty = floor_to_step(est_qty * tp1_frac, precision.amount_step)
            leg2_qty = est_qty - leg1_qty
            tp1_ref_px = (
                min(entry_px, tp1_raw)
                if (direction == TradeDirection.SHORT and tp1_raw is not None and tp1_raw > ZERO)
                else entry_px
            )
            tp2_ref_px = (
                min(entry_px, tp2_raw)
                if (direction == TradeDirection.SHORT and tp2_raw is not None and tp2_raw > ZERO)
                else entry_px
            )
            if (
                est_notional * tp1_frac < min_leg
                or est_notional * (ONE - tp1_frac) < min_leg
                or leg1_qty * tp1_ref_px * cs < min_leg
                or leg2_qty * tp2_ref_px * cs < min_leg
                or leg1_qty < precision.min_amount
                or leg2_qty < precision.min_amount
            ):
                disable_split = True

        if disable_split:
            single_raw = tp2_raw if tp2_raw is not None else tp1_raw
            if single_raw is not None:
                q_single = quantize_to_step(single_raw, precision.price_tick)
                if _valid_tp(q_single):
                    tps.append(TakeProfitTarget(price=q_single, ratio=ONE))
                elif tp2_raw is not None and tp1_raw is not None:
                    q_alt = quantize_to_step(tp1_raw, precision.price_tick)
                    if _valid_tp(q_alt):
                        tps.append(TakeProfitTarget(price=q_alt, ratio=ONE))
        elif tp1_raw is not None and ZERO < tp1_frac <= ONE:
            q_tp1 = quantize_to_step(tp1_raw, precision.price_tick)
            if _valid_tp(q_tp1):
                tps.append(TakeProfitTarget(price=q_tp1, ratio=tp1_frac))
                rem = ONE - tp1_frac
                if tp2_raw is not None and rem > ZERO:
                    q_tp2 = quantize_to_step(tp2_raw, precision.price_tick)
                    if _valid_tp(q_tp2):
                        tps.append(TakeProfitTarget(price=q_tp2, ratio=rem))
        elif tp2_raw is not None:
            q_tp2 = quantize_to_step(tp2_raw, precision.price_tick)
            if _valid_tp(q_tp2):
                tps.append(TakeProfitTarget(price=q_tp2, ratio=ONE))

        ttl_ms = self.config.entry_ttl_ms or TF_MS[self.exec_timeframe]
        reasons = ",".join(getattr(plan.sizing, "conviction_reasons", ()) or ())
        score = float(getattr(plan.sizing, "conviction_score", 0.0) or 0.0)
        thesis = f"[{self.config.strategy_name}] bar={entry_bar.ts} score={score:.2f} {reasons}".strip()

        plan_meta = getattr(plan, "meta", None)
        if isinstance(plan_meta, Mapping) and plan_meta.get("disable_trailing_stop"):
            trail_dist_mult = None
            trail_act_mult = None
        else:
            if isinstance(plan_meta, Mapping) and plan_meta.get("disable_trail_activation"):
                trail_act_mult = None
            else:
                trail_act_mult = self.config.trailing_activation_atr_mult
                if trail_act_mult is None:
                    if isinstance(plan_meta, Mapping) and plan_meta.get("trail_act_atr_mult") is not None:
                        trail_act_mult = Decimal(str(plan_meta["trail_act_atr_mult"]))
                    elif "trailing_activation_atr_mult" in self._registry_entry:
                        trail_act_mult = self._registry_entry.get("trailing_activation_atr_mult")
                    else:
                        trail_act_mult = _STRATEGY_TRAIL_ACTIVATION_ATR_MULT.get(self.config.strategy_name)

            trail_dist_mult = self.config.trailing_atr_mult
            if isinstance(plan_meta, Mapping) and "trail_dist_atr_mult" in plan_meta:
                raw_td = plan_meta["trail_dist_atr_mult"]
                trail_dist_mult = Decimal(str(raw_td)) if raw_td is not None else None

        return TradeIntent(
            intent_id=intent_id,
            exchange=self.config.exchange,
            symbol=self.config.symbol,
            market_type=self.config.market_type,
            direction=direction,
            execution_mode=self.config.execution_mode,
            entry_price=entry_px,
            stop_loss=sl_px,
            take_profits=tuple(tps),
            risk_budget_quote=risk_budget,
            max_notional_quote=max_notional,
            leverage=eff_lev,
            trailing_atr_mult=trail_dist_mult,
            trailing_activation_atr_mult=trail_act_mult,
            expires_at_ms=now_ms + ttl_ms,
            max_hold_ms=self.config.max_hold_ms,
            thesis=thesis,
            macro_regime=self.config.macro_regime,
            dry_run=not self.config.live,
            account_id=self.config.account_id,
            strategy_id=self.config.strategy_id,
        )

    def _resolve_open_strategy_position(
        self,
        runner: Any,
        strat_key: str,
    ) -> Tuple[Optional[Any], Optional[str]]:
        """Resolve current open position and active intent_id for ``(symbol, strategy_id)`` (P0-1)."""
        from .regime_bridge import canonical_strategy_id

        canon_sid = canonical_strategy_id(strat_key)
        active_intent_id: Optional[str] = None
        active_rec: Optional[Any] = None

        store = getattr(runner, "store", None)
        list_non_term = getattr(store, "list_non_terminal_intents", None)
        if callable(list_non_term):
            try:
                recs = list_non_term()
            except Exception:  # noqa: BLE001
                recs = []
            target_dry_run = not self.config.live
            for rec in recs or ():
                intent = getattr(rec, "intent", None)
                if intent is None:
                    continue
                rec_dry = getattr(rec, "dry_run", None)
                if rec_dry is None:
                    rec_dry = getattr(intent, "dry_run", None)
                if rec_dry is not None and bool(rec_dry) != target_dry_run:
                    continue
                if getattr(intent, "symbol", None) != self.config.symbol:
                    continue
                if getattr(intent, "account_id", "default") != self.config.account_id:
                    continue
                rec_sid = canonical_strategy_id(getattr(intent, "strategy_id", "default"))
                if rec_sid == canon_sid or getattr(intent, "strategy_id", "") == strat_key:
                    active_rec = rec
                    active_intent_id = getattr(rec, "intent_id", None)
                    break

        if self.virtual_ledger is not None:
            pos = self.virtual_ledger.get_position(canon_sid, symbol=self.config.symbol)
            if pos is not None and pos.is_open:
                iid = pos.intent_id or active_intent_id
                return pos, iid
            # P0-AUD-2: Even when virtual_ledger shows flat, never ignore a non-terminal
            # intent (e.g. CLOSING / ACTIVE / SUBMITTED) still in flight in runner.store.
            if active_rec is None:
                return None, None

        if active_rec is not None:
            intent = active_rec.intent
            rec_status = getattr(active_rec, "status", None)
            filled = Decimal(str(getattr(active_rec, "filled_qty", "0") or "0"))
            if (
                filled > ZERO
                or rec_status in (
                    IntentStatus.ACTIVE,
                    IntentStatus.CLOSING,
                    IntentStatus.ENTERING,
                    IntentStatus.PAUSED,
                    IntentStatus.PENDING,
                    IntentStatus.VALIDATED,
                )
            ):
                is_long = getattr(intent, "direction", None) == TradeDirection.LONG
                signed_qty = filled if is_long else -filled
                if signed_qty == ZERO:
                    signed_qty = ONE if is_long else -ONE
                entry_px = Decimal(
                    str(
                        getattr(active_rec, "avg_entry_price", None)
                        or getattr(intent, "entry_price", ZERO)
                        or ZERO
                    )
                )
                sl_px = getattr(intent, "stop_loss", None)
                rec_updated_ts = int(getattr(active_rec, "updated_ts_ms", 0) or 0)
                rec_opened_ts = int(
                    getattr(active_rec, "created_ts_ms", 0)
                    or rec_updated_ts
                    or 0
                )
                pos_ns = SimpleNamespace(
                    strategy_id=canon_sid,
                    symbol=self.config.symbol,
                    qty=signed_qty,
                    side="long" if is_long else "short",
                    is_open=True,
                    entry_price=entry_px,
                    hard_sl=sl_px,
                    intent_id=active_intent_id,
                    intent_status=rec_status,
                    updated_ts_ms=rec_updated_ts,
                    opened_ts_ms=rec_opened_ts,
                )
                return pos_ns, active_intent_id
        return None, None

    def _set_data_degradation_reason(
        self,
        strat_key: str,
        reason: str,
        degraded: bool,
        *,
        now_ms: int,
    ) -> None:
        """Track per-(strategy_id, reason) data degradation and sync aggregate state to regime_bridge."""
        from .regime_bridge import canonical_strategy_id

        canon = canonical_strategy_id(strat_key)
        reasons = self._data_degradation_reasons.setdefault(canon, set())
        if degraded:
            reasons.add(reason)
        else:
            reasons.discard(reason)
        still_degraded = bool(reasons)
        if self.regime_bridge is not None and callable(
            getattr(self.regime_bridge, "mark_strategy_degraded", None)
        ):
            self.regime_bridge.mark_strategy_degraded(
                canon,
                still_degraded,
                ledger=self.virtual_ledger,
                symbol=self.config.symbol,
                as_of_ts=now_ms,
            )

    def _is_bridge_data_degraded(self, strat_key: str) -> bool:
        """Return True iff this data-mandatory strategy (TBV/funding/ref_bars) is marked data-degraded."""
        has_data_req = (
            self._fail_closed_no_tbv
            or self._fail_closed_no_funding
            or self._fail_closed_no_ref_bars
        )
        if not has_data_req or self.regime_bridge is None:
            return False
        from .regime_bridge import canonical_strategy_id

        canon = canonical_strategy_id(strat_key)
        if self._data_degradation_reasons.get(canon):
            return True
        fn = getattr(self.regime_bridge, "is_strategy_degraded", None)
        if callable(fn):
            return bool(fn(strat_key))
        deg = getattr(self.regime_bridge, "degraded_strategies", None)
        if deg is None:
            deg = getattr(self.regime_bridge, "_degraded_strategies", ())
        return canon in set(deg or ())

    def _resolve_last_exit_ts(self, runner: Any) -> Optional[int]:
        """按 ``(account_id, strategy_id, symbol, dry_run)`` 解析最近平仓时间戳用于冷却期过滤（P2-05 / AUD-SC-P1-03）。"""
        from .regime_bridge import canonical_strategy_id

        last_ts = self._last_exit_bar_ts
        target_dry_run = not self.config.live
        canon_cfg_sid = canonical_strategy_id(self.config.strategy_id)
        store = getattr(runner, "store", None)
        list_fn = getattr(store, "list_intents", None)
        if callable(list_fn):
            try:
                closed_recs = list_fn(
                    status=IntentStatus.CLOSED,
                    account_id=self.config.account_id,
                )
            except TypeError:
                try:
                    closed_recs = list_fn(status=IntentStatus.CLOSED)
                except Exception:  # noqa: BLE001
                    closed_recs = []
            except Exception:  # noqa: BLE001
                closed_recs = []
            for rec in closed_recs:
                rec_acc = getattr(rec, "account_id", "default") or "default"
                if rec_acc != self.config.account_id:
                    continue
                intent = getattr(rec, "intent", None)
                rec_dry = getattr(rec, "dry_run", None)
                if rec_dry is None and intent is not None:
                    rec_dry = getattr(intent, "dry_run", None)
                if rec_dry is not None and bool(rec_dry) != target_dry_run:
                    continue
                rec_strat = getattr(rec, "strategy_id", None)
                if rec_strat is None and intent is not None:
                    rec_strat = getattr(intent, "strategy_id", None)
                if self.config.strategy_id != "default":
                    if rec_strat is None:
                        continue
                    if (
                        rec_strat != self.config.strategy_id
                        and canonical_strategy_id(str(rec_strat)) != canon_cfg_sid
                    ):
                        continue
                else:
                    if rec_strat not in (None, "default"):
                        continue
                if getattr(intent, "symbol", None) != self.config.symbol:
                    continue
                upd = getattr(rec, "updated_ts_ms", None)
                if isinstance(upd, int) and upd > 0:
                    last_ts = upd if last_ts is None else max(last_ts, upd)
        if last_ts is not None:
            self._last_exit_bar_ts = last_ts
        return last_ts

    def _resolve_last_orb_date(self, runner: Any) -> Optional[Any]:
        """按 ``(account_id, strategy_id, symbol)`` 解析最近一次已提交/成交/平仓 ORB 意向的美东交易日（P0-1 防同日重复入场）。"""
        from .guards import to_et_datetime
        from .regime_bridge import canonical_strategy_id

        last_dt = self._last_orb_date
        store = getattr(runner, "store", None)
        list_fn = getattr(store, "list_intents", None)
        if callable(list_fn):
            try:
                recs = list_fn(account_id=self.config.account_id)
            except TypeError:
                try:
                    recs = list_fn()
                except Exception:  # noqa: BLE001
                    recs = []
            except Exception:  # noqa: BLE001
                recs = []

            canon_cfg = canonical_strategy_id(self.config.strategy_id or self.config.strategy_name)
            counted_statuses = {
                IntentStatus.PENDING,
                IntentStatus.VALIDATED,
                IntentStatus.ENTERING,
                IntentStatus.ACTIVE,
                IntentStatus.PAUSED,
                IntentStatus.CLOSING,
                IntentStatus.CLOSED,
            }
            for rec in recs or ():
                rec_acc = getattr(rec, "account_id", "default") or "default"
                if rec_acc != self.config.account_id:
                    continue
                intent = getattr(rec, "intent", None)
                if getattr(intent, "symbol", None) != self.config.symbol:
                    continue
                rec_strat = getattr(rec, "strategy_id", None) or getattr(intent, "strategy_id", None)
                if self.config.strategy_id != "default":
                    if rec_strat != self.config.strategy_id and canonical_strategy_id(rec_strat or "") != canon_cfg:
                        continue
                elif rec_strat not in (None, "default"):
                    continue

                rec_status = getattr(rec, "status", None)
                filled_qty = Decimal(str(getattr(rec, "filled_qty", "0") or "0"))
                if rec_status not in counted_statuses and filled_qty <= ZERO:
                    continue

                # Prefer the bar timestamp embedded in auto intent_id (exact entry bar US ET date);
                # fallback to created_ts_ms (never updated_ts_ms, so a next-day close won't block today's ORB).
                bar_ts_ms: Optional[int] = None
                iid = str(getattr(rec, "intent_id", "") or "")
                if "-" in iid:
                    tail = iid.rsplit("-", 1)[-1]
                    if tail.isdigit():
                        val = int(tail)
                        if val >= 1_000_000_000_000:
                            bar_ts_ms = val
                ts_ms = bar_ts_ms or getattr(rec, "created_ts_ms", None)
                if isinstance(ts_ms, int) and ts_ms > 0:
                    et_day = to_et_datetime(ts_ms).date()
                    if last_dt is None or et_day > last_dt:
                        last_dt = et_day
        if last_dt is not None:
            self._last_orb_date = last_dt
        return last_dt

    async def scan_and_submit(
        self,
        runner: Any,
        *,
        now_ms: int,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
    ) -> ScanResult:
        """执行一次节流扫盘，如有新信号则自动提交 ``TradeIntent``。"""
        base_kw = {
            "strategy_name": self.config.strategy_name,
            "symbol": self.config.symbol,
            "exec_timeframe": self.exec_timeframe,
        }

        latest_bar: Optional[Bar] = None
        eval_regime: Optional[str] = None
        eval_weight: Optional[float] = None
        eval_leverage: Optional[float] = None

        def _finish(res: ScanResult) -> ScanResult:
            return self._finalize_scan_result(
                res,
                now_ms=now_ms,
                runner=runner,
                latest_bar=latest_bar,
                regime_at_eval=eval_regime,
                weight_at_eval=eval_weight,
                leverage_at_eval=eval_leverage,
            )

        if not self.enabled:
            return _finish(ScanResult(status="disabled", **base_kw))
        if getattr(runner, "paused", False):
            return _finish(ScanResult(status="paused", **base_kw))
        if getattr(runner.policy, "kill_switch", False):
            return _finish(ScanResult(status="kill_switch", **base_kw))

        # v3.2 Live Regime Bridge gate (Gate G5: DRAINING/OFF strategies cannot open new entries)
        strat_key = (
            self.config.strategy_id
            if self.config.strategy_id != "default"
            else self.config.strategy_name
        )
        if self.regime_bridge is not None:
            fresh_daily_bars = None
            from datetime import datetime as _dt, timezone as _tz
            from .regime_bridge import stitch_closed_daily_bars as _stitch_1d

            utc_day = _dt.fromtimestamp(now_ms / 1000.0, tz=_tz.utc).strftime("%Y-%m-%d")
            snap_cur = getattr(self.regime_bridge, "snapshot", None)
            router_missing = getattr(self.regime_bridge, "_router", None) is None
            needs_refresh = (
                snap_cur is None
                or getattr(snap_cur, "utc_date", None) != utc_day
                or router_missing
            )
            if needs_refresh and self.daily_bars_provider is not None:
                try:
                    sig_p = inspect.signature(self.daily_bars_provider)
                    raw_res = (
                        self.daily_bars_provider()
                        if len(sig_p.parameters) == 0
                        else self.daily_bars_provider(now_ms)
                    )
                    if inspect.isawaitable(raw_res):
                        raw_res = await raw_res
                    fresh_daily_bars = raw_res
                except Exception as exc:  # noqa: BLE001
                    logger.warning("strategy_scanner daily_bars_provider 异常: %s", exc)
            elif (
                needs_refresh
                and getattr(self.regime_bridge, "_daily_bars_provider", None) is None
                and callable(getattr(getattr(runner, "backend", None), "fetch_ohlcv", None))
            ):
                try:
                    raw_1d = await runner.backend.fetch_ohlcv(
                        self.config.symbol, timeframe="1d", limit=1000
                    )
                    if raw_1d:
                        stitched_1d = _stitch_1d(
                            getattr(self.regime_bridge, "_history_bars", ()),
                            raw_1d,
                            now_ms=now_ms,
                        )
                        if stitched_1d:
                            fresh_daily_bars = stitched_1d
                except Exception:  # noqa: BLE001
                    fresh_daily_bars = None
            snap_new = self.regime_bridge.refresh_if_due(now_ms, daily_bars=fresh_daily_bars)
            if snap_new is not None and getattr(snap_new, "regime", None) is not None:
                eval_regime = str(getattr(snap_new.regime, "value", snap_new.regime))
            if (
                getattr(self.regime_bridge, "last_refresh_triggered", False)
                and self.leverage_controller is not None
                and callable(getattr(self.leverage_controller, "update_daily_bars", None))
            ):
                _hist_bars = getattr(self.regime_bridge, "_history_bars", ())
                if _hist_bars:
                    self.leverage_controller.update_daily_bars(_hist_bars)
            if (
                getattr(self.regime_bridge, "last_refresh_triggered", False)
                and getattr(self.regime_bridge, "_router", None) is not None
            ):
                dedup_key = (
                    snap_new.utc_date,
                    getattr(snap_new, "prev_regime", None),
                    snap_new.regime.value,
                )
                if dedup_key != getattr(self.regime_bridge, "_last_notified_regime_key", None):
                    setattr(self.regime_bridge, "_last_notified_regime_key", dedup_key)
                    draining_list: List[str] = []
                    if self.virtual_ledger is not None and hasattr(
                        self.regime_bridge, "sync_lifecycles_to_ledger"
                    ):
                        lcs = self.regime_bridge.sync_lifecycles_to_ledger(self.virtual_ledger, symbol=self.config.symbol)
                        draining_list = [
                            sid for sid, lc in sorted(lcs.items()) if str(lc.value) == "DRAINING"
                        ]
                    lev_tier = None
                    lev_mult = None
                    if self.leverage_controller is not None and hasattr(
                        self.leverage_controller, "to_state_dict"
                    ):
                        ls = self.leverage_controller.to_state_dict()
                        lev_tier = ls.get("dd_tier")
                        ld = ls.get("last_decision") or {}
                        lev_mult = ld.get("leverage_multiplier")
                    mode_tag = self._mode_badge(runner)
                    switched = bool(getattr(snap_new, "regime_switched", False))
                    prev_reg = getattr(snap_new, "prev_regime", None)
                    transition = (
                        f"{prev_reg} -> {snap_new.regime.value}"
                        if (switched and prev_reg)
                        else snap_new.regime.value
                    )
                    ev_type = "regime_switched" if switched else "regime_refreshed"
                    ev_title = (
                        f"{mode_tag} HMM 行情状态切换: {transition}"
                        if switched
                        else f"{mode_tag} HMM 每日 UTC 00:00 状态刷新: {snap_new.regime.value}"
                    )
                    p_bear = float((snap_new.alpha_probs or {}).get("BEAR_CRASH", 0.0))
                    min_diag = getattr(snap_new, "min_diag_A", None)
                    await self._emit_v32_notify(
                        runner,
                        ev_type,
                        ev_title,
                        {
                            "mode": mode_tag,
                            "symbol": self.config.symbol,
                            "utc_date": snap_new.utc_date,
                            "regime": transition,
                            "P_BEAR_CRASH": f"{p_bear:.4f}",
                            "min_diag_A": f"{float(min_diag):.4f}" if min_diag is not None else "-",
                            "active_strategies": ",".join(snap_new.active_strategies) or "NONE",
                            "draining_strategies": ",".join(draining_list) or "NONE",
                            "leverage_tier": lev_tier,
                            "leverage_multiplier": lev_mult,
                        },
                    )
        # D1: Always discover open positions / non-terminal intents regardless of
        # whether the strategy implements evaluate_open_position.
        open_pos, active_intent_id = self._resolve_open_strategy_position(runner, strat_key)
        is_allowed_new_entry: bool = True
        allow_tbv_recovery_probe: bool = False
        # P0-AUD-2: Block new entries / duplicate exits while a CLOSING intent is still in flight
        _in_flight_status = getattr(open_pos, "intent_status", None) if open_pos is not None else None
        if _in_flight_status is None and active_intent_id is not None:
            _store_rec = runner.store.get_intent(active_intent_id)
            _in_flight_status = getattr(_store_rec, "status", None) if _store_rec is not None else None
        if _in_flight_status == IntentStatus.CLOSING:
            await self._emit_audit_scanner_heartbeat(
                runner,
                now_ms=now_ms,
                bar_ts_ms=None,
                is_strategy_active=False,
                signal_generated=False,
                feed_ok=True,
            )
            return _finish(
                ScanResult(
                    status="exit_pending",
                    intent_id=active_intent_id,
                    detail="intent_closing_in_flight",
                    **base_kw,
                )
            )
        # Module 2 (§3.2.2): 统一 L0/L1/L2 入场门控（仅在 open_pos is None 时短路，绝不阻断已有持仓退出与止损维护）
        if open_pos is None:
            gate_fn = getattr(runner, "check_entry_gate", None)
            if callable(gate_fn):
                is_gate_blocked, gate_reason = gate_fn(
                    self.config.symbol,
                    strat_key,
                    fill_role="ENTRY",
                    now_ms=now_ms,
                )
                if is_gate_blocked:
                    await self._emit_audit_scanner_heartbeat(
                        runner,
                        now_ms=now_ms,
                        bar_ts_ms=None,
                        is_strategy_active=False,
                        signal_generated=False,
                        feed_ok=True,
                    )
                    return _finish(
                        ScanResult(
                            status="audit_blocked",
                            detail=str(gate_reason or "entry_gate_blocked"),
                            **base_kw,
                        )
                    )
        if self.regime_bridge is not None:
            is_allowed_new_entry = bool(self.regime_bridge.is_strategy_allowed_new_entry(strat_key))
            # P0-AUD-1: If blocked while flat ONLY because of TBV data degradation, allow
            # lightweight OHLCV fetch so TBV recovery can clear degradation automatically.
            allow_tbv_recovery_probe = bool(
                not is_allowed_new_entry
                and open_pos is None
                and self._is_bridge_data_degraded(strat_key)
            )
            if not is_allowed_new_entry and open_pos is None and not allow_tbv_recovery_probe:
                await self._emit_audit_scanner_heartbeat(
                    runner,
                    now_ms=now_ms,
                    bar_ts_ms=None,
                    is_strategy_active=False,
                    signal_generated=False,
                    feed_ok=True,
                )
                return _finish(
                    ScanResult(
                        status="regime_blocked",
                        detail="strategy_draining_or_off",
                        **base_kw,
                    )
                )

        if self.config.bar_close_align_enabled:
            exec_tf_ms = TF_MS.get(self.exec_timeframe, 3_600_000)
            _align_clock_offset_ms = self._resolve_exchange_time_offset_ms(runner)
            (
                _aligned_now_ms,
                cur_bucket_ts,
                expected_closed_bar_ts,
                elapsed_since_close_ms,
            ) = self._compute_bar_close_window(
                now_ms,
                exec_tf_ms,
                clock_offset_ms=_align_clock_offset_ms,
            )
            if self._last_eval_bar_ts is not None:
                if self._last_eval_bar_ts >= expected_closed_bar_ts:
                    return ScanResult(status="throttled", **base_kw)
                if self._bar_close_retry_bucket_ts != cur_bucket_ts:
                    self._bar_close_retry_bucket_ts = cur_bucket_ts
                    self._bar_close_retry_count = 0
                delay_ms = int(self.config.bar_close_delay_sec * 1000)
                if elapsed_since_close_ms < delay_ms:
                    return ScanResult(status="throttled", **base_kw)
                if self._bar_close_retry_count < self.config.bar_close_max_retries:
                    retry_ms = int(self.config.bar_close_retry_sec * 1000)
                    if (
                        self._last_scan_ts_ms is not None
                        and self._bar_close_retry_count > 0
                        and (now_ms - self._last_scan_ts_ms) < retry_ms
                    ):
                        return ScanResult(status="throttled", **base_kw)
                    self._bar_close_retry_count += 1
                elif (
                    self._last_scan_ts_ms is not None
                    and (now_ms - self._last_scan_ts_ms) < int(self.config.scan_interval_sec * 1000)
                ):
                    return ScanResult(status="throttled", **base_kw)
        elif (
            self._last_scan_ts_ms is not None
            and (now_ms - self._last_scan_ts_ms) < int(self.config.scan_interval_sec * 1000)
        ):
            return ScanResult(status="throttled", **base_kw)

        target_dry_run = not self.config.live
        active_cnt_fn = getattr(runner.store, "active_count", None)
        if callable(active_cnt_fn):
            try:
                cur_open = int(
                    active_cnt_fn(
                        dry_run=target_dry_run,
                        account_id=self.config.account_id,
                    )
                )
            except TypeError:
                cur_open = sum(
                    1
                    for r in runner.store.list_non_terminal_intents()
                    if bool(getattr(r, "dry_run", True)) == target_dry_run
                )
        else:
            cur_open = sum(
                1
                for r in runner.store.list_non_terminal_intents()
                if bool(getattr(r, "dry_run", True)) == target_dry_run
            )
        if cur_open >= runner.policy.max_open_positions and open_pos is None:
            self._last_scan_ts_ms = now_ms
            return _finish(ScanResult(status="max_positions", **base_kw))

        daily_pnl = (
            runner.daily_realized_pnl(now_ms, dry_run=not self.config.live)
            if callable(getattr(runner, "daily_realized_pnl", None))
            else runner.store.total_realized_pnl()
        )
        # Major-5: Resolve equity_quote when max_daily_loss_pct is configured
        eff_daily_cap = runner.policy.max_daily_loss_quote
        if getattr(runner.policy, "max_daily_loss_pct", None) is not None and callable(
            getattr(runner.policy, "effective_daily_loss_quote", None)
        ):
            eq_for_daily: Optional[Decimal] = None
            if self.virtual_ledger is not None:
                try:
                    vl_eq = getattr(self.virtual_ledger, "total_equity", None)
                    if vl_eq is not None and to_decimal(vl_eq) is not None and to_decimal(vl_eq) > ZERO:
                        eq_for_daily = to_decimal(vl_eq)
                except Exception:  # noqa: BLE001
                    eq_for_daily = None
            if eq_for_daily is None:
                try:
                    eq_for_daily = await self._resolve_equity(runner)
                except Exception as exc:  # noqa: BLE001
                    if self.config.live:
                        self._last_scan_ts_ms = now_ms
                        return _finish(
                            ScanResult(
                                status="balance_error",
                                detail=str(exc),
                                **base_kw,
                            )
                        )
                    eq_for_daily = None
            eff_daily_cap = runner.policy.effective_daily_loss_quote(eq_for_daily)
        if daily_pnl <= -eff_daily_cap:
            self._last_scan_ts_ms = now_ms
            return _finish(ScanResult(status="daily_loss_limit", **base_kw))

        self._last_scan_ts_ms = now_ms

        bars_by_tf: Dict[str, List[Bar]] = {}
        try:
            fetched_lists = await asyncio.gather(
                *(self._fetch_ohlcv(runner, tf, now_ms=now_ms) for tf in self._timeframes)
            )
            _time_offset_ms = self._resolve_exchange_time_offset_ms(runner)
            for tf, raw_rows in zip(self._timeframes, fetched_lists):
                bars_by_tf[tf] = bars_from_ohlcv_rows(
                    raw_rows,
                    symbol=self.config.symbol,
                    timeframe=tf,
                    now_ms=now_ms,
                    clock_buffer_ms=self.config.clock_buffer_ms,
                    time_offset_ms=_time_offset_ms,
                )
        except Exception:
            await self._emit_audit_scanner_heartbeat(
                runner,
                now_ms=now_ms,
                bar_ts_ms=None,
                is_strategy_active=True,
                signal_generated=False,
                feed_ok=False,
            )
            raise

        exec_bars = bars_by_tf.get(self.exec_timeframe, [])
        if len(exec_bars) < 2:
            await self._emit_audit_scanner_heartbeat(
                runner,
                now_ms=now_ms,
                bar_ts_ms=exec_bars[-1].ts if exec_bars else None,
                is_strategy_active=True,
                signal_generated=False,
                feed_ok=True,
            )
            return _finish(ScanResult(status="insufficient_bars", **base_kw))

        latest_bar = exec_bars[-1]
        prev_bar = exec_bars[-2]

        # AUD-SC-P1-05: Primary OHLCV staleness guard against now_ms
        _bar_ms = TF_MS.get(self.exec_timeframe, int(self._timeframe_to_sec(self.exec_timeframe) * 1000))
        _max_stale_ms = (
            int(float(self.config.max_ohlcv_staleness_sec) * 1000)
            if self.config.max_ohlcv_staleness_sec is not None
            else int(_bar_ms * 2.5)
        )
        _ohlcv_age_ms = int(now_ms) - int(latest_bar.ts)
        if _ohlcv_age_ms > _max_stale_ms:
            await self._emit_audit_scanner_heartbeat(
                runner,
                now_ms=now_ms,
                bar_ts_ms=latest_bar.ts,
                is_strategy_active=True,
                signal_generated=False,
                feed_ok=False,
            )
            await self._emit_v32_notify(
                runner,
                "data_degraded_skip",
                f"{self._mode_badge(runner)} {strat_key} 主周期 OHLCV 陈旧 ({_ohlcv_age_ms // 1000}s > {_max_stale_ms // 1000}s)，触发 Fail-Closed 降级",
                {
                    "strategy_id": strat_key,
                    "symbol": self.config.symbol,
                    "timeframe": self.exec_timeframe,
                    "bar_ts": latest_bar.ts,
                    "now_ms": now_ms,
                    "age_ms": _ohlcv_age_ms,
                    "max_staleness_ms": _max_stale_ms,
                    "reason": "stale_primary_ohlcv",
                },
            )
            if open_pos is None:
                return _finish(
                    ScanResult(
                        status="data_degraded_skip",
                        bar_ts=latest_bar.ts,
                        detail="stale_primary_ohlcv",
                        **base_kw,
                    )
                )

        if self._last_eval_bar_ts == latest_bar.ts:
            await self._emit_audit_scanner_heartbeat(
                runner,
                now_ms=now_ms,
                bar_ts_ms=latest_bar.ts,
                is_strategy_active=True,
                signal_generated=False,
                feed_ok=True,
            )
            return _finish(ScanResult(status="already_evaluated", bar_ts=latest_bar.ts, **base_kw))

        # P1-3 + P0-AUD-1 + P1-09: Fail-Closed taker_buy_volume degradation & automatic recovery probe
        if self._fail_closed_no_tbv and len(exec_bars) >= 1:
            from .regime_bridge import canonical_strategy_id as _canon_sid_fn

            _canon_s = _canon_sid_fn(strat_key)
            _tbv_missing_3 = all(
                getattr(b, "taker_buy_volume", None) is None
                or Decimal(str(getattr(b, "taker_buy_volume", ZERO) or ZERO)) <= ZERO
                for b in exec_bars[-3:]
            )
            _latest_tbv = getattr(latest_bar, "taker_buy_volume", None)
            _latest_tbv_valid = (
                _latest_tbv is not None
                and Decimal(str(_latest_tbv)) > ZERO
            )
            _tbv_key = f"{self.config.account_id}:{self.config.symbol}:{_canon_s}"
            _tbv_state_key = f"tbv_degraded:{_tbv_key}"
            _store_ref = getattr(runner, "store", None)
            if _tbv_key not in self._tbv_degraded_streak_by_key and _store_ref is not None:
                _get_state_fn = getattr(_store_ref, "get_scanner_state", None)
                if callable(_get_state_fn):
                    try:
                        _raw_st = _get_state_fn(_tbv_state_key)
                        if _raw_st:
                            _parsed_st = json.loads(_raw_st)
                            if isinstance(_parsed_st, dict):
                                self._tbv_degraded_streak_by_key[_tbv_key] = int(_parsed_st.get("streak", 0) or 0)
                                _persisted_ts = _parsed_st.get("last_bar_ts")
                                if _persisted_ts is not None:
                                    self._tbv_last_counted_bar_ts_by_key[_tbv_key] = int(_persisted_ts)
                    except Exception as _st_exc:  # noqa: BLE001
                        logger.warning("读取 TBV 降级持久化状态失败 (%s): %s", _tbv_state_key, _st_exc)
            if _tbv_missing_3 or (allow_tbv_recovery_probe and not _latest_tbv_valid) or not _latest_tbv_valid:
                if self._tbv_last_counted_bar_ts_by_key.get(_tbv_key) != int(latest_bar.ts):
                    self._tbv_last_counted_bar_ts_by_key[_tbv_key] = int(latest_bar.ts)
                    self._tbv_degraded_streak_by_key[_tbv_key] = (
                        self._tbv_degraded_streak_by_key.get(_tbv_key, 0) + 1
                    )
                    _set_state_fn = getattr(_store_ref, "set_scanner_state", None) if _store_ref is not None else None
                    if callable(_set_state_fn):
                        try:
                            _set_state_fn(
                                _tbv_state_key,
                                json.dumps(
                                    {
                                        "streak": int(self._tbv_degraded_streak_by_key[_tbv_key]),
                                        "last_bar_ts": int(latest_bar.ts),
                                    }
                                ),
                                updated_at_ms=now_ms,
                            )
                        except Exception as _st_exc:  # noqa: BLE001
                            logger.warning("写入 TBV 降级持久化状态失败 (%s): %s", _tbv_state_key, _st_exc)
                _tbv_streak = self._tbv_degraded_streak_by_key.get(_tbv_key, 0)
                _max_tbv_streak = int(
                    getattr(getattr(runner, "config", None), "max_consecutive_tbv_degraded_bars", 3) or 3
                )
                if _tbv_streak > _max_tbv_streak:
                    _pause_fn = getattr(runner, "pause", None)
                    if callable(_pause_fn):
                        _pause_fn(reason="consecutive_tbv_degraded_gt_3")
                    if hasattr(runner, "store") and hasattr(runner.store, "record_event"):
                        runner.store.record_event(
                            "__scanner__",
                            "consecutive_tbv_degraded_paused",
                            {
                                "strategy_id": strat_key,
                                "symbol": self.config.symbol,
                                "bar_ts": latest_bar.ts,
                                "consecutive_tbv_degraded_bars": _tbv_streak,
                                "threshold": _max_tbv_streak,
                            },
                            ts_ms=now_ms,
                            account_id=self.config.account_id,
                            strategy_id=strat_key,
                        )
                    await self._emit_v32_notify(
                        runner,
                        "runner_paused",
                        f"{self._mode_badge(runner)} {strat_key} 连续 {_tbv_streak} 根 bar TBV 降级 (>{_max_tbv_streak})，触发账号级熔断暂停",
                        {
                            "strategy_id": strat_key,
                            "symbol": self.config.symbol,
                            "bar_ts": latest_bar.ts,
                            "consecutive_tbv_degraded_bars": _tbv_streak,
                            "reason": "consecutive_tbv_degraded_gt_3",
                        },
                    )
                if _tbv_missing_3 or not _latest_tbv_valid:
                    self._set_data_degradation_reason(
                        _canon_s, "missing_taker_buy_volume", True, now_ms=now_ms
                    )
                    await self._emit_v32_notify(
                        runner,
                        "data_degraded_skip",
                        f"{self._mode_badge(runner)} {strat_key} 缺失 taker_buy_volume，触发 Fail-Closed 降级",
                        {
                            "strategy_id": strat_key,
                            "symbol": self.config.symbol,
                            "bar_ts": latest_bar.ts,
                            "consecutive_tbv_degraded_bars": _tbv_streak,
                            "reason": "missing_taker_buy_volume",
                        },
                    )
                    if open_pos is None:
                        self._last_eval_bar_ts = latest_bar.ts
                        return _finish(
                            ScanResult(
                                status="data_degraded_skip",
                                bar_ts=latest_bar.ts,
                                detail="missing_taker_buy_volume",
                                **base_kw,
                            )
                        )
            elif _latest_tbv_valid:
                _prev_streak = self._tbv_degraded_streak_by_key.get(_tbv_key, 0)
                self._tbv_degraded_streak_by_key[_tbv_key] = 0
                self._tbv_last_counted_bar_ts_by_key[_tbv_key] = int(latest_bar.ts)
                if _prev_streak > 0 and _store_ref is not None:
                    _set_state_fn = getattr(_store_ref, "set_scanner_state", None)
                    if callable(_set_state_fn):
                        try:
                            _set_state_fn(
                                _tbv_state_key,
                                json.dumps({"streak": 0, "last_bar_ts": int(latest_bar.ts)}),
                                updated_at_ms=now_ms,
                            )
                        except Exception as _st_exc:  # noqa: BLE001
                            logger.warning("重置 TBV 降级持久化状态失败 (%s): %s", _tbv_state_key, _st_exc)
                self._set_data_degradation_reason(
                    _canon_s, "missing_taker_buy_volume", False, now_ms=now_ms
                )

        # Re-verify regime/override permission after TBV recovery probe (never override OFF/DRAINING),
        # while still permitting downstream funding / ref_bars recovery probes when data-degraded.
        pending_data_recovery_probe: bool = False
        if self.regime_bridge is not None:
            is_allowed_new_entry = bool(self.regime_bridge.is_strategy_allowed_new_entry(strat_key))
            pending_data_recovery_probe = bool(
                not is_allowed_new_entry
                and open_pos is None
                and (self._fail_closed_no_funding or self._fail_closed_no_ref_bars)
                and self._is_bridge_data_degraded(strat_key)
            )
            if not is_allowed_new_entry and open_pos is None and not pending_data_recovery_probe:
                await self._emit_audit_scanner_heartbeat(
                    runner,
                    now_ms=now_ms,
                    bar_ts_ms=latest_bar.ts,
                    is_strategy_active=False,
                    signal_generated=False,
                    feed_ok=True,
                )
                return _finish(
                    ScanResult(
                        status="regime_blocked",
                        bar_ts=latest_bar.ts,
                        detail="strategy_draining_or_off",
                        **base_kw,
                    )
                )

        intent_id = self._make_intent_id(latest_bar.ts)
        if open_pos is None and runner.store.get_intent(intent_id) is not None:
            self._last_eval_bar_ts = latest_bar.ts
            return _finish(
                ScanResult(
                    status="already_submitted",
                    bar_ts=latest_bar.ts,
                    intent_id=intent_id,
                    **base_kw,
                )
            )

        prec = (
            (precision_by_symbol or {}).get(self.config.symbol)
            or default_precision
            or MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )
        )
        try:
            equity = await self._resolve_equity(runner)
        except Exception as exc:  # noqa: BLE001 - 实盘余额失败 fail-closed 拒单
            return _finish(
                ScanResult(
                    status="balance_error",
                    bar_ts=latest_bar.ts,
                    detail=str(exc),
                    **base_kw,
                )
            )

        # Resolve effective AssetProfile (scanner -> runner -> None)
        eff_profile = self.asset_profile
        if eff_profile is None:
            runner_profs = getattr(runner, "asset_profiles", None) or {}
            eff_profile = runner_profs.get(self.config.symbol)

        # Build multi-symbol mark_prices map for virtual ledger queries (P1-5)
        mark_prices_map: Dict[str, Decimal] = dict(getattr(runner, "_last_mark_prices", None) or {})
        mark_prices_map[self.config.symbol] = latest_bar.close
        if hasattr(runner, "_last_mark_prices") and isinstance(runner._last_mark_prices, dict):
            runner._last_mark_prices[self.config.symbol] = latest_bar.close

        # v3.2/v4.0/v4.2 Virtual Sub-Ledger + optional PortfolioRiskAllocator (Stage P1-Review P0-3 / P0-4)
        alloc_equity = equity
        avail_eq = equity
        sym_cap_w = Decimal(
            str(getattr(eff_profile, "capital_weight", 1.0) if eff_profile is not None else 1.0)
        )
        overlay_mult_dec = ONE
        _raw_palloc = (
            self.portfolio_allocator
            if self.portfolio_allocator is not None
            else getattr(runner, "portfolio_allocator", None)
        )
        eff_portfolio_allocator = (
            _raw_palloc
            if (_raw_palloc is not None and bool(getattr(_raw_palloc, "enabled", True)))
            else None
        )
        if eff_portfolio_allocator is not None:
            try:
                _pw, _pov = eff_portfolio_allocator.get_allocation(self.config.symbol)
                _fw, _fov = float(_pw), float(_pov)
                if not (
                    math.isfinite(_fw)
                    and 0.0 < _fw <= 1.0
                    and math.isfinite(_fov)
                    and 0.0 < _fov <= 1.0
                ):
                    raise ValueError(f"invalid portfolio allocation: w={_pw!r}, overlay={_pov!r}")
                sym_cap_w = Decimal(str(_fw))
                overlay_mult_dec = Decimal(str(_fov))
            except Exception as _alloc_exc:  # noqa: BLE001
                logger.warning(
                    "PortfolioRiskAllocator.get_allocation(%s) 异常，回退静态 capital_weight=%.4f / overlay=1.0: %s",
                    self.config.symbol,
                    float(sym_cap_w),
                    _alloc_exc,
                )
                overlay_mult_dec = ONE

        if self.virtual_ledger is not None:
            avail_eq = self.virtual_ledger.available_equity_for_active(equity, mark_prices_map)
            w = Decimal("1")
            if self.regime_bridge is not None:
                w = Decimal(str(self.regime_bridge.weight_for_strategy(strat_key)))
            alloc_equity = avail_eq * sym_cap_w * overlay_mult_dec * w
            eval_weight = float(sym_cap_w * overlay_mult_dec * w)
            if alloc_equity <= ZERO and open_pos is None and not pending_data_recovery_probe:
                return _finish(
                    ScanResult(
                        status="zero_allocated_equity",
                        bar_ts=latest_bar.ts,
                        detail="available_equity_for_active_exhausted",
                        **base_kw,
                    )
                )
        elif eff_portfolio_allocator is not None:
            alloc_equity = equity * sym_cap_w * overlay_mult_dec
            eval_weight = float(sym_cap_w * overlay_mult_dec)
            if alloc_equity <= ZERO and open_pos is None:
                return _finish(
                    ScanResult(
                        status="zero_allocated_equity",
                        bar_ts=latest_bar.ts,
                        detail="portfolio_allocator_equity_exhausted",
                        **base_kw,
                    )
                )

        # P0-4: Optional funding rate history feed when enabled via config, AssetProfile, or strategy metadata
        eff_enable_funding = bool(
            self.config.enable_funding
            or self._requires_funding
            or self._fail_closed_no_funding
            or (eff_profile is not None and getattr(eff_profile, "enable_funding_feed", False))
        )
        funding_rows: List[Dict[str, Any]] = []
        _fr_fetch_limit = max(90, self._min_funding_history + 10)
        if eff_enable_funding:
            _cache_valid = (
                self._funding_cache_ts_ms is not None
                and len(self._funding_cache_rows) >= max(21, self._min_funding_history if self._fail_closed_no_funding else 21)
                and (now_ms - self._funding_cache_ts_ms) < 600_000
            )
            if _cache_valid:
                funding_rows = list(self._funding_cache_rows)
            else:
                backend_ref = getattr(runner, "backend", None)
                fr_hist_fn = getattr(backend_ref, "fetch_funding_rate_history", None)
                if callable(fr_hist_fn):
                    try:
                        raw_frs = await fr_hist_fn(self.config.symbol, limit=_fr_fetch_limit)
                        for fr_item in raw_frs or ():
                            if isinstance(fr_item, Mapping):
                                fr_ts = fr_item.get("ts")
                                if fr_ts is None:
                                    fr_ts = fr_item.get("funding_timestamp")
                                fr_val = fr_item.get("funding_rate")
                            else:
                                fr_ts = getattr(fr_item, "funding_timestamp", None)
                                if fr_ts is None:
                                    fr_ts = getattr(fr_item, "ts", None)
                                fr_val = getattr(fr_item, "funding_rate", None)
                            if fr_ts is not None and fr_val is not None:
                                funding_rows.append({"ts": int(fr_ts), "funding_rate": float(fr_val)})
                        if funding_rows:
                            self._funding_cache_rows = list(funding_rows)
                            self._funding_cache_ts_ms = now_ms
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("拉取 %s 资金费率历史失败，优雅降级: %s", self.config.symbol, exc)
                        if self._funding_cache_rows:
                            funding_rows = list(self._funding_cache_rows)

        # Stage 4B P0-5: Funding rate Fail-Closed degradation (blocks flat entries only, never open_pos exits)
        if self._fail_closed_no_funding:
            from .regime_bridge import canonical_strategy_id as _canon_sid_fr

            _canon_fr = _canon_sid_fr(strat_key)
            _fr_ok = False
            if len(funding_rows) >= self._min_funding_history:
                _latest_fr_ts = max(int(r["ts"]) for r in funding_rows if r.get("ts") is not None)
                _fr_stale_ms = self._funding_stale_max_hours * 3_600_000
                _fr_ok = ((latest_bar.ts + TF_MS.get(self.exec_timeframe, 3_600_000)) - _latest_fr_ts) <= _fr_stale_ms
            if not _fr_ok:
                self._set_data_degradation_reason(
                    _canon_fr, "missing_or_stale_funding_rate", True, now_ms=now_ms
                )
                await self._emit_v32_notify(
                    runner,
                    "data_degraded_skip",
                    f"{self._mode_badge(runner)} {strat_key} 资金费率历史缺失或陈旧，触发 Fail-Closed 降级",
                    {
                        "strategy_id": strat_key,
                        "symbol": self.config.symbol,
                        "bar_ts": latest_bar.ts,
                        "funding_count": len(funding_rows),
                        "reason": "missing_or_stale_funding_rate",
                    },
                )
                if open_pos is None:
                    self._last_eval_bar_ts = latest_bar.ts
                    return _finish(
                        ScanResult(
                            status="data_degraded_skip",
                            bar_ts=latest_bar.ts,
                            detail="missing_or_stale_funding_rate",
                            **base_kw,
                        )
                    )
            else:
                self._set_data_degradation_reason(
                    _canon_fr, "missing_or_stale_funding_rate", False, now_ms=now_ms
                )

        # Stage 4B P1-2 + P0-5 + v4.5 multi-TF: Cross-asset reference_bars fetch & Fail-Closed isolation
        reference_bars_by_symbol: Dict[str, Dict[str, List[Bar]]] = {}
        if self._reference_symbols:
            ref_ok = True
            for ref_sym in self._reference_symbols:
                ref_tf_map: Dict[str, List[Bar]] = {}
                for ref_tf in self._reference_timeframes:
                    try:
                        _ref_limit = max(
                            int(self.config.kline_limit),
                            int(self._min_kline_limit),
                            400 if ref_tf == "4h" else 200,
                        )
                        raw_ref = await self._fetch_ohlcv(
                            runner,
                            ref_tf,
                            symbol=ref_sym,
                            limit=_ref_limit,
                            now_ms=now_ms,
                        )
                        ref_bars = bars_from_ohlcv_rows(
                            raw_ref,
                            symbol=ref_sym,
                            timeframe=ref_tf,
                            now_ms=now_ms,
                            clock_buffer_ms=self.config.clock_buffer_ms,
                            time_offset_ms=_time_offset_ms,
                        )
                        ref_tf_map[ref_tf] = ref_bars
                        if not ref_bars:
                            ref_ok = False
                        else:
                            # AUD-SC-P1-05: Compare reference_bars lag directly against now_ms
                            # so lag enforcement does not depend on subscribing to ref_tf (e.g. 1d)
                            # on the primary symbol.
                            _ref_tf_ms = TF_MS.get(ref_tf, int(self._timeframe_to_sec(ref_tf) * 1000))
                            lag_ms = int(now_ms) - (int(ref_bars[-1].ts) + _ref_tf_ms)
                            if lag_ms > self._ref_bars_stale_max_hours * 3_600_000:
                                ref_ok = False
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("拉取参考标的 %s %s K线失败，隔离降级: %s", ref_sym, ref_tf, exc)
                        ref_ok = False
                reference_bars_by_symbol[ref_sym] = ref_tf_map

            if self._fail_closed_no_ref_bars:
                from .regime_bridge import canonical_strategy_id as _canon_sid_ref

                _canon_ref = _canon_sid_ref(strat_key)
                if not ref_ok:
                    self._set_data_degradation_reason(
                        _canon_ref, "missing_or_stale_reference_bars", True, now_ms=now_ms
                    )
                    await self._emit_v32_notify(
                        runner,
                        "data_degraded_skip",
                        f"{self._mode_badge(runner)} {strat_key} 参考标的 K线缺失或滞后，触发 Fail-Closed 降级",
                        {
                            "strategy_id": strat_key,
                            "symbol": self.config.symbol,
                            "reference_symbols": list(self._reference_symbols),
                            "bar_ts": latest_bar.ts,
                            "reason": "missing_or_stale_reference_bars",
                        },
                    )
                    if open_pos is None:
                        self._last_eval_bar_ts = latest_bar.ts
                        return _finish(
                            ScanResult(
                                status="data_degraded_skip",
                                bar_ts=latest_bar.ts,
                                detail="missing_or_stale_reference_bars",
                                **base_kw,
                            )
                        )
                else:
                    self._set_data_degradation_reason(
                        _canon_ref, "missing_or_stale_reference_bars", False, now_ms=now_ms
                    )

        # AUD-SC-P1-01: After funding/ref_bars recovery probes complete, re-verify regime permission & alloc_equity
        if pending_data_recovery_probe and self.regime_bridge is not None:
            is_allowed_new_entry = bool(self.regime_bridge.is_strategy_allowed_new_entry(strat_key))
            if not is_allowed_new_entry and open_pos is None:
                await self._emit_audit_scanner_heartbeat(
                    runner,
                    now_ms=now_ms,
                    bar_ts_ms=latest_bar.ts,
                    is_strategy_active=False,
                    signal_generated=False,
                    feed_ok=True,
                )
                return _finish(
                    ScanResult(
                        status="regime_blocked",
                        bar_ts=latest_bar.ts,
                        detail="strategy_draining_or_off",
                        **base_kw,
                    )
                )
            if self.virtual_ledger is not None:
                w_rec = Decimal(str(self.regime_bridge.weight_for_strategy(strat_key)))
                alloc_equity = avail_eq * sym_cap_w * overlay_mult_dec * w_rec
                eval_weight = float(sym_cap_w * overlay_mult_dec * w_rec)
                if alloc_equity <= ZERO and open_pos is None:
                    return _finish(
                        ScanResult(
                            status="zero_allocated_equity",
                            bar_ts=latest_bar.ts,
                            detail="available_equity_for_active_exhausted",
                            **base_kw,
                        )
                    )

        last_exit_ts = self._resolve_last_exit_ts(runner)
        last_orb_date = (
            self._resolve_last_orb_date(runner)
            if hasattr(self._factory, "_last_orb_date")
            else None
        )
        exec_guard = getattr(runner, "execution_guard", None)

        def _evaluate_strategy_sync() -> Tuple[Dict[str, Any], Any, Any]:
            eff_slice = max(int(self.config.kline_limit), int(self._min_kline_limit))
            feed_kwargs: Dict[str, Any] = {
                "bars_by_tf": bars_by_tf,
                "enable_derivatives": self.config.enable_derivatives,
                "enable_funding": eff_enable_funding and bool(funding_rows),
                "exec_slice_limit": max(300, eff_slice),
                "htf_slice_limit": max(600, eff_slice),
            }
            _cmf_params = inspect.signature(CausalMarketFeed).parameters
            _has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in _cmf_params.values()
            )
            if funding_rows and ("funding_rows" in _cmf_params or _has_varkw):
                feed_kwargs["funding_rows"] = funding_rows
            if reference_bars_by_symbol and ("reference_bars_by_symbol" in _cmf_params or _has_varkw):
                feed_kwargs["reference_bars_by_symbol"] = reference_bars_by_symbol
            feed = CausalMarketFeed(**feed_kwargs)
            factory_kwargs: Dict[str, Any] = {
                "symbol": self.config.symbol,
                "eval_start_ts": 0,
            }
            try:
                sig_params = inspect.signature(self._factory).parameters
                if "macro_regime" in sig_params:
                    factory_kwargs["macro_regime"] = self.config.macro_regime
                if (
                    self.config.strategy_name == "Dual_Mode_Regime_Router"
                    and "external_regime_override" in sig_params
                ):
                    # Gate G5: strictly forbid external_regime_override=True
                    factory_kwargs["external_regime_override"] = False
                if "execution_guard" in sig_params:
                    factory_kwargs["execution_guard"] = exec_guard
                if "asset_profile" in sig_params and eff_profile is not None:
                    factory_kwargs["asset_profile"] = eff_profile
                if "enable_derivatives" in sig_params:
                    factory_kwargs["enable_derivatives"] = self.config.enable_derivatives
                if self.config.cooldown_bars is not None and "cooldown_bars" in sig_params:
                    factory_kwargs["cooldown_bars"] = int(self.config.cooldown_bars)
                if self.config.atr_sl_mult is not None and "atr_sl_mult" in sig_params:
                    factory_kwargs["atr_sl_mult"] = self.config.atr_sl_mult
                if self.config.enable_enhanced_factors is not None and "enable_enhanced_factors" in sig_params:
                    factory_kwargs["enable_enhanced_factors"] = bool(self.config.enable_enhanced_factors)
                if self.config.max_leverage is not None and "max_leverage" in sig_params:
                    factory_kwargs["max_leverage"] = float(self.config.max_leverage)
                if self.config.max_risk_per_trade is not None and "max_risk_per_trade" in sig_params:
                    factory_kwargs["max_risk_per_trade"] = float(self.config.max_risk_per_trade)
                if self.config.smooth_leverage is not None and "risk_budget" in sig_params:
                    from dataclasses import replace as _dc_replace
                    from strategies.soxl_common import RiskBudget

                    default_rb = sig_params["risk_budget"].default
                    base_rb = default_rb if isinstance(default_rb, RiskBudget) else RiskBudget()
                    factory_kwargs["risk_budget"] = _dc_replace(
                        base_rb, smooth_leverage=bool(self.config.smooth_leverage)
                    )
            except (TypeError, ValueError):
                pass
            strategy = self._factory(feed, **factory_kwargs)
            self._warm_prev_rsi(strategy, feed, prev_bar, self.exec_timeframe)
            if last_exit_ts is not None and hasattr(strategy, "_last_exit_bar_ts"):
                strategy._last_exit_bar_ts = last_exit_ts
            if last_orb_date is not None and hasattr(strategy, "_last_orb_date"):
                strategy._last_orb_date = last_orb_date

            ctx = _LiveStrategyContext(self.config.symbol, max(alloc_equity, ZERO), prec)
            snap = feed.snapshot_for_bar(latest_bar, self.exec_timeframe)
            sig_snapshot = self._compute_signal_snapshot(latest_bar, snap)
            if open_pos is not None:
                eval_fn = getattr(strategy, "evaluate_open_position", None)
                if callable(eval_fn):
                    pos_action_out = eval_fn(ctx, latest_bar, snap, open_pos)
                    return sig_snapshot, None, pos_action_out
                return (
                    sig_snapshot,
                    None,
                    SimpleNamespace(action="HOLD", reason="open_position_no_evaluator"),
                )
            plan_out = strategy.generate_entry(ctx, latest_bar, snap)
            return sig_snapshot, plan_out, None

        self._last_signal_snapshot, plan, pos_action = await asyncio.to_thread(_evaluate_strategy_sync)
        _prev_eval_bar_ts = self._last_eval_bar_ts
        self._last_eval_bar_ts = latest_bar.ts

        if open_pos is not None:
            from .regime_bridge import canonical_strategy_id as _canon_sid_pos

            _canon_pos_sid = _canon_sid_pos(strat_key)
            act_name = getattr(pos_action, "action", "HOLD") if pos_action is not None else "HOLD"
            act_reason = str(getattr(pos_action, "reason", "") or "") if pos_action is not None else ""
            if act_reason == "open_position_no_evaluator":
                logger.warning(
                    "Strategy %s has open position (intent=%s) without evaluate_open_position; defaulting to HOLD",
                    strat_key,
                    active_intent_id,
                )
                if (
                    active_intent_id
                    and hasattr(runner, "store")
                    and callable(getattr(runner.store, "record_event", None))
                ):
                    runner.store.record_event(
                        active_intent_id,
                        "open_position_no_evaluator_hold",
                        {
                            "strategy_id": strat_key,
                            "symbol": self.config.symbol,
                            "bar_ts": latest_bar.ts,
                        },
                        ts_ms=now_ms,
                    )

            if act_name == "HOLD":
                await self._emit_audit_scanner_heartbeat(
                    runner,
                    now_ms=now_ms,
                    bar_ts_ms=latest_bar.ts,
                    is_strategy_active=is_allowed_new_entry,
                    signal_generated=False,
                    feed_ok=True,
                )
                return _finish(
                    ScanResult(
                        status="already_in_position",
                        bar_ts=latest_bar.ts,
                        intent_id=active_intent_id,
                        detail=act_reason or "hold_open_position",
                        **base_kw,
                    )
                )

            if act_name == "UPDATE_SL":
                new_sl = getattr(pos_action, "new_stop_loss", None)
                sl_replaced = False
                new_sl_order_id: Optional[str] = None
                if active_intent_id and new_sl is not None and callable(getattr(runner, "update_stop_loss_price", None)):
                    _before_rec = runner.store.get_intent(active_intent_id)
                    _old_sl_id = getattr(_before_rec, "stop_order_id", None) if _before_rec is not None else None
                    try:
                        _updated_rec = await runner.update_stop_loss_price(
                            active_intent_id,
                            new_stop_price=new_sl,
                            reason=act_reason or "strategy_update_sl",
                            precision=prec,
                            ts_ms=now_ms,
                        )
                        new_sl_order_id = (
                            getattr(_updated_rec, "stop_order_id", None)
                            if _updated_rec is not None
                            else None
                        )
                        sl_replaced = bool(
                            _updated_rec is not None
                            and new_sl_order_id is not None
                            and new_sl_order_id != _old_sl_id
                        )
                    except Exception as _sl_exc:  # noqa: BLE001
                        logger.warning(
                            "update_stop_loss_price failed for %s: %s",
                            active_intent_id,
                            _sl_exc,
                        )
                        sl_replaced = False
                if sl_replaced and self.virtual_ledger is not None and new_sl is not None:
                    vpos = self.virtual_ledger.get_position(_canon_pos_sid, symbol=self.config.symbol)
                    if vpos.opened_ts_ms <= 0 and vpos.updated_ts_ms > 0:
                        vpos.opened_ts_ms = vpos.updated_ts_ms
                    vpos.hard_sl = new_sl
                    if new_sl_order_id is not None:
                        vpos.stop_order_id = new_sl_order_id
                    vpos.updated_ts_ms = now_ms
                    self.virtual_ledger.save()
                if not sl_replaced:
                    self._last_eval_bar_ts = _prev_eval_bar_ts
                return _finish(
                    ScanResult(
                        status="sl_updated" if sl_replaced else "sl_update_skipped",
                        bar_ts=latest_bar.ts,
                        intent_id=active_intent_id,
                        detail=(act_reason or "sl_updated") if sl_replaced else (act_reason or "sl_not_replaced"),
                        **base_kw,
                    )
                )

            if act_name == "EXIT" or (act_name == "REVERSE" and not is_allowed_new_entry):
                exit_confirmed_closed = False
                exit_detail = act_reason or "exit_pending_closing"
                if active_intent_id and callable(getattr(runner, "force_exit_intent", None)):
                    try:
                        _exit_rec = await runner.force_exit_intent(
                            active_intent_id,
                            reason=act_reason or "strategy_signal_exit",
                            precision=prec,
                            ts_ms=now_ms,
                            emergency=False,
                            reference_price=latest_bar.close,
                        )
                        exit_confirmed_closed = (
                            _exit_rec is not None
                            and getattr(_exit_rec, "status", None) == IntentStatus.CLOSED
                        )
                    except Exception as _exit_exc:  # noqa: BLE001
                        logger.warning("force_exit_intent failed for %s: %s", active_intent_id, _exit_exc)
                        exit_confirmed_closed = False
                elif not active_intent_id:
                    # AUD-SC-P0-02: Strict Fail-Closed when virtual ledger has open position without active_intent_id
                    exit_confirmed_closed = False
                    exit_detail = "fail_closed_missing_active_intent_id"
                    logger.warning(
                        "Fail-Closed EXIT for %s (%s): open position exists without active_intent_id; "
                        "refusing to clear virtual ledger",
                        strat_key,
                        self.config.symbol,
                    )
                    await self._emit_v32_notify(
                        runner,
                        "exit_fail_closed_no_intent_id",
                        f"{self._mode_badge(runner)} {strat_key} EXIT 缺少 active_intent_id，触发 Fail-Closed 拦截",
                        {
                            "strategy_id": strat_key,
                            "symbol": self.config.symbol,
                            "bar_ts": latest_bar.ts,
                            "reason": exit_detail,
                        },
                    )

                if not exit_confirmed_closed:
                    self._last_eval_bar_ts = _prev_eval_bar_ts
                    return _finish(
                        ScanResult(
                            status="exit_pending",
                            bar_ts=latest_bar.ts,
                            intent_id=active_intent_id,
                            detail=exit_detail,
                            **base_kw,
                        )
                    )

                if self.virtual_ledger is not None:
                    self.virtual_ledger.close_position(
                        _canon_pos_sid,
                        symbol=self.config.symbol,
                        ts_ms=now_ms,
                        persist=True,
                    )
                    if self.regime_bridge is not None:
                        self.regime_bridge.sync_lifecycles_to_ledger(
                            self.virtual_ledger, symbol=self.config.symbol
                        )
                self._last_exit_bar_ts = latest_bar.ts
                return _finish(
                    ScanResult(
                        status="position_exited",
                        bar_ts=latest_bar.ts,
                        intent_id=active_intent_id,
                        detail=act_reason or ("draining_exit_only" if act_name == "REVERSE" else "signal_exit"),
                        **base_kw,
                    )
                )

            if act_name == "REVERSE" and is_allowed_new_entry:
                # Strict Flat-before-Reverse: close existing position and verify CLOSED before opening opposite side
                exit_confirmed_closed = False
                rev_detail = act_reason or "reverse_waiting_flat_closing"
                if active_intent_id and callable(getattr(runner, "force_exit_intent", None)):
                    try:
                        _exit_rec = await runner.force_exit_intent(
                            active_intent_id,
                            reason=act_reason or "strategy_flat_before_reverse",
                            precision=prec,
                            ts_ms=now_ms,
                            emergency=False,
                            reference_price=latest_bar.close,
                        )
                        exit_confirmed_closed = (
                            _exit_rec is not None
                            and getattr(_exit_rec, "status", None) == IntentStatus.CLOSED
                        )
                    except Exception as _rev_exc:  # noqa: BLE001
                        logger.warning(
                            "force_exit_intent failed during REVERSE for %s: %s",
                            active_intent_id,
                            _rev_exc,
                        )
                        exit_confirmed_closed = False
                elif not active_intent_id:
                    # AUD-SC-P0-02: Strict Fail-Closed when virtual ledger has open position without active_intent_id
                    exit_confirmed_closed = False
                    rev_detail = "fail_closed_missing_active_intent_id"
                    logger.warning(
                        "Fail-Closed REVERSE for %s (%s): open position exists without active_intent_id; "
                        "refusing to clear virtual ledger or open reverse position",
                        strat_key,
                        self.config.symbol,
                    )
                    await self._emit_v32_notify(
                        runner,
                        "reverse_fail_closed_no_intent_id",
                        f"{self._mode_badge(runner)} {strat_key} REVERSE 缺少 active_intent_id，触发 Fail-Closed 拦截",
                        {
                            "strategy_id": strat_key,
                            "symbol": self.config.symbol,
                            "bar_ts": latest_bar.ts,
                            "reason": rev_detail,
                        },
                    )

                if not exit_confirmed_closed:
                    self._last_eval_bar_ts = _prev_eval_bar_ts
                    return _finish(
                        ScanResult(
                            status="reverse_waiting_flat",
                            bar_ts=latest_bar.ts,
                            intent_id=active_intent_id,
                            detail=rev_detail,
                            **base_kw,
                        )
                    )

                if self.virtual_ledger is not None:
                    self.virtual_ledger.close_position(
                        _canon_pos_sid,
                        symbol=self.config.symbol,
                        ts_ms=now_ms,
                        persist=True,
                    )
                self._last_exit_bar_ts = latest_bar.ts
                plan = getattr(pos_action, "reverse_plan", None)
                intent_id = self._make_intent_id(latest_bar.ts, suffix="rev")
                if plan is None:
                    return _finish(
                        ScanResult(
                            status="position_exited",
                            bar_ts=latest_bar.ts,
                            intent_id=active_intent_id,
                            detail=act_reason or "reverse_without_plan_exited",
                            **base_kw,
                        )
                    )
                # AUD-SC-P1-07: Re-query equity after REVERSE flat exit is confirmed CLOSED
                # and recompute avail_eq / alloc_equity before sizing the reverse entry order.
                try:
                    equity = await self._resolve_equity(runner)
                except Exception as exc:  # noqa: BLE001 - 实盘余额失败 fail-closed 拒单
                    return _finish(
                        ScanResult(
                            status="balance_error",
                            bar_ts=latest_bar.ts,
                            detail=str(exc),
                            **base_kw,
                        )
                    )
                avail_eq = equity
                alloc_equity = equity
                if self.virtual_ledger is not None:
                    avail_eq = self.virtual_ledger.available_equity_for_active(equity, mark_prices_map)
                    _rev_w = (
                        Decimal(str(self.regime_bridge.weight_for_strategy(strat_key)))
                        if self.regime_bridge is not None
                        else Decimal("1")
                    )
                    alloc_equity = avail_eq * sym_cap_w * overlay_mult_dec * _rev_w
                    eval_weight = float(sym_cap_w * overlay_mult_dec * _rev_w)
                    if alloc_equity <= ZERO:
                        return _finish(
                            ScanResult(
                                status="zero_allocated_equity",
                                bar_ts=latest_bar.ts,
                                detail="available_equity_for_active_exhausted",
                                **base_kw,
                            )
                        )
                elif eff_portfolio_allocator is not None:
                    alloc_equity = equity * sym_cap_w * overlay_mult_dec
                    eval_weight = float(sym_cap_w * overlay_mult_dec)
                    if alloc_equity <= ZERO:
                        return _finish(
                            ScanResult(
                                status="zero_allocated_equity",
                                bar_ts=latest_bar.ts,
                                detail="portfolio_allocator_equity_exhausted",
                                **base_kw,
                            )
                        )

        if plan is None:
            await self._emit_audit_scanner_heartbeat(
                runner,
                now_ms=now_ms,
                bar_ts_ms=latest_bar.ts,
                is_strategy_active=True,
                signal_generated=False,
                feed_ok=True,
            )
            return _finish(ScanResult(status="no_signal", bar_ts=latest_bar.ts, **base_kw))

        direction = TradeDirection.LONG if plan.side is Side.BUY else TradeDirection.SHORT

        # v3.2 One-Way Mode opposite-direction conflict guard
        if self.virtual_ledger is not None and not getattr(runner, "hedge_mode", False):
            from .regime_bridge import canonical_strategy_id

            canon_sid = canonical_strategy_id(strat_key)
            if self.virtual_ledger.has_opposite_direction_position(canon_sid, direction, symbol=self.config.symbol):
                mode_tag = self._mode_badge(runner)
                cur_reg = (
                    self.regime_bridge.snapshot.regime.value
                    if (self.regime_bridge is not None and self.regime_bridge.snapshot is not None)
                    else None
                )
                await self._emit_v32_notify(
                    runner,
                    "v32_signal_blocked",
                    f"{mode_tag} v3.2 信号被单向持仓反向冲突拦截 ({strat_key})",
                    {
                        "mode": mode_tag,
                        "strategy_id": strat_key,
                        "symbol": self.config.symbol,
                        "direction": str(direction),
                        "regime": cur_reg,
                        "alloc_equity": str(alloc_equity),
                        "reason": "oneway_mode_opposite_direction_blocked",
                    },
                )
                return _finish(
                    ScanResult(
                        status="oneway_opposite_conflict",
                        bar_ts=latest_bar.ts,
                        direction=str(direction),
                        detail="oneway_mode_opposite_direction_blocked",
                        **base_kw,
                    )
                )

        maker_entry = await self._resolve_maker_entry_price(
            runner,
            direction=direction,
            signal_close=latest_bar.close,
            precision=prec,
        )

        lev_override: Optional[Decimal] = None
        notional_override: Optional[Decimal] = None
        collapse_tp_override: bool = False
        if self.leverage_controller is not None:
            if eff_portfolio_allocator is not None:
                gn_val = (
                    self.virtual_ledger.gross_notional(mark_prices_map, symbol=self.config.symbol)
                    if self.virtual_ledger is not None
                    else ZERO
                )
            else:
                gn_val = (
                    self.virtual_ledger.gross_notional(mark_prices_map)
                    if self.virtual_ledger is not None
                    else ZERO
                )
            gross_open = float(gn_val if gn_val is not None else ZERO)
            cur_regime_str = (
                self.regime_bridge.snapshot.regime.value
                if (self.regime_bridge is not None and self.regime_bridge.snapshot is not None)
                else None
            )
            if eff_portfolio_allocator is not None:
                _sleeve_gross_base = float(avail_eq * sym_cap_w * overlay_mult_dec)
                lev_dec = self.leverage_controller.evaluate(
                    now_ms,
                    total_equity=float(equity),
                    gross_notional_open=gross_open,
                    regime=cur_regime_str,
                    gross_equity_base=_sleeve_gross_base,
                )
            else:
                lev_dec = self.leverage_controller.evaluate(
                    now_ms,
                    total_equity=float(equity),
                    gross_notional_open=gross_open,
                    regime=cur_regime_str,
                )
            if getattr(lev_dec, "leverage_multiplier", None) is not None:
                eval_leverage = float(lev_dec.leverage_multiplier)
            if self.regime_bridge is not None and self.virtual_ledger is not None:
                self.regime_bridge.sync_lifecycles_to_ledger(
                    self.virtual_ledger, soft_halt=lev_dec.soft_halt, symbol=self.config.symbol
                )
            _sh_key = (self.config.symbol, strat_key)
            if lev_dec.dd_tier.value == "SOFT_HALT":
                mode_tag = self._mode_badge(runner)
                cur_reg = (
                    self.regime_bridge.snapshot.regime.value
                    if (self.regime_bridge is not None and self.regime_bridge.snapshot is not None)
                    else None
                )
                # AUD-SC-P2-03: 去重与冷却节流，避免 dd_soft_halt_mult > 0 时每根 K 线重复刷屏。
                # 仅在首次进入 SOFT_HALT、状态恶化（恢复底仓 -> 完全停开 或 杠杆乘数进一步下调）
                # 或超过冷却窗口时再次发送告警；退出 SOFT_HALT 后重置状态。
                prev_alert = self._soft_halt_notify_state.get(_sh_key)
                cur_soft_halt = bool(lev_dec.soft_halt)
                cur_mult = round(float(lev_dec.leverage_multiplier), 6)
                should_notify = False
                if prev_alert is None:
                    should_notify = True
                else:
                    worsened = (
                        (cur_soft_halt and not bool(prev_alert.get("soft_halt", False)))
                        or (cur_mult < float(prev_alert.get("mult", cur_mult)) - 1e-6)
                    )
                    cooldown_expired = (
                        int(now_ms) - int(prev_alert.get("ts_ms", 0))
                        >= int(self._soft_halt_notify_cooldown_ms)
                    )
                    if worsened or cooldown_expired:
                        should_notify = True
                if should_notify:
                    self._soft_halt_notify_state[_sh_key] = {
                        "dd_tier": lev_dec.dd_tier.value,
                        "soft_halt": cur_soft_halt,
                        "mult": cur_mult,
                        "ts_ms": int(now_ms),
                    }
                    setattr(self.leverage_controller, "_soft_halt_notified", True)
                    notify_msg = (
                        f"{mode_tag} 动态杠杆进入 SOFT_HALT（回撤保护，全策略平滑 DRAINING）"
                        if lev_dec.soft_halt
                        else f"{mode_tag} 动态杠杆进入 SOFT_HALT 深度回撤底仓保护（{lev_dec.leverage_multiplier:.2f}x 恢复底仓）"
                    )
                    await self._emit_v32_notify(
                        runner,
                        "soft_halt",
                        notify_msg,
                        {
                            "mode": mode_tag,
                            "strategy_id": strat_key,
                            "symbol": self.config.symbol,
                            "regime": cur_reg,
                            "dd_tier": lev_dec.dd_tier.value,
                            "drawdown_pct": f"{lev_dec.drawdown_pct:.2f}%",
                            "leverage_multiplier": f"{lev_dec.leverage_multiplier:.2f}x",
                            "reason": lev_dec.reason,
                        },
                    )
            else:
                self._soft_halt_notify_state.pop(_sh_key, None)
                setattr(self.leverage_controller, "_soft_halt_notified", False)
            if lev_dec.soft_halt:
                return _finish(
                    ScanResult(
                        status="soft_halt",
                        bar_ts=latest_bar.ts,
                        direction=str(direction),
                        detail=lev_dec.reason,
                        **base_kw,
                    )
                )
            ref_entry_px = maker_entry if maker_entry is not None else latest_bar.close
            same_dir_open: Optional[float] = None
            if (
                self.virtual_ledger is not None
                and hasattr(self.virtual_ledger, "same_direction_notional")
            ):
                sd_val = self.virtual_ledger.same_direction_notional(
                    mark_prices_map, direction, symbol=self.config.symbol
                )
                same_dir_open = float(sd_val if sd_val is not None else ZERO)
            req_lev = plan.sizing.target_leverage
            if self.regime_bridge is not None and callable(
                getattr(self.regime_bridge, "gross_budget_multiplier", None)
            ):
                from strategies.eth_perp_strategies import ETH_STRATEGY_REGISTRY as _ETH_REG

                if self.config.strategy_name in _ETH_REG:
                    _gbm = float(self.regime_bridge.gross_budget_multiplier())
                    if _gbm > 0.0 and abs(_gbm - 1.0) > 1e-6:
                        req_lev = req_lev * Decimal(f"{_gbm:.4f}")
            adj = self.leverage_controller.cap_entry_sizing(
                decision=lev_dec,
                side=plan.side,
                entry_price=ref_entry_px,
                hard_sl=plan.hard_sl,
                allocated_equity=alloc_equity,
                requested_leverage=req_lev,
                precision=prec,
                tp1_price=getattr(plan, "tp1_price", None),
                tp2_price=getattr(plan, "tp2_price", None),
                tp1_frac=getattr(plan, "tp1_frac", ZERO) or ZERO,
                same_dir_notional_open=same_dir_open,
            )
            if getattr(adj, "effective_leverage", None) is not None:
                eval_leverage = float(adj.effective_leverage)
            if not adj.accepted:
                mode_tag = self._mode_badge(runner)
                cur_reg = (
                    self.regime_bridge.snapshot.regime.value
                    if (self.regime_bridge is not None and self.regime_bridge.snapshot is not None)
                    else None
                )
                await self._emit_v32_notify(
                    runner,
                    "v32_signal_blocked",
                    f"{mode_tag} v3.2 信号被动态杠杆/小资金风控拦截 ({strat_key})",
                    {
                        "mode": mode_tag,
                        "strategy_id": strat_key,
                        "symbol": self.config.symbol,
                        "direction": str(direction),
                        "regime": cur_reg,
                        "alloc_equity": str(alloc_equity),
                        "effective_leverage": f"{adj.effective_leverage:.4f}",
                        "collapse_tp_to_single_leg": bool(adj.collapse_tp_to_single_leg),
                        "reason": adj.reject_reason,
                    },
                )
                return _finish(
                    ScanResult(
                        status="leverage_capped_reject",
                        bar_ts=latest_bar.ts,
                        direction=str(direction),
                        detail=adj.reject_reason,
                        **base_kw,
                    )
                )
            _raw_eff_lev = Decimal(str(adj.effective_leverage))
            lev_override = _raw_eff_lev.quantize(Decimal("0.0001"), rounding=ROUND_CEILING)
            _pol_max_lev = getattr(getattr(runner, "policy", None), "max_leverage", None)
            if _pol_max_lev is not None and lev_override > _pol_max_lev:
                lev_override = _pol_max_lev
            notional_override = adj.notional
            collapse_tp_override = adj.collapse_tp_to_single_leg

        intent = self._build_intent_from_plan(
            intent_id=intent_id,
            plan=plan,
            entry_bar=latest_bar,
            precision=prec,
            equity=alloc_equity,
            runner=runner,
            now_ms=now_ms,
            entry_price_override=maker_entry,
            leverage_override=lev_override,
            notional_override=notional_override,
            collapse_tp_override=collapse_tp_override,
        )
        if intent is None:
            if eval_leverage is None:
                _plan_lev = lev_override if lev_override is not None else getattr(getattr(plan, "sizing", None), "target_leverage", None)
                if _plan_lev is not None:
                    eval_leverage = float(_plan_lev)
            return _finish(ScanResult(status="invalid_geometry", bar_ts=latest_bar.ts, **base_kw))
        eval_leverage = float(intent.leverage)

        _signal_bar_close_ts_ms = int(latest_bar.ts) + int(_bar_ms)
        _sig_bar_lag_sec = (Decimal(int(now_ms)) - Decimal(_signal_bar_close_ts_ms)) / Decimal("1000")
        _sla_hard_sec = Decimal(
            str(max(1, int(getattr(getattr(runner, "config", None), "max_signal_bar_lag_sec", 3600) or 3600)))
        )
        _sla_warn_sec = Decimal(
            str(max(1, int(getattr(getattr(runner, "config", None), "signal_bar_lag_warn_sec", 900) or 900)))
        )
        if _sig_bar_lag_sec >= _sla_hard_sec:
            if hasattr(runner, "store") and hasattr(runner.store, "record_event"):
                runner.store.record_event(
                    intent.intent_id,
                    "signal_bar_sla_breach",
                    {
                        "strategy_id": strat_key,
                        "symbol": self.config.symbol,
                        "bar_lag_sec": str(_sig_bar_lag_sec),
                        "max_signal_bar_lag_sec": str(_sla_hard_sec),
                        "signal_bar_close_ts_ms": _signal_bar_close_ts_ms,
                        "now_ms": int(now_ms),
                    },
                    ts_ms=now_ms,
                    account_id=self.config.account_id,
                    strategy_id=strat_key,
                )
            _pause_fn = getattr(runner, "pause", None)
            if callable(_pause_fn):
                _pause_fn(reason="signal_bar_sla_breach_1h")
            await self._emit_v32_notify(
                runner,
                "runner_paused",
                f"{self._mode_badge(runner)} {strat_key} 信号延迟突破 1h SLA ({_sig_bar_lag_sec}s >= {_sla_hard_sec}s)，拒单并暂停",
                {
                    "strategy_id": strat_key,
                    "symbol": self.config.symbol,
                    "bar_lag_sec": str(_sig_bar_lag_sec),
                    "reason": "signal_bar_sla_breach_1h",
                },
            )
            return _finish(
                ScanResult(
                    status="signal_bar_sla_breach",
                    bar_ts=latest_bar.ts,
                    direction=str(intent.direction),
                    detail="signal_bar_sla_breach_1h",
                    **base_kw,
                )
            )
        if _sig_bar_lag_sec > _sla_warn_sec:
            if hasattr(runner, "store") and hasattr(runner.store, "record_event"):
                runner.store.record_event(
                    intent.intent_id,
                    "signal_bar_sla_warn",
                    {
                        "strategy_id": strat_key,
                        "symbol": self.config.symbol,
                        "bar_lag_sec": str(_sig_bar_lag_sec),
                        "warn_sec": str(_sla_warn_sec),
                        "signal_bar_close_ts_ms": _signal_bar_close_ts_ms,
                        "now_ms": int(now_ms),
                    },
                    ts_ms=now_ms,
                    account_id=self.config.account_id,
                    strategy_id=strat_key,
                )
            await self._emit_v32_notify(
                runner,
                "warning",
                f"{self._mode_badge(runner)} {strat_key} 信号延迟超过 15m 预警 ({_sig_bar_lag_sec}s > {_sla_warn_sec}s)",
                {
                    "strategy_id": strat_key,
                    "symbol": self.config.symbol,
                    "bar_lag_sec": str(_sig_bar_lag_sec),
                },
            )

        submit_kwargs: Dict[str, Any] = {
            "precision": prec,
            "reference_price": intent.entry_price,
            "ts_ms": now_ms,
            "available_margin_quote": None,
            "equity_quote": alloc_equity,
        }
        try:
            _sub_params = inspect.signature(runner.submit_intent).parameters
            _has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in _sub_params.values()
            )
            if "account_equity_quote" in _sub_params or _has_varkw:
                submit_kwargs["account_equity_quote"] = equity
            if "signal_bar_close_ts_ms" in _sub_params or _has_varkw:
                submit_kwargs["signal_bar_close_ts_ms"] = _signal_bar_close_ts_ms
        except (TypeError, ValueError):
            submit_kwargs["account_equity_quote"] = equity
        rec = await runner.submit_intent(intent, **submit_kwargs)
        status = "rejected" if str(rec.status) == "rejected" else "submitted"
        if status == "submitted" and hasattr(self._factory, "_last_orb_date"):
            from .guards import to_et_datetime as _to_et_dt_sub
            self._last_orb_date = _to_et_dt_sub(latest_bar.ts).date()
        if self._is_v32_enabled():
            mode_tag = self._mode_badge(runner)
            cur_reg = (
                self.regime_bridge.snapshot.regime.value
                if (self.regime_bridge is not None and self.regime_bridge.snapshot is not None)
                else None
            )
            eff_lev_str = (
                str(lev_override)
                if lev_override is not None
                else str(intent.leverage)
            )
            ev_type = "v32_signal_blocked" if status == "rejected" else "v32_signal"
            ev_title = (
                f"{mode_tag} v3.2 信号拦截 ({strat_key})"
                if status == "rejected"
                else f"{mode_tag} v3.2 开仓信号已提交 ({strat_key})"
            )
            await self._emit_v32_notify(
                runner,
                ev_type,
                ev_title,
                {
                    "mode": mode_tag,
                    "strategy_id": strat_key,
                    "intent_id": rec.intent_id,
                    "symbol": self.config.symbol,
                    "direction": str(intent.direction),
                    "regime": cur_reg,
                    "alloc_equity": str(alloc_equity),
                    "effective_leverage": eff_lev_str,
                    "collapse_tp_to_single_leg": bool(collapse_tp_override),
                    "status": status,
                    "reason": rec.reject_reason,
                },
            )
        await self._emit_audit_scanner_heartbeat(
            runner,
            now_ms=now_ms,
            bar_ts_ms=latest_bar.ts,
            is_strategy_active=True,
            signal_generated=True,
            feed_ok=True,
        )
        return _finish(
            ScanResult(
                status=status,
                bar_ts=latest_bar.ts,
                intent_id=rec.intent_id,
                direction=str(intent.direction),
                detail=rec.reject_reason,
                **base_kw,
            )
        )
