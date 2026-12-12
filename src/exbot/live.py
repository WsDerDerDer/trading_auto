# -*- coding: utf-8 -*-
"""exbot 受控实盘入口、多账号后端路由与实时行情/ATR 适配器工厂（P0-10 / P2-04）。

* 单账号入口：:func:`build_live_backend`、:func:`run_live_daemon`（100% 向后兼容）；
* 多账号路由（P2-04）：:class:`AccountBackendRouter` 整合 :class:`exexec.accounts.AccountRegistry`
  与 :class:`exexec.exchanges.AdapterPool`，提供环境强校验的 ``get_backend(account_id, expect_sandbox=...)``
  与按交易所共享的公共行情客户端，以及多账号守护入口 :func:`run_multi_account_daemon`。
"""

from __future__ import annotations

import asyncio
try:  # POSIX 专用；Windows 开发/CI 环境无 fcntl，降级为 msvcrt 文件锁
    import fcntl
except ImportError:  # pragma: no cover - Windows only
    fcntl = None  # type: ignore[assignment]
import inspect
import logging
import math
import os
import signal
import socket
import time
import urllib.request
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from dotenv import dotenv_values

from exdata.technicals import atr as compute_wilder_atr
from exexec.accounts import (
    RECOMMENDED_MAX_CLIENT_ID_PREFIX_LEN,
    AccountProfile,
    AccountRegistry,
    SecretProvider,
)
from exexec.exchanges import AdapterPool, DualLayerRateLimiter
from exexec.exchanges.base import Secrets
from exexec.exchanges.binance import BinanceAdapter
from exexec.models import MarginMode, MarketPrecision, to_decimal

from .account_context import AccountContext, ApiErrorBreaker
from .daily_briefing import DailyBriefingScheduler
from .guards import ExecutionGuard, ExecutionGuardConfig
from .health import HealthMetricsServer
from .risk import AccountRiskPolicy, PortfolioRiskGuard
from .runner import AdapterBackend, ExecutionRunner, ReconcileSummary, RunnerConfig
from .store import IntentStore
from .strategy_scanner import StrategyScanner, StrategyScannerConfig
from .supervisor import MultiAccountSupervisor, load_strategies_config
from .telegram import TelegramBotController, TelegramNotifier, load_telegram_config
from .ws_state import PrivateAccountWsBridge, PublicMarketWsPool

__all__ = [
    "load_binance_secrets",
    "load_okx_secrets",
    "build_live_binance_backend",
    "build_live_okx_backend",
    "build_live_backend",
    "AccountBackendRouter",
    "make_live_price_fn",
    "make_live_atr_fn",
    "install_graceful_shutdown_handlers",
    "runner_config_from_profile",
    "resolve_virtual_ledger_backend",
    "build_routing_v32_components",
    "HedgeModeConfigError",
    "validate_account_hedge_mode_bindings",
    "resolve_default_audit_state_dir",
    "StateFileLockGroup",
    "ensure_shadow_isolated_path",
    "emit_multi_account_startup_warnings",
    "sd_notify",
    "ping_external_heartbeat",
    "DeadManHeartbeatManager",
    "run_live_daemon",
    "run_multi_account_daemon",
]

logger = logging.getLogger(__name__)


def load_binance_secrets(
    env_path: Optional[Path] = None,
    *,
    sandbox: bool = False,
) -> Secrets:
    """从 ``.env`` 或进程环境变量读取 Binance API 密钥（绝不输出密钥明文）。"""
    path = env_path if env_path is not None else Path(".env")
    env_map: Dict[str, str] = {}
    if path.exists():
        raw = dotenv_values(path)
        for k, v in raw.items():
            if v is not None:
                env_map[str(k)] = str(v)
    for k in ("BINANCE_API_KEY", "BINANCE_API_SECRET"):
        val = os.environ.get(k)
        if val is not None and val != "":
            env_map[k] = val

    api_key = env_map.get("BINANCE_API_KEY", "").strip()
    secret = env_map.get("BINANCE_API_SECRET", "").strip()
    if not api_key or not secret:
        raise ValueError(
            "缺少 BINANCE_API_KEY 或 BINANCE_API_SECRET，请在 .env 或环境变量中配置"
        )
    return Secrets(api_key=api_key, secret=secret, password=None, sandbox=sandbox)


def build_live_binance_backend(
    symbol: str,
    *,
    margin_mode: MarginMode = MarginMode.CROSS,
    leverage: int = 3,
    sandbox: bool = False,
    secrets: Optional[Secrets] = None,
    env_path: Optional[Path] = None,
    hedge_mode: bool = False,
) -> AdapterBackend:
    """构造连接 Binance 实盘/测试网的 :class:`AdapterBackend`。"""
    resolved_secrets = secrets if secrets is not None else load_binance_secrets(
        env_path=env_path, sandbox=sandbox
    )
    cfg = SimpleNamespace(
        name="binance",
        sandbox=sandbox,
        symbol=symbol,
        margin_mode=margin_mode,
        leverage=max(1, int(leverage)),
        hedge_mode=bool(hedge_mode),
    )
    adapter = BinanceAdapter(cfg, resolved_secrets, sandbox=sandbox)  # type: ignore[arg-type]
    return AdapterBackend(adapter)


def load_okx_secrets(
    env_path: Optional[Path] = None,
    *,
    sandbox: bool = False,
) -> Secrets:
    """从 ``.env`` 或进程环境变量读取 OKX API 密钥（绝不输出密钥明文）。"""
    path = env_path if env_path is not None else Path(".env")
    env_map: Dict[str, str] = {}
    if path.exists():
        raw = dotenv_values(path)
        for k, v in raw.items():
            if v is not None:
                env_map[str(k)] = str(v)
    for k in ("OKX_API_KEY", "OKX_API_SECRET", "OKX_API_PASSPHRASE"):
        val = os.environ.get(k)
        if val is not None and val != "":
            env_map[k] = val

    api_key = env_map.get("OKX_API_KEY", "").strip()
    secret = env_map.get("OKX_API_SECRET", "").strip()
    password = env_map.get("OKX_API_PASSPHRASE", "").strip() or None
    if not api_key or not secret:
        raise ValueError(
            "缺少 OKX_API_KEY 或 OKX_API_SECRET，请在 .env 或环境变量中配置"
        )
    return Secrets(api_key=api_key, secret=secret, password=password, sandbox=sandbox)


def build_live_okx_backend(
    symbol: str,
    *,
    margin_mode: MarginMode = MarginMode.CROSS,
    leverage: int = 3,
    sandbox: bool = False,
    secrets: Optional[Secrets] = None,
    env_path: Optional[Path] = None,
) -> AdapterBackend:
    """构造连接 OKX 实盘/模拟盘的 :class:`AdapterBackend`。"""
    from exexec.exchanges.okx import OkxAdapter

    resolved_secrets = secrets if secrets is not None else load_okx_secrets(
        env_path=env_path, sandbox=sandbox
    )
    cfg = SimpleNamespace(
        name="okx",
        sandbox=sandbox,
        symbol=symbol,
        margin_mode=margin_mode,
        leverage=max(1, int(leverage)),
    )
    adapter = OkxAdapter(cfg, resolved_secrets, sandbox=sandbox)  # type: ignore[arg-type]
    return AdapterBackend(adapter)


def build_live_backend(
    exchange: str,
    symbol: str,
    *,
    margin_mode: MarginMode = MarginMode.CROSS,
    leverage: int = 3,
    sandbox: bool = False,
    secrets: Optional[Secrets] = None,
    env_path: Optional[Path] = None,
    hedge_mode: bool = False,
) -> AdapterBackend:
    """按交易所 id 路由到对应实盘后端工厂（审计 P0-4）。"""
    ex = str(exchange or "binance").strip().lower()
    if ex == "binance":
        return build_live_binance_backend(
            symbol,
            margin_mode=margin_mode,
            leverage=leverage,
            sandbox=sandbox,
            secrets=secrets,
            env_path=env_path,
            hedge_mode=hedge_mode,
        )
    if ex == "okx":
        return build_live_okx_backend(
            symbol,
            margin_mode=margin_mode,
            leverage=leverage,
            sandbox=sandbox,
            secrets=secrets,
            env_path=env_path,
        )
    raise ValueError(f"不支持的交易所: {exchange!r}（可选 binance / okx）")


# --------------------------------------------------------------------------- #
# 多账号后端路由器（P2-04）
# --------------------------------------------------------------------------- #


class AccountBackendRouter:
    """整合 :class:`AccountRegistry` 与 :class:`AdapterPool` 的多账号后端路由器（P2-04）。

    * 按 ``account_id`` 隔离私有 :class:`AdapterBackend`（底层复用 :class:`AdapterPool`）；
    * 强制透传 ``expect_sandbox`` 防实盘/沙盒串台；
    * 按 ``exchange`` 维护共享的公共行情客户端，避免同交易所多账号重复拉取公共行情。
    """

    def __init__(
        self,
        registry: AccountRegistry,
        secret_provider: Optional[SecretProvider] = None,
        *,
        adapter_pool: Optional[AdapterPool] = None,
        adapter_factory: Optional[Callable[[Any, Secrets, bool], Any]] = None,
        rate_limiter: Optional[DualLayerRateLimiter] = None,
        public_client_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self._registry = registry
        self._pool = adapter_pool or AdapterPool(
            registry,
            secret_provider=secret_provider,
            adapter_factory=adapter_factory,
            rate_limiter=rate_limiter,
        )
        self._public_client_factory = public_client_factory
        self._backends: Dict[Tuple[str, str], AdapterBackend] = {}
        self._public_clients: Dict[Tuple[str, bool], Any] = {}

    @property
    def registry(self) -> AccountRegistry:
        return self._registry

    @property
    def adapter_pool(self) -> AdapterPool:
        return self._pool

    def list_account_ids(self) -> List[str]:
        return self._registry.list_ids()

    def get_profile(self, account_id: str) -> AccountProfile:
        return self._registry.get(account_id)

    def get_backend(
        self,
        account_id: str,
        *,
        expect_sandbox: Optional[bool] = None,
        default_type: Optional[str] = None,
    ) -> AdapterBackend:
        """获取或创建指定账号的 :class:`AdapterBackend`（支持环境强校验防串台）。"""
        profile = self._registry.get(account_id)
        eff_expect = profile.sandbox if expect_sandbox is None else bool(expect_sandbox)
        adapter = self._pool.get_adapter(
            profile.account_id,
            expect_sandbox=eff_expect,
            default_type=default_type,
        )
        resolved_type = self._pool._resolve_default_type(profile, default_type)
        key = (profile.account_id, resolved_type)
        backend = self._backends.get(key)
        if backend is None:
            backend = AdapterBackend(adapter)
            setattr(backend, "account_id", profile.account_id)
            setattr(backend, "exchange", profile.exchange)
            setattr(backend, "environment", profile.environment)
            self._backends[key] = backend
        pub_key = (str(profile.exchange or "").strip().lower(), bool(profile.sandbox))
        if pub_key not in self._public_clients and self._public_client_factory is None:
            self._public_clients[pub_key] = backend
        return backend

    def _invoke_public_factory(self, exchange: str, sandbox: bool) -> Any:
        factory = self._public_client_factory
        assert factory is not None
        try:
            sig = inspect.signature(factory)
            params = list(sig.parameters.values())
            has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
            if "sandbox" in sig.parameters or has_kw:
                return factory(exchange, sandbox=sandbox)
            if len(params) >= 2:
                return factory(exchange, sandbox)
        except (TypeError, ValueError):
            pass
        return factory(exchange)

    def get_public_market_client(
        self, exchange: str, *, sandbox: Optional[bool] = None
    ) -> Any:
        """返回按 ``(exchange, sandbox)`` 隔离的公共行情客户端（AUD-SR-P0-04）。"""
        ex = str(exchange or "").strip().lower()
        if not ex:
            raise ValueError("exchange 不能为空")
        if sandbox is not None:
            pub_key = (ex, bool(sandbox))
            client = self._public_clients.get(pub_key)
            if client is not None:
                return client
            if self._public_client_factory is not None:
                client = self._invoke_public_factory(ex, bool(sandbox))
                self._public_clients[pub_key] = client
                return client
            for acc_id in self._registry.list_ids():
                prof = self._registry.get(acc_id)
                if prof.exchange == ex and bool(prof.sandbox) == bool(sandbox):
                    client = self.get_backend(acc_id, expect_sandbox=prof.sandbox)
                    self._public_clients[pub_key] = client
                    return client
            raise KeyError(
                f"未找到交易所 {ex!r} (sandbox={bool(sandbox)}) 的可用公共行情客户端"
            )

        # 未显式指定 sandbox 时向后兼容：优先命中已缓存的环境，否则回退首个注册账号
        for env_flag in (False, True):
            client = self._public_clients.get((ex, env_flag))
            if client is not None:
                return client
        if self._public_client_factory is not None:
            client = self._invoke_public_factory(ex, False)
            self._public_clients[(ex, False)] = client
            return client
        for acc_id in self._registry.list_ids():
            prof = self._registry.get(acc_id)
            if prof.exchange == ex:
                client = self.get_backend(acc_id, expect_sandbox=prof.sandbox)
                self._public_clients[(ex, bool(prof.sandbox))] = client
                return client
        raise KeyError(f"未找到交易所 {ex!r} 的可用公共行情客户端")

    async def close_all(self) -> None:
        self._backends.clear()
        self._public_clients.clear()
        await self._pool.close_all()


def make_live_price_fn(
    backend: AdapterBackend,
) -> Callable[[str], Awaitable[Decimal]]:
    """构造基于实时 Ticker 的异步 ``price_fn``。"""

    async def _price_fn(symbol: str) -> Decimal:
        ticker = await backend.fetch_ticker(symbol)
        px = ticker.last if ticker.last is not None else (ticker.bid or ticker.ask)
        if px is None or px <= Decimal("0"):
            raise RuntimeError(f"无法获取 {symbol} 有效实时价格")
        return px

    return _price_fn


def make_live_atr_fn(
    backend: AdapterBackend,
    *,
    timeframe: str = "4h",
    period: int = 14,
    floor_timeframe: Optional[str] = None,
    floor_mult: Decimal = Decimal("0.65"),
) -> Callable[[str], Awaitable[Decimal]]:
    """构造基于已收盘 K 线 Wilder ATR 的异步 ``atr_fn``（可选多周期 ATR 下限）。"""
    if period < 1:
        raise ValueError("period 必须 >= 1")
    if floor_mult <= Decimal("0"):
        raise ValueError("floor_mult 必须 > 0")

    async def _fetch_tf_atr(symbol: str, tf: str) -> Decimal:
        limit = max(period * 3 + 2, period + 5)
        ohlcv = await backend.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
        if len(ohlcv) < period + 2:
            raise RuntimeError(f"{symbol} ({tf}) 已收盘 K 线不足以计算 ATR({period}): len={len(ohlcv)}")
        closed = ohlcv[:-1]
        series = [
            {
                "h": float(bar[2]),
                "l": float(bar[3]),
                "c": float(bar[4]),
            }
            for bar in closed
        ]
        val = compute_wilder_atr(series, n=period)
        if val is None:
            raise RuntimeError(f"{symbol} ({tf}) ATR({period}) 计算返回 None")
        dec = to_decimal(str(val))
        if dec is None or dec <= Decimal("0"):
            raise RuntimeError(f"{symbol} ({tf}) ATR({period}) 无效: {val}")
        return dec

    async def _atr_fn(symbol: str) -> Decimal:
        primary = await _fetch_tf_atr(symbol, timeframe)
        if floor_timeframe and floor_timeframe != timeframe:
            floor_atr = await _fetch_tf_atr(symbol, floor_timeframe)
            return max(primary, floor_mult * floor_atr)
        return primary

    return _atr_fn


def install_graceful_shutdown_handlers(
    loop: asyncio.AbstractEventLoop,
    stop_event: asyncio.Event,
) -> Callable[[], None]:
    """注册 SIGTERM/SIGINT 优雅停机处理器（P0-10），返回清理回调。"""
    installed_loop_sigs: list[signal.Signals] = []
    prev_handlers: Dict[signal.Signals, Any] = {}

    def _trigger(sig_name: str) -> None:
        logger.info("收到停机信号 %s，等待当前在途原子操作完成后优雅退出", sig_name)
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _trigger, sig.name)
            installed_loop_sigs.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(
                    sig,
                    lambda _s, _f, _name=sig.name: loop.call_soon_threadsafe(_trigger, _name),
                )
            except Exception:  # noqa: BLE001
                pass

    def _cleanup() -> None:
        for sig in installed_loop_sigs:
            try:
                loop.remove_signal_handler(sig)
            except Exception:  # noqa: BLE001
                pass
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:  # noqa: BLE001
                pass

    return _cleanup


def _resolve_health_port(health_port: Optional[int]) -> Optional[int]:
    """解析健康检查端口：显式参数优先，否则读取 EXBOT_HEALTH_PORT 环境变量。"""
    if health_port is not None:
        port_val = int(health_port)
        return port_val if port_val >= 0 else None
    raw = os.environ.get("EXBOT_HEALTH_PORT", "").strip()
    if not raw or raw.lower() in {"false", "off", "none", "disabled"}:
        return None
    port_val = int(raw)
    return port_val if port_val >= 0 else None


def _resolve_atr_params(
    strategy_name: Optional[str],
    atr_timeframe: Optional[str] = None,
    atr_floor_timeframe: Optional[str] = None,
    atr_floor_mult: Decimal = Decimal("0.65"),
) -> tuple[str, Optional[str], Decimal]:
    """统一解析追踪止损 ATR 周期及下限参数（对齐 CLI 与策略 exec_timeframe）。"""
    eff_tf = atr_timeframe
    if not eff_tf:
        if strategy_name:
            try:
                from strategies.soxl_paradigms import STRATEGY_REGISTRY
                from strategies.btc_perp_strategies import BTC_STRATEGY_REGISTRY
                from strategies.eth_perp_strategies import ETH_STRATEGY_REGISTRY

                entry = (
                    STRATEGY_REGISTRY.get(strategy_name)
                    or BTC_STRATEGY_REGISTRY.get(strategy_name)
                    or ETH_STRATEGY_REGISTRY.get(strategy_name)
                )
                if entry is not None:
                    eff_tf = str(entry["exec_timeframe"])
                else:
                    from routing.strategy_registry import DEFAULT_STRATEGY_REGISTRY

                    spec = DEFAULT_STRATEGY_REGISTRY.get(strategy_name)
                    eff_tf = str(spec.timeframe) if spec is not None else "4h"
            except Exception:  # noqa: BLE001
                eff_tf = "4h"
        else:
            eff_tf = "4h"
    if atr_floor_timeframe is not None:
        return eff_tf, atr_floor_timeframe, atr_floor_mult
    if eff_tf == "30m" and strategy_name == "Dual_Mode_Regime_Router":
        return eff_tf, "4h", Decimal("0.35")
    if eff_tf == "30m":
        return eff_tf, "1h", atr_floor_mult
    return eff_tf, None, atr_floor_mult


def _parse_bool_extra(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"false", "0", "no", "off", ""}:
            return False
        if low in {"true", "1", "yes", "on"}:
            return True
    return bool(val)


def _scanner_kwargs_from_extra(
    extra: Mapping[str, Any],
    *,
    strategy_name: Optional[str] = None,
) -> Dict[str, Any]:
    """将 StrategyBinding.extra 中合法的 StrategyScannerConfig 可选字段安全透传。

    P0-3: 当 ``strategy_name`` 的主执行周期为 ``4h`` 且未显式指定
    ``bar_close_align_enabled`` 时，在 live 装配层默认启用收线对齐
    （``bar_close_align_enabled=True``）；显式配置 ``false`` 时严格尊重。
    """
    extra = extra or {}
    merged: Dict[str, Any] = {}
    nested = extra.get("extra")
    if isinstance(nested, Mapping):
        merged.update(nested)
    for k, v in extra.items():
        if k != "extra":
            merged[k] = v
    extra = merged
    out: Dict[str, Any] = {}
    decimal_fields = ("trailing_atr_mult", "trailing_activation_atr_mult", "atr_sl_mult", "equity_fallback", "shadow_equity")
    float_fields = ("max_leverage", "max_risk_per_trade", "bar_close_delay_sec", "bar_close_retry_sec")
    int_fields = ("entry_ttl_ms", "max_hold_ms", "cooldown_bars", "kline_limit", "bar_close_max_retries")
    bool_fields = (
        "enable_derivatives",
        "enable_enhanced_factors",
        "smooth_leverage",
        "enable_funding",
        "bar_close_align_enabled",
        "shadow",
        "forbid_spot_ohlcv_fallback",
        "require_tbv",
    )
    for k in decimal_fields:
        if k in extra and extra[k] is not None:
            out[k] = Decimal(str(extra[k]))
    for k in float_fields:
        if k in extra and extra[k] is not None:
            out[k] = float(extra[k])
    for k in int_fields:
        if k in extra and extra[k] is not None:
            out[k] = int(extra[k])
    for k in bool_fields:
        if k in extra and extra[k] is not None:
            out[k] = _parse_bool_extra(extra[k])
    if "macro_regime" in extra and extra["macro_regime"] is not None:
        out["macro_regime"] = str(extra["macro_regime"])
    if "execution_mode" in extra and extra["execution_mode"] is not None:
        from .intent import ExecutionMode

        raw_mode = extra["execution_mode"]
        out["execution_mode"] = (
            raw_mode if isinstance(raw_mode, ExecutionMode) else ExecutionMode(str(raw_mode).strip().lower())
        )
    if "bar_close_align_enabled" not in out and strategy_name:
        try:
            from .strategy_scanner import _strategy_registry

            reg_entry = _strategy_registry().get(str(strategy_name))
            if isinstance(reg_entry, Mapping) and str(reg_entry.get("exec_timeframe") or "").strip().lower() == "4h":
                out["bar_close_align_enabled"] = True
        except Exception:  # noqa: BLE001
            pass
    return out


def _open_optional_telemetry_store(
    telemetry_db: Optional[Union[str, Path]],
) -> Optional[Any]:
    if telemetry_db is None:
        return None
    raw = str(telemetry_db).strip()
    if not raw:
        return None
    from .telemetry_store import TelemetryStore

    return TelemetryStore(raw)


def _make_regime_allocation_callback(
    telemetry_store: Optional[Any],
    *,
    account_id: str,
    dry_run: bool,
) -> Optional[Callable[[Dict[str, Any]], None]]:
    if telemetry_store is None:
        return None

    def _on_snapshot(payload: Dict[str, Any]) -> None:
        telemetry_store.record_regime_allocation(
            payload,
            account_id=account_id,
            dry_run=dry_run,
        )

    return _on_snapshot


async def run_live_daemon(
    *,
    policy: AccountRiskPolicy,
    state_db: str | Path,
    symbol: str,
    confirm_live: bool = False,
    margin_mode: MarginMode = MarginMode.CROSS,
    leverage: Optional[int] = None,
    sandbox: bool = False,
    poll_interval_sec: float = 15.0,
    max_iterations: Optional[int] = None,
    atr_timeframe: Optional[str] = None,
    atr_floor_timeframe: Optional[str] = None,
    atr_floor_mult: Decimal = Decimal("0.65"),
    symbols: Optional[Sequence[str]] = None,
    macro_regime: Optional[str] = None,
    macro_regime_fn: Optional[Callable[[], Any]] = None,
    kill_switch_fn: Optional[Callable[[], Any]] = None,
    stop_event: Optional[asyncio.Event] = None,
    enable_telegram: bool = True,
    env_path: Optional[Path] = None,
    backend_override: Optional[AdapterBackend] = None,
    strategy_scanner: Optional[Any] = None,
    exchange: str = "binance",
    macro_events_dynamic: bool = True,
    ws_enabled: bool = False,
    ws_poll_interval_sec: float = 30.0,
    ws_stale_ms: int = 5_000,
    missing_stop_loss_policy: str = "replace",
    api_error_pause_threshold: int = 5,
    health_port: Optional[int] = None,
    health_host: Optional[str] = None,
    install_signals: bool = True,
    shadow_mode: bool = True,
    shadow_execution: str = "intercept",
    paper_config: Optional[Mapping[str, Any]] = None,
    paper_state_path: Optional[str] = None,
    shadow_audit_path: Optional[str] = None,
    stop_limit_failsafe_pct: Decimal = Decimal("0.008"),
    hedge_mode: bool = False,
    allow_virtual_subledger_concurrency: bool = False,
    regime_bridge: Optional[Any] = None,
    virtual_ledger: Optional[Any] = None,
    leverage_controller: Optional[Any] = None,
    asset_profile: Optional[Any] = None,
    asset_profile_registry: Optional[Any] = None,
    telemetry_db: Optional[Union[str, Path]] = None,
    enable_daily_briefing: bool = True,
    daily_briefing_scheduler: Optional[DailyBriefingScheduler] = None,
) -> list[ReconcileSummary]:
    """受控实盘轮询守护入口：加载密钥 -> 初始化市场精度 -> 启动 Telegram/健康服务 -> 执行 run_loop。"""
    eff_shadow_exec = (
        str(shadow_execution or "intercept").strip().lower()
        if shadow_execution is not None
        else "intercept"
    )
    if eff_shadow_exec not in ("intercept", "paper"):
        raise ValueError(
            f"shadow_execution 必须是 'intercept' 或 'paper'，当前 {shadow_execution!r}"
        )
    is_paper_mode = bool(shadow_mode and eff_shadow_exec == "paper")
    if not is_paper_mode and (not confirm_live or not policy.allow_live):
        raise PermissionError(
            "拒绝启动实盘守护: 必须同时满足 confirm_live=True 且 policy.allow_live=True"
        )

    eff_lev = int(leverage) if leverage is not None else max(1, math.ceil(policy.max_leverage))
    raw_backend = backend_override or build_live_backend(
        exchange,
        symbol,
        margin_mode=margin_mode,
        leverage=eff_lev,
        sandbox=sandbox,
        env_path=env_path,
        hedge_mode=bool(hedge_mode),
    )
    if is_paper_mode and not bool(getattr(raw_backend, "is_paper_backend", False)):
        from .paper_backend import PaperBackend, PaperConfig, ReadOnlyMarketDataProxy

        _default_paper_path = paper_state_path or (
            str(Path(state_db).parent / "paper_exchange_default.json")
            if str(state_db).strip() and str(state_db).strip() != ":memory:"
            else "state/paper_exchange_default.json"
        )
        _p_cfg = PaperConfig.from_mapping(
            paper_config,
            default_state_path=_default_paper_path,
            default_audit_path=shadow_audit_path,
            default_leverage=eff_lev,
        )
        backend: Any = PaperBackend(
            ReadOnlyMarketDataProxy(raw_backend),
            account_id="default",
            exchange=exchange,
            hedge_mode=bool(hedge_mode),
            config=_p_cfg,
        )
    else:
        backend = raw_backend
    store = IntentStore(state_db)
    telemetry_store = _open_optional_telemetry_store(telemetry_db)
    tg_ctrl: Optional[TelegramBotController] = None
    notifier: Optional[TelegramNotifier] = None
    if enable_telegram:
        tg_cfg = load_telegram_config(env_path=env_path)
        if tg_cfg is not None:
            notifier = TelegramNotifier(tg_cfg)
            tg_ctrl = TelegramBotController(tg_cfg, notifier=notifier)

    eff_stop_event = stop_event if stop_event is not None else asyncio.Event()
    cleanup_signals: Optional[Callable[[], None]] = None
    if install_signals:
        cleanup_signals = install_graceful_shutdown_handlers(
            asyncio.get_running_loop(), eff_stop_event
        )
    resolved_health_port = _resolve_health_port(health_port)
    health_server: Optional[HealthMetricsServer] = None
    briefing_scheduler: Optional[DailyBriefingScheduler] = None
    try:
        if resolved_health_port is not None:
            health_server = HealthMetricsServer(
                host=health_host,
                port=resolved_health_port,
                sqlite_path=state_db,
            )
            await health_server.start()
            health_server.record_heartbeat()
        await backend.load_markets()
        target_symbols = sorted(
            {symbol}
            | set(symbols or ())
            | {r.intent.symbol for r in store.list_non_terminal_intents()}
        )
        precision_by_symbol: Dict[str, MarketPrecision] = {}
        for sym in target_symbols:
            precision_by_symbol[sym] = await backend.market_precision(sym)

        from .asset_profile import AssetProfileRegistry
        from .virtual_ledger import migrate_legacy_v32_state_if_needed

        if str(state_db).strip() and str(state_db).strip() != ":memory:":
            single_state_dir = Path(state_db).parent
            if single_state_dir.exists():
                for sym in target_symbols:
                    try:
                        migrate_legacy_v32_state_if_needed(single_state_dir, "default", sym)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("单账号状态迁移检查失败 (%s): %s", sym, exc)

        eff_profile_reg = asset_profile_registry or AssetProfileRegistry()
        single_asset_profiles: Dict[str, Any] = {}
        for sym in target_symbols:
            if asset_profile is not None and sym == symbol:
                single_asset_profiles[sym] = asset_profile
            else:
                single_asset_profiles[sym] = eff_profile_reg.resolve(sym)

        if (
            regime_bridge is not None
            and telemetry_store is not None
            and getattr(regime_bridge, "_on_snapshot_recorded", None) is None
        ):
            regime_bridge._on_snapshot_recorded = _make_regime_allocation_callback(
                telemetry_store,
                account_id="default",
                dry_run=bool(shadow_mode or sandbox),
            )
        if (
            strategy_scanner is not None
            and telemetry_store is not None
            and getattr(strategy_scanner, "telemetry_store", None) is None
        ):
            strategy_scanner.telemetry_store = telemetry_store

        if regime_bridge is not None and getattr(regime_bridge, "_router", None) is None:
            await _bootstrap_regime_bridge_on_startup(
                regime_bridge,
                backend,
                symbol,
                notifier=notifier,
                shadow_mode=bool(shadow_mode),
            )
        if leverage_controller is not None and regime_bridge is not None:
            _hist_bars = getattr(regime_bridge, "_history_bars", ())
            if _hist_bars and callable(getattr(leverage_controller, "update_daily_bars", None)):
                leverage_controller.update_daily_bars(_hist_bars)

        runner = ExecutionRunner(
            policy=policy,
            store=store,
            backend=backend,
            execution_guard=ExecutionGuard(
                ExecutionGuardConfig(dynamic_refresh_enabled=bool(macro_events_dynamic))
            ),
            config=RunnerConfig(
                confirm_live=bool(confirm_live) if is_paper_mode else True,
                shadow_mode=bool(shadow_mode),
                shadow_execution=eff_shadow_exec,
                paper_config=dict(paper_config) if isinstance(paper_config, Mapping) else None,
                shadow_audit_path=shadow_audit_path,
                stop_limit_failsafe_pct=Decimal(str(stop_limit_failsafe_pct)),
                ws_enabled=bool(ws_enabled),
                ws_poll_interval_sec=float(ws_poll_interval_sec),
                ws_stale_ms=int(ws_stale_ms),
                missing_stop_loss_policy=missing_stop_loss_policy,
                api_error_pause_threshold=int(api_error_pause_threshold),
            ),
            notifier=notifier,
            hedge_mode=bool(hedge_mode),
            allow_virtual_subledger_concurrency=bool(allow_virtual_subledger_concurrency),
            regime_bridge=regime_bridge,
            virtual_ledger=virtual_ledger,
            leverage_controller=leverage_controller,
            asset_profiles=single_asset_profiles or None,
            asset_profile_registry=eff_profile_reg,
            telemetry_store=telemetry_store,
            health_server=health_server,
        )
        price_fn = make_live_price_fn(backend)
        scanner_strat = getattr(getattr(strategy_scanner, "config", None), "strategy_name", None)
        eff_atr_tf, eff_floor_tf, eff_floor_mult = _resolve_atr_params(
            scanner_strat,
            atr_timeframe=atr_timeframe,
            atr_floor_timeframe=atr_floor_timeframe,
            atr_floor_mult=atr_floor_mult,
        )
        atr_fn = make_live_atr_fn(
            backend,
            timeframe=eff_atr_tf,
            floor_timeframe=eff_floor_tf,
            floor_mult=eff_floor_mult,
        )
        if notifier is not None:
            await notifier.notify(
                "runner_resumed",
                "exbot 实盘守护已启动",
                {
                    "symbol": symbol,
                    "symbols": target_symbols,
                    "sandbox": sandbox,
                    "poll_interval_sec": poll_interval_sec,
                    "ws_enabled": bool(ws_enabled),
                    "ws_poll_interval_sec": float(ws_poll_interval_sec),
                },
            )
        if enable_daily_briefing:
            briefing_scheduler = daily_briefing_scheduler or DailyBriefingScheduler(
                dry_run_mode="sandbox" if (shadow_mode or sandbox) else "live",
                state_db=state_db,
                telemetry_db=telemetry_db,
                env_path=env_path,
            )
            briefing_scheduler.start()
        return await runner.run_loop(
            poll_interval_sec=poll_interval_sec,
            max_iterations=max_iterations,
            stop_event=eff_stop_event,
            precision_by_symbol=precision_by_symbol,
            symbols=target_symbols,
            price_fn=price_fn,
            atr_fn=atr_fn,
            macro_regime=macro_regime,
            macro_regime_fn=macro_regime_fn,
            kill_switch_fn=kill_switch_fn,
            telegram_controller=tg_ctrl,
            strategy_scanner=strategy_scanner,
        )
    finally:
        if briefing_scheduler is not None:
            await briefing_scheduler.stop()
        if cleanup_signals is not None:
            cleanup_signals()
        if notifier is not None and eff_stop_event.is_set():
            try:
                await notifier.notify(
                    "runner_paused",
                    "exbot 实盘守护已优雅停机",
                    {"symbol": symbol, "exchange": exchange},
                )
            except Exception:  # noqa: BLE001
                pass
        if health_server is not None:
            await health_server.stop()
        if tg_ctrl is not None and hasattr(tg_ctrl, "close"):
            tg_ctrl.close()
        elif notifier is not None and hasattr(notifier, "close"):
            notifier.close()
        await backend.close()
        if telemetry_store is not None:
            telemetry_store.close()
        store.close()


def _policy_from_profile(
    profile: AccountProfile,
    default_policy: Optional[AccountRiskPolicy] = None,
) -> AccountRiskPolicy:
    raw = profile.policy or {}
    dp = default_policy

    def _dec(key: str, fallback: Decimal) -> Decimal:
        val = raw.get(key)
        return Decimal(str(val)) if val is not None else fallback

    def _opt_dec(key: str, fallback: Optional[Decimal]) -> Optional[Decimal]:
        val = raw.get(key)
        return Decimal(str(val)) if val is not None else fallback

    return AccountRiskPolicy(
        max_single_risk_quote=_dec(
            "max_single_risk_quote",
            dp.max_single_risk_quote if dp is not None else Decimal("100"),
        ),
        max_daily_loss_quote=_dec(
            "max_daily_loss_quote",
            dp.max_daily_loss_quote if dp is not None else Decimal("100"),
        ),
        max_open_positions=(
            int(raw["max_open_positions"])
            if raw.get("max_open_positions") is not None
            else (dp.max_open_positions if dp is not None else 1)
        ),
        max_leverage=_dec(
            "max_leverage",
            dp.max_leverage if dp is not None else Decimal("2"),
        ),
        allow_live=(
            bool(raw["allow_live"])
            if raw.get("allow_live") is not None
            else (dp.allow_live if dp is not None else False)
        ),
        kill_switch=(
            bool(raw["kill_switch"])
            if raw.get("kill_switch") is not None
            else (dp.kill_switch if dp is not None else False)
        ),
        max_single_risk_pct=_opt_dec(
            "max_single_risk_pct",
            dp.max_single_risk_pct if dp is not None else None,
        ),
        max_daily_loss_pct=_opt_dec(
            "max_daily_loss_pct",
            dp.max_daily_loss_pct if dp is not None else None,
        ),
        max_account_gross_leverage=_opt_dec(
            "max_account_gross_leverage",
            dp.max_account_gross_leverage if dp is not None else None,
        ),
        max_symbol_gross_leverage=_opt_dec(
            "max_symbol_gross_leverage",
            dp.max_symbol_gross_leverage if dp is not None else None,
        ),
        correlated_group_max_leverage=_opt_dec(
            "correlated_group_max_leverage",
            dp.correlated_group_max_leverage if dp is not None else None,
        ),
    )


class HedgeModeConfigError(ValueError):
    """实盘账号在 hedge_mode=False 下同标的并发多策略时抛出的 Fail-Safe 配置错误（AUD-SR-P0-06）。"""


def validate_account_hedge_mode_bindings(
    profile: AccountProfile,
    bindings: Sequence[Any],
    *,
    shadow_mode: bool = False,
    allow_oneway_multi_strategy: bool = False,
) -> List[str]:
    """校验单账号同标的多策略并发时的 hedge_mode 安全约束（AUD-SR-P0-06）。

    * ``hedge_mode=True``：直接放行；
    * ``hedge_mode=False`` 且同一标的绑定 >= 2 个启用策略：
      - 实盘非影子账号（``not profile.sandbox and not shadow_mode``）：
        - 未开启显式豁免（``eff_allow=False``）：抛出 :class:`HedgeModeConfigError` 阻断该账号初始化；
        - 已开启显式豁免（``allow_oneway_multi_strategy=True``）：记录明确 WARNING 日志并放行；
      - 沙盒或影子账号（``profile.sandbox or shadow_mode``）：记录 WARNING 日志并返回告警列表。
    """
    if bool(getattr(profile, "hedge_mode", False)):
        return []
    acc_id = str(getattr(profile, "account_id", "") or "").strip()
    by_sym: Dict[str, List[str]] = {}
    for b in bindings:
        if not bool(getattr(b, "enabled", True)):
            continue
        b_acc = str(getattr(b, "account_id", "") or "").strip()
        if acc_id and b_acc and b_acc != acc_id:
            continue
        sym = str(getattr(b, "symbol", "") or "").strip()
        if not sym:
            continue
        sid = str(getattr(b, "strategy_id", "") or getattr(b, "strategy_name", "") or "unknown")
        by_sym.setdefault(sym, []).append(sid)

    raw_runner = getattr(profile, "runner", None)
    runner_allow = (
        _parse_bool_extra(raw_runner.get("allow_oneway_multi_strategy", False))
        if isinstance(raw_runner, Mapping)
        and raw_runner.get("allow_oneway_multi_strategy") is not None
        else False
    )
    eff_allow = (
        bool(allow_oneway_multi_strategy)
        or bool(getattr(profile, "allow_oneway_multi_strategy", False))
        or runner_allow
    )
    is_live_non_shadow = (not bool(getattr(profile, "sandbox", False))) and (not bool(shadow_mode))

    warnings: List[str] = []
    for sym, sids in sorted(by_sym.items()):
        if len(sids) >= 2:
            if is_live_non_shadow and eff_allow:
                msg = (
                    f"账号 {acc_id!r} 在标的 {sym} 上并发绑定了 {len(sids)} 个启用策略 "
                    f"({', '.join(sids)})，当前 hedge_mode=False（单向持仓模式），"
                    f"已通过 allow_oneway_multi_strategy=True 显式放行"
                )
            else:
                msg = (
                    f"账号 {acc_id!r} 在标的 {sym} 上并发绑定了 {len(sids)} 个启用策略 "
                    f"({', '.join(sids)})，但 hedge_mode=False（单向持仓模式）；"
                    f"同标的多策略并发存在仓位互抵与 reduceOnly 冲突风险，请将账号配置为 hedge_mode: true"
                    f"（如需在单向净额 + 虚拟子账本模式下显式放行，可配置 allow_oneway_multi_strategy: true "
                    f"或 runner.allow_oneway_multi_strategy: true）"
                )
            warnings.append(msg)

    if not warnings:
        return []

    if is_live_non_shadow and not eff_allow:
        raise HedgeModeConfigError("; ".join(warnings))
    for msg in warnings:
        logger.warning("%s", msg)
    return warnings


async def _supervise_telegram_polling(
    run_polling_fn: Callable[..., Any],
    *,
    supervisor: Any,
    stop_event: asyncio.Event,
    notifier: Optional[Any] = None,
    restart_base_sec: float = 1.0,
    restart_max_sec: float = 60.0,
) -> None:
    """外层守护协程：捕获 Telegram 轮询未处理异常并按指数退避自动重启（AUD-SR-P1-06）。"""
    attempt = 0
    base_delay = max(0.01, float(restart_base_sec))
    max_delay = max(base_delay, float(restart_max_sec))
    while not stop_event.is_set():
        try:
            try:
                sig = inspect.signature(run_polling_fn)
                params = list(sig.parameters.values())
                has_var_pos = any(
                    p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
                )
                if "runner" in sig.parameters or has_var_pos or len(params) >= 2:
                    tg_coro = run_polling_fn(supervisor, stop_event)
                else:
                    tg_coro = run_polling_fn(stop_event=stop_event)
            except (TypeError, ValueError):
                tg_coro = run_polling_fn(supervisor, stop_event)
            await tg_coro
            if stop_event.is_set():
                break
            attempt += 1
            delay = min(max_delay, base_delay * (2 ** min(attempt - 1, 6)))
            logger.warning(
                "Telegram 轮询协程意外退出（stop_event 未置位），%.2fs 后重启 (attempt=%d)",
                delay,
                attempt,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            attempt += 1
            delay = min(max_delay, base_delay * (2 ** min(attempt - 1, 6)))
            logger.error(
                "Telegram 轮询协程发生未捕获异常，%.2fs 后重启 (attempt=%d): %s",
                delay,
                attempt,
                exc,
                exc_info=True,
            )
            if notifier is not None and callable(getattr(notifier, "notify", None)):
                try:
                    res = notifier.notify(
                        "error",
                        "Telegram 远程控制轮询异常，正在自动重启",
                        {
                            "attempt": attempt,
                            "restart_delay_sec": round(delay, 2),
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                    if inspect.isawaitable(res):
                        await res
                except Exception:  # noqa: BLE001
                    pass
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=delay)
            break
        except asyncio.TimeoutError:
            continue


def runner_config_from_profile(
    profile: AccountProfile,
    *,
    live: bool = False,
    confirm_live: bool = False,
    ws_enabled: bool = False,
    missing_stop_loss_policy: str = "replace",
    api_error_pause_threshold: int = 5,
) -> RunnerConfig:
    """从 AccountProfile.runner 安全解析 RunnerConfig（默认 shadow_mode=True）。"""
    raw = profile.runner or {}
    # 安全红线：YAML 未显式指定 shadow_mode: false 时恒为 True
    raw_shadow = raw.get("shadow_mode", True)
    eff_shadow = _parse_bool_extra(raw_shadow) if raw_shadow is not None else True

    raw_shadow_exec = raw.get("shadow_execution", "intercept")
    eff_shadow_exec = (
        str(raw_shadow_exec).strip().lower()
        if raw_shadow_exec is not None and str(raw_shadow_exec).strip()
        else "intercept"
    )
    if eff_shadow_exec not in ("intercept", "paper"):
        raise ValueError(
            f"runner.shadow_execution 必须是 'intercept' 或 'paper'，当前 {raw_shadow_exec!r}"
        )

    raw_confirm = raw.get("confirm_live")
    if raw_confirm is not None:
        eff_confirm = bool(live and confirm_live and not profile.sandbox and _parse_bool_extra(raw_confirm))
    else:
        eff_confirm = bool(live and confirm_live and not profile.sandbox)

    kw: Dict[str, Any] = {
        "confirm_live": eff_confirm,
        "shadow_mode": eff_shadow,
        "shadow_execution": eff_shadow_exec,
        "paper_config": dict(raw["paper"]) if isinstance(raw.get("paper"), Mapping) else None,
        "shadow_audit_path": (
            str(raw["shadow_audit_path"]) if raw.get("shadow_audit_path") is not None else None
        ),
        "ws_enabled": bool(ws_enabled),
        "missing_stop_loss_policy": str(
            raw.get("missing_stop_loss_policy") or missing_stop_loss_policy
        ),
        "api_error_pause_threshold": int(
            raw.get("api_error_pause_threshold", api_error_pause_threshold)
        ),
    }
    if raw.get("stop_limit_failsafe_pct") is not None:
        kw["stop_limit_failsafe_pct"] = Decimal(str(raw["stop_limit_failsafe_pct"]))
    if raw.get("stop_limit_slippage_pct") is not None:
        kw["stop_limit_slippage_pct"] = Decimal(str(raw["stop_limit_slippage_pct"]))
    if raw.get("chase_enabled") is not None:
        kw["chase_enabled"] = _parse_bool_extra(raw["chase_enabled"])
    if raw.get("chase_interval_sec") is not None:
        kw["chase_interval_sec"] = float(raw["chase_interval_sec"])
    if raw.get("chase_max_slippage_pct") is not None:
        kw["chase_max_slippage_pct"] = Decimal(str(raw["chase_max_slippage_pct"]))
    if raw.get("chase_max_reprices") is not None:
        kw["chase_max_reprices"] = int(raw["chase_max_reprices"])
    if raw.get("chase_min_step_ticks") is not None:
        kw["chase_min_step_ticks"] = int(raw["chase_min_step_ticks"])
    if raw.get("chase_fallback_to_taker") is not None:
        kw["chase_fallback_to_taker"] = _parse_bool_extra(raw["chase_fallback_to_taker"])
    if raw.get("chase_max_oob_checks") is not None:
        kw["chase_max_oob_checks"] = int(raw["chase_max_oob_checks"])
    if raw.get("allow_oneway_multi_strategy") is not None:
        kw["allow_oneway_multi_strategy"] = _parse_bool_extra(raw["allow_oneway_multi_strategy"])
    if raw.get("allow_external_surplus_positions") is not None:
        kw["allow_external_surplus_positions"] = _parse_bool_extra(
            raw["allow_external_surplus_positions"]
        )
    if raw.get("max_consecutive_tbv_degraded_bars") is not None:
        kw["max_consecutive_tbv_degraded_bars"] = int(
            raw["max_consecutive_tbv_degraded_bars"]
        )
    if raw.get("max_signal_bar_lag_sec") is not None:
        kw["max_signal_bar_lag_sec"] = int(raw["max_signal_bar_lag_sec"])
    if raw.get("shutdown_cancel_entering") is not None:
        kw["shutdown_cancel_entering"] = _parse_bool_extra(raw["shutdown_cancel_entering"])
    return RunnerConfig(**kw)


def _load_raw_strategies_dict(
    source: Union[str, Path, Mapping[str, Any]],
) -> Dict[str, Any]:
    if isinstance(source, Mapping):
        return dict(source)
    import yaml

    path = Path(source)
    if not path.is_file():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(loaded) if isinstance(loaded, Mapping) else {}


def _resolve_default_daily_seed_path() -> str:
    """解析默认日线种子路径：环境变量 > 仓库内置 TwelveData 快照 > 兼容路径 data/soxl_1d_seed.json。"""
    env_override = str(os.environ.get("TWELVEDATA_BUNDLE_JSON") or "").strip()
    if env_override:
        return str(Path(env_override).expanduser())
    bundled = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "datasets"
        / "twelvedata_bundle"
        / "soxl_twelvedata_multiyear_snapshot.json"
    )
    if bundled.is_file():
        return str(bundled)
    return "data/soxl_1d_seed.json"


def _parse_routing_v32_enabled_accounts(
    routing_cfg: Mapping[str, Any],
) -> Optional[Tuple[str, ...]]:
    """解析 ``routing_v32.enabled_accounts``（兼容别名 ``accounts``）。

    返回值语义：
    - ``None``：未配置白名单，保持向后兼容（所有账号均启用）。
    - ``tuple[str, ...]``：仅列表内账号启用 v3.2 路由；空元组表示全部账号不启用。
    """
    if "enabled_accounts" in routing_cfg:
        raw_val = routing_cfg.get("enabled_accounts")
    elif "accounts" in routing_cfg:
        raw_val = routing_cfg.get("accounts")
    else:
        return None
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        items = [seg.strip() for seg in raw_val.split(",") if seg.strip()]
        return tuple(dict.fromkeys(items))
    if isinstance(raw_val, (list, tuple, set)):
        items = [str(x).strip() for x in raw_val if x is not None and str(x).strip()]
        return tuple(dict.fromkeys(items))
    text = str(raw_val).strip()
    return (text,) if text else ()


def ensure_shadow_isolated_path(
    raw_path: Optional[Any],
    *,
    shadow_mode: bool,
) -> Optional[str]:
    """P0-09: shadow_mode=True 且路径文件名不含 shadow 标识时自动追加 _shadow 后缀防止误覆盖实盘状态。"""
    if raw_path in (None, ""):
        return None
    text = str(raw_path).strip()
    if not text or text == ":memory:":
        return text or None
    if not shadow_mode:
        return text
    p = Path(text)
    if "shadow" in p.name.lower() or "shadow" in p.parent.name.lower():
        return text
    return str(p.with_name(f"{p.stem}_shadow{p.suffix}"))


def _scope_v32_state_path(
    raw_path: Optional[Any],
    account_id: str,
    *,
    multi_account_scoped: bool,
) -> Optional[str]:
    """为多 v3.2 账号隔离持久化状态文件路径，支持 ``{account_id}`` 占位符。"""
    if raw_path in (None, ""):
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    safe_acc = str(account_id).strip() or "default"
    if "{account_id}" in text:
        return text.format(account_id=safe_acc)
    if multi_account_scoped:
        p = Path(text)
        return str(p.with_name(f"{p.stem}_{safe_acc}{p.suffix}"))
    return text


def resolve_virtual_ledger_backend(
    raw: Mapping[str, Any],
    routing_cfg: Mapping[str, Any],
    sym_routing_cfg: Mapping[str, Any],
    *,
    virtual_ledger_backend: Optional[str] = None,
    store: Optional[Any] = None,
    default_backend: Optional[str] = None,
) -> Tuple[str, Optional[Any]]:
    """解析虚拟账本存储后端，返回 ``(resolved_backend, vl_store)``。

    优先级：显式函数参数 > symbol 级配置 > routing_v32 配置 > 顶层配置 > ``default_backend``。
    - 显式传入 ``virtual_ledger_backend='sqlite'`` 但未传 ``store`` 时严格抛 ``ValueError``；
    - 仅配置文件声明 ``virtual_ledger_backend: sqlite`` 但离线加载未传 ``store``（``store is None``）时，
      记录告警并优雅回退 ``json``，避免阻塞无 DB 的配置校验；
    - ``default_backend`` 未指定时默认 ``"json"``（兼容既有单测），``run_multi_watch`` 生产/影子
      装配入口在 ``store is not None`` 时传入 ``default_backend="sqlite"`` 实现默认 SQLite 主源。
    """
    explicit_param = virtual_ledger_backend is not None
    cfg_val = (
        sym_routing_cfg.get("virtual_ledger_backend")
        or routing_cfg.get("virtual_ledger_backend")
        or raw.get("virtual_ledger_backend")
    )
    if explicit_param:
        raw_vl_backend = virtual_ledger_backend
    elif cfg_val is not None and str(cfg_val).strip() != "":
        raw_vl_backend = cfg_val
    elif default_backend is not None:
        raw_vl_backend = default_backend
    else:
        raw_vl_backend = "json"

    resolved_vl_backend = str(raw_vl_backend or "json").strip().lower()
    if resolved_vl_backend not in ("json", "sqlite"):
        raise ValueError(
            f"不支持的 virtual_ledger_backend={raw_vl_backend!r}，仅支持 'json' 或 'sqlite'"
        )
    if resolved_vl_backend == "sqlite" and store is None:
        if explicit_param:
            raise ValueError(
                "virtual_ledger_backend='sqlite' 需要显式传入 SQLite store 实例"
            )
        logger.warning(
            "配置声明 virtual_ledger_backend='sqlite' 但未传入 SQLite store（离线/校验模式），优雅回退为 'json'"
        )
        return "json", None
    vl_store = store if resolved_vl_backend == "sqlite" else None
    return resolved_vl_backend, vl_store


def build_routing_v32_components(
    strategies_source: Union[str, Path, Mapping[str, Any]],
    *,
    account_id: str = "default",
    symbol: str = "SOXL/USDT:USDT",
    daily_bars: Optional[Sequence[Any]] = None,
    daily_bars_provider: Optional[Callable[..., Any]] = None,
    multi_symbol_scoped: bool = False,
    shadow_mode: bool = False,
    on_snapshot_recorded: Optional[Callable[[Dict[str, Any]], None]] = None,
    store: Optional[Any] = None,
    virtual_ledger_backend: Optional[str] = None,
    default_virtual_ledger_backend: Optional[str] = None,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """从 strategies.yaml 的 ``routing_v32`` 段构造 (regime_bridge, virtual_ledger, leverage_controller)。

    支持账号级隔离：
    - ``routing_v32.enabled: false`` 时对所有账号返回 ``(None, None, None)``；
    - ``routing_v32.enabled_accounts: ["acc_v32"]`` 时，仅白名单内的 ``account_id`` 启用 v3.2，
      其余既有单策略账号（如 ``bn_main_rbot``）返回 ``(None, None, None)`` 保持 100% 原版运行。
    """
    raw = _load_raw_strategies_dict(strategies_source)
    routing_cfg = raw.get("routing_v32")
    if not isinstance(routing_cfg, Mapping):
        return None, None, None
    if "enabled" in routing_cfg and not _parse_bool_extra(routing_cfg.get("enabled")):
        return None, None, None

    enabled_accounts = _parse_routing_v32_enabled_accounts(routing_cfg)
    norm_account_id = str(account_id).strip() or "default"
    if enabled_accounts is not None and norm_account_id not in enabled_accounts:
        return None, None, None

    from routing.dynamic_leverage import DynamicLeverageConfig, DynamicLeverageController
    from routing.types import RoutingPolicy
    from .asset_profile import AssetProfileRegistry, symbol_to_slug
    from .regime_bridge import LiveRegimeRouterBridge
    from .virtual_ledger import PersistentVirtualLedger, migrate_legacy_v32_state_if_needed

    raw_profiles = raw.get("asset_profiles") if isinstance(raw.get("asset_profiles"), Mapping) else None
    by_symbol_cfg = routing_cfg.get("by_symbol") if isinstance(routing_cfg.get("by_symbol"), Mapping) else None
    profile_reg = AssetProfileRegistry.from_config(
        raw_profiles,
        routing_global=routing_cfg,
        routing_by_symbol=by_symbol_cfg,
    )
    asset_prof = profile_reg.resolve(symbol)
    sym_routing_cfg = (
        by_symbol_cfg.get(symbol)
        if (isinstance(by_symbol_cfg, Mapping) and isinstance(by_symbol_cfg.get(symbol), Mapping))
        else {}
    )

    raw_rp = sym_routing_cfg.get("routing_policy") or routing_cfg.get("routing_policy")
    routing_policy = RoutingPolicy.from_dict(raw_rp) if isinstance(raw_rp, Mapping) else None

    multi_account_scoped = enabled_accounts is not None and len(enabled_accounts) > 1
    raw_sym_snap = sym_routing_cfg.get("snapshot_path")
    snap_path = _scope_v32_state_path(
        raw_sym_snap or routing_cfg.get("snapshot_path"),
        norm_account_id,
        multi_account_scoped=multi_account_scoped,
    )
    if snap_path and multi_symbol_scoped and not raw_sym_snap:
        sp_p = Path(snap_path)
        sym_slug = symbol_to_slug(symbol)
        if not sp_p.stem.endswith(f"_{sym_slug}"):
            snap_path = str(sp_p.with_name(f"{sp_p.stem}_{sym_slug}{sp_p.suffix}"))
    vl_path = _scope_v32_state_path(
        routing_cfg.get("virtual_ledger_path"),
        norm_account_id,
        multi_account_scoped=multi_account_scoped,
    )
    if shadow_mode:
        snap_path = ensure_shadow_isolated_path(snap_path, shadow_mode=True)
        vl_path = ensure_shadow_isolated_path(vl_path, shadow_mode=True)
    seen_mig_dirs: set[str] = set()
    for _p_str in (snap_path, vl_path):
        if _p_str:
            _parent = Path(_p_str).parent
            _parent_key = str(_parent)
            if _parent_key not in seen_mig_dirs and _parent.exists():
                seen_mig_dirs.add(_parent_key)
                try:
                    migrate_legacy_v32_state_if_needed(_parent, norm_account_id, symbol)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("build_routing_v32_components 状态迁移检查失败 (%s/%s): %s", norm_account_id, symbol, exc)
    if asset_prof.daily_seed_path is not None:
        daily_seed_path: Optional[str] = asset_prof.daily_seed_path
    elif "daily_seed_path" in sym_routing_cfg:
        raw_seed = sym_routing_cfg.get("daily_seed_path")
        daily_seed_path = str(raw_seed).strip() if raw_seed not in (None, "") else None
    elif "daily_seed_path" in routing_cfg:
        raw_seed = routing_cfg.get("daily_seed_path")
        daily_seed_path = (
            str(raw_seed).strip()
            if (raw_seed not in (None, "") and asset_prof.base_currency == "SOXL")
            else None
        )
    else:
        daily_seed_path = _resolve_default_daily_seed_path() if asset_prof.base_currency == "SOXL" else None

    raw_min_bars = sym_routing_cfg.get("min_history_bars")
    if raw_min_bars is None:
        raw_min_bars = routing_cfg.get("min_history_bars")
    min_history_bars = int(raw_min_bars) if raw_min_bars is not None else int(asset_prof.min_history_bars)

    from routing.strategy_registry import (
        register_btc_builtin_specs,
        register_eth_builtin_specs,
    )

    register_btc_builtin_specs()
    register_eth_builtin_specs()
    router_type = str(
        sym_routing_cfg.get("router_type")
        or routing_cfg.get("router_type")
        or "hmm_2state"
    ).strip().lower()
    raw_dwell = sym_routing_cfg.get("min_dwell_days")
    if raw_dwell is None:
        raw_dwell = routing_cfg.get("min_dwell_days")
    min_dwell_days = int(raw_dwell) if raw_dwell is not None else 7

    regime_bridge = LiveRegimeRouterBridge(
        daily_bars=daily_bars,
        daily_bars_provider=daily_bars_provider,
        snapshot_path=snap_path,
        daily_seed_path=daily_seed_path,
        min_history_bars=min_history_bars,
        account_id=norm_account_id,
        symbol=symbol,
        asset_profile=asset_prof,
        routing_policy=routing_policy,
        router_type=router_type,
        min_dwell_days=min_dwell_days,
        on_snapshot_recorded=on_snapshot_recorded,
    )
    _resolved_vl_backend, vl_store = resolve_virtual_ledger_backend(
        raw,
        routing_cfg,
        sym_routing_cfg,
        virtual_ledger_backend=virtual_ledger_backend,
        store=store,
        default_backend=default_virtual_ledger_backend,
    )
    virtual_ledger = PersistentVirtualLedger(
        state_path=vl_path,
        symbol=symbol,
        account_id=account_id,
        strategy_ids=routing_policy.strategy_ids if routing_policy is not None else ("RBOT", "DMRR", "BBSS"),
        store=vl_store,
        export_json_snapshot=True,
    )

    dyn_raw = sym_routing_cfg.get("dynamic_leverage") or routing_cfg.get("dynamic_leverage")
    dyn_kwargs: Dict[str, Any] = {
        "trading_days_per_year": asset_prof.trading_days_per_year,
        "single_day_shock_pct": asset_prof.single_day_shock_pct,
        "mmr": asset_prof.mmr,
        "liq_fee_rate": asset_prof.liq_fee_rate,
        "target_annual_vol": asset_prof.target_annual_vol,
    }
    if isinstance(dyn_raw, Mapping):
        valid_fields = set(DynamicLeverageConfig.__dataclass_fields__.keys())
        for k, v in dyn_raw.items():
            if k not in valid_fields or v is None:
                continue
            if k == "enable_vol_targeting":
                dyn_kwargs[k] = _parse_bool_extra(v)
            elif k in ("vol_lookback_days", "vol_slow_lookback_days", "trading_days_per_year"):
                dyn_kwargs[k] = int(v)
            elif k == "regime_vol_mult_max" and isinstance(v, Mapping):
                dyn_kwargs[k] = {
                    str(rk).strip().upper(): float(rv)
                    for rk, rv in v.items()
                    if rv is not None
                }
            else:
                dyn_kwargs[k] = float(v)
    lev_cfg = DynamicLeverageConfig(**dyn_kwargs)
    init_bars = daily_bars or getattr(regime_bridge, "_history_bars", ())
    leverage_controller = DynamicLeverageController(init_bars, config=lev_cfg)
    return regime_bridge, virtual_ledger, leverage_controller


def build_portfolio_allocator(
    strategies_source: Union[str, Path, Mapping[str, Any]],
    *,
    account_id: str = "default",
    on_snapshot_recorded: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Optional[Any]:
    """按配置可选构建 :class:`~routing.portfolio_allocator.PortfolioRiskAllocator`（严格 Opt-In）。

    支持顶层 ``portfolio_allocator`` 或 ``routing_v32.portfolio_allocator`` 区块；
    未配置或 ``enabled: false`` 时返回 ``None``，确保既有 SOXL/BTC/ETH 100% 零回归。
    """
    raw = _load_raw_strategies_dict(strategies_source)
    palloc_raw = raw.get("portfolio_allocator")
    if not isinstance(palloc_raw, Mapping):
        routing_cfg = raw.get("routing_v32")
        if isinstance(routing_cfg, Mapping) and isinstance(routing_cfg.get("portfolio_allocator"), Mapping):
            palloc_raw = routing_cfg.get("portfolio_allocator")
    if not isinstance(palloc_raw, Mapping):
        return None
    if not _parse_bool_extra(palloc_raw.get("enabled", False)):
        return None

    norm_acc = str(account_id).strip() or "default"
    raw_enabled_accs = palloc_raw.get("enabled_accounts")
    if isinstance(raw_enabled_accs, (list, tuple, set)):
        allowed = {str(x).strip() for x in raw_enabled_accs if str(x).strip()}
        if allowed and norm_acc not in allowed:
            return None

    from routing.portfolio_allocator import PortfolioRiskAllocator, PortfolioRiskAllocatorConfig

    cfg = PortfolioRiskAllocatorConfig.from_dict(palloc_raw, account_id=norm_acc)
    if not cfg.enabled:
        return None
    return PortfolioRiskAllocator(cfg, on_snapshot_recorded=on_snapshot_recorded)


async def _bootstrap_regime_bridge_on_startup(
    regime_bridge: Any,
    backend: Any,
    symbol: str,
    *,
    notifier: Optional[Any] = None,
    shadow_mode: bool = True,
    now_ms: Optional[int] = None,
) -> Optional[Any]:
    """启动时自动拉取交易所 1d K 线并调用 regime_bridge.bootstrap_from_seed_and_exchange()."""
    if regime_bridge is None or not callable(
        getattr(regime_bridge, "bootstrap_from_seed_and_exchange", None)
    ):
        return None
    if getattr(regime_bridge, "_router", None) is not None:
        return getattr(regime_bridge, "snapshot", None)

    exchange_ohlcv_1d: Sequence[Any] = ()
    fetch_fn = getattr(backend, "fetch_ohlcv", None)
    if callable(fetch_fn):
        try:
            raw_1d = await fetch_fn(symbol, timeframe="1d", limit=1000)
            if raw_1d:
                exchange_ohlcv_1d = raw_1d
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "启动拉取 %s 交易所 1d K 线失败，优雅降级仅使用本地种子自举: %s",
                symbol,
                exc,
            )

    snap = regime_bridge.bootstrap_from_seed_and_exchange(
        exchange_ohlcv_1d,
        now_ms=now_ms,
    )
    if getattr(regime_bridge, "_router", None) is None and notifier is not None:
        notify_fn = getattr(notifier, "notify", None)
        if callable(notify_fn):
            mode_tag = "[SHADOW]" if shadow_mode else "[LIVE]"
            try:
                res = notify_fn(
                    "reconcile_issues",
                    f"{mode_tag} v3.2 日线历史底座不足，路由保持 Fail-Closed（禁止新开仓）",
                    {
                        "mode": mode_tag,
                        "symbol": symbol,
                        "history_bars": len(getattr(regime_bridge, "_history_bars", ())),
                        "min_history_bars": getattr(regime_bridge, "min_history_bars", 260),
                        "daily_seed_path": str(getattr(regime_bridge, "daily_seed_path", "") or ""),
                        "reason": getattr(regime_bridge, "last_error", None)
                        or getattr(snap, "reason", "fail_closed_no_router"),
                    },
                )
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:  # noqa: BLE001
                logger.warning("发送 v3.2 启动 Fail-Closed Telegram 提示失败: %s", exc)
    return snap



def resolve_account_audit_config(
    *,
    account_id: str,
    account_profile: Optional[Any] = None,
    raw_strategies_dict: Optional[Mapping[str, Any]] = None,
    symbol_audit_configs: Optional[Mapping[str, Any]] = None,
    base_audit_cfg: Optional[Any] = None,
) -> Any:
    """Resolve account-level SelfAuditConfig for SelfAuditMonitor (P1-1 fix).

    Precedence:
    1. Explicit ``accounts.<account_id>.audit_profile`` (from AccountProfile.audit_profile
       or raw YAML ``accounts.<account_id>.audit_profile``).
    2. Top-level ``account_audit_profiles.<account_id>`` in strategies YAML.
    3. Single-symbol fallback: when no explicit account-level audit_profile is configured and
       the account trades exactly 1 symbol with an entry in ``symbol_audit_configs``, fall back
       to that symbol's SelfAuditConfig instead of SOXL v2 defaults.
    4. ``base_audit_cfg`` (or default ``SelfAuditConfig()``).
    """
    from .asset_profile import build_audit_config_from_mapping
    from .audit_monitor import SelfAuditConfig

    eff_base = base_audit_cfg if isinstance(base_audit_cfg, SelfAuditConfig) else SelfAuditConfig()
    merged_raw: Dict[str, Any] = {}

    if isinstance(raw_strategies_dict, Mapping):
        top_map = raw_strategies_dict.get("account_audit_profiles")
        if isinstance(top_map, Mapping):
            top_acct = top_map.get(account_id)
            if isinstance(top_acct, Mapping):
                merged_raw.update(dict(top_acct))
        raw_accts = raw_strategies_dict.get("accounts")
        if isinstance(raw_accts, Mapping):
            raw_acct = raw_accts.get(account_id)
            if isinstance(raw_acct, Mapping) and isinstance(raw_acct.get("audit_profile"), Mapping):
                merged_raw.update(dict(raw_acct["audit_profile"]))

    if account_profile is not None:
        prof_ap = getattr(account_profile, "audit_profile", None)
        if isinstance(prof_ap, Mapping) and prof_ap:
            merged_raw.update(dict(prof_ap))

    if merged_raw:
        return build_audit_config_from_mapping(merged_raw, eff_base)

    if symbol_audit_configs and len(symbol_audit_configs) == 1:
        only_cfg = next(iter(symbol_audit_configs.values()))
        if isinstance(only_cfg, SelfAuditConfig):
            return only_cfg

    return eff_base

def resolve_default_audit_state_dir(
    state_db: str | Path,
    audit_state_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """P0-09: 解析自审状态目录；未显式传入时按 ``state_db`` 文件名物理隔离为 ``audit_<stem>``。"""
    if audit_state_dir is not None:
        return Path(audit_state_dir)
    raw_db = str(state_db or "").strip()
    if raw_db and raw_db != ":memory:":
        resolved = Path(raw_db).resolve()
        return resolved.parent / f"audit_{resolved.stem}"
    return Path("state").resolve()


def _lock_file_nonblocking(handle: Any) -> None:
    """非阻塞排他锁；POSIX 用 ``fcntl.flock``，Windows 用 ``msvcrt.locking``（锁首字节）。"""
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    import msvcrt  # pragma: no cover - Windows only

    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)


def _unlock_file(handle: Any) -> None:
    """释放 :func:`_lock_file_nonblocking` 获取的排他锁。"""
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return
    import msvcrt  # pragma: no cover - Windows only

    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


class StateFileLockGroup:
    """P0-09: 基于 ``fcntl.flock(LOCK_EX | LOCK_NB)`` 的状态库排他文件锁组。"""
    def __init__(self) -> None:
        self._handles: Dict[Path, Any] = {}

    @property
    def locked_paths(self) -> Tuple[Path, ...]:
        return tuple(self._handles.keys())

    def acquire(self, target_path: Optional[Union[str, Path]]) -> Optional[Path]:
        if target_path is None:
            return None
        raw = str(target_path).strip()
        if not raw or raw == ":memory:":
            return None
        resolved = Path(raw).resolve()
        lock_path = Path(f"{resolved}.lock")
        if lock_path in self._handles:
            return lock_path
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock_path, "a+", encoding="utf-8")
        try:
            _lock_file_nonblocking(fh)
        except OSError as exc:
            try:
                fh.close()
            except OSError as close_exc:
                logger.warning("关闭冲突锁文件句柄失败 (%s): %s", lock_path, close_exc)
            raise RuntimeError(
                f"状态文件排他锁冲突，疑似另一 exbot 进程正在占用: {lock_path} ({exc})"
            ) from exc
        self._handles[lock_path] = fh
        return lock_path

    def acquire_many(self, paths: Sequence[Optional[Union[str, Path]]]) -> None:
        try:
            for item in paths:
                self.acquire(item)
        except Exception:
            self.release_all()
            raise

    def release_all(self) -> None:
        for lock_path, fh in list(self._handles.items()):
            try:
                _unlock_file(fh)
            except OSError as exc:
                logger.warning("释放排他锁失败 (%s): %s", lock_path, exc)
            try:
                fh.close()
            except OSError as exc:
                logger.warning("关闭锁文件失败 (%s): %s", lock_path, exc)
        self._handles.clear()


def _is_default_root_env_file(env_file: Optional[str]) -> bool:
    """判断账号 ``env_file`` 是否为空或指向仓库根目录默认 ``.env``。"""
    raw = str(env_file or "").strip()
    if not raw:
        return True
    if raw in {".env", "./.env"}:
        return True
    p = Path(raw)
    if p.name == ".env" and str(p.parent) in {".", ""}:
        return True
    try:
        if p.resolve() == Path(".env").resolve():
            return True
    except OSError:
        pass
    return False


def emit_multi_account_startup_warnings(profiles: Sequence[AccountProfile]) -> List[str]:
    """AUD-SR-P2-04: 多账号启动非阻断安全检查，仅记录 WARNING 不阻断启动。"""
    warnings: List[str] = []
    if len(profiles) >= 2:
        default_env_live = [
            p.account_id
            for p in profiles
            if not p.sandbox and _is_default_root_env_file(p.env_file)
        ]
        if default_env_live:
            msg = (
                f"多账号实盘安全提示：实盘账号 {', '.join(default_env_live)} "
                "未配置独立 env_file 或指向根目录默认 .env，建议按账号拆分独立密钥文件"
                "（如 .secrets/<account_id>.env 并设置 chmod 600）以降低跨账号凭证混淆风险。"
            )
            logger.warning("%s", msg)
            warnings.append(msg)

    for profile in profiles:
        prefix = str(profile.client_id_prefix or "").strip()
        if len(prefix) > RECOMMENDED_MAX_CLIENT_ID_PREFIX_LEN:
            msg = (
                f"账号 {profile.account_id!r} 的 client_id_prefix={prefix!r} "
                f"长度({len(prefix)})超出 {RECOMMENDED_MAX_CLIENT_ID_PREFIX_LEN} 字符约定，"
                f"实际下单将被截断为前 {RECOMMENDED_MAX_CLIENT_ID_PREFIX_LEN} 字符 {prefix[:RECOMMENDED_MAX_CLIENT_ID_PREFIX_LEN]!r}，"
                "多账号场景下存在前缀碰撞风险，建议缩短至 <= 4 字符。"
            )
            logger.warning("%s", msg)
            warnings.append(msg)

    return warnings



def sd_notify(state: str, *, notify_socket: Optional[str] = None) -> bool:
    """P1-04: 纯标准库 systemd ``sd_notify`` 实现（读取 ``NOTIFY_SOCKET``，非 systemd 环境静默跳过）。"""
    addr = notify_socket if notify_socket is not None else os.environ.get("NOTIFY_SOCKET", "")
    addr = str(addr or "").strip()
    if not addr or not hasattr(socket, "AF_UNIX"):
        return False
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    sock: Optional[socket.socket] = None
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        sock.settimeout(0.5)
        sock.sendto(state.encode("utf-8"), addr)
        return True
    except OSError as exc:
        logger.warning("sd_notify(%r) 发送失败: %s", state, exc)
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError as close_exc:
                logger.debug("关闭 sd_notify socket 忽略错误: %s", close_exc)


def _sync_http_ping(url: str, timeout_sec: float) -> int:
    req = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": "exbot-heartbeat/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return int(getattr(resp, "status", 200))


async def ping_external_heartbeat(url: str, *, timeout_sec: float = 5.0) -> bool:
    """P1-04: 异步外部死人开关心跳 ping（带超时与异常降级日志，绝不阻塞或中断主循环）。"""
    try:
        status = await asyncio.wait_for(
            asyncio.to_thread(_sync_http_ping, url, float(timeout_sec)),
            timeout=float(timeout_sec) + 0.5,
        )
        if 200 <= status < 400:
            return True
        logger.warning("外部心跳 ping 返回非 2xx 状态码: status=%s", status)
        return False
    except Exception as exc:  # noqa: BLE001
        logger.warning("外部心跳 ping 失败（已降级忽略）: %s", exc)
        return False


class DeadManHeartbeatManager:
    """P1-04: 协调 systemd Watchdog 心跳与可选 ``EXBOT_HEARTBEAT_URL`` 60s 外部心跳。"""

    def __init__(
        self,
        *,
        heartbeat_url: Optional[str] = None,
        external_interval_sec: float = 60.0,
        ping_timeout_sec: float = 5.0,
        notify_socket: Optional[str] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        raw_url = (
            heartbeat_url
            if heartbeat_url is not None
            else os.environ.get("EXBOT_HEARTBEAT_URL", "")
        )
        self.heartbeat_url: Optional[str] = str(raw_url).strip() or None
        self.external_interval_sec = max(1.0, float(external_interval_sec))
        self.ping_timeout_sec = max(0.5, float(ping_timeout_sec))
        self._notify_socket = notify_socket
        self._clock = clock if clock is not None else time.monotonic
        self._last_external_ping_ts: Optional[float] = None
        self._inflight_task: Optional[asyncio.Task[Any]] = None

    def notify_ready(self) -> bool:
        return sd_notify("READY=1", notify_socket=self._notify_socket)

    def notify_stopping(self) -> bool:
        return sd_notify("STOPPING=1", notify_socket=self._notify_socket)

    def on_reconcile_completed(self) -> bool:
        """每轮真实对账完成后调用：发 ``WATCHDOG=1`` 并按 60s 节流异步触发外部心跳 ping。"""
        wd_ok = sd_notify("WATCHDOG=1", notify_socket=self._notify_socket)
        if self.heartbeat_url:
            now = self._clock()
            due = (
                self._last_external_ping_ts is None
                or (now - self._last_external_ping_ts) >= self.external_interval_sec
            )
            if due and (self._inflight_task is None or self._inflight_task.done()):
                self._last_external_ping_ts = now
                try:
                    loop = asyncio.get_running_loop()
                    self._inflight_task = loop.create_task(
                        ping_external_heartbeat(
                            self.heartbeat_url,
                            timeout_sec=self.ping_timeout_sec,
                        )
                    )
                except RuntimeError as exc:
                    logger.warning("调度外部心跳任务失败（无运行中事件循环）: %s", exc)
        return wd_ok

    async def close(self) -> None:
        if self._inflight_task is not None and not self._inflight_task.done():
            self._inflight_task.cancel()
            await asyncio.gather(self._inflight_task, return_exceptions=True)
        self._inflight_task = None


def _wal_checkpoint_truncate(db_obj: Any, label: str) -> None:
    """P1-03: 优雅停机关闭前执行 ``PRAGMA wal_checkpoint(TRUNCATE)`` 回收 WAL。

    优先调用存储对象公开的线程安全 ``wal_checkpoint("TRUNCATE")`` 方法（内置锁与连接校验），
    若仅支持无参签名则回退调用 ``wal_checkpoint()``；仅当对象无该方法时回退访问 ``_conn``。
    """
    if db_obj is None:
        return
    wal_fn = getattr(db_obj, "wal_checkpoint", None)
    if callable(wal_fn):
        try:
            try:
                wal_fn("TRUNCATE")
            except TypeError:
                wal_fn()
        except Exception as exc:  # noqa: BLE001
            logger.warning("停机 WAL checkpoint(TRUNCATE) 失败 (%s): %s", label, exc)
        return
    conn = getattr(db_obj, "_conn", None)
    if conn is None:
        conn = getattr(db_obj, "conn", None)
    if conn is None:
        return
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except Exception as exc:  # noqa: BLE001
        logger.warning("停机 WAL checkpoint(TRUNCATE) 失败 (%s): %s", label, exc)


async def _cancel_unfilled_entering_on_shutdown(
    contexts: Mapping[str, AccountContext],
    *,
    global_enabled: bool = True,
) -> List[str]:
    """P1-03: SIGTERM 优雅停机时撤销所有 ``entering`` 且 ``filled_qty == 0`` 的在途挂单。"""
    if not global_enabled:
        return []
    from .intent import IntentStatus

    canceled: List[str] = []
    for acc_id, ctx in contexts.items():
        runner = getattr(ctx, "runner", None)
        if runner is None:
            continue
        if not bool(getattr(getattr(runner, "config", None), "shutdown_cancel_entering", True)):
            continue
        store = getattr(runner, "store", None)
        if store is None:
            continue
        entering_recs = store.list_intents(status=IntentStatus.ENTERING, account_id=acc_id)
        for rec in entering_recs:
            try:
                if Decimal(str(rec.filled_qty or "0")) > Decimal("0"):
                    continue
                await asyncio.wait_for(runner.cancel_intent(rec.intent_id), timeout=10.0)
                canceled.append(rec.intent_id)
                store.record_event(
                    rec.intent_id,
                    "shutdown_entering_canceled",
                    {"account_id": acc_id, "reason": "graceful_shutdown"},
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "优雅停机撤销未成交 entering 意图失败 (%s / %s): %s",
                    acc_id,
                    rec.intent_id,
                    exc,
                )
    return canceled


async def run_multi_account_daemon(
    *,
    accounts_source: Optional[Union[str, Path, AccountRegistry]] = None,
    strategies_source: Optional[Union[str, Path, Mapping[str, Any]]] = None,
    accounts_config: Optional[Union[str, Path, AccountRegistry]] = None,
    strategies_config: Optional[Union[str, Path, Mapping[str, Any]]] = None,
    state_db: str | Path = "data/exbot_state.sqlite",
    account_id: Optional[str] = None,
    live: bool = False,
    confirm_live: bool = False,
    poll_interval_sec: float = 15.0,
    max_iterations: Optional[int] = None,
    stop_event: Optional[asyncio.Event] = None,
    router_override: Optional[AccountBackendRouter] = None,
    secret_provider: Optional[SecretProvider] = None,
    ws_enabled: bool = False,
    macro_events_dynamic: bool = True,
    missing_stop_loss_policy: str = "replace",
    api_error_pause_threshold: int = 5,
    telegram_controller: Optional[Any] = None,
    notifier: Optional[Any] = None,
    health_port: Optional[int] = None,
    health_host: Optional[str] = None,
    install_signals: bool = True,
    audit_state_dir: Optional[Union[str, Path]] = None,
    audit_db: Optional[Union[str, Path]] = None,
    audit_config: Optional[Any] = None,
    telemetry_db: Optional[Union[str, Path]] = None,
    paper_digest_interval_sec: float = 0.0,
    default_policy: Optional[AccountRiskPolicy] = None,
    shutdown_cancel_entering: bool = True,
    heartbeat_url: Optional[str] = None,
) -> Dict[str, List[ReconcileSummary]]:
    """多账号多策略并发守护入口（P2-04 / P2-05 / P2-06 / P2-09）。"""
    resolved_accounts = accounts_source if accounts_source is not None else accounts_config
    if resolved_accounts is None:
        raise ValueError("必须提供 accounts_source 或 accounts_config")
    resolved_strategies = strategies_source if strategies_source is not None else strategies_config
    if resolved_strategies is None:
        raise ValueError("必须提供 strategies_source 或 strategies_config")

    registry = (
        resolved_accounts
        if isinstance(resolved_accounts, AccountRegistry)
        else AccountRegistry.from_yaml(resolved_accounts)
    )
    portfolio_policy, all_bindings = load_strategies_config(resolved_strategies)

    selected_account = str(account_id).strip() if account_id else None
    if selected_account:
        registry.get(selected_account)
        target_account_ids = [selected_account]
        bindings = [b for b in all_bindings if b.account_id == selected_account]
    else:
        target_account_ids = registry.list_ids()
        bindings = list(all_bindings)

    emit_multi_account_startup_warnings([registry.get(acc_id) for acc_id in target_account_ids])

    if audit_db is not None and str(audit_db).strip():
        resolved_audit_db = Path(str(audit_db).strip())
        state_dir = (
            Path(audit_state_dir)
            if audit_state_dir is not None
            else resolved_audit_db.parent
        )
        resolved_audit_jsonl = state_dir / "self_audit_journal.jsonl"
    else:
        state_dir = resolve_default_audit_state_dir(state_db, audit_state_dir)
        resolved_audit_db = state_dir / "self_audit.db"
        resolved_audit_jsonl = state_dir / "self_audit_journal.jsonl"

    file_locks = StateFileLockGroup()
    file_locks.acquire_many([state_db, telemetry_db, resolved_audit_db])

    portfolio_guard = PortfolioRiskGuard(portfolio_policy)
    router = router_override or AccountBackendRouter(registry, secret_provider=secret_provider)
    try:
        store = IntentStore(state_db)
        telemetry_store = _open_optional_telemetry_store(telemetry_db)
    except Exception:
        file_locks.release_all()
        raise

    eff_stop = stop_event if stop_event is not None else asyncio.Event()
    cleanup_signals: Optional[Callable[[], None]] = None
    if install_signals:
        cleanup_signals = install_graceful_shutdown_handlers(
            asyncio.get_running_loop(), eff_stop
        )

    public_ws_pool = PublicMarketWsPool() if ws_enabled else None
    resolved_health_port = _resolve_health_port(health_port)
    from .asset_profile import AssetProfileRegistry, build_audit_config
    from .audit_monitor import SelfAuditConfig, SelfAuditJournal, SelfAuditMonitor
    from .virtual_ledger import migrate_legacy_v32_state_if_needed

    raw_strategies_dict = _load_raw_strategies_dict(resolved_strategies)
    raw_profiles_cfg = (
        raw_strategies_dict.get("asset_profiles")
        if isinstance(raw_strategies_dict.get("asset_profiles"), Mapping)
        else None
    )
    routing_v32_cfg = (
        raw_strategies_dict.get("routing_v32")
        if isinstance(raw_strategies_dict.get("routing_v32"), Mapping)
        else None
    )
    routing_by_symbol_cfg = (
        routing_v32_cfg.get("by_symbol")
        if (isinstance(routing_v32_cfg, Mapping) and isinstance(routing_v32_cfg.get("by_symbol"), Mapping))
        else None
    )
    asset_profile_registry = AssetProfileRegistry.from_config(
        raw_profiles_cfg,
        routing_global=routing_v32_cfg,
        routing_by_symbol=routing_by_symbol_cfg,
    )

    audit_journal = SelfAuditJournal(
        sqlite_path=resolved_audit_db,
        jsonl_path=resolved_audit_jsonl,
    )
    eff_audit_cfg = audit_config if isinstance(audit_config, SelfAuditConfig) else SelfAuditConfig()
    audit_monitors: Dict[str, SelfAuditMonitor] = {}

    health_server: Optional[HealthMetricsServer] = None
    tg_task: Optional[asyncio.Task[Any]] = None
    tg_stop_event = asyncio.Event()
    contexts: Dict[str, AccountContext] = {}
    try:
        if resolved_health_port is not None:
            health_server = HealthMetricsServer(
                host=health_host,
                port=resolved_health_port,
                sqlite_path=state_db,
                telemetry_db_path=telemetry_db,
                audit_db_path=resolved_audit_db,
            )
            await health_server.start()
            health_server.record_heartbeat()
        symbols_by_acc: Dict[str, List[str]] = {acc_id: [] for acc_id in target_account_ids}
        for b in bindings:
            if b.account_id in symbols_by_acc and b.symbol not in symbols_by_acc[b.account_id]:
                symbols_by_acc[b.account_id].append(b.symbol)

        failed_accounts: Dict[str, str] = {}

        async def _report_startup_failure(
            account_id: str,
            reason: str,
            exc: BaseException,
            *,
            profile_ref: Optional[Any],
        ) -> None:
            """统一上报账号启动失败：健康端点标记 unhealthy + Telegram/通知器告警（幂等）。"""
            if health_server is not None and hasattr(health_server, "set_account_status"):
                try:
                    health_server.set_account_status(
                        account_id,
                        "unhealthy",
                        exchange=getattr(profile_ref, "exchange", None) if profile_ref is not None else None,
                        detail=f"startup_failed: {reason}",
                    )
                except Exception:  # noqa: BLE001
                    pass
            if notifier is not None and callable(getattr(notifier, "notify", None)):
                try:
                    res = notifier.notify(
                        "account_startup_failed",
                        f"账号 {account_id} 启动初始化失败（已标记 unhealthy）",
                        {
                            "account_id": account_id,
                            "status": "unhealthy",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                    if inspect.isawaitable(res):
                        await res
                except Exception:  # noqa: BLE001
                    pass

        for acc_id in target_account_ids:
            profile: Optional[Any] = None
            try:
                profile = registry.get(acc_id)
                acc_policy = _policy_from_profile(profile, default_policy=default_policy)
                acc_runner_cfg = runner_config_from_profile(
                    profile,
                    live=live,
                    confirm_live=confirm_live,
                    ws_enabled=ws_enabled,
                    missing_stop_loss_policy=missing_stop_loss_policy,
                    api_error_pause_threshold=api_error_pause_threshold,
                )
                # 影子/纸面账号（runner.shadow_mode=true）允许使用 mainnet 行情但不实盘下单，
                # 因此不受 live/confirm_live/allow_live 三重门控限制；下单仍被 shadow 门绝对拦截。
                shadow_only = bool(acc_runner_cfg.shadow_mode)
                if (
                    not profile.sandbox
                    and not shadow_only
                    and (not live or not confirm_live or not acc_policy.allow_live)
                ):
                    raise PermissionError(
                        f"账号 {acc_id!r} 配置为 live，必须同时满足 live=True、confirm_live=True 且 policy.allow_live=True"
                    )
                acc_bindings = [b for b in bindings if b.account_id == acc_id]
                eff_allow_oneway = (
                    bool(getattr(acc_runner_cfg, "allow_oneway_multi_strategy", False))
                    or bool(getattr(profile, "allow_oneway_multi_strategy", False))
                )
                hedge_warnings = validate_account_hedge_mode_bindings(
                    profile,
                    acc_bindings,
                    shadow_mode=shadow_only,
                    allow_oneway_multi_strategy=eff_allow_oneway,
                )
                if hedge_warnings and (not profile.sandbox) and (not shadow_only) and eff_allow_oneway:
                    try:
                        store.record_event(
                            f"__account__:{acc_id}",
                            "oneway_multi_strategy_override",
                            {
                                "account_id": acc_id,
                                "hedge_mode": False,
                                "allow_oneway_multi_strategy": True,
                                "warnings": list(hedge_warnings),
                            },
                            account_id=acc_id,
                        )
                    except Exception as _ev_exc:  # noqa: BLE001
                        logger.warning(
                            "写入 oneway_multi_strategy_override 审计事件失败 (%s): %s",
                            acc_id,
                            _ev_exc,
                        )
                    if notifier is not None and callable(getattr(notifier, "notify", None)):
                        try:
                            _nres = notifier.notify(
                                "oneway_multi_strategy_override",
                                f"账号 {acc_id} 单向持仓多策略并发已通过 allow_oneway_multi_strategy=True 显式放行",
                                {
                                    "account_id": acc_id,
                                    "allow_oneway_multi_strategy": True,
                                    "warnings": "; ".join(hedge_warnings),
                                },
                            )
                            if inspect.isawaitable(_nres):
                                await _nres
                        except Exception:  # noqa: BLE001
                            pass
                acc_is_paper = bool(
                    acc_runner_cfg.shadow_mode and acc_runner_cfg.shadow_execution == "paper"
                )
                raw_backend = router.get_backend(acc_id, expect_sandbox=profile.sandbox)
                if acc_is_paper and not bool(getattr(raw_backend, "is_paper_backend", False)):
                    from .paper_backend import PaperBackend, PaperConfig, ReadOnlyMarketDataProxy

                    fallback_shadow_eq: Optional[Any] = None
                    for _b in acc_bindings:
                        _se = (_b.extra or {}).get("shadow_equity")
                        if _se is not None:
                            fallback_shadow_eq = _se
                            break
                    _raw_paper_map = (profile.runner or {}).get("paper")
                    _paper_map = dict(_raw_paper_map) if isinstance(_raw_paper_map, Mapping) else {}
                    if shadow_only and _paper_map.get("state_path"):
                        _paper_map["state_path"] = ensure_shadow_isolated_path(
                            _paper_map["state_path"], shadow_mode=True
                        )
                    _def_paper_state = ensure_shadow_isolated_path(
                        str(state_dir / f"paper_exchange_{acc_id}.json"),
                        shadow_mode=shadow_only,
                    ) or str(state_dir / f"paper_exchange_{acc_id}_shadow.json")
                    paper_cfg = PaperConfig.from_mapping(
                        _paper_map or None,
                        fallback_equity=fallback_shadow_eq,
                        default_state_path=_def_paper_state,
                        default_audit_path=acc_runner_cfg.shadow_audit_path,
                        default_leverage=profile.leverage,
                    )
                    backend = PaperBackend(
                        ReadOnlyMarketDataProxy(raw_backend),
                        account_id=acc_id,
                        exchange=profile.exchange,
                        hedge_mode=bool(profile.hedge_mode),
                        config=paper_cfg,
                    )
                else:
                    backend = raw_backend
                if hasattr(backend, "load_markets") and callable(backend.load_markets):
                    await backend.load_markets()

                acc_symbols = list(symbols_by_acc.get(acc_id, ()))
                acc_precision_by_symbol: Dict[str, MarketPrecision] = {}
                if hasattr(backend, "market_precision") and callable(backend.market_precision):
                    for sym in acc_symbols:
                        try:
                            acc_precision_by_symbol[sym] = await backend.market_precision(sym)
                        except Exception:  # noqa: BLE001
                            pass
                atr_fn_by_strategy: Dict[str, Callable[[str], Any]] = {}
                atr_fn_by_symbol: Dict[str, Callable[[str], Any]] = {}
                # P1-5: active bindings first so atr_fn_by_symbol prefers active strategy,
                # while disabled bindings still register their dedicated atr_fn_by_strategy entry.
                ordered_bindings = [b for b in acc_bindings if b.enabled] + [
                    b for b in acc_bindings if not b.enabled
                ]
                for b in ordered_bindings:
                    b_tf, b_floor_tf, b_floor_mult = _resolve_atr_params(
                        b.strategy_name,
                        atr_timeframe=b.extra.get("atr_timeframe"),
                        atr_floor_timeframe=b.extra.get("atr_floor_timeframe"),
                        atr_floor_mult=(
                            Decimal(str(b.extra["atr_floor_mult"]))
                            if b.extra.get("atr_floor_mult") is not None
                            else Decimal("0.65")
                        ),
                    )
                    fn_for_binding = make_live_atr_fn(
                        backend,
                        timeframe=b_tf,
                        floor_timeframe=b_floor_tf,
                        floor_mult=b_floor_mult,
                    )
                    if b.strategy_id:
                        atr_fn_by_strategy[b.strategy_id] = fn_for_binding
                    if b.symbol not in atr_fn_by_symbol:
                        atr_fn_by_symbol[b.symbol] = fn_for_binding
                default_atr_fn = (
                    next(iter(atr_fn_by_symbol.values()))
                    if atr_fn_by_symbol
                    else make_live_atr_fn(backend, timeframe="4h")
                )

                async def _dispatch_atr_fn(
                    sym: str,
                    strategy_id: Optional[str] = None,
                    _strat_map: Dict[str, Callable[[str], Any]] = atr_fn_by_strategy,
                    _sym_map: Dict[str, Callable[[str], Any]] = atr_fn_by_symbol,
                    _default: Callable[[str], Any] = default_atr_fn,
                ) -> Decimal:
                    fn = (
                        _strat_map.get(strategy_id)
                        if strategy_id and strategy_id in _strat_map
                        else _sym_map.get(sym, _default)
                    )
                    res = fn(sym)
                    if inspect.isawaitable(res):
                        res = await res
                    return res

                acc_price_fn = make_live_price_fn(backend)
                acc_atr_fn = _dispatch_atr_fn
                private_ws = (
                    None
                    if acc_is_paper
                    else (
                        PrivateAccountWsBridge(acc_id, backend, acc_symbols)
                        if ws_enabled and acc_symbols
                        else None
                    )
                )
                if public_ws_pool is not None:
                    public_ws_pool.register_backend(
                        profile.exchange, backend, sandbox=profile.sandbox
                    )
                    for sym in acc_symbols:
                        public_ws_pool.subscribe(
                            profile.exchange,
                            sym,
                            backend=backend,
                            sandbox=profile.sandbox,
                        )
                acc_target_symbols = (
                    list(acc_symbols)
                    if acc_symbols
                    else [profile.default_symbol or "SOXL/USDT:USDT"]
                )
                mig_dirs: List[Path] = [state_dir]
                if str(state_db).strip() and str(state_db).strip() != ":memory:":
                    db_parent = Path(state_db).parent
                    if db_parent != state_dir:
                        mig_dirs.append(db_parent)
                for mig_dir in mig_dirs:
                    if mig_dir.exists():
                        for sym in acc_target_symbols:
                            try:
                                migrate_legacy_v32_state_if_needed(mig_dir, acc_id, sym)
                            except Exception as exc:  # noqa: BLE001
                                logger.warning("多账号状态迁移检查失败 (%s/%s): %s", acc_id, sym, exc)

                acc_asset_profiles: Dict[str, Any] = {}
                acc_symbol_audit_configs: Dict[str, SelfAuditConfig] = {}
                acc_regime_bridges: Dict[str, Any] = {}
                acc_leverage_controllers: Dict[str, Any] = {}
                acc_rb: Optional[Any] = None
                acc_vl: Optional[Any] = None
                acc_lc: Optional[Any] = None
                acc_is_dry = bool(acc_runner_cfg.shadow_mode or profile.sandbox)
                acc_regime_cb = _make_regime_allocation_callback(
                    telemetry_store,
                    account_id=acc_id,
                    dry_run=acc_is_dry,
                )
                is_multi_sym_acc = len(acc_target_symbols) > 1
                for sym in acc_target_symbols:
                    sym_prof = asset_profile_registry.resolve(sym)
                    acc_asset_profiles[sym] = sym_prof
                    acc_symbol_audit_configs[sym] = build_audit_config(sym_prof, eff_audit_cfg)
                    sym_rb, sym_vl, sym_lc = build_routing_v32_components(
                        resolved_strategies,
                        account_id=acc_id,
                        symbol=sym,
                        multi_symbol_scoped=is_multi_sym_acc,
                        shadow_mode=shadow_only,
                        on_snapshot_recorded=acc_regime_cb,
                        store=store,
                        default_virtual_ledger_backend="sqlite" if store is not None else "json",
                    )
                    if sym_vl is not None:
                        _vl_state_path = getattr(sym_vl, "state_path", None)
                        if _vl_state_path is not None:
                            file_locks.acquire(_vl_state_path)
                    if sym_rb is not None:
                        if acc_regime_cb is not None and getattr(sym_rb, "_on_snapshot_recorded", None) is None:
                            sym_rb._on_snapshot_recorded = acc_regime_cb
                        if getattr(sym_rb, "_router", None) is None:
                            await _bootstrap_regime_bridge_on_startup(
                                sym_rb,
                                backend,
                                sym,
                                notifier=notifier,
                                shadow_mode=bool(acc_runner_cfg.shadow_mode),
                            )
                        acc_regime_bridges[sym] = sym_rb
                        if acc_rb is None:
                            acc_rb = sym_rb
                    if sym_vl is not None:
                        if acc_vl is None:
                            acc_vl = sym_vl
                        else:
                            sym_sids = (
                                sym_rb.routing_policy.strategy_ids
                                if (sym_rb is not None and getattr(sym_rb, "routing_policy", None) is not None)
                                else ()
                            )
                            for _sid in sym_sids:
                                acc_vl.get_position(_sid, symbol=sym)
                            if sym_sids:
                                acc_vl.save()
                    if sym_lc is not None:
                        if sym_rb is not None:
                            _hist_bars = getattr(sym_rb, "_history_bars", ())
                            if _hist_bars and callable(getattr(sym_lc, "update_daily_bars", None)):
                                sym_lc.update_daily_bars(_hist_bars)
                        acc_leverage_controllers[sym] = sym_lc
                        if acc_lc is None:
                            acc_lc = sym_lc

                acc_audit_cfg = resolve_account_audit_config(
                    account_id=acc_id,
                    account_profile=profile,
                    raw_strategies_dict=raw_strategies_dict,
                    symbol_audit_configs=acc_symbol_audit_configs,
                    base_audit_cfg=eff_audit_cfg,
                )
                acc_audit_monitor = SelfAuditMonitor(
                    account_id=acc_id,
                    config=acc_audit_cfg,
                    journal=audit_journal,
                    symbol_configs=acc_symbol_audit_configs or None,
                )
                acc_audit_monitor.load_state()
                audit_monitors[acc_id] = acc_audit_monitor

                acc_portfolio_allocator = build_portfolio_allocator(
                    resolved_strategies,
                    account_id=acc_id,
                    on_snapshot_recorded=acc_regime_cb,
                )
                if acc_portfolio_allocator is not None:
                    if (
                        acc_regime_cb is not None
                        and getattr(acc_portfolio_allocator, "_on_snapshot_recorded", None) is None
                    ):
                        acc_portfolio_allocator._on_snapshot_recorded = acc_regime_cb
                    try:
                        acc_portfolio_allocator.refresh_if_due(int(time.time() * 1000))
                    except Exception as _pa_exc:  # noqa: BLE001
                        logger.warning("账号 %s PortfolioRiskAllocator 启动刷新异常（已隔离）: %s", acc_id, _pa_exc)

                runner = ExecutionRunner(
                    policy=acc_policy,
                    store=store,
                    backend=backend,
                    execution_guard=ExecutionGuard(
                        ExecutionGuardConfig(dynamic_refresh_enabled=bool(macro_events_dynamic))
                    ),
                    config=acc_runner_cfg,
                    notifier=notifier,
                    account_id=acc_id,
                    client_id_prefix=profile.client_id_prefix or None,
                    portfolio_risk_guard=portfolio_guard,
                    hedge_mode=profile.hedge_mode,
                    allow_virtual_subledger_concurrency=profile.allow_virtual_subledger_concurrency,
                    public_ws_pool=public_ws_pool,
                    private_ws_bridge=private_ws,
                    regime_bridge=acc_rb,
                    regime_bridges=acc_regime_bridges or None,
                    virtual_ledger=acc_vl,
                    leverage_controller=acc_lc,
                    leverage_controllers=acc_leverage_controllers or None,
                    audit_monitor=acc_audit_monitor,
                    asset_profiles=acc_asset_profiles or None,
                    asset_profile_registry=asset_profile_registry,
                    portfolio_allocator=acc_portfolio_allocator,
                    telemetry_store=telemetry_store,
                    health_server=health_server,
                )
                runner._public_ws_sandbox = bool(profile.sandbox)
                contexts[acc_id] = AccountContext(
                    account_id=acc_id,
                    exchange=profile.exchange,
                    environment=profile.environment,
                    runner=runner,
                    risk_guard=runner.risk_guard,
                    private_ws=private_ws,
                    audit_draining=bool(acc_audit_monitor.draining_active),
                    audit_draining_reason=acc_audit_monitor.draining_reason,
                    audit_monitor=acc_audit_monitor,
                    api_error_breaker=ApiErrorBreaker(threshold=int(api_error_pause_threshold)),
                    client_id_prefix=profile.client_id_prefix,
                    symbols=acc_symbols,
                    price_fn=acc_price_fn,
                    atr_fn=acc_atr_fn,
                    precision_by_symbol=acc_precision_by_symbol or None,
                )
                if health_server is not None:
                    _exec_mode = (
                        "paper"
                        if acc_is_paper
                        else ("shadow" if acc_runner_cfg.shadow_mode else "live")
                    )
                    _hs_kwargs: Dict[str, Any] = {
                        "exchange": profile.exchange,
                        "execution_mode": _exec_mode,
                    }
                    if bool(getattr(backend, "is_paper_backend", False)) and callable(
                        getattr(backend, "status_summary", None)
                    ):
                        try:
                            _p_sum = backend.status_summary()
                            if isinstance(_p_sum, Mapping):
                                if _p_sum.get("equity") is not None:
                                    _hs_kwargs["paper_equity"] = _p_sum.get("equity")
                                if "open_positions_count" in _p_sum:
                                    _hs_kwargs["paper_open_positions"] = int(_p_sum["open_positions_count"])
                                elif isinstance(_p_sum.get("open_positions"), (list, tuple, dict)):
                                    _hs_kwargs["paper_open_positions"] = len(_p_sum["open_positions"])
                                if "open_orders_count" in _p_sum:
                                    _hs_kwargs["paper_open_orders"] = int(_p_sum["open_orders_count"])
                                elif isinstance(_p_sum.get("open_orders"), (list, tuple, dict)):
                                    _hs_kwargs["paper_open_orders"] = len(_p_sum["open_orders"])
                        except Exception:  # noqa: BLE001
                            pass
                    health_server.set_account_status(acc_id, "ok", **_hs_kwargs)
            except PermissionError:
                raise
            except RuntimeError as rt_exc:
                if "排他锁冲突" in str(rt_exc):
                    raise
                err_reason = f"{type(rt_exc).__name__}: {rt_exc}"
                failed_accounts[acc_id] = err_reason
                logger.warning(
                    "账号 %s 启动初始化失败（已标记 unhealthy 并隔离，其余健康账号继续启动）: %s",
                    acc_id,
                    err_reason,
                )
                await _report_startup_failure(
                    acc_id, err_reason, rt_exc, profile_ref=profile
                )
                continue
            except Exception as exc:  # noqa: BLE001
                err_reason = f"{type(exc).__name__}: {exc}"
                failed_accounts[acc_id] = err_reason
                logger.warning(
                    "账号 %s 启动初始化失败（已标记 unhealthy 并隔离，其余健康账号继续启动）: %s",
                    acc_id,
                    err_reason,
                )
                await _report_startup_failure(acc_id, err_reason, exc, profile_ref=profile)
                continue

        if not contexts:
            raise RuntimeError(
                f"所有目标账号初始化均失败，无法启动 multi-watch: {failed_accounts}"
            )

        scanners: List[StrategyScanner] = []
        sup_rb: Optional[Any] = None
        sup_vl: Optional[Any] = None
        sup_lc: Optional[Any] = None
        for ctx in contexts.values():
            if sup_rb is None and getattr(ctx.runner, "regime_bridge", None) is not None:
                sup_rb = ctx.runner.regime_bridge
            if sup_vl is None and getattr(ctx.runner, "virtual_ledger", None) is not None:
                sup_vl = ctx.runner.virtual_ledger
            if sup_lc is None and getattr(ctx.runner, "leverage_controller", None) is not None:
                sup_lc = ctx.runner.leverage_controller

        for b in bindings:
            if b.account_id not in contexts:
                logger.warning(
                    "跳过策略 %s：所属账号 %s 启动初始化失败（unhealthy）",
                    b.strategy_id,
                    b.account_id,
                )
                continue
            profile = registry.get(b.account_id)
            ctx_for_b = contexts.get(b.account_id)
            b_runner = ctx_for_b.runner if ctx_for_b is not None else None
            b_asset_profile = (
                (getattr(b_runner, "asset_profiles", None) or {}).get(b.symbol)
                if b_runner is not None
                else None
            )
            if b_asset_profile is None:
                b_asset_profile = asset_profile_registry.resolve(b.symbol)
            b_rb = (
                (getattr(b_runner, "regime_bridges", None) or {}).get(b.symbol)
                if b_runner is not None
                else None
            )
            if b_rb is None and b_runner is not None:
                b_rb = getattr(b_runner, "regime_bridge", None)
            b_lc = (
                (getattr(b_runner, "leverage_controllers", None) or {}).get(b.symbol)
                if b_runner is not None
                else None
            )
            if b_lc is None and b_runner is not None:
                b_lc = getattr(b_runner, "leverage_controller", None)
            sc_cfg = StrategyScannerConfig(
                strategy_id=b.strategy_id,
                account_id=b.account_id,
                environment=b.environment,
                strategy_name=b.strategy_name,
                symbol=b.symbol,
                exchange=profile.exchange,
                market_type=profile.margin_mode,
                live=not profile.sandbox,
                shadow=bool(getattr(getattr(b_runner, "config", None), "shadow_mode", True)),
                shadow_execution=str(
                    getattr(getattr(b_runner, "config", None), "shadow_execution", "intercept")
                    or "intercept"
                ),
                enabled=b.enabled,
                scan_interval_sec=b.scan_interval_sec,
                max_capital_quote=b.max_capital_quote,
                asset_profile=b_asset_profile,
                **_scanner_kwargs_from_extra(b.extra, strategy_name=b.strategy_name),
            )
            _notify_cb = getattr(notifier, "notify", None) if notifier is not None else None
            scanners.append(
                StrategyScanner(
                    sc_cfg,
                    regime_bridge=b_rb,
                    virtual_ledger=getattr(b_runner, "virtual_ledger", None) if b_runner is not None else None,
                    leverage_controller=b_lc,
                    notify_fn=_notify_cb,
                    audit_monitor=audit_monitors.get(b.account_id),
                    asset_profile=b_asset_profile,
                    portfolio_allocator=getattr(b_runner, "portfolio_allocator", None) if b_runner is not None else None,
                    telemetry_store=telemetry_store,
                )
            )

        supervisor = MultiAccountSupervisor(
            contexts=contexts,
            store=store,
            portfolio_risk_guard=portfolio_guard,
            public_ws_pool=public_ws_pool,
            scanners=scanners,
            regime_bridge=sup_rb,
            virtual_ledger=sup_vl,
            leverage_controller=sup_lc,
            notify_fn=getattr(notifier, "notify", None) if notifier is not None else None,
            audit_monitors=audit_monitors,
            audit_journal=audit_journal,
            health_server=health_server,
            telemetry_store=telemetry_store,
            paper_digest_interval_sec=paper_digest_interval_sec,
            unhealthy_accounts=failed_accounts,
            daily_briefing_config_path=(
                str(resolved_strategies)
                if isinstance(resolved_strategies, (str, Path))
                else None
            ),
        )

        if telegram_controller is not None:
            if hasattr(telegram_controller, "supervisor"):
                telegram_controller.supervisor = supervisor
            run_polling_fn = getattr(telegram_controller, "run_polling", None)
            if callable(run_polling_fn):
                tg_task = asyncio.create_task(
                    _supervise_telegram_polling(
                        run_polling_fn,
                        supervisor=supervisor,
                        stop_event=tg_stop_event,
                        notifier=notifier,
                    )
                )

        if notifier is not None and callable(getattr(notifier, "notify", None)):
            try:
                res = notifier.notify(
                    "runner_resumed",
                    "exbot 多账号多策略守护已启动",
                    {
                        "accounts": ", ".join(supervisor.list_account_ids()),
                        "strategies": ", ".join(
                            s.config.strategy_id for s in supervisor.list_scanners()
                        )
                        or "-",
                        "poll_interval_sec": poll_interval_sec,
                        "ws_enabled": bool(ws_enabled),
                    },
                )
                if inspect.isawaitable(res):
                    await res
            except Exception:  # noqa: BLE001
                pass

        deadman_hb = DeadManHeartbeatManager(heartbeat_url=heartbeat_url)
        _orig_step_account = getattr(supervisor, "step_account", None)
        if callable(_orig_step_account):
            async def _step_account_with_watchdog(*args: Any, **kwargs: Any) -> Any:
                step_res = await _orig_step_account(*args, **kwargs)
                deadman_hb.on_reconcile_completed()
                return step_res

            supervisor.step_account = _step_account_with_watchdog  # type: ignore[method-assign]
        deadman_hb.notify_ready()

        try:
            return await supervisor.run(
                poll_interval_sec=poll_interval_sec,
                max_iterations=max_iterations,
                stop_event=eff_stop,
            )
        finally:
            deadman_hb.notify_stopping()
            await deadman_hb.close()
    finally:
        # P1-03: SIGTERM 优雅停机先撤销所有未成交（filled_qty == 0）的 entering 挂单
        if eff_stop.is_set() and shutdown_cancel_entering and contexts:
            await _cancel_unfilled_entering_on_shutdown(
                contexts,
                global_enabled=bool(shutdown_cancel_entering),
            )
        # P1-03: 停机 Telegram 通知设置 3.0s 硬超时，防止网络阻塞导致 SIGKILL
        if notifier is not None and eff_stop.is_set() and callable(getattr(notifier, "notify", None)):
            try:
                res = notifier.notify(
                    "runner_paused",
                    "exbot 多账号多策略守护已优雅停机",
                    {"accounts": ", ".join(target_account_ids)},
                )
                if inspect.isawaitable(res):
                    await asyncio.wait_for(res, timeout=3.0)
            except asyncio.TimeoutError:
                logger.warning("停机 Telegram 通知超过 3.0s 硬上限，已中止等待继续优雅停机")
            except Exception as exc:  # noqa: BLE001
                logger.warning("停机 Telegram 通知发送失败（已忽略继续停机）: %s", exc)
        if tg_task is not None:
            tg_stop_event.set()
            tg_task.cancel()
            await asyncio.gather(tg_task, return_exceptions=True)
        if health_server is not None:
            await health_server.stop()
        if cleanup_signals is not None:
            cleanup_signals()
        for _ctx in contexts.values():
            _backend = getattr(getattr(_ctx, "runner", None), "backend", None)
            if bool(getattr(_backend, "is_paper_backend", False)):
                _save_fn = getattr(_backend, "save_state", None)
                if callable(_save_fn):
                    try:
                        _save_fn()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "PaperBackend 优雅停机状态刷盘失败 (%s): %s",
                            getattr(_ctx, "account_id", "?"),
                            exc,
                        )
        await router.close_all()
        # P1-03: 关闭 SQLite 前执行 wal_checkpoint(TRUNCATE)
        if telemetry_store is not None:
            _wal_checkpoint_truncate(telemetry_store, "telemetry_store")
            telemetry_store.close()
        _wal_checkpoint_truncate(audit_journal, "audit_journal")
        audit_journal.close()
        _wal_checkpoint_truncate(store, "state_store")
        store.close()
        file_locks.release_all()
