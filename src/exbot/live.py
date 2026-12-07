# -*- coding: utf-8 -*-
"""exbot 受控实盘入口与实时行情/ATR 适配器工厂。

从 ``.env`` 或进程环境变量加载 ``BINANCE_API_KEY`` / ``BINANCE_API_SECRET``，
构造 ``BinanceAdapter`` -> :class:`~exbot.runner.AdapterBackend`，并提供
实时 ``price_fn`` / ``atr_fn`` 以及受控实盘守护循环 :func:`run_live_daemon`。

安全约定：
* 绝不打印或记录密钥明文（统一使用 :class:`exexec.exchanges.base.Secrets` 掩码）；
* 实盘启动前仍强制执行 ``policy.allow_live`` 与 ``confirm_live`` 门控。
"""

from __future__ import annotations

import asyncio
import math
import os
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, Optional, Sequence

from dotenv import dotenv_values

from exdata.technicals import atr as compute_wilder_atr
from exexec.exchanges.base import Secrets
from exexec.exchanges.binance import BinanceAdapter
from exexec.models import MarginMode, MarketPrecision, to_decimal

from .guards import ExecutionGuard, ExecutionGuardConfig
from .risk import AccountRiskPolicy
from .runner import AdapterBackend, ExecutionRunner, ReconcileSummary, RunnerConfig
from .store import IntentStore
from .telegram import TelegramBotController, TelegramNotifier, load_telegram_config

__all__ = [
    "load_binance_secrets",
    "load_okx_secrets",
    "build_live_binance_backend",
    "build_live_okx_backend",
    "build_live_backend",
    "make_live_price_fn",
    "make_live_atr_fn",
    "run_live_daemon",
]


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
    atr_timeframe: str = "4h",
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
    missing_stop_loss_policy: str = "none",
    api_error_pause_threshold: int = 5,
) -> list[ReconcileSummary]:
    """受控实盘轮询守护入口：加载密钥 -> 初始化市场精度 -> 启动 Telegram -> 执行 run_loop。"""
    if not confirm_live or not policy.allow_live:
        raise PermissionError(
            "拒绝启动实盘守护: 必须同时满足 confirm_live=True 且 policy.allow_live=True"
        )

    eff_lev = int(leverage) if leverage is not None else max(1, math.ceil(policy.max_leverage))
    backend = backend_override or build_live_backend(
        exchange,
        symbol,
        margin_mode=margin_mode,
        leverage=eff_lev,
        sandbox=sandbox,
        env_path=env_path,
    )
    store = IntentStore(state_db)
    tg_ctrl: Optional[TelegramBotController] = None
    notifier: Optional[TelegramNotifier] = None
    if enable_telegram:
        tg_cfg = load_telegram_config(env_path=env_path)
        if tg_cfg is not None:
            notifier = TelegramNotifier(tg_cfg)
            tg_ctrl = TelegramBotController(tg_cfg, notifier=notifier)

    try:
        await backend.load_markets()
        target_symbols = sorted(
            {symbol}
            | set(symbols or ())
            | {r.intent.symbol for r in store.list_non_terminal_intents()}
        )
        precision_by_symbol: Dict[str, MarketPrecision] = {}
        for sym in target_symbols:
            precision_by_symbol[sym] = await backend.market_precision(sym)

        runner = ExecutionRunner(
            policy=policy,
            store=store,
            backend=backend,
            execution_guard=ExecutionGuard(
                ExecutionGuardConfig(dynamic_refresh_enabled=bool(macro_events_dynamic))
            ),
            config=RunnerConfig(
                confirm_live=True,
                ws_enabled=bool(ws_enabled),
                ws_poll_interval_sec=float(ws_poll_interval_sec),
                ws_stale_ms=int(ws_stale_ms),
                missing_stop_loss_policy=missing_stop_loss_policy,
                api_error_pause_threshold=int(api_error_pause_threshold),
            ),
            notifier=notifier,
        )
        price_fn = make_live_price_fn(backend)
        scanner_strat = getattr(getattr(strategy_scanner, "config", None), "strategy_name", None)
        if atr_floor_timeframe is not None:
            eff_floor_tf: Optional[str] = atr_floor_timeframe
            eff_floor_mult = atr_floor_mult
        elif atr_timeframe == "30m" and scanner_strat == "Dual_Mode_Regime_Router":
            eff_floor_tf = "4h"
            eff_floor_mult = Decimal("0.35")
        elif atr_timeframe == "30m":
            eff_floor_tf = "1h"
            eff_floor_mult = atr_floor_mult
        else:
            eff_floor_tf = None
            eff_floor_mult = atr_floor_mult
        atr_fn = make_live_atr_fn(
            backend,
            timeframe=atr_timeframe,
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
        return await runner.run_loop(
            poll_interval_sec=poll_interval_sec,
            max_iterations=max_iterations,
            stop_event=stop_event,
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
        await backend.close()
        store.close()
