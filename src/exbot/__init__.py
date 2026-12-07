# -*- coding: utf-8 -*-
"""exbot —— 个人半自动交易编排层。

职责边界：
* 人 + AI 负责市场分析与方向决策，签发结构化的 :class:`TradeIntent`；
* ``exbot`` 负责宏观/开盘执行护栏（:class:`ExecutionGuard`）、风控预检
  （:class:`RiskGuard`）、状态机与原生 Stop-Market 调度（:class:`ExecutionRunner`）、
  持久化审计（:class:`IntentStore`）与 CLI；
* 底层下单与交易所差异全部委托给 :mod:`exexec`。
"""

from __future__ import annotations

from .guards import (
    DEFAULT_MACRO_EVENTS_2026,
    ExecutionGuard,
    ExecutionGuardConfig,
    GuardEvaluation,
    MacroEvent,
    et_to_utc_ms,
    is_us_dst_utc,
    is_us_open_window,
    to_et_datetime,
)
from .intent import (
    ExecutionMode,
    IntentStatus,
    TakeProfitTarget,
    TradeDirection,
    TradeIntent,
)
from .live import (
    build_live_binance_backend,
    load_binance_secrets,
    make_live_atr_fn,
    make_live_price_fn,
    run_live_daemon,
)
from .risk import (
    AccountRiskPolicy,
    RiskCheckContext,
    RiskCheckResult,
    RiskGuard,
)
from .runner import (
    AdapterBackend,
    DryRunBackend,
    ExecutionBackend,
    ExecutionPlan,
    ExecutionRunner,
    PlannedOrder,
    ReconcileSummary,
    RunnerConfig,
    build_execution_plan,
    default_precision_for_symbol,
)
from .store import IntentRecord, IntentStore
from .ws_state import WsStateBridge
from .strategy_scanner import (
    ScanResult,
    StrategyScanner,
    StrategyScannerConfig,
    bars_from_ohlcv_rows,
)
from .telegram import (
    DEFAULT_BOT_COMMANDS,
    ExecutionNotifier,
    TelegramBotController,
    TelegramConfig,
    TelegramNotifier,
    build_notification_reply_markup,
    format_notification_message,
    load_telegram_config,
)

__all__ = [
    "ExecutionMode",
    "IntentStatus",
    "TakeProfitTarget",
    "TradeDirection",
    "TradeIntent",
    "AccountRiskPolicy",
    "RiskCheckContext",
    "RiskCheckResult",
    "RiskGuard",
    "MacroEvent",
    "ExecutionGuardConfig",
    "GuardEvaluation",
    "ExecutionGuard",
    "DEFAULT_MACRO_EVENTS_2026",
    "et_to_utc_ms",
    "is_us_dst_utc",
    "to_et_datetime",
    "is_us_open_window",
    "IntentRecord",
    "IntentStore",
    "ScanResult",
    "StrategyScanner",
    "StrategyScannerConfig",
    "bars_from_ohlcv_rows",
    "RunnerConfig",
    "PlannedOrder",
    "ExecutionPlan",
    "ReconcileSummary",
    "ExecutionBackend",
    "DryRunBackend",
    "AdapterBackend",
    "ExecutionRunner",
    "WsStateBridge",
    "build_execution_plan",
    "default_precision_for_symbol",
    "load_binance_secrets",
    "build_live_binance_backend",
    "make_live_price_fn",
    "make_live_atr_fn",
    "run_live_daemon",
    "DEFAULT_BOT_COMMANDS",
    "TelegramConfig",
    "ExecutionNotifier",
    "TelegramNotifier",
    "TelegramBotController",
    "build_notification_reply_markup",
    "format_notification_message",
    "load_telegram_config",
]
