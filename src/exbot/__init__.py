# -*- coding: utf-8 -*-
"""exbot —— 个人半自动交易编排层与多账号并发框架。

职责边界：
* 人 + AI 负责市场分析与方向决策，签发结构化的 :class:`TradeIntent`；
* ``exbot`` 负责宏观/开盘执行护栏（:class:`ExecutionGuard`）、账户/组合双层风控
  （:class:`RiskGuard` / :class:`PortfolioRiskGuard`）、显式状态机（:mod:`exbot.state_machine`）、
  模块化执行编排（:class:`ExecutionRunner`）、多账号隔离上下文（:class:`AccountContext`）、
  多策略并发调度（:class:`MultiAccountSupervisor`）、公私分离 WS 总线（:class:`PublicMarketWsPool` /
  :class:`PrivateAccountWsBridge`）、持久化审计（:class:`IntentStore`）与 CLI；
* 底层下单与交易所差异全部委托给 :mod:`exexec`。
"""

from __future__ import annotations

from .account_context import AccountContext, ApiErrorBreaker
from .chaser import (
    clamp_chase_price,
    compute_chase_qty,
    maker_chase_target_price,
    taker_chase_target_price,
)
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
    AccountBackendRouter,
    build_live_backend,
    build_live_binance_backend,
    build_live_okx_backend,
    install_graceful_shutdown_handlers,
    load_binance_secrets,
    load_okx_secrets,
    make_live_atr_fn,
    make_live_price_fn,
    run_live_daemon,
    run_multi_account_daemon,
)
from .logging_setup import (
    JsonLogFormatter,
    SecretMaskingFilter,
    configure_logging,
    mask_secrets,
)
from .maker_executor import (
    MakerEntryExecutor,
    MakerPlaceOutcome,
    MakerPlaceStatus,
)
from .planner import (
    DEFAULT_STOP_LIMIT_SLIPPAGE_PCT,
    ExecutionPlan,
    PlannedOrder,
    build_execution_plan,
    default_precision_for_symbol,
)
from .reconciler import (
    ReconcileSummary,
    calc_realized_pnl,
    compute_expected_positions,
    detect_orphan_orders,
    detect_position_drifts,
)
from .risk import (
    AccountRiskPolicy,
    PortfolioRiskCheckResult,
    PortfolioRiskGuard,
    PortfolioRiskPolicy,
    RiskCheckContext,
    RiskCheckResult,
    RiskGuard,
)
from .runner import (
    AdapterBackend,
    DryRunBackend,
    ExecutionBackend,
    ExecutionRunner,
    RunnerConfig,
)
from .state_machine import (
    ACTIVE_STATUSES,
    ALLOWED_TRANSITIONS,
    TERMINAL_STATUSES,
    InvalidTransitionError,
    assert_transition,
    can_transition,
)
from .store import IntentRecord, IntentStore
from .strategy_scanner import (
    ScanResult,
    StrategyScanner,
    StrategyScannerConfig,
    bars_from_ohlcv_rows,
)
from .supervisor import (
    MultiAccountSupervisor,
    StrategyBinding,
    load_strategies_config,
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
from .trailing import compute_breakeven_stop_price, compute_trailing_stop_price
from .ws_state import (
    PrivateAccountWsBridge,
    PublicMarketWsPool,
    WsStateBridge,
)

__all__ = [
    "ExecutionMode",
    "IntentStatus",
    "TakeProfitTarget",
    "TradeDirection",
    "TradeIntent",
    "ALLOWED_TRANSITIONS",
    "ACTIVE_STATUSES",
    "TERMINAL_STATUSES",
    "InvalidTransitionError",
    "can_transition",
    "assert_transition",
    "AccountRiskPolicy",
    "RiskCheckContext",
    "RiskCheckResult",
    "RiskGuard",
    "PortfolioRiskPolicy",
    "PortfolioRiskCheckResult",
    "PortfolioRiskGuard",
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
    "DEFAULT_STOP_LIMIT_SLIPPAGE_PCT",
    "RunnerConfig",
    "PlannedOrder",
    "ExecutionPlan",
    "ReconcileSummary",
    "compute_expected_positions",
    "detect_position_drifts",
    "detect_orphan_orders",
    "calc_realized_pnl",
    "maker_chase_target_price",
    "taker_chase_target_price",
    "clamp_chase_price",
    "compute_chase_qty",
    "MakerPlaceStatus",
    "MakerPlaceOutcome",
    "MakerEntryExecutor",
    "compute_trailing_stop_price",
    "compute_breakeven_stop_price",
    "ExecutionBackend",
    "DryRunBackend",
    "AdapterBackend",
    "ExecutionRunner",
    "ApiErrorBreaker",
    "AccountContext",
    "StrategyBinding",
    "load_strategies_config",
    "MultiAccountSupervisor",
    "WsStateBridge",
    "PublicMarketWsPool",
    "PrivateAccountWsBridge",
    "build_execution_plan",
    "default_precision_for_symbol",
    "load_binance_secrets",
    "load_okx_secrets",
    "build_live_binance_backend",
    "build_live_okx_backend",
    "build_live_backend",
    "AccountBackendRouter",
    "install_graceful_shutdown_handlers",
    "make_live_price_fn",
    "make_live_atr_fn",
    "run_live_daemon",
    "run_multi_account_daemon",
    "SecretMaskingFilter",
    "JsonLogFormatter",
    "mask_secrets",
    "configure_logging",
    "DEFAULT_BOT_COMMANDS",
    "TelegramConfig",
    "ExecutionNotifier",
    "TelegramNotifier",
    "TelegramBotController",
    "build_notification_reply_markup",
    "format_notification_message",
    "load_telegram_config",
]
