# -*- coding: utf-8 -*-
"""exbot CLI（``python -m exbot``）。

退出码约定：
* ``0`` —— 成功；
* ``1`` —— 参数/校验/风控拒绝；
* ``2`` —— 运行期异常。

``--json`` 模式下 stdout 只输出单行 JSON（``schema_version: 1``），
失败时 stdout 为空、错误信息走 stderr。
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import inspect
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import yaml

from exexec.models import MarginMode, MarketPrecision, to_decimal

from .daily_briefing import DailyBriefingScheduler
from .guards import ExecutionGuard, ExecutionGuardConfig
from .intent import TradeIntent
from .live import (
    build_live_backend,
    build_live_binance_backend,
    install_graceful_shutdown_handlers,
    make_live_atr_fn,
    make_live_price_fn,
)

_ORIG_BUILD_LIVE_BINANCE_BACKEND = build_live_binance_backend


def _build_cli_live_backend(exchange: str, symbol: str, **kwargs: Any) -> Any:
    """统一通过 build_live_backend 按交易所路由，同时兼容单测对 build_live_binance_backend 的 monkeypatch。"""
    ex = str(exchange or "binance").strip().lower()
    if ex == "binance" and build_live_binance_backend is not _ORIG_BUILD_LIVE_BINANCE_BACKEND:
        return build_live_binance_backend(symbol, **kwargs)
    return build_live_backend(ex, symbol, **kwargs)
from .logging_setup import configure_logging, mask_secrets
from .risk import AccountRiskPolicy, RiskCheckContext, RiskGuard
from .runner import (
    DryRunBackend,
    ExecutionRunner,
    RunnerConfig,
    build_execution_plan,
    default_precision_for_symbol,
)
from .store import IntentStore
from .strategy_scanner import StrategyScanner, StrategyScannerConfig
from .telegram import PaperTaggedNotifier, TelegramBotController, TelegramNotifier, load_telegram_config

__version__ = "0.1.0"

EXIT_OK = 0
EXIT_VALIDATION = 1
EXIT_RUNTIME = 2


class _SilentArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


def _default_policy() -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
        allow_live=False,
        kill_switch=False,
    )


def _load_policy(path: Optional[str]) -> AccountRiskPolicy:
    if not path:
        return _default_policy()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"policy 文件根节点必须是映射: {path}")
    return AccountRiskPolicy(
        max_single_risk_quote=to_decimal(raw["max_single_risk_quote"]) or Decimal("500"),
        max_daily_loss_quote=to_decimal(raw["max_daily_loss_quote"]) or Decimal("1500"),
        max_open_positions=int(raw.get("max_open_positions", 3)),
        max_leverage=to_decimal(raw.get("max_leverage", "3")) or Decimal("3"),
        allow_live=bool(raw.get("allow_live", False)),
        kill_switch=bool(raw.get("kill_switch", False)),
        max_single_risk_pct=(
            to_decimal(raw["max_single_risk_pct"])
            if raw.get("max_single_risk_pct") is not None
            else None
        ),
        max_daily_loss_pct=(
            to_decimal(raw["max_daily_loss_pct"])
            if raw.get("max_daily_loss_pct") is not None
            else None
        ),
    )


def _default_precision(symbol: str) -> MarketPrecision:
    return default_precision_for_symbol(symbol)


def _emit(payload: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        out = {"schema_version": 1, **payload}
        sys.stdout.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
    else:
        for k, v in payload.items():
            sys.stdout.write(f"{k}: {v}\n")


def _resolve_ref_price(intent: TradeIntent, raw_ref: Optional[str]) -> Decimal:
    if raw_ref:
        parsed = to_decimal(raw_ref)
        if parsed is None or parsed <= Decimal("0"):
            raise ValueError(f"--ref-price 必须 > 0，当前 {raw_ref!r}")
        return parsed
    if intent.entry_price is not None:
        return intent.entry_price
    if intent.entry_zone is not None:
        return (intent.entry_zone[0] + intent.entry_zone[1]) / Decimal("2")
    raise ValueError("缺少参考入场价: 请通过 --ref-price 指定或在 intent 中提供 entry_price / entry_zone")


def _cmd_check(args: argparse.Namespace) -> int:
    intent = TradeIntent.from_yaml(args.intent)
    policy = _load_policy(args.policy)
    guard = ExecutionGuard(
        ExecutionGuardConfig(
            macro_blackout_enabled=not args.no_macro_blackout,
            us_open_cap_enabled=not args.no_us_open_cap,
        )
    )
    risk = RiskGuard(policy, execution_guard=guard)
    ref_px = _resolve_ref_price(intent, args.ref_price)
    ts_ms = int(args.ts_ms) if args.ts_ms is not None else int(time.time() * 1000)
    prec = _default_precision(intent.symbol)
    ctx = RiskCheckContext(
        daily_realized_pnl=to_decimal(args.daily_pnl) or Decimal("0"),
        open_positions_count=int(args.open_positions),
        market_precision=prec,
        reference_price=ref_px,
        ts_ms=ts_ms,
    )
    res = risk.validate(intent, ctx)
    payload = {
        "command": "check",
        "intent_id": intent.intent_id,
        "approved": res.approved,
        "reasons": list(res.reasons),
        "quantized_entry": str(res.quantized_entry),
        "quantized_stop_loss": str(res.quantized_stop_loss),
        "suggested_qty": str(res.suggested_qty),
        "estimated_notional": str(res.estimated_notional),
        "estimated_max_loss": str(res.estimated_max_loss),
        "effective_leverage": str(res.effective_leverage),
        "us_open_capped": res.us_open_capped,
        "macro_blackout_event": res.macro_blackout_event,
    }
    _emit(payload, args.json)
    return EXIT_OK if res.approved else EXIT_VALIDATION


def _cmd_plan(args: argparse.Namespace) -> int:
    intent = TradeIntent.from_yaml(args.intent)
    policy = _load_policy(args.policy)
    guard = ExecutionGuard(
        ExecutionGuardConfig(
            macro_blackout_enabled=not args.no_macro_blackout,
            us_open_cap_enabled=not args.no_us_open_cap,
        )
    )
    risk = RiskGuard(policy, execution_guard=guard)
    ref_px = _resolve_ref_price(intent, args.ref_price)
    ts_ms = int(args.ts_ms) if args.ts_ms is not None else int(time.time() * 1000)
    prec = _default_precision(intent.symbol)
    ctx = RiskCheckContext(
        daily_realized_pnl=to_decimal(args.daily_pnl) or Decimal("0"),
        open_positions_count=int(args.open_positions),
        market_precision=prec,
        reference_price=ref_px,
        ts_ms=ts_ms,
    )
    res = risk.validate(intent, ctx)
    if not res.approved:
        sys.stderr.write("风控预检未通过: " + "; ".join(res.reasons) + "\n")
        return EXIT_VALIDATION
    stop_limit_slippage_pct = to_decimal(getattr(args, "stop_limit_slippage_pct", None))
    if stop_limit_slippage_pct is None:
        stop_limit_slippage_pct = Decimal("0.002")
    plan = build_execution_plan(
        intent,
        res,
        prec,
        stop_limit_slippage_pct=stop_limit_slippage_pct,
    )
    _emit({"command": "plan", **plan.to_dict()}, args.json)
    return EXIT_OK


def _build_telegram_wiring(
    no_telegram: bool,
    *,
    notify_only: bool = False,
    tag: Optional[str] = None,
    env_path: Optional[Union[str, Path]] = None,
    paper_state_dir: Optional[Union[str, Path]] = None,
    paper_health_url: Optional[str] = None,
) -> tuple[Optional[Union[TelegramNotifier, PaperTaggedNotifier]], Optional[TelegramBotController]]:
    if no_telegram:
        return None, None
    resolved_env = Path(env_path) if env_path is not None and str(env_path).strip() else None
    cfg = load_telegram_config(resolved_env, strict=resolved_env is not None)
    if cfg is None:
        return None, None
    notifier = TelegramNotifier(cfg)
    if notify_only:
        return PaperTaggedNotifier(notifier, tag or "[PAPER]"), None
    controller = TelegramBotController(
        cfg,
        notifier=notifier,
        paper_state_dir=paper_state_dir,
        paper_health_url=paper_health_url,
    )
    return notifier, controller


def _cmd_run(args: argparse.Namespace) -> int:
    intent = TradeIntent.from_yaml(args.intent)
    policy = _load_policy(args.policy)
    stop_limit_slippage_pct = to_decimal(getattr(args, "stop_limit_slippage_pct", None))
    if stop_limit_slippage_pct is None:
        stop_limit_slippage_pct = Decimal("0.002")

    selected_account = getattr(args, "account", None)
    accounts_cfg_path = getattr(args, "accounts_config", None)
    account_profile: Optional[Any] = None
    if selected_account and hasattr(intent, "account_id"):
        intent = dataclasses.replace(intent, account_id=str(selected_account).strip())
    if accounts_cfg_path:
        from exexec.accounts import AccountRegistry

        registry = AccountRegistry.from_yaml(accounts_cfg_path)
        target_acc_id = (
            str(selected_account).strip()
            if selected_account
            else str(getattr(intent, "account_id", "") or "").strip()
        )
        if not target_acc_id:
            ids = registry.list_ids()
            if len(ids) == 1:
                target_acc_id = ids[0]
            else:
                raise ValueError(
                    f"使用 --accounts-config 且存在多个账号时必须通过 --account 指定 account_id（可选: {', '.join(ids)}）"
                )
        account_profile = registry.get(target_acc_id)
        if args.live:
            expect_sandbox = bool(args.sandbox)
            if account_profile.sandbox != expect_sandbox:
                sys.stderr.write(
                    f"拒绝实盘模式: 账号 {target_acc_id} 环境为 {account_profile.environment}，"
                    f"与命令行 --sandbox={expect_sandbox} 冲突\n"
                )
                return EXIT_VALIDATION

    if args.live:
        if not args.confirm_live or not policy.allow_live or intent.dry_run:
            sys.stderr.write(
                "拒绝实盘模式: 需要同时满足 --live --confirm-live、policy.allow_live=true 且 intent.dry_run=false\n"
            )
            return EXIT_VALIDATION

    guard = ExecutionGuard(
        ExecutionGuardConfig(
            macro_blackout_enabled=not args.no_macro_blackout,
            us_open_cap_enabled=not args.no_us_open_cap,
        )
    )
    store = IntentStore(args.state_db)
    notifier, _ = _build_telegram_wiring(getattr(args, "no_telegram", False))
    ts_ms = int(args.ts_ms) if args.ts_ms is not None else int(time.time() * 1000)

    if args.live:
        async def _run_live() -> Any:
            target_exchange = (
                getattr(args, "exchange", None)
                or (account_profile.exchange if account_profile is not None else None)
                or intent.exchange
            )
            backend = _build_cli_live_backend(
                target_exchange,
                intent.symbol,
                margin_mode=(
                    account_profile.margin_mode
                    if account_profile is not None and args.margin_mode == "cross"
                    else MarginMode.from_value(args.margin_mode)
                ),
                leverage=max(1, math.ceil(intent.leverage or 1)),
                sandbox=bool(args.sandbox),
            )
            try:
                await backend.load_markets()
                prec = await backend.market_precision(intent.symbol)
                if args.ref_price is not None:
                    ref_px = _resolve_ref_price(intent, args.ref_price)
                else:
                    price_fn = make_live_price_fn(backend)
                    ref_px = await price_fn(intent.symbol)
                runner = ExecutionRunner(
                    policy=policy,
                    store=store,
                    backend=backend,
                    execution_guard=guard,
                    config=RunnerConfig(
                        confirm_live=True,
                        shadow_mode=False,
                        stop_limit_slippage_pct=stop_limit_slippage_pct,
                    ),
                    notifier=notifier,
                )
                return await runner.submit_intent(
                    intent,
                    precision=prec,
                    reference_price=ref_px,
                    ts_ms=ts_ms,
                )
            finally:
                await backend.close()

        try:
            rec = asyncio.run(_run_live())
            _emit({"command": "run", "record": rec.to_dict()}, args.json)
            return EXIT_OK if rec.status.value != "rejected" else EXIT_VALIDATION
        finally:
            store.close()

    try:
        runner = ExecutionRunner(
            policy=policy,
            store=store,
            backend=DryRunBackend(),
            execution_guard=guard,
            config=RunnerConfig(
                confirm_live=False,
                stop_limit_slippage_pct=stop_limit_slippage_pct,
            ),
            notifier=notifier,
        )
        ref_px = _resolve_ref_price(intent, args.ref_price)
        prec = _default_precision(intent.symbol)
        rec = asyncio.run(
            runner.submit_intent(
                intent,
                precision=prec,
                reference_price=ref_px,
                ts_ms=ts_ms,
            )
        )
        _emit({"command": "run", "record": rec.to_dict()}, args.json)
        return EXIT_OK if rec.status.value != "rejected" else EXIT_VALIDATION
    finally:
        store.close()


def _cmd_status(args: argparse.Namespace) -> int:
    store = IntentStore(args.state_db)
    try:
        if args.intent_id:
            rec = store.get_intent(args.intent_id)
            if rec is None:
                sys.stderr.write(f"未找到意图: {args.intent_id}\n")
                return EXIT_VALIDATION
            events = store.list_events(args.intent_id)
            _emit(
                {"command": "status", "record": rec.to_dict(), "events": events},
                args.json,
            )
            return EXIT_OK
        account_filter = getattr(args, "account", None)
        if account_filter:
            try:
                raw_records = store.list_intents(account_id=account_filter)
            except TypeError:
                raw_records = [
                    r for r in store.list_intents() if getattr(r, "account_id", None) == account_filter
                ]
        else:
            raw_records = store.list_intents()
        records = [r.to_dict() for r in raw_records]
        _emit({"command": "status", "count": len(records), "records": records}, args.json)
        return EXIT_OK
    finally:
        store.close()


def _cmd_cancel(args: argparse.Namespace) -> int:
    store = IntentStore(args.state_db)
    notifier, _ = _build_telegram_wiring(getattr(args, "no_telegram", False))
    try:
        rec = store.get_intent(args.intent_id)
        if rec is None:
            sys.stderr.write(f"未找到意图: {args.intent_id}\n")
            return EXIT_VALIDATION
        if not rec.dry_run:
            if not getattr(args, "live", False) or not getattr(args, "confirm_live", False):
                sys.stderr.write(
                    "实盘意图撤单需要同时指定 --live --confirm-live\n"
                )
                return EXIT_VALIDATION
            policy = _load_policy(getattr(args, "policy", None))
            if not policy.allow_live:
                sys.stderr.write("拒绝实盘撤单: policy.allow_live=false\n")
                return EXIT_VALIDATION

            async def _cancel_live() -> Any:
                target_exchange = getattr(args, "exchange", None) or rec.intent.exchange
                backend = _build_cli_live_backend(
                    target_exchange,
                    rec.intent.symbol,
                    margin_mode=MarginMode.from_value(args.margin_mode),
                    leverage=max(1, int(rec.intent.leverage or 1)),
                    sandbox=bool(args.sandbox),
                )
                try:
                    await backend.load_markets()
                    runner = ExecutionRunner(
                        policy=policy,
                        store=store,
                        backend=backend,
                        config=RunnerConfig(confirm_live=True, shadow_mode=False),
                        notifier=notifier,
                    )
                    return await runner.cancel_intent(args.intent_id)
                finally:
                    await backend.close()

            rec_closed = asyncio.run(_cancel_live())
            _emit({"command": "cancel", "record": rec_closed.to_dict()}, args.json)
            return EXIT_OK

        runner = ExecutionRunner(
            policy=_default_policy(),
            store=store,
            backend=DryRunBackend(),
            config=RunnerConfig(confirm_live=False),
            notifier=notifier,
        )
        rec_closed = asyncio.run(runner.cancel_intent(args.intent_id))
        _emit({"command": "cancel", "record": rec_closed.to_dict()}, args.json)
        return EXIT_OK
    finally:
        store.close()


def _cmd_reconcile(args: argparse.Namespace) -> int:
    if bool(getattr(args, "repair", False)):
        mode = getattr(args, "mode", None)
        if mode not in ("adopt", "flatten"):
            sys.stderr.write("reconcile --repair 必须指定 --mode {adopt,flatten}\n")
            return EXIT_VALIDATION
        dry_run_flag = getattr(args, "dry_run", None)
        confirm_flag = bool(getattr(args, "confirm", False))
        if dry_run_flag is False and not confirm_flag:
            sys.stderr.write("reconcile --repair 实际执行写入必须显式传入 --confirm\n")
            return EXIT_VALIDATION
        # 默认 True 安全预览；仅当显式传入 --confirm 且未强制 --dry-run 时才执行写入
        if dry_run_flag is True:
            effective_dry_run = True
        elif confirm_flag:
            effective_dry_run = False
        else:
            effective_dry_run = True

        from .reconciler import repair_account_state

        account_id = str(getattr(args, "account_id", "default") or "default")
        vl_path = getattr(args, "virtual_ledger_path", None)
        use_live = bool(getattr(args, "live", False))
        exchange_name = str(getattr(args, "exchange", None) or "binance")
        margin_mode = MarginMode(str(getattr(args, "margin_mode", "cross") or "cross").strip().lower())
        hedge_mode = True
        adapter = None

        store = IntentStore(args.state_db)
        try:
            if use_live:
                accounts_cfg = getattr(args, "accounts_config", None)
                if accounts_cfg:
                    from exexec.accounts import AccountRegistry

                    reg = AccountRegistry.from_yaml(accounts_cfg)
                    prof = reg.get(account_id)
                    exchange_name = prof.exchange
                    margin_mode = MarginMode(str(prof.margin_mode or "cross").strip().lower())
                    hedge_mode = bool(prof.hedge_mode)
                    backend, adapter = _build_live_backend(
                        exchange=prof.exchange,
                        sandbox=bool(prof.sandbox),
                        margin_mode=margin_mode,
                        account_profile=prof,
                    )
                else:
                    backend, adapter = _build_live_backend(
                        exchange=exchange_name,
                        sandbox=bool(getattr(args, "sandbox", False)),
                        margin_mode=margin_mode,
                    )
            else:
                backend = DryRunBackend()

            async def _run_repair() -> Any:
                try:
                    return await repair_account_state(
                        store=store,
                        backend=backend,
                        mode=mode,
                        dry_run=effective_dry_run,
                        account_id=account_id,
                        symbols=args.symbol,
                        virtual_ledger_path=vl_path,
                        state_db_path=args.state_db,
                        check_lock=True,
                        hedge_mode=hedge_mode,
                        exchange=exchange_name,
                        margin_mode=margin_mode,
                    )
                finally:
                    if adapter is not None:
                        await adapter.close()

            result = asyncio.run(_run_repair())
            _emit({"command": "reconcile_repair", **result.to_dict()}, args.json)
            return EXIT_OK if not result.has_errors else EXIT_VALIDATION
        except RuntimeError as exc:
            sys.stderr.write(f"reconcile --repair 执行被阻断: {exc}\n")
            return EXIT_VALIDATION
        finally:
            store.close()

    store = IntentStore(args.state_db)
    try:
        if args.intent_id:
            rec = store.get_intent(args.intent_id)
            if rec is None:
                sys.stderr.write(f"未找到意图: {args.intent_id}\n")
                return EXIT_VALIDATION
            if not rec.dry_run:
                sys.stderr.write("实盘意图请通过受控 AdapterBackend 对账，CLI 仅支持本地 Dry-Run 巡检\n")
                return EXIT_VALIDATION
            missing_sl = []
            has_open_exposure = rec.status.value in ("active", "closing") or (
                rec.status.value == "entering" and Decimal(rec.filled_qty) > Decimal("0")
            )
            if has_open_exposure and not rec.stop_order_id:
                missing_sl.append(
                    {
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "filled_qty": rec.filled_qty,
                        "reason": "missing_stop_order_id",
                    }
                )
            has_issues = bool(missing_sl)
            _emit(
                {
                    "command": "reconcile",
                    "intent_id": args.intent_id,
                    "record": rec.to_dict(),
                    "has_issues": has_issues,
                    "missing_stop_losses": missing_sl,
                },
                args.json,
            )
            return EXIT_OK if not has_issues else EXIT_VALIDATION

        runner = ExecutionRunner(
            policy=_default_policy(),
            store=store,
            backend=DryRunBackend(),
            config=RunnerConfig(confirm_live=False),
        )
        summary = asyncio.run(runner.reconcile_all(symbols=args.symbol))
        _emit({"command": "reconcile", **summary.to_dict()}, args.json)
        return EXIT_OK if not summary.has_issues else EXIT_VALIDATION
    finally:
        store.close()


def _cmd_watch(args: argparse.Namespace) -> int:
    if args.interval <= 0:
        raise ValueError(f"--interval 必须 > 0，当前 {args.interval}")
    if args.max_iterations is not None and args.max_iterations < 1:
        raise ValueError(f"--max-iterations 必须 >= 1，当前 {args.max_iterations}")
    policy = _load_policy(args.policy)
    price_fn = None
    parsed_px: Optional[Decimal] = None
    if args.ref_price is not None:
        parsed_px = to_decimal(args.ref_price)
        if parsed_px is None or parsed_px <= Decimal("0"):
            raise ValueError(f"--ref-price 必须 > 0，当前 {args.ref_price!r}")

        def _fixed_price(_sym: str, _px: Decimal = parsed_px) -> Decimal:
            return _px

        price_fn = _fixed_price
    atr_fn = None
    if args.atr is not None:
        parsed_atr = to_decimal(args.atr)
        if parsed_atr is None or parsed_atr <= Decimal("0"):
            raise ValueError(f"--atr 必须 > 0，当前 {args.atr!r}")

        def _fixed_atr(_sym: str, _atr: Decimal = parsed_atr) -> Decimal:
            return _atr

        atr_fn = _fixed_atr
    kill_switch_fn = (lambda: True) if args.kill_switch else None
    strategy_name = getattr(args, "strategy", None)
    if strategy_name and str(strategy_name).lower() == "none":
        strategy_name = None
    atr_timeframe = getattr(args, "atr_timeframe", None)
    if not atr_timeframe:
        if strategy_name:
            from routing.strategy_registry import DEFAULT_STRATEGY_REGISTRY
            from strategies.soxl_paradigms import STRATEGY_REGISTRY

            entry = STRATEGY_REGISTRY.get(strategy_name)
            if entry:
                atr_timeframe = str(entry["exec_timeframe"])
            else:
                spec = DEFAULT_STRATEGY_REGISTRY.get(strategy_name)
                atr_timeframe = str(spec.timeframe) if spec is not None else "4h"
        else:
            atr_timeframe = "4h"
    trailing_mult = to_decimal(getattr(args, "trailing_atr_mult", "2.0"))

    store = IntentStore(args.state_db)
    telemetry_store: Optional[Any] = None
    raw_watch_tdb = getattr(args, "telemetry_db", None)
    if (
        not bool(getattr(args, "no_telemetry", False))
        and raw_watch_tdb is not None
        and str(raw_watch_tdb).strip()
    ):
        from .telemetry_store import TelemetryStore

        telemetry_store = TelemetryStore(str(raw_watch_tdb).strip())
    tg_notify_only = bool(getattr(args, "tg_notify_only", False))
    watch_no_tg = bool(getattr(args, "no_telegram", False)) and not tg_notify_only
    watch_tg_env = getattr(args, "tg_env_file", None)
    watch_paper_dir = (
        getattr(args, "paper_state_dir", None)
        or os.environ.get("EXBOT_PAPER_STATE_DIR")
        or "state"
    )
    watch_paper_health = (
        getattr(args, "paper_health_url", None)
        or os.environ.get("EXBOT_PAPER_HEALTH_URL")
        or None
    )
    notifier, tg_ctrl = _build_telegram_wiring(
        watch_no_tg,
        notify_only=tg_notify_only,
        env_path=watch_tg_env,
        paper_state_dir=watch_paper_dir,
        paper_health_url=watch_paper_health,
    )
    archive_store: Optional[Any] = None
    data_collector: Optional[Any] = None
    raw_collect_interval = getattr(args, "collect_interval", None)
    collect_interval_sec = float(raw_collect_interval) if raw_collect_interval is not None else 300.0
    raw_daily_time = getattr(args, "collect_daily_time", "06:30")
    collect_daily_time = (
        None
        if raw_collect_interval is not None or not str(raw_daily_time).strip()
        else str(raw_daily_time).strip()
    )
    enable_collect = (
        not bool(getattr(args, "no_collect", False))
        and (args.max_iterations is None or bool(getattr(args, "collect", False)))
    )
    if enable_collect:
        from strategies.market_collector import (
            DEFAULT_ARCHIVE_DB_PATH,
            DEFAULT_HOT_RETENTION_DAYS,
            SOXLArchiveStore,
            SOXLDataCollector,
        )

        collect_db = getattr(args, "collect_db", None) or DEFAULT_ARCHIVE_DB_PATH
        archive_store = SOXLArchiveStore(collect_db)
        data_collector = SOXLDataCollector(
            archive_store,
            auto_compress_hot_days=DEFAULT_HOT_RETENTION_DAYS,
        )

    chase_enabled = not bool(getattr(args, "no_chase", False))
    chase_interval = float(getattr(args, "chase_interval", 5.0))
    chase_max_slippage_pct = to_decimal(getattr(args, "chase_max_slippage_pct", None))
    if chase_max_slippage_pct is None:
        chase_max_slippage_pct = Decimal("0.006")
    chase_max_reprices = int(getattr(args, "chase_max_reprices", 36))
    chase_fallback_taker = bool(getattr(args, "chase_fallback_taker", False))
    stop_limit_slippage_pct = to_decimal(getattr(args, "stop_limit_slippage_pct", None))
    if stop_limit_slippage_pct is None:
        stop_limit_slippage_pct = Decimal("0.002")
    ws_enabled = bool(getattr(args, "ws_enabled", False))
    missing_sl_policy = str(getattr(args, "missing_stop_loss_policy", "replace") or "replace")
    max_capital_quote = to_decimal(getattr(args, "max_capital_quote", None))
    api_err_threshold = int(getattr(args, "api_error_pause_threshold", 5))
    log_file = getattr(args, "log_file", None)
    if log_file:
        configure_logging(log_file=log_file)

    try:
        if getattr(args, "live", False):
            if not getattr(args, "confirm_live", False) or not policy.allow_live:
                sys.stderr.write(
                    "拒绝实盘 watch: 需要同时满足 --live --confirm-live 且 policy.allow_live=true\n"
                )
                return EXIT_VALIDATION
            non_term = store.list_non_terminal_intents()
            target_syms = sorted(
                set(args.symbol or ())
                | {r.intent.symbol for r in non_term}
            )
            if not target_syms:
                sys.stderr.write("实盘 watch 需要通过 --symbol 指定至少一个标的或状态库存在在途意图\n")
                return EXIT_VALIDATION

            scanner: Optional[StrategyScanner] = None
            if strategy_name:
                scanner = StrategyScanner(
                    StrategyScannerConfig(
                        strategy_name=strategy_name,
                        symbol=(args.symbol[0] if args.symbol else target_syms[0]),
                        market_type=MarginMode.from_value(args.margin_mode),
                        live=True,
                        scan_interval_sec=float(getattr(args, "scan_interval", 60.0)),
                        trailing_atr_mult=trailing_mult,
                        macro_regime=args.macro_regime,
                        max_capital_quote=max_capital_quote,
                    ),
                    telemetry_store=telemetry_store,
                )

            async def _watch_live() -> Any:
                target_exchange = (
                    getattr(args, "exchange", None)
                    or (non_term[0].intent.exchange if non_term else "binance")
                )
                stop_event = asyncio.Event()
                cleanup_signals = install_graceful_shutdown_handlers(
                    asyncio.get_running_loop(), stop_event
                )
                backend = _build_cli_live_backend(
                    target_exchange,
                    target_syms[0],
                    margin_mode=MarginMode.from_value(args.margin_mode),
                    leverage=max(1, math.ceil(policy.max_leverage)),
                    sandbox=bool(args.sandbox),
                )
                try:
                    await backend.load_markets()
                    prec_map = {
                        sym: await backend.market_precision(sym)
                        for sym in target_syms
                    }
                    live_price_fn = price_fn or make_live_price_fn(backend)
                    atr_kw: Dict[str, Any] = {"timeframe": atr_timeframe}
                    if strategy_name == "Dual_Mode_Regime_Router" and atr_timeframe == "30m":
                        atr_kw["floor_timeframe"] = "4h"
                        atr_kw["floor_mult"] = Decimal("0.35")
                    elif atr_timeframe == "30m":
                        atr_kw["floor_timeframe"] = "1h"
                        atr_kw["floor_mult"] = Decimal("0.65")
                    live_atr_fn = atr_fn or make_live_atr_fn(backend, **atr_kw)
                    runner = ExecutionRunner(
                        policy=policy,
                        store=store,
                        backend=backend,
                        config=RunnerConfig(
                            confirm_live=True,
                            shadow_mode=False,
                            chase_enabled=chase_enabled,
                            chase_interval_sec=chase_interval,
                            chase_max_slippage_pct=chase_max_slippage_pct,
                            chase_max_reprices=chase_max_reprices,
                            chase_fallback_to_taker=chase_fallback_taker,
                            stop_limit_slippage_pct=stop_limit_slippage_pct,
                            ws_enabled=ws_enabled,
                            missing_stop_loss_policy=missing_sl_policy,
                            api_error_pause_threshold=api_err_threshold,
                        ),
                        notifier=notifier,
                        telemetry_store=telemetry_store,
                    )
                    briefing_scheduler: Optional[DailyBriefingScheduler] = None
                    if not watch_no_tg:
                        briefing_scheduler = DailyBriefingScheduler(
                            dry_run_mode="sandbox" if args.sandbox else "live",
                            state_db=args.state_db,
                            telemetry_db=(
                                str(raw_watch_tdb).strip()
                                if (
                                    not bool(getattr(args, "no_telemetry", False))
                                    and raw_watch_tdb is not None
                                    and str(raw_watch_tdb).strip()
                                )
                                else None
                            ),
                            env_path=watch_tg_env,
                        )
                        briefing_scheduler.start()
                    now_ms_fn = (lambda: int(args.ts_ms)) if args.ts_ms is not None else None
                    try:
                        return await runner.run_loop(
                            poll_interval_sec=float(args.interval),
                            max_iterations=args.max_iterations,
                            stop_event=stop_event,
                            precision_by_symbol=prec_map,
                            symbols=target_syms,
                            now_ms_fn=now_ms_fn,
                            price_fn=live_price_fn,
                            atr_fn=live_atr_fn,
                            macro_regime=args.macro_regime,
                            kill_switch_fn=kill_switch_fn,
                            telegram_controller=tg_ctrl,
                            strategy_scanner=scanner,
                            data_collector=data_collector,
                            collect_interval_sec=collect_interval_sec,
                            collect_daily_time=collect_daily_time,
                        )
                    finally:
                        if briefing_scheduler is not None:
                            await briefing_scheduler.stop()
                finally:
                    cleanup_signals()
                    if tg_ctrl is not None and hasattr(tg_ctrl, "close"):
                        tg_ctrl.close()
                    elif notifier is not None and hasattr(notifier, "close"):
                        notifier.close()
                    await backend.close()

            summaries = asyncio.run(_watch_live())
            has_issues = any(s.has_issues for s in summaries)
            _emit(
                {
                    "command": "watch",
                    "live": True,
                    "iterations": len(summaries),
                    "has_issues": has_issues,
                    "summaries": [s.to_dict() for s in summaries],
                },
                args.json,
            )
            return EXIT_OK if not has_issues else EXIT_VALIDATION

        backend = DryRunBackend()
        if parsed_px is not None:
            for non_term in store.list_non_terminal_intents():
                backend.set_price(non_term.intent.symbol, parsed_px)
        runner = ExecutionRunner(
            policy=policy,
            store=store,
            backend=backend,
            config=RunnerConfig(
                confirm_live=False,
                chase_enabled=chase_enabled,
                chase_interval_sec=chase_interval,
                chase_max_slippage_pct=chase_max_slippage_pct,
                chase_max_reprices=chase_max_reprices,
                chase_fallback_to_taker=chase_fallback_taker,
                stop_limit_slippage_pct=stop_limit_slippage_pct,
                ws_enabled=ws_enabled,
                missing_stop_loss_policy=missing_sl_policy,
                api_error_pause_threshold=api_err_threshold,
            ),
            notifier=notifier,
            telemetry_store=telemetry_store,
        )
        dry_scanner: Optional[StrategyScanner] = None
        if strategy_name:
            dry_sym = args.symbol[0] if args.symbol else "SOXL/USDT:USDT"
            dry_scanner = StrategyScanner(
                StrategyScannerConfig(
                    strategy_name=strategy_name,
                    symbol=dry_sym,
                    market_type=MarginMode.from_value(args.margin_mode),
                    live=False,
                    scan_interval_sec=float(getattr(args, "scan_interval", 60.0)),
                    trailing_atr_mult=trailing_mult,
                    macro_regime=args.macro_regime,
                    max_capital_quote=max_capital_quote,
                ),
                telemetry_store=telemetry_store,
            )
        now_ms_fn = (lambda: int(args.ts_ms)) if args.ts_ms is not None else None

        async def _watch_dry() -> Any:
            stop_event = asyncio.Event()
            cleanup_signals = install_graceful_shutdown_handlers(
                asyncio.get_running_loop(), stop_event
            )
            briefing_scheduler: Optional[DailyBriefingScheduler] = None
            try:
                if not watch_no_tg:
                    briefing_scheduler = DailyBriefingScheduler(
                        dry_run_mode="sandbox",
                        state_db=args.state_db,
                        telemetry_db=(
                            str(raw_watch_tdb).strip()
                            if (
                                not bool(getattr(args, "no_telemetry", False))
                                and raw_watch_tdb is not None
                                and str(raw_watch_tdb).strip()
                            )
                            else None
                        ),
                        env_path=watch_tg_env,
                    )
                    briefing_scheduler.start()
                return await runner.run_loop(
                    poll_interval_sec=float(args.interval),
                    max_iterations=args.max_iterations,
                    stop_event=stop_event,
                    symbols=args.symbol,
                    now_ms_fn=now_ms_fn,
                    price_fn=price_fn,
                    atr_fn=atr_fn,
                    macro_regime=args.macro_regime,
                    kill_switch_fn=kill_switch_fn,
                    telegram_controller=tg_ctrl,
                    strategy_scanner=dry_scanner,
                    data_collector=data_collector,
                    collect_interval_sec=collect_interval_sec,
                    collect_daily_time=collect_daily_time,
                )
            finally:
                if briefing_scheduler is not None:
                    await briefing_scheduler.stop()
                cleanup_signals()
                if tg_ctrl is not None and hasattr(tg_ctrl, "close"):
                    tg_ctrl.close()
                elif notifier is not None and hasattr(notifier, "close"):
                    notifier.close()

        summaries = asyncio.run(_watch_dry())
        has_issues = any(s.has_issues for s in summaries)
        _emit(
            {
                "command": "watch",
                "iterations": len(summaries),
                "has_issues": has_issues,
                "summaries": [s.to_dict() for s in summaries],
            },
            args.json,
        )
        return EXIT_OK if not has_issues else EXIT_VALIDATION
    finally:
        if archive_store is not None:
            archive_store.close()
        if telemetry_store is not None:
            telemetry_store.close()
        store.close()


def _cmd_tg_menu(args: argparse.Namespace) -> int:
    cfg = load_telegram_config()
    if cfg is None:
        sys.stderr.write("未配置 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID\n")
        return EXIT_VALIDATION
    notifier = TelegramNotifier(cfg)
    ctrl = TelegramBotController(cfg, notifier=notifier)

    async def _run() -> tuple[bool, Optional[bool]]:
        synced = await ctrl.sync_menu()
        sent_ok: Optional[bool] = None
        if getattr(args, "send_menu", False):
            store = IntentStore(args.state_db)
            try:
                runner = ExecutionRunner(
                    policy=_default_policy(),
                    store=store,
                    backend=DryRunBackend(),
                    config=RunnerConfig(confirm_live=False),
                    notifier=notifier,
                )
                text, markup = ctrl.build_main_menu(runner)
                sent_ok = await notifier.send_text(text, reply_markup=markup)
            finally:
                store.close()
        return synced, sent_ok

    synced, sent_ok = asyncio.run(_run())
    _emit(
        {
            "command": "tg-menu",
            "menu_synced": synced,
            "menu_sent": sent_ok,
            "error": ctrl.last_error or notifier.last_error,
        },
        args.json,
    )
    ok = synced and (sent_ok is not False)
    return EXIT_OK if ok else EXIT_RUNTIME


def _load_multi_account_entrypoints() -> tuple[Optional[Any], Optional[Any]]:
    """延迟导入多账号守护入口，避免核心编排未安装/尚未就绪时阻塞其他 CLI 命令。"""
    run_daemon_fn = None
    supervisor_cls = None
    try:
        from . import supervisor as _sup_mod

        run_daemon_fn = getattr(_sup_mod, "run_multi_account_daemon", None)
        supervisor_cls = getattr(_sup_mod, "MultiAccountSupervisor", None)
    except ImportError:
        pass
    if run_daemon_fn is None:
        try:
            from . import live as _live_mod

            run_daemon_fn = getattr(_live_mod, "run_multi_account_daemon", None)
        except ImportError:
            pass
    return run_daemon_fn, supervisor_cls


def _cmd_accounts(args: argparse.Namespace) -> int:
    """离线加载 AccountRegistry 并校验已注册账号、交易所、环境与密钥状态（绝不打印密钥明文）。"""
    from exexec.accounts import AccountRegistry, SecretProvider

    cfg_path = Path(args.accounts_config)
    registry = AccountRegistry.from_yaml(cfg_path)
    selected_account = getattr(args, "account", None)
    if selected_account:
        profiles = [registry.get(str(selected_account).strip())]
    else:
        profiles = [registry.get(aid) for aid in registry.list_ids()]

    strict_perms = not bool(getattr(args, "no_strict_permissions", False))
    cwd_provider = SecretProvider(base_dir=Path.cwd(), strict_permissions=strict_perms)
    cfg_dir_provider = SecretProvider(
        base_dir=cfg_path.resolve().parent, strict_permissions=strict_perms
    )

    items: List[Dict[str, Any]] = []
    for prof in profiles:
        provider = cwd_provider
        if prof.env_file:
            raw_env_p = Path(prof.env_file)
            if not raw_env_p.is_absolute() and not (Path.cwd() / raw_env_p).is_file():
                if (cfg_path.resolve().parent / raw_env_p).is_file():
                    provider = cfg_dir_provider
        secrets_ok = False
        secrets_status = "missing_or_invalid"
        secrets_error: Optional[str] = None
        try:
            _secrets = provider.get_secrets(prof)
            # 仅校验非空，绝不打印或序列化任何密钥明文
            if bool(_secrets.api_key) and bool(_secrets.secret) and (
                prof.exchange != "okx" or bool(_secrets.password)
            ):
                secrets_ok = True
                secrets_status = "ok"
        except Exception as exc:  # noqa: BLE001
            secrets_error = mask_secrets(str(exc))

        items.append(
            {
                "account_id": prof.account_id,
                "exchange": prof.exchange,
                "environment": prof.environment,
                "env_tag": "[SANDBOX]" if prof.sandbox else "[LIVE]",
                "margin_mode": prof.margin_mode.value,
                "leverage": prof.leverage,
                "client_id_prefix": prof.client_id_prefix,
                "api_key_env": prof.api_key_env,
                "secret_env": prof.secret_env,
                "password_env": prof.password_env,
                "secrets_ok": secrets_ok,
                "secrets_status": secrets_status,
                "secrets_error": secrets_error,
            }
        )

    payload = {
        "command": "accounts",
        "accounts_config": str(cfg_path),
        "count": len(items),
        "all_secrets_ok": all(i["secrets_ok"] for i in items),
        "accounts": items,
    }
    if args.json:
        _emit(payload, True)
    else:
        sys.stdout.write(f"已注册账号 ({len(items)} 个, 配置: {cfg_path}):\n")
        for it in items:
            sec_badge = "OK" if it["secrets_ok"] else f"FAIL ({it['secrets_error'] or 'missing'})"
            sys.stdout.write(
                f"  - {it['account_id']} {it['env_tag']} | exchange={it['exchange']} "
                f"| margin={it['margin_mode']} | lev={it['leverage']}x | secrets={sec_badge}\n"
            )
    return EXIT_OK


def _call_with_supported_kwargs(fn: Any, candidate_kwargs: Dict[str, Any]) -> Any:
    """按目标函数签名过滤并传递受支持的关键字参数。"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**candidate_kwargs)
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_var_kw:
        return fn(**candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def _cmd_multi_watch(args: argparse.Namespace) -> int:
    """多账号多策略守护入口（加载 accounts.yaml + strategies.yaml，绑定优雅停机与结构化日志）。"""
    from exexec.accounts import AccountRegistry

    if args.interval <= 0:
        raise ValueError(f"--interval 必须 > 0，当前 {args.interval}")
    if args.max_iterations is not None and args.max_iterations < 1:
        raise ValueError(f"--max-iterations 必须 >= 1，当前 {args.max_iterations}")

    log_file = getattr(args, "log_file", None)
    configure_logging(log_file=log_file)

    accounts_path = Path(args.accounts_config)
    strategies_path = Path(args.strategies_config)
    registry = AccountRegistry.from_yaml(accounts_path)

    if not strategies_path.is_file():
        raise FileNotFoundError(f"策略配置文件不存在: {strategies_path}")
    strategies_raw = yaml.safe_load(strategies_path.read_text(encoding="utf-8"))
    if not isinstance(strategies_raw, dict):
        raise ValueError(f"策略配置根节点必须是映射: {strategies_path}")

    selected_account = getattr(args, "account", None)
    if selected_account:
        registry.get(str(selected_account).strip())

    run_daemon_fn, _supervisor_cls = _load_multi_account_entrypoints()
    if run_daemon_fn is None:
        raise RuntimeError("多账号守护入口 run_multi_account_daemon 不可用")

    tg_notify_only = bool(getattr(args, "tg_notify_only", False))
    no_tg = (
        bool(getattr(args, "no_telegram", False))
        and not bool(getattr(args, "tg_enable", False))
        and not tg_notify_only
    )
    tg_env_file = getattr(args, "tg_env_file", None)
    paper_state_dir = (
        getattr(args, "paper_state_dir", None)
        or os.environ.get("EXBOT_PAPER_STATE_DIR")
        or "state"
    )
    paper_health_url = (
        getattr(args, "paper_health_url", None)
        or os.environ.get("EXBOT_PAPER_HEALTH_URL")
        or None
    )
    paper_digest_hours = float(getattr(args, "paper_digest_hours", 0.0) or 0.0)
    if not math.isfinite(paper_digest_hours) or paper_digest_hours < 0:
        raise ValueError(f"--paper-digest-hours 必须为有限非负数，当前 {paper_digest_hours}")
    notifier, tg_ctrl = _build_telegram_wiring(
        no_tg,
        notify_only=tg_notify_only,
        env_path=tg_env_file,
        paper_state_dir=paper_state_dir,
        paper_health_url=paper_health_url,
    )

    raw_policy_path = getattr(args, "policy", None)
    default_policy = _load_policy(raw_policy_path) if raw_policy_path else None

    raw_tdb = getattr(args, "telemetry_db", None)
    if bool(getattr(args, "no_telemetry", False)) or raw_tdb is None or not str(raw_tdb).strip():
        effective_telemetry_db: Optional[str] = None
    else:
        effective_telemetry_db = str(raw_tdb).strip()

    async def _run_multi() -> Any:
        stop_event = asyncio.Event()
        try:
            res = _call_with_supported_kwargs(
                run_daemon_fn,
                {
                    "accounts_source": str(accounts_path),
                    "strategies_source": str(strategies_path),
                    "state_db": args.state_db,
                    "account_id": selected_account,
                    "live": bool(getattr(args, "live", False)),
                    "confirm_live": bool(getattr(args, "confirm_live", False)),
                    "poll_interval_sec": float(args.interval),
                    "max_iterations": args.max_iterations,
                    "stop_event": stop_event,
                    "ws_enabled": bool(getattr(args, "ws_enabled", False)),
                    "telegram_controller": tg_ctrl,
                    "notifier": notifier,
                    "install_signals": True,
                    "telemetry_db": effective_telemetry_db,
                    "audit_db": getattr(args, "audit_db", None),
                    "audit_state_dir": getattr(args, "audit_state_dir", None),
                    "paper_digest_interval_sec": paper_digest_hours * 3600.0,
                    "default_policy": default_policy,
                    "shutdown_cancel_entering": bool(getattr(args, "shutdown_cancel_entering", True)),
                },
            )
            if asyncio.iscoroutine(res):
                res = await res
            return res
        finally:
            if tg_ctrl is not None and hasattr(tg_ctrl, "close"):
                tg_ctrl.close()
            elif notifier is not None and hasattr(notifier, "close"):
                notifier.close()

    def _serialize_multi_result(obj: Any) -> Any:
        to_dict_fn = getattr(obj, "to_dict", None)
        if callable(to_dict_fn):
            return to_dict_fn()
        if isinstance(obj, dict):
            return {str(k): _serialize_multi_result(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_serialize_multi_result(v) for v in obj]
        return obj

    result = asyncio.run(_run_multi())
    payload: Dict[str, Any] = {
        "command": "multi-watch",
        "accounts_config": str(accounts_path),
        "strategies_config": str(strategies_path),
        "accounts": [selected_account] if selected_account else registry.list_ids(),
    }
    if isinstance(result, dict):
        payload["result"] = _serialize_multi_result(result)
    elif isinstance(result, list):
        payload["iterations"] = len(result)
        payload["result"] = _serialize_multi_result(result)
    _emit(payload, args.json)
    return EXIT_OK



def _resolve_paper_state_path(prof: Any, state_dir: Union[str, Path]) -> Path:
    raw_runner = prof.runner or {}
    raw_paper = raw_runner.get("paper") if isinstance(raw_runner, Mapping) else None
    if isinstance(raw_paper, Mapping) and raw_paper.get("state_path"):
        return Path(str(raw_paper["state_path"]))
    if isinstance(raw_runner, Mapping) and raw_runner.get("paper_state_path"):
        return Path(str(raw_runner["paper_state_path"]))
    return Path(state_dir) / f"paper_exchange_{prof.account_id}.json"


def _is_profile_paper_mode(prof: Any) -> Tuple[bool, bool, str]:
    raw_runner = prof.runner or {}
    raw_shadow = raw_runner.get("shadow_mode", True) if isinstance(raw_runner, Mapping) else True
    if isinstance(raw_shadow, str):
        shadow_mode = raw_shadow.strip().lower() not in ("false", "0", "no", "off", "")
    else:
        shadow_mode = bool(raw_shadow)
    raw_exec = (
        raw_runner.get("shadow_execution", "intercept")
        if isinstance(raw_runner, Mapping)
        else "intercept"
    )
    shadow_exec = str(raw_exec or "intercept").strip().lower()
    return (shadow_mode and shadow_exec == "paper"), shadow_mode, shadow_exec


def _cmd_paper_status(args: argparse.Namespace) -> int:
    """查看 Shadow 模拟盘（PaperBackend）账户净值、盈亏、费用、持仓与挂单汇总。"""
    from exexec.accounts import AccountRegistry
    from .paper_backend import load_paper_state_summary

    cfg_path = Path(args.accounts_config)
    registry = AccountRegistry.from_yaml(cfg_path)
    state_dir = Path(getattr(args, "state_dir", "state") or "state")
    selected_account = getattr(args, "account", None)
    if selected_account:
        profiles = [registry.get(str(selected_account).strip())]
    else:
        all_profiles = [registry.get(aid) for aid in registry.list_ids()]
        paper_profiles = [prof for prof in all_profiles if _is_profile_paper_mode(prof)[0]]
        profiles = paper_profiles if paper_profiles else all_profiles

    items: List[Dict[str, Any]] = []
    for prof in profiles:
        is_paper, shadow_mode, shadow_exec = _is_profile_paper_mode(prof)
        st_path = _resolve_paper_state_path(prof, state_dir)
        summary: Dict[str, Any]
        if st_path.is_file():
            loaded = load_paper_state_summary(st_path)
            summary = dict(loaded) if isinstance(loaded, Mapping) else {"raw": loaded}
            summary.setdefault("exists", True)
        else:
            summary = {
                "exists": False,
                "account_id": prof.account_id,
                "state_path": str(st_path),
            }
        summary["account_id"] = prof.account_id
        summary["exchange"] = prof.exchange
        summary["shadow_mode"] = shadow_mode
        summary["shadow_execution"] = shadow_exec
        summary["is_paper_mode"] = is_paper
        summary["state_path"] = str(st_path)
        items.append(summary)

    payload = {
        "command": "paper-status",
        "accounts_config": str(cfg_path),
        "state_dir": str(state_dir),
        "count": len(items),
        "accounts": items,
    }
    if getattr(args, "json", False):
        _emit(payload, True)
        return EXIT_OK

    sys.stdout.write(f"Paper 模拟盘状态汇总 ({len(items)} 个账号, 配置: {cfg_path}):\n")
    for it in items:
        aid = it["account_id"]
        mode_str = "PAPER" if it["is_paper_mode"] else f"shadow={it['shadow_mode']}/{it['shadow_execution']}"
        if not it.get("exists", False):
            sys.stdout.write(
                f"  - {aid} [{mode_str}] | 状态文件不存在: {it['state_path']}\n"
            )
            continue
        init_eq = it.get("initial_equity", "?")
        cur_eq = it.get("equity", it.get("current_equity", "?"))
        realized = it.get("realized_pnl", "0")
        unrealized = it.get("unrealized_pnl", "0")
        fees = it.get("total_fees", "0")
        funding = it.get("total_funding", "0")
        ret_pct = it.get("return_pct", "0")
        mdd_pct = it.get("max_drawdown_pct", "0")
        open_pos = it.get("open_positions", [])
        open_ord = it.get("open_orders", [])
        n_pos = it.get("open_positions_count", len(open_pos) if isinstance(open_pos, (list, tuple, dict)) else 0)
        n_ord = it.get("open_orders_count", len(open_ord) if isinstance(open_ord, (list, tuple, dict)) else 0)
        sys.stdout.write(
            f"  - {aid} [{mode_str}] | initial={init_eq} equity={cur_eq} "
            f"| ret={ret_pct}% max_dd={mdd_pct}%\n"
            f"    realized_pnl={realized} unrealized_pnl={unrealized} "
            f"fees={fees} funding={funding} | open_positions={n_pos} open_orders={n_ord}\n"
        )
    return EXIT_OK


def _cmd_paper_reset(args: argparse.Namespace) -> int:
    """安全重置指定 Shadow Paper 模拟盘账号状态（拒绝实盘账号，重置前备份旧文件）。"""
    from exexec.accounts import AccountRegistry
    from .paper_backend import reset_paper_state_file

    if not bool(getattr(args, "confirm", False)):
        sys.stderr.write("校验/输入错误: paper-reset 必须显式传入 --confirm 才允许执行重置\n")
        return EXIT_VALIDATION

    cfg_path = Path(args.accounts_config)
    registry = AccountRegistry.from_yaml(cfg_path)
    account_id = str(args.account).strip()
    prof = registry.get(account_id)

    is_paper, shadow_mode, shadow_exec = _is_profile_paper_mode(prof)
    if not is_paper:
        sys.stderr.write(
            f"校验/输入错误: 拒绝重置账号 {account_id!r}——仅允许对 shadow_mode=true 且 "
            f"shadow_execution='paper' 的模拟盘账号执行（当前 shadow_mode={shadow_mode}, "
            f"shadow_execution={shadow_exec!r}）\n"
        )
        return EXIT_VALIDATION

    equity = Decimal(str(args.equity))
    if equity <= Decimal("0"):
        raise ValueError("--equity 必须 > 0")

    state_dir = Path(getattr(args, "state_dir", "state") or "state")
    st_path = _resolve_paper_state_path(prof, state_dir)

    raw_runner = prof.runner or {}
    raw_paper = raw_runner.get("paper") if isinstance(raw_runner, Mapping) else None
    quote_currency = (
        str(raw_paper.get("quote_currency") or "USDT").strip() or "USDT"
        if isinstance(raw_paper, Mapping)
        else "USDT"
    )

    # 兼容不同参数命名（initial_equity / equity）
    sig_params: Dict[str, Any] = {}
    try:
        params = inspect.signature(reset_paper_state_file).parameters
        if "initial_equity" in params:
            sig_params["initial_equity"] = equity
        elif "equity" in params:
            sig_params["equity"] = equity
        if "account_id" in params:
            sig_params["account_id"] = prof.account_id
        if "exchange" in params:
            sig_params["exchange"] = prof.exchange
        if "quote_currency" in params:
            sig_params["quote_currency"] = quote_currency
        if "hedge_mode" in params:
            sig_params["hedge_mode"] = bool(prof.hedge_mode)
        if "backup" in params:
            sig_params["backup"] = True
    except (TypeError, ValueError):
        sig_params = {
            "initial_equity": equity,
            "account_id": prof.account_id,
            "exchange": prof.exchange,
            "quote_currency": quote_currency,
            "hedge_mode": bool(prof.hedge_mode),
        }

    reset_res = reset_paper_state_file(st_path, **sig_params)
    backup_path = None
    if isinstance(reset_res, Mapping):
        backup_path = reset_res.get("backup_path")
    elif isinstance(reset_res, (str, Path)):
        backup_path = str(reset_res)

    payload: Dict[str, Any] = {
        "command": "paper-reset",
        "account_id": prof.account_id,
        "state_path": str(st_path),
        "initial_equity": str(equity),
        "backup_path": str(backup_path) if backup_path else None,
        "result": dict(reset_res) if isinstance(reset_res, Mapping) else None,
    }
    if getattr(args, "json", False):
        _emit(payload, True)
    else:
        msg = f"已重置 Paper 模拟盘账号 {prof.account_id}: initial_equity={equity}, state_path={st_path}"
        if backup_path:
            msg += f", backup={backup_path}"
        sys.stdout.write(msg + "\n")
    return EXIT_OK


def _cmd_review(args: argparse.Namespace) -> int:
    """自动化定期复盘命令（OBS-P2-3）：汇总三库数据，产出 Markdown/JSON 报告并可选推送 Telegram。"""
    from .review import ReviewConfig, generate_review_report

    dry_mode = str(getattr(args, "dry_run", "live") or "live").strip().lower()
    if dry_mode == "live":
        dry_run_filter: Optional[bool] = False
    elif dry_mode == "sandbox":
        dry_run_filter = True
    elif dry_mode == "all":
        dry_run_filter = None
    else:
        raise ValueError(f"--dry-run 仅支持 live / sandbox / all，当前 {dry_mode!r}")

    fmt = str(getattr(args, "format", "both") or "both").strip().lower()
    if fmt not in ("md", "json", "both"):
        raise ValueError(f"--format 仅支持 md / json / both，当前 {fmt!r}")

    now_ms = int(time.time() * 1000)
    ts_tag = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")

    md_out_path: Optional[Path] = None
    json_out_path: Optional[Path] = None
    raw_out = getattr(args, "out", None)
    raw_out_dir = getattr(args, "out_dir", None)

    if raw_out:
        out_p = Path(str(raw_out))
        if fmt == "md":
            md_out_path = out_p
        elif fmt == "json":
            json_out_path = out_p
        else:
            if out_p.suffix.lower() == ".json":
                json_out_path = out_p
                md_out_path = out_p.with_suffix(".md")
            else:
                md_out_path = out_p
                json_out_path = out_p.with_suffix(".json")
    elif raw_out_dir:
        out_dir = Path(str(raw_out_dir))
        if fmt in ("md", "both"):
            md_out_path = out_dir / f"review_{ts_tag}.md"
        if fmt in ("json", "both"):
            json_out_path = out_dir / f"review_{ts_tag}.json"

    primary_report_path = md_out_path or json_out_path

    cfg = ReviewConfig(
        window=str(getattr(args, "window", "7d") or "7d"),
        account_scope=str(getattr(args, "account", "all") or "all"),
        dry_run=dry_run_filter,
        state_db=getattr(args, "state_db", "data/exbot_state.sqlite"),
        telemetry_db=getattr(args, "telemetry_db", "state/telemetry.db"),
        audit_db=getattr(args, "audit_db", "state/self_audit.db"),
        now_ms=now_ms,
    )
    report = generate_review_report(
        cfg,
        record_run=not bool(getattr(args, "no_record", False)),
        report_path=primary_report_path,
    )

    ai_result = None
    full_markdown = report.markdown
    report_dict = report.to_dict()
    if bool(getattr(args, "ai", False)):
        try:
            from .ai_review import run_ai_review

            ai_result = run_ai_review(
                report,
                config_path=getattr(args, "config", None),
                state_db=cfg.state_db,
                telemetry_db=cfg.telemetry_db,
                audit_db=cfg.audit_db,
            )
        except Exception as ai_exc:  # noqa: BLE001
            from .ai_review import AIReviewResult, render_ai_review_markdown, render_ai_review_telegram

            ai_result = AIReviewResult(status="unavailable", error=f"cli_ai_error:{ai_exc}")
            ai_result.markdown = render_ai_review_markdown(ai_result)
            ai_result.telegram_summary = render_ai_review_telegram(ai_result)

        if ai_result.markdown:
            full_markdown = full_markdown.rstrip() + "\n" + ai_result.markdown
        report_dict["ai_review"] = ai_result.to_dict()

    written_files: List[str] = []
    if md_out_path is not None:
        md_out_path.parent.mkdir(parents=True, exist_ok=True)
        md_out_path.write_text(full_markdown, encoding="utf-8")
        written_files.append(str(md_out_path))
    if json_out_path is not None:
        json_out_path.parent.mkdir(parents=True, exist_ok=True)
        json_out_path.write_text(
            json.dumps(report_dict, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written_files.append(str(json_out_path))

    tg_notified = False
    if bool(getattr(args, "tg_notify", False)):
        tg_cfg = load_telegram_config()
        if tg_cfg is not None:
            notifier = TelegramNotifier(tg_cfg)
            tg_text = report.format_telegram_summary()
            if ai_result is not None and ai_result.telegram_summary:
                tg_text = tg_text.rstrip() + "\n\n" + ai_result.telegram_summary

            async def _send_review_tg() -> bool:
                try:
                    return bool(await notifier.send_text(tg_text))
                finally:
                    if hasattr(notifier, "close"):
                        notifier.close()

            try:
                tg_notified = asyncio.run(_send_review_tg())
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f"Telegram 复盘摘要发送失败（已忽略）: {mask_secrets(str(exc))}\n")

    if getattr(args, "json", False):
        emit_payload = {
            "command": "review",
            "window": cfg.window,
            "account_scope": report.account_scope,
            "dry_run": report.dry_run,
            "written_files": written_files,
            "warnings_count": report_dict["warnings_count"],
            "criticals_count": report_dict["criticals_count"],
            "tg_notified": tg_notified,
            "report": report_dict,
        }
        if ai_result is not None:
            emit_payload["ai_review"] = ai_result.to_dict()
        _emit(emit_payload, True)
    elif written_files:
        sys.stdout.write(
            f"复盘报告已生成 (window={cfg.window}, account={report.account_scope}, "
            f"warnings={report_dict['warnings_count']}, criticals={report_dict['criticals_count']}, "
            f"tg_notified={tg_notified}):\n"
        )
        for fp in written_files:
            sys.stdout.write(f"  - {fp}\n")
    elif fmt == "json":
        sys.stdout.write(json.dumps(report_dict, ensure_ascii=False, indent=2) + "\n")
    else:
        sys.stdout.write(full_markdown)
        if not full_markdown.endswith("\n"):
            sys.stdout.write("\n")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = _SilentArgumentParser(prog="exbot")
    p.add_argument("--version", action="version", version=f"exbot {__version__}")
    sub = p.add_subparsers(dest="subcommand", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--intent", required=True, help="TradeIntent YAML 路径")
        sp.add_argument("--policy", default=None, help="AccountRiskPolicy YAML 路径")
        sp.add_argument("--ref-price", default=None, help="参考市价（Decimal 字符串）")
        sp.add_argument("--ts-ms", type=int, default=None, help="评估毫秒时间戳")
        sp.add_argument("--daily-pnl", default="0", help="当日已实现盈亏")
        sp.add_argument("--open-positions", type=int, default=0, help="当前持仓数")
        sp.add_argument("--no-macro-blackout", action="store_true", help="关闭宏观 ±2h 禁开")
        sp.add_argument("--no-us-open-cap", action="store_true", help="关闭美股开盘 1.0x 封顶")
        sp.add_argument("--json", action="store_true", help="输出单行 JSON")

    sp_check = sub.add_parser("check", help="离线风控与护栏预检")
    _add_common(sp_check)
    sp_check.set_defaults(func=_cmd_check)

    sp_plan = sub.add_parser("plan", help="生成含原生 Stop-Limit 的执行计划")
    _add_common(sp_plan)
    sp_plan.add_argument(
        "--stop-limit-slippage-pct",
        default="0.002",
        help="Stop-Limit 止损单相对触发价的限价滑点比例（默认 0.002 即 0.2%%）",
    )
    sp_plan.set_defaults(func=_cmd_plan)

    sp_run = sub.add_parser("run", help="执行交易意图（默认 Dry-Run）")
    _add_common(sp_run)
    sp_run.add_argument("--state-db", default="exbot_state.sqlite", help="SQLite 状态库路径")
    sp_run.add_argument("--live", action="store_true", help="请求实盘执行（受三重门控保护）")
    sp_run.add_argument("--confirm-live", action="store_true", help="二次确认实盘执行")
    sp_run.add_argument("--exchange", default=None, help="交易所路由（默认取 intent.exchange，可选 binance/okx）")
    sp_run.add_argument("--sandbox", action="store_true", help="使用交易所测试网/Demo")
    sp_run.add_argument("--margin-mode", default="cross", help="保证金模式（isolated/cross/spot）")
    sp_run.add_argument(
        "--stop-limit-slippage-pct",
        default="0.002",
        help="Stop-Limit 止损单相对触发价的限价滑点比例（默认 0.002 即 0.2%%）",
    )
    sp_run.add_argument("--accounts-config", default=None, help="多账号注册表 YAML 路径（如 configs/accounts.yaml）")
    sp_run.add_argument("--account", default=None, help="指定运行该意图的 account_id")
    sp_run.add_argument("--no-telegram", action="store_true", help="禁用 Telegram 通知")
    sp_run.set_defaults(func=_cmd_run)

    sp_status = sub.add_parser("status", help="查询意图状态与审计事件")
    sp_status.add_argument("--state-db", default="exbot_state.sqlite", help="SQLite 状态库路径")
    sp_status.add_argument("--intent-id", default=None, help="指定 intent_id")
    sp_status.add_argument("--account", default=None, help="可选：按 account_id 过滤意图列表")
    sp_status.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_status.set_defaults(func=_cmd_status)

    sp_cancel = sub.add_parser("cancel", help="撤销意图挂单并关闭状态")
    sp_cancel.add_argument("--state-db", default="exbot_state.sqlite", help="SQLite 状态库路径")
    sp_cancel.add_argument("--intent-id", required=True, help="指定 intent_id")
    sp_cancel.add_argument("--policy", default=None, help="AccountRiskPolicy YAML 路径")
    sp_cancel.add_argument("--live", action="store_true", help="实盘撤单")
    sp_cancel.add_argument("--confirm-live", action="store_true", help="二次确认实盘撤单")
    sp_cancel.add_argument("--exchange", default=None, help="交易所路由（默认取意图记录的 exchange，可选 binance/okx）")
    sp_cancel.add_argument("--sandbox", action="store_true", help="使用交易所测试网/Demo")
    sp_cancel.add_argument("--margin-mode", default="cross", help="保证金模式（isolated/cross/spot）")
    sp_cancel.add_argument("--no-telegram", action="store_true", help="禁用 Telegram 通知")
    sp_cancel.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_cancel.set_defaults(func=_cmd_cancel)

    sp_reconcile = sub.add_parser("reconcile", help="扫描非终态意图并校验止损/持仓一致性")
    sp_reconcile.add_argument("--state-db", default="exbot_state.sqlite", help="SQLite 状态库路径")
    sp_reconcile.add_argument("--intent-id", default=None, help="可选：仅检查指定 intent_id")
    sp_reconcile.add_argument(
        "--symbol",
        action="append",
        default=None,
        help="可选：额外纳入巡检的交易对（可多次传入）",
    )
    sp_reconcile.add_argument(
        "--repair",
        action="store_true",
        help="开启对账修复模式（默认 dry-run 预览，实际写入须传 --confirm）",
    )
    sp_reconcile.add_argument(
        "--mode",
        choices=("adopt", "flatten"),
        default=None,
        help="修复模式：adopt（以交易所真值重建本地 intents/virtual_ledger）或 flatten（撤全单并 reduceOnly 市价平仓归零）",
    )
    sp_reconcile.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="仅预览差异不执行写操作（默认启用；传入 --confirm 且不传 --dry-run 时执行写入）",
    )
    sp_reconcile.add_argument(
        "--confirm",
        action="store_true",
        help="显式确认执行 --repair 写操作（与 --repair --mode 联用）",
    )
    sp_reconcile.add_argument("--account-id", default="default", help="修复目标 account_id（默认 default）")
    sp_reconcile.add_argument(
        "--virtual-ledger-path",
        default=None,
        help="可选：virtual_ledger.json 路径（repair 时同步原子重建或清空）",
    )
    sp_reconcile.add_argument("--accounts-config", default=None, help="可选：账号配置 YAML 路径（配合 --live）")
    sp_reconcile.add_argument("--live", action="store_true", help="连接交易所拉取真实持仓与挂单")
    sp_reconcile.add_argument("--exchange", default=None, help="交易所名称（binance/okx）")
    sp_reconcile.add_argument("--sandbox", action="store_true", help="使用交易所测试网/Demo")
    sp_reconcile.add_argument("--margin-mode", default="cross", help="保证金模式（isolated/cross/spot）")
    sp_reconcile.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_reconcile.set_defaults(func=_cmd_reconcile)

    sp_watch = sub.add_parser("watch", help="受控轮询对账与自动退出（过期/失效/超时/宏观冲突/Kill-Switch）")
    sp_watch.add_argument("--state-db", default="exbot_state.sqlite", help="SQLite 状态库路径")
    sp_watch.add_argument("--policy", default=None, help="AccountRiskPolicy YAML 路径")
    sp_watch.add_argument("--interval", type=float, default=5.0, help="轮询间隔（秒）")
    sp_watch.add_argument("--max-iterations", type=int, default=None, help="最大轮询次数（省略则持续运行）")
    sp_watch.add_argument("--ts-ms", type=int, default=None, help="固定评估毫秒时间戳（测试用）")
    sp_watch.add_argument("--ref-price", default=None, help="固定参考市价（Decimal 字符串，用于失效边界测试）")
    sp_watch.add_argument("--atr", default=None, help="固定 ATR 波动率（Decimal 字符串，用于波动失效测试）")
    sp_watch.add_argument("--macro-regime", default=None, help="当前外部宏观状态标签（用于宏观冲突自动退出）")
    sp_watch.add_argument("--kill-switch", action="store_true", help="触发紧急 Kill-Switch 全部撤单平仓并退出")
    sp_watch.add_argument(
        "--symbol",
        action="append",
        default=None,
        help="可选：额外纳入巡检的交易对（可多次传入）",
    )
    sp_watch.add_argument("--live", action="store_true", help="连接实盘交易所轮询监控")
    sp_watch.add_argument("--confirm-live", action="store_true", help="二次确认实盘监控")
    sp_watch.add_argument("--exchange", default=None, help="交易所路由（可选 binance/okx，默认从在途意图推断或 binance）")
    sp_watch.add_argument("--sandbox", action="store_true", help="使用交易所测试网/Demo")
    sp_watch.add_argument("--margin-mode", default="cross", help="保证金模式（isolated/cross/spot）")
    sp_watch.add_argument("--ws-enabled", action="store_true", help="启用 WebSocket 增量状态桥（断线自动重连并降级 REST）")
    sp_watch.add_argument(
        "--missing-stop-loss-policy",
        default="replace",
        choices=("none", "replace", "close"),
        help="检测到缺失止损时的自愈策略（默认 replace，补挂失败自动升级为 close）",
    )
    sp_watch.add_argument(
        "--max-capital-quote",
        default=None,
        help="策略扫盘可用资金封顶（计价币 Decimal 字符串，用于资金隔离）",
    )
    sp_watch.add_argument(
        "--api-error-pause-threshold",
        type=int,
        default=5,
        help="连续 API 异常触发自动暂停的阈值（默认 5，0 表示禁用）",
    )
    sp_watch.add_argument(
        "--log-file",
        default=None,
        help="可选：启用结构化 JSON 日志轮转输出路径",
    )
    sp_watch.add_argument(
        "--telemetry-db",
        default=None,
        help="可选：遥测 SQLite 数据库路径（传空串或 --no-telemetry 关闭）",
    )
    sp_watch.add_argument(
        "--no-telemetry",
        action="store_true",
        help="关闭遥测落盘（优先级高于 --telemetry-db）",
    )
    sp_watch.add_argument(
        "--atr-timeframe",
        default=None,
        help="实时 ATR 计算周期（默认与 --strategy 执行周期对齐，无策略时为 4h）",
    )
    sp_watch.add_argument(
        "--strategy",
        default=None,
        help="可选：自动策略扫描器名称（如 Regime_Breakout_OI_Trend / Dual_Mode_Regime_Router）",
    )
    sp_watch.add_argument(
        "--scan-interval",
        type=float,
        default=60.0,
        help="自动策略扫盘最小间隔（秒，默认 60）",
    )
    sp_watch.add_argument(
        "--trailing-atr-mult",
        default="2.0",
        help="自动策略生成意图的追踪止损 ATR 倍数（默认 2.0）",
    )
    sp_watch.add_argument("--no-chase", action="store_true", help="禁用未成交 Maker 入场挂单的自动追价")
    sp_watch.add_argument(
        "--chase-interval",
        type=float,
        default=5.0,
        help="Maker 追价最小间隔秒数（默认 5.0）",
    )
    sp_watch.add_argument(
        "--chase-max-slippage-pct",
        default="0.006",
        help="Maker 追价相对原入场价的最大滑点比例（默认 0.006 即 0.6%%）",
    )
    sp_watch.add_argument(
        "--chase-max-reprices",
        type=int,
        default=36,
        help="单笔意图最大追价改单次数（默认 36）",
    )
    sp_watch.add_argument(
        "--chase-fallback-taker",
        action="store_true",
        help="达到最大追价次数或 Post-Only 连续被拒时允许退化为普通限价成交",
    )
    sp_watch.add_argument(
        "--stop-limit-slippage-pct",
        default="0.002",
        help="Stop-Limit 止损单相对触发价的限价滑点比例（默认 0.002 即 0.2%%）",
    )
    sp_watch.add_argument("--no-telegram", action="store_true", help="禁用 Telegram 通知与指令轮询")
    sp_watch.add_argument("--tg-notify-only", action="store_true", help="仅发送带 [PAPER] 标签的 Telegram 通知（不启动 getUpdates 轮询，优先级高于 --no-telegram）")
    sp_watch.add_argument("--tg-env-file", default=None, help="可选：独立 Telegram Bot 的 .env 文件路径（如 .secrets/tg_shadow.env）")
    sp_watch.add_argument("--paper-state-dir", default=None, help="跨进程 /paper 只读查询目录（默认 state，支持环境变量 EXBOT_PAPER_STATE_DIR）")
    sp_watch.add_argument("--paper-health-url", default=None, help="可选：模拟盘服务健康检查 URL（如 http://127.0.0.1:9109/healthz，支持环境变量 EXBOT_PAPER_HEALTH_URL）")
    sp_watch.add_argument("--no-collect", action="store_true", help="禁用核心运行时的 SOXL 后台定时数据归集")
    sp_watch.add_argument("--collect", action="store_true", help="即使指定 --max-iterations 也强制开启 SOXL 后台归集")
    sp_watch.add_argument("--collect-daily-time", default="06:30", help="SOXL 每日定时归集北京时间 HH:MM（默认 06:30；设为空串改用间隔模式）")
    sp_watch.add_argument("--collect-interval", type=float, default=None, help="SOXL 后台数据归集固定间隔秒数（传入后覆盖每日定时模式）")
    sp_watch.add_argument("--collect-db", default=None, help="行情归档 SQLite 路径（默认 data/market_archive.sqlite）")
    sp_watch.add_argument("--accounts-config", default=None, help="多账号注册表 YAML 路径（如 configs/accounts.yaml）")
    sp_watch.add_argument("--strategies-config", default=None, help="多策略配置 YAML 路径（如 configs/strategies.yaml）")
    sp_watch.add_argument("--account", default=None, help="可选：指定单账号 account_id")
    sp_watch.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_watch.set_defaults(func=_cmd_watch)

    sp_tg_menu = sub.add_parser("tg-menu", help="同步 Telegram 客户端命令菜单并可选发送交互式主菜单")
    sp_tg_menu.add_argument("--state-db", default="exbot_state.sqlite", help="SQLite 状态库路径")
    sp_tg_menu.add_argument("--send-menu", action="store_true", help="同时向授权会话推送交互式主菜单")
    sp_tg_menu.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_tg_menu.set_defaults(func=_cmd_tg_menu)

    sp_accounts = sub.add_parser("accounts", help="离线校验多账号注册表、环境与密钥配置状态（不输出密钥明文）")
    sp_accounts.add_argument(
        "--accounts-config",
        default="configs/accounts.yaml",
        help="账号注册表 YAML 路径（默认 configs/accounts.yaml）",
    )
    sp_accounts.add_argument("--account", default=None, help="可选：仅检查指定 account_id")
    sp_accounts.add_argument(
        "--no-strict-permissions",
        action="store_true",
        help="放宽密钥文件 0600 权限校验为仅告警",
    )
    sp_accounts.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_accounts.set_defaults(func=_cmd_accounts)

    sp_multi_watch = sub.add_parser(
        "multi-watch",
        help="多账号多策略并发守护（加载 accounts.yaml + strategies.yaml）",
    )
    sp_multi_watch.add_argument(
        "--accounts-config",
        default="configs/accounts.yaml",
        help="账号注册表 YAML 路径（默认 configs/accounts.yaml）",
    )
    sp_multi_watch.add_argument(
        "--strategies-config",
        default="configs/strategies.yaml",
        help="策略配置 YAML 路径（默认 configs/strategies.yaml）",
    )
    sp_multi_watch.add_argument("--account", default=None, help="可选：仅运行指定 account_id")
    sp_multi_watch.add_argument("--state-db", default="data/exbot_state.sqlite", help="SQLite 状态库路径（默认 data/exbot_state.sqlite）")
    sp_multi_watch.add_argument("--policy", default=None, help="默认 AccountRiskPolicy YAML 路径")
    sp_multi_watch.add_argument("--interval", type=float, default=5.0, help="主循环轮询间隔（秒）")
    sp_multi_watch.add_argument("--max-iterations", type=int, default=None, help="最大轮询次数（省略则持续运行）")
    sp_multi_watch.add_argument("--live", action="store_true", help="允许运行 live 环境账号（需配合 --confirm-live）")
    sp_multi_watch.add_argument("--confirm-live", action="store_true", help="二次确认实盘模式")
    sp_multi_watch.add_argument("--ws-enabled", action="store_true", help="启用公私分离 WebSocket 状态总线")
    sp_multi_watch.add_argument("--log-file", default=None, help="可选：结构化 JSON 日志轮转输出路径")
    sp_multi_watch.add_argument(
        "--telemetry-db",
        default="state/telemetry.db",
        help="遥测 SQLite 数据库路径（默认 state/telemetry.db，传空串关闭）",
    )
    sp_multi_watch.add_argument(
        "--no-telemetry",
        action="store_true",
        help="关闭全部遥测落盘（优先级高于 --telemetry-db）",
    )
    sp_multi_watch.add_argument(
        "--audit-db",
        default=None,
        help="可选：显式指定自审计 SQLite 路径（如 /opt/trading_auto/state/self_audit.db）",
    )
    sp_multi_watch.add_argument(
        "--audit-state-dir",
        default=None,
        help="可选：显式指定自审计状态目录（默认按 state_db 文件名隔离为 audit_<stem>）",
    )
    sp_multi_watch.add_argument("--tg-enable", action="store_true", help="显式启用 Telegram 通知与指令控制")
    sp_multi_watch.add_argument("--no-telegram", action="store_true", help="禁用 Telegram 通知与指令控制")
    sp_multi_watch.add_argument("--tg-notify-only", action="store_true", help="仅发送带 [PAPER] 标签的 Telegram 通知（不启动 getUpdates 轮询，优先级高于 --no-telegram）")
    sp_multi_watch.add_argument("--tg-env-file", default=None, help="可选：独立 Telegram Bot 的 .env 文件路径（如 .secrets/tg_shadow.env）")
    sp_multi_watch.add_argument("--paper-state-dir", default=None, help="跨进程 /paper 只读查询目录（默认 state，支持环境变量 EXBOT_PAPER_STATE_DIR）")
    sp_multi_watch.add_argument("--paper-health-url", default=None, help="可选：模拟盘服务健康检查 URL（如 http://127.0.0.1:9109/healthz，支持环境变量 EXBOT_PAPER_HEALTH_URL）")
    sp_multi_watch.add_argument("--paper-digest-hours", type=float, default=0.0, help="模拟盘定时播报间隔小时数（默认 0.0 关闭；>0 时定期发送 [PAPER] 净值与持仓摘要）")
    sp_multi_watch.add_argument(
        "--shutdown-cancel-entering",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="SIGTERM 优雅停机时自动撤销所有未成交（filled_qty==0）的 entering 挂单（默认 True）",
    )
    sp_multi_watch.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_multi_watch.set_defaults(func=_cmd_multi_watch)

    sp_review = sub.add_parser(
        "review",
        help="自动化定期实盘复盘（汇总状态库/遥测库/自审库，产出 Markdown/JSON 报告）",
    )
    sp_review.add_argument("--window", default="7d", help="复盘时间窗口（如 24h、2d、7d、30d，默认 7d）")
    sp_review.add_argument("--account", default="all", help="账号范围（all 或指定 account_id，默认 all）")
    sp_review.add_argument(
        "--dry-run",
        default="live",
        choices=("live", "sandbox", "all"),
        help="环境过滤模式（live / sandbox / all，默认 live）",
    )
    sp_review.add_argument(
        "--state-db",
        default="data/exbot_state.sqlite",
        help="交易状态 SQLite 路径（默认 data/exbot_state.sqlite）",
    )
    sp_review.add_argument(
        "--telemetry-db",
        default="state/telemetry.db",
        help="遥测时序 SQLite 路径（默认 state/telemetry.db）",
    )
    sp_review.add_argument(
        "--audit-db",
        default="state/self_audit.db",
        help="自审计 SQLite 路径（默认 state/self_audit.db）",
    )
    sp_review.add_argument("--out", default=None, help="可选：单个报告输出文件路径")
    sp_review.add_argument(
        "--out-dir",
        default=None,
        help="可选：报告输出目录（自动生成 review_YYYYMMDD_HHMMSS.md 与 .json）",
    )
    sp_review.add_argument(
        "--format",
        default="both",
        choices=("md", "json", "both"),
        help="输出格式（md / json / both，默认 both）",
    )
    sp_review.add_argument(
        "--tg-notify",
        action="store_true",
        help="若已配置 Telegram 环境变量，推送复盘核心摘要与预警项",
    )
    sp_review.add_argument(
        "--no-record",
        action="store_true",
        help="仅生成报告，不写入 telemetry.db 的 review_runs 台账",
    )
    sp_review.add_argument(
        "--ai",
        action="store_true",
        default=False,
        help="启用离线只读盘后 AI 复盘分析（默认关闭；LLM 不可用时优雅降级）",
    )
    sp_review.add_argument(
        "--config",
        default=None,
        help="可选：只读策略 YAML 配置路径（供 --ai 脱敏快照与参数白名单校验）",
    )
    sp_review.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_review.set_defaults(func=_cmd_review)

    sp_paper_status = sub.add_parser(
        "paper-status",
        help="查看 Shadow Paper 模拟盘账户净值、盈亏、费用、持仓与挂单汇总",
    )
    sp_paper_status.add_argument(
        "--accounts-config",
        required=True,
        help="多账号注册表 YAML 路径（如 configs/local/btc_eth_joint_v45_shadow.yaml）",
    )
    sp_paper_status.add_argument(
        "--account",
        default=None,
        help="可选：仅查看指定 account_id",
    )
    sp_paper_status.add_argument(
        "--state-dir",
        default="state",
        help="Paper 状态文件默认目录（默认 state）",
    )
    sp_paper_status.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_paper_status.set_defaults(func=_cmd_paper_status)

    sp_paper_reset = sub.add_parser(
        "paper-reset",
        help="安全重置指定 Shadow Paper 模拟盘账号状态（拒绝实盘账号，重置前备份旧文件）",
    )
    sp_paper_reset.add_argument(
        "--accounts-config",
        required=True,
        help="多账号注册表 YAML 路径",
    )
    sp_paper_reset.add_argument(
        "--account",
        required=True,
        help="要重置的 Paper 模拟盘 account_id",
    )
    sp_paper_reset.add_argument(
        "--equity",
        required=True,
        help="重置后的初始模拟本金（USDT，必须 > 0）",
    )
    sp_paper_reset.add_argument(
        "--confirm",
        action="store_true",
        help="显式确认执行重置（必填）",
    )
    sp_paper_reset.add_argument(
        "--state-dir",
        default="state",
        help="Paper 状态文件默认目录（默认 state）",
    )
    sp_paper_reset.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_paper_reset.set_defaults(func=_cmd_paper_reset)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except ValueError as exc:
        sys.stderr.write(f"参数错误: {exc}\n")
        return EXIT_VALIDATION
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_OK

    from exexec.config import ConfigError

    try:
        return int(args.func(args))
    except (ValueError, TypeError, KeyError, FileNotFoundError, ConfigError) as exc:
        sys.stderr.write(f"校验/输入错误: {mask_secrets(str(exc))}\n")
        return EXIT_VALIDATION
    except Exception as exc:  # pragma: no cover
        sys.stderr.write(f"运行异常: {mask_secrets(str(exc))}\n")
        return EXIT_RUNTIME


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
