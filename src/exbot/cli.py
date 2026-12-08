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
import json
import math
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import yaml

from exexec.models import MarginMode, MarketPrecision, to_decimal

from .guards import ExecutionGuard, ExecutionGuardConfig
from .intent import TradeIntent
from .live import (
    build_live_binance_backend,
    make_live_atr_fn,
    make_live_price_fn,
)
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
from .telegram import TelegramBotController, TelegramNotifier, load_telegram_config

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


def _build_telegram_wiring(no_telegram: bool) -> tuple[Optional[TelegramNotifier], Optional[TelegramBotController]]:
    if no_telegram:
        return None, None
    cfg = load_telegram_config()
    if cfg is None:
        return None, None
    notifier = TelegramNotifier(cfg)
    controller = TelegramBotController(cfg, notifier=notifier)
    return notifier, controller


def _cmd_run(args: argparse.Namespace) -> int:
    intent = TradeIntent.from_yaml(args.intent)
    policy = _load_policy(args.policy)
    stop_limit_slippage_pct = to_decimal(getattr(args, "stop_limit_slippage_pct", None))
    if stop_limit_slippage_pct is None:
        stop_limit_slippage_pct = Decimal("0.002")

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
            backend = build_live_binance_backend(
                intent.symbol,
                margin_mode=MarginMode.from_value(args.margin_mode),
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
        records = [r.to_dict() for r in store.list_intents()]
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
                backend = build_live_binance_backend(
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
                        config=RunnerConfig(confirm_live=True),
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
            from strategies.soxl_paradigms import STRATEGY_REGISTRY

            entry = STRATEGY_REGISTRY.get(strategy_name)
            atr_timeframe = str(entry["exec_timeframe"]) if entry else "4h"
        else:
            atr_timeframe = "4h"
    trailing_mult = to_decimal(getattr(args, "trailing_atr_mult", "2.0"))

    store = IntentStore(args.state_db)
    notifier, tg_ctrl = _build_telegram_wiring(getattr(args, "no_telegram", False))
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
    chase_max_reprices = int(getattr(args, "chase_max_reprices", 12))
    chase_fallback_taker = bool(getattr(args, "chase_fallback_taker", False))
    stop_limit_slippage_pct = to_decimal(getattr(args, "stop_limit_slippage_pct", None))
    if stop_limit_slippage_pct is None:
        stop_limit_slippage_pct = Decimal("0.002")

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
                    )
                )

            async def _watch_live() -> Any:
                backend = build_live_binance_backend(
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
                            chase_enabled=chase_enabled,
                            chase_interval_sec=chase_interval,
                            chase_max_slippage_pct=chase_max_slippage_pct,
                            chase_max_reprices=chase_max_reprices,
                            chase_fallback_to_taker=chase_fallback_taker,
                            stop_limit_slippage_pct=stop_limit_slippage_pct,
                        ),
                        notifier=notifier,
                    )
                    now_ms_fn = (lambda: int(args.ts_ms)) if args.ts_ms is not None else None
                    return await runner.run_loop(
                        poll_interval_sec=float(args.interval),
                        max_iterations=args.max_iterations,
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
            ),
            notifier=notifier,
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
                )
            )
        now_ms_fn = (lambda: int(args.ts_ms)) if args.ts_ms is not None else None
        summaries = asyncio.run(
            runner.run_loop(
                poll_interval_sec=float(args.interval),
                max_iterations=args.max_iterations,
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
        )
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
    sp_run.add_argument("--sandbox", action="store_true", help="使用交易所测试网/Demo")
    sp_run.add_argument("--margin-mode", default="cross", help="保证金模式（isolated/cross/spot）")
    sp_run.add_argument(
        "--stop-limit-slippage-pct",
        default="0.002",
        help="Stop-Limit 止损单相对触发价的限价滑点比例（默认 0.002 即 0.2%%）",
    )
    sp_run.add_argument("--no-telegram", action="store_true", help="禁用 Telegram 通知")
    sp_run.set_defaults(func=_cmd_run)

    sp_status = sub.add_parser("status", help="查询意图状态与审计事件")
    sp_status.add_argument("--state-db", default="exbot_state.sqlite", help="SQLite 状态库路径")
    sp_status.add_argument("--intent-id", default=None, help="指定 intent_id")
    sp_status.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_status.set_defaults(func=_cmd_status)

    sp_cancel = sub.add_parser("cancel", help="撤销意图挂单并关闭状态")
    sp_cancel.add_argument("--state-db", default="exbot_state.sqlite", help="SQLite 状态库路径")
    sp_cancel.add_argument("--intent-id", required=True, help="指定 intent_id")
    sp_cancel.add_argument("--policy", default=None, help="AccountRiskPolicy YAML 路径")
    sp_cancel.add_argument("--live", action="store_true", help="实盘撤单")
    sp_cancel.add_argument("--confirm-live", action="store_true", help="二次确认实盘撤单")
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
    sp_watch.add_argument("--sandbox", action="store_true", help="使用交易所测试网/Demo")
    sp_watch.add_argument("--margin-mode", default="cross", help="保证金模式（isolated/cross/spot）")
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
        default=12,
        help="单笔意图最大追价改单次数（默认 12）",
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
    sp_watch.add_argument("--no-collect", action="store_true", help="禁用核心运行时的 SOXL 后台定时数据归集")
    sp_watch.add_argument("--collect", action="store_true", help="即使指定 --max-iterations 也强制开启 SOXL 后台归集")
    sp_watch.add_argument("--collect-daily-time", default="06:30", help="SOXL 每日定时归集北京时间 HH:MM（默认 06:30；设为空串改用间隔模式）")
    sp_watch.add_argument("--collect-interval", type=float, default=None, help="SOXL 后台数据归集固定间隔秒数（传入后覆盖每日定时模式）")
    sp_watch.add_argument("--collect-db", default=None, help="行情归档 SQLite 路径（默认 data/market_archive.sqlite）")
    sp_watch.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_watch.set_defaults(func=_cmd_watch)

    sp_tg_menu = sub.add_parser("tg-menu", help="同步 Telegram 客户端命令菜单并可选发送交互式主菜单")
    sp_tg_menu.add_argument("--state-db", default="exbot_state.sqlite", help="SQLite 状态库路径")
    sp_tg_menu.add_argument("--send-menu", action="store_true", help="同时向授权会话推送交互式主菜单")
    sp_tg_menu.add_argument("--json", action="store_true", help="输出单行 JSON")
    sp_tg_menu.set_defaults(func=_cmd_tg_menu)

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

    try:
        return int(args.func(args))
    except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
        sys.stderr.write(f"校验/输入错误: {exc}\n")
        return EXIT_VALIDATION
    except Exception as exc:  # pragma: no cover
        sys.stderr.write(f"运行异常: {exc}\n")
        return EXIT_RUNTIME
