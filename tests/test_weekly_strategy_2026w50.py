# -*- coding: utf-8 -*-
"""2026-W50 (2026-12-07 ~ 2026-12-11) SOXL/USDT:USDT 周度策略配置与 Dry-Run 仿真测试。"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from exbot.cli import EXIT_OK, EXIT_VALIDATION, main as exbot_cli_main
from exbot.guards import ExecutionGuard
from exbot.intent import TradeIntent
from exbot.risk import AccountRiskPolicy, RiskCheckContext, RiskGuard
from exbot.runner import (
    AdapterBackend,
    DryRunBackend,
    ExecutionRunner,
    RunnerConfig,
    build_execution_plan,
    default_precision_for_symbol,
)
from exbot.store import IntentStatus, IntentStore
from exexec.config import ExchangeConfig
from exexec.exchanges.base import GridOrderRejected, Secrets
from exexec.exchanges.binance import BinanceAdapter
from exexec.models import MarginMode, OrderRequest, OrderResult, OrderStatus, Side

import atexit
import tempfile

_WEEKLY_YAML_FIXTURES = {'intent_a_post_event_long.yaml': '# Scenario A: Post-event right-side LONG above $42.40\n# Valid ONLY AFTER CPI blackout ends (2026-12-10 15:30 UTC)\n# Stop distance = 42.40 - 39.55 = $2.85 | TP = $48.80 (R:R = 2.25:1)\n# Qty = floor(1.00 / 2.85, 0.01) = 0.35 | Notional = 14.84 USDT (>= 5.0, <= 30.0)\n\nintent_id: "soxl-2026w50-a-breakout-long"\nexchange: "binance"\nsymbol: "SOXL/USDT:USDT"\nmarket_type: "cross"\ndirection: "long"\nexecution_mode: "bracket"\nentry_price: "42.40"\nstop_loss: "39.55"\ntake_profits:\n  - price: "48.80"\n    ratio: "1.00"\nrisk_budget_quote: "1.00"\nmax_notional_quote: "30.00"\nleverage: "1.5"\ntrailing_atr_mult: "1.5"\nexpires_at_ms: 1797022800000  # 2026-12-11T21:00:00Z (Friday US close)\nmax_hold_ms: 172800000        # 48h\ninvalidation_price_low: "38.00"\ninvalidation_max_atr: "5.60"  # 4H ATR threshold (~2.5x 4H ATR $2.23)\nmacro_regime: null\nthesis: "Scenario A: Post-CPI right-side LONG after 2026-12-10 15:30Z; entry=$42.40, SL=$39.55, single TP=$48.80 (2.25:1)."\ndry_run: true\n', 'intent_b1_dip_long_3545.yaml': '# Scenario B1: Non-event left-side dip LONG at $35.65 support\n# Must expire before FOMC blackout (2026-12-09 17:00 UTC)\n# Stop distance = 35.65 - 33.05 = $2.60 | TP = $41.50 (R:R = 2.25:1)\n# Qty = floor(1.00 / 2.60, 0.01) = 0.38 | Notional = 13.547 USDT (>= 5.0, <= 30.0)\n\nintent_id: "soxl-2026w50-b1-dip-long-3545"\nexchange: "binance"\nsymbol: "SOXL/USDT:USDT"\nmarket_type: "cross"\ndirection: "long"\nexecution_mode: "bracket"\nentry_price: "35.65"\nstop_loss: "33.05"\ntake_profits:\n  - price: "41.50"\n    ratio: "1.00"\nrisk_budget_quote: "1.00"\nmax_notional_quote: "30.00"\nleverage: "1.5"\ntrailing_atr_mult: "1.5"\nexpires_at_ms: 1796835600000  # 2026-12-09T17:00:00Z (Pre-FOMC blackout start)\nmax_hold_ms: 172800000        # 48h\ninvalidation_max_atr: "5.60"  # 4H ATR threshold (~2.5x 4H ATR $2.23)\nmacro_regime: null\nthesis: "Scenario B1: Pre-FOMC left-side dip LONG at $35.65 support; SL=$33.05, single TP=$41.50 (2.25:1); expires before FOMC blackout."\ndry_run: true\n', 'intent_b2_deep_dip_long_3050.yaml': '# Scenario B2: Non-event left-side deep dip LONG in $29.88~$31.00 zone ($30.50)\n# Must expire before FOMC blackout (2026-12-09 17:00 UTC)\n# Stop distance = 30.50 - 27.15 = $3.35 | TP = $37.25 (R:R = 2.01:1)\n# Qty = floor(1.00 / 3.35, 0.01) = 0.29 | Notional = 8.845 USDT (>= 5.0, <= 30.0)\n\nintent_id: "soxl-2026w50-b2-dip-long-3050"\nexchange: "binance"\nsymbol: "SOXL/USDT:USDT"\nmarket_type: "cross"\ndirection: "long"\nexecution_mode: "bracket"\nentry_price: "30.50"\nstop_loss: "27.15"\ntake_profits:\n  - price: "37.25"\n    ratio: "1.00"\nrisk_budget_quote: "1.00"\nmax_notional_quote: "30.00"\nleverage: "1.5"\ntrailing_atr_mult: "1.5"\nexpires_at_ms: 1796835600000  # 2026-12-09T17:00:00Z (Pre-FOMC blackout start)\nmax_hold_ms: 172800000        # 48h\ninvalidation_max_atr: "5.60"  # 4H ATR threshold (~2.5x 4H ATR $2.23)\nmacro_regime: null\nthesis: "Scenario B2: Pre-FOMC deep dip LONG at $30.50 ($29.88-$31.00 demand zone); SL=$27.15, single TP=$37.25 (2.01:1); expires before FOMC blackout."\ndry_run: true\n', 'intent_c_breakdown_short.yaml': '# Scenario C (C1 Breakdown): Rebuilt positive-expectancy SHORT below $35.45 support\n# Entry = $35.25, SL = $37.35 (stop_distance = $2.10), TP = $30.50 (R:R = 2.26:1)\n# Qty = floor(1.00 / 2.10, 0.01) = 0.47 | Notional = 16.5675 USDT (>= 5.0, <= 30.0)\n# Alternative C2 Resistance Short (documented in report): entry="39.10", SL="41.10", TP="34.30" (2.40:1)\n\nintent_id: "soxl-2026w50-c-breakdown-short"\nexchange: "binance"\nsymbol: "SOXL/USDT:USDT"\nmarket_type: "cross"\ndirection: "short"\nexecution_mode: "bracket"\nentry_price: "35.25"\nstop_loss: "37.35"\ntake_profits:\n  - price: "30.50"\n    ratio: "1.00"\nrisk_budget_quote: "1.00"\nmax_notional_quote: "30.00"\nleverage: "1.5"\ntrailing_atr_mult: "1.5"\nexpires_at_ms: 1797022800000  # 2026-12-11T21:00:00Z (Friday US close)\nmax_hold_ms: 172800000        # 48h\ninvalidation_price_high: "42.76"\ninvalidation_max_atr: "5.60"  # 4H ATR threshold (~2.5x 4H ATR $2.23)\nmacro_regime: null\nthesis: "Scenario C1: Breakdown SHORT at $35.25, SL=$37.35, single TP=$30.50 (2.26:1); positive-expectancy rebuild."\ndry_run: true\n', 'policy_live.yaml': '# 2026-W50 (2026-12-07 ~ 2026-12-11) AccountRiskPolicy\n# Scope: Binance USD-M Perpetual Futures (SOXL/USDT:USDT, One-Way Mode)\n# Safety Baseline: Dry-Run default (live overrides belong in configs/local/, ignored by git)\n\nmax_single_risk_quote: "1.00"\nmax_daily_loss_quote: "2.00"\nmax_open_positions: 1\nmax_leverage: "1.5"\nallow_live: false\nkill_switch: false\n'}
_WEEKLY_TMP_DIR = tempfile.TemporaryDirectory(prefix='exbot_w50_test_')
atexit.register(_WEEKLY_TMP_DIR.cleanup)
WEEKLY_DIR = Path(_WEEKLY_TMP_DIR.name)
for _fname, _content in _WEEKLY_YAML_FIXTURES.items():
    (WEEKLY_DIR / _fname).write_text(_content, encoding='utf-8')


INTENT_FILES = (
    "intent_a_post_event_long.yaml",
    "intent_b1_dip_long_3545.yaml",
    "intent_b2_deep_dip_long_3050.yaml",
    "intent_c_breakdown_short.yaml",
)


def _utc_ms(year: int, month: int, day: int, hour: int, minute: int) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp() * 1000)


def _load_weekly_policy() -> AccountRiskPolicy:
    raw = yaml.safe_load((WEEKLY_DIR / "policy_live.yaml").read_text(encoding="utf-8"))
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal(str(raw["max_single_risk_quote"])),
        max_daily_loss_quote=Decimal(str(raw["max_daily_loss_quote"])),
        max_open_positions=int(raw["max_open_positions"]),
        max_leverage=Decimal(str(raw["max_leverage"])),
        allow_live=bool(raw["allow_live"]),
        kill_switch=bool(raw["kill_switch"]),
    )


def test_weekly_policy_and_intents_safety_invariants() -> None:
    policy = _load_weekly_policy()
    assert policy.allow_live is False
    assert policy.kill_switch is False
    assert policy.max_leverage == Decimal("1.5")
    assert policy.max_open_positions == 1
    assert policy.max_single_risk_quote == Decimal("1.00")
    assert policy.max_daily_loss_quote == Decimal("2.00")

    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    assert prec.price_tick == Decimal("0.01")
    assert prec.amount_step == Decimal("0.01")
    assert prec.min_notional == Decimal("5")

    guard = ExecutionGuard()
    risk = RiskGuard(policy, execution_guard=guard)
    non_blackout_ts = _utc_ms(2026, 12, 7, 14, 0)  # Monday 09:00 ET (before open / no macro event)

    for fname in INTENT_FILES:
        intent = TradeIntent.from_yaml(WEEKLY_DIR / fname)
        assert intent.dry_run is True
        assert intent.exchange == "binance"
        assert intent.symbol == "SOXL/USDT:USDT"
        assert intent.market_type == MarginMode.CROSS
        assert intent.leverage == Decimal("1.5")
        assert intent.max_notional_quote == Decimal("30.00")
        assert intent.risk_budget_quote <= Decimal("1.00")
        assert intent.macro_regime is None
        assert intent.invalidation_max_atr == Decimal("5.60")
        assert intent.max_hold_ms == 172_800_000
        assert len(intent.take_profits) == 1
        assert intent.take_profits[0].ratio == Decimal("1.00")

        ctx = RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=prec,
            reference_price=intent.entry_price,
            ts_ms=non_blackout_ts,
            available_margin_quote=Decimal("20.00"),
        )
        res = risk.validate(intent, ctx)
        assert res.approved is True, f"{fname} rejected: {res.reasons}"
        assert res.effective_leverage <= Decimal("1.5")
        assert res.estimated_notional >= Decimal("5.0")
        assert res.estimated_notional <= Decimal("30.00")
        assert res.estimated_max_loss <= intent.risk_budget_quote

        plan = build_execution_plan(intent, res, prec)
        assert plan.stop_loss_order.order_type in ("stop_limit", "stop_market")
        assert plan.stop_loss_order.reduce_only is True
        for tp in plan.take_profit_orders:
            assert tp.qty * tp.price >= Decimal("5.0"), f"{fname} TP leg below min_notional: {tp}"


@pytest.mark.parametrize(
    ("ts_ms", "expected_event"),
    [
        (_utc_ms(2026, 12, 9, 17, 0), "FOMC"),
        (_utc_ms(2026, 12, 9, 19, 0), "FOMC"),
        (_utc_ms(2026, 12, 9, 21, 0), "FOMC"),
        (_utc_ms(2026, 12, 10, 11, 30), "CPI"),
        (_utc_ms(2026, 12, 10, 13, 30), "CPI"),
        (_utc_ms(2026, 12, 10, 15, 30), "CPI"),
    ],
)
def test_fomc_and_cpi_blackout_blocks_entries(ts_ms: int, expected_event: str) -> None:
    policy = _load_weekly_policy()
    risk = RiskGuard(policy, execution_guard=ExecutionGuard())
    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    intent = TradeIntent.from_yaml(WEEKLY_DIR / "intent_a_post_event_long.yaml")
    ctx = RiskCheckContext(
        daily_realized_pnl=Decimal("0"),
        open_positions_count=0,
        market_precision=prec,
        reference_price=intent.entry_price,
        ts_ms=ts_ms,
        available_margin_quote=Decimal("20.00"),
    )
    res = risk.validate(intent, ctx)
    assert res.approved is False
    assert res.macro_blackout_event == expected_event


@pytest.mark.asyncio
async def test_pre_fomc_b1_b2_expire_before_blackout(tmp_path: Path) -> None:
    policy = _load_weekly_policy()
    store = IntentStore(tmp_path / "state.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(
        policy=policy,
        store=store,
        backend=backend,
        execution_guard=ExecutionGuard(),
        config=RunnerConfig(confirm_live=False),
    )
    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    submit_ts = _utc_ms(2026, 12, 7, 15, 30)  # Monday 10:30 ET

    try:
        b1 = TradeIntent.from_yaml(WEEKLY_DIR / "intent_b1_dip_long_3545.yaml")
        rec = await runner.submit_intent(b1, precision=prec, reference_price=b1.entry_price, ts_ms=submit_ts)
        assert rec.status == IntentStatus.ENTERING

        # At 2026-12-09 17:00:01 UTC (FOMC blackout start + 1s), unfilled B1 must auto-expire
        await runner.run_loop(
            poll_interval_sec=0.01,
            max_iterations=1,
            now_ms_fn=lambda: _utc_ms(2026, 12, 9, 17, 0) + 1000,
        )
        expired_rec = store.get_intent(b1.intent_id)
        assert expired_rec is not None
        assert expired_rec.status == IntentStatus.EXPIRED
    finally:
        store.close()


@pytest.mark.asyncio
async def test_weekly_auto_exit_guards_on_macro_atr_and_max_hold(tmp_path: Path) -> None:
    policy = _load_weekly_policy()
    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    submit_ts = _utc_ms(2026, 12, 7, 15, 30)

    # 1. Macro regime conflict exit (explicit macro_regime="risk_off_broad" -> "liquidity_squeeze"),
    # while weekly default macro_regime=None does not trigger conflict exit
    store1 = IntentStore(tmp_path / "s1.sqlite")
    try:
        backend1 = DryRunBackend(fill_entries_immediately=True)
        backend1.set_price("SOXL/USDT:USDT", Decimal("35.25"))
        runner1 = ExecutionRunner(
            policy=policy,
            store=store1,
            backend=backend1,
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        intent_c = replace(
            TradeIntent.from_yaml(WEEKLY_DIR / "intent_c_breakdown_short.yaml"),
            macro_regime="risk_off_broad",
        )
        rec_c = await runner1.submit_intent(
            intent_c, precision=prec, reference_price=intent_c.entry_price, ts_ms=submit_ts
        )
        assert rec_c.status == IntentStatus.ACTIVE

        summaries1 = await runner1.run_loop(
            poll_interval_sec=0.01,
            max_iterations=1,
            now_ms_fn=lambda: submit_ts + 60_000,
            macro_regime="liquidity_squeeze",
        )
        summary1 = summaries1[0]
        assert len(summary1.auto_exited_intents) == 1
        assert summary1.auto_exited_intents[0]["reason"] == "macro_regime_conflict:risk_off_broad->liquidity_squeeze"
    finally:
        store1.close()

    # 2. ATR invalidation exit (4H ATR > 5.60)
    store2 = IntentStore(tmp_path / "s2.sqlite")
    try:
        backend2 = DryRunBackend(fill_entries_immediately=True)
        backend2.set_price("SOXL/USDT:USDT", Decimal("42.40"))
        runner2 = ExecutionRunner(
            policy=policy,
            store=store2,
            backend=backend2,
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        intent_a = TradeIntent.from_yaml(WEEKLY_DIR / "intent_a_post_event_long.yaml")
        rec_a = await runner2.submit_intent(
            intent_a, precision=prec, reference_price=intent_a.entry_price, ts_ms=submit_ts
        )
        assert rec_a.status == IntentStatus.ACTIVE

        summaries2 = await runner2.run_loop(
            poll_interval_sec=0.01,
            max_iterations=1,
            now_ms_fn=lambda: submit_ts + 60_000,
            atr_fn=lambda _sym: Decimal("5.75"),
            macro_regime="risk_off_broad",
        )
        summary2 = summaries2[0]
        assert len(summary2.auto_exited_intents) == 1
        assert "atr_exceeded_invalidation" in summary2.auto_exited_intents[0]["reason"]
    finally:
        store2.close()

    # 3. max_hold_ms exit (>= 48h)
    store3 = IntentStore(tmp_path / "s3.sqlite")
    try:
        backend3 = DryRunBackend(fill_entries_immediately=True)
        backend3.set_price("SOXL/USDT:USDT", Decimal("35.65"))
        runner3 = ExecutionRunner(
            policy=policy,
            store=store3,
            backend=backend3,
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        intent_b1 = TradeIntent.from_yaml(WEEKLY_DIR / "intent_b1_dip_long_3545.yaml")
        rec_b1 = await runner3.submit_intent(
            intent_b1, precision=prec, reference_price=intent_b1.entry_price, ts_ms=submit_ts
        )
        assert rec_b1.status == IntentStatus.ACTIVE

        summaries3 = await runner3.run_loop(
            poll_interval_sec=0.01,
            max_iterations=1,
            now_ms_fn=lambda: submit_ts + 172_800_000,
            macro_regime="risk_off_broad",
        )
        summary3 = summaries3[0]
        assert len(summary3.auto_exited_intents) == 1
        assert "max_hold_exceeded" in summary3.auto_exited_intents[0]["reason"]
    finally:
        store3.close()


@pytest.mark.parametrize(
    "ts_ms",
    [
        _utc_ms(2026, 12, 9, 21, 0) + 1000,   # 1s after FOMC blackout
        _utc_ms(2026, 12, 10, 15, 30) + 1000,  # 1s after CPI blackout
    ],
)
def test_post_event_approval_after_blackout_ends(ts_ms: int) -> None:
    policy = _load_weekly_policy()
    risk = RiskGuard(policy, execution_guard=ExecutionGuard())
    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    intent_a = TradeIntent.from_yaml(WEEKLY_DIR / "intent_a_post_event_long.yaml")
    ctx = RiskCheckContext(
        daily_realized_pnl=Decimal("0"),
        open_positions_count=0,
        market_precision=prec,
        reference_price=intent_a.entry_price,
        ts_ms=ts_ms,
        available_margin_quote=Decimal("20.00"),
    )
    res = risk.validate(intent_a, ctx)
    assert res.approved is True, f"Expected approval post-blackout, got {res.reasons}"
    assert res.macro_blackout_event is None


@pytest.mark.asyncio
async def test_single_position_mutual_exclusion_and_price_invalidation(tmp_path: Path) -> None:
    policy = _load_weekly_policy()
    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    submit_ts = _utc_ms(2026, 12, 7, 15, 30)

    # 1. Mutual exclusion: B1 in ENTERING blocks B2 under max_open_positions=1
    store1 = IntentStore(tmp_path / "mutex.sqlite")
    try:
        runner1 = ExecutionRunner(
            policy=policy,
            store=store1,
            backend=DryRunBackend(fill_entries_immediately=False),
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        b1 = TradeIntent.from_yaml(WEEKLY_DIR / "intent_b1_dip_long_3545.yaml")
        b2 = TradeIntent.from_yaml(WEEKLY_DIR / "intent_b2_deep_dip_long_3050.yaml")
        rec_b1 = await runner1.submit_intent(b1, precision=prec, reference_price=b1.entry_price, ts_ms=submit_ts)
        assert rec_b1.status == IntentStatus.ENTERING

        rec_b2 = await runner1.submit_intent(b2, precision=prec, reference_price=b2.entry_price, ts_ms=submit_ts + 1000)
        assert rec_b2.status == IntentStatus.REJECTED
        assert "最大同时持仓数" in (rec_b2.reject_reason or "")
    finally:
        store1.close()

    # 2. Price invalidation: Scenario A (<= 38.00) and Scenario C (>= 42.76)
    store2 = IntentStore(tmp_path / "inv_a.sqlite")
    try:
        backend2 = DryRunBackend(fill_entries_immediately=False)
        runner2 = ExecutionRunner(
            policy=policy,
            store=store2,
            backend=backend2,
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        intent_a = TradeIntent.from_yaml(WEEKLY_DIR / "intent_a_post_event_long.yaml")
        post_fomc_ts = _utc_ms(2026, 12, 9, 21, 5)
        rec_a = await runner2.submit_intent(intent_a, precision=prec, reference_price=intent_a.entry_price, ts_ms=post_fomc_ts)
        assert rec_a.status == IntentStatus.ENTERING

        summaries_a = await runner2.run_loop(
            poll_interval_sec=0.01,
            max_iterations=1,
            now_ms_fn=lambda: post_fomc_ts + 60_000,
            price_fn=lambda _sym: Decimal("38.00"),
            macro_regime="risk_off_broad",
        )
        assert len(summaries_a[0].auto_exited_intents) == 1
        assert "price_below_invalidation" in summaries_a[0].auto_exited_intents[0]["reason"]
    finally:
        store2.close()

    store3 = IntentStore(tmp_path / "inv_c.sqlite")
    try:
        backend3 = DryRunBackend(fill_entries_immediately=False)
        runner3 = ExecutionRunner(
            policy=policy,
            store=store3,
            backend=backend3,
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        intent_c = TradeIntent.from_yaml(WEEKLY_DIR / "intent_c_breakdown_short.yaml")
        rec_c = await runner3.submit_intent(intent_c, precision=prec, reference_price=intent_c.entry_price, ts_ms=submit_ts)
        assert rec_c.status == IntentStatus.ENTERING

        summaries_c = await runner3.run_loop(
            poll_interval_sec=0.01,
            max_iterations=1,
            now_ms_fn=lambda: submit_ts + 60_000,
            price_fn=lambda _sym: Decimal("42.76"),
            macro_regime="risk_off_broad",
        )
        assert len(summaries_c[0].auto_exited_intents) == 1
        assert "price_above_invalidation" in summaries_c[0].auto_exited_intents[0]["reason"]
    finally:
        store3.close()


def test_weekly_cli_end_to_end_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    policy_path = str(WEEKLY_DIR / "policy_live.yaml")
    state_db = str(tmp_path / "cli_w50.sqlite")
    non_blackout_ts = str(_utc_ms(2026, 12, 7, 15, 30))

    for fname in INTENT_FILES:
        intent_path = str(WEEKLY_DIR / fname)
        assert exbot_cli_main(["check", "--intent", intent_path, "--policy", policy_path, "--ts-ms", non_blackout_ts, "--json"]) == EXIT_OK
        assert exbot_cli_main(["plan", "--intent", intent_path, "--policy", policy_path, "--ts-ms", non_blackout_ts, "--json"]) == EXIT_OK
    capsys.readouterr()

    # Live flag must be rejected by triple gate
    rc_live = exbot_cli_main([
        "run",
        "--intent", str(WEEKLY_DIR / "intent_b1_dip_long_3545.yaml"),
        "--policy", policy_path,
        "--state-db", state_db,
        "--live",
        "--confirm-live",
        "--json",
    ])
    assert rc_live == EXIT_VALIDATION
    capsys.readouterr()

    # Dry-run run + watch lifecycle
    assert exbot_cli_main([
        "run",
        "--intent", str(WEEKLY_DIR / "intent_b1_dip_long_3545.yaml"),
        "--policy", policy_path,
        "--state-db", state_db,
        "--ts-ms", non_blackout_ts,
        "--json",
    ]) == EXIT_OK
    assert exbot_cli_main([
        "watch",
        "--state-db", state_db,
        "--policy", policy_path,
        "--max-iterations", "1",
        "--atr", "2.23",
        "--macro-regime", "risk_off_broad",
        "--ts-ms", str(_utc_ms(2026, 12, 7, 15, 35)),
        "--json",
    ]) == EXIT_OK


@pytest.mark.asyncio
async def test_scenario_a_cpi_window_blocking_and_post_cpi_submission(tmp_path: Path) -> None:
    policy = _load_weekly_policy()
    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    intent_a = TradeIntent.from_yaml(WEEKLY_DIR / "intent_a_post_event_long.yaml")
    store = IntentStore(tmp_path / "cpi_a.sqlite")
    try:
        runner = ExecutionRunner(
            policy=policy,
            store=store,
            backend=DryRunBackend(fill_entries_immediately=False),
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        # During CPI blackout (2026-12-10 13:30 UTC), submit_intent must reject
        cpi_rec = await runner.submit_intent(
            intent_a,
            precision=prec,
            reference_price=intent_a.entry_price,
            ts_ms=_utc_ms(2026, 12, 10, 13, 30),
        )
        assert cpi_rec.status == IntentStatus.REJECTED
        assert "CPI" in (cpi_rec.reject_reason or "")

        # After CPI blackout (2026-12-10 15:30:01 UTC), submit_intent must succeed
        post_rec = await runner.submit_intent(
            intent_a,
            precision=prec,
            reference_price=intent_a.entry_price,
            ts_ms=_utc_ms(2026, 12, 10, 15, 30) + 1000,
        )
        assert post_rec.status == IntentStatus.ENTERING
    finally:
        store.close()


@pytest.mark.asyncio
async def test_partial_fill_tp_and_binance_reduce_only_min_notional_exempt(tmp_path: Path) -> None:
    pytest.importorskip("ccxt")
    # 1. Partial fill in ExecutionRunner: entry fills 0.08 (< $5.0 TP notional at $48.80 = $3.904)
    policy = _load_weekly_policy()
    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    intent_a = TradeIntent.from_yaml(WEEKLY_DIR / "intent_a_post_event_long.yaml")
    store = IntentStore(tmp_path / "partial_tp.sqlite")
    try:
        backend = DryRunBackend(fill_entries_immediately=False)
        runner = ExecutionRunner(
            policy=policy,
            store=store,
            backend=backend,
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        post_cpi = _utc_ms(2026, 12, 10, 15, 35)
        rec = await runner.submit_intent(intent_a, precision=prec, reference_price=intent_a.entry_price, ts_ms=post_cpi)
        assert rec.status == IntentStatus.ENTERING
        assert rec.entry_order_id is not None

        # Simulate partial fill (0.08 out of 0.35)
        entry_ord = backend.orders[rec.entry_order_id]
        backend.orders[rec.entry_order_id] = OrderResult(
            id=entry_ord.id,
            client_id=entry_ord.client_id,
            status=OrderStatus.OPEN,
            side=entry_ord.side,
            price=entry_ord.price,
            amount=entry_ord.amount,
            filled=Decimal("0.08"),
            remaining=entry_ord.amount - Decimal("0.08"),
            avg_price=Decimal("42.40"),
            timestamp=post_cpi + 1000,
        )

        summary = await runner.reconcile_all(default_precision=prec, ts_ms=post_cpi + 2000)
        assert summary.checked_intents == 1
        updated = store.get_intent(intent_a.intent_id)
        assert updated is not None
        assert updated.status == IntentStatus.ACTIVE
        assert updated.stop_order_id is not None
        assert len(updated.tp_order_ids) == 1
        tp_ord = backend.orders[updated.tp_order_ids[0]]
        assert tp_ord.amount == Decimal("0.08")
        assert tp_ord.price == Decimal("48.80")
    finally:
        store.close()

    # 2. BinanceAdapter._place: reduce_only=True exempts min_notional ($3.90 < $5.00),
    # while reduce_only=False still rejects below min_notional.
    cfg = ExchangeConfig(name="binance")
    adapter = BinanceAdapter(cfg, Secrets(api_key="k", secret="s"), sandbox=False)
    adapter._symbol = "SOXL/USDT:USDT"
    adapter._is_contract = True
    adapter._margin_mode = MarginMode.CROSS
    await adapter.close()
    adapter._markets_loaded = True
    adapter._ex = MagicMock()
    adapter._ex.fapiPrivateV2GetPositionRisk = None
    adapter._ex.fapiPrivateGetPositionRisk = None
    adapter._ex.dapiPrivateGetPositionRisk = None
    adapter._ex.close = AsyncMock()
    adapter._ex.precisionMode = 4
    adapter._ex.market = MagicMock(
        return_value={
            "symbol": "SOXL/USDT:USDT",
            "contract": True,
            "swap": True,
            "precision": {"amount": "0.01", "price": "0.01"},
            "limits": {"cost": {"min": "5.0"}, "amount": {"min": "0.01"}},
            "contractSize": "1",
        }
    )
    adapter._ex.create_order = AsyncMock(
        return_value={
            "id": "bn-ro-1",
            "status": "open",
            "side": "sell",
            "price": 48.80,
            "amount": 0.08,
            "filled": 0.0,
            "remaining": 0.08,
            "timestamp": 1796900000000,
        }
    )
    try:
        with pytest.raises(GridOrderRejected, match="最小名义金额"):
            await adapter.create_order(
                OrderRequest(
                    symbol="SOXL/USDT:USDT",
                    side=Side.BUY,
                    qty=Decimal("0.08"),
                    price=Decimal("42.40"),
                    reduce_only=False,
                    client_id="testwk50minnotional",
                )
            )

        ro_res = await adapter.create_order(
            OrderRequest(
                symbol="SOXL/USDT:USDT",
                side=Side.SELL,
                qty=Decimal("0.08"),
                price=Decimal("48.80"),
                reduce_only=True,
                client_id="testwk50reduceonly",
            )
        )
        assert ro_res.id == "bn-ro-1"
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_run_loop_wires_trailing_stop_and_submit_calls_prepare_margin(tmp_path: Path) -> None:
    policy = _load_weekly_policy()
    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    submit_ts = _utc_ms(2026, 12, 7, 15, 30)

    # 1. run_loop invokes update_trailing_stop when atr_fn and price_fn are available
    store = IntentStore(tmp_path / "trail_loop.sqlite")
    try:
        backend = DryRunBackend(fill_entries_immediately=True)
        backend.set_price("SOXL/USDT:USDT", Decimal("35.65"))
        runner = ExecutionRunner(
            policy=policy,
            store=store,
            backend=backend,
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        b1 = TradeIntent.from_yaml(WEEKLY_DIR / "intent_b1_dip_long_3545.yaml")
        rec = await runner.submit_intent(b1, precision=prec, reference_price=b1.entry_price, ts_ms=submit_ts)
        assert rec.status == IntentStatus.ACTIVE
        old_sl_id = rec.stop_order_id

        await runner.run_loop(
            poll_interval_sec=0.01,
            max_iterations=1,
            now_ms_fn=lambda: submit_ts + 60_000,
            price_fn=lambda _sym: Decimal("40.00"),
            atr_fn=lambda _sym: Decimal("2.23"),
        )
        trailed_rec = store.get_intent(b1.intent_id)
        assert trailed_rec is not None
        assert trailed_rec.stop_order_id != old_sl_id
        events = [ev["event_type"] for ev in store.list_events(b1.intent_id)]
        assert "stop_trailed" in events
    finally:
        store.close()

    # 2. _submit_intent_impl calls prepare_margin(symbol, market_type, leverage) when live_ok
    store2 = IntentStore(tmp_path / "prep_margin.sqlite")
    mock_adapter = MagicMock()
    mock_adapter.load_markets = AsyncMock()
    mock_adapter.prepare_margin = AsyncMock()
    mock_adapter.fetch_balance = AsyncMock(return_value={})
    mock_adapter.create_order = AsyncMock(
        return_value=OrderResult(
            id="live-ent-1",
            client_id="cid-ent",
            status=OrderStatus.OPEN,
            side=Side.BUY,
            price=Decimal("35.65"),
            amount=Decimal("0.38"),
            filled=Decimal("0"),
            remaining=Decimal("0.38"),
        )
    )
    try:
        live_policy = AccountRiskPolicy(
            max_single_risk_quote=policy.max_single_risk_quote,
            max_daily_loss_quote=policy.max_daily_loss_quote,
            max_open_positions=policy.max_open_positions,
            max_leverage=policy.max_leverage,
            allow_live=True,
            kill_switch=False,
        )
        from exexec.models import Balance
        mock_adapter.fetch_balance = AsyncMock(return_value={"USDT": Balance(currency="USDT", free=Decimal("500"), used=Decimal("0"), total=Decimal("500"))})
        live_runner = ExecutionRunner(
            policy=live_policy,
            store=store2,
            backend=AdapterBackend(mock_adapter),
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=True, shadow_mode=False),
        )
        b1_live = replace(TradeIntent.from_yaml(WEEKLY_DIR / "intent_b1_dip_long_3545.yaml"), dry_run=False)
        await live_runner.submit_intent(b1_live, precision=prec, reference_price=b1_live.entry_price, ts_ms=submit_ts)
        mock_adapter.prepare_margin.assert_awaited_once_with("SOXL/USDT:USDT", MarginMode.CROSS, 2)
    finally:
        store2.close()


@pytest.mark.asyncio
async def test_run_loop_trailing_stop_error_aggregation_and_adapter_partial_fill_tp(tmp_path: Path) -> None:
    pytest.importorskip("ccxt")
    policy = _load_weekly_policy()
    prec = default_precision_for_symbol("SOXL/USDT:USDT")
    submit_ts = _utc_ms(2026, 12, 7, 15, 30)

    # 1. Failing atr_fn / price_fn in run_loop aggregates errors into summary.errors across iterations
    store1 = IntentStore(tmp_path / "trail_err.sqlite")
    try:
        backend1 = DryRunBackend(fill_entries_immediately=True)
        backend1.set_price("SOXL/USDT:USDT", Decimal("35.65"))
        runner1 = ExecutionRunner(
            policy=policy,
            store=store1,
            backend=backend1,
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=False),
        )
        b1 = TradeIntent.from_yaml(WEEKLY_DIR / "intent_b1_dip_long_3545.yaml")
        rec = await runner1.submit_intent(b1, precision=prec, reference_price=b1.entry_price, ts_ms=submit_ts)
        assert rec.status == IntentStatus.ACTIVE

        def _boom_atr(_sym: str) -> Decimal:
            raise RuntimeError("atr feed unavailable")

        def _boom_px(_sym: str) -> Decimal:
            raise RuntimeError("price feed unavailable")

        summaries = await runner1.run_loop(
            poll_interval_sec=0.01,
            max_iterations=2,
            now_ms_fn=lambda: submit_ts + 60_000,
            price_fn=_boom_px,
            atr_fn=_boom_atr,
        )
        assert len(summaries) == 2
        for summary in summaries:
            stages = {err["stage"] for err in summary.errors}
            assert "trailing_price_fetch" in stages
            assert "trailing_atr_fetch" in stages
    finally:
        store1.close()

    # 2. End-to-end Runner -> AdapterBackend -> BinanceAdapter partial-fill TP (< $5.0 notional)
    cfg = ExchangeConfig(name="binance")
    adapter = BinanceAdapter(cfg, Secrets(api_key="k", secret="s"), sandbox=False)
    adapter._symbol = "SOXL/USDT:USDT"
    adapter._is_contract = True
    adapter._margin_mode = MarginMode.CROSS
    await adapter.close()
    adapter._markets_loaded = True
    adapter._ex = MagicMock()
    adapter._ex.fapiPrivateV2GetPositionRisk = None
    adapter._ex.fapiPrivateGetPositionRisk = None
    adapter._ex.dapiPrivateGetPositionRisk = None
    adapter._ex.close = AsyncMock()
    adapter._ex.precisionMode = 4
    adapter._ex.market = MagicMock(
        return_value={
            "symbol": "SOXL/USDT:USDT",
            "contract": True,
            "swap": True,
            "precision": {"amount": "0.01", "price": "0.01"},
            "limits": {"cost": {"min": "5.0"}, "amount": {"min": "0.01"}},
            "contractSize": "1",
        }
    )
    adapter._ex.fetch_balance = AsyncMock(return_value={"USDT": {"free": 20.0, "used": 0.0, "total": 20.0}})
    adapter._ex.set_margin_mode = AsyncMock()
    adapter._ex.set_leverage = AsyncMock()
    adapter._ex.fetch_position_mode = AsyncMock(return_value={"hedged": False})
    adapter._ex.set_position_mode = AsyncMock()
    adapter._ex.fetch_positions = AsyncMock(return_value=[])
    adapter._ex.fetch_open_orders = AsyncMock(return_value=[])

    entry_payload = {
        "id": "bn-ent-1",
        "clientOrderId": "ent-cid-1",
        "status": "open",
        "side": "buy",
        "price": 42.40,
        "amount": 0.35,
        "filled": 0.0,
        "remaining": 0.35,
        "timestamp": 1796900000000,
    }
    partial_entry_payload = {
        **entry_payload,
        "filled": 0.08,
        "remaining": 0.27,
        "average": 42.40,
    }
    sl_payload = {
        "id": "bn-sl-1",
        "clientOrderId": "sl-cid-1",
        "status": "open",
        "side": "sell",
        "price": 39.55,
        "stopPrice": 39.55,
        "amount": 0.08,
        "filled": 0.0,
        "remaining": 0.08,
        "timestamp": 1796900001000,
    }
    tp_payload = {
        "id": "bn-tp-1",
        "clientOrderId": "tp-cid-1",
        "status": "open",
        "side": "sell",
        "price": 48.80,
        "amount": 0.08,
        "filled": 0.0,
        "remaining": 0.08,
        "timestamp": 1796900002000,
    }

    create_calls = [entry_payload, sl_payload, tp_payload]
    adapter._ex.create_order = AsyncMock(side_effect=lambda *args, **kwargs: create_calls.pop(0))
    adapter._ex.fetch_order = AsyncMock(return_value=partial_entry_payload)

    store2 = IntentStore(tmp_path / "adapter_partial.sqlite")
    try:
        live_policy = AccountRiskPolicy(
            max_single_risk_quote=policy.max_single_risk_quote,
            max_daily_loss_quote=policy.max_daily_loss_quote,
            max_open_positions=policy.max_open_positions,
            max_leverage=policy.max_leverage,
            allow_live=True,
            kill_switch=False,
        )
        runner2 = ExecutionRunner(
            policy=live_policy,
            store=store2,
            backend=AdapterBackend(adapter),
            execution_guard=ExecutionGuard(),
            config=RunnerConfig(confirm_live=True, shadow_mode=False),
        )
        intent_a = replace(TradeIntent.from_yaml(WEEKLY_DIR / "intent_a_post_event_long.yaml"), dry_run=False)
        post_cpi = _utc_ms(2026, 12, 10, 15, 35)
        rec = await runner2.submit_intent(intent_a, precision=prec, reference_price=intent_a.entry_price, ts_ms=post_cpi)
        assert rec.status == IntentStatus.ENTERING

        summary = await runner2.reconcile_all(default_precision=prec, ts_ms=post_cpi + 2000)
        assert summary.errors == ()
        updated = store2.get_intent(intent_a.intent_id)
        assert updated is not None
        assert updated.status == IntentStatus.ACTIVE
        assert updated.stop_order_id == "bn-sl-1"
        assert updated.tp_order_ids == ["bn-tp-1"]
    finally:
        store2.close()
        await adapter.close()
