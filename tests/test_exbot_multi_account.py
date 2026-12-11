# -*- coding: utf-8 -*-
"""Wave 2 核心架构回归与集成测试（P2-02 / P2-04 / P2-05 / P2-06）。"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from exbot import (
    ALLOWED_TRANSITIONS,
    AccountBackendRouter,
    AccountContext,
    AccountRiskPolicy,
    ApiErrorBreaker,
    DryRunBackend,
    ExecutionMode,
    ExecutionRunner,
    IntentRecord,
    IntentStatus,
    IntentStore,
    InvalidTransitionError,
    MultiAccountSupervisor,
    PortfolioRiskGuard,
    PortfolioRiskPolicy,
    PrivateAccountWsBridge,
    PublicMarketWsPool,
    RiskCheckContext,
    RiskGuard,
    RunnerConfig,
    StrategyScanner,
    StrategyScannerConfig,
    TakeProfitTarget,
    TradeDirection,
    TradeIntent,
    assert_transition,
    build_execution_plan,
    calc_realized_pnl,
    clamp_chase_price,
    compute_breakeven_stop_price,
    compute_chase_qty,
    compute_expected_positions,
    compute_trailing_stop_price,
    default_precision_for_symbol,
    detect_position_drifts,
    load_strategies_config,
    maker_chase_target_price,
    taker_chase_target_price,
)
from exbot import planner as planner_mod
from exbot import runner as runner_mod
from exexec.accounts import AccountRegistry, SecretProvider
from exexec.config import ConfigError
from exexec.models import MarginMode, MarketPrecision, OrderResult, OrderStatus, Position, Side, Ticker


def _sample_precision(contract_size: Decimal = Decimal("1")) -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
        contract_size=contract_size,
    )


def _sample_intent(
    intent_id: str = "intent-1",
    *,
    symbol: str = "BTC/USDT:USDT",
    exchange: str = "binance",
    account_id: str = "default",
    strategy_id: Optional[str] = None,
    position_side: Optional[str] = None,
    direction: TradeDirection = TradeDirection.LONG,
    dry_run: bool = True,
) -> TradeIntent:
    if direction == TradeDirection.LONG:
        entry, sl, tp = Decimal("100.00"), Decimal("95.00"), Decimal("110.00")
    else:
        entry, sl, tp = Decimal("100.00"), Decimal("105.00"), Decimal("90.00")
    return TradeIntent(
        intent_id=intent_id,
        exchange=exchange,
        symbol=symbol,
        market_type=MarginMode.ISOLATED,
        direction=direction,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=entry,
        stop_loss=sl,
        take_profits=(TakeProfitTarget(price=tp, ratio=Decimal("1")),),
        risk_budget_quote=Decimal("20"),
        max_notional_quote=Decimal("500"),
        leverage=Decimal("2"),
        dry_run=dry_run,
        account_id=account_id,
        strategy_id=strategy_id,
        position_side=position_side,
    )


# --------------------------------------------------------------------------- #
# P2-02: runner.py 模块拆分与向后兼容验证
# --------------------------------------------------------------------------- #


def test_p2_02_state_machine_transitions() -> None:
    assert IntentStatus.ACTIVE in ALLOWED_TRANSITIONS[IntentStatus.ENTERING]
    assert ALLOWED_TRANSITIONS[IntentStatus.CLOSED] == frozenset()
    assert_transition(IntentStatus.PENDING, IntentStatus.ENTERING)
    assert_transition(IntentStatus.ENTERING, IntentStatus.ACTIVE)
    assert_transition(IntentStatus.ACTIVE, IntentStatus.CLOSING)
    assert_transition(IntentStatus.CLOSING, IntentStatus.CLOSED)
    assert_transition(IntentStatus.ACTIVE, IntentStatus.ACTIVE, allow_self=True)

    with pytest.raises(InvalidTransitionError):
        assert_transition(IntentStatus.CLOSED, IntentStatus.ACTIVE, intent_id="t1")
    with pytest.raises(InvalidTransitionError):
        assert_transition(IntentStatus.REJECTED, IntentStatus.ENTERING)


def test_p2_02_planner_reexports_and_scoped_prefix() -> None:
    assert runner_mod.PlannedOrder is planner_mod.PlannedOrder
    assert runner_mod.ExecutionPlan is planner_mod.ExecutionPlan
    assert runner_mod.build_execution_plan is planner_mod.build_execution_plan
    assert runner_mod.default_precision_for_symbol is default_precision_for_symbol

    prec = _sample_precision()
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("50"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=2,
        max_leverage=Decimal("3"),
    )
    intent = _sample_intent("int-pref", account_id="bn_sub_1")
    res = RiskGuard(policy).validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=prec,
            reference_price=Decimal("100"),
        ),
    )
    assert res.approved
    plan = build_execution_plan(intent, res, prec, client_id_prefix="bnt")
    assert plan.entry_orders[0].client_id is not None
    assert plan.entry_orders[0].client_id.startswith("bnt")
    assert plan.stop_loss_order.client_id is not None
    assert plan.stop_loss_order.client_id.startswith("bnt")


def test_p2_02_reconciler_chaser_trailing_helpers_and_no_soxl_qqq_hardcoding() -> None:
    # Reconciler drift detection
    intent = _sample_intent("r-1", symbol="ETH/USDT:USDT")
    rec = IntentRecord(
        intent_id="r-1",
        status=IntentStatus.ACTIVE,
        intent=intent,
        dry_run=True,
        suggested_qty="2",
        effective_leverage="2",
        filled_qty="2",
    )
    expected = compute_expected_positions([rec])
    assert expected[("ETH/USDT:USDT", "long")] == Decimal("2")
    pos_drift = Position(
        symbol="ETH/USDT:USDT",
        side="long",
        contracts=Decimal("3"),
        entry_price=Decimal("100"),
    )
    drifts = detect_position_drifts([pos_drift], expected)
    assert len(drifts) == 1
    assert drifts[0]["reason"] == "position_qty_drift"
    assert calc_realized_pnl(TradeDirection.LONG, Decimal("100"), Decimal("110"), Decimal("2"), Decimal("0.01")) == Decimal("0.20")

    # Chaser helpers with contract_size=0.01
    ticker = Ticker(symbol="ETH/USDT:USDT", bid=Decimal("100.10"), ask=Decimal("100.30"), last=Decimal("100.20"))
    maker_px = maker_chase_target_price(TradeDirection.LONG, ticker, Decimal("0.01"))
    taker_px = taker_chase_target_price(TradeDirection.LONG, ticker, Decimal("0.01"))
    assert maker_px == Decimal("100.11")
    assert taker_px == Decimal("100.30")
    clamped = clamp_chase_price(intent, Decimal("100.30"), Decimal("100.00"), Decimal("0.01"), max_slippage_pct=Decimal("0.005"))
    assert clamped == Decimal("100.30")
    qty = compute_chase_qty(intent, Decimal("100.00"), _sample_precision(contract_size=Decimal("0.01")))
    assert qty == Decimal("400.00")

    # Trailing & breakeven helpers
    new_sl = compute_trailing_stop_price(
        TradeDirection.LONG,
        reference_price=Decimal("108.00"),
        atr=Decimal("2.00"),
        current_stop=Decimal("95.00"),
        trailing_atr_mult=Decimal("2.0"),
        price_tick=Decimal("0.01"),
        avg_entry_price=Decimal("100.00"),
        trailing_activation_atr_mult=Decimal("1.5"),
    )
    assert new_sl == Decimal("104.00")
    be_sl = compute_breakeven_stop_price(
        TradeDirection.LONG,
        avg_entry_price=Decimal("100.00"),
        current_stop=Decimal("95.00"),
        fee_buffer=Decimal("0.0012"),
        price_tick=Decimal("0.01"),
    )
    assert be_sl == Decimal("100.12")

    # No SOXL/QQQ hardcoded notification strings in runner.py
    runner_src = Path("src/exbot/runner.py").read_text(encoding="utf-8")
    assert "SOXL/QQQ" not in runner_src
    assert "SOXL + QQQ" not in runner_src


# --------------------------------------------------------------------------- #
# P2-04: TradeIntent / IntentStore / RiskGuard / PortfolioRiskGuard / Router
# --------------------------------------------------------------------------- #


def test_p2_04_intent_multi_account_serialization_and_compat() -> None:
    intent = _sample_intent(
        "ma-1",
        account_id="bn_sub_trend",
        strategy_id="strat_trend_soxl",
        position_side="long",
    )
    d = intent.to_dict()
    assert d["account_id"] == "bn_sub_trend"
    assert d["strategy_id"] == "strat_trend_soxl"
    assert d["position_side"] == "long"

    restored = TradeIntent.from_dict(d)
    assert restored == intent

    # Backward compatibility: legacy dict without new fields
    legacy = dict(d)
    legacy.pop("account_id")
    legacy.pop("strategy_id")
    legacy.pop("position_side")
    legacy_intent = TradeIntent.from_dict(legacy)
    assert legacy_intent.account_id == "default"
    assert legacy_intent.strategy_id is None
    assert legacy_intent.position_side is None


def test_p2_04_store_account_isolation_migration_wal_and_archive(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_state.db"
    # Create legacy audit_events table without account_id/strategy_id
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE audit_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_ms INTEGER NOT NULL,
            intent_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO audit_events (ts_ms, intent_id, event_type, payload_json) VALUES (?, ?, ?, ?)",
        (1000, "old-1", "submitted", "{}"),
    )
    conn.commit()
    conn.close()

    store = IntentStore(db_file)
    try:
        int_a = _sample_intent("acc-a-1", account_id="acc_a", strategy_id="s_a")
        int_b = _sample_intent("acc-b-1", account_id="acc_b", strategy_id="s_b")
        rec_a = IntentRecord(
            intent_id="acc-a-1",
            status=IntentStatus.ACTIVE,
            intent=int_a,
            dry_run=True,
            suggested_qty="1",
            effective_leverage="2",
            realized_pnl="-10",
            created_ts_ms=2000,
            updated_ts_ms=2000,
        )
        rec_b = IntentRecord(
            intent_id="acc-b-1",
            status=IntentStatus.CLOSED,
            intent=int_b,
            dry_run=True,
            suggested_qty="1",
            effective_leverage="2",
            realized_pnl="25",
            created_ts_ms=3000,
            updated_ts_ms=3000,
        )
        store.upsert_intent_with_event(rec_a, "activated", {"ok": True}, ts_ms=2000)
        store.upsert_intent_with_event(rec_b, "closed", {"ok": True}, ts_ms=3000)

        assert store.active_count(account_id="acc_a") == 1
        assert store.active_count(account_id="acc_b") == 0
        assert len(store.list_non_terminal_intents(account_id="acc_a")) == 1
        assert len(store.list_non_terminal_intents(account_id="acc_b")) == 0
        assert store.total_realized_pnl(account_id="acc_a") == Decimal("-10")
        assert store.total_realized_pnl(account_id="acc_b") == Decimal("25")

        events_a = store.list_events(account_id="acc_a")
        assert len(events_a) == 1
        assert events_a[0]["strategy_id"] == "s_a"

        # WAL checkpoint
        ckpt = store.wal_checkpoint("TRUNCATE")
        assert len(ckpt) == 3

        # Archive old audit events (< 2500 should archive ts_ms=1000 and ts_ms=2000)
        archive_file = tmp_path / "archive.jsonl"
        archived = store.archive_old_audit_events(2500, archive_path=archive_file)
        assert archived == 2
        lines = [json.loads(line) for line in archive_file.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 2
        remaining = store.list_events()
        assert len(remaining) == 1
        assert remaining[0]["intent_id"] == "acc-b-1"
    finally:
        store.close()


def test_p2_04_risk_symbol_mutex_and_portfolio_risk_guard() -> None:
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("50"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
    )
    guard = RiskGuard(policy)
    prec = _sample_precision()
    intent = _sample_intent("m-1", symbol="BTC/USDT:USDT", account_id="acc_a")

    # Non-hedge mode: reject same symbol on same account
    res_block = guard.validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=1,
            market_precision=prec,
            reference_price=Decimal("100"),
            active_symbols_for_account=frozenset({"BTC/USDT:USDT"}),
            hedge_mode=False,
        ),
    )
    assert not res_block.approved
    assert any("互斥" in r for r in res_block.reasons)

    # Hedge mode without position_side: still reject
    res_hedge_missing = guard.validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=1,
            market_precision=prec,
            reference_price=Decimal("100"),
            active_symbols_for_account=frozenset({"BTC/USDT:USDT"}),
            hedge_mode=True,
        ),
    )
    assert not res_hedge_missing.approved

    # Hedge mode with explicit position_side: approved
    intent_hedge = _sample_intent(
        "m-2",
        symbol="BTC/USDT:USDT",
        account_id="acc_a",
        position_side="short",
        direction=TradeDirection.SHORT,
    )
    res_hedge_ok = guard.validate(
        intent_hedge,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=1,
            market_precision=prec,
            reference_price=Decimal("100"),
            active_symbols_for_account=frozenset({"BTC/USDT:USDT"}),
            hedge_mode=True,
        ),
    )
    assert res_hedge_ok.approved

    # PortfolioRiskGuard
    p_guard = PortfolioRiskGuard(
        PortfolioRiskPolicy(
            max_total_open_positions=2,
            max_total_daily_loss_quote=Decimal("100"),
            global_kill_switch_enabled=True,
        )
    )
    ok = p_guard.validate(total_open_positions=1, total_daily_realized_pnl=Decimal("-20"))
    assert ok.approved
    assert not p_guard.kill_switch_active

    breach = p_guard.validate(total_open_positions=2, total_daily_realized_pnl=Decimal("-120"))
    assert not breach.approved
    assert breach.kill_switch_triggered
    assert p_guard.kill_switch_active

    # Once kill-switch tripped, even 0 positions / 0 pnl is blocked until reset
    still_blocked = p_guard.validate(total_open_positions=0, total_daily_realized_pnl=Decimal("0"))
    assert not still_blocked.approved
    p_guard.reset_kill_switch()
    assert p_guard.validate(total_open_positions=0, total_daily_realized_pnl=Decimal("0")).approved


@pytest.mark.asyncio
async def test_p2_04_account_backend_router_isolation_and_env_guard() -> None:
    registry = AccountRegistry.from_dict(
        {
            "accounts": {
                "bn_sbx": {
                    "exchange": "binance",
                    "environment": "sandbox",
                    "api_key_env": "BN_SBX_KEY",
                    "secret_env": "BN_SBX_SEC",
                    "client_id_prefix": "bns",
                },
                "okx_live": {
                    "exchange": "okx",
                    "environment": "live",
                    "api_key_env": "OKX_LIVE_KEY",
                    "secret_env": "OKX_LIVE_SEC",
                    "password_env": "OKX_LIVE_PWD",
                    "client_id_prefix": "oxl",
                },
            }
        }
    )
    secret_provider = SecretProvider(
        environ={
            "BN_SBX_KEY": "k1",
            "BN_SBX_SEC": "s1",
            "OKX_LIVE_KEY": "k2",
            "OKX_LIVE_SEC": "s2",
            "OKX_LIVE_PWD": "p2",
        }
    )

    created_adapters: List[Any] = []

    class _DummyAdapter:
        def __init__(self, profile: Any, secrets: Any, sandbox: bool) -> None:
            self.profile = profile
            self.secrets = secrets
            self.sandbox = sandbox
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    def _factory(profile: Any, secrets: Any, sandbox: bool) -> Any:
        a = _DummyAdapter(profile, secrets, sandbox)
        created_adapters.append(a)
        return a

    router = AccountBackendRouter(registry, secret_provider=secret_provider, adapter_factory=_factory)
    b1 = router.get_backend("bn_sbx", expect_sandbox=True)
    b1_again = router.get_backend("bn_sbx", expect_sandbox=True)
    assert b1 is b1_again

    # Environment mismatch must raise ConfigError
    with pytest.raises(ConfigError):
        router.get_backend("bn_sbx", expect_sandbox=False)
    with pytest.raises(ConfigError):
        router.get_backend("okx_live", expect_sandbox=True)

    b2 = router.get_backend("okx_live", expect_sandbox=False)
    assert b2 is not b1
    assert router.get_public_market_client("binance") is b1
    await router.close_all()
    assert all(a.closed for a in created_adapters)


@pytest.mark.asyncio
async def test_p2_04_supervisor_per_account_pause_resume_panic_and_concurrent_run() -> None:
    store = IntentStore(":memory:")
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("50"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
    )
    backend_a = DryRunBackend(fill_entries_immediately=True)
    backend_b = DryRunBackend(fill_entries_immediately=True)
    backend_a.set_price("BTC/USDT:USDT", Decimal("100.00"))
    backend_b.set_price("ETH/USDT:USDT", Decimal("100.00"))

    runner_a = ExecutionRunner(policy=policy, store=store, backend=backend_a, account_id="acc_a", client_id_prefix="aaa")
    runner_b = ExecutionRunner(policy=policy, store=store, backend=backend_b, account_id="acc_b", client_id_prefix="bbb")

    prec = _sample_precision()
    rec_a = await runner_a.submit_intent(
        _sample_intent("ia-1", symbol="BTC/USDT:USDT", account_id="acc_a"),
        precision=prec,
        reference_price=Decimal("100"),
        ts_ms=1_000_000,
    )
    rec_b = await runner_b.submit_intent(
        _sample_intent("ib-1", symbol="ETH/USDT:USDT", account_id="acc_b"),
        precision=prec,
        reference_price=Decimal("100"),
        ts_ms=1_000_000,
    )
    assert rec_a.status == IntentStatus.ACTIVE
    assert rec_b.status == IntentStatus.ACTIVE

    ctx_a = AccountContext(
        account_id="acc_a",
        exchange="binance",
        environment="sandbox",
        runner=runner_a,
        symbols=["BTC/USDT:USDT"],
    )
    ctx_b = AccountContext(
        account_id="acc_b",
        exchange="okx",
        environment="sandbox",
        runner=runner_b,
        symbols=["ETH/USDT:USDT"],
    )
    p_guard = PortfolioRiskGuard(PortfolioRiskPolicy(max_total_open_positions=6))
    sup = MultiAccountSupervisor(
        contexts={"acc_a": ctx_a, "acc_b": ctx_b},
        store=store,
        portfolio_risk_guard=p_guard,
    )

    assert sup.list_account_ids() == ["acc_a", "acc_b"]
    assert sup.get_context("acc_a") is ctx_a

    # Environment mismatch when registering scanner must raise ValueError
    bad_scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_id="bad_s",
            account_id="acc_a",
            environment="live",
            symbol="BTC/USDT:USDT",
        )
    )
    with pytest.raises(ValueError, match="环境"):
        sup.register_scanner(bad_scanner)

    # Pause only acc_a -> acc_b stays running
    sup.pause_account("acc_a", reason="test")
    snap = sup.get_status_snapshot(now_ms=1_001_000)
    assert snap["accounts"]["acc_a"]["paused"] is True
    assert snap["accounts"]["acc_b"]["paused"] is False

    sup.resume_account("acc_a", reason="test")
    assert sup.get_status_snapshot(now_ms=1_002_000)["accounts"]["acc_a"]["paused"] is False

    # Panic only acc_a -> closes acc_a intent, leaves acc_b ACTIVE and unpaused
    panic_res = await sup.panic_account("acc_a", reason="emergency", now_ms=1_003_000)
    assert "ia-1" in panic_res["results"]["acc_a"]["handled_intents"]
    assert store.get_intent("ia-1").status == IntentStatus.CLOSED  # type: ignore[union-attr]
    assert store.get_intent("ib-1").status == IntentStatus.ACTIVE  # type: ignore[union-attr]
    assert ctx_a.paused is True
    assert ctx_b.paused is False

    # Concurrent run across both accounts
    summaries = await sup.run(poll_interval_sec=0.01, max_iterations=2)
    assert len(summaries["acc_a"]) == 2
    assert len(summaries["acc_b"]) == 2
    store.close()


# --------------------------------------------------------------------------- #
# P2-05: Multi-strategy scanner IDs, cooldown isolation & example YAML schemas
# --------------------------------------------------------------------------- #


def test_p2_05_scanner_intent_id_cooldown_and_example_configs() -> None:
    sc1 = StrategyScanner(
        StrategyScannerConfig(
            strategy_id="strat_trend_soxl",
            account_id="bn_sub_trend",
            environment="sandbox",
            strategy_name="Dual_Mode_Regime_Router",
            symbol="SOXL/USDT:USDT",
        )
    )
    sc2 = StrategyScanner(
        StrategyScannerConfig(
            strategy_id="strat_mr_btc",
            account_id="okx_sub_mr",
            environment="sandbox",
            strategy_name="Regime_Breakout_OI_Trend",
            symbol="BTC/USDT:USDT",
        )
    )
    id1 = sc1._make_intent_id(1700000000000)
    id2 = sc2._make_intent_id(1700000000000)
    assert id1 != id2
    assert "bn_sub_trend" in id1
    assert "strat_trend_soxl" in id1
    assert "soxlusdtusdt" in id1
    assert "okx_sub_mr" in id2
    assert "strat_mr_btc" in id2

    # Cooldown isolation by (account_id, strategy_id, symbol)
    store = IntentStore(":memory:")
    rec_other = IntentRecord(
        intent_id="closed-other",
        status=IntentStatus.CLOSED,
        intent=_sample_intent(
            "closed-other",
            symbol="SOXL/USDT:USDT",
            account_id="other_acc",
            strategy_id="other_strat",
        ),
        dry_run=True,
        suggested_qty="1",
        effective_leverage="1",
        created_ts_ms=1000,
        updated_ts_ms=999_000,
    )
    rec_same = IntentRecord(
        intent_id="closed-same",
        status=IntentStatus.CLOSED,
        intent=_sample_intent(
            "closed-same",
            symbol="SOXL/USDT:USDT",
            account_id="bn_sub_trend",
            strategy_id="strat_trend_soxl",
        ),
        dry_run=True,
        suggested_qty="1",
        effective_leverage="1",
        created_ts_ms=1000,
        updated_ts_ms=555_000,
    )
    store.upsert_intent(rec_other)
    store.upsert_intent(rec_same)
    fake_runner = SimpleNamespace(store=store)
    assert sc1._resolve_last_exit_ts(fake_runner) == 555_000
    assert sc2._resolve_last_exit_ts(fake_runner) is None
    store.close()

    # Validate canonical production YAML template strictly follows Blueprint 5.2 schema & allow_live: false
    reg = AccountRegistry.from_yaml("configs/examples/btc_eth_joint_single_account_v45.yaml")
    assert set(reg.list_ids()) == {"btc_eth_joint_prod"}
    for acc_id in reg.list_ids():
        prof = reg.get(acc_id)
        assert prof.policy.get("allow_live") is False

    port_pol, bindings = load_strategies_config("configs/examples/btc_eth_joint_single_account_v45.yaml")
    assert port_pol.max_total_open_positions == 8
    assert port_pol.max_total_daily_loss_quote == Decimal("25000.00")
    assert len(bindings) == 6
    for b in bindings:
        prof = reg.get(b.account_id)
        assert b.environment == prof.environment


# --------------------------------------------------------------------------- #
# P2-06: PublicMarketWsPool & PrivateAccountWsBridge isolation
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p2_06_public_ws_pool_and_private_ws_bridge_isolation() -> None:
    class _FakePublicBackend:
        def __init__(self) -> None:
            self.calls: Dict[str, int] = {}

        def supports_ws(self) -> bool:
            return True

        async def watch_ticker(self, symbol: str) -> Ticker:
            self.calls[symbol] = self.calls.get(symbol, 0) + 1
            if symbol == "BAD/USDT:USDT" and self.calls[symbol] == 1:
                raise RuntimeError("transient disconnect")
            await asyncio.sleep(0.005)
            return Ticker(
                symbol=symbol,
                last=Decimal("50.00") if symbol == "GOOD/USDT:USDT" else Decimal("10.00"),
                bid=Decimal("49.99"),
                ask=Decimal("50.01"),
            )

    pub_backend = _FakePublicBackend()
    pool = PublicMarketWsPool(stale_ms=5_000, reconnect_base_sec=0.01, reconnect_max_sec=0.05)
    pool.register_backend("binance", pub_backend)
    pool.subscribe("binance", "GOOD/USDT:USDT")
    pool.subscribe("binance", "BAD/USDT:USDT")
    assert await pool.start() is True
    await asyncio.sleep(0.08)
    assert pool.latest_price("binance", "GOOD/USDT:USDT") == Decimal("50.00")
    assert pool.latest_price("binance", "BAD/USDT:USDT") == Decimal("10.00")
    assert pool.symbol_healthy("binance", "GOOD/USDT:USDT") is True
    await pool.stop()

    # PrivateAccountWsBridge: isolation + bounded LRU
    class _FakePrivateBackend:
        def __init__(self, prefix: str, fail: bool = False) -> None:
            self.prefix = prefix
            self.fail = fail
            self.seq = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            if self.fail:
                raise RuntimeError("private stream error")
            self.seq += 1
            await asyncio.sleep(0.005)
            return [
                OrderResult(
                    id=f"{self.prefix}-ord-{self.seq}",
                    client_id=f"c-{self.seq}",
                    side=Side.BUY,
                    price=Decimal("100"),
                    amount=Decimal("1"),
                    filled=Decimal("1"),
                    remaining=Decimal("0"),
                    status=OrderStatus.CLOSED,
                    symbol=symbol,
                )
            ]

    priv_a = PrivateAccountWsBridge(
        "acc_a",
        _FakePrivateBackend("A"),
        ["BTC/USDT:USDT"],
        max_orders=2,
        reconnect_base_sec=0.01,
    )
    priv_b = PrivateAccountWsBridge(
        "acc_b",
        _FakePrivateBackend("B", fail=True),
        ["BTC/USDT:USDT"],
        max_orders=2,
        reconnect_base_sec=0.02,
    )
    assert await priv_a.start() is True
    assert await priv_b.start() is True
    await asyncio.sleep(0.06)

    # acc_b error does not affect acc_a
    assert priv_a.healthy() is True
    assert priv_b.healthy() is False
    assert priv_a.status()["cached_orders"] <= 2
    assert priv_a.order_events >= 1
    assert priv_b.cached_order("A-ord-1") is None

    await priv_a.stop()
    await priv_b.stop()


# --------------------------------------------------------------------------- #
# Review Fix E2E: HealthMetricsServer, Telegram polling, Fill.amount, _set_status
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_run_multi_account_daemon_healthz_and_telegram_polling_e2e(tmp_path: Path) -> None:
    """E2E: run_multi_account_daemon 并发启动 HealthMetricsServer(/healthz) 与 Telegram 轮询并优雅退出。"""
    import socket
    from exbot.live import run_multi_account_daemon

    # 分配空闲本地端口
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = int(sock.getsockname()[1])

    registry = AccountRegistry.from_dict(
        {
            "accounts": {
                "sbx_a": {
                    "exchange": "binance",
                    "environment": "sandbox",
                    "api_key_env": "SBX_A_K",
                    "secret_env": "SBX_A_S",
                    "client_id_prefix": "sba",
                },
                "sbx_b": {
                    "exchange": "okx",
                    "environment": "sandbox",
                    "api_key_env": "SBX_B_K",
                    "secret_env": "SBX_B_S",
                    "password_env": "SBX_B_P",
                    "client_id_prefix": "sbb",
                },
            }
        }
    )
    strategies_cfg = {
        "portfolio_risk": {"max_total_open_positions": 4, "max_total_daily_loss_quote": "100"},
        "strategies": [
            {
                "strategy_id": "s_a",
                "account_id": "sbx_a",
                "environment": "sandbox",
                "strategy_name": "Dual_Mode_Regime_Router",
                "symbol": "BTC/USDT:USDT",
                "enabled": False,
            }
        ],
    }

    class _DryRouter(AccountBackendRouter):
        def __init__(self, reg: AccountRegistry) -> None:
            super().__init__(reg)
            self._dry = DryRunBackend()

        def get_backend(self, account_id: str, **kwargs: Any) -> Any:
            return self._dry

        async def close_all(self) -> None:
            return None

    tg_started = asyncio.Event()
    tg_stopped = asyncio.Event()

    class _FakeTgController:
        def __init__(self) -> None:
            self.supervisor: Any = None

        async def run_polling(self, stop_event: asyncio.Event) -> None:
            tg_started.set()
            try:
                await stop_event.wait()
            finally:
                tg_stopped.set()

    fake_tg = _FakeTgController()
    stop_event = asyncio.Event()
    db_file = tmp_path / "daemon_health.sqlite"

    daemon_task = asyncio.create_task(
        run_multi_account_daemon(
            accounts_config=registry,
            strategies_config=strategies_cfg,
            state_db=db_file,
            account_id="sbx_a",
            poll_interval_sec=0.05,
            stop_event=stop_event,
            router_override=_DryRouter(registry),
            telegram_controller=fake_tg,
            health_port=free_port,
            install_signals=False,
        )
    )

    try:
        await asyncio.wait_for(tg_started.wait(), timeout=3.0)
        assert fake_tg.supervisor is not None
        assert fake_tg.supervisor.list_account_ids() == ["sbx_a"]

        # 真实发起 HTTP GET /healthz 请求
        reader, writer = await asyncio.open_connection("127.0.0.1", free_port)
        writer.write(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        await writer.drain()
        raw_resp = await reader.read()
        writer.close()
        await writer.wait_closed()

        header_bytes, _, body_bytes = raw_resp.partition(b"\r\n\r\n")
        assert b"200 OK" in header_bytes
        health_payload = json.loads(body_bytes.decode("utf-8"))
        assert health_payload["status"] == "ok"
        assert health_payload["sqlite_ok"] is True
        assert "sbx_a" in health_payload["accounts"]
    finally:
        stop_event.set()

    summaries = await asyncio.wait_for(daemon_task, timeout=5.0)
    assert list(summaries.keys()) == ["sbx_a"]
    assert len(summaries["sbx_a"]) >= 1
    assert tg_stopped.is_set()

    # 停机后端口必须已关闭
    with pytest.raises(OSError):
        await asyncio.open_connection("127.0.0.1", free_port)


@pytest.mark.asyncio
async def test_runner_set_status_enforces_state_machine_and_fill_amount_recovery() -> None:
    """验证 ExecutionRunner._set_status 接入 assert_transition，且 fetch_my_trades 优先读取 Fill.amount。"""
    from exexec.models import Fill

    store = IntentStore(":memory:")
    try:
        policy = AccountRiskPolicy(
            max_single_risk_quote=Decimal("50"),
            max_daily_loss_quote=Decimal("200"),
            max_open_positions=3,
            max_leverage=Decimal("3"),
        )
        backend = DryRunBackend(fill_entries_immediately=False)
        runner = ExecutionRunner(
            policy=policy,
            store=store,
            backend=backend,
            config=RunnerConfig(order_not_found_terminal_threshold=1),
        )

        rec = IntentRecord(
            intent_id="sm-1",
            status=IntentStatus.ENTERING,
            intent=_sample_intent("sm-1"),
            dry_run=True,
            suggested_qty="1",
            effective_leverage="2",
        )
        runner._set_status(rec, IntentStatus.ACTIVE)
        assert rec.status == IntentStatus.ACTIVE
        # 同态幂等放行
        runner._set_status(rec, IntentStatus.ACTIVE)
        runner._set_status(rec, IntentStatus.CLOSED)
        assert rec.status == IntentStatus.CLOSED
        # 终态禁止回滚
        with pytest.raises(InvalidTransitionError):
            runner._set_status(rec, IntentStatus.ACTIVE)

        # 验证 _recover_order_from_trades_or_none 优先读取 Fill.amount
        async def _fake_fetch_my_trades(_symbol: str) -> List[Fill]:
            return [
                Fill(
                    trade_id="tr-1",
                    order_id="ord-fill-1",
                    symbol="BTC/USDT:USDT",
                    side=Side.BUY,
                    price=Decimal("100.50"),
                    amount=Decimal("2.50"),
                )
            ]

        backend.fetch_my_trades = _fake_fetch_my_trades  # type: ignore[attr-defined]
        recovered = await runner._handle_order_not_found_async(
            "ord-fill-1",
            "BTC/USDT:USDT",
            intent_id="sm-1",
            role="entry",
            now_ms=1_000_000,
        )
        assert recovered is not None
        assert recovered.filled == Decimal("2.50")
        assert recovered.avg_price == Decimal("100.50")
    finally:
        store.close()


def test_deploy_service_and_ci_workflow_fixes() -> None:
    """验证 deploy/exbot.service 注释使用 --accounts-config 且 CI 覆盖 main/master 分支。"""
    svc_text = Path("deploy/exbot.service").read_text(encoding="utf-8")
    assert "--accounts-config configs/accounts.yaml" in svc_text
    assert "--accounts configs/accounts.yaml" not in svc_text

    ci_text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "- main" in ci_text
    assert "- master" in ci_text


def test_live_resolve_atr_params_and_binding_extra_forwarding() -> None:
    from exbot.live import _resolve_atr_params, _scanner_kwargs_from_extra

    assert _resolve_atr_params("Dual_Mode_Regime_Router") == ("30m", "4h", Decimal("0.35"))
    assert _resolve_atr_params(None, atr_timeframe="30m") == ("30m", "1h", Decimal("0.65"))
    assert _resolve_atr_params("Regime_Breakout_OI_Trend") == ("1h", None, Decimal("0.65"))
    assert _resolve_atr_params(None) == ("4h", None, Decimal("0.65"))

    from exbot.intent import ExecutionMode
    from exbot.planner import _scoped_prefix

    assert _scoped_prefix("extr", "abcdefgh") == "abcdeftr"
    kw = _scanner_kwargs_from_extra(
        {
            "trailing_atr_mult": "2.2",
            "trailing_activation_atr_mult": "1.5",
            "cooldown_bars": 9,
            "enable_derivatives": "false",
            "execution_mode": "bracket",
            "macro_regime": "risk_off_broad",
            "unknown_key": "ignored",
        }
    )
    assert kw == {
        "trailing_atr_mult": Decimal("2.2"),
        "trailing_activation_atr_mult": Decimal("1.5"),
        "cooldown_bars": 9,
        "enable_derivatives": False,
        "execution_mode": ExecutionMode.BRACKET,
        "macro_regime": "risk_off_broad",
    }


@pytest.mark.asyncio
async def test_supervisor_step_account_advances_trailing_stop_with_prefix_and_isolation(
    tmp_path: Path,
) -> None:
    from exbot.account_context import AccountContext
    from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
    from exbot.risk import AccountRiskPolicy, PortfolioRiskGuard, PortfolioRiskPolicy
    from exbot.runner import ExecutionRunner, RunnerConfig
    from exbot.store import IntentStore
    from exbot.supervisor import MultiAccountSupervisor
    from exbot.runner import DryRunBackend
    from exexec.models import MarginMode, MarketPrecision

    store = IntentStore(tmp_path / "sup_trail.sqlite")
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("20"),
        max_daily_loss_quote=Decimal("50"),
        max_open_positions=2,
        max_leverage=Decimal("2.5"),
        allow_live=False,
    )
    prec = MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )

    backend_a = DryRunBackend(fill_entries_immediately=True)
    backend_b = DryRunBackend(fill_entries_immediately=True)
    runner_a = ExecutionRunner(
        policy=policy,
        store=store,
        backend=backend_a,
        config=RunnerConfig(confirm_live=False),
        account_id="acc_a",
        client_id_prefix="acca",
    )
    runner_b = ExecutionRunner(
        policy=policy,
        store=store,
        backend=backend_b,
        config=RunnerConfig(confirm_live=False),
        account_id="acc_b",
        client_id_prefix="accb",
    )

    # Submit an ACTIVE position on acc_a and acc_b
    for runner, acc_id, iid in ((runner_a, "acc_a", "i-trail-a"), (runner_b, "acc_b", "i-trail-b")):
        intent = TradeIntent(
            intent_id=iid,
            exchange="binance",
            symbol="SOXL/USDT:USDT",
            market_type=MarginMode.CROSS,
            direction=TradeDirection.LONG,
            execution_mode=ExecutionMode.BRACKET,
            entry_price=Decimal("20.00"),
            stop_loss=Decimal("18.00"),
            risk_budget_quote=Decimal("10"),
            max_notional_quote=Decimal("100"),
            leverage=Decimal("2.0"),
            trailing_atr_mult=Decimal("2.2"),
            trailing_activation_atr_mult=Decimal("1.5"),
            dry_run=True,
            account_id=acc_id,
        )
        rec = await runner.submit_intent(
            intent,
            precision=prec,
            reference_price=Decimal("20.00"),
            equity_quote=Decimal("100"),
        )
        assert rec.status == IntentStatus.ACTIVE

    old_sl_a = store.get_intent("i-trail-a").stop_order_id
    old_sl_b = store.get_intent("i-trail-b").stop_order_id

    # Price moved up to 24.00 with ATR=1.00 -> profit 4.0 >= 1.5*1.0 -> new SL = 24.0 - 2.2 = 21.80 > 18.00
    ctx_a = AccountContext(
        account_id="acc_a",
        exchange="binance",
        environment="sandbox",
        runner=runner_a,
        client_id_prefix="acca",
        symbols=["SOXL/USDT:USDT"],
        price_fn=lambda _sym: Decimal("24.00"),
        atr_fn=lambda _sym: Decimal("1.00"),
        precision_by_symbol={"SOXL/USDT:USDT": prec},
    )
    ctx_b = AccountContext(
        account_id="acc_b",
        exchange="binance",
        environment="sandbox",
        runner=runner_b,
        client_id_prefix="accb",
        symbols=["SOXL/USDT:USDT"],
        price_fn=lambda _sym: Decimal("20.00"),
        atr_fn=lambda _sym: Decimal("1.00"),
        precision_by_symbol={"SOXL/USDT:USDT": prec},
    )
    sup = MultiAccountSupervisor(
        contexts={"acc_a": ctx_a, "acc_b": ctx_b},
        store=store,
        portfolio_risk_guard=PortfolioRiskGuard(PortfolioRiskPolicy()),
    )

    summary_a = await sup.step_account("acc_a", now_ms=1_796_611_200_000)
    assert summary_a.errors == ()

    rec_a = store.get_intent("i-trail-a")
    rec_b = store.get_intent("i-trail-b")
    assert rec_a.stop_order_id != old_sl_a
    # acc_b must remain completely untouched by acc_a's step
    assert rec_b.stop_order_id == old_sl_b

    # Verify new trailing SL order carries acc_a's client_id_prefix ("accatr...")
    new_sl_order = await backend_a.fetch_order(rec_a.stop_order_id, "SOXL/USDT:USDT")
    assert new_sl_order.stop_price == Decimal("21.80")
    assert new_sl_order.client_id is not None and new_sl_order.client_id.startswith("accatr")
