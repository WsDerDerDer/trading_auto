# -*- coding: utf-8 -*-
"""Wave 1 Domain SC regression & audit fix tests (AUD-SC-P0-01 .. AUD-SC-P1-04)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from exbot.asset_profile import AssetProfile, ColdStartPolicy
from exbot.guards import ExecutionGuard
from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
from exbot.regime_bridge import LiveRegimeRouterBridge, ManualRoutingOverride
from exbot.risk import AccountRiskPolicy, RiskCheckContext, RiskGuard
from exbot.store import IntentRecord, IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.virtual_ledger import PersistentVirtualLedger, VirtualStrategyPosition
from exexec.models import MarginMode, MarketPrecision, Side
from routing.types import RegimeState, RoutingPolicy, StrategyLifecycle


def _prec(contract_size: Decimal = Decimal("1")) -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.01"),
        amount_step=Decimal("0.01"),
        min_amount=Decimal("0.01"),
        min_notional=Decimal("5"),
        contract_size=contract_size,
    )


def _intent(
    *,
    intent_id: str = "sc-test-1",
    symbol: str = "BTC/USDT:USDT",
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("100"),
    stop_loss: Decimal = Decimal("95"),
    risk_budget_quote: Decimal = Decimal("10"),
    max_notional_quote: Decimal = Decimal("500"),
    leverage: Decimal = Decimal("2"),
    dry_run: bool = True,
    account_id: str = "acc1",
    strategy_id: str = "RBOT",
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol=symbol,
        market_type=MarginMode.ISOLATED,
        direction=direction,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=entry_price,
        stop_loss=stop_loss,
        risk_budget_quote=risk_budget_quote,
        max_notional_quote=max_notional_quote,
        leverage=leverage,
        dry_run=dry_run,
        account_id=account_id,
        strategy_id=strategy_id,
    )


def _make_ohlcv_bars(now_ms: int, tf_ms: int = 3_600_000, count: int = 5, tbv: Optional[float] = None) -> List[List[Any]]:
    cur_bucket = (now_ms // tf_ms) * tf_ms
    rows: List[List[Any]] = []
    for i in range(count, 0, -1):
        ts = cur_bucket - i * tf_ms
        row: List[Any] = [ts, 100.0, 102.0, 99.0, 100.0, 500.0]
        if tbv is not None:
            row.append(tbv)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# AUD-SC-P0-01: Split account_equity_quote vs allocated_equity_quote
# --------------------------------------------------------------------------- #


def test_p0_01_risk_guard_splits_account_and_allocated_equity() -> None:
    """4 strategies sharing 1000 USDT (250 each) are not falsely rejected by alloc_equity,
    while account-wide 2.0x gross leverage cap (2000 USDT) is strictly enforced.
    """
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("50"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=6,
        max_leverage=Decimal("3"),
        max_single_risk_pct=Decimal("0.04"),  # 4% of allocated_equity (250) = 10 USDT
        max_daily_loss_pct=Decimal("0.10"),   # 10% of account_equity (1000) = 100 USDT
        max_account_gross_leverage=Decimal("2.0"),  # 2.0x of 1000 = 2000 USDT
    )
    guard = RiskGuard(policy)
    intent = _intent(
        entry_price=Decimal("100"),
        stop_loss=Decimal("97.50"),  # 2.5% stop -> risk 10 / 2.5 = 4 qty -> 400 notional
        risk_budget_quote=Decimal("10"),
        max_notional_quote=Decimal("500"),
        leverage=Decimal("2"),
    )

    # 3 existing strategies hold 1200 notional; strategy 4 adds 400 -> 1600 <= 2000 -> APPROVED
    # Daily realized pnl is -60 (within -100 account cap, even though -60 would exceed -25 of alloc_equity)
    ctx_ok = RiskCheckContext(
        daily_realized_pnl=Decimal("-60"),
        open_positions_count=3,
        market_precision=_prec(),
        reference_price=Decimal("100"),
        equity_quote=Decimal("250"),
        account_equity_quote=Decimal("1000"),
        allocated_equity_quote=Decimal("250"),
        allow_virtual_subledger_concurrency=True,
        account_gross_notional_quote=Decimal("1200"),
    )
    res_ok = guard.validate(intent, ctx_ok)
    assert res_ok.approved, f"Expected approval, got reasons={res_ok.reasons}"
    assert res_ok.estimated_notional == Decimal("400")

    # Exceeding account-wide 2.0x cap (1700 + 400 = 2100 > 2000) -> REJECTED
    ctx_over_acct = RiskCheckContext(
        daily_realized_pnl=Decimal("-60"),
        open_positions_count=3,
        market_precision=_prec(),
        reference_price=Decimal("100"),
        equity_quote=Decimal("250"),
        account_equity_quote=Decimal("1000"),
        allocated_equity_quote=Decimal("250"),
        allow_virtual_subledger_concurrency=True,
        account_gross_notional_quote=Decimal("1700"),
    )
    res_over = guard.validate(intent, ctx_over_acct)
    assert not res_over.approved
    assert any("全仓总名义杠杆上限" in r for r in res_over.reasons)

    # Single-trade risk budget exceeding allocated_equity_quote * max_single_risk_pct (12 > 250 * 0.04 = 10) -> REJECTED
    intent_big_risk = _intent(risk_budget_quote=Decimal("12"))
    res_big_risk = guard.validate(intent_big_risk, ctx_ok)
    assert not res_big_risk.approved
    assert any("单笔风险预算超过权益百分比上限" in r for r in res_big_risk.reasons)


@pytest.mark.asyncio
async def test_p0_01_scanner_passes_account_equity_quote_to_submit_intent(tmp_path: Path) -> None:
    """StrategyScanner passes account_equity_quote=total_equity and equity_quote=alloc_equity."""
    now_ms = int(datetime(2026, 6, 10, 12, 5, tzinfo=timezone.utc).timestamp() * 1000)

    class _StubRouter:
        def evaluate(self, ts: int) -> Any:
            return SimpleNamespace(
                regime=RegimeState.NORMAL,
                regime_probs={"NORMAL": 1.0, "BEAR_CRASH": 0.0},
                reason="ok",
                diagnostics={},
            )

    policy_route = RoutingPolicy(
        strategy_ids=("RBOT", "DMRR", "BBSS", "EXTRA"),
        regime_active_strategies={
            RegimeState.NORMAL: ("RBOT", "DMRR", "BBSS", "EXTRA"),
        },
        regime_target_weights={
            RegimeState.NORMAL: {"RBOT": 0.25, "DMRR": 0.25, "BBSS": 0.25, "EXTRA": 0.25},
        },
    )
    bridge = LiveRegimeRouterBridge(
        router=_StubRouter(),
        routing_policy=policy_route,
        snapshot_path=tmp_path / "rb.json",
    )
    bridge.refresh_if_due(now_ms)
    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl.json", symbol="SOXL/USDT:USDT")

    captured: Dict[str, Any] = {}

    class _FakeRunner:
        policy = AccountRiskPolicy(
            max_single_risk_quote=Decimal("50"),
            max_daily_loss_quote=Decimal("200"),
            max_open_positions=6,
            max_leverage=Decimal("3"),
        )
        store = IntentStore(":memory:")
        backend = SimpleNamespace()
        hedge_mode = True
        config = SimpleNamespace(shadow_mode=True)

        async def submit_intent(
            self,
            intent: TradeIntent,
            *,
            precision: MarketPrecision,
            reference_price: Decimal,
            ts_ms: Optional[int] = None,
            available_margin_quote: Optional[Decimal] = None,
            equity_quote: Optional[Decimal] = None,
            account_equity_quote: Optional[Decimal] = None,
        ) -> Any:
            captured["equity_quote"] = equity_quote
            captured["account_equity_quote"] = account_equity_quote
            return SimpleNamespace(intent_id=intent.intent_id, status="active", reject_reason=None)

    class _FakeStrategy:
        def generate_entry(self, ctx: Any, bar: Any, snap: Any) -> Any:
            return SimpleNamespace(
                side=Side.BUY,
                entry_price=Decimal("100"),
                hard_sl=Decimal("95"),
                tp1_price=Decimal("110"),
                tp2_price=None,
                tp1_frac=Decimal("1"),
                sizing=SimpleNamespace(target_leverage=Decimal("2")),
            )

    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="SOXL/USDT:USDT",
            live=False,
        ),
        ohlcv_fn=lambda sym, tf, lim: _make_ohlcv_bars(now_ms, 3_600_000, 5),
        balance_fn=lambda asset: Decimal("1000"),
        regime_bridge=bridge,
        virtual_ledger=ledger,
    )
    scanner._factory = lambda feed, **kw: _FakeStrategy()

    res = await scanner.scan_and_submit(_FakeRunner(), now_ms=now_ms)
    assert res.status == "submitted"
    assert captured["account_equity_quote"] == Decimal("1000")
    assert captured["equity_quote"] == Decimal("250")


# --------------------------------------------------------------------------- #
# AUD-SC-P0-02: Fail-Closed EXIT / REVERSE when active_intent_id is None
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p0_02_fail_closed_exit_and_reverse_when_active_intent_id_none(tmp_path: Path) -> None:
    """When virtual ledger has an open position without active_intent_id,
    EXIT and REVERSE must Fail-Closed, preserve ledger, emit alert, and never open reverse.
    """
    now_ms = int(datetime(2026, 6, 10, 12, 5, tzinfo=timezone.utc).timestamp() * 1000)
    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl_p02.json", symbol="SOXL/USDT:USDT")
    # Open position in ledger WITHOUT intent_id
    ledger.record_fill("RBOT", signed_qty=Decimal("5"), price=Decimal("100"), hard_sl=Decimal("95"), intent_id=None)
    assert ledger.get_position("RBOT").is_open
    assert ledger.get_position("RBOT").intent_id is None

    alerts: List[str] = []
    submitted: List[Any] = []

    async def _notify(ev_type: str, title: str, details: Dict[str, Any]) -> None:
        alerts.append(ev_type)

    class _FakeRunner:
        policy = AccountRiskPolicy(
            max_single_risk_quote=Decimal("50"),
            max_daily_loss_quote=Decimal("200"),
            max_open_positions=6,
            max_leverage=Decimal("3"),
        )
        store = IntentStore(":memory:")
        backend = SimpleNamespace()
        hedge_mode = True
        config = SimpleNamespace(shadow_mode=True)

        async def submit_intent(self, intent: TradeIntent, **kwargs: Any) -> Any:
            submitted.append(intent)
            return SimpleNamespace(intent_id=intent.intent_id, status="active", reject_reason=None)

    class _ExitStrategy:
        def evaluate_open_position(self, ctx: Any, bar: Any, snap: Any, open_pos: Any) -> Any:
            return SimpleNamespace(action="EXIT", reason="signal_exit")

    scanner_exit = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="SOXL/USDT:USDT",
            live=False,
        ),
        ohlcv_fn=lambda sym, tf, lim: _make_ohlcv_bars(now_ms, 3_600_000, 5),
        balance_fn=lambda asset: Decimal("1000"),
        virtual_ledger=ledger,
        notify_fn=_notify,
    )
    scanner_exit._factory = lambda feed, **kw: _ExitStrategy()

    res_exit = await scanner_exit.scan_and_submit(_FakeRunner(), now_ms=now_ms)
    assert res_exit.status == "exit_pending"
    assert res_exit.detail == "fail_closed_missing_active_intent_id"
    assert ledger.get_position("RBOT").is_open  # Ledger NOT cleared
    assert "exit_fail_closed_no_intent_id" in alerts

    # Now test REVERSE
    alerts.clear()

    class _ReverseStrategy:
        def evaluate_open_position(self, ctx: Any, bar: Any, snap: Any, open_pos: Any) -> Any:
            return SimpleNamespace(
                action="REVERSE",
                reason="signal_reverse",
                reverse_plan=SimpleNamespace(
                    side=Side.SELL,
                    entry_price=Decimal("100"),
                    hard_sl=Decimal("105"),
                    tp1_price=Decimal("90"),
                    tp2_price=None,
                    tp1_frac=Decimal("1"),
                    sizing=SimpleNamespace(target_leverage=Decimal("2")),
                ),
            )

    scanner_rev = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="SOXL/USDT:USDT",
            live=False,
        ),
        ohlcv_fn=lambda sym, tf, lim: _make_ohlcv_bars(now_ms, 3_600_000, 5),
        balance_fn=lambda asset: Decimal("1000"),
        virtual_ledger=ledger,
        notify_fn=_notify,
    )
    scanner_rev._factory = lambda feed, **kw: _ReverseStrategy()

    res_rev = await scanner_rev.scan_and_submit(_FakeRunner(), now_ms=now_ms)
    assert res_rev.status == "reverse_waiting_flat"
    assert res_rev.detail == "fail_closed_missing_active_intent_id"
    assert ledger.get_position("RBOT").is_open  # Ledger NOT cleared
    assert submitted == []  # No reverse position opened
    assert "reverse_fail_closed_no_intent_id" in alerts


# --------------------------------------------------------------------------- #
# AUD-SC-P0-03: Preserve Fail-Closed & gross_budget_multiplier in LiveRegimeRouterBridge
# --------------------------------------------------------------------------- #


def test_p0_03_regime_bridge_preserves_fail_closed_and_gross_budget_multiplier(tmp_path: Path) -> None:
    now_ms = int(datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)

    # Part A: Fail-Closed (_router is None) must stay empty on override(AUTO) and set_degraded_strategies
    fc_bridge = LiveRegimeRouterBridge(
        router=None,
        cold_start_policy=ColdStartPolicy.FAIL_CLOSED,
        snapshot_path=tmp_path / "rb_fc.json",
    )
    snap0 = fc_bridge.refresh_if_due(now_ms)
    assert snap0.active_strategies == ()
    assert all(w == 0.0 for w in snap0.weights.values())

    snap_auto = fc_bridge.set_manual_override(ManualRoutingOverride.AUTO, reason="ops", as_of_ts=now_ms + 1000)
    assert snap_auto.active_strategies == ()
    assert all(w == 0.0 for w in snap_auto.weights.values())

    snap_deg1 = fc_bridge.set_degraded_strategies(["RBOT"], as_of_ts=now_ms + 2000)
    assert snap_deg1 is not None and snap_deg1.active_strategies == ()
    assert all(w == 0.0 for w in snap_deg1.weights.values())

    snap_deg0 = fc_bridge.set_degraded_strategies([], as_of_ts=now_ms + 3000)
    assert snap_deg0 is not None and snap_deg0.active_strategies == ()
    assert all(w == 0.0 for w in snap_deg0.weights.values())

    # Part B: Dynamic weights + gross_budget_multiplier preserved across override and degraded overlay
    class _DynRouter:
        def evaluate(self, ts: int) -> Any:
            return SimpleNamespace(
                regime=RegimeState.NORMAL,
                regime_probs={"NORMAL": 0.9, "BEAR_CRASH": 0.1},
                reason="eth_dynamic",
                active_strategies=("ETH_A", "ETH_B"),
                weights={"ETH_A": 0.7, "ETH_B": 0.3},
                diagnostics={"gross_budget_multiplier": 0.65},
            )

    eth_policy = RoutingPolicy(
        strategy_ids=("ETH_A", "ETH_B"),
        regime_active_strategies={RegimeState.NORMAL: ("ETH_A", "ETH_B")},
        regime_target_weights={RegimeState.NORMAL: {"ETH_A": 0.5, "ETH_B": 0.5}},
    )
    dyn_bridge = LiveRegimeRouterBridge(
        router=_DynRouter(),
        router_type="eth_causal_4state",
        routing_policy=eth_policy,
        snapshot_path=tmp_path / "rb_dyn.json",
    )
    s1 = dyn_bridge.refresh_if_due(now_ms)
    assert s1.gross_budget_multiplier == pytest.approx(0.65)
    assert s1.weights == {"ETH_A": 0.7, "ETH_B": 0.3}

    # Override to FORCE_DRAINING then back to AUTO -> preserves 0.65 and dynamic 0.7/0.3 weights
    s_drain = dyn_bridge.set_manual_override(ManualRoutingOverride.FORCE_DRAINING, as_of_ts=now_ms + 1000)
    assert s_drain.active_strategies == ()
    assert s_drain.gross_budget_multiplier == pytest.approx(0.65)

    s_back = dyn_bridge.set_manual_override(ManualRoutingOverride.AUTO, as_of_ts=now_ms + 2000)
    assert s_back.gross_budget_multiplier == pytest.approx(0.65)
    assert s_back.active_strategies == ("ETH_A", "ETH_B")
    assert s_back.weights == {"ETH_A": 0.7, "ETH_B": 0.3}

    # Degrade ETH_B then clear -> preserves 0.65 and restores dynamic 0.7/0.3 weights
    s_deg = dyn_bridge.set_degraded_strategies(["ETH_B"], as_of_ts=now_ms + 3000)
    assert s_deg is not None
    assert s_deg.gross_budget_multiplier == pytest.approx(0.65)
    assert s_deg.active_strategies == ("ETH_A",)
    assert s_deg.weights["ETH_B"] == 0.0
    assert s_deg.weights["ETH_A"] == pytest.approx(1.0)

    s_rec = dyn_bridge.set_degraded_strategies([], as_of_ts=now_ms + 4000)
    assert s_rec is not None
    assert s_rec.gross_budget_multiplier == pytest.approx(0.65)
    assert s_rec.active_strategies == ("ETH_A", "ETH_B")
    assert s_rec.weights == {"ETH_A": 0.7, "ETH_B": 0.3}


# --------------------------------------------------------------------------- #
# AUD-SC-P0-04: Fail-Closed RiskGuard.validate on missing required context
# --------------------------------------------------------------------------- #


def test_p0_04_risk_guard_fail_closed_on_missing_required_context() -> None:
    intent = _intent()

    # 1. max_single_risk_pct enabled + missing equity -> Fail-Closed
    p_sr = AccountRiskPolicy(
        max_single_risk_quote=Decimal("50"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=4,
        max_single_risk_pct=Decimal("0.02"),
    )
    res1 = RiskGuard(p_sr).validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=_prec(),
            reference_price=Decimal("100"),
            equity_quote=None,
        ),
    )
    assert not res1.approved
    assert any("Fail-Closed" in r and "max_single_risk_pct" in r for r in res1.reasons)

    # 2. max_daily_loss_pct enabled + missing equity -> Fail-Closed
    p_dl = AccountRiskPolicy(
        max_single_risk_quote=Decimal("50"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=4,
        max_daily_loss_pct=Decimal("0.10"),
    )
    res2 = RiskGuard(p_dl).validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=_prec(),
            reference_price=Decimal("100"),
            equity_quote=None,
        ),
    )
    assert not res2.approved
    assert any("Fail-Closed" in r and "max_daily_loss_pct" in r for r in res2.reasons)

    # 3. execution_guard enabled + ts_ms is None -> Fail-Closed
    p_base = AccountRiskPolicy(
        max_single_risk_quote=Decimal("50"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=4,
    )
    res3 = RiskGuard(p_base, execution_guard=ExecutionGuard()).validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=_prec(),
            reference_price=Decimal("100"),
            ts_ms=None,
        ),
    )
    assert not res3.approved
    assert any("Fail-Closed" in r and "ts_ms" in r for r in res3.reasons)

    # 4. max_symbol_gross_leverage enabled + open_positions_count > 0 + missing active_symbols_for_account & symbol_gross_notional_quote -> Fail-Closed
    p_sym = AccountRiskPolicy(
        max_single_risk_quote=Decimal("50"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=4,
        max_symbol_gross_leverage=Decimal("2.0"),
    )
    res4 = RiskGuard(p_sym).validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=1,
            market_precision=_prec(),
            reference_price=Decimal("100"),
            account_equity_quote=Decimal("1000"),
            active_symbols_for_account=frozenset(),
            symbol_gross_notional_quote=None,
        ),
    )
    assert not res4.approved
    assert any("Fail-Closed" in r and "active_symbols_for_account" in r for r in res4.reasons)

    # 5. correlated_group_max_leverage enabled + missing asset_profile -> Fail-Closed
    p_grp = AccountRiskPolicy(
        max_single_risk_quote=Decimal("50"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=4,
        correlated_group_max_leverage=Decimal("2.5"),
    )
    res5 = RiskGuard(p_grp).validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=_prec(),
            reference_price=Decimal("100"),
            account_equity_quote=Decimal("1000"),
            asset_profile=None,
        ),
    )
    assert not res5.approved
    assert any("Fail-Closed" in r and "correlated_group_max_leverage" in r for r in res5.reasons)

    # 6. Policy without those optional rules still passes when optional fields are None
    res6 = RiskGuard(p_base).validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=_prec(),
            reference_price=Decimal("100"),
            ts_ms=None,
            equity_quote=None,
            asset_profile=None,
        ),
    )
    assert res6.approved


# --------------------------------------------------------------------------- #
# AUD-SC-P0-05: Multiply contract_size in TP split & VirtualStrategyPosition
# --------------------------------------------------------------------------- #


def test_p0_05_contract_size_in_tp_split_and_virtual_ledger(tmp_path: Path) -> None:
    # Part A: TP split notional multiplies by contract_size
    # entry=2.0, contract_size=10.0, equity=100, lev=1 -> est_notional=100 -> est_qty=5.0 contracts
    # leg1_qty = 2.0, leg2_qty = 3.0. Without contract_size, 2.0 * 2.0 = 4.0 < min_notional(5) -> wrongly collapses TP!
    # With contract_size=10, leg1 notional = 2.0 * 2.0 * 10 = 40 >= 5 -> split TP preserved!
    prec_cs10 = MarketPrecision(
        price_tick=Decimal("0.01"),
        amount_step=Decimal("1"),
        min_amount=Decimal("1"),
        min_notional=Decimal("5"),
        contract_size=Decimal("10"),
    )
    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="XRP/USDT:USDT",
            live=False,
        )
    )
    runner_stub = SimpleNamespace(
        policy=AccountRiskPolicy(
            max_single_risk_quote=Decimal("50"),
            max_daily_loss_quote=Decimal("200"),
            max_open_positions=4,
            max_leverage=Decimal("3"),
        )
    )
    plan = SimpleNamespace(
        side=Side.BUY,
        hard_sl=Decimal("1.80"),
        tp1_price=Decimal("2.40"),
        tp2_price=Decimal("2.80"),
        tp1_frac=Decimal("0.4"),
        sizing=SimpleNamespace(target_leverage=Decimal("1")),
    )
    bar = SimpleNamespace(ts=1_700_000_000_000, close=Decimal("2.00"))
    intent = scanner._build_intent_from_plan(
        intent_id="cs-tp-1",
        plan=plan,
        entry_bar=bar,  # type: ignore[arg-type]
        precision=prec_cs10,
        equity=Decimal("100"),
        runner=runner_stub,
        now_ms=1_700_000_000_000,
    )
    assert intent is not None
    assert len(intent.take_profits) == 2

    # Part B: VirtualStrategyPosition & PersistentVirtualLedger contract_size serialization & exposure
    vl_path = tmp_path / "vl_cs.json"
    ledger = PersistentVirtualLedger(state_path=vl_path, symbol="ETH/USDT:USDT")
    ledger.record_fill(
        "ETH_A",
        signed_qty=Decimal("3"),
        price=Decimal("2000"),
        leverage=Decimal("2"),
        contract_size=Decimal("0.1"),
    )
    ledger.set_lifecycle("ETH_A", StrategyLifecycle.DRAINING)

    # Notional = |3| * 0.1 * 2100 = 630
    assert ledger.gross_notional(Decimal("2100")) == Decimal("630.0")
    assert ledger.same_direction_notional(Decimal("2100"), TradeDirection.LONG) == Decimal("630.0")
    assert ledger.gross_notional_by_symbol({"ETH/USDT:USDT": Decimal("2100")}) == {"ETH/USDT:USDT": Decimal("630.0")}
    # E_drain at price=1900 (loss = 3 * 0.1 * 100 = 30, im = 3 * 0.1 * 1900 / 2 = 285 -> 315)
    assert ledger.compute_e_drain(Decimal("1900")) == Decimal("315.0")

    # Reload from disk preserves contract_size
    reloaded = PersistentVirtualLedger(state_path=vl_path, symbol="ETH/USDT:USDT")
    assert reloaded.get_position("ETH_A").contract_size == Decimal("0.1")

    # Backward compatibility: legacy JSON without contract_size defaults to Decimal("1")
    legacy_pos = VirtualStrategyPosition.from_dict(
        {"strategy_id": "RBOT", "symbol": "SOXL/USDT:USDT", "qty": "2", "entry_price": "40"}
    )
    assert legacy_pos.contract_size == Decimal("1")


# --------------------------------------------------------------------------- #
# AUD-SC-P1-01: Auto-recovery for _fail_closed_no_funding and _fail_closed_no_ref_bars
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p1_01_funding_and_ref_bars_degradation_tracking_and_auto_recovery(tmp_path: Path) -> None:
    """Strategies with _fail_closed_no_funding / _fail_closed_no_ref_bars auto-recover
    once data returns and track degradation reasons independently per (strategy_id, reason).
    """
    now_ms = int(datetime(2026, 6, 10, 12, 5, tzinfo=timezone.utc).timestamp() * 1000)

    class _StubRouter:
        def evaluate(self, ts: int) -> Any:
            return SimpleNamespace(
                regime=RegimeState.NORMAL,
                regime_probs={"NORMAL": 1.0, "BEAR_CRASH": 0.0},
                reason="ok",
                diagnostics={},
            )

    bridge = LiveRegimeRouterBridge(router=_StubRouter(), snapshot_path=tmp_path / "rb_p1.json")
    bridge.refresh_if_due(now_ms)
    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl_p1.json", symbol="ETH/USDT:USDT")

    state = {"funding_ok": False, "ref_ok": False, "now_ms": now_ms}

    class _FakeBackend:
        async def fetch_funding_rate_history(self, symbol: str, limit: int = 90) -> List[Dict[str, Any]]:
            if not state["funding_ok"]:
                return []
            return [{"ts": state["now_ms"] - i * 3_600_000, "funding_rate": 0.0001} for i in range(50)]

    class _FakeRunner:
        policy = AccountRiskPolicy(
            max_single_risk_quote=Decimal("50"),
            max_daily_loss_quote=Decimal("200"),
            max_open_positions=6,
            max_leverage=Decimal("3"),
        )
        store = IntentStore(":memory:")
        backend = _FakeBackend()
        hedge_mode = True
        config = SimpleNamespace(shadow_mode=True)

    class _NoSigStrategy:
        def generate_entry(self, ctx: Any, bar: Any, snap: Any) -> None:
            return None

    def _ohlcv(sym: str, tf: str, lim: int) -> List[List[Any]]:
        if sym == "BTC/USDT:USDT" and not state["ref_ok"]:
            return []
        tf_ms = 86_400_000 if tf == "1d" else 3_600_000
        return _make_ohlcv_bars(state["now_ms"], tf_ms, 5)

    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="ETH/USDT:USDT",
            live=False,
            bar_close_align_enabled=False,
            scan_interval_sec=0.001,
        ),
        ohlcv_fn=_ohlcv,
        balance_fn=lambda asset: Decimal("1000"),
        regime_bridge=bridge,
        virtual_ledger=ledger,
    )
    scanner._factory = lambda feed, **kw: _NoSigStrategy()
    scanner._fail_closed_no_funding = True
    scanner._min_funding_history = 10
    scanner._fail_closed_no_ref_bars = True
    scanner._reference_symbols = ("BTC/USDT:USDT",)
    scanner._reference_timeframes = ("1d",)

    # Tick 1: funding missing -> degraded and data_degraded_skip
    r1 = await scanner.scan_and_submit(_FakeRunner(), now_ms=now_ms)
    assert r1.status == "data_degraded_skip"
    assert r1.detail == "missing_or_stale_funding_rate"
    assert bridge.is_strategy_degraded("RBOT")
    assert scanner._is_bridge_data_degraded("RBOT")

    # Tick 2 (next bar): funding recovers, ref_bars still missing -> stays degraded for ref_bars
    t2 = now_ms + 3_600_000
    state["now_ms"] = t2
    state["funding_ok"] = True
    r2 = await scanner.scan_and_submit(_FakeRunner(), now_ms=t2)
    assert r2.status == "data_degraded_skip"
    assert r2.detail == "missing_or_stale_reference_bars"
    assert bridge.is_strategy_degraded("RBOT")

    # Tick 3 (next bar): ref_bars also recovers -> auto-recovers and reaches normal evaluation (no_signal, NOT regime_blocked!)
    t3 = now_ms + 7_200_000
    state["now_ms"] = t3
    state["ref_ok"] = True
    r3 = await scanner.scan_and_submit(_FakeRunner(), now_ms=t3)
    assert r3.status == "no_signal"
    assert not bridge.is_strategy_degraded("RBOT")


# --------------------------------------------------------------------------- #
# AUD-SC-P1-02: Do NOT advance _last_eval_bar_ts on non-terminal outcomes
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p1_02_last_eval_bar_ts_not_advanced_on_retryable_outcomes(tmp_path: Path) -> None:
    """exit_pending, reverse_waiting_flat, and sl_update_skipped must NOT advance _last_eval_bar_ts."""
    now_ms = int(datetime(2026, 6, 10, 12, 5, tzinfo=timezone.utc).timestamp() * 1000)
    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl_p12.json", symbol="SOXL/USDT:USDT")
    ledger.record_fill("RBOT", signed_qty=Decimal("5"), price=Decimal("100"), hard_sl=Decimal("95"), intent_id="int-1")

    class _FailingRunner:
        policy = AccountRiskPolicy(
            max_single_risk_quote=Decimal("50"),
            max_daily_loss_quote=Decimal("200"),
            max_open_positions=6,
            max_leverage=Decimal("3"),
        )
        store = IntentStore(":memory:")
        backend = SimpleNamespace()
        hedge_mode = True
        config = SimpleNamespace(shadow_mode=True)

        async def force_exit_intent(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("transient network error")

        async def update_stop_loss_price(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("transient sl error")

    for action_name, expected_status in (
        ("EXIT", "exit_pending"),
        ("REVERSE", "reverse_waiting_flat"),
        ("UPDATE_SL", "sl_update_skipped"),
    ):
        scanner = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="Regime_Breakout_OI_Trend",
                strategy_id="RBOT",
                account_id="acc1",
                symbol="SOXL/USDT:USDT",
                live=False,
                bar_close_align_enabled=False,
                scan_interval_sec=0.001,
            ),
            ohlcv_fn=lambda sym, tf, lim: _make_ohlcv_bars(now_ms, 3_600_000, 5),
            balance_fn=lambda asset: Decimal("1000"),
            virtual_ledger=ledger,
        )

        class _ActStrat:
            def evaluate_open_position(self, ctx: Any, bar: Any, snap: Any, open_pos: Any, _act: str = action_name) -> Any:
                return SimpleNamespace(action=_act, reason="test", new_stop_loss=Decimal("97"))

        scanner._factory = lambda feed, **kw: _ActStrat()
        r1 = await scanner.scan_and_submit(_FailingRunner(), now_ms=now_ms)
        assert r1.status == expected_status
        assert scanner.last_eval_bar_ts is None

        # Next tick on SAME bar retries instead of returning already_evaluated
        r2 = await scanner.scan_and_submit(_FailingRunner(), now_ms=now_ms + 10_000)
        assert r2.status == expected_status
        assert scanner.last_eval_bar_ts is None


# --------------------------------------------------------------------------- #
# AUD-SC-P1-03: dry_run isolation & canonical_strategy_id in _resolve_*
# --------------------------------------------------------------------------- #


def test_p1_03_dry_run_isolation_and_canonical_strategy_id() -> None:
    store = IntentStore(":memory:")

    # Active dry-run intent
    dry_intent = _intent(intent_id="dry-open", symbol="SOXL/USDT:USDT", dry_run=True, strategy_id="RBOT")
    dry_rec = IntentRecord(
        intent_id="dry-open",
        intent=dry_intent,
        status=IntentStatus.ACTIVE,
        dry_run=True,
        suggested_qty="5",
        effective_leverage="2",
        filled_qty="5",
        avg_entry_price="100",
        account_id="acc1",
        strategy_id="RBOT",
        updated_ts_ms=1_700_000_000_000,
    )
    store.upsert_intent(dry_rec)

    # Closed dry-run intent with full strategy class name
    dry_closed = _intent(
        intent_id="dry-closed",
        symbol="SOXL/USDT:USDT",
        dry_run=True,
        strategy_id="Regime_Breakout_OI_Trend",
    )
    store.upsert_intent(
        IntentRecord(
            intent_id="dry-closed",
            intent=dry_closed,
            status=IntentStatus.CLOSED,
            dry_run=True,
            suggested_qty="5",
            effective_leverage="2",
            account_id="acc1",
            strategy_id="Regime_Breakout_OI_Trend",
            updated_ts_ms=1_700_000_100_000,
        )
    )

    # Closed live intent with full strategy class name
    live_closed = _intent(
        intent_id="live-closed",
        symbol="SOXL/USDT:USDT",
        dry_run=False,
        strategy_id="Regime_Breakout_OI_Trend",
    )
    store.upsert_intent(
        IntentRecord(
            intent_id="live-closed",
            intent=live_closed,
            status=IntentStatus.CLOSED,
            dry_run=False,
            suggested_qty="5",
            effective_leverage="2",
            account_id="acc1",
            strategy_id="Regime_Breakout_OI_Trend",
            updated_ts_ms=1_700_000_200_000,
        )
    )

    runner_stub = SimpleNamespace(store=store)

    live_scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="SOXL/USDT:USDT",
            live=True,
        )
    )
    dry_scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="SOXL/USDT:USDT",
            live=False,
        )
    )

    # dry_run isolation in _resolve_open_strategy_position
    pos_live, iid_live = live_scanner._resolve_open_strategy_position(runner_stub, "RBOT")
    assert pos_live is None and iid_live is None

    pos_dry, iid_dry = dry_scanner._resolve_open_strategy_position(runner_stub, "RBOT")
    assert pos_dry is not None and iid_dry == "dry-open"

    # dry_run isolation + canonical_strategy_id normalization in _resolve_last_exit_ts
    assert live_scanner._resolve_last_exit_ts(runner_stub) == 1_700_000_200_000
    assert dry_scanner._resolve_last_exit_ts(runner_stub) == 1_700_000_100_000


# --------------------------------------------------------------------------- #
# AUD-SC-P1-04: to_decimal import + Fail-Closed balance_error on live daily-loss pre-check
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p1_04_to_decimal_import_and_live_daily_loss_balance_error(tmp_path: Path) -> None:
    import exbot.strategy_scanner as sc_mod

    assert hasattr(sc_mod, "to_decimal")

    now_ms = int(datetime(2026, 6, 10, 12, 5, tzinfo=timezone.utc).timestamp() * 1000)

    class _ErrBackend:
        async def fetch_balance(self, ccy: str) -> Any:
            raise ConnectionError("exchange timeout")

    class _LiveRunner:
        policy = AccountRiskPolicy(
            max_single_risk_quote=Decimal("50"),
            max_daily_loss_quote=Decimal("200"),
            max_daily_loss_pct=Decimal("0.10"),
            max_open_positions=6,
            allow_live=True,
        )
        store = IntentStore(":memory:")
        backend = _ErrBackend()
        config = SimpleNamespace(shadow_mode=False)

        def daily_realized_pnl(self, ts: int, dry_run: bool = False) -> Decimal:
            return Decimal("-5")

    # 1. Live scanner with max_daily_loss_pct and failing balance fetch -> Fail-Closed balance_error
    live_scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="SOXL/USDT:USDT",
            live=True,
            bar_close_align_enabled=False,
            scan_interval_sec=0.001,
        ),
        ohlcv_fn=lambda sym, tf, lim: _make_ohlcv_bars(now_ms, 3_600_000, 5),
    )
    res_err = await live_scanner.scan_and_submit(_LiveRunner(), now_ms=now_ms)
    assert res_err.status == "balance_error"
    assert "exchange timeout" in (res_err.detail or "")

    # 2. Virtual ledger total_equity is properly converted via to_decimal and triggers daily_loss_limit
    # total_equity=40 -> 10% = 4 USDT; daily_pnl=-5 <= -4 -> daily_loss_limit!
    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl_p14.json", symbol="SOXL/USDT:USDT")
    ledger.update_equity(Decimal("40"))
    live_scanner_vl = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc1",
            symbol="SOXL/USDT:USDT",
            live=True,
            bar_close_align_enabled=False,
            scan_interval_sec=0.001,
        ),
        ohlcv_fn=lambda sym, tf, lim: _make_ohlcv_bars(now_ms, 3_600_000, 5),
        virtual_ledger=ledger,
    )
    res_dl = await live_scanner_vl.scan_and_submit(_LiveRunner(), now_ms=now_ms)
    assert res_dl.status == "daily_loss_limit"


def test_p0_03_fallback_fixed_weights_preserved_without_router(tmp_path: Path) -> None:
    """ColdStartPolicy.FALLBACK_FIXED_WEIGHTS + router=None preserves fallback weights
    across set_manual_override(AUTO) and set_degraded_strategies(...).
    """
    now_ms = int(datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    fb_policy = RoutingPolicy(
        strategy_ids=("RBOT", "DMRR"),
        regime_active_strategies={RegimeState.NORMAL: ("RBOT", "DMRR")},
        regime_target_weights={RegimeState.NORMAL: {"RBOT": 0.5, "DMRR": 0.5}},
    )
    bridge = LiveRegimeRouterBridge(
        router=None,
        cold_start_policy=ColdStartPolicy.FALLBACK_FIXED_WEIGHTS,
        fallback_weights={"RBOT": 0.6, "DMRR": 0.4},
        routing_policy=fb_policy,
        snapshot_path=tmp_path / "rb_fb.json",
    )
    snap0 = bridge.refresh_if_due(now_ms)
    assert snap0.reason == "cold_start_fallback_fixed_weights"
    assert snap0.active_strategies == ("RBOT", "DMRR")
    assert snap0.weights == {"RBOT": 0.6, "DMRR": 0.4}

    # Manual override FORCE_DRAINING -> AUTO restores fallback weights (not zeroed)
    snap_drain = bridge.set_manual_override(
        ManualRoutingOverride.FORCE_DRAINING, reason="ops_pause", as_of_ts=now_ms + 1000
    )
    assert snap_drain.active_strategies == ()
    assert all(w == 0.0 for w in snap_drain.weights.values())

    snap_auto = bridge.set_manual_override(
        ManualRoutingOverride.AUTO, reason="ops_resume", as_of_ts=now_ms + 2000
    )
    assert snap_auto.active_strategies == ("RBOT", "DMRR")
    assert snap_auto.weights == {"RBOT": 0.6, "DMRR": 0.4}

    # Degrading one strategy renormalizes the remaining fallback strategy; clearing restores fallback weights
    snap_deg = bridge.set_degraded_strategies(["DMRR"], as_of_ts=now_ms + 3000)
    assert snap_deg is not None
    assert snap_deg.active_strategies == ("RBOT",)
    assert snap_deg.weights["DMRR"] == 0.0
    assert snap_deg.weights["RBOT"] == pytest.approx(1.0)

    snap_rec = bridge.set_degraded_strategies([], as_of_ts=now_ms + 4000)
    assert snap_rec is not None
    assert snap_rec.active_strategies == ("RBOT", "DMRR")
    assert snap_rec.weights == {"RBOT": 0.6, "DMRR": 0.4}
