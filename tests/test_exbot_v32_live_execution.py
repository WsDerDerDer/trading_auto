# -*- coding: utf-8 -*-
"""Comprehensive v3.2 live execution layer unit tests."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import yaml

from exbot.account_context import AccountContext
from exbot.intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.planner import make_strategy_client_id, parse_strategy_from_client_id
from exbot.regime_bridge import (
    LiveRegimeRouterBridge,
    ManualRoutingOverride,
    canonical_strategy_id,
)
from exbot.risk import AccountRiskPolicy, RiskCheckContext, RiskGuard
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from types import SimpleNamespace
from exbot.store import IntentRecord, IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.supervisor import MultiAccountSupervisor
from exbot.telegram import TelegramBotController, TelegramConfig
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.models import MarginMode, MarketPrecision, OrderResult, OrderStatus, Position, Side
from routing.dynamic_leverage import DynamicLeverageController
from routing.types import ALL_STRATEGY_IDS, AllocationDecision, RegimeState, StrategyLifecycle
from strategies.macro_regime_gate import DailyBar


def _soxl_precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
        min_amount=Decimal("0.01"),
    )


def _make_policy(*, allow_live: bool = False) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("200"),
        max_daily_loss_quote=Decimal("300"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
        allow_live=allow_live,
    )


def _make_intent(
    intent_id: str = "v32_int_1",
    *,
    direction: TradeDirection = TradeDirection.LONG,
    entry: Decimal = Decimal("40.00"),
    sl: Decimal = Decimal("38.00"),
    tp: Decimal = Decimal("44.00"),
    dry_run: bool = True,
    strategy_id: str = "RBOT",
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=direction,
        execution_mode=ExecutionMode.MARKET,
        entry_price=entry,
        stop_loss=sl,
        take_profits=(TakeProfitTarget(price=tp, ratio=Decimal("1")),),
        risk_budget_quote=Decimal("50"),
        max_notional_quote=Decimal("500"),
        leverage=Decimal("2"),
        dry_run=dry_run,
        account_id="acc_sc",
        strategy_id=strategy_id,
    )


def _sample_daily_bars(n: int = 30) -> List[DailyBar]:
    out: List[DailyBar] = []
    px = 30.0
    for i in range(n):
        px *= 1.005 if i % 2 == 0 else 0.996
        out.append(
            DailyBar(
                bar_date=date(2026, 1, 1) + timedelta(days=i),
                open=px * 0.99,
                high=px * 1.01,
                low=px * 0.98,
                close=px,
                volume=1_000_000.0,
            )
        )
    return out


class _StubRouter:
    def __init__(self, regime: RegimeState = RegimeState.NORMAL) -> None:
        self.regime = regime
        self.eval_calls = 0

    def evaluate(self, ts: int) -> AllocationDecision:
        self.eval_calls += 1
        probs = (
            {"NORMAL": 0.15, "BEAR_CRASH": 0.85}
            if self.regime == RegimeState.BEAR_CRASH
            else {"NORMAL": 0.88, "BEAR_CRASH": 0.12}
        )
        return AllocationDecision(
            as_of_ts=ts,
            regime=self.regime,
            active_strategies=("RBOT", "BBSS") if self.regime == RegimeState.BEAR_CRASH else ("RBOT", "DMRR"),
            weights={},
            regime_probs=probs,
            reason="stub_hmm",
        )


# ---------------------------------------------------------------------------
# 1. PersistentVirtualLedger tests
# ---------------------------------------------------------------------------


def test_virtual_ledger_persistence_e_drain_and_reconcile(tmp_path: Path) -> None:
    state_file = tmp_path / "vledger.json"
    ledger = PersistentVirtualLedger(state_path=state_file, account_id="acc_sc")

    ledger.record_fill(
        "RBOT",
        signed_qty=Decimal("10"),
        price=Decimal("40"),
        leverage=Decimal("2"),
        hard_sl=Decimal("37"),
        tp1_price=Decimal("44"),
        intent_id="i_rbot",
        ts_ms=1_000,
    )
    ledger.record_fill(
        "DMRR",
        signed_qty=Decimal("-5"),
        price=Decimal("42"),
        leverage=Decimal("2"),
        hard_sl=Decimal("45"),
        intent_id="i_dmrr",
        ts_ms=2_000,
    )
    ledger.set_lifecycle("DMRR", StrategyLifecycle.DRAINING)

    # Atomic JSON reload check
    reloaded = PersistentVirtualLedger(state_path=state_file, account_id="acc_sc")
    assert reloaded.get_position("RBOT").qty == Decimal("10")
    assert reloaded.get_position("DMRR").qty == Decimal("-5")
    assert reloaded.get_position("DMRR").lifecycle == StrategyLifecycle.DRAINING

    # E_drain for DMRR (short 5 @ 42, mark=44 -> U = -10, IM = 5*44/2 = 110 -> E_drain = 120)
    e_drain = reloaded.compute_e_drain(Decimal("44"))
    assert e_drain == Decimal("120")
    assert reloaded.available_equity_for_active(Decimal("1000"), Decimal("44")) == Decimal("880")
    assert reloaded.gross_notional(Decimal("44")) == Decimal("660")

    # Opposite direction detection
    assert reloaded.has_opposite_direction_position("BBSS", TradeDirection.LONG) is True
    assert reloaded.has_opposite_direction_position("BBSS", TradeDirection.SHORT) is True
    assert reloaded.has_opposite_direction_position("DMRR", TradeDirection.SHORT) is True

    # Hedge Mode reconciliation: exact match -> ok=True, auto_paused=False
    exch_pos_ok = [
        Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("10"), entry_price=Decimal("40")),
        Position(symbol="SOXL/USDT:USDT", side="short", contracts=Decimal("5"), entry_price=Decimal("42")),
    ]
    rep_ok = reloaded.reconcile_with_exchange(exch_pos_ok, hedge_mode=True, amount_step=Decimal("0.01"))
    assert rep_ok.ok is True
    assert rep_ok.auto_paused is False

    # Hedge Mode drift > amount_step -> ok=False, auto_paused=True
    exch_pos_drift = [
        Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("9.50"), entry_price=Decimal("40")),
        Position(symbol="SOXL/USDT:USDT", side="short", contracts=Decimal("5"), entry_price=Decimal("42")),
    ]
    rep_drift = reloaded.reconcile_with_exchange(exch_pos_drift, hedge_mode=True, amount_step=Decimal("0.01"))
    assert rep_drift.ok is False
    assert rep_drift.auto_paused is True
    assert rep_drift.long_drift == Decimal("0.50")

    # One-Way Mode net reconciliation: virtual net = +5 vs exchange net = +5 -> ok=True
    exch_oneway_ok = [
        Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("5"), entry_price=Decimal("40")),
    ]
    rep_ow_ok = reloaded.reconcile_with_exchange(exch_oneway_ok, hedge_mode=False, amount_step=Decimal("0.01"))
    assert rep_ow_ok.ok is True
    assert rep_ow_ok.auto_paused is False

    # One-Way Mode drift -> ok=False, auto_paused=True
    exch_oneway_bad = [
        Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("4.80"), entry_price=Decimal("40")),
    ]
    rep_ow_bad = reloaded.reconcile_with_exchange(exch_oneway_bad, hedge_mode=False, amount_step=Decimal("0.01"))
    assert rep_ow_bad.ok is False
    assert rep_ow_bad.auto_paused is True


# ---------------------------------------------------------------------------
# 2. LiveRegimeRouterBridge tests
# ---------------------------------------------------------------------------


def test_regime_bridge_idempotent_refresh_override_and_g5(tmp_path: Path) -> None:
    snap_file = tmp_path / "regime_snap.json"
    stub = _StubRouter(RegimeState.NORMAL)
    bridge = LiveRegimeRouterBridge(router=stub, snapshot_path=snap_file)

    ts_day1_a = int(datetime(2026, 6, 1, 0, 5, tzinfo=timezone.utc).timestamp() * 1000)
    ts_day1_b = int(datetime(2026, 6, 1, 14, 30, tzinfo=timezone.utc).timestamp() * 1000)
    ts_day2 = int(datetime(2026, 6, 2, 0, 1, tzinfo=timezone.utc).timestamp() * 1000)

    s1 = bridge.refresh_if_due(ts_day1_a)
    s1_again = bridge.refresh_if_due(ts_day1_b)
    assert stub.eval_calls == 1  # idempotent on same UTC day
    assert s1.regime == RegimeState.NORMAL
    assert s1_again == s1
    assert bridge.is_strategy_allowed_new_entry("RBOT") is True
    assert bridge.is_strategy_allowed_new_entry("DMRR") is False
    assert s1.weights["RBOT"] == pytest.approx(0.50)
    assert s1.weights["RBOT"] != 1.0
    assert bridge.is_strategy_allowed_new_entry("BBSS") is False
    assert bridge.weight_for_strategy("RBOT") == 0.5

    # Next UTC day switches to BEAR_CRASH
    stub.regime = RegimeState.BEAR_CRASH
    s2 = bridge.refresh_if_due(ts_day2)
    assert stub.eval_calls == 2
    assert s2.regime == RegimeState.BEAR_CRASH
    assert bridge.is_strategy_allowed_new_entry("BBSS") is True
    assert bridge.is_strategy_allowed_new_entry("DMRR") is False

    # Gate G5 sync to virtual ledger: open DMRR becomes DRAINING (never force-closed), flat BBSS ACTIVE
    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl.json")
    ledger.record_fill("DMRR", signed_qty=Decimal("5"), price=Decimal("40"), hard_sl=Decimal("38"))
    lcs = bridge.sync_lifecycles_to_ledger(ledger)
    assert lcs["RBOT"] == StrategyLifecycle.ACTIVE
    assert lcs["BBSS"] == StrategyLifecycle.ACTIVE
    assert lcs["DMRR"] == StrategyLifecycle.DRAINING
    assert ledger.get_position("DMRR").hard_sl == Decimal("38")  # untouched!

    # Manual FORCE_DRAINING blocks all new entries
    bridge.set_manual_override(ManualRoutingOverride.FORCE_DRAINING, reason="test")
    assert bridge.is_strategy_allowed_new_entry("RBOT") is False
    lcs2 = bridge.sync_lifecycles_to_ledger(ledger)
    assert lcs2["DMRR"] == StrategyLifecycle.DRAINING
    assert lcs2["RBOT"] == StrategyLifecycle.OFF

    # Reload persisted snapshot
    reloaded = LiveRegimeRouterBridge(router=stub, snapshot_path=snap_file)
    assert reloaded.manual_override == ManualRoutingOverride.FORCE_DRAINING
    assert reloaded.snapshot is not None
    assert reloaded.snapshot.regime == RegimeState.BEAR_CRASH


# ---------------------------------------------------------------------------
# 3. planner.py & risk.py tests
# ---------------------------------------------------------------------------


def test_strategy_client_id_round_trip_and_length() -> None:
    cid = make_strategy_client_id("sc32", "Dual_Mode_Regime_Router", "stop_loss", "dmrr_2026_12_09_bar", seq=2)
    assert len(cid) <= 32
    assert cid.isascii()
    assert parse_strategy_from_client_id(cid) == "DMRR"

    cid2 = make_strategy_client_id("sc32", "RBOT", "entry", "rbot_intent_99", seq=0)
    assert len(cid2) <= 32
    assert parse_strategy_from_client_id(cid2) == "RBOT"


def test_risk_guard_virtual_subledger_concurrency() -> None:
    guard = RiskGuard(_make_policy(allow_live=False))
    intent = _make_intent("i_conc", dry_run=True)
    prec = _soxl_precision()

    ctx_block = RiskCheckContext(
        daily_realized_pnl=Decimal("0"),
        open_positions_count=1,
        market_precision=prec,
        reference_price=Decimal("40"),
        active_symbols_for_account=frozenset({"SOXL/USDT:USDT"}),
        hedge_mode=False,
        allow_virtual_subledger_concurrency=False,
    )
    assert guard.validate(intent, ctx_block).approved is False

    ctx_allow = RiskCheckContext(
        daily_realized_pnl=Decimal("0"),
        open_positions_count=1,
        market_precision=prec,
        reference_price=Decimal("40"),
        active_symbols_for_account=frozenset({"SOXL/USDT:USDT"}),
        hedge_mode=False,
        allow_virtual_subledger_concurrency=True,
    )
    assert guard.validate(intent, ctx_allow).approved is True


# ---------------------------------------------------------------------------
# 4. runner.py shadow_mode & Stop-Limit 80bp failsafe tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runner_shadow_mode_blocks_live_and_writes_jsonl(tmp_path: Path) -> None:
    assert RunnerConfig().shadow_mode is True

    audit_path = tmp_path / "shadow_audit.jsonl"

    class _FakeLiveBackend:
        placed = 0

        async def place_order(self, order: Any) -> OrderResult:
            self.placed += 1
            raise AssertionError("shadow_mode=True must NEVER place a live order!")

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            raise AssertionError("unexpected cancel")

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            raise AssertionError("unexpected fetch")

    backend = _FakeLiveBackend()
    runner = ExecutionRunner(
        policy=_make_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=True,
            shadow_audit_path=str(audit_path),
        ),
    )
    live_intent = _make_intent("i_shadow_block", dry_run=False)
    rec = await runner.submit_intent(
        live_intent,
        precision=_soxl_precision(),
        reference_price=Decimal("40"),
        equity_quote=Decimal("1000"),
    )
    assert rec.status == IntentStatus.REJECTED
    assert backend.placed == 0
    assert audit_path.exists()
    lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["event"] == "shadow_mode_intercepted"
    assert lines[0]["intent_id"] == "i_shadow_block"



class _FakeLiveSimBackend:
    """Non-DryRunBackend live simulator for testing live-gated failsafe paths."""

    def __init__(self) -> None:
        self._inner = DryRunBackend(fill_entries_immediately=True)
        self.orders = self._inner.orders
        self.placed_log = self._inner.placed_log

    def set_price(self, symbol: str, price: Decimal) -> None:
        self._inner.set_price(symbol, price)

    def simulate_fill(self, order_id: str, fill_price: Decimal | None = None) -> OrderResult:
        return self._inner.simulate_fill(order_id, fill_price)

    async def fetch_balance(self, currency: str | None = None) -> Dict[str, Any]:
        from exexec.models import Balance

        return {"USDT": Balance(currency="USDT", free=Decimal("1000"), used=Decimal("0"), total=Decimal("1000"))}

    async def fetch_ticker(self, symbol: str) -> Any:
        return await self._inner.fetch_ticker(symbol)

    async def place_order(self, order: Any) -> OrderResult:
        return await self._inner.place_order(order)

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        return await self._inner.cancel_order(order_id, symbol)

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        return await self._inner.fetch_order(order_id, symbol)

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        client_id: str | None = None,
        position_side: str | None = None,
    ) -> OrderResult:
        return await self._inner.close_position_market(
            symbol, side, qty, client_id=client_id, position_side=position_side
        )


@pytest.mark.asyncio
async def test_runner_stop_limit_80bp_failsafe_triggers_emergency_market() -> None:
    backend = _FakeLiveSimBackend()
    backend.set_price("SOXL/USDT:USDT", Decimal("40.00"))
    runner = ExecutionRunner(
        policy=_make_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=False,
            stop_limit_failsafe_pct=Decimal("0.008"),
        ),
    )
    intent = _make_intent(
        "i_fs_long",
        direction=TradeDirection.LONG,
        entry=Decimal("40.00"),
        sl=Decimal("38.00"),
        tp=Decimal("45.00"),
        dry_run=False,
    )
    rec = await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("40.00"),
        equity_quote=Decimal("1000"),
    )
    assert rec.status == IntentStatus.ACTIVE
    assert rec.stop_order_id is not None

    # 1. Price at 37.80 (only 52bp below 38.00 < 80bp): must NOT trigger failsafe
    backend.set_price("SOXL/USDT:USDT", Decimal("37.80"))
    rec_mid = await runner.reconcile_intent(rec.intent_id, precision=_soxl_precision())
    assert rec_mid.status == IntentStatus.ACTIVE

    # 2. Price at 37.65 (> 80bp below 38.00 = 37.696): MUST cancel SL & trigger reduce_only market close
    backend.set_price("SOXL/USDT:USDT", Decimal("37.65"))
    rec_closed = await runner.reconcile_intent(rec.intent_id, precision=_soxl_precision())
    assert rec_closed.status == IntentStatus.CLOSED
    events = [ev["event_type"] for ev in runner.store.list_events(rec.intent_id)]
    assert "sl_failsafe_market_triggered" in events
    # Verify stop order was canceled and emergency_close market order was placed with reduce_only=True
    assert backend.orders[rec.stop_order_id].status == OrderStatus.CANCELED
    assert any(o.role == "emergency_close" and o.reduce_only and o.order_type == "market" for o in backend.placed_log)


# ---------------------------------------------------------------------------
# 5. StrategyScanner v3.2 integration tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_strategy_scanner_regime_gate_and_oneway_conflict(tmp_path: Path) -> None:
    stub = _StubRouter(RegimeState.BEAR_CRASH)
    bridge = LiveRegimeRouterBridge(router=stub, snapshot_path=tmp_path / "rb.json")
    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl.json")

    runner = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False),
        hedge_mode=False,
    )

    # DMRR is blocked in BEAR_CRASH
    sc_dmrr = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Dual_Mode_Regime_Router",
            strategy_id="DMRR",
            account_id="acc_sc",
            symbol="SOXL/USDT:USDT",
            live=False,
        ),
        regime_bridge=bridge,
        virtual_ledger=ledger,
    )
    now_ms = int(datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    res_blocked = await sc_dmrr.scan_and_submit(runner, now_ms=now_ms)
    assert res_blocked.status == "regime_blocked"


# ---------------------------------------------------------------------------
# 6. Supervisor & Telegram v3.2 control plane tests
# ---------------------------------------------------------------------------


class _FakeNotifier:
    def __init__(self) -> None:
        self.sent: List[str] = []

    async def send_text(self, text: str, *, chat_id: str | None = None, reply_markup: Any = None) -> None:
        self.sent.append(text)


@pytest.mark.asyncio
async def test_supervisor_and_telegram_v32_commands(tmp_path: Path) -> None:
    stub = _StubRouter(RegimeState.NORMAL)
    bridge = LiveRegimeRouterBridge(router=stub, snapshot_path=tmp_path / "rb.json")
    now_ms = int(datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    bridge.refresh_if_due(now_ms)

    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl.json")
    ledger.record_fill("RBOT", signed_qty=Decimal("8"), price=Decimal("40"), hard_sl=Decimal("37"))

    lev_ctrl = DynamicLeverageController(_sample_daily_bars(), initial_peak_equity=1000.0)
    lev_ctrl.evaluate(now_ms, total_equity=700.0)  # CAUTION 30% DD (>= default 28% dd_caution_enter_pct)

    runner = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
        account_id="acc_sc",
        regime_bridge=bridge,
        virtual_ledger=ledger,
        leverage_controller=lev_ctrl,
    )
    ctx = AccountContext(
        account_id="acc_sc",
        exchange="binance",
        environment="sandbox",
        runner=runner,
    )
    sup = MultiAccountSupervisor(
        contexts={"acc_sc": ctx},
        regime_bridge=bridge,
        virtual_ledger=ledger,
        leverage_controller=lev_ctrl,
    )

    # Supervisor unified circuit breakers
    res_d = sup.force_draining_all(reason="ops_test")
    assert res_d["manual_override"] == "FORCE_DRAINING"
    assert ledger.get_position("RBOT").lifecycle == StrategyLifecycle.DRAINING
    assert ledger.get_position("RBOT").hard_sl == Decimal("37")

    res_o = sup.force_off_all(reason="ops_off")
    assert res_o["manual_override"] == "FORCE_OFF"

    res_a = sup.restore_auto_routing(reason="ops_auto")
    assert res_a["manual_override"] == "AUTO"
    assert ledger.get_position("RBOT").lifecycle == StrategyLifecycle.ACTIVE

    # Telegram controller tests (/regime, /drain, /auto_route, /status + unauthorized user check)
    tg_cfg = TelegramConfig(
        bot_token="12345:test_token",
        chat_id="1001",
        allowed_chat_ids=("1001",),
        allowed_user_ids={9001},
    )
    notifier = _FakeNotifier()
    ctrl = TelegramBotController(tg_cfg, notifier=notifier)

    # Unauthorized user blocked on /drain
    unauth = await ctrl.handle_command(sup, "1001", "/drain", user_id=9999)
    assert unauth is None

    # Authorized /regime
    rep_reg = await ctrl.handle_command(sup, "1001", "/regime", user_id=9001)
    assert rep_reg is not None
    assert "NORMAL" in rep_reg
    assert "alpha_t" in rep_reg
    assert "CAUTION" in rep_reg
    assert "RBOT:" in rep_reg

    # Authorized /drain
    rep_drain = await ctrl.handle_command(sup, "1001", "/drain", user_id=9001)
    assert rep_drain is not None
    assert "FORCE_DRAINING" in rep_drain
    assert bridge.manual_override == ManualRoutingOverride.FORCE_DRAINING

    # Authorized /auto_route
    rep_auto = await ctrl.handle_command(sup, "1001", "/auto_route", user_id=9001)
    assert rep_auto is not None
    assert "AUTO" in rep_auto
    assert bridge.manual_override == ManualRoutingOverride.AUTO

    # Single-runner /status shows [SHADOW], HMM, alpha_t, dynamic leverage, virtual ledger
    rep_status = await ctrl.handle_command(runner, "1001", "/status", user_id=9001)
    assert rep_status is not None
    assert "[SHADOW]" in rep_status
    assert "HMM 路由" in rep_status
    assert "动态杠杆" in rep_status
    assert "虚拟子账本" in rep_status


# ---------------------------------------------------------------------------
# 7. Small-cap YAML config template safety checks
# ---------------------------------------------------------------------------


def test_smallcap_v32_yaml_templates_enforce_safety_redlines() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(
        (root / "configs/examples/btc_eth_joint_single_account_v45.yaml").read_text(encoding="utf-8")
    )
    acc = cfg["accounts"]["btc_eth_joint_prod"]
    assert acc["policy"]["allow_live"] is False
    assert acc["runner"]["confirm_live"] is False
    assert acc["runner"]["shadow_mode"] is True
    assert acc["margin_mode"] == "cross"
    assert acc["hedge_mode"] is True
    assert acc["runner"]["chase_max_slippage_pct"] == "0.0020"
    assert acc["runner"]["stop_limit_slippage_pct"] == "0.0035"
    assert acc["runner"]["stop_limit_failsafe_pct"] == "0.0080"
    assert acc["runner"]["chase_fallback_to_taker"] is False


# ---------------------------------------------------------------------------
# 8. Step 4 Regression & E2E Security Tests (P0-2, P0-3, P0-4, P1-1, P1-2, P1-3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_2_runner_config_confirm_live_still_shadow_mode_and_yaml_loader(tmp_path: Path) -> None:
    """P0-2 & P1-3: RunnerConfig(confirm_live=True).shadow_mode is True 拦截实盘 + YAML 加载恒为 shadow_mode=True."""
    from exbot.live import build_routing_v32_components, runner_config_from_profile
    from exexec.accounts import AccountRegistry

    cfg_implicit = RunnerConfig(confirm_live=True)
    assert cfg_implicit.shadow_mode is True

    class _NoLiveBackend:
        placed = 0

        async def place_order(self, order: Any) -> OrderResult:
            self.placed += 1
            raise AssertionError("confirm_live=True without shadow_mode=False must NEVER place live order")

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            raise AssertionError("unexpected cancel")

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            raise AssertionError("unexpected fetch")

    backend = _NoLiveBackend()
    runner = ExecutionRunner(
        policy=_make_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(confirm_live=True),
    )
    rec = await runner.submit_intent(
        _make_intent("i_confirm_without_shadow_false", dry_run=False),
        precision=_soxl_precision(),
        reference_price=Decimal("40"),
        equity_quote=Decimal("1000"),
    )
    assert rec.status == IntentStatus.REJECTED
    assert "shadow_mode=True" in (rec.reject_reason or "")
    assert backend.placed == 0

    # Verify canonical production YAML & inline v3.2 SOXL routing YAML parsing
    root = Path(__file__).resolve().parents[1]
    reg = AccountRegistry.from_yaml(root / "configs/examples/btc_eth_joint_single_account_v45.yaml")
    prof = reg.get("btc_eth_joint_prod")
    assert prof.hedge_mode is True
    assert prof.allow_virtual_subledger_concurrency is True
    rcfg = runner_config_from_profile(prof, live=True, confirm_live=True)
    assert rcfg.shadow_mode is True
    assert rcfg.confirm_live is False
    assert rcfg.shadow_audit_path == "logs/shadow_audit_btc_eth_joint_v45.jsonl"
    assert rcfg.stop_limit_failsafe_pct == Decimal("0.0080")

    inline_v32_strat = tmp_path / "strategies_v32_inline.yaml"
    inline_v32_strat.write_text(
        yaml.safe_dump(
            {
                "routing_v32": {
                    "enabled": True,
                    "enabled_accounts": ["bn_soxl_smallcap_v32"],
                    "snapshot_path": str(tmp_path / "snap.json"),
                    "virtual_ledger_path": str(tmp_path / "vl.json"),
                    "dynamic_leverage": {
                        "enable_vol_targeting": False,
                        "min_effective_leverage": 0.0,
                    },
                },
                "strategies": [],
            }
        ),
        encoding="utf-8",
    )
    rb, vl, lc = build_routing_v32_components(
        inline_v32_strat,
        account_id="bn_soxl_smallcap_v32",
        symbol="SOXL/USDT:USDT",
    )
    assert rb is not None
    assert vl is not None
    assert lc is not None
    assert lc.config.enable_vol_targeting is False
    assert lc.config.min_effective_leverage == 0.0


@pytest.mark.asyncio
async def test_p0_3_virtual_ledger_e2e_lifecycle_drift_pause_and_planner_client_id(tmp_path: Path) -> None:
    """P0-3: 开仓写账本 -> 制造漂移 -> reconcile_all 自动 pause 阻断新开仓 -> 平仓清账本 + planner 策略级 client_id."""
    from exbot.planner import _build_sl_order, _build_tp_orders, build_execution_plan

    # 1. Planner strategy-scoped client_id verification
    intent_rbot = _make_intent("i_p03_rbot_001", strategy_id="RBOT", dry_run=True)
    risk_ok = RiskGuard(_make_policy(allow_live=False)).validate(
        intent_rbot,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=_soxl_precision(),
            reference_price=Decimal("40.00"),
            equity_quote=Decimal("1000"),
        ),
    )
    assert risk_ok.approved is True
    plan = build_execution_plan(intent_rbot, risk_ok, _soxl_precision(), client_id_prefix="sc32")
    for ord_item in (*plan.entry_orders, plan.stop_loss_order, *plan.take_profit_orders):
        assert ord_item.client_id is not None
        assert len(ord_item.client_id) <= 32
        assert ord_item.client_id.isascii()
        assert parse_strategy_from_client_id(ord_item.client_id) == "RBOT"

    sl_direct = _build_sl_order(intent_rbot, Decimal("10"), Decimal("38"), _soxl_precision(), client_id_prefix="sc32")
    assert sl_direct.client_id is not None and len(sl_direct.client_id) <= 32
    assert parse_strategy_from_client_id(sl_direct.client_id) == "RBOT"
    tps_direct = _build_tp_orders(intent_rbot, Decimal("10"), _soxl_precision(), client_id_prefix="sc32")
    assert tps_direct and tps_direct[0].client_id is not None
    assert parse_strategy_from_client_id(tps_direct[0].client_id) == "RBOT"

    # 2. E2E virtual ledger open -> drift -> auto-pause -> resume -> close clears ledger
    class _DriftDryBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=True)
            self.mock_positions: List[Position] = []

        async def fetch_positions(self, symbol: str | None = None) -> List[Position]:
            return list(self.mock_positions)

    backend = _DriftDryBackend()
    backend.set_price("SOXL/USDT:USDT", Decimal("40.00"))
    vl_path = tmp_path / "vl_e2e.json"
    ledger = PersistentVirtualLedger(state_path=vl_path, account_id="acc_sc", symbol="SOXL/USDT:USDT")
    runner = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
        account_id="acc_sc",
        client_id_prefix="sc32",
        hedge_mode=True,
        virtual_ledger=ledger,
    )

    rec = await runner.submit_intent(
        intent_rbot,
        precision=_soxl_precision(),
        reference_price=Decimal("40.00"),
        equity_quote=Decimal("1000"),
    )
    assert rec.status == IntentStatus.ACTIVE
    assert ledger.get_position("RBOT").is_open is True
    open_qty = ledger.get_position("RBOT").qty
    assert open_qty > Decimal("0")
    assert vl_path.exists()

    # Exchange position drifts from virtual ledger -> reconcile_all must auto-pause runner
    backend.mock_positions = [
        Position(symbol="SOXL/USDT:USDT", side="long", contracts=open_qty - Decimal("1.00"), entry_price=Decimal("40.00"))
    ]
    summary = await runner.reconcile_all(
        precision_by_symbol={"SOXL/USDT:USDT": _soxl_precision()},
        symbols=["SOXL/USDT:USDT"],
    )
    assert runner.paused is True
    assert summary.has_issues is True

    # New entry blocked while paused
    rec_blocked = await runner.submit_intent(
        _make_intent("i_p03_blocked", strategy_id="DMRR", dry_run=True),
        precision=_soxl_precision(),
        reference_price=Decimal("40.00"),
        equity_quote=Decimal("1000"),
    )
    assert rec_blocked.status == IntentStatus.REJECTED

    # Resume and trigger SL fill -> virtual ledger cleared
    runner.resume(reason="test_resume")
    assert rec.stop_order_id is not None
    backend.simulate_fill(rec.stop_order_id, Decimal("38.00"))
    rec_closed = await runner.reconcile_intent(rec.intent_id, precision=_soxl_precision())
    assert rec_closed.status == IntentStatus.CLOSED
    assert ledger.get_position("RBOT").is_open is False
    assert ledger.get_position("RBOT").qty == Decimal("0")


@pytest.mark.asyncio
async def test_p0_4_failsafe_four_safety_guards(tmp_path: Path) -> None:
    """P0-4 四重安全单测:
    (1) 原生止损瞬间成交不重复平仓；
    (2) 撤单失败且止损仍 OPEN 不裸发市价单并自动 pause()；
    (3) shadow_mode=True 仅写 JSONL 审计不发平仓单；
    (4) hedge_mode=True 正确透传 position_side='LONG' 且未完全成交置 CLOSING.
    """
    # --- Guard 1: Native SL fills right as cancel_order fails -> normal SL close, ZERO emergency market close ---
    class _RaceFilledBackend(_FakeLiveSimBackend):
        def __init__(self) -> None:
            super().__init__()
            self.market_closes = 0

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id in self.orders and self.orders[order_id].price == Decimal("37.92"):
                # Simulate SL already filled right before cancel
                self.simulate_fill(order_id, Decimal("37.95"))
                raise RuntimeError("Unknown order sent (already filled)")
            return await super().cancel_order(order_id, symbol)

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, *, client_id: str | None = None, position_side: str | None = None
        ) -> OrderResult:
            self.market_closes += 1
            return await super().close_position_market(symbol, side, qty, client_id=client_id, position_side=position_side)

    b1 = _RaceFilledBackend()
    b1.set_price("SOXL/USDT:USDT", Decimal("40.00"))
    r1 = ExecutionRunner(
        policy=_make_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=b1,
        config=RunnerConfig(confirm_live=True, shadow_mode=False, stop_limit_failsafe_pct=Decimal("0.008")),
    )
    rec1 = await r1.submit_intent(
        _make_intent("i_fs_g1", sl=Decimal("38.00"), dry_run=False),
        precision=_soxl_precision(),
        reference_price=Decimal("40.00"),
        equity_quote=Decimal("1000"),
    )
    b1.set_price("SOXL/USDT:USDT", Decimal("37.50"))
    rec1_after = await r1.reconcile_intent(rec1.intent_id, precision=_soxl_precision())
    assert rec1_after.status == IntentStatus.CLOSED
    assert b1.market_closes == 0
    evs1 = [e["event_type"] for e in r1.store.list_events(rec1.intent_id)]
    assert "stop_loss_filled" in evs1
    assert "sl_failsafe_market_triggered" not in evs1

    # --- Guard 2: cancel_order fails and SL is still OPEN -> pause(), ZERO emergency market close ---
    class _CancelFailOpenBackend(_FakeLiveSimBackend):
        def __init__(self) -> None:
            super().__init__()
            self.market_closes = 0

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            raise RuntimeError("exchange_timeout_on_cancel")

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, *, client_id: str | None = None, position_side: str | None = None
        ) -> OrderResult:
            self.market_closes += 1
            return await super().close_position_market(symbol, side, qty, client_id=client_id, position_side=position_side)

    b2 = _CancelFailOpenBackend()
    b2.set_price("SOXL/USDT:USDT", Decimal("40.00"))
    r2 = ExecutionRunner(
        policy=_make_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=b2,
        config=RunnerConfig(confirm_live=True, shadow_mode=False, stop_limit_failsafe_pct=Decimal("0.008")),
    )
    rec2 = await r2.submit_intent(
        _make_intent("i_fs_g2", sl=Decimal("38.00"), dry_run=False),
        precision=_soxl_precision(),
        reference_price=Decimal("40.00"),
        equity_quote=Decimal("1000"),
    )
    b2.set_price("SOXL/USDT:USDT", Decimal("37.50"))
    rec2_after = await r2.reconcile_intent(rec2.intent_id, precision=_soxl_precision())
    assert rec2_after.status == IntentStatus.ACTIVE
    assert r2.paused is True
    assert b2.market_closes == 0
    evs2 = [e["event_type"] for e in r2.store.list_events(rec2.intent_id)]
    assert "sl_failsafe_cancel_failed_paused" in evs2

    # --- Guard 3: shadow_mode=True -> intercepts failsafe, writes JSONL audit, ZERO cancel/market close ---
    audit_file = tmp_path / "fs_shadow.jsonl"
    b3 = DryRunBackend(fill_entries_immediately=True)
    b3.set_price("SOXL/USDT:USDT", Decimal("40.00"))
    r3 = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=b3,
        config=RunnerConfig(
            confirm_live=False,
            shadow_mode=True,
            shadow_audit_path=str(audit_file),
            stop_limit_failsafe_pct=Decimal("0.008"),
        ),
    )
    rec3 = await r3.submit_intent(
        _make_intent("i_fs_g3", sl=Decimal("38.00"), dry_run=True),
        precision=_soxl_precision(),
        reference_price=Decimal("40.00"),
        equity_quote=Decimal("1000"),
    )
    b3.set_price("SOXL/USDT:USDT", Decimal("37.50"))
    rec3_after = await r3.reconcile_intent(rec3.intent_id, precision=_soxl_precision())
    assert rec3_after.status == IntentStatus.ACTIVE
    assert not any(o.role == "emergency_close" for o in b3.placed_log)
    assert audit_file.exists()
    audit_rows = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(row["event"] == "sl_failsafe_shadow_intercepted" for row in audit_rows)

    # --- Guard 4: hedge_mode=True passes position_side='LONG', and partial/open market order sets CLOSING ---
    class _HedgeOpenCloseBackend(_FakeLiveSimBackend):
        def __init__(self) -> None:
            super().__init__()
            self.captured_position_sides: List[Any] = []

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, *, client_id: str | None = None, position_side: str | None = None
        ) -> OrderResult:
            self.captured_position_sides.append(position_side)
            # Return OPEN (not yet filled) to test CLOSING transition
            oid = f"fs_open_{len(self.orders) + 1}"
            res = OrderResult(
                id=oid,
                client_id=client_id,
                status=OrderStatus.OPEN,
                side=side,
                price=self._inner.simulated_prices.get(symbol),
                amount=qty,
                filled=Decimal("0"),
                remaining=qty,
                avg_price=None,
                timestamp=1_000,
            )
            self.orders[oid] = res
            return res

    b4 = _HedgeOpenCloseBackend()
    b4.set_price("SOXL/USDT:USDT", Decimal("40.00"))
    r4 = ExecutionRunner(
        policy=_make_policy(allow_live=True),
        store=IntentStore(":memory:"),
        backend=b4,
        config=RunnerConfig(confirm_live=True, shadow_mode=False, stop_limit_failsafe_pct=Decimal("0.008")),
        hedge_mode=True,
    )
    rec4 = await r4.submit_intent(
        _make_intent("i_fs_g4", direction=TradeDirection.LONG, sl=Decimal("38.00"), dry_run=False),
        precision=_soxl_precision(),
        reference_price=Decimal("40.00"),
        equity_quote=Decimal("1000"),
    )
    b4.set_price("SOXL/USDT:USDT", Decimal("37.50"))
    rec4_after = await r4.reconcile_intent(rec4.intent_id, precision=_soxl_precision())
    assert b4.captured_position_sides == ["LONG"]
    assert rec4_after.status == IntentStatus.CLOSING


@pytest.mark.asyncio
async def test_p1_1_and_p1_2_daily_bar_refresh_fail_closed_and_alloc_equity(tmp_path: Path) -> None:
    """P1-1 & P1-2: 跨 UTC 00:00 注入新收盘日线刷新 + 无路由器 Fail-Closed + submit_intent 传 alloc_equity."""
    # 1. Fail-Closed when no router / no daily bars
    bridge_empty = LiveRegimeRouterBridge(snapshot_path=tmp_path / "empty_rb.json")
    ts1 = int(datetime(2026, 6, 1, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)
    snap_empty = bridge_empty.refresh_if_due(ts1)
    assert snap_empty.active_strategies == ()
    assert snap_empty.reason == "fail_closed_no_router"
    assert bridge_empty.is_strategy_allowed_new_entry("RBOT") is False
    assert bridge_empty.is_strategy_allowed_new_entry("DMRR") is False

    # 2. Cross-UTC 00:00 daily_bars_provider triggers rebuild & regime refresh
    bars_day1 = _sample_daily_bars(40)
    provider_calls: List[int] = []

    def _provider(ts_ms: int) -> List[DailyBar]:
        provider_calls.append(ts_ms)
        return bars_day1

    bridge_prov = LiveRegimeRouterBridge(
        daily_bars_provider=_provider,
        snapshot_path=tmp_path / "prov_rb.json",
    )
    ts_d1 = int(datetime(2026, 2, 11, 0, 5, tzinfo=timezone.utc).timestamp() * 1000)
    ts_d2 = int(datetime(2026, 2, 12, 0, 5, tzinfo=timezone.utc).timestamp() * 1000)
    s_d1 = bridge_prov.refresh_if_due(ts_d1)
    assert len(provider_calls) == 1
    assert s_d1.active_strategies != ()
    # Same UTC day -> idempotent, provider not called again
    bridge_prov.refresh_if_due(ts_d1 + 3_600_000)
    assert len(provider_calls) == 1
    # Next UTC day -> provider called again with fresh daily bars
    bridge_prov.refresh_if_due(ts_d2)
    assert len(provider_calls) == 2

    # 3. Scanner fails closed with empty bridge
    runner = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False),
    )
    sc = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc_sc",
            symbol="SOXL/USDT:USDT",
            live=False,
        ),
        regime_bridge=bridge_empty,
    )
    res_fc = await sc.scan_and_submit(runner, now_ms=ts1)
    assert res_fc.status == "regime_blocked"


# ---------------------------------------------------------------------------
# 10. v3.2.1 Auto-Bootstrap, 1d Stitching & Non-Breaking Telegram Polish Tests
# ---------------------------------------------------------------------------


def test_v321_load_seed_json_and_stitch_closed_daily_bars(tmp_path: Path) -> None:
    """v3.2.1: TwelveData + 简单列表两种种子格式加载，以及零前视 1d 收盘日线拼接去重。"""
    from exbot.regime_bridge import (
        load_daily_bars_from_seed_json,
        stitch_closed_daily_bars,
    )

    # 1. Missing file safely returns []
    assert load_daily_bars_from_seed_json(tmp_path / "nonexistent.json") == []

    # 2. TwelveData packaged JSON format: payload["klines"]["1d"]
    td_path = tmp_path / "soxl_td_seed.json"
    td_payload = {
        "symbol": "SOXL",
        "klines": {
            "1d": [
                {"datetime": "2026-01-03", "open": "32.0", "high": "33.5", "low": "31.5", "close": "33.0", "volume": "1000"},
                {"datetime": "2026-01-01", "open": "30.0", "high": "31.0", "low": "29.5", "close": "30.5", "volume": "900"},
                {"datetime": "2026-01-02 00:00:00", "open": "30.5", "high": "32.2", "low": "30.1", "close": "32.0", "volume": "1100"},
            ]
        },
    }
    td_path.write_text(json.dumps(td_payload), encoding="utf-8")
    td_bars = load_daily_bars_from_seed_json(td_path)
    assert [b.bar_date for b in td_bars] == [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 3)]
    assert td_bars[1].close == pytest.approx(32.0)

    # 3. Simple list JSON format
    list_path = tmp_path / "simple_seed.json"
    list_payload = [
        {"datetime": "2026-01-01", "open": 30.0, "high": 31.0, "low": 29.5, "close": 30.5, "volume": 900},
        {"datetime": "2026-01-02", "open": 30.5, "high": 32.0, "low": 30.0, "close": 31.8, "volume": 950},
    ]
    list_path.write_text(json.dumps(list_payload), encoding="utf-8")
    simple_bars = load_daily_bars_from_seed_json(list_path)
    assert len(simple_bars) == 2
    assert simple_bars[-1].close == pytest.approx(31.8)

    # 4. stitch_closed_daily_bars: strictly drops bar_date >= utc_today(now_ms) + exchange overrides seed
    now_ms = int(datetime(2026, 1, 5, 10, 30, tzinfo=timezone.utc).timestamp() * 1000)
    ts_jan3 = int(datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts_jan4 = int(datetime(2026, 1, 4, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts_jan5_unclosed = int(datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts_jan6_future = int(datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    exch_rows = [
        [ts_jan3, 32.0, 34.0, 31.5, 33.8, 1500.0],          # overrides seed 2026-01-03 close=33.0 -> 33.8
        [ts_jan4, 33.8, 35.0, 33.0, 34.5, 1600.0],          # closed yesterday -> appended
        [ts_jan5_unclosed, 34.5, 36.0, 34.0, 35.9, 500.0],  # UNCLOSED today -> MUST be dropped!
        [ts_jan6_future, 36.0, 37.0, 35.0, 36.5, 100.0],    # future -> MUST be dropped!
    ]
    stitched = stitch_closed_daily_bars(td_bars, exch_rows, now_ms=now_ms)
    assert [b.bar_date for b in stitched] == [
        date(2026, 1, 1),
        date(2026, 1, 2),
        date(2026, 1, 3),
        date(2026, 1, 4),
    ]
    assert stitched[2].close == pytest.approx(33.8)  # exchange overrode seed
    assert stitched[3].close == pytest.approx(34.5)  # exchange extended seed


@pytest.mark.asyncio
async def test_v321_bootstrap_from_seed_and_exchange_and_startup_helper(tmp_path: Path) -> None:
    """v3.2.1: 足量自举成功 vs 不足量 Fail-Closed + 启动异常降级与 Telegram 提示。"""
    from exbot.live import _bootstrap_regime_bridge_on_startup, build_routing_v32_components

    # Build 265 closed daily bars (2025-01-01 .. 2025-09-22)
    seed_rows = []
    px = 25.0
    for i in range(260):
        d = date(2025, 1, 1) + timedelta(days=i)
        px *= 1.004 if i % 2 == 0 else 0.997
        seed_rows.append(
            {
                "datetime": d.isoformat(),
                "open": round(px * 0.99, 4),
                "high": round(px * 1.01, 4),
                "low": round(px * 0.98, 4),
                "close": round(px, 4),
                "volume": 1_000_000,
            }
        )
    seed_file = tmp_path / "soxl_1d_seed.json"
    seed_file.write_text(json.dumps({"klines": {"1d": seed_rows}}), encoding="utf-8")

    now_ms = int(datetime(2025, 10, 5, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)

    # 1. Insufficient bars -> Fail-Closed with clear last_error
    short_seed = tmp_path / "short_seed.json"
    short_seed.write_text(json.dumps(seed_rows[:50]), encoding="utf-8")
    br_short = LiveRegimeRouterBridge(
        daily_seed_path=short_seed,
        min_history_bars=260,
        snapshot_path=tmp_path / "snap_short.json",
    )
    snap_short = br_short.bootstrap_from_seed_and_exchange((), now_ms=now_ms)
    assert br_short._router is None
    assert snap_short.active_strategies == ()
    assert snap_short.reason == "fail_closed_no_router"
    assert br_short.last_error is not None and "50 < min_history_bars=260" in br_short.last_error

    # Later refresh_if_due receives enough bars -> automatically exits Fail-Closed!
    snap_recovered = br_short.refresh_if_due(now_ms, daily_bars=seed_rows)
    assert br_short._router is not None
    assert br_short.last_error is None
    assert snap_recovered.active_strategies != ()

    # 2. Sufficient seed + exchange 1d bar -> bootstraps cleanly
    br_ok = LiveRegimeRouterBridge(
        daily_seed_path=seed_file,
        min_history_bars=260,
        snapshot_path=tmp_path / "snap_ok.json",
    )
    extra_ts = int(datetime(2025, 10, 4, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    today_ts = int(datetime(2025, 10, 5, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    snap_ok = br_ok.bootstrap_from_seed_and_exchange(
        [
            [extra_ts, 35.0, 36.0, 34.5, 35.5, 2_000_000.0],
            [today_ts, 35.5, 37.0, 35.0, 36.8, 100_000.0],  # unclosed today -> ignored
        ],
        now_ms=now_ms,
    )
    assert br_ok._router is not None
    assert br_ok.last_error is None
    assert len(br_ok._history_bars) == 261
    assert snap_ok.active_strategies != ()

    # 3. build_routing_v32_components injects daily_seed_path & min_history_bars
    rb_cfg, _vl, _lc = build_routing_v32_components(
        {
            "routing_v32": {
                "snapshot_path": str(tmp_path / "rb_cfg.json"),
                "virtual_ledger_path": str(tmp_path / "vl_cfg.json"),
                "daily_seed_path": str(short_seed),
                "min_history_bars": 260,
            }
        }
    )
    assert rb_cfg is not None
    assert rb_cfg.daily_seed_path == short_seed
    assert rb_cfg.min_history_bars == 260

    # 4. _bootstrap_regime_bridge_on_startup gracefully degrades on fetch_ohlcv error & sends TG warning
    events: List[tuple[str, str, Dict[str, Any]]] = []

    class _CapNotifier:
        async def notify(self, event_type: str, title: str, details: Dict[str, Any]) -> None:
            events.append((event_type, title, dict(details)))

    class _FailingBackend:
        async def fetch_ohlcv(self, symbol: str, timeframe: str = "1d", limit: int = 365):
            raise RuntimeError("exchange_timeout")

    await _bootstrap_regime_bridge_on_startup(
        rb_cfg,
        _FailingBackend(),
        "SOXL/USDT:USDT",
        notifier=_CapNotifier(),
        shadow_mode=True,
        now_ms=now_ms,
    )
    assert rb_cfg._router is None
    assert len(events) == 1
    assert events[0][0] == "reconcile_issues"
    assert "Fail-Closed" in events[0][1]
    assert "[SHADOW]" in events[0][1]


@pytest.mark.asyncio
async def test_v321_telegram_notifications_regime_switch_soft_halt_drift_and_failsafe(
    tmp_path: Path,
) -> None:
    """v3.2.1: Regime 切换推送 + 去重 + SOFT_HALT / virtual_ledger_drift / sl_failsafe 告警。"""
    from exbot.telegram import format_notification_message

    captured: List[tuple[str, str, Dict[str, Any]]] = []

    async def _cap_notify(event_type: str, title: str, details: Dict[str, Any]) -> None:
        captured.append((event_type, title, dict(details)))

    class _CapNotifierObj:
        async def notify(self, event_type: str, title: str, details: Dict[str, Any]) -> None:
            await _cap_notify(event_type, title, details)

    # --- A. Regime switch notification + deduplication across scanners ---
    stub = _StubRouter(RegimeState.NORMAL)
    bridge = LiveRegimeRouterBridge(router=stub, snapshot_path=tmp_path / "rb_n.json")
    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl_n.json")
    ledger.record_fill("DMRR", signed_qty=Decimal("5"), price=Decimal("40"), hard_sl=Decimal("38"))
    lev_ctrl = DynamicLeverageController(_sample_daily_bars(30))

    runner = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
        notifier=_CapNotifierObj(),
        regime_bridge=bridge,
        virtual_ledger=ledger,
        leverage_controller=lev_ctrl,
    )

    sc_rbot = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc_sc",
            symbol="SOXL/USDT:USDT",
            live=False,
        ),
        ohlcv_fn=lambda sym, tf, lim: [],
        regime_bridge=bridge,
        virtual_ledger=ledger,
        leverage_controller=lev_ctrl,
        notify_fn=_cap_notify,
    )
    sc_bbss = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Bear_BounceShort_30m",
            strategy_id="BBSS",
            account_id="acc_sc",
            symbol="SOXL/USDT:USDT",
            live=False,
        ),
        ohlcv_fn=lambda sym, tf, lim: [],
        regime_bridge=bridge,
        virtual_ledger=ledger,
        leverage_controller=lev_ctrl,
        notify_fn=_cap_notify,
    )

    d1 = int(datetime(2026, 6, 1, 0, 5, tzinfo=timezone.utc).timestamp() * 1000)
    d2 = int(datetime(2026, 6, 2, 0, 5, tzinfo=timezone.utc).timestamp() * 1000)

    # Day 1: initial refresh triggers ONE regime_refreshed notification (deduped for sc_bbss)
    await sc_rbot.scan_and_submit(runner, now_ms=d1)
    await sc_bbss.scan_and_submit(runner, now_ms=d1 + 60_000)
    day1_evs = [e for e in captured if e[0] == "regime_refreshed"]
    assert len(day1_evs) == 1
    assert "[SHADOW]" in day1_evs[0][1]

    # Day 2: NORMAL -> BEAR_CRASH triggers ONE regime_switched notification with DMRR in DRAINING
    stub.regime = RegimeState.BEAR_CRASH
    await sc_rbot.scan_and_submit(runner, now_ms=d2)
    await sc_bbss.scan_and_submit(runner, now_ms=d2 + 60_000)
    sw_evs = [e for e in captured if e[0] == "regime_switched"]
    assert len(sw_evs) == 1
    assert "NORMAL -> BEAR_CRASH" in sw_evs[0][1]
    assert sw_evs[0][2]["draining_strategies"] == "DMRR"
    assert sw_evs[0][2]["P_BEAR_CRASH"] == "0.8500"
    formatted_sw = format_notification_message(*sw_evs[0])
    assert "🧭 行情状态切换" in formatted_sw

    # --- B. SOFT_HALT alert when drawdown >= 35% ---
    captured.clear()
    lev_ctrl.evaluate(d2, total_equity=1000.0, gross_notional_open=0.0)
    # Build minimal bars so scanner reaches leverage_controller.evaluate with a mocked plan
    class _FakeStrategy:
        def generate_entry(self, ctx, bar, snap):
            return SimpleNamespace(
                side=Side.BUY,
                entry_price=Decimal("40"),
                hard_sl=Decimal("38"),
                tp1_price=Decimal("44"),
                tp2_price=None,
                tp1_frac=Decimal("1"),
                sizing=SimpleNamespace(
                    notional=Decimal("200"),
                    target_leverage=Decimal("2"),
                    risk_quote=Decimal("20"),
                ),
            )

    sc_sh = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            strategy_id="RBOT",
            account_id="acc_sc",
            symbol="SOXL/USDT:USDT",
            live=False,
        ),
        ohlcv_fn=lambda sym, tf, lim: [
            [d2 - 7_200_000, 39.0, 40.5, 38.5, 40.0, 1000.0],
            [d2 - 3_600_000, 40.0, 41.0, 39.5, 40.2, 1100.0],
        ],
        balance_fn=lambda asset: Decimal("550"),  # 45% DD from 1000 peak (>= default 42% dd_soft_halt_enter_pct) -> SOFT_HALT!
        regime_bridge=bridge,
        virtual_ledger=ledger,
        leverage_controller=lev_ctrl,
        notify_fn=_cap_notify,
    )
    sc_sh._factory = lambda feed, **kw: _FakeStrategy()
    res_sh = await sc_sh.scan_and_submit(runner, now_ms=d2 + 120_000)
    # Default OPT_Base dd_soft_halt_mult=0.25 allows 0.25x recovery entry while still emitting alert
    assert res_sh.status == "submitted"
    assert any(e[0] == "soft_halt" and "底仓保护" in e[1] for e in captured)
    sh_evs = [e for e in captured if e[0] == "soft_halt"]
    assert len(sh_evs) == 1
    assert "SOFT_HALT" in sh_evs[0][1]
    assert "🛑 触发回撤软熔断" in format_notification_message(*sh_evs[0])

    # --- C. virtual_ledger_drift alert ---
    captured.clear()

    class _DriftBackend(DryRunBackend):
        async def fetch_positions(self, symbols=None):
            return [
                Position(
                    symbol="SOXL/USDT:USDT",
                    side="long",
                    contracts=Decimal("1.00"),  # virtual ledger has 5.00 -> drift!
                    entry_price=Decimal("40"),
                )
            ]

    runner_drift = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=_DriftBackend(),
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
        notifier=_CapNotifierObj(),
        virtual_ledger=ledger,
    )
    await runner_drift.reconcile_all(
        precision_by_symbol={"SOXL/USDT:USDT": _soxl_precision()},
        symbols=["SOXL/USDT:USDT"],
    )
    assert runner_drift.paused is True
    drift_evs = [e for e in captured if e[0] == "runner_paused" and "漂移" in e[1]]
    assert len(drift_evs) == 1
    assert drift_evs[0][2]["mode"] == "[SHADOW]"
    assert "virtual_ledger_drift" in drift_evs[0][2]["reason"]

    # --- D. sl_failsafe_cancel_failed alert ---
    captured.clear()

    class _FailsafeCancelFailBackend(DryRunBackend):
        async def fetch_order(self, order_id: str, symbol: str):
            return OrderResult(
                id=order_id,
                symbol=symbol,
                side=Side.SELL,
                order_type="stop_limit",
                status=OrderStatus.OPEN,
                amount=Decimal("5"),
                filled=Decimal("0"),
                price=Decimal("37.85"),
            )

        async def cancel_order(self, order_id: str, symbol: str):
            raise RuntimeError("exchange_cancel_rejected")

    store_fs = IntentStore(":memory:")
    fs_backend = _FailsafeCancelFailBackend()
    fs_backend.set_price("SOXL/USDT:USDT", Decimal("40.00"))
    runner_fs = ExecutionRunner(
        policy=_make_policy(allow_live=True),
        store=store_fs,
        backend=fs_backend,
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=False,
            stop_limit_failsafe_pct=Decimal("0.008"),
        ),
        notifier=_CapNotifierObj(),
        virtual_ledger=ledger,
    )
    intent_fs = _make_intent("fs_alert_1", dry_run=False, sl=Decimal("38.00"))
    rec_fs = await runner_fs.submit_intent(
        intent_fs,
        precision=_soxl_precision(),
        reference_price=Decimal("40.00"),
        ts_ms=d2,
        equity_quote=Decimal("1000"),
    )
    rec_fs.status = IntentStatus.ACTIVE
    rec_fs.filled_qty = "5"
    rec_fs.avg_entry_price = "40.00"
    rec_fs.stop_order_id = "sl_open_999"
    store_fs.upsert_intent(rec_fs)

    fs_backend.set_price("SOXL/USDT:USDT", Decimal("37.50"))  # breached 38.00 * (1 - 0.008) = 37.696
    await runner_fs.reconcile_intent(
        rec_fs.intent_id,
        precision=_soxl_precision(),
        ts_ms=d2 + 10_000,
    )
    assert runner_fs.paused is True
    fs_evs = [
        e
        for e in captured
        if e[0] == "runner_paused" and e[2].get("event") == "sl_failsafe_cancel_failed"
    ]
    assert len(fs_evs) == 1
    assert fs_evs[0][2]["mode"] == "[LIVE]"


@pytest.mark.asyncio
async def test_v321_legacy_single_strategy_telegram_non_breaking(tmp_path: Path) -> None:
    """v3.2.1: 老单策略模式 (regime_bridge=None) 下 /status 100% 原样，/regime /drain /auto_route 友好降级不抛异常。"""
    runner_legacy = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False),
    )
    assert runner_legacy.regime_bridge is None
    assert runner_legacy.virtual_ledger is None
    assert runner_legacy.leverage_controller is None

    tg_cfg = TelegramConfig(
        bot_token="12345:test_token",
        chat_id="1001",
        allowed_chat_ids=("1001",),
        allowed_user_ids={9001},
    )
    notifier = _FakeNotifier()
    ctrl = TelegramBotController(tg_cfg, notifier=notifier)

    # 1. /status has ZERO v3.2 decorations ([SHADOW], HMM 路由, 执行模式, etc.)
    rep_status = await ctrl.handle_command(runner_legacy, "1001", "/status", user_id=9001)
    assert rep_status is not None
    assert rep_status.startswith("📊 exbot 状态: RUNNING (运行中)")
    assert "[SHADOW]" not in rep_status
    assert "[LIVE]" not in rep_status
    assert "HMM 路由" not in rep_status
    assert "执行模式" not in rep_status

    # 2. /regime, /drain, /auto_route degrade gracefully on single-strategy runner
    for cmd in ("/regime", "/drain", "/auto_route"):
        rep = await ctrl.handle_command(runner_legacy, "1001", cmd, user_id=9001)
        assert rep is not None
        assert "未启用 v3.2" in rep

    # 3. Also degrade gracefully on MultiAccountSupervisor without v3.2 bridges
    ctx = AccountContext(
        account_id="acc_legacy",
        exchange="binance",
        environment="sandbox",
        runner=runner_legacy,
        risk_guard=runner_legacy.risk_guard,
        symbols=["SOXL/USDT:USDT"],
    )
    sup_legacy = MultiAccountSupervisor(contexts={"acc_legacy": ctx}, store=runner_legacy.store)
    for cmd in ("/regime", "/drain", "/auto_route"):
        rep_m = await ctrl.handle_command(sup_legacy, "1001", cmd, user_id=9001)
        assert rep_m is not None
        assert "未启用 v3.2" in rep_m


def test_routing_v32_enabled_accounts_isolates_legacy_account(tmp_path: Path) -> None:
    """routing_v32.enabled_accounts 仅对白名单账号启用 v3.2，既有单策略账号返回 (None, None, None)。"""
    from exbot.live import build_routing_v32_components

    cfg = {
        "routing_v32": {
            "enabled": True,
            "enabled_accounts": ["bn_soxl_smallcap_v32"],
            "snapshot_path": str(tmp_path / "snap.json"),
            "virtual_ledger_path": str(tmp_path / "vl.json"),
            "daily_seed_path": None,
        }
    }

    # Legacy single-strategy account must stay 100% untouched
    rb_leg, vl_leg, lc_leg = build_routing_v32_components(
        cfg,
        account_id="bn_main_rbot",
        symbol="SOXL/USDT:USDT",
    )
    assert rb_leg is None
    assert vl_leg is None
    assert lc_leg is None

    # Whitelisted v3.2 account gets full components
    rb_v32, vl_v32, lc_v32 = build_routing_v32_components(
        cfg,
        account_id="bn_soxl_smallcap_v32",
        symbol="SOXL/USDT:USDT",
    )
    assert rb_v32 is not None
    assert vl_v32 is not None
    assert lc_v32 is not None
    assert vl_v32.account_id == "bn_soxl_smallcap_v32"

    # Explicit enabled=False disables all accounts
    cfg_disabled = {"routing_v32": {**cfg["routing_v32"], "enabled": False}}
    assert build_routing_v32_components(
        cfg_disabled, account_id="bn_soxl_smallcap_v32"
    ) == (None, None, None)

    # Explicit empty enabled_accounts=[] disables all accounts
    cfg_empty = {"routing_v32": {**cfg["routing_v32"], "enabled_accounts": []}}
    assert build_routing_v32_components(
        cfg_empty, account_id="bn_soxl_smallcap_v32"
    ) == (None, None, None)


def test_routing_v32_multi_v32_accounts_isolate_state_paths(tmp_path: Path) -> None:
    """多个账号同时启用 v3.2 时自动按 account_id 隔离快照与虚拟账本文件路径。"""
    from exbot.live import build_routing_v32_components

    cfg = {
        "routing_v32": {
            "enabled_accounts": ["v32_a", "v32_b"],
            "snapshot_path": str(tmp_path / "regime_snapshot_v32.json"),
            "virtual_ledger_path": str(tmp_path / "virtual_ledger_v32.json"),
            "daily_seed_path": None,
        }
    }
    rb_a, vl_a, _ = build_routing_v32_components(cfg, account_id="v32_a")
    rb_b, vl_b, _ = build_routing_v32_components(cfg, account_id="v32_b")
    assert rb_a is not None and rb_b is not None
    assert vl_a is not None and vl_b is not None
    assert rb_a.snapshot_path != rb_b.snapshot_path
    assert vl_a.state_path != vl_b.state_path
    assert "v32_a" in str(vl_a.state_path)
    assert "v32_b" in str(vl_b.state_path)


def test_routing_v32_default_daily_seed_path_uses_bundled_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """未显式指定 daily_seed_path 时，优先解析仓库内置的 TwelveData 多年快照。"""
    from exbot.live import build_routing_v32_components

    monkeypatch.delenv("TWELVEDATA_BUNDLE_JSON", raising=False)
    cfg = {
        "routing_v32": {
            "enabled_accounts": ["bn_soxl_smallcap_v32"],
            "snapshot_path": str(tmp_path / "snap.json"),
            "virtual_ledger_path": str(tmp_path / "vl.json"),
        }
    }
    rb, _, _ = build_routing_v32_components(cfg, account_id="bn_soxl_smallcap_v32")
    assert rb is not None
    assert rb.daily_seed_path is not None
    seed_path = Path(str(rb.daily_seed_path))
    assert seed_path.name == "soxl_twelvedata_multiyear_snapshot.json"
    assert seed_path.parent.name == "twelvedata_bundle"
    assert seed_path.parent.parent.name == "datasets"
    assert rb.daily_seed_path.is_file()


def test_mixed_legacy_and_v32_supervisor_isolation(tmp_path: Path) -> None:
    """同一 MultiAccountSupervisor 混跑 bn_main_rbot（单策略）与 bn_soxl_smallcap_v32（v3.2）互不干扰。"""
    from exbot.live import build_routing_v32_components
    from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
    from exbot.supervisor import AccountContext, MultiAccountSupervisor

    cfg = {
        "routing_v32": {
            "enabled": True,
            "enabled_accounts": ["bn_soxl_smallcap_v32"],
            "snapshot_path": str(tmp_path / "snap.json"),
            "virtual_ledger_path": str(tmp_path / "vl.json"),
            "daily_seed_path": None,
        }
    }
    rb_leg, vl_leg, lc_leg = build_routing_v32_components(cfg, account_id="bn_main_rbot")
    rb_v32, vl_v32, lc_v32 = build_routing_v32_components(
        cfg, account_id="bn_soxl_smallcap_v32"
    )
    assert rb_leg is None and vl_leg is None and lc_leg is None
    assert rb_v32 is not None and vl_v32 is not None and lc_v32 is not None

    runner_leg = ExecutionRunner(
        policy=_make_policy(),
        store=IntentStore(tmp_path / "intents_leg.db"),
        backend=_FakeLiveSimBackend(),
        config=RunnerConfig(confirm_live=False, shadow_mode=False),
        account_id="bn_main_rbot",
        regime_bridge=rb_leg,
        virtual_ledger=vl_leg,
        leverage_controller=lc_leg,
    )
    runner_v32 = ExecutionRunner(
        policy=_make_policy(),
        store=IntentStore(tmp_path / "intents_v32.db"),
        backend=_FakeLiveSimBackend(),
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
        account_id="bn_soxl_smallcap_v32",
        regime_bridge=rb_v32,
        virtual_ledger=vl_v32,
        leverage_controller=lc_v32,
    )

    sc_leg = StrategyScanner(
        StrategyScannerConfig(
            strategy_id="RBOT_MAIN",
            account_id="bn_main_rbot",
            environment="live",
            strategy_name="Regime_Breakout_OI_Trend",
            symbol="SOXL/USDT:USDT",
        ),
        regime_bridge=runner_leg.regime_bridge,
        virtual_ledger=runner_leg.virtual_ledger,
        leverage_controller=runner_leg.leverage_controller,
    )
    sc_v32 = StrategyScanner(
        StrategyScannerConfig(
            strategy_id="RBOT",
            account_id="bn_soxl_smallcap_v32",
            strategy_name="Regime_Breakout_OI_Trend",
            symbol="SOXL/USDT:USDT",
        ),
        regime_bridge=runner_v32.regime_bridge,
        virtual_ledger=runner_v32.virtual_ledger,
        leverage_controller=runner_v32.leverage_controller,
    )
    assert sc_leg._is_v32_enabled() is False
    assert sc_v32._is_v32_enabled() is True

    sup = MultiAccountSupervisor(
        contexts={
            "bn_main_rbot": AccountContext(
                account_id="bn_main_rbot",
                exchange="binance",
                environment="live",
                runner=runner_leg,
                risk_guard=runner_leg.risk_guard,
                symbols=["SOXL/USDT:USDT"],
            ),
            "bn_soxl_smallcap_v32": AccountContext(
                account_id="bn_soxl_smallcap_v32",
                exchange="binance",
                environment="sandbox",
                runner=runner_v32,
                risk_guard=runner_v32.risk_guard,
                symbols=["SOXL/USDT:USDT"],
            ),
        },
        store=runner_leg.store,
        scanners=[sc_leg, sc_v32],
        regime_bridge=rb_v32,
        virtual_ledger=vl_v32,
        leverage_controller=lc_v32,
    )

    # /drain only affects v3.2 bridge (bridges_updated == 1), legacy account untouched
    res = sup.force_draining_all(reason="test")
    assert res["bridges_updated"] == 1
    assert runner_leg.regime_bridge is None
    assert runner_leg.virtual_ledger is None


@pytest.mark.asyncio
async def test_partial_tp_fill_syncs_closed_qty_and_eliminates_false_position_drift(
    tmp_path: Path,
) -> None:
    """复现线上 1.45 vs 1.02：TP1 部分止盈 0.43 成交后，预期净仓位自动扣减至 1.02，不再误报 position_qty_drift。"""
    db_path = tmp_path / "intents_tp1.db"
    store = IntentStore(db_path)
    intent = _make_intent(intent_id="tp1_drift_fix")

    rec = IntentRecord(
        intent_id=intent.intent_id,
        status=IntentStatus.ACTIVE,
        intent=intent,
        dry_run=False,
        suggested_qty="1.45",
        effective_leverage="2",
        entry_order_id="entry_1",
        stop_order_id="sl_1",
        tp_order_ids=["tp_1", "tp_2"],
        filled_qty="1.45",
        avg_entry_price="30.00",
        account_id="bn_sub_v32",
    )
    store.upsert_intent(rec)

    class _PartialTpBackend(_FakeLiveSimBackend):
        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id == "entry_1":
                return OrderResult(
                    id="entry_1",
                    client_id="c_entry_1",
                    symbol=symbol,
                    side=Side.BUY,
                    order_type="limit",
                    amount=Decimal("1.45"),
                    filled=Decimal("1.45"),
                    remaining=Decimal("0"),
                    price=Decimal("30.00"),
                    avg_price=Decimal("30.00"),
                    status=OrderStatus.CLOSED,
                )
            if order_id == "tp_1":
                return OrderResult(
                    id="tp_1",
                    client_id="c_tp_1",
                    symbol=symbol,
                    side=Side.SELL,
                    order_type="limit",
                    amount=Decimal("0.43"),
                    filled=Decimal("0.43"),
                    remaining=Decimal("0"),
                    price=Decimal("33.00"),
                    avg_price=Decimal("33.00"),
                    status=OrderStatus.CLOSED,
                )
            if order_id == "tp_2":
                return OrderResult(
                    id="tp_2",
                    client_id="c_tp_2",
                    symbol=symbol,
                    side=Side.SELL,
                    order_type="limit",
                    amount=Decimal("1.02"),
                    filled=Decimal("0"),
                    remaining=Decimal("1.02"),
                    price=Decimal("36.00"),
                    avg_price=None,
                    status=OrderStatus.OPEN,
                )
            if order_id == "sl_1":
                return OrderResult(
                    id="sl_1",
                    client_id="c_sl_1",
                    symbol=symbol,
                    side=Side.SELL,
                    order_type="stop_limit",
                    amount=Decimal("1.02"),
                    filled=Decimal("0"),
                    remaining=Decimal("1.02"),
                    price=Decimal("30.05"),
                    stop_price=Decimal("30.05"),
                    status=OrderStatus.OPEN,
                )
            return await super().fetch_order(order_id, symbol)

        async def fetch_positions(self) -> List[Any]:
            return [
                SimpleNamespace(
                    symbol=intent.symbol,
                    side="long",
                    contracts=Decimal("1.02"),
                    entry_price=Decimal("30.00"),
                )
            ]

    backend = _PartialTpBackend()
    runner = ExecutionRunner(
        policy=_make_policy(),
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=False, shadow_mode=False),
        account_id="bn_sub_v32",
    )

    prec = MarketPrecision(price_tick=Decimal("0.01"), amount_step=Decimal("0.01"), min_notional=Decimal("5"))
    summary = await runner.reconcile_all(
        precision_by_symbol={intent.symbol: prec},
        symbols=[intent.symbol],
    )
    assert summary.orphan_positions == ()

    updated = store.get_intent(intent.intent_id)
    assert updated is not None
    assert updated.filled_qty == "1.45"
    assert updated.closed_qty == "0.43"
    assert updated.remaining_qty == Decimal("1.02")

    orphan_evs = [
        ev
        for ev in store.list_events("__reconcile__", account_id="bn_sub_v32")
        if ev.get("event_type") == "orphan_position_detected"
    ]
    assert orphan_evs == []

    # Verify persistence across DB reopen
    store2 = IntentStore(db_path)
    reloaded = store2.get_intent(intent.intent_id)
    assert reloaded is not None
    assert reloaded.closed_qty == "0.43"
    assert reloaded.remaining_qty == Decimal("1.02")


@pytest.mark.asyncio
async def test_orphan_position_detected_deduplicated_across_ticks_and_restarts(
    tmp_path: Path,
) -> None:
    """外部真实仓位漂移在同一指纹下不每 15s 重复刷写 audit_events，且重启后保持去重；变化或恢复时记录。"""
    db_path = tmp_path / "intents_dedup.db"
    store = IntentStore(db_path)
    intent = _make_intent(intent_id="manual_drift_1")
    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="1.45",
            effective_leverage="2",
            entry_order_id="entry_1",
            stop_order_id="sl_1",
            tp_order_ids=[],
            filled_qty="1.45",
            avg_entry_price="30.00",
            account_id="bn_sub_v32",
        )
    )

    class _DriftBackend(_FakeLiveSimBackend):
        def __init__(self, pos_qty: Decimal) -> None:
            super().__init__()
            self.pos_qty = pos_qty

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id == "entry_1":
                return OrderResult(
                    id="entry_1",
                    client_id="c_entry_1",
                    symbol=symbol,
                    side=Side.BUY,
                    order_type="limit",
                    amount=Decimal("1.45"),
                    filled=Decimal("1.45"),
                    remaining=Decimal("0"),
                    price=Decimal("30.00"),
                    avg_price=Decimal("30.00"),
                    status=OrderStatus.CLOSED,
                )
            return OrderResult(
                id=order_id,
                client_id=f"c_{order_id}",
                symbol=symbol,
                side=Side.SELL,
                order_type="stop_limit",
                amount=Decimal("1.45"),
                filled=Decimal("0"),
                remaining=Decimal("1.45"),
                price=Decimal("28.00"),
                stop_price=Decimal("28.00"),
                status=OrderStatus.OPEN,
            )

        async def fetch_positions(self) -> List[Any]:
            return [
                SimpleNamespace(
                    symbol=intent.symbol,
                    side="long",
                    contracts=self.pos_qty,
                    entry_price=Decimal("30.00"),
                )
            ]

    prec = MarketPrecision(price_tick=Decimal("0.01"), amount_step=Decimal("0.01"), min_notional=Decimal("5"))
    backend = _DriftBackend(Decimal("1.02"))
    runner1 = ExecutionRunner(
        policy=_make_policy(),
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=False, shadow_mode=False),
        account_id="bn_sub_v32",
    )

    # 3 consecutive reconcile ticks with identical 1.02 vs 1.45 drift -> only 1 event recorded
    for _ in range(3):
        s = await runner1.reconcile_all(precision_by_symbol={intent.symbol: prec}, symbols=[intent.symbol])
        assert len(s.orphan_positions) == 1
        assert s.orphan_positions[0]["reason"] == "position_qty_drift"

    def _reconcile_events(st: IntentStore) -> List[Dict[str, Any]]:
        return st.list_events("__reconcile__", account_id="bn_sub_v32")

    det_evs = [e for e in _reconcile_events(store) if e["event_type"] == "orphan_position_detected"]
    assert len(det_evs) == 1

    # Simulate process restart: new IntentStore + new ExecutionRunner on same DB
    store_restarted = IntentStore(db_path)
    runner2 = ExecutionRunner(
        policy=_make_policy(),
        store=store_restarted,
        backend=backend,
        config=RunnerConfig(confirm_live=False, shadow_mode=False),
        account_id="bn_sub_v32",
    )
    for _ in range(2):
        s2 = await runner2.reconcile_all(precision_by_symbol={intent.symbol: prec}, symbols=[intent.symbol])
        assert len(s2.orphan_positions) == 1

    det_evs_after_restart = [
        e for e in _reconcile_events(store_restarted) if e["event_type"] == "orphan_position_detected"
    ]
    assert len(det_evs_after_restart) == 1

    # Drift magnitude changes (1.02 -> 0.80) -> records 2nd detected event
    backend.pos_qty = Decimal("0.80")
    await runner2.reconcile_all(precision_by_symbol={intent.symbol: prec}, symbols=[intent.symbol])
    det_evs_changed = [
        e for e in _reconcile_events(store_restarted) if e["event_type"] == "orphan_position_detected"
    ]
    assert len(det_evs_changed) == 2

    # Drift resolves (0.80 -> 1.45) -> records single orphan_position_resolved event
    backend.pos_qty = Decimal("1.45")
    s_ok = await runner2.reconcile_all(precision_by_symbol={intent.symbol: prec}, symbols=[intent.symbol])
    assert s_ok.orphan_positions == ()
    res_evs = [
        e for e in _reconcile_events(store_restarted) if e["event_type"] == "orphan_position_resolved"
    ]
    assert len(res_evs) == 1


def test_store_migrates_legacy_intents_table_without_closed_qty(tmp_path: Path) -> None:
    """旧版 SQLite 数据库无 closed_qty 列时，IntentStore 自动平滑迁移且默认 closed_qty='0'。"""
    import sqlite3

    db_path = tmp_path / "legacy_no_closed_qty.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE intents (
            intent_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            dry_run INTEGER NOT NULL,
            intent_json TEXT NOT NULL,
            suggested_qty TEXT NOT NULL,
            effective_leverage TEXT NOT NULL,
            entry_order_id TEXT,
            stop_order_id TEXT,
            tp_order_ids_json TEXT NOT NULL DEFAULT '[]',
            filled_qty TEXT NOT NULL DEFAULT '0',
            avg_entry_price TEXT,
            realized_pnl TEXT NOT NULL DEFAULT '0',
            reject_reason TEXT,
            activated_ts_ms INTEGER,
            created_ts_ms INTEGER NOT NULL,
            updated_ts_ms INTEGER NOT NULL,
            client_order_ids_json TEXT NOT NULL DEFAULT '{}',
            entry_order_ids_json TEXT NOT NULL DEFAULT '[]',
            close_order_id TEXT,
            account_id TEXT NOT NULL DEFAULT 'default',
            strategy_id TEXT,
            version INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.commit()
    conn.close()

    store = IntentStore(db_path)
    intent = _make_intent(intent_id="legacy_mig_1")
    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="1.45",
            effective_leverage="2",
            filled_qty="1.45",
            account_id="bn_sub_v32",
        )
    )
    loaded = store.get_intent("legacy_mig_1")
    assert loaded is not None
    assert loaded.closed_qty == "0"
    assert loaded.remaining_qty == Decimal("1.45")


@pytest.mark.asyncio
async def test_telegram_v32_interactive_regime_panel_and_callbacks(tmp_path: Path) -> None:
    """验证中文主菜单紧凑路由条、menu:regime 面板及 action:drain/auto_route 按钮与鉴权。"""
    stub = _StubRouter(RegimeState.NORMAL)
    bridge = LiveRegimeRouterBridge(router=stub, snapshot_path=tmp_path / "rb_ui.json")
    now_ms = int(datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    bridge.refresh_if_due(now_ms)

    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl_ui.json")
    ledger.record_fill("RBOT", signed_qty=Decimal("8"), price=Decimal("40"), hard_sl=Decimal("37"))

    lev_ctrl = DynamicLeverageController(_sample_daily_bars(), initial_peak_equity=1000.0)
    lev_ctrl.evaluate(now_ms, total_equity=840.0)  # CAUTION 16% DD

    runner = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
        account_id="bn_sub_trackc",
        regime_bridge=bridge,
        virtual_ledger=ledger,
        leverage_controller=lev_ctrl,
    )
    ctx = AccountContext(
        account_id="bn_sub_trackc",
        exchange="binance",
        environment="sandbox",
        runner=runner,
    )
    sup = MultiAccountSupervisor(
        contexts={"bn_sub_trackc": ctx},
        regime_bridge=bridge,
        virtual_ledger=ledger,
        leverage_controller=lev_ctrl,
    )

    tg_cfg = TelegramConfig(
        bot_token="12345:test_token",
        chat_id="1001",
        allowed_chat_ids=("1001",),
        allowed_user_ids={9001},
    )
    notifier = _FakeNotifier()
    ctrl = TelegramBotController(tg_cfg, notifier=notifier)

    # 1. Multi-account main menu includes compact v3.2 banner & menu:regime button
    menu_text, menu_markup = ctrl.build_main_menu(sup)
    assert "动态路由" in menu_text
    assert "杠杆" in menu_text
    cb_datas = [
        btn.get("callback_data")
        for row in menu_markup.get("inline_keyboard", [])
        for btn in row
    ]
    assert "menu:regime" in cb_datas

    # Capture edited messages / sent messages via mock notifier methods
    edited: List[tuple[str, Optional[Dict[str, Any]]]] = []
    async def _fake_edit(chat_id: str, message_id: int, text: str, reply_markup: Optional[Dict[str, Any]] = None) -> bool:
        edited.append((text, reply_markup))
        return True
    async def _fake_answer(callback_query_id: str, text: str = "", show_alert: bool = False) -> bool:
        return True
    notifier.edit_message_text = _fake_edit  # type: ignore[attr-defined]
    notifier.answer_callback_query = _fake_answer  # type: ignore[attr-defined]

    # 2. menu:regime callback renders interactive Chinese panel with action:drain
    await ctrl.handle_callback(sup, "1001", 42, "menu:regime", callback_query_id="cb1", user_id=9001)
    assert len(edited) == 1
    reg_text, reg_markup = edited[-1]
    assert "动态路由与杠杆控制" in reg_text
    assert "虚拟子账本" in reg_text
    reg_cbs = [
        btn.get("callback_data")
        for row in (reg_markup or {}).get("inline_keyboard", [])
        for btn in row
    ]
    assert "action:drain" in reg_cbs

    # 3. Unauthorized user blocked on action:drain
    await ctrl.handle_callback(sup, "1001", 42, "action:drain", callback_query_id="cb2", user_id=9999)
    assert bridge.manual_override == ManualRoutingOverride.AUTO

    # 4. Authorized action:drain switches to FORCE_DRAINING and offers action:auto_route
    await ctrl.handle_callback(sup, "1001", 42, "action:drain", callback_query_id="cb3", user_id=9001)
    assert bridge.manual_override == ManualRoutingOverride.FORCE_DRAINING
    drain_text, drain_markup = edited[-1]
    assert "平滑退出" in drain_text
    drain_cbs = [
        btn.get("callback_data")
        for row in (drain_markup or {}).get("inline_keyboard", [])
        for btn in row
    ]
    assert "action:auto_route" in drain_cbs

    # 5. Authorized action:auto_route restores AUTO
    await ctrl.handle_callback(sup, "1001", 42, "action:auto_route", callback_query_id="cb4", user_id=9001)
    assert bridge.manual_override == ManualRoutingOverride.AUTO
    auto_text, _ = edited[-1]
    assert "自动切换" in auto_text

    # 6. Legacy single-strategy supervisor (no v3.2) omits v3.2 banner & menu:regime
    legacy_runner = ExecutionRunner(
        policy=_make_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False),
        account_id="bn_main_rbot",
    )
    legacy_sup = MultiAccountSupervisor(
        contexts={
            "bn_main_rbot": AccountContext(
                account_id="bn_main_rbot",
                exchange="binance",
                environment="sandbox",
                runner=legacy_runner,
            )
        }
    )
    leg_text, leg_markup = ctrl.build_main_menu(legacy_sup)
    assert "动态路由" not in leg_text
    leg_cbs = [
        btn.get("callback_data")
        for row in leg_markup.get("inline_keyboard", [])
        for btn in row
    ]
    assert "menu:regime" not in leg_cbs


def test_opt_base_normal_weight_cap_50pct_and_dmrr_draining(tmp_path: Path) -> None:
    """OPT_Base 防呆回归：NORMAL 严格锁死 RBOT 50%（绝不放大至 100%），DMRR 存量平滑 DRAINING。"""
    from routing.types import REGIME_TARGET_WEIGHTS, WeightMode
    from routing.weight_allocator import WeightAllocator

    assert REGIME_TARGET_WEIGHTS[RegimeState.NORMAL] == {"RBOT": 0.50, "DMRR": 0.00, "BBSS": 0.00}
    assert REGIME_TARGET_WEIGHTS[RegimeState.BEAR_CRASH] == {"RBOT": 0.50, "DMRR": 0.00, "BBSS": 0.50}

    wa = WeightAllocator(mode=WeightMode.ACTIVE_EQUAL)
    w_norm = wa.allocate(("RBOT",), decision_ts=1_700_000_000_000)
    assert w_norm["RBOT"] == pytest.approx(0.50)
    assert w_norm["RBOT"] != 1.0
    assert w_norm["DMRR"] == 0.0

    stub = _StubRouter(RegimeState.NORMAL)
    bridge = LiveRegimeRouterBridge(router=stub, snapshot_path=tmp_path / "rb_opt.json")
    ledger = PersistentVirtualLedger(state_path=tmp_path / "vl_opt.json")
    # Existing DMRR position must enter DRAINING with hard_sl untouched (Gate G5)
    ledger.record_fill("DMRR", signed_qty=Decimal("5"), price=Decimal("40"), hard_sl=Decimal("37"))
    ts_ms = int(datetime(2026, 6, 1, 0, 5, tzinfo=timezone.utc).timestamp() * 1000)
    snap = bridge.refresh_if_due(ts_ms)
    assert snap.active_strategies == ("RBOT",)
    assert snap.weights["RBOT"] == pytest.approx(0.50)
    assert snap.weights["DMRR"] == 0.0
    bridge.sync_lifecycles_to_ledger(ledger, soft_halt=False)
    assert ledger.get_position("DMRR").lifecycle == StrategyLifecycle.DRAINING
    assert ledger.get_position("DMRR").hard_sl == Decimal("37")


def test_runner_config_from_profile_propagates_all_chase_parameters() -> None:
    """验证 runner_config_from_profile 正确透传 chase_interval_sec / chase_max_reprices / chase_min_step_ticks。"""
    from types import SimpleNamespace
    from exbot.live import runner_config_from_profile

    profile = SimpleNamespace(
        sandbox=False,
        runner={
            "shadow_mode": False,
            "chase_enabled": True,
            "chase_interval_sec": 3.5,
            "chase_max_slippage_pct": "0.005",
            "chase_max_reprices": 36,
            "chase_min_step_ticks": 2,
            "chase_fallback_to_taker": False,
        },
    )
    cfg = runner_config_from_profile(profile, live=True, confirm_live=True)  # type: ignore[arg-type]
    assert cfg.chase_enabled is True
    assert cfg.chase_interval_sec == pytest.approx(3.5)
    assert cfg.chase_max_slippage_pct == Decimal("0.005")
    assert cfg.chase_max_reprices == 36
    assert cfg.chase_min_step_ticks == 2
    assert cfg.chase_fallback_to_taker is False
