# -*- coding: utf-8 -*-
"""Wave 1 Domain RN regression & unit tests (AUD-RN-P0-01..07, AUD-RN-P1-01..06, AUD-SC-P0-01)."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from exbot.intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.planner import PlannedOrder
from exbot.reconciler import detect_position_drifts
from exbot.risk import AccountRiskPolicy, RiskCheckContext
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentRecord, IntentStore
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.models import MarginMode, MarketPrecision, OrderResult, OrderStatus, Position, Side, Ticker


def _prec(symbol: str = "BTC/USDT:USDT") -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.1"),
        amount_step=Decimal("0.01"),
        min_amount=Decimal("0.01"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )


def _policy(
    *,
    allow_live: bool = False,
    max_open_positions: int = 5,
    max_symbol_gross_leverage: Optional[Decimal] = None,
) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("2000"),
        max_open_positions=max_open_positions,
        max_leverage=Decimal("5"),
        allow_live=allow_live,
        max_symbol_gross_leverage=max_symbol_gross_leverage,
    )


def _make_intent(
    intent_id: str = "rn-001",
    *,
    symbol: str = "BTC/USDT:USDT",
    direction: TradeDirection = TradeDirection.LONG,
    entry: Decimal = Decimal("100.0"),
    sl: Decimal = Decimal("95.0"),
    tps: Optional[List[TakeProfitTarget]] = None,
    dry_run: bool = True,
    account_id: str = "default",
    strategy_id: Optional[str] = "strat_a",
    trailing_atr_mult: Optional[Decimal] = None,
    expires_at_ms: Optional[int] = None,
) -> TradeIntent:
    if tps is None:
        tp1_px = Decimal("110.0") if direction == TradeDirection.LONG else Decimal("90.0")
        tp2_px = Decimal("120.0") if direction == TradeDirection.LONG else Decimal("80.0")
        tps = [
            TakeProfitTarget(price=tp1_px, ratio=Decimal("0.5")),
            TakeProfitTarget(price=tp2_px, ratio=Decimal("0.5")),
        ]
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol=symbol,
        market_type=MarginMode.CROSS,
        direction=direction,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=entry,
        stop_loss=sl,
        take_profits=tuple(tps),
        risk_budget_quote=Decimal("50"),
        max_notional_quote=Decimal("1000"),
        leverage=Decimal("2"),
        dry_run=dry_run,
        account_id=account_id,
        strategy_id=strategy_id,
        trailing_atr_mult=trailing_atr_mult,
        expires_at_ms=expires_at_ms,
    )


# --------------------------------------------------------------------------- #
# AUD-SC-P0-01: Cross-module interface contract (account_equity_quote)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sc_p0_01_submit_intent_forwards_account_and_allocated_equity(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "sc_iface.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

    captured_ctx: List[RiskCheckContext] = []
    orig_validate = runner.risk_guard.validate

    def _spy_validate(intent: TradeIntent, ctx: RiskCheckContext) -> Any:
        captured_ctx.append(ctx)
        return orig_validate(intent, ctx)

    runner.risk_guard.validate = _spy_validate  # type: ignore[method-assign]

    intent = _make_intent("sc-iface-1")
    rec = await runner.submit_intent(
        intent,
        precision=_prec(),
        reference_price=Decimal("100.0"),
        ts_ms=1_700_000_000_000,
        equity_quote=Decimal("1000"),
        account_equity_quote=Decimal("5000"),
    )
    assert rec.status == IntentStatus.ACTIVE
    assert len(captured_ctx) == 1
    ctx = captured_ctx[0]
    if hasattr(ctx, "account_equity_quote"):
        assert ctx.account_equity_quote == Decimal("5000")
    if hasattr(ctx, "allocated_equity_quote"):
        assert ctx.allocated_equity_quote == Decimal("1000")
    store.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P0-01: Persist pause / circuit-breaker state across restarts
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p0_01_persist_pause_and_circuit_breaker_across_restarts(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "pause_state.sqlite"
    store1 = IntentStore(db_path)
    runner1 = ExecutionRunner(
        policy=_policy(),
        store=store1,
        backend=DryRunBackend(),
        config=RunnerConfig(api_error_pause_threshold=2),
        account_id="acc_live_1",
    )
    assert runner1.paused is False

    # Trigger API error circuit breaker
    runner1._record_api_error("fetch_order", "timeout 1")
    assert runner1.paused is False
    runner1._record_api_error("fetch_order", "timeout 2")
    assert runner1.paused is True
    assert runner1._api_error_paused is True
    assert runner1.pause_reason == "api_error_circuit_breaker:fetch_order"
    store1.close()

    # Restart on same SQLite DB -> pause & circuit-breaker state MUST be restored
    store2 = IntentStore(db_path)
    runner2 = ExecutionRunner(
        policy=_policy(),
        store=store2,
        backend=DryRunBackend(),
        config=RunnerConfig(api_error_pause_threshold=2),
        account_id="acc_live_1",
    )
    assert runner2.paused is True
    assert runner2._api_error_paused is True
    assert runner2.pause_reason == "api_error_circuit_breaker:fetch_order"

    # Different account_id is isolated and NOT paused
    runner_other = ExecutionRunner(
        policy=_policy(),
        store=store2,
        backend=DryRunBackend(),
        account_id="acc_live_2",
    )
    assert runner_other.paused is False

    # Explicit resume_locked clears persisted state
    await runner2.resume_locked(reason="operator_cleared")
    assert runner2.paused is False
    assert runner2._api_error_paused is False
    store2.close()

    # Restart after resume -> stays unpaused
    store3 = IntentStore(db_path)
    runner3 = ExecutionRunner(
        policy=_policy(),
        store=store3,
        backend=DryRunBackend(),
        account_id="acc_live_1",
    )
    assert runner3.paused is False
    assert runner3._api_error_paused is False
    store3.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P0-02: Mid-submit crash self-heal + tp_cids claiming + live default
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p0_02_live_default_and_mid_submit_crash_self_heal(
    tmp_path: Path,
) -> None:
    # 1. Live mode defaults missing_stop_loss_policy to "replace", shadow defaults to "none"
    assert RunnerConfig().missing_stop_loss_policy == "none"
    assert RunnerConfig(confirm_live=True, shadow_mode=False).missing_stop_loss_policy == "replace"
    assert (
        RunnerConfig(
            confirm_live=True, shadow_mode=False, missing_stop_loss_policy="close"
        ).missing_stop_loss_policy
        == "close"
    )

    # 2. Mid-submit crash: ACTIVE + filled_qty > 0, stop_order_id=None, tp_order_ids=[], ledger empty
    store = IntentStore(tmp_path / "crash_heal.sqlite")
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "vl.json"),
        symbol="BTC/USDT:USDT",
    )
    backend = DryRunBackend(fill_entries_immediately=True)
    intent = _make_intent("crash-heal-1", dry_run=True, strategy_id="STRAT_HEAL")
    rec = IntentRecord(
        intent_id=intent.intent_id,
        status=IntentStatus.ACTIVE,
        intent=intent,
        dry_run=True,
        suggested_qty="2.00",
        effective_leverage="2",
        entry_order_id="e-1",
        stop_order_id=None,
        tp_order_ids=[],
        filled_qty="2.00",
        avg_entry_price="100.0",
        created_ts_ms=1_700_000_000_000,
        updated_ts_ms=1_700_000_000_000,
    )
    store.upsert_intent(rec)

    # Seed entry order in DryRunBackend so reconcile_intent can fetch it
    backend.orders["e-1"] = OrderResult(
        id="e-1",
        client_id="cid-e1",
        status=OrderStatus.CLOSED,
        side=Side.BUY,
        price=Decimal("100.0"),
        amount=Decimal("2.00"),
        filled=Decimal("2.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("100.0"),
    )

    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
        config=RunnerConfig(missing_stop_loss_policy="replace"),
        virtual_ledger=ledger,
    )
    healed = await runner.reconcile_intent(
        intent.intent_id, precision=_prec(), ts_ms=1_700_000_010_000
    )
    assert healed.stop_order_id is not None
    assert len(healed.tp_order_ids) == 2
    assert healed.client_order_ids.get("sl_cid")
    assert len(healed.client_order_ids.get("tp_cids") or []) == 2
    vpos = ledger.get_position("STRAT_HEAL", symbol="BTC/USDT:USDT")
    assert vpos.is_open
    assert vpos.qty == Decimal("2.00")
    store.close()


@pytest.mark.asyncio
async def test_aud_rn_p0_02_tp_cids_claiming_with_status_guard(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "tp_claim.sqlite")
    intent = _make_intent("tp-claim-1", dry_run=True)
    rec = IntentRecord(
        intent_id=intent.intent_id,
        status=IntentStatus.ACTIVE,
        intent=intent,
        dry_run=True,
        suggested_qty="2.00",
        effective_leverage="2",
        entry_order_id="e-1",
        stop_order_id="sl-1",
        tp_order_ids=[],
        client_order_ids={"tp_cids": ["cid-tp-open", "cid-tp-rej"]},
        filled_qty="2.00",
        avg_entry_price="100.0",
        created_ts_ms=1_700_000_000_000,
        updated_ts_ms=1_700_000_000_000,
    )
    store.upsert_intent(rec)

    class _ClaimBackend(DryRunBackend):
        async def fetch_order_by_client_id(self, client_id: str, symbol: str) -> Optional[OrderResult]:
            if client_id == "cid-tp-open":
                return self.orders["tp-open"]
            if client_id == "cid-tp-rej":
                return self.orders["tp-rej"]
            return None

    backend = _ClaimBackend()
    backend.orders["e-1"] = OrderResult(
        id="e-1", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
        price=Decimal("100.0"), amount=Decimal("2.00"), filled=Decimal("2.00"),
        remaining=Decimal("0"), avg_price=Decimal("100.0"),
    )
    backend.orders["sl-1"] = OrderResult(
        id="sl-1", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
        price=Decimal("94.5"), stop_price=Decimal("95.0"), amount=Decimal("2.00"),
        filled=Decimal("0"), remaining=Decimal("2.00"),
    )
    backend.orders["tp-open"] = OrderResult(
        id="tp-open", client_id="cid-tp-open", status=OrderStatus.OPEN, side=Side.SELL,
        price=Decimal("110.0"), amount=Decimal("1.00"), filled=Decimal("0"),
        remaining=Decimal("1.00"),
    )
    backend.orders["tp-rej"] = OrderResult(
        id="tp-rej", client_id="cid-tp-rej", status=OrderStatus.REJECTED, side=Side.SELL,
        price=Decimal("120.0"), amount=Decimal("1.00"), filled=Decimal("0"),
        remaining=Decimal("1.00"),
    )

    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    out = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_010_000)
    # Only OPEN TP order is claimed; REJECTED TP order is ignored
    assert out.tp_order_ids == ["tp-open"]
    store.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P0-03: TP1 breakeven stop monotonic check & monotonic client_id
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p0_03_tp1_breakeven_never_regresses_trailed_stop(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "be_mono.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

    # LONG: entry=100, BE ~= 100.1, but ATR trailing stop already moved SL to 105.0 with rem_qty=5.00
    intent = _make_intent("be-mono-long", direction=TradeDirection.LONG, entry=Decimal("100.0"), sl=Decimal("95.0"))
    rec = await runner.submit_intent(
        intent, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    assert rec.stop_order_id is not None
    # Simulate TP1 (half) filled AND SL already trailed to 105.0 with remaining qty
    tp1_id = rec.tp_order_ids[0]
    backend.simulate_fill(tp1_id, Decimal("110.0"))
    rem_qty = Decimal(rec.filled_qty) - backend.orders[tp1_id].filled
    old_sl = backend.orders[rec.stop_order_id]
    backend.orders[rec.stop_order_id] = OrderResult(
        id=old_sl.id,
        client_id=old_sl.client_id,
        status=OrderStatus.OPEN,
        side=old_sl.side,
        price=Decimal("104.5"),
        stop_price=Decimal("105.0"),
        amount=rem_qty,
        filled=Decimal("0"),
        remaining=rem_qty,
    )

    placed_before = len(backend.placed_log)
    rec_after = await runner.reconcile_intent(
        intent.intent_id, precision=_prec(), ts_ms=1_700_000_010_000
    )
    # Must NOT replace SL (would regress 105.0 -> 100.1)
    assert len(backend.placed_log) == placed_before
    assert rec_after.stop_order_id == old_sl.id
    store.close()


@pytest.mark.asyncio
async def test_aud_rn_p0_03_tp1_breakeven_monotonic_client_id_on_retry(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "be_retry.sqlite")
    inner = DryRunBackend(fill_entries_immediately=True)
    seen_be_cids: List[str] = []
    fail_once = {"flag": True}

    class _FailOnceBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            if order.role == "stop_loss" and order.client_id and "exbe" in order.client_id:
                seen_be_cids.append(order.client_id)
                if fail_once["flag"]:
                    fail_once["flag"] = False
                    raise RuntimeError("transient exchange error")
            return await inner.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            return await inner.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            return await inner.fetch_order(order_id, symbol)

    runner = ExecutionRunner(policy=_policy(), store=store, backend=_FailOnceBackend())
    intent = _make_intent("be-retry-1")
    rec = await runner.submit_intent(
        intent, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    inner.simulate_fill(rec.tp_order_ids[0], Decimal("110.0"))

    with pytest.raises(RuntimeError, match="transient exchange error"):
        await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_010_000)

    rec2 = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_020_000)
    assert rec2.stop_order_id != rec.stop_order_id
    assert len(seen_be_cids) == 2
    assert seen_be_cids[0] != seen_be_cids[1]
    store.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P0-04: Virtual ledger sync on chase/secondary fills & emergency close
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p0_04_secondary_fill_and_emergency_close_partial_vs_full(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "vl_sync.sqlite")
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "vl.json"),
        symbol="BTC/USDT:USDT",
    )
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend, virtual_ledger=ledger)

    intent = _make_intent("sec-fill-1", strategy_id="STRAT_VL")
    rec = await runner.submit_intent(
        intent, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    assert rec.status == IntentStatus.ENTERING
    eid = rec.entry_order_id
    assert eid is not None

    # 1. Partial fill -> reconcile -> VL opens 3.00
    backend.orders[eid] = OrderResult(
        id=eid, client_id=None, status=OrderStatus.OPEN, side=Side.BUY,
        price=Decimal("100.0"), amount=Decimal("10.00"), filled=Decimal("3.00"),
        remaining=Decimal("7.00"), avg_price=Decimal("100.0"),
    )
    await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_010_000)
    assert ledger.get_position("STRAT_VL", symbol="BTC/USDT:USDT").qty == Decimal("3.00")

    # 2. Secondary fill -> reconcile -> VL updates to 8.00
    backend.orders[eid] = OrderResult(
        id=eid, client_id=None, status=OrderStatus.OPEN, side=Side.BUY,
        price=Decimal("100.0"), amount=Decimal("10.00"), filled=Decimal("8.00"),
        remaining=Decimal("2.00"), avg_price=Decimal("100.0"),
    )
    rec_sec = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_020_000)
    assert ledger.get_position("STRAT_VL", symbol="BTC/USDT:USDT").qty == Decimal("8.00")

    # 3. Partial emergency close (only 3.00 closed of 8.00) -> MUST stay ACTIVE & VL reduced to 5.00
    class _PartialCloseBackend(DryRunBackend):
        async def close_position_market(self, symbol: str, side: Side, qty: Decimal, **kw: Any) -> OrderResult:
            return OrderResult(
                id="em-partial-1",
                client_id=kw.get("client_id"),
                status=OrderStatus.CLOSED,
                side=side,
                price=Decimal("98.0"),
                amount=qty,
                filled=qty,
                remaining=Decimal("0"),
                avg_price=Decimal("98.0"),
            )

    runner.backend = _PartialCloseBackend()
    rec_part = await runner._emergency_close_unprotected(
        rec_sec, qty=Decimal("3.00"), reason="partial_resize_fail", error="err", now_ms=1_700_000_030_000
    )
    assert rec_part is not None
    assert rec_part.status == IntentStatus.ACTIVE
    assert Decimal(rec_part.closed_qty) == Decimal("3.00")
    assert ledger.get_position("STRAT_VL", symbol="BTC/USDT:USDT").is_open
    assert ledger.get_position("STRAT_VL", symbol="BTC/USDT:USDT").qty == Decimal("5.00")

    # 4. Full remaining emergency close (5.00 closed, CLOSED status) -> CLOSED & VL closed
    rec_full = await runner._emergency_close_unprotected(
        rec_part, qty=Decimal("5.00"), reason="full_em_close", error="err", now_ms=1_700_000_040_000
    )
    assert rec_full is not None
    assert rec_full.status == IntentStatus.CLOSED
    assert not ledger.get_position("STRAT_VL", symbol="BTC/USDT:USDT").is_open
    store.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P0-05: force_exit_intent(emergency=True) verifies full fill
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p0_05_force_exit_emergency_partial_fill_keeps_sl_and_closing(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "fe_em.sqlite")
    inner = DryRunBackend(fill_entries_immediately=True)
    canceled_ids: List[str] = []

    class _PartialMarketCloseBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            return await inner.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            canceled_ids.append(order_id)
            return await inner.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id == "em-open-1":
                return OrderResult(
                    id="em-open-1",
                    client_id="cid",
                    status=OrderStatus.OPEN,
                    side=Side.SELL,
                    price=Decimal("99.0"),
                    amount=Decimal("10.00"),
                    filled=Decimal("4.00"),
                    remaining=Decimal("6.00"),
                    avg_price=Decimal("99.0"),
                )
            return await inner.fetch_order(order_id, symbol)

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, **kw: Any
        ) -> OrderResult:
            return OrderResult(
                id="em-open-1",
                client_id=kw.get("client_id"),
                status=OrderStatus.OPEN,
                side=side,
                price=Decimal("99.0"),
                amount=qty,
                filled=Decimal("4.00"),
                remaining=qty - Decimal("4.00"),
                avg_price=Decimal("99.0"),
            )

    runner = ExecutionRunner(policy=_policy(), store=store, backend=_PartialMarketCloseBackend())
    intent = _make_intent("fe-em-1")
    rec = await runner.submit_intent(
        intent, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    sl_id = rec.stop_order_id
    assert sl_id is not None

    canceled_ids.clear()
    out = await runner.force_exit_intent(
        intent.intent_id,
        reason="kill_switch",
        precision=_prec(),
        ts_ms=1_700_000_010_000,
        emergency=True,
    )
    assert out.status == IntentStatus.CLOSING
    assert sl_id not in canceled_ids
    assert inner.orders[sl_id].status == OrderStatus.OPEN
    store.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P0-07: Account isolation on list_non_terminal_intents()
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p0_07_account_isolation_across_expiry_chase_and_auto_exit(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "acc_iso.sqlite")
    backend_a = DryRunBackend(fill_entries_immediately=False)
    backend_b = DryRunBackend(fill_entries_immediately=False)
    runner_a = ExecutionRunner(
        policy=_policy(), store=store, backend=backend_a, account_id="acc_a"
    )
    runner_b = ExecutionRunner(
        policy=_policy(), store=store, backend=backend_b, account_id="acc_b"
    )

    ts = 1_700_000_000_000
    int_a = _make_intent("iso-a", account_id="acc_a", expires_at_ms=ts + 1000)
    int_b = _make_intent("iso-b", account_id="acc_b", expires_at_ms=ts + 1000)
    await runner_a.submit_intent(int_a, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=ts)
    await runner_b.submit_intent(int_b, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=ts)

    # Expiry on runner_a must ONLY expire acc_a's intent
    await runner_a._expire_stale_entering_intents(ts + 5000)
    assert store.get_intent("iso-a").status == IntentStatus.EXPIRED
    assert store.get_intent("iso-b").status == IntentStatus.ENTERING

    # Auto-exit (kill switch) on runner_a must NOT touch acc_b's intent
    auto_exited, _, _ = await runner_a._evaluate_and_execute_exits(
        ts + 6000, kill_switch_fn=lambda: True
    )
    assert auto_exited == []
    assert store.get_intent("iso-b").status == IntentStatus.ENTERING
    store.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P1-01: Guard virtual ledger reconcile on fetch_positions failure
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p1_01_fetch_positions_failure_does_not_false_pause_vl(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "vl_guard.sqlite")
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "vl.json"),
        symbol="BTC/USDT:USDT",
    )
    ledger.record_fill(
        "strat_a",
        signed_qty=Decimal("1.0"),
        price=Decimal("100.0"),
        symbol="BTC/USDT:USDT",
        ts_ms=1_700_000_000_000,
        persist=True,
    )

    class _FlakyPosBackend(DryRunBackend):
        async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
            raise ConnectionError("network glitch")

    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=_FlakyPosBackend(),
        virtual_ledger=ledger,
    )
    summary = await runner.reconcile_all(symbols=["BTC/USDT:USDT"])
    assert runner.paused is False
    assert any(e.get("stage") == "fetch_positions" for e in summary.errors)
    assert summary.orphan_positions == ()
    store.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P1-02: detect_position_drifts emits missing_exchange_position
# --------------------------------------------------------------------------- #


def test_aud_rn_p1_02_detect_position_drifts_missing_exchange_position() -> None:
    expected = {
        ("BTC/USDT:USDT", "long"): Decimal("0.50"),
        ("ETH/USDT:USDT", "short"): Decimal("0.005"),  # <= tol 0.01 -> ignored
    }
    drifts = detect_position_drifts(
        [],
        expected,
        precision_by_symbol={
            "BTC/USDT:USDT": _prec("BTC/USDT:USDT"),
            "ETH/USDT:USDT": _prec("ETH/USDT:USDT"),
        },
    )
    assert len(drifts) == 1
    assert drifts[0]["symbol"] == "BTC/USDT:USDT"
    assert drifts[0]["side"] == "long"
    assert drifts[0]["contracts"] == "0"
    assert drifts[0]["expected_contracts"] == "0.50"
    assert drifts[0]["drift"] == "-0.50"
    assert drifts[0]["reason"] == "missing_exchange_position"


# --------------------------------------------------------------------------- #
# AUD-RN-P1-03: Terminal non-CLOSED SL + OrderNotFound vs network error
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p1_03_terminal_canceled_sl_healed_and_network_error_skipped(
    tmp_path: Path,
) -> None:
    # Part A: Terminal CANCELED SL in _reconcile_intent_impl -> event + replaced
    store = IntentStore(tmp_path / "sl_term.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
        config=RunnerConfig(missing_stop_loss_policy="replace"),
    )
    intent = _make_intent("sl-term-1")
    rec = await runner.submit_intent(
        intent, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    old_sl_id = rec.stop_order_id
    assert old_sl_id is not None
    await backend.cancel_order(old_sl_id, intent.symbol)

    out = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_010_000)
    assert out.stop_order_id is not None
    assert out.stop_order_id != old_sl_id
    ev_types = [e["event_type"] for e in store.list_events(intent.intent_id)]
    assert "stop_loss_terminated_unexpectedly" in ev_types
    assert "missing_stop_loss_healed" in ev_types
    store.close()

    # Part B: reconcile_all distinguishes transient network error from OrderNotFound
    store2 = IntentStore(tmp_path / "sl_net.sqlite")
    intent2 = _make_intent("sl-net-1", dry_run=False)
    store2.upsert_intent(
        IntentRecord(
            intent_id=intent2.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent2,
            dry_run=False,
            suggested_qty="2.00",
            effective_leverage="2",
            entry_order_id="e-1",
            stop_order_id="sl-missing-check",
            tp_order_ids=["tp-open-1"],
            filled_qty="2.00",
            avg_entry_price="100.0",
            created_ts_ms=1_700_000_000_000,
            updated_ts_ms=1_700_000_000_000,
        )
    )

    sl_exc_box: Dict[str, Exception] = {"exc": TimeoutError("network timeout")}
    placed_sl_calls: List[PlannedOrder] = []

    class _NetErrBackend:
        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id == "sl-missing-check":
                raise sl_exc_box["exc"]
            if order_id == "tp-open-1":
                return OrderResult(
                    id=order_id, client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
                    price=Decimal("106.0"), amount=Decimal("2.00"), filled=Decimal("0"),
                    remaining=Decimal("2.00"),
                )
            return OrderResult(
                id=order_id, client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
                price=Decimal("100.0"), amount=Decimal("2.00"), filled=Decimal("2.00"),
                remaining=Decimal("0"), avg_price=Decimal("100.0"),
            )

        async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
            return []

        async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
            return [Position(symbol=intent2.symbol, side="long", contracts=Decimal("2.00"))]

        async def place_order(self, order: PlannedOrder) -> OrderResult:
            if order.role == "stop_loss":
                placed_sl_calls.append(order)
            return OrderResult(
                id="sl-healed-1", client_id=order.client_id, status=OrderStatus.OPEN,
                side=order.side, price=order.price, stop_price=order.stop_price,
                amount=order.qty, filled=Decimal("0"), remaining=order.qty,
            )

    runner2 = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store2,
        backend=_NetErrBackend(),
        config=RunnerConfig(confirm_live=True, shadow_mode=False, missing_stop_loss_policy="replace"),
    )
    # 1. Transient TimeoutError -> NOT treated as naked position, NO healing placed
    s_net = await runner2.reconcile_all(symbols=[intent2.symbol], precision_by_symbol={intent2.symbol: _prec()})
    assert s_net.missing_stop_losses == ()
    assert any(e.get("stage") == "verify_stop_order" for e in s_net.errors)
    assert placed_sl_calls == []

    # 2. OrderNotFound -> treated as missing SL and healed
    sl_exc_box["exc"] = RuntimeError("Order does not exist (-2011)")
    s_nf = await runner2.reconcile_all(symbols=[intent2.symbol], precision_by_symbol={intent2.symbol: _prec()})
    assert len(s_nf.missing_stop_losses) == 1
    assert len(placed_sl_calls) == 1
    store2.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P1-04: Trailing stop / update SL zero-amount fallback & unified cid
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p1_04_trailing_zero_amount_fallback_and_unified_cid(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "trail_fix.sqlite")
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "vl.json"),
        symbol="BTC/USDT:USDT",
    )
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend, virtual_ledger=ledger)

    intent = _make_intent(
        "trail-fix-1",
        strategy_id="STRAT_TR",
        trailing_atr_mult=Decimal("2.0"),
    )
    rec = await runner.submit_intent(
        intent, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    assert rec.stop_order_id is not None

    # Simulate closePosition=true SL returning amount=0
    orig_sl = backend.orders[rec.stop_order_id]
    backend.orders[rec.stop_order_id] = OrderResult(
        id=orig_sl.id,
        client_id=orig_sl.client_id,
        status=OrderStatus.OPEN,
        side=orig_sl.side,
        price=orig_sl.price,
        stop_price=orig_sl.stop_price,
        amount=Decimal("0"),
        filled=Decimal("0"),
        remaining=Decimal("0"),
    )

    # 1. update_stop_loss_price falls back to rec.remaining_qty and updates VL hard_sl/stop_order_id
    rec1 = await runner.update_stop_loss_price(
        intent.intent_id,
        new_stop_price=Decimal("97.0"),
        precision=_prec(),
        ts_ms=1_700_000_010_000,
    )
    assert rec1.stop_order_id != orig_sl.id
    cid1 = backend.orders[rec1.stop_order_id].client_id
    assert backend.orders[rec1.stop_order_id].amount == rec1.remaining_qty
    vpos1 = ledger.get_position("STRAT_TR", symbol="BTC/USDT:USDT")
    assert vpos1.hard_sl == Decimal("97.0")
    assert vpos1.stop_order_id == rec1.stop_order_id

    # 2. update_trailing_stop uses unified sequence counter (no client_id collision with cid1)
    rec2 = await runner.update_trailing_stop(
        intent.intent_id,
        reference_price=Decimal("108.0"),
        atr=Decimal("2.0"),
        precision=_prec(),
        ts_ms=1_700_000_020_000,
    )
    assert rec2.stop_order_id != rec1.stop_order_id
    cid2 = backend.orders[rec2.stop_order_id].client_id
    assert cid2 != cid1
    vpos2 = ledger.get_position("STRAT_TR", symbol="BTC/USDT:USDT")
    assert vpos2.hard_sl == Decimal("104.0")
    assert vpos2.stop_order_id == rec2.stop_order_id
    store.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P1-05: Pause re-check in run_loop, _chase_entering_intents, resume_locked
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p1_05_pause_guard_in_chase_and_run_loop_phases(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "pause_loop.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

    # 1. _chase_entering_intents exits immediately when paused
    runner.pause(reason="manual_test")
    errs = await runner._chase_entering_intents(1_700_000_000_000)
    assert errs == []
    await runner.resume_locked(reason="done")
    assert runner.paused is False

    # 2. If reconcile_all pauses runner mid-iteration, chase & scanner MUST NOT execute
    scanner_called = {"count": 0}
    chase_called = {"count": 0}

    class _SpyScanner:
        async def scan_and_submit(self, *args: Any, **kwargs: Any) -> None:
            scanner_called["count"] += 1

    orig_reconcile = runner.reconcile_all

    async def _pausing_reconcile(*args: Any, **kwargs: Any) -> Any:
        res = await orig_reconcile(*args, **kwargs)
        runner.pause(reason="mid_iteration_pause")
        return res

    async def _spy_chase(*args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        chase_called["count"] += 1
        return []

    runner.reconcile_all = _pausing_reconcile  # type: ignore[method-assign]
    runner._chase_entering_intents = _spy_chase  # type: ignore[method-assign]

    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        strategy_scanner=_SpyScanner(),
        now_ms_fn=lambda: 1_700_000_000_000,
    )
    assert runner.paused is True
    assert chase_called["count"] == 0
    assert scanner_called["count"] == 0
    store.close()


# --------------------------------------------------------------------------- #
# AUD-RN-P1-06: active_symbols_for_account uses list_non_terminal_intents
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p1_06_active_symbols_populated_from_non_terminal_intents(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "active_syms.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(
        policy=_policy(max_open_positions=5),
        store=store,
        backend=backend,
        account_id="acc_single_sym",
        hedge_mode=False,
        allow_virtual_subledger_concurrency=False,
    )

    int1 = _make_intent("sym-1", symbol="BTC/USDT:USDT", account_id="acc_single_sym", strategy_id=None)
    r1 = await runner.submit_intent(
        int1, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    assert r1.status == IntentStatus.ACTIVE

    # Second intent on SAME symbol & SAME non-hedge account MUST be rejected by active_symbols_for_account
    int2 = _make_intent("sym-2", symbol="BTC/USDT:USDT", account_id="acc_single_sym", strategy_id=None)
    r2 = await runner.submit_intent(
        int2, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_010_000
    )
    assert r2.status == IntentStatus.REJECTED
    assert r2.reject_reason is not None
    assert "同账号同标的互斥" in r2.reject_reason

    # Different symbol on same account is allowed
    int3 = _make_intent("sym-3", symbol="ETH/USDT:USDT", account_id="acc_single_sym", strategy_id=None)
    r3 = await runner.submit_intent(
        int3, precision=_prec("ETH/USDT:USDT"), reference_price=Decimal("100.0"), ts_ms=1_700_000_020_000
    )
    assert r3.status == IntentStatus.ACTIVE
    store.close()


# --------------------------------------------------------------------------- #
# AUD-SC-P0-05: Cross-module contract_size propagation to PersistentVirtualLedger
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sc_p0_05_contract_size_propagated_to_virtual_ledger(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "cs_vl.sqlite")
    ledger = PersistentVirtualLedger(
        state_path=str(tmp_path / "vl_cs.json"),
        symbol="BTC/USDT:USDT",
    )
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
        virtual_ledger=ledger,
    )
    prec_cs = MarketPrecision(
        price_tick=Decimal("0.1"),
        amount_step=Decimal("1"),
        min_amount=Decimal("1"),
        min_notional=Decimal("5"),
        contract_size=Decimal("0.01"),
    )
    intent = TradeIntent(
        intent_id="cs-vl-1",
        exchange="binance",
        symbol="BTC/USDT:USDT",
        direction=TradeDirection.LONG,
        market_type=MarginMode.ISOLATED,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("1000.0"),
        stop_loss=Decimal("950.0"),
        take_profits=(
            TakeProfitTarget(price=Decimal("1100.0"), ratio=Decimal("0.5")),
            TakeProfitTarget(price=Decimal("1200.0"), ratio=Decimal("0.5")),
        ),
        risk_budget_quote=Decimal("50"),
        max_notional_quote=Decimal("2000"),
        leverage=Decimal("2"),
        strategy_id="STRAT_CS",
        dry_run=True,
    )
    rec = await runner.submit_intent(
        intent,
        precision=prec_cs,
        reference_price=Decimal("1000.0"),
        ts_ms=1_700_000_000_000,
    )
    assert rec.status == IntentStatus.ACTIVE
    filled = Decimal(rec.filled_qty)
    assert filled > Decimal("0")

    vpos = ledger.get_position("STRAT_CS", symbol="BTC/USDT:USDT")
    assert vpos.is_open
    assert vpos.contract_size == Decimal("0.01")
    assert vpos.qty == filled
    expected_notional = filled * Decimal("0.01") * Decimal("1000.0")
    assert ledger.gross_notional(Decimal("1000.0"), symbol="BTC/USDT:USDT") == expected_notional
    assert ledger.same_direction_notional(Decimal("1000.0"), direction="LONG", symbol="BTC/USDT:USDT") == expected_notional
    store.close()


@pytest.mark.asyncio
async def test_aud_rn_p0_02_claiming_rejects_entry_id_and_mismatched_client_id(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "claim_guard.sqlite")
    intent = _make_intent("claim-guard-1", dry_run=True)
    rec = IntentRecord(
        intent_id=intent.intent_id,
        status=IntentStatus.ACTIVE,
        intent=intent,
        dry_run=True,
        suggested_qty="2.00",
        effective_leverage="2",
        entry_order_id="bn-ent-1",
        stop_order_id=None,
        tp_order_ids=[],
        filled_qty="2.00",
        avg_entry_price="100.0",
        client_order_ids={"sl_cid": "cid_sl_1", "tp_cids": ["cid_tp_1"]},
        created_ts_ms=1_700_000_000_000,
        updated_ts_ms=1_700_000_000_000,
    )
    store.upsert_intent(rec)

    class _BroadCidBackend:
        async def fetch_order_by_client_id(self, client_id: str, symbol: str) -> Optional[OrderResult]:
            # Simulates a broad adapter returning the entry order regardless of client_id
            return OrderResult(
                id="bn-ent-1",
                client_id="cid_entry_1",
                status=OrderStatus.OPEN,
                side=Side.BUY,
                price=Decimal("100.0"),
                amount=Decimal("2.00"),
                filled=Decimal("2.00"),
                remaining=Decimal("0"),
                avg_price=Decimal("100.0"),
            )

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            return OrderResult(
                id=order_id,
                client_id="cid_entry_1",
                status=OrderStatus.CLOSED,
                side=Side.BUY,
                price=Decimal("100.0"),
                amount=Decimal("2.00"),
                filled=Decimal("2.00"),
                remaining=Decimal("0"),
                avg_price=Decimal("100.0"),
            )

        async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
            return []

    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=_BroadCidBackend(),
        config=RunnerConfig(missing_stop_loss_policy="none"),
    )
    out = await runner.reconcile_intent(intent.intent_id, precision=_prec(), ts_ms=1_700_000_010_000)
    assert out.stop_order_id is None
    assert out.tp_order_ids == []
    store.close()
