# -*- coding: utf-8 -*-
"""exbot 执行护栏、状态持久化、执行编排与 CLI 离线单元测试。"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from exbot import (
    AccountRiskPolicy,
    DryRunBackend,
    ExecutionGuard,
    ExecutionGuardConfig,
    ExecutionMode,
    ExecutionRunner,
    IntentStatus,
    IntentStore,
    MacroEvent,
    RunnerConfig,
    TradeIntent,
    et_to_utc_ms,
    is_us_open_window,
)
from exbot.cli import main as cli_main
from exbot.intent import TakeProfitTarget, TradeDirection
from exexec.models import MarginMode, MarketPrecision, OrderStatus


def _soxl_precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )


def _policy(allow_live: bool = False) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
        allow_live=allow_live,
    )


def _sample_soxl_intent(
    *,
    intent_id: str = "soxl-test-001",
    mode: str = "bracket",
    dry_run: bool = True,
    leverage: str = "2.85",
    expires_at_ms: int | None = None,
) -> TradeIntent:
    raw = {
        "intent_id": intent_id,
        "exchange": "binance",
        "symbol": "SOXL/USDT:USDT",
        "market_type": "cross",
        "direction": "long",
        "execution_mode": mode,
        "entry_price": "30.00",
        "entry_zone": ["29.00", "30.50"] if mode == "dca" else None,
        "stop_loss": "27.50",
        "take_profits": [
            {"price": "33.00", "ratio": "0.5"},
            {"price": "36.00", "ratio": "0.5"},
        ],
        "risk_budget_quote": "250",
        "max_notional_quote": "5000",
        "leverage": leverage,
        "expires_at_ms": expires_at_ms,
        "dry_run": dry_run,
    }
    return TradeIntent.from_dict(raw)


def test_execution_guard_macro_blackout_and_us_open_dst() -> None:
    guard = ExecutionGuard(ExecutionGuardConfig())
    # 2026-07-29 FOMC at 14:00 EDT (summer DST)
    fomc_ts = et_to_utc_ms(2026, 7, 29, 14, 0)
    assert guard.evaluate(fomc_ts).allow_entry is False
    assert guard.evaluate(fomc_ts - 2 * 3_600_000).macro_event == "FOMC"
    assert guard.evaluate(fomc_ts + 2 * 3_600_000).macro_event == "FOMC"
    assert guard.evaluate(fomc_ts - 2 * 3_600_000 - 1).allow_entry is True

    # US Open 09:30 EDT on normal weekday (2026-07-20 Mon) -> caps leverage to 1.0x, allows entry
    us_open_edt = et_to_utc_ms(2026, 7, 20, 9, 30)
    assert is_us_open_window(us_open_edt) is True
    ev_open = guard.evaluate(us_open_edt, requested_leverage=Decimal("2.85"))
    assert ev_open.allow_entry is True
    assert ev_open.us_open_active is True
    assert ev_open.leverage_cap == Decimal("1.00")

    # US Open 09:30 EST in winter (2026-11-16 Mon) -> caps leverage to 1.0x
    us_open_est = et_to_utc_ms(2026, 11, 16, 9, 30)
    assert is_us_open_window(us_open_est) is True
    assert guard.effective_leverage(us_open_est, Decimal("2.85")) == Decimal("1.00")

    # Outside US Open (10:15 ET) -> not capped
    after_open = et_to_utc_ms(2026, 11, 16, 10, 15)
    assert is_us_open_window(after_open) is False
    assert guard.effective_leverage(after_open, Decimal("2.85")) == Decimal("2.85")

    # Weekend 09:30 ET -> not US open
    weekend = et_to_utc_ms(2026, 11, 14, 9, 30)
    assert is_us_open_window(weekend) is False


@pytest.mark.asyncio
async def test_runner_triple_live_gate_and_expiry(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "state.sqlite")
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False),
    )

    # 1. Live intent rejected when allow_live=False / confirm_live=False
    live_intent = _sample_soxl_intent(intent_id="live-001", dry_run=False)
    rec = await runner.submit_intent(
        live_intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=et_to_utc_ms(2026, 7, 20, 11, 0),
    )
    assert rec.status == IntentStatus.REJECTED
    assert "allow_live" in (rec.reject_reason or "")

    # 2. Expired intent -> EXPIRED
    now_ms = et_to_utc_ms(2026, 7, 20, 11, 0)
    expired_intent = _sample_soxl_intent(intent_id="exp-001", expires_at_ms=now_ms - 1000)
    rec_exp = await runner.submit_intent(
        expired_intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=now_ms,
    )
    assert rec_exp.status == IntentStatus.EXPIRED
    store.close()


@pytest.mark.asyncio
async def test_runner_bracket_reconcile_tp1_breakeven_and_stop_fill(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "state.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
    )
    # Submit during US open 09:30 ET -> leverage capped to 1.00x
    ts_open = et_to_utc_ms(2026, 7, 20, 9, 30)
    intent = _sample_soxl_intent(intent_id="brk-001", mode="bracket", leverage="2.85")
    rec = await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_open,
    )
    assert rec.status == IntentStatus.ACTIVE
    assert rec.effective_leverage == "1.00"
    assert rec.suggested_qty == "100.00"  # 250 / (30 - 27.5) = 100
    assert rec.stop_order_id is not None
    assert len(rec.tp_order_ids) == 2

    # Simulate TP1 fill -> Stop-Market moves to fee-adjusted breakeven
    old_sl_id = rec.stop_order_id
    backend.simulate_fill(rec.tp_order_ids[0], Decimal("33.00"))
    rec2 = await runner.reconcile_intent("brk-001", precision=_soxl_precision())
    assert rec2.stop_order_id is not None
    assert rec2.stop_order_id != old_sl_id
    new_sl_ord = await backend.fetch_order(rec2.stop_order_id, intent.symbol)
    assert new_sl_ord.stop_price == Decimal("30.04")  # 30.00 * 1.0012 = 30.036 -> 30.04
    assert new_sl_ord.price == Decimal("29.97")  # floor(30.04 * (1 - 0.002), 0.01)
    assert new_sl_ord.amount == Decimal("50.00")

    # Simulate Stop-Market fill -> cancels TP2 and closes intent
    backend.simulate_fill(rec2.stop_order_id, Decimal("30.04"))
    rec3 = await runner.reconcile_intent("brk-001", precision=_soxl_precision())
    assert rec3.status == IntentStatus.CLOSED
    tp2_ord = await backend.fetch_order(rec.tp_order_ids[1], intent.symbol)
    assert tp2_ord.status == OrderStatus.CANCELED
    store.close()


@pytest.mark.asyncio
async def test_runner_dca_and_cancel(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "state.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
        config=RunnerConfig(dca_slices=3),
    )
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    intent = _sample_soxl_intent(intent_id="dca-001", mode="dca")
    rec = await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.status == IntentStatus.ENTERING
    assert len((rec.entry_order_id or "").split(",")) == 3

    rec_canceled = await runner.cancel_intent("dca-001")
    assert rec_canceled.status == IntentStatus.CLOSED
    store.close()


def test_cli_check_plan_run_status_and_safety(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    intent_path = tmp_path / "intent.yaml"
    db_path = tmp_path / "cli_state.sqlite"
    intent_path.write_text(
        yaml.safe_dump(_sample_soxl_intent(intent_id="cli-001").to_dict()),
        encoding="utf-8",
    )

    ts_mid = str(et_to_utc_ms(2026, 7, 20, 12, 0))
    # 1. check --json
    rc = cli_main(["check", "--intent", str(intent_path), "--ts-ms", ts_mid, "--json"])
    assert rc == 0
    out_check = json.loads(capsys.readouterr().out)
    assert out_check["schema_version"] == 1
    assert out_check["approved"] is True
    assert out_check["suggested_qty"] == "100.00"

    # 2. plan --json
    rc = cli_main(["plan", "--intent", str(intent_path), "--ts-ms", ts_mid, "--json"])
    assert rc == 0
    out_plan = json.loads(capsys.readouterr().out)
    assert out_plan["stop_loss_order"]["order_type"] == "stop_limit"

    # 3. run --json (dry-run)
    rc = cli_main([
        "run",
        "--intent", str(intent_path),
        "--state-db", str(db_path),
        "--ts-ms", ts_mid,
        "--json",
    ])
    assert rc == 0
    out_run = json.loads(capsys.readouterr().out)
    assert out_run["record"]["dry_run"] is True
    assert out_run["record"]["status"] == "active"

    # 4. status --json
    rc = cli_main(["status", "--state-db", str(db_path), "--intent-id", "cli-001", "--json"])
    assert rc == 0
    out_status = json.loads(capsys.readouterr().out)
    assert out_status["record"]["intent_id"] == "cli-001"
    assert len(out_status["events"]) >= 1

    # 5. --live without --confirm-live must fail with exit 1
    rc_live = cli_main(["run", "--intent", str(intent_path), "--live", "--json"])
    assert rc_live == 1
    assert capsys.readouterr().out == ""

    # 6. cancel --json: P0-03 ACTIVE 已有持仓禁止直接 cancel_intent 撤止损，应拒绝并返回非 0
    rc_cancel_active = cli_main(["cancel", "--state-db", str(db_path), "--intent-id", "cli-001", "--json"])
    assert rc_cancel_active == 2
    captured_active = capsys.readouterr()
    assert "force_exit_intent" in captured_active.err or "严禁撤销止损单" in captured_active.err

    # 未成交 ENTERING 意图允许通过 cancel --json 正常撤单关闭
    from exbot.store import IntentRecord

    store_cli = IntentStore(db_path)
    try:
        store_cli.upsert_intent(
            IntentRecord(
                intent_id="cli-002",
                status=IntentStatus.ENTERING,
                intent=_sample_soxl_intent(intent_id="cli-002"),
                dry_run=True,
                suggested_qty="100.00",
                effective_leverage="3.00",
                entry_order_id="dry-open-002",
                filled_qty="0",
                created_ts_ms=int(ts_mid),
                updated_ts_ms=int(ts_mid),
            )
        )
    finally:
        store_cli.close()
    rc_cancel = cli_main(["cancel", "--state-db", str(db_path), "--intent-id", "cli-002", "--json"])
    assert rc_cancel == 0
    out_cancel = json.loads(capsys.readouterr().out)
    assert out_cancel["record"]["status"] == "closed"


@pytest.mark.asyncio
async def test_runner_dca_vwap_entering_reconcile_and_idempotent_breakeven(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "dca.sqlite")
    # 1. Immediate fill DCA -> VWAP across slices (30.50, 29.75, 29.00)
    b1 = DryRunBackend(fill_entries_immediately=True)
    r1 = ExecutionRunner(policy=_policy(), store=store, backend=b1, config=RunnerConfig(dca_slices=3))
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    rec1 = await r1.submit_intent(
        _sample_soxl_intent(intent_id="dca-vwap", mode="dca"),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec1.avg_entry_price is not None
    # Last slice is 29.00, VWAP must be strictly > 29.00 (~29.75)
    assert Decimal(rec1.avg_entry_price) > Decimal("29.50")

    # 2. Deferred fill -> ENTERING -> reconcile -> ACTIVE -> TP1 -> idempotent breakeven
    b2 = DryRunBackend(fill_entries_immediately=False)
    r2 = ExecutionRunner(policy=_policy(), store=store, backend=b2)
    rec2 = await r2.submit_intent(
        _sample_soxl_intent(intent_id="brk-ent", mode="bracket"),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec2.status == IntentStatus.ENTERING
    assert rec2.entry_order_id is not None
    b2.simulate_fill(rec2.entry_order_id, Decimal("30.00"))
    rec2_act = await r2.reconcile_intent("brk-ent", precision=_soxl_precision())
    assert rec2_act.status == IntentStatus.ACTIVE
    assert rec2_act.filled_qty == "100.00"
    assert rec2_act.avg_entry_price == "30" or Decimal(rec2_act.avg_entry_price or "0") == Decimal("30")

    # Trigger TP1 -> moves SL to breakeven
    b2.simulate_fill(rec2_act.tp_order_ids[0], Decimal("33.00"))
    rec2_be1 = await r2.reconcile_intent("brk-ent", precision=_soxl_precision())
    be_sl_id = rec2_be1.stop_order_id
    assert be_sl_id is not None

    # Reconcile again -> MUST NOT replace breakeven SL a second time
    rec2_be2 = await r2.reconcile_intent("brk-ent", precision=_soxl_precision())
    assert rec2_be2.stop_order_id == be_sl_id
    store.close()


@pytest.mark.asyncio
async def test_runner_realized_pnl_and_daily_loss_circuit_breaker(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "pnl.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("200"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
        allow_live=False,
    )
    runner = ExecutionRunner(policy=policy, store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    rec = await runner.submit_intent(
        _sample_soxl_intent(intent_id="loss-001", mode="bracket"),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.stop_order_id is not None
    # Stop loss fills at 27.50 -> realized PnL = (27.50 - 30.00) * 100 = -250 <= -200
    backend.simulate_fill(rec.stop_order_id, Decimal("27.50"))
    closed = await runner.reconcile_intent("loss-001", precision=_soxl_precision())
    assert closed.status == IntentStatus.CLOSED
    assert Decimal(closed.realized_pnl) == Decimal("-250.00")
    assert store.total_realized_pnl() == Decimal("-250.00")

    # Next intent must be rejected by daily loss circuit breaker
    rec_next = await runner.submit_intent(
        _sample_soxl_intent(intent_id="loss-002", mode="bracket"),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid + 60_000,
    )
    assert rec_next.status == IntentStatus.REJECTED
    assert "熔断" in (rec_next.reject_reason or "")
    store.close()


@pytest.mark.asyncio
async def test_adapter_backend_and_exchange_stop_market_offline(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from exbot.runner import AdapterBackend
    from exexec.config import ExchangeConfig
    from exexec.exchanges.base import Secrets
    from exexec.exchanges.binance import BinanceAdapter
    from exexec.exchanges.okx import OkxAdapter
    from exexec.models import MarginMode, Side

    pytest.importorskip("ccxt")
    # 1. OkxAdapter.create_stop_market_order with mocked ccxt
    okx_cfg = ExchangeConfig(name="okx", sandbox=True)
    okx = OkxAdapter(okx_cfg, Secrets("k", "s", "p"), sandbox=True)
    okx._margin_mode = MarginMode.CROSS
    okx._markets_loaded = True
    okx._precision_cache["SOXL/USDT:USDT"] = _soxl_precision()
    okx._ex = MagicMock()
    okx._ex.market = MagicMock(return_value={"id": "SOXL-USDT-SWAP", "swap": True, "contract": True})
    okx._ex.create_order = AsyncMock(return_value={
        "id": "okx-sl-1",
        "clientOrderId": "cid-1",
        "status": "open",
        "side": "sell",
        "price": "27.50",
        "amount": "100.00",
        "filled": "0",
        "remaining": "100.00",
        "timestamp": 1_700_000_000_000,
    })

    backend = AdapterBackend(okx)
    store = IntentStore(tmp_path / "live_sim.sqlite")
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=True),
    )
    # Place stop_market directly via AdapterBackend
    from exbot.runner import PlannedOrder
    sl_res = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="SOXL/USDT:USDT",
            side=Side.SELL,
            order_type="stop_market",
            qty=Decimal("100.00"),
            price=None,
            stop_price=Decimal("27.50"),
            reduce_only=True,
            margin=True,
            client_id="cid-1",
        )
    )
    assert sl_res.id == "okx-sl-1"
    okx._ex.create_order.assert_awaited_once()
    call_args = okx._ex.create_order.call_args[0]
    assert call_args[1] == "market"
    assert call_args[5]["stopLossPrice"] == "27.5"
    assert call_args[5]["slOrdPx"] == "-1"
    assert call_args[5]["tdMode"] == "cross"
    assert call_args[5]["reduceOnly"] is True

    # 2. BinanceAdapter.create_stop_market_order with mocked ccxt
    bn_cfg = ExchangeConfig(name="binance", sandbox=True)
    bn = BinanceAdapter(bn_cfg, Secrets("k", "s"), sandbox=True)
    bn._margin_mode = MarginMode.CROSS
    bn._markets_loaded = True
    bn._precision_cache["SOXL/USDT:USDT"] = _soxl_precision()
    bn._ex = MagicMock()
    bn._ex.market = MagicMock(return_value={"id": "SOXLUSDT", "swap": True, "contract": True})
    bn._ex.create_order = AsyncMock(return_value={
        "id": "bn-sl-1",
        "clientOrderId": "cid-2",
        "status": "open",
        "side": "sell",
        "price": "27.50",
        "amount": "100.00",
        "filled": "0",
        "remaining": "100.00",
        "timestamp": 1_700_000_000_000,
    })
    bn_res = await bn.create_stop_market_order(
        "SOXL/USDT:USDT", Side.SELL, Decimal("100.00"), Decimal("27.50"),
        reduce_only=True, margin=True, client_id="cid-2"
    )
    assert bn_res.id == "bn-sl-1"
    bn_args = bn._ex.create_order.call_args[0]
    assert bn_args[1] == "STOP_MARKET"
    assert bn_args[5]["stopPrice"] == "27.5"
    assert bn_args[5]["reduceOnly"] is True
    store.close()


@pytest.mark.asyncio
async def test_submit_intent_incremental_persistence_on_crash(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "crash.sqlite")
    inner = DryRunBackend(fill_entries_immediately=True)

    class CrashOnStopBackend:
        async def place_order(self, order):
            if order.role == "stop_loss":
                raise RuntimeError("simulated network drop before stop_loss")
            return await inner.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str):
            return await inner.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str):
            return await inner.fetch_order(order_id, symbol)

    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=CrashOnStopBackend(),
    )
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    intent = _sample_soxl_intent(intent_id="crash-sl-001", mode="bracket")

    with pytest.raises(RuntimeError, match="simulated network drop"):
        await runner.submit_intent(
            intent,
            precision=_soxl_precision(),
            reference_price=Decimal("30.00"),
            ts_ms=ts_mid,
        )

    persisted = store.get_intent("crash-sl-001")
    assert persisted is not None
    assert persisted.status == IntentStatus.ACTIVE
    assert persisted.entry_order_id is not None
    assert persisted.filled_qty == "100.00"
    assert persisted.avg_entry_price is not None
    assert Decimal(persisted.avg_entry_price) == Decimal("30")
    assert persisted.stop_order_id is None

    events = [e["event_type"] for e in store.list_events("crash-sl-001")]
    assert "plan_persisted" in events
    assert "submit_interrupted" in events
    store.close()


@pytest.mark.asyncio
async def test_zero_gap_breakeven_sl_order_and_failure_safety(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "zerogap.sqlite")
    inner = DryRunBackend(fill_entries_immediately=True)
    call_seq: list[str] = []
    fail_next_sl_place = False
    fail_next_cancel = False

    class SpyBackend:
        async def place_order(self, order):
            nonlocal fail_next_sl_place
            call_seq.append(f"place:{order.role}")
            if order.role == "stop_loss" and fail_next_sl_place:
                fail_next_sl_place = False
                raise RuntimeError("new SL rejected")
            return await inner.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str):
            nonlocal fail_next_cancel
            call_seq.append(f"cancel:{order_id}")
            if fail_next_cancel:
                fail_next_cancel = False
                raise RuntimeError("cancel timeout")
            return await inner.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str):
            return await inner.fetch_order(order_id, symbol)

    runner = ExecutionRunner(policy=_policy(), store=store, backend=SpyBackend())
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    rec = await runner.submit_intent(
        _sample_soxl_intent(intent_id="zgap-001", mode="bracket"),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    old_sl_id = rec.stop_order_id
    assert old_sl_id is not None

    # TP1 fills, but placing new breakeven SL fails -> old SL MUST NOT be canceled
    inner.simulate_fill(rec.tp_order_ids[0], Decimal("33.00"))
    fail_next_sl_place = True
    call_seq.clear()
    with pytest.raises(RuntimeError, match="new SL rejected"):
        await runner.reconcile_intent("zgap-001", precision=_soxl_precision())

    assert call_seq == ["place:stop_loss"]
    old_sl_ord = await inner.fetch_order(old_sl_id, "SOXL/USDT:USDT")
    assert old_sl_ord.status == OrderStatus.OPEN
    assert store.get_intent("zgap-001").stop_order_id == old_sl_id

    # Retry succeeds, but canceling old SL fails -> new SL is placed BEFORE cancel & persisted
    fail_next_cancel = True
    call_seq.clear()
    rec_be = await runner.reconcile_intent("zgap-001", precision=_soxl_precision())
    assert rec_be.stop_order_id is not None
    assert rec_be.stop_order_id != old_sl_id
    assert call_seq == ["place:stop_loss", f"cancel:{old_sl_id}"]
    events = [e["event_type"] for e in store.list_events("zgap-001")]
    assert "old_stop_cancel_failed" in events
    assert "stop_moved_to_breakeven" in events
    store.close()


@pytest.mark.asyncio
async def test_reconcile_all_detects_missing_sl_orphan_position_and_orphan_order(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from exbot.runner import AdapterBackend
    from exexec.models import OrderResult, Position, Side

    store = IntentStore(tmp_path / "rec_all.sqlite")
    # 1. Pre-populate an ACTIVE intent with missing stop_order_id (simulating crash)
    intent = _sample_soxl_intent(intent_id="orphan-check-001", dry_run=False)
    from exbot.store import IntentRecord

    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="100.00",
            effective_leverage="1.00",
            entry_order_id="ex-entry-1",
            stop_order_id=None,
            tp_order_ids=["ex-tp-1"],
            filled_qty="100.00",
            avg_entry_price="30.00",
            created_ts_ms=1_700_000_000_000,
            updated_ts_ms=1_700_000_000_000,
        )
    )

    mock_adapter = MagicMock()
    mock_adapter.fetch_order = AsyncMock(
        side_effect=lambda oid, sym: OrderResult(
            id=oid,
            client_id=None,
            status=OrderStatus.CLOSED if oid == "ex-entry-1" else OrderStatus.OPEN,
            side=Side.BUY if oid == "ex-entry-1" else Side.SELL,
            price=Decimal("30.00") if oid == "ex-entry-1" else Decimal("33.00"),
            amount=Decimal("100.00"),
            filled=Decimal("100.00") if oid == "ex-entry-1" else Decimal("0"),
            remaining=Decimal("0") if oid == "ex-entry-1" else Decimal("100.00"),
            avg_price=Decimal("30.00") if oid == "ex-entry-1" else None,
        )
    )
    mock_adapter.fetch_positions = AsyncMock(
        return_value=[
            Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("100.00")),
            Position(symbol="BTC/USDT:USDT", side="long", contracts=Decimal("0.5")),  # orphan!
        ]
    )
    mock_adapter.fetch_open_orders = AsyncMock(
        side_effect=lambda sym: (
            [
                OrderResult(
                    id="ex-tp-1",
                    client_id=None,
                    status=OrderStatus.OPEN,
                    side=Side.SELL,
                    price=Decimal("33.00"),
                    amount=Decimal("50.00"),
                    filled=Decimal("0"),
                    remaining=Decimal("50.00"),
                ),
                OrderResult(
                    id="ex-stale-sl",
                    client_id="exbe_old",
                    status=OrderStatus.OPEN,
                    side=Side.SELL,
                    price=Decimal("27.50"),
                    amount=Decimal("100.00"),
                    filled=Decimal("0"),
                    remaining=Decimal("100.00"),
                ),
            ]
            if sym == "SOXL/USDT:USDT"
            else []
        )
    )

    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )
    summary = await runner.reconcile_all()
    assert summary.checked_intents == 1
    assert summary.reconciled_intents == 1
    assert summary.has_issues is True
    assert len(summary.missing_stop_losses) == 1
    assert summary.missing_stop_losses[0]["reason"] == "missing_stop_order_id"
    assert len(summary.orphan_positions) == 1
    assert summary.orphan_positions[0]["symbol"] == "BTC/USDT:USDT"
    assert len(summary.orphan_orders) == 1
    assert summary.orphan_orders[0]["order_id"] == "ex-stale-sl"
    store.close()


def test_cli_reconcile_clean_and_missing_sl(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    intent_path = tmp_path / "intent.yaml"
    db_path = tmp_path / "reconcile_cli.sqlite"
    intent_path.write_text(
        yaml.safe_dump(_sample_soxl_intent(intent_id="cli-rec-001").to_dict()),
        encoding="utf-8",
    )
    ts_mid = str(et_to_utc_ms(2026, 7, 20, 12, 0))

    # 1. Run dry-run intent -> clean DB
    rc_run = cli_main(["run", "--intent", str(intent_path), "--state-db", str(db_path), "--ts-ms", ts_mid, "--json"])
    assert rc_run == 0
    capsys.readouterr()

    # 2. Reconcile clean DB -> exit 0, has_issues=False
    rc_ok = cli_main(["reconcile", "--state-db", str(db_path), "--json"])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["command"] == "reconcile"
    assert out_ok["checked_intents"] == 1
    assert out_ok["has_issues"] is False

    # 3. Simulate missing stop_order_id in DB -> reconcile exits 1 with missing_stop_losses
    store = IntentStore(db_path)
    rec = store.get_intent("cli-rec-001")
    assert rec is not None
    rec.stop_order_id = None
    store.upsert_intent(rec)
    store.close()

    rc_bad = cli_main(["reconcile", "--state-db", str(db_path), "--json"])
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["has_issues"] is True
    assert len(out_bad["missing_stop_losses"]) == 1

    # 4. Reconcile with --intent-id
    rc_id = cli_main(["reconcile", "--state-db", str(db_path), "--intent-id", "cli-rec-001", "--json"])
    assert rc_id == 1
    out_id = json.loads(capsys.readouterr().out)
    assert out_id["intent_id"] == "cli-rec-001"
    assert out_id["has_issues"] is True


@pytest.mark.asyncio
async def test_dca_partial_crash_persists_entry_progress_on_reconcile(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "dca_crash.sqlite")
    inner = DryRunBackend(fill_entries_immediately=False)
    placed_entries = 0

    class CrashOnThirdDcaBackend:
        async def place_order(self, order):
            nonlocal placed_entries
            if order.role == "entry":
                placed_entries += 1
                if placed_entries == 3:
                    raise RuntimeError("simulated network drop on DCA slice 3")
                res = await inner.place_order(order)
                if placed_entries == 1:
                    return inner.simulate_fill(res.id, order.price)
                return res
            return await inner.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str):
            return await inner.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str):
            return await inner.fetch_order(order_id, symbol)

        async def fetch_open_orders(self, symbol: str):
            return await inner.fetch_open_orders(symbol)

        async def fetch_positions(self, symbol=None):
            return await inner.fetch_positions(symbol)

    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=CrashOnThirdDcaBackend(),
        config=RunnerConfig(dca_slices=3),
    )
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    intent = _sample_soxl_intent(intent_id="dca-crash-001", mode="dca")

    with pytest.raises(RuntimeError, match="DCA slice 3"):
        await runner.submit_intent(
            intent,
            precision=_soxl_precision(),
            reference_price=Decimal("30.00"),
            ts_ms=ts_mid,
        )

    mid_rec = store.get_intent("dca-crash-001")
    assert mid_rec is not None
    assert mid_rec.status == IntentStatus.ACTIVE
    assert mid_rec.stop_order_id is None
    assert mid_rec.entry_order_id is not None
    entry_ids = mid_rec.entry_order_id.split(",")
    assert len(entry_ids) == 2
    first_filled = Decimal(mid_rec.filled_qty)
    assert first_filled > Decimal("0")

    # Slice 2 fills later on exchange -> reconcile_intent MUST persist updated filled_qty & avg_entry_price
    inner.simulate_fill(entry_ids[1], Decimal("29.75"))
    rec_after = await runner.reconcile_intent("dca-crash-001", precision=_soxl_precision())
    assert Decimal(rec_after.filled_qty) > first_filled
    reloaded = store.get_intent("dca-crash-001")
    assert reloaded is not None
    assert reloaded.filled_qty == rec_after.filled_qty
    assert reloaded.avg_entry_price == rec_after.avg_entry_price

    # reconcile_all must flag missing_stop_order_id
    summary = await runner.reconcile_all()
    assert summary.has_issues is True
    assert len(summary.missing_stop_losses) == 1
    assert summary.missing_stop_losses[0]["reason"] == "missing_stop_order_id"
    store.close()


@pytest.mark.asyncio
async def test_reconcile_all_conditional_stop_order_not_in_open_orders(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from exbot.runner import AdapterBackend
    from exbot.store import IntentRecord
    from exexec.models import OrderResult, Position, Side

    store = IntentStore(tmp_path / "cond_sl.sqlite")
    intent = _sample_soxl_intent(intent_id="cond-sl-001", dry_run=False)
    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="100.00",
            effective_leverage="1.00",
            entry_order_id="ex-entry-1",
            stop_order_id="ex-algo-sl-1",
            tp_order_ids=["ex-tp-1"],
            filled_qty="100.00",
            avg_entry_price="30.00",
            created_ts_ms=1_700_000_000_000,
            updated_ts_ms=1_700_000_000_000,
        )
    )

    sl_status = OrderStatus.OPEN

    def _fetch_order(oid: str, sym: str) -> OrderResult:
        if oid == "ex-entry-1":
            return OrderResult(
                id=oid,
                client_id=None,
                status=OrderStatus.CLOSED,
                side=Side.BUY,
                price=Decimal("30.00"),
                amount=Decimal("100.00"),
                filled=Decimal("100.00"),
                remaining=Decimal("0"),
                avg_price=Decimal("30.00"),
            )
        if oid == "ex-algo-sl-1":
            return OrderResult(
                id=oid,
                client_id=None,
                status=sl_status,
                side=Side.SELL,
                price=Decimal("27.50"),
                amount=Decimal("100.00"),
                filled=Decimal("0"),
                remaining=Decimal("100.00"),
            )
        return OrderResult(
            id=oid,
            client_id=None,
            status=OrderStatus.OPEN,
            side=Side.SELL,
            price=Decimal("33.00"),
            amount=Decimal("50.00"),
            filled=Decimal("0"),
            remaining=Decimal("50.00"),
        )

    mock_adapter = MagicMock()
    mock_adapter.fetch_order = AsyncMock(side_effect=_fetch_order)
    mock_adapter.fetch_positions = AsyncMock(
        return_value=[Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("100.00"))]
    )
    # Simulate OKX/Binance fetch_open_orders omitting conditional algo SL order
    mock_adapter.fetch_open_orders = AsyncMock(
        return_value=[
            OrderResult(
                id="ex-tp-1",
                client_id=None,
                status=OrderStatus.OPEN,
                side=Side.SELL,
                price=Decimal("33.00"),
                amount=Decimal("50.00"),
                filled=Decimal("0"),
                remaining=Decimal("50.00"),
            )
        ]
    )

    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )

    # 1. Conditional SL is OPEN via fetch_order -> no false positive!
    clean_summary = await runner.reconcile_all()
    assert clean_summary.has_issues is False
    assert clean_summary.missing_stop_losses == ()

    # 2. Conditional SL was canceled on exchange -> MUST be detected
    sl_status = OrderStatus.CANCELED
    bad_summary = await runner.reconcile_all()
    assert bad_summary.has_issues is True
    assert len(bad_summary.missing_stop_losses) == 1
    assert bad_summary.missing_stop_losses[0]["reason"] == "stop_order_not_open_on_exchange"
    store.close()


@pytest.mark.asyncio
async def test_reconcile_cancels_remaining_open_entries_on_sl_and_tp_close(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "cancel_rem_entries.sqlite")
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    # Case A: SL triggers while DCA slices 2 & 3 are still OPEN -> must cancel slices 2 & 3
    b_sl = DryRunBackend(fill_entries_immediately=False)
    r_sl = ExecutionRunner(policy=_policy(), store=store, backend=b_sl, config=RunnerConfig(dca_slices=3))
    rec_sl = await r_sl.submit_intent(
        _sample_soxl_intent(intent_id="dca-close-sl", mode="dca"),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    entry_ids_sl = (rec_sl.entry_order_id or "").split(",")
    assert len(entry_ids_sl) == 3
    b_sl.simulate_fill(entry_ids_sl[0], Decimal("30.50"))
    rec_sl_act = await r_sl.reconcile_intent("dca-close-sl", precision=_soxl_precision())
    assert rec_sl_act.stop_order_id is not None

    b_sl.simulate_fill(rec_sl_act.stop_order_id, Decimal("27.50"))
    rec_sl_closed = await r_sl.reconcile_intent("dca-close-sl", precision=_soxl_precision())
    assert rec_sl_closed.status == IntentStatus.CLOSED
    for oid in entry_ids_sl[1:]:
        assert (await b_sl.fetch_order(oid, "SOXL/USDT:USDT")).status == OrderStatus.CANCELED

    # Case B: All TPs fill while DCA slices 2 & 3 are still OPEN -> must cancel slices 2 & 3 + SL
    b_tp = DryRunBackend(fill_entries_immediately=False)
    r_tp = ExecutionRunner(policy=_policy(), store=store, backend=b_tp, config=RunnerConfig(dca_slices=3))
    rec_tp = await r_tp.submit_intent(
        _sample_soxl_intent(intent_id="dca-close-tp", mode="dca"),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    entry_ids_tp = (rec_tp.entry_order_id or "").split(",")
    b_tp.simulate_fill(entry_ids_tp[0], Decimal("30.50"))
    rec_tp_act = await r_tp.reconcile_intent("dca-close-tp", precision=_soxl_precision())
    assert len(rec_tp_act.tp_order_ids) == 2
    for tp_id in rec_tp_act.tp_order_ids:
        b_tp.simulate_fill(tp_id, Decimal("34.00"))
    rec_tp_closed = await r_tp.reconcile_intent("dca-close-tp", precision=_soxl_precision())
    assert rec_tp_closed.status == IntentStatus.CLOSED
    for oid in entry_ids_tp[1:]:
        assert (await b_tp.fetch_order(oid, "SOXL/USDT:USDT")).status == OrderStatus.CANCELED
    assert (await b_tp.fetch_order(rec_tp_act.stop_order_id, "SOXL/USDT:USDT")).status == OrderStatus.CANCELED
    store.close()


@pytest.mark.asyncio
async def test_submit_intent_idempotency_lock(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "idem.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    intent = _sample_soxl_intent(intent_id="idem-001", mode="bracket")
    rec1 = await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    placed_after_first = len(backend.placed_log)
    assert placed_after_first > 0

    # Duplicate submit with same intent_id -> idempotent return, zero new orders
    rec2 = await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid + 1000,
    )
    assert rec2.intent_id == rec1.intent_id
    assert rec2.entry_order_id == rec1.entry_order_id
    assert len(backend.placed_log) == placed_after_first
    events = [e["event_type"] for e in store.list_events("idem-001")]
    assert "duplicate_submit_ignored" in events

    # Rejected intent CAN be re-submitted after fixing policy
    bad_runner = ExecutionRunner(policy=_policy(allow_live=False), store=store, backend=backend)
    live_intent = _sample_soxl_intent(intent_id="idem-rej-001", dry_run=False)
    rec_rej = await bad_runner.submit_intent(
        live_intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec_rej.status == IntentStatus.REJECTED
    # Now retry with dry_run=True and same intent_id
    fixed_intent = _sample_soxl_intent(intent_id="idem-rej-001", dry_run=True)
    rec_ok = await runner.submit_intent(
        fixed_intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid + 2000,
    )
    assert rec_ok.status == IntentStatus.ACTIVE
    store.close()


@pytest.mark.asyncio
async def test_submit_intent_rollback_on_mid_submit_failure(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from exbot.runner import AdapterBackend
    from exbot.store import IntentRecord
    from exexec.models import OrderResult, Side

    store = IntentStore(tmp_path / "rollback.sqlite")
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    # Case A: DCA slice 3 fails while slices 1 & 2 are OPEN -> slices 1 & 2 MUST be canceled
    inner_a = DryRunBackend(fill_entries_immediately=False)
    placed_count = 0

    class CrashSlice3Backend:
        async def place_order(self, order):
            nonlocal placed_count
            if order.role == "entry":
                placed_count += 1
                if placed_count == 3:
                    raise RuntimeError("slice 3 rejected")
            return await inner_a.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str):
            return await inner_a.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str):
            return await inner_a.fetch_order(order_id, symbol)

    r_a = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=CrashSlice3Backend(),
        config=RunnerConfig(dca_slices=3),
    )
    with pytest.raises(RuntimeError, match="slice 3 rejected"):
        await r_a.submit_intent(
            _sample_soxl_intent(intent_id="rb-dca-001", mode="dca"),
            precision=_soxl_precision(),
            reference_price=Decimal("30.00"),
            ts_ms=ts_mid,
        )
    rec_a = store.get_intent("rb-dca-001")
    assert rec_a is not None
    for oid in (rec_a.entry_order_id or "").split(","):
        assert (await inner_a.fetch_order(oid, "SOXL/USDT:USDT")).status == OrderStatus.CANCELED

    # Case B: Entry filled immediately, SL placement fails on AdapterBackend -> emergency reduce-only market close
    mock_adapter = MagicMock()
    from exexec.models import Balance

    mock_adapter.load_markets = AsyncMock()
    mock_adapter.prepare_margin = AsyncMock()
    mock_adapter.fetch_balance = AsyncMock(
        return_value={
            "USDT": Balance(
                currency="USDT",
                free=Decimal("10000"),
                used=Decimal("0"),
                total=Decimal("10000"),
            )
        }
    )
    mock_adapter.create_order = AsyncMock(
        return_value=OrderResult(
            id="ex-ent-1",
            client_id="cid-ent",
            status=OrderStatus.CLOSED,
            side=Side.BUY,
            price=Decimal("30.00"),
            amount=Decimal("100.00"),
            filled=Decimal("100.00"),
            remaining=Decimal("0"),
            avg_price=Decimal("30.00"),
        )
    )
    mock_adapter.create_stop_limit_order = AsyncMock(side_effect=RuntimeError("SL rejected"))
    mock_adapter.create_market_order = AsyncMock(
        return_value=OrderResult(
            id="ex-emg-1",
            client_id="cid-emg",
            status=OrderStatus.CLOSED,
            side=Side.SELL,
            price=Decimal("29.95"),
            amount=Decimal("100.00"),
            filled=Decimal("100.00"),
            remaining=Decimal("0"),
            avg_price=Decimal("29.95"),
        )
    )

    r_b = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True, shadow_mode=False),
    )
    with pytest.raises(RuntimeError, match="SL rejected"):
        await r_b.submit_intent(
            _sample_soxl_intent(intent_id="rb-emg-001", mode="bracket", dry_run=False),
            precision=_soxl_precision(),
            reference_price=Decimal("30.00"),
            ts_ms=ts_mid,
        )
    mock_adapter.create_market_order.assert_awaited_once()
    call_kw = mock_adapter.create_market_order.call_args.kwargs
    assert call_kw["reduce_only"] is True
    rec_b = store.get_intent("rb-emg-001")
    assert rec_b is not None
    assert rec_b.status == IntentStatus.CLOSED
    events_b = [e["event_type"] for e in store.list_events("rb-emg-001")]
    assert "emergency_close_executed" in events_b
    store.close()


@pytest.mark.asyncio
async def test_fill_driven_sl_tp_no_reduce_only_at_zero_position(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "fill_driven.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
        config=RunnerConfig(dca_slices=3),
    )
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    # 1. Submit with 0 immediate fills -> MUST NOT place any reduce_only SL/TP orders
    rec = await runner.submit_intent(
        _sample_soxl_intent(intent_id="fd-001", mode="dca"),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.status == IntentStatus.ENTERING
    assert rec.stop_order_id is None
    assert rec.tp_order_ids == []
    assert all(o.role == "entry" and o.reduce_only is False for o in backend.placed_log)

    # 2. Slice 1 fills (33.33 of 100.00) -> reconcile places SL & TPs sized to 33.33
    entry_ids = (rec.entry_order_id or "").split(",")
    backend.simulate_fill(entry_ids[0], Decimal("30.50"))
    rec_act = await runner.reconcile_intent("fd-001", precision=_soxl_precision())
    assert rec_act.status == IntentStatus.ACTIVE
    assert rec_act.stop_order_id is not None
    sl_1 = await backend.fetch_order(rec_act.stop_order_id, "SOXL/USDT:USDT")
    assert sl_1.amount == Decimal("33.33")
    assert len(rec_act.tp_order_ids) == 2
    tp_total_1 = sum(
        [(await backend.fetch_order(tid, "SOXL/USDT:USDT")).amount for tid in rec_act.tp_order_ids],
        Decimal("0"),
    )
    assert tp_total_1 == Decimal("33.33")

    # 3. Slice 2 fills (total_filled = 66.66) -> reconcile resizes SL & TPs to 66.66
    old_sl_id = rec_act.stop_order_id
    backend.simulate_fill(entry_ids[1], Decimal("29.75"))
    rec_2 = await runner.reconcile_intent("fd-001", precision=_soxl_precision())
    assert rec_2.stop_order_id is not None
    assert rec_2.stop_order_id != old_sl_id
    assert (await backend.fetch_order(old_sl_id, "SOXL/USDT:USDT")).status == OrderStatus.CANCELED
    sl_2 = await backend.fetch_order(rec_2.stop_order_id, "SOXL/USDT:USDT")
    assert sl_2.amount == Decimal("66.66")
    store.close()


@pytest.mark.asyncio
async def test_adapter_backend_lifecycle_no_fallback_and_stop_price_parsing(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    pytest.importorskip("ccxt")
    import ccxt

    from exbot.runner import AdapterBackend, PlannedOrder
    from exexec.config import ExchangeConfig
    from exexec.exchanges.base import GridOrderRejected, Secrets
    from exexec.exchanges.binance import BinanceAdapter
    from exexec.exchanges.common import parse_order_result
    from exexec.models import MarginMode, Side

    # 1. parse_order_result parses stopPrice / triggerPrice into OrderResult.stop_price
    parsed_sl = parse_order_result(
        {
            "id": "bn-stop-1",
            "clientOrderId": "different_cid",
            "status": "open",
            "side": "sell",
            "price": None,
            "stopPrice": "30.04",
            "amount": "50.00",
            "filled": "0",
            "remaining": "50.00",
        },
        exchange="binance",
    )
    assert parsed_sl.stop_price == Decimal("30.04")
    assert parsed_sl.price is None

    # 2. AdapterBackend lifecycle wiring + post_only fallback="none"
    bn_cfg = ExchangeConfig(name="binance", sandbox=True)  # default order.fallback is "limit"
    bn = BinanceAdapter(bn_cfg, Secrets("k", "s"), sandbox=True)
    bn._margin_mode = MarginMode.CROSS
    bn._ex = MagicMock()
    bn._ex.fapiPrivateV2GetPositionRisk = None
    bn._ex.fapiPrivateGetPositionRisk = None
    bn._ex.dapiPrivateGetPositionRisk = None
    bn._ex.load_markets = AsyncMock(return_value={})
    bn._ex.fetch_position_mode = AsyncMock(return_value={"hedged": False})
    bn._ex.market = MagicMock(
        return_value={
            "id": "SOXLUSDT",
            "swap": True,
            "contract": True,
            "precision": {"amount": 0.01, "price": 0.01},
            "limits": {"amount": {"min": 0.01}, "cost": {"min": 5}},
        }
    )
    bn._ex.precisionMode = 4
    bn._ex.set_margin_mode = AsyncMock()
    bn._ex.set_leverage = AsyncMock()
    bn._ex.set_position_mode = AsyncMock()
    bn._ex.fetch_balance = AsyncMock(return_value={"USDT": {"free": "1000", "used": "0", "total": "1000"}})
    bn._ex.close = AsyncMock()
    bn._ex.create_order = AsyncMock(
        side_effect=ccxt.OrderImmediatelyFillable("Order would immediately match and take.")
    )

    backend = AdapterBackend(bn)
    await backend.load_markets()
    await backend.prepare_margin("SOXL/USDT:USDT", MarginMode.CROSS, 2)
    bn._ex.fetch_position_mode.assert_awaited_once()
    bn._ex.set_position_mode.assert_not_awaited()
    prec = await backend.market_precision("SOXL/USDT:USDT")
    assert prec.amount_step == Decimal("0.01")
    bals = await backend.fetch_balance("USDT")
    assert bals["USDT"].free == Decimal("1000")

    # post_only=True via AdapterBackend MUST NOT fall back to GTC taker
    with pytest.raises(GridOrderRejected):
        await backend.place_order(
            PlannedOrder(
                role="entry",
                symbol="SOXL/USDT:USDT",
                side=Side.BUY,
                order_type="limit",
                qty=Decimal("10"),
                price=Decimal("30.00"),
                post_only=True,
                reduce_only=False,
                margin=True,
                client_id="cid-po",
            )
        )
    assert bn._ex.create_order.await_count == 1
    await backend.close()
    bn._ex.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_runner_run_loop_expiry_cancellation_and_cli_watch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import asyncio

    db_path = tmp_path / "watch.sqlite"
    store = IntentStore(db_path)
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    # Submit resting intent that expires at ts_mid + 5000
    rec = await runner.submit_intent(
        _sample_soxl_intent(intent_id="watch-exp-001", mode="bracket", expires_at_ms=ts_mid + 5000),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.status == IntentStatus.ENTERING
    assert rec.entry_order_id is not None

    # Run loop at ts_mid + 10000 -> resting entry order canceled, status -> EXPIRED
    stop_ev = asyncio.Event()
    summaries = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=2,
        stop_event=stop_ev,
        now_ms_fn=lambda: ts_mid + 10_000,
    )
    assert len(summaries) == 2
    rec_after = store.get_intent("watch-exp-001")
    assert rec_after is not None
    assert rec_after.status == IntentStatus.EXPIRED
    assert (await backend.fetch_order(rec.entry_order_id, "SOXL/USDT:USDT")).status == OrderStatus.CANCELED
    events = [e["event_type"] for e in store.list_events("watch-exp-001")]
    assert "expired_canceled" in events
    store.close()


def test_cli_watch_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "watch_cli.sqlite"
    intent_path = tmp_path / "intent.yaml"
    intent_path.write_text(
        yaml.safe_dump(_sample_soxl_intent(intent_id="cli-watch-001").to_dict()),
        encoding="utf-8",
    )
    ts_mid = str(et_to_utc_ms(2026, 7, 20, 12, 0))
    assert cli_main(["run", "--intent", str(intent_path), "--state-db", str(db_path), "--ts-ms", ts_mid, "--json"]) == 0
    capsys.readouterr()

    rc = cli_main(
        [
            "watch",
            "--state-db",
            str(db_path),
            "--interval",
            "0.01",
            "--max-iterations",
            "1",
            "--json",
        ]
    )
    assert rc == 0
    out_watch = json.loads(capsys.readouterr().out)
    assert out_watch["command"] == "watch"
    assert out_watch["iterations"] == 1
    assert out_watch["has_issues"] is False


@pytest.mark.asyncio
async def test_run_loop_does_not_expire_filled_entering_intent(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "watch_filled.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    rec = await runner.submit_intent(
        _sample_soxl_intent(intent_id="watch-fill-001", mode="bracket", expires_at_ms=ts_mid + 5000),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.status == IntentStatus.ENTERING
    assert rec.entry_order_id is not None

    # Entry fills on exchange right before expiry tick, while SQLite still says ENTERING / filled_qty=0
    backend.simulate_fill(rec.entry_order_id, Decimal("30.00"))
    summaries = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        now_ms_fn=lambda: ts_mid + 10_000,
    )
    assert len(summaries) == 1
    assert summaries[0].has_issues is False

    rec_after = store.get_intent("watch-fill-001")
    assert rec_after is not None
    assert rec_after.status == IntentStatus.ACTIVE
    assert Decimal(rec_after.filled_qty) == Decimal("100.00")
    assert rec_after.stop_order_id is not None
    assert len(rec_after.tp_order_ids) == 2
    store.close()


@pytest.mark.asyncio
async def test_rollback_unfilled_marks_rejected_and_allows_retry_and_sub_unit_resize_client_ids(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "rb_retry.sqlite")
    inner = DryRunBackend(fill_entries_immediately=False)
    fail_slice_2 = True

    class FailSlice2Backend:
        async def place_order(self, order):
            nonlocal fail_slice_2
            if order.role == "entry" and fail_slice_2 and len(inner.placed_log) == 1:
                fail_slice_2 = False
                raise RuntimeError("transient slice 2 error")
            return await inner.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str):
            return await inner.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str):
            return await inner.fetch_order(order_id, symbol)

        async def fetch_open_orders(self, symbol: str):
            return await inner.fetch_open_orders(symbol)

        async def fetch_positions(self, symbol=None):
            return await inner.fetch_positions(symbol)

    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=FailSlice2Backend(),
        config=RunnerConfig(dca_slices=3),
    )
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    btc_prec = MarketPrecision(
        amount_step=Decimal("0.001"),
        price_tick=Decimal("0.1"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.001"),
    )
    btc_intent = TradeIntent(
        intent_id="btc-dca-resize-001",
        exchange="binance",
        symbol="BTC/USDT:USDT",
        direction=TradeDirection.LONG,
        market_type=MarginMode.CROSS,
        execution_mode=ExecutionMode.DCA,
        entry_price=Decimal("50000"),
        entry_zone=(Decimal("49000"), Decimal("50000")),
        stop_loss=Decimal("48000"),
        take_profits=(
            TakeProfitTarget(price=Decimal("52000"), ratio=Decimal("0.5")),
            TakeProfitTarget(price=Decimal("54000"), ratio=Decimal("0.5")),
        ),
        risk_budget_quote=Decimal("30"),
        max_notional_quote=Decimal("1000"),
        leverage=Decimal("2"),
        dry_run=True,
    )

    with pytest.raises(RuntimeError, match="transient slice 2 error"):
        await runner.submit_intent(
            btc_intent,
            precision=btc_prec,
            reference_price=Decimal("50000"),
            ts_ms=ts_mid,
        )
    rec_rb = store.get_intent("btc-dca-resize-001")
    assert rec_rb is not None
    assert rec_rb.status == IntentStatus.REJECTED
    assert (await runner.reconcile_all()).checked_intents == 0

    # Retry with same intent_id now succeeds
    rec_ok = await runner.submit_intent(
        btc_intent,
        precision=btc_prec,
        reference_price=Decimal("50000"),
        ts_ms=ts_mid + 1000,
    )
    assert rec_ok.status == IntentStatus.ENTERING
    entry_ids = (rec_ok.entry_order_id or "").split(",")
    assert len(entry_ids) == 3

    # Fill slices 1, 2, 3 sequentially (all sub-unit 0.005 BTC) -> distinct SL & TP client_ids
    inner.simulate_fill(entry_ids[0], Decimal("50000"))
    r1 = await runner.reconcile_intent("btc-dca-resize-001", precision=btc_prec)
    inner.simulate_fill(entry_ids[1], Decimal("49500"))
    r2 = await runner.reconcile_intent("btc-dca-resize-001", precision=btc_prec)
    inner.simulate_fill(entry_ids[2], Decimal("49000"))
    r3 = await runner.reconcile_intent("btc-dca-resize-001", precision=btc_prec)

    sl_cids = [
        (await inner.fetch_order(r.stop_order_id, "BTC/USDT:USDT")).client_id
        for r in (r1, r2, r3)
        if r.stop_order_id
    ]
    assert len(sl_cids) == 3
    assert len(set(sl_cids)) == 3

    tp0_cids = [
        (await inner.fetch_order(r.tp_order_ids[0], "BTC/USDT:USDT")).client_id
        for r in (r1, r2, r3)
    ]
    assert len(set(tp0_cids)) == 3
    store.close()


@pytest.mark.asyncio
async def test_reconcile_intent_closes_when_all_entries_canceled_unfilled(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "term_unfilled.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    rec = await runner.submit_intent(
        _sample_soxl_intent(intent_id="unfilled-cancel-001", mode="bracket"),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.status == IntentStatus.ENTERING
    assert rec.entry_order_id is not None

    await backend.cancel_order(rec.entry_order_id, "SOXL/USDT:USDT")
    rec_after = await runner.reconcile_intent("unfilled-cancel-001", precision=_soxl_precision())
    assert rec_after.status == IntentStatus.CLOSED
    events = [e["event_type"] for e in store.list_events("unfilled-cancel-001")]
    assert "entries_terminated_unfilled" in events
    store.close()


@pytest.mark.asyncio
async def test_runner_update_trailing_stop_monotonic_and_zero_gap(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "trail.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    intent = TradeIntent(
        intent_id="trail-soxl-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("28.00"),
        take_profits=(TakeProfitTarget(price=Decimal("36.00"), ratio=Decimal("1.0")),),
        risk_budget_quote=Decimal("20"),
        max_notional_quote=Decimal("200"),
        leverage=Decimal("2"),
        trailing_atr_mult=Decimal("2.0"),
        dry_run=True,
    )
    rec = await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.status == IntentStatus.ACTIVE
    init_sl_id = rec.stop_order_id
    assert init_sl_id is not None

    # 1. Price below entry -> no trailing update
    rec1 = await runner.update_trailing_stop(
        "trail-soxl-001", reference_price=Decimal("29.50"), atr=Decimal("1.00"), precision=_soxl_precision()
    )
    assert rec1.stop_order_id == init_sl_id

    # 2. Price rises to 33.00 with ATR=1.00 -> trail = 33.00 - 2.00 = 31.00 > 28.00
    rec2 = await runner.update_trailing_stop(
        "trail-soxl-001", reference_price=Decimal("33.00"), atr=Decimal("1.00"), precision=_soxl_precision()
    )
    assert rec2.stop_order_id != init_sl_id
    new_sl = await backend.fetch_order(rec2.stop_order_id, "SOXL/USDT:USDT")
    old_sl = await backend.fetch_order(init_sl_id, "SOXL/USDT:USDT")
    assert new_sl.stop_price == Decimal("31.00")
    assert new_sl.status == OrderStatus.OPEN
    assert old_sl.status == OrderStatus.CANCELED

    # 3. Price pulls back to 32.00 (trail would be 30.00 < 31.00) -> MUST NOT move SL backward
    sl_before_pullback = rec2.stop_order_id
    rec3 = await runner.update_trailing_stop(
        "trail-soxl-001", reference_price=Decimal("32.00"), atr=Decimal("1.00"), precision=_soxl_precision()
    )
    assert rec3.stop_order_id == sl_before_pullback

    events = [e["event_type"] for e in store.list_events("trail-soxl-001")]
    assert "stop_trailed" in events
    store.close()


@pytest.mark.asyncio
async def test_runner_update_trailing_stop_short_and_failure_safety(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from exbot.runner import AdapterBackend
    from exbot.store import IntentRecord
    from exexec.models import OrderResult, Side

    store = IntentStore(tmp_path / "trail_short.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    short_intent = TradeIntent(
        intent_id="trail-short-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.SHORT,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("32.00"),
        take_profits=(TakeProfitTarget(price=Decimal("24.00"), ratio=Decimal("1.0")),),
        risk_budget_quote=Decimal("20"),
        max_notional_quote=Decimal("200"),
        leverage=Decimal("2"),
        trailing_atr_mult=Decimal("2.0"),
        dry_run=True,
    )
    rec = await runner.submit_intent(
        short_intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.status == IntentStatus.ACTIVE
    init_sl_id = rec.stop_order_id
    assert init_sl_id is not None

    # 1. Price above entry -> no trailing update
    r1 = await runner.update_trailing_stop(
        "trail-short-001", reference_price=Decimal("30.50"), atr=Decimal("1.00"), precision=_soxl_precision(), ts_ms=ts_mid
    )
    assert r1.stop_order_id == init_sl_id

    # 2. Price drops to 27.00 -> trail = 27.00 + 2.00 = 29.00 < 32.00
    r2 = await runner.update_trailing_stop(
        "trail-short-001", reference_price=Decimal("27.00"), atr=Decimal("1.00"), precision=_soxl_precision(), ts_ms=ts_mid
    )
    assert r2.stop_order_id != init_sl_id
    sl2 = await backend.fetch_order(r2.stop_order_id, "SOXL/USDT:USDT")
    assert sl2.stop_price == Decimal("29.00")
    assert sl2.side == Side.BUY
    assert (await backend.fetch_order(init_sl_id, "SOXL/USDT:USDT")).status == OrderStatus.CANCELED

    # 3. Price bounces to 28.00 (trail 30.00 > 29.00) -> monotonic, MUST NOT move SL up
    r3 = await runner.update_trailing_stop(
        "trail-short-001", reference_price=Decimal("28.00"), atr=Decimal("1.00"), precision=_soxl_precision(), ts_ms=ts_mid
    )
    assert r3.stop_order_id == r2.stop_order_id

    # 4. Price drops further to 26.00 with identical ts_ms -> distinct client_id
    r4 = await runner.update_trailing_stop(
        "trail-short-001", reference_price=Decimal("26.00"), atr=Decimal("1.00"), precision=_soxl_precision(), ts_ms=ts_mid
    )
    sl4 = await backend.fetch_order(r4.stop_order_id, "SOXL/USDT:USDT")
    assert sl4.stop_price == Decimal("28.00")
    assert sl4.client_id != sl2.client_id

    # 5. AdapterBackend failure safety: place_order fails -> old SL stays OPEN & stop_order_id unchanged
    store_live = IntentStore(tmp_path / "trail_fail.sqlite")
    fail_intent = TradeIntent(
        intent_id="trail-fail-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("28.00"),
        risk_budget_quote=Decimal("20"),
        max_notional_quote=Decimal("200"),
        leverage=Decimal("2"),
        trailing_atr_mult=Decimal("2.0"),
        dry_run=False,
    )
    store_live.upsert_intent(
        IntentRecord(
            intent_id="trail-fail-001",
            intent=fail_intent,
            status=IntentStatus.ACTIVE,
            dry_run=False,
            suggested_qty="5.00",
            effective_leverage="2",
            entry_order_id="e1",
            stop_order_id="sl-old",
            tp_order_ids=[],
            filled_qty="5.00",
            avg_entry_price="30.00",
            created_ts_ms=ts_mid,
            updated_ts_ms=ts_mid,
        )
    )
    old_sl_ord = OrderResult(
        id="sl-old",
        client_id="c-old",
        status=OrderStatus.OPEN,
        side=Side.SELL,
        price=None,
        stop_price=Decimal("28.00"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("5.00"),
    )
    mock_adapter = MagicMock()
    mock_adapter.fetch_order = AsyncMock(return_value=old_sl_ord)
    mock_adapter.create_stop_limit_order = AsyncMock(side_effect=RuntimeError("binance 503"))
    mock_adapter.cancel_order = AsyncMock()
    live_runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store_live,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )

    with pytest.raises(RuntimeError, match="binance 503"):
        await live_runner.update_trailing_stop(
            "trail-fail-001", reference_price=Decimal("33.00"), atr=Decimal("1.00"), precision=_soxl_precision(), ts_ms=ts_mid
        )
    mock_adapter.cancel_order.assert_not_called()
    assert store_live.get_intent("trail-fail-001").stop_order_id == "sl-old"

    # 6. place_order succeeds, cancel_order fails -> new SL active, old_stop_cancel_failed recorded
    new_sl_ord = OrderResult(
        id="sl-new",
        client_id="c-new",
        status=OrderStatus.OPEN,
        side=Side.SELL,
        price=None,
        stop_price=Decimal("31.00"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("5.00"),
    )
    mock_adapter.create_stop_limit_order = AsyncMock(return_value=new_sl_ord)
    mock_adapter.cancel_order = AsyncMock(side_effect=RuntimeError("cancel timeout"))
    rec_after = await live_runner.update_trailing_stop(
        "trail-fail-001", reference_price=Decimal("33.00"), atr=Decimal("1.00"), precision=_soxl_precision(), ts_ms=ts_mid
    )
    assert rec_after.stop_order_id == "sl-new"
    fail_events = [e["event_type"] for e in store_live.list_events("trail-fail-001")]
    assert "old_stop_cancel_failed" in fail_events
    assert "stop_trailed" in fail_events

    store.close()
    store_live.close()


@pytest.mark.asyncio
async def test_run_loop_invalidation_price_high_and_low_with_partial_tp(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "inv_px.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    # 1. Favorable out-of-bounds: LONG entry=30, TP1=33 (filled), invalidation_price_high=38.00
    raw_hi = _sample_soxl_intent(intent_id="inv-hi-001").to_dict()
    raw_hi["invalidation_price_low"] = "28.00"
    raw_hi["invalidation_price_high"] = "38.00"
    rec = await runner.submit_intent(
        TradeIntent.from_dict(raw_hi),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.status == IntentStatus.ACTIVE
    assert Decimal(rec.filled_qty) == Decimal("100.00")
    # TP1 (50 qty) fills first
    backend.simulate_fill(rec.tp_order_ids[0], Decimal("33.00"))
    await runner.reconcile_intent("inv-hi-001", precision=_soxl_precision(), ts_ms=ts_mid + 1000)

    # Tick 1: price 34.00 within [28, 38] -> stays ACTIVE; Tick 2: price 38.50 >= 38.00 -> auto-exit remaining 50 qty
    prices = iter([Decimal("34.00"), Decimal("38.50")])

    def _price_fn(_sym: str) -> Decimal:
        px = next(prices)
        backend.set_price("SOXL/USDT:USDT", px)
        return px

    summaries = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=5,
        now_ms_fn=lambda: ts_mid + 2000,
        price_fn=_price_fn,
    )
    assert len(summaries) == 2
    assert len(summaries[0].auto_exited_intents) == 0
    assert len(summaries[1].auto_exited_intents) == 1
    assert summaries[1].auto_exited_intents[0]["event_type"] == "invalidation_exit"

    closed_rec = store.get_intent("inv-hi-001")
    assert closed_rec is not None
    assert closed_rec.status == IntentStatus.CLOSED
    assert "price_above_invalidation" in (closed_rec.reject_reason or "")
    # TP1: (33-30)*50 = 150; emergency close: (38.5-30)*50 = 425 -> total 575
    assert Decimal(closed_rec.realized_pnl) == Decimal("575.0000")
    assert (await backend.fetch_order(closed_rec.tp_order_ids[1], "SOXL/USDT:USDT")).status == OrderStatus.CANCELED
    assert (await backend.fetch_order(closed_rec.stop_order_id, "SOXL/USDT:USDT")).status == OrderStatus.CANCELED

    # 2. Adverse out-of-bounds via DryRunBackend.set_price (fetch_ticker fallback, no price_fn)
    raw_lo = _sample_soxl_intent(intent_id="inv-lo-001").to_dict()
    raw_lo["invalidation_price_low"] = "28.00"
    rec_lo = await runner.submit_intent(
        TradeIntent.from_dict(raw_lo),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid + 3000,
    )
    assert rec_lo.status == IntentStatus.ACTIVE
    backend.set_price("SOXL/USDT:USDT", Decimal("27.90"))
    summaries_lo = await runner.run_loop(poll_interval_sec=0.01, max_iterations=3)
    assert len(summaries_lo) == 1
    rec_lo_after = store.get_intent("inv-lo-001")
    assert rec_lo_after is not None and rec_lo_after.status == IntentStatus.CLOSED
    assert "price_below_invalidation" in (rec_lo_after.reject_reason or "")
    store.close()


@pytest.mark.asyncio
async def test_run_loop_invalidation_max_atr(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "inv_atr.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    raw = _sample_soxl_intent(intent_id="inv-atr-001").to_dict()
    raw["invalidation_max_atr"] = "2.50"
    await runner.submit_intent(
        TradeIntent.from_dict(raw),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )

    atrs = iter([Decimal("2.10"), Decimal("2.75")])
    summaries = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=5,
        atr_fn=lambda _sym: next(atrs),
    )
    assert len(summaries) == 2
    assert summaries[1].auto_exited_intents[0]["event_type"] == "invalidation_exit"
    rec_after = store.get_intent("inv-atr-001")
    assert rec_after is not None and rec_after.status == IntentStatus.CLOSED
    assert "atr_exceeded_invalidation" in (rec_after.reject_reason or "")
    store.close()


@pytest.mark.asyncio
async def test_run_loop_max_hold_ms_only_counts_active_duration(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "max_hold.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    t0 = et_to_utc_ms(2026, 7, 20, 12, 0)

    raw = _sample_soxl_intent(intent_id="hold-001").to_dict()
    raw["max_hold_ms"] = 60_000
    rec = await runner.submit_intent(
        TradeIntent.from_dict(raw),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=t0,
    )
    assert rec.status == IntentStatus.ENTERING
    assert rec.activated_ts_ms is None

    # 1. Still ENTERING at t0 + 70_000 -> max_hold_ms must NOT trigger on unfilled ENTERING
    s1 = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        now_ms_fn=lambda: t0 + 70_000,
    )
    assert len(s1[0].auto_exited_intents) == 0
    assert store.get_intent("hold-001").status == IntentStatus.ENTERING

    # 2. Entry fills at t_fill = t0 + 70_000 -> activated_ts_ms = t_fill
    backend.simulate_fill(rec.entry_order_id, Decimal("30.00"))
    s2 = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        now_ms_fn=lambda: t0 + 70_000,
    )
    assert len(s2[0].auto_exited_intents) == 0
    rec_act = store.get_intent("hold-001")
    assert rec_act is not None and rec_act.status == IntentStatus.ACTIVE
    assert rec_act.activated_ts_ms == t0 + 70_000

    # 3. At t_fill + 30_000 -> still ACTIVE; at t_fill + 60_000 -> max_hold_exit triggers & exits loop
    clock = iter([t0 + 100_000, t0 + 130_000])
    backend.set_price("SOXL/USDT:USDT", Decimal("31.00"))
    s3 = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=5,
        now_ms_fn=lambda: next(clock),
    )
    assert len(s3) == 2
    assert s3[1].auto_exited_intents[0]["event_type"] == "max_hold_exit"
    rec_done = store.get_intent("hold-001")
    assert rec_done is not None and rec_done.status == IntentStatus.CLOSED
    assert "max_hold_exceeded" in (rec_done.reject_reason or "")
    assert Decimal(rec_done.realized_pnl) == Decimal("100.0000")
    store.close()


@pytest.mark.asyncio
async def test_run_loop_macro_regime_conflict_and_kill_switch_auto_exit(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "macro_ks.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)

    # Submit two intents with different macro_regime tags
    raw_on = _sample_soxl_intent(intent_id="mr-on-001").to_dict()
    raw_on["macro_regime"] = "risk_on"
    await runner.submit_intent(
        TradeIntent.from_dict(raw_on),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )

    raw_off = _sample_soxl_intent(intent_id="mr-off-001").to_dict()
    raw_off["macro_regime"] = "risk_off_systemic"
    await runner.submit_intent(
        TradeIntent.from_dict(raw_off),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )

    # Tick 1: macro_regime changes to risk_off_systemic -> mr-on-001 exits, mr-off-001 stays ACTIVE
    # Tick 2: kill_switch_fn returns True -> mr-off-001 exits & run_loop breaks immediately
    ks_flags = iter([False, True])
    summaries = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=10,
        macro_regime_fn=lambda: "risk_off_systemic",
        kill_switch_fn=lambda: next(ks_flags),
    )
    assert len(summaries) == 2
    assert len(summaries[0].auto_exited_intents) == 1
    assert summaries[0].auto_exited_intents[0]["intent_id"] == "mr-on-001"
    assert summaries[0].auto_exited_intents[0]["event_type"] == "macro_regime_exit"

    assert len(summaries[1].auto_exited_intents) == 1
    assert summaries[1].auto_exited_intents[0]["intent_id"] == "mr-off-001"
    assert summaries[1].auto_exited_intents[0]["event_type"] == "kill_switch_exit"

    assert store.get_intent("mr-on-001").status == IntentStatus.CLOSED
    assert store.get_intent("mr-off-001").status == IntentStatus.CLOSED
    store.close()


@pytest.mark.asyncio
async def test_force_exit_failure_keeps_stop_loss_intact_and_sqlite_migration(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock
    import sqlite3
    from exbot.runner import AdapterBackend
    from exexec.models import OrderResult, Side

    # 1. Legacy SQLite DB without activated_ts_ms migrates cleanly
    legacy_db = tmp_path / "legacy.sqlite"
    conn = sqlite3.connect(legacy_db)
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
            created_ts_ms INTEGER NOT NULL,
            updated_ts_ms INTEGER NOT NULL
        )
        """
    )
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
    conn.commit()
    conn.close()
    migrated_store = IntentStore(legacy_db)
    assert migrated_store.list_intents() == []
    migrated_store.close()

    # 2. If close_position_market fails during kill_switch, SL order is NOT canceled
    from exbot.store import IntentRecord

    store = IntentStore(tmp_path / "fail_exit.sqlite")
    live_intent = _sample_soxl_intent(intent_id="fail-exit-001", dry_run=False)
    store.upsert_intent(
        IntentRecord(
            intent_id="fail-exit-001",
            status=IntentStatus.ACTIVE,
            intent=live_intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2.85",
            entry_order_id="e-1",
            stop_order_id="sl-1",
            tp_order_ids=[],
            filled_qty="10.00",
            avg_entry_price="30.00",
            created_ts_ms=1000,
            updated_ts_ms=1000,
        )
    )
    e_closed = OrderResult(
        id="e-1",
        client_id="c-e1",
        status=OrderStatus.CLOSED,
        side=Side.BUY,
        price=Decimal("30.00"),
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("30.00"),
    )
    sl_open = OrderResult(
        id="sl-1",
        client_id="c-sl",
        status=OrderStatus.OPEN,
        side=Side.SELL,
        price=None,
        stop_price=Decimal("27.50"),
        amount=Decimal("10.00"),
        filled=Decimal("0"),
        remaining=Decimal("10.00"),
    )
    mock_adapter = MagicMock()
    mock_adapter.fetch_order = AsyncMock(side_effect=lambda oid, _sym: e_closed if oid == "e-1" else sl_open)
    mock_adapter.fetch_positions = AsyncMock(return_value=[])
    mock_adapter.fetch_open_orders = AsyncMock(return_value=[sl_open])
    mock_adapter.create_market_order = AsyncMock(side_effect=RuntimeError("close timeout"))
    mock_adapter.cancel_order = AsyncMock()

    runner = ExecutionRunner(
        policy=AccountRiskPolicy(
            max_single_risk_quote=Decimal("500"),
            max_daily_loss_quote=Decimal("1500"),
            max_open_positions=3,
            max_leverage=Decimal("3"),
            allow_live=True,
            kill_switch=True,
        ),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )
    summaries = await runner.run_loop(poll_interval_sec=0.01, max_iterations=5)
    assert len(summaries) == 1
    assert summaries[0].has_issues is True
    assert any("close timeout" in e["error"] for e in summaries[0].errors)
    mock_adapter.cancel_order.assert_not_called()
    assert store.get_intent("fail-exit-001").status == IntentStatus.ACTIVE
    assert any(e["event_type"] == "auto_exit_close_failed" for e in store.list_events("fail-exit-001"))
    store.close()


def test_cli_watch_auto_exit_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "watch_exit_cli.sqlite"
    intent_path = tmp_path / "intent.yaml"
    raw = _sample_soxl_intent(intent_id="cli-exit-001").to_dict()
    raw["macro_regime"] = "risk_on"
    intent_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    ts_mid = str(et_to_utc_ms(2026, 7, 20, 12, 0))
    assert cli_main(["run", "--intent", str(intent_path), "--state-db", str(db_path), "--ts-ms", ts_mid, "--json"]) == 0
    capsys.readouterr()

    rc = cli_main(
        [
            "watch",
            "--state-db",
            str(db_path),
            "--interval",
            "0.01",
            "--max-iterations",
            "5",
            "--macro-regime",
            "risk_off_systemic",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["iterations"] == 1
    assert out["summaries"][0]["auto_exited_intents"][0]["event_type"] == "macro_regime_exit"


def test_cli_watch_ref_price_invalidation_computes_realized_pnl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "watch_px_cli.sqlite"
    intent_path = tmp_path / "intent.yaml"
    raw = _sample_soxl_intent(intent_id="cli-px-exit-001").to_dict()
    raw["invalidation_price_high"] = "35.00"
    intent_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    ts_mid = str(et_to_utc_ms(2026, 7, 20, 12, 0))
    assert cli_main(["run", "--intent", str(intent_path), "--state-db", str(db_path), "--ts-ms", ts_mid, "--json"]) == 0
    capsys.readouterr()

    rc = cli_main(
        [
            "watch",
            "--state-db",
            str(db_path),
            "--interval",
            "0.01",
            "--max-iterations",
            "3",
            "--ref-price",
            "38.50",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["iterations"] == 1
    exited = out["summaries"][0]["auto_exited_intents"][0]
    assert exited["event_type"] == "invalidation_exit"
    assert Decimal(exited["realized_pnl"]) == Decimal("850.0000")


@pytest.mark.asyncio
async def test_force_exit_entry_cancel_failure_and_price_fetch_error_surfacing(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock
    from exbot.runner import AdapterBackend
    from exbot.store import IntentRecord
    from exexec.models import OrderResult, Side

    store = IntentStore(tmp_path / "entry_cancel_fail.sqlite")
    raw = _sample_soxl_intent(intent_id="ent-fail-001", dry_run=False).to_dict()
    raw["invalidation_price_high"] = "35.00"
    intent = TradeIntent.from_dict(raw)
    store.upsert_intent(
        IntentRecord(
            intent_id="ent-fail-001",
            status=IntentStatus.ENTERING,
            intent=intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2.85",
            entry_order_id="e-open-1",
            stop_order_id=None,
            tp_order_ids=[],
            filled_qty="0",
            avg_entry_price=None,
            created_ts_ms=1000,
            updated_ts_ms=1000,
        )
    )
    e_open = OrderResult(
        id="e-open-1",
        client_id="c-e1",
        status=OrderStatus.OPEN,
        side=Side.BUY,
        price=Decimal("30.00"),
        amount=Decimal("10.00"),
        filled=Decimal("0"),
        remaining=Decimal("10.00"),
    )
    mock_adapter = MagicMock()
    mock_adapter.fetch_order = AsyncMock(return_value=e_open)
    mock_adapter.fetch_positions = AsyncMock(return_value=[])
    mock_adapter.fetch_open_orders = AsyncMock(return_value=[e_open])
    mock_adapter.fetch_ticker = AsyncMock(side_effect=RuntimeError("ticker timeout"))
    mock_adapter.cancel_order = AsyncMock(side_effect=RuntimeError("cancel failed"))

    runner = ExecutionRunner(
        policy=AccountRiskPolicy(
            max_single_risk_quote=Decimal("500"),
            max_daily_loss_quote=Decimal("1500"),
            max_open_positions=3,
            max_leverage=Decimal("3"),
            allow_live=True,
            kill_switch=False,
        ),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )

    # 1. fetch_ticker failure surfaces in summary.errors instead of being silently swallowed
    s_px = await runner.run_loop(poll_interval_sec=0.01, max_iterations=1)
    assert s_px[0].has_issues is True
    assert any(e["stage"] == "price_fetch" and "ticker timeout" in e["error"] for e in s_px[0].errors)
    assert store.get_intent("ent-fail-001").status == IntentStatus.ENTERING

    # 2. Entry cancel failure during kill_switch keeps intent non-terminal (NOT CLOSED)
    runner_ks = ExecutionRunner(
        policy=AccountRiskPolicy(
            max_single_risk_quote=Decimal("500"),
            max_daily_loss_quote=Decimal("1500"),
            max_open_positions=3,
            max_leverage=Decimal("3"),
            allow_live=True,
            kill_switch=True,
        ),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )
    s_ks = await runner_ks.run_loop(poll_interval_sec=0.01, max_iterations=3)
    assert len(s_ks) == 1
    assert s_ks[0].has_issues is True
    assert len(s_ks[0].auto_exited_intents) == 0
    assert any("入场挂单撤销失败" in e["error"] for e in s_ks[0].errors)
    assert store.get_intent("ent-fail-001").status == IntentStatus.ENTERING
    assert any(e["event_type"] == "auto_exit_cancel_failed" for e in store.list_events("ent-fail-001"))
    store.close()


@pytest.mark.asyncio
async def test_execution_mode_market_and_ioc_and_trailing_activation_gate(tmp_path: Path) -> None:
    from exbot.runner import build_execution_plan
    from exbot.risk import RiskGuard, RiskCheckContext

    prec = MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
        allow_live=False,
        kill_switch=False,
    )
    guard = RiskGuard(policy)

    for mode, exp_type, exp_tif in (
        (ExecutionMode.MARKET, "market", None),
        (ExecutionMode.IOC, "limit", "IOC"),
    ):
        raw = _sample_soxl_intent(intent_id=f"mode-{mode}").to_dict()
        raw["execution_mode"] = str(mode)
        raw["trailing_atr_mult"] = "2.2"
        raw["trailing_activation_atr_mult"] = "1.4"
        intent = TradeIntent.from_dict(raw)
        assert TradeIntent.from_dict(intent.to_dict()) == intent
        risk_res = guard.validate(
            intent,
            RiskCheckContext(
                daily_realized_pnl=Decimal("0"),
                open_positions_count=0,
                market_precision=prec,
                reference_price=Decimal("30.00"),
                ts_ms=1_700_000_000_000,
            ),
        )
        assert risk_res.approved
        plan = build_execution_plan(intent, risk_res, prec)
        assert len(plan.entry_orders) == 1
        assert plan.entry_orders[0].order_type == exp_type
        assert plan.entry_orders[0].time_in_force == exp_tif
        assert plan.entry_orders[0].post_only is False

    # Test trailing_activation_atr_mult gate in update_trailing_stop
    store = IntentStore(tmp_path / "trail_gate.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=policy, store=store, backend=backend)

    raw_act = _sample_soxl_intent(intent_id="trail-act-001").to_dict()
    raw_act["execution_mode"] = "market"
    raw_act["trailing_atr_mult"] = "2.0"
    raw_act["trailing_activation_atr_mult"] = "1.5"
    intent_act = TradeIntent.from_dict(raw_act)
    rec = await runner.submit_intent(
        intent_act,
        precision=prec,
        reference_price=Decimal("30.00"),
        ts_ms=1_700_000_000_000,
    )
    assert rec.status == IntentStatus.ACTIVE
    orig_sl_id = rec.stop_order_id

    # ATR = 1.0 -> activation requires +1.50 (ref >= 31.50). At 31.00 (+1.00 < 1.50), must NOT trail.
    rec_blocked = await runner.update_trailing_stop(
        "trail-act-001",
        reference_price=Decimal("31.00"),
        atr=Decimal("1.00"),
        precision=prec,
        ts_ms=1_700_000_060_000,
    )
    assert rec_blocked.stop_order_id == orig_sl_id

    # At 32.00 (+2.00 >= 1.50), new SL = 32.00 - 2.0*1.00 = 30.00 > orig SL (27.00), must trail!
    rec_trailed = await runner.update_trailing_stop(
        "trail-act-001",
        reference_price=Decimal("32.00"),
        atr=Decimal("1.00"),
        precision=prec,
        ts_ms=1_700_000_120_000,
    )
    assert rec_trailed.stop_order_id != orig_sl_id
    new_sl = await backend.fetch_order(rec_trailed.stop_order_id, "SOXL/USDT:USDT")
    assert new_sl.stop_price == Decimal("30.00")
    store.close()


@pytest.mark.asyncio
async def test_adapter_backend_ioc_propagates_time_in_force_to_binance_params() -> None:
    from types import SimpleNamespace
    from exbot.runner import AdapterBackend, PlannedOrder
    from exexec.exchanges.base import Secrets
    from exexec.exchanges.binance import BinanceAdapter
    from exexec.models import MarginMode, OrderRequest, OrderResult, OrderStatus, Side

    captured: list[OrderRequest] = []

    class _FakeAdapter:
        async def create_order(self, req: OrderRequest) -> OrderResult:
            captured.append(req)
            return OrderResult(
                id="ex-ioc-1",
                client_id=req.client_id,
                status=OrderStatus.CLOSED,
                side=req.side,
                price=req.price,
                amount=req.qty,
                filled=req.qty,
                remaining=Decimal("0"),
            )

    backend = AdapterBackend(_FakeAdapter())
    res = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="SOXL/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("1"),
            price=Decimal("30.00"),
            post_only=False,
            reduce_only=False,
            margin=True,
            time_in_force="IOC",
            client_id="exbot-ioc-1",
        )
    )
    assert res.id == "ex-ioc-1"
    assert len(captured) == 1
    assert captured[0].time_in_force == "IOC"
    assert captured[0].fallback == "none"

    pytest.importorskip("ccxt")
    cfg = SimpleNamespace(
        name="binance",
        sandbox=True,
        symbol="SOXL/USDT:USDT",
        margin_mode=MarginMode.CROSS,
        leverage=3,
    )
    adapter = BinanceAdapter(
        cfg,  # type: ignore[arg-type]
        Secrets(api_key="dummy-binance-key-12345", secret="dummy-binance-secret-67890"),
        sandbox=True,
    )
    params_ioc = adapter._order_params(captured[0], post_only=False)
    assert params_ioc["timeInForce"] == "IOC"

    req_gtc = OrderRequest(
        symbol="SOXL/USDT:USDT",
        side=Side.BUY,
        qty=Decimal("1"),
        price=Decimal("30.00"),
        post_only=False,
        margin=True,
        client_id="exbot-gtc-1",
    )
    params_gtc = adapter._order_params(req_gtc, post_only=False)
    assert params_gtc["timeInForce"] == "GTC"


@pytest.mark.asyncio
async def test_maker_limit_chase_forward_and_clamped_by_slippage_and_risk(tmp_path: Path) -> None:
    """Maker 挂单在价格单边加速远离时向前追价，且受最大滑点、几何与风险预算约束，不反向追价。"""
    from exexec.models import OrderResult, OrderStatus, Ticker

    class _BidAskDryBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=False)
            self.bid_ask: dict[str, tuple[Decimal, Decimal]] = {}

        def set_bid_ask(self, symbol: str, bid: Decimal, ask: Decimal) -> None:
            self.bid_ask[symbol] = (bid, ask)
            self.simulated_prices[symbol] = (bid + ask) / Decimal("2")

        async def fetch_ticker(self, symbol: str) -> Ticker:
            bid, ask = self.bid_ask[symbol]
            return Ticker(
                symbol=symbol,
                last=(bid + ask) / Decimal("2"),
                bid=bid,
                ask=ask,
                timestamp=1_700_000_000_000,
            )

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("2.00"),
        max_daily_loss_quote=Decimal("5.00"),
        max_open_positions=2,
        max_leverage=Decimal("2.0"),
        allow_live=False,
    )
    prec = _soxl_precision()
    store = IntentStore(tmp_path / "chase_forward.sqlite")
    backend = _BidAskDryBackend()
    cfg = RunnerConfig(
        chase_enabled=True,
        chase_interval_sec=5.0,
        chase_max_slippage_pct=Decimal("0.01"),  # 1% max chase above 40.00 -> 40.40
        chase_max_reprices=5,
        chase_min_step_ticks=1,
    )
    runner = ExecutionRunner(policy=policy, store=store, backend=backend, config=cfg)

    intent = TradeIntent(
        intent_id="chase-long-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("40.00"),
        stop_loss=Decimal("38.00"),
        take_profits=(TakeProfitTarget(price=Decimal("44.00"), ratio=Decimal("1.0")),),
        risk_budget_quote=Decimal("1.00"),
        max_notional_quote=Decimal("30.00"),
        leverage=Decimal("1.5"),
        dry_run=True,
    )
    rec = await runner.submit_intent(
        intent,
        precision=prec,
        reference_price=Decimal("40.00"),
        ts_ms=1_700_000_000_000,
    )
    assert rec.status == IntentStatus.ENTERING
    orig_oid = rec.entry_order_id
    assert orig_oid is not None

    # 1) 盘口下跌（39.80 / 39.81）：绝不反向追价
    backend.set_bid_ask("SOXL/USDT:USDT", Decimal("39.80"), Decimal("39.81"))
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_010_000,
    )
    rec1 = store.get_intent("chase-long-001")
    assert rec1 is not None
    assert rec1.entry_order_id == orig_oid

    # 2) 盘口上涨至 40.20 / 40.25（spread > 1 tick）：应追价至 min(bid+tick, ask-tick) = 40.21，保持 post_only=True
    backend.set_bid_ask("SOXL/USDT:USDT", Decimal("40.20"), Decimal("40.25"))
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_020_000,
    )
    rec2 = store.get_intent("chase-long-001")
    assert rec2 is not None
    assert rec2.entry_order_id != orig_oid
    assert "," not in (rec2.entry_order_id or "")
    old_ord = await backend.fetch_order(orig_oid, "SOXL/USDT:USDT")
    assert old_ord.status == OrderStatus.CANCELED
    chased_ord = await backend.fetch_order(rec2.entry_order_id, "SOXL/USDT:USDT")
    assert chased_ord.price == Decimal("40.21")
    assert backend.placed_log[-1].post_only is True
    # 止损距离变宽 (40.21 - 38.00 = 2.21)，数量按 risk_budget=1.00 重算缩减至 floor(1/2.21, 0.01) = 0.45
    assert chased_ord.amount == Decimal("0.45")

    # 3) 盘口继续暴涨至 41.00 / 41.01（超过 1% 最大追价上限 40.40）：应封顶追到 40.40 后停止
    backend.set_bid_ask("SOXL/USDT:USDT", Decimal("41.00"), Decimal("41.01"))
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_030_000,
    )
    rec3 = store.get_intent("chase-long-001")
    assert rec3 is not None
    capped_ord = await backend.fetch_order(rec3.entry_order_id, "SOXL/USDT:USDT")
    assert capped_ord.price == Decimal("40.40")

    # 下一轮不再继续追价
    oid_at_cap = rec3.entry_order_id
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_040_000,
    )
    assert store.get_intent("chase-long-001").entry_order_id == oid_at_cap
    events = store.list_events("chase-long-001")
    chased_events = [e for e in events if e["event_type"] == "entry_chased"]
    assert len(chased_events) == 2
    store.close()


@pytest.mark.asyncio
async def test_maker_limit_chase_short_interval_max_reprices_and_partial_race(tmp_path: Path) -> None:
    """做空追价、间隔节流、最大改单次数与撤单瞬间部分成交竞态保护。"""
    from exexec.models import OrderResult, OrderStatus, Ticker

    class _RaceDryBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=False)
            self.bid_ask: dict[str, tuple[Decimal, Decimal]] = {}
            self.partial_fill_on_cancel_id: Optional[str] = None
            self.partial_fill_qty: Decimal = Decimal("0")

        def set_bid_ask(self, symbol: str, bid: Decimal, ask: Decimal) -> None:
            self.bid_ask[symbol] = (bid, ask)
            self.simulated_prices[symbol] = (bid + ask) / Decimal("2")

        async def fetch_ticker(self, symbol: str) -> Ticker:
            bid, ask = self.bid_ask[symbol]
            return Ticker(symbol=symbol, last=bid, bid=bid, ask=ask, timestamp=1_700_000_000_000)

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            if self.partial_fill_on_cancel_id == order_id:
                cur = self.orders[order_id]
                pf = self.partial_fill_qty
                res = OrderResult(
                    id=cur.id,
                    client_id=cur.client_id,
                    status=OrderStatus.CANCELED,
                    side=cur.side,
                    price=cur.price,
                    amount=cur.amount,
                    filled=pf,
                    remaining=Decimal("0"),
                    avg_price=cur.price,
                    timestamp=cur.timestamp,
                )
                self.orders[order_id] = res
                self.partial_fill_on_cancel_id = None
                return res
            return await super().cancel_order(order_id, symbol)

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("2.00"),
        max_daily_loss_quote=Decimal("5.00"),
        max_open_positions=2,
        max_leverage=Decimal("2.0"),
        allow_live=False,
    )
    prec = _soxl_precision()
    store = IntentStore(tmp_path / "chase_short_race.sqlite")
    backend = _RaceDryBackend()
    cfg = RunnerConfig(
        chase_enabled=True,
        chase_interval_sec=10.0,
        chase_max_slippage_pct=Decimal("0.02"),
        chase_max_reprices=2,
    )
    runner = ExecutionRunner(policy=policy, store=store, backend=backend, config=cfg)

    intent = TradeIntent(
        intent_id="chase-short-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.SHORT,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("40.00"),
        stop_loss=Decimal("42.00"),
        take_profits=(TakeProfitTarget(price=Decimal("36.00"), ratio=Decimal("1.0")),),
        risk_budget_quote=Decimal("1.00"),
        max_notional_quote=Decimal("30.00"),
        leverage=Decimal("1.5"),
        dry_run=True,
    )
    rec = await runner.submit_intent(
        intent,
        precision=prec,
        reference_price=Decimal("40.00"),
        ts_ms=1_700_000_000_000,
    )
    oid0 = rec.entry_order_id
    assert oid0 is not None

    # 1) 盘口跌至 39.80 / 39.81 -> 做空追价至 39.81
    backend.set_bid_ask("SOXL/USDT:USDT", Decimal("39.80"), Decimal("39.81"))
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_010_000,
    )
    oid1 = store.get_intent("chase-short-001").entry_order_id
    assert oid1 != oid0
    assert (await backend.fetch_order(oid1, "SOXL/USDT:USDT")).price == Decimal("39.81")

    # 2) 间隔不足 10s（+5s）-> 节流不追价
    backend.set_bid_ask("SOXL/USDT:USDT", Decimal("39.60"), Decimal("39.61"))
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_015_000,
    )
    assert store.get_intent("chase-short-001").entry_order_id == oid1

    # 3) 间隔满足（+10s），且模拟撤单瞬间成交 0.20 股
    backend.partial_fill_on_cancel_id = oid1
    backend.partial_fill_qty = Decimal("0.20")
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_020_000,
    )
    rec_after = store.get_intent("chase-short-001")
    assert rec_after is not None
    assert rec_after.status == IntentStatus.ACTIVE
    assert rec_after.stop_order_id is not None
    assert len(rec_after.tp_order_ids) == 1
    assert Decimal(rec_after.filled_qty) == Decimal("0.20")
    # 保留部分成交的 oid1 + 新追价挂单 oid2
    ids_after = rec_after.entry_order_id.split(",")
    assert len(ids_after) == 2 and ids_after[0] == oid1
    rem_ord = await backend.fetch_order(ids_after[1], "SOXL/USDT:USDT")
    assert rem_ord.price == Decimal("39.61")
    assert rem_ord.amount < Decimal("0.50")
    events = store.list_events("chase-short-001")
    assert any(e["event_type"] == "entry_filled" for e in events)
    store.close()


@pytest.mark.asyncio
async def test_maker_limit_chase_taker_fallback_and_twap_risk_cap(tmp_path: Path) -> None:
    """达到 chase_max_reprices 时 fallback_to_taker 跨盘口成交并挂载止盈止损；TWAP_CHASE 多分片受总风险预算约束。"""
    from exexec.models import OrderResult, OrderStatus, Ticker

    class _TakerFallbackDryBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=False)
            self.bid_ask: dict[str, tuple[Decimal, Decimal]] = {}

        def set_bid_ask(self, symbol: str, bid: Decimal, ask: Decimal) -> None:
            self.bid_ask[symbol] = (bid, ask)
            self.simulated_prices[symbol] = (bid + ask) / Decimal("2")

        async def fetch_ticker(self, symbol: str) -> Ticker:
            bid, ask = self.bid_ask[symbol]
            return Ticker(symbol=symbol, last=ask, bid=bid, ask=ask, timestamp=1_700_000_000_000)

        async def place_order(self, order: PlannedOrder) -> OrderResult:
            res = await super().place_order(order)
            if order.role == "entry" and not order.post_only:
                _, ask = self.bid_ask[order.symbol]
                if order.price is not None and order.price >= ask:
                    return self.simulate_fill(res.id, fill_price=ask)
            return res

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("2.00"),
        max_daily_loss_quote=Decimal("5.00"),
        max_open_positions=2,
        max_leverage=Decimal("2.0"),
        allow_live=False,
    )
    prec = _soxl_precision()
    store = IntentStore(tmp_path / "chase_taker_twap.sqlite")
    backend = _TakerFallbackDryBackend()
    cfg = RunnerConfig(
        twap_slices=3,
        chase_enabled=True,
        chase_interval_sec=5.0,
        chase_max_slippage_pct=Decimal("0.02"),
        chase_max_reprices=2,
        chase_fallback_to_taker=True,
    )
    runner = ExecutionRunner(policy=policy, store=store, backend=backend, config=cfg)

    # 1) BRACKET 到达 chase_max_reprices=2 时应跨盘口以 ask 价 post_only=False 成交并挂载 SL+TP
    intent_b = TradeIntent(
        intent_id="chase-fb-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("40.00"),
        stop_loss=Decimal("38.00"),
        take_profits=(TakeProfitTarget(price=Decimal("44.00"), ratio=Decimal("1.0")),),
        risk_budget_quote=Decimal("1.00"),
        max_notional_quote=Decimal("30.00"),
        leverage=Decimal("1.5"),
        dry_run=True,
    )
    await runner.submit_intent(
        intent_b, precision=prec, reference_price=Decimal("40.00"), ts_ms=1_700_000_000_000
    )
    backend.set_bid_ask("SOXL/USDT:USDT", Decimal("40.20"), Decimal("40.21"))
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_010_000,
    )
    rec_1 = store.get_intent("chase-fb-001")
    assert rec_1 is not None and rec_1.status == IntentStatus.ENTERING

    # 第 2 次追价达到 chase_max_reprices=2，退化为 taker 价 40.21 (ask) 且 post_only=False
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_020_000,
    )
    rec_2 = store.get_intent("chase-fb-001")
    assert rec_2 is not None
    assert rec_2.status == IntentStatus.ACTIVE
    assert rec_2.stop_order_id is not None
    assert len(rec_2.tp_order_ids) == 1
    assert Decimal(rec_2.avg_entry_price) == Decimal("40.21")

    # 2) TWAP_CHASE 多分片（3 笔）在 1 轮追价中仅消耗 1 次 chase_count，且总仓位受 risk_budget 约束
    intent_t = TradeIntent(
        intent_id="chase-twap-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.TWAP_CHASE,
        entry_price=Decimal("40.00"),
        stop_loss=Decimal("38.00"),
        take_profits=(TakeProfitTarget(price=Decimal("44.00"), ratio=Decimal("1.0")),),
        risk_budget_quote=Decimal("2.00"),
        max_notional_quote=Decimal("50.00"),
        leverage=Decimal("1.5"),
        dry_run=True,
    )
    rec_t0 = await runner.submit_intent(
        intent_t, precision=prec, reference_price=Decimal("40.00"), ts_ms=1_700_000_030_000
    )
    assert len((rec_t0.entry_order_id or "").split(",")) == 3

    backend.set_bid_ask("SOXL/USDT:USDT", Decimal("40.50"), Decimal("40.55"))
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_040_000,
    )
    rec_t1 = store.get_intent("chase-twap-001")
    assert rec_t1 is not None
    t1_ids = (rec_t1.entry_order_id or "").split(",")
    total_qty = Decimal("0")
    for oid in t1_ids:
        o = await backend.fetch_order(oid, "SOXL/USDT:USDT")
        assert o.price == Decimal("40.51")
        total_qty += o.amount
    # target_px=40.51, stop_loss=38.00 -> stop_dist=2.51 -> max_total_allowed = floor(2/2.51, 0.01) = 0.79
    assert total_qty <= Decimal("0.79")
    assert runner._chase_counts["chase-twap-001"] == 1
    store.close()


@pytest.mark.asyncio
async def test_maker_limit_chase_recovers_from_cancel_then_place_failure(tmp_path: Path) -> None:
    """撤单成功但新挂单短暂失败时，下一轮自动恢复挂单，不留下无挂单僵尸 ENTERING 意图。"""
    from exexec.exchanges.base import GridOrderRejected
    from exexec.models import OrderResult, Ticker

    class _FailOncePlaceBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=False)
            self.fail_next_chase_place = False
            self.bid_ask: dict[str, tuple[Decimal, Decimal]] = {
                "SOXL/USDT:USDT": (Decimal("40.00"), Decimal("40.01"))
            }

        async def fetch_ticker(self, symbol: str) -> Ticker:
            bid, ask = self.bid_ask[symbol]
            return Ticker(symbol=symbol, last=bid, bid=bid, ask=ask, timestamp=1_700_000_000_000)

        async def place_order(self, order: PlannedOrder) -> OrderResult:
            if self.fail_next_chase_place and order.role == "entry":
                self.fail_next_chase_place = False
                raise RuntimeError("transient network error")
            return await super().place_order(order)

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("2.00"),
        max_daily_loss_quote=Decimal("5.00"),
        max_open_positions=2,
        max_leverage=Decimal("2.0"),
        allow_live=False,
    )
    prec = _soxl_precision()
    store = IntentStore(tmp_path / "chase_recover.sqlite")
    backend = _FailOncePlaceBackend()
    runner = ExecutionRunner(
        policy=policy,
        store=store,
        backend=backend,
        config=RunnerConfig(chase_enabled=True, chase_interval_sec=5.0, chase_max_reprices=3),
    )
    intent = TradeIntent(
        intent_id="chase-rec-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("40.00"),
        stop_loss=Decimal("38.00"),
        take_profits=(TakeProfitTarget(price=Decimal("44.00"), ratio=Decimal("1.0")),),
        risk_budget_quote=Decimal("1.00"),
        max_notional_quote=Decimal("30.00"),
        leverage=Decimal("1.5"),
        dry_run=True,
    )
    await runner.submit_intent(
        intent, precision=prec, reference_price=Decimal("40.00"), ts_ms=1_700_000_000_000
    )

    backend.bid_ask["SOXL/USDT:USDT"] = (Decimal("40.15"), Decimal("40.16"))
    backend.fail_next_chase_place = True
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_010_000,
    )
    rec_failed = store.get_intent("chase-rec-001")
    assert rec_failed is not None
    assert rec_failed.status == IntentStatus.ENTERING
    assert rec_failed.entry_order_id is None

    # 下一轮应自动恢复挂单
    await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
        precision_by_symbol={"SOXL/USDT:USDT": prec},
        now_ms_fn=lambda: 1_700_000_020_000,
    )
    rec_recovered = store.get_intent("chase-rec-001")
    assert rec_recovered is not None
    assert rec_recovered.entry_order_id is not None
    ord_rec = await backend.fetch_order(rec_recovered.entry_order_id, "SOXL/USDT:USDT")
    assert ord_rec.price == Decimal("40.15")
    store.close()


@pytest.mark.asyncio
async def test_post_only_rejection_retry_in_submit_intent(tmp_path: Path) -> None:
    """submit_intent 首次 Post-Only 被拒时，按最新盘口重算 Maker 价重试成功。"""
    from exexec.exchanges.base import GridOrderRejected
    from exexec.models import OrderResult, OrderStatus, Ticker

    class _PostOnlyRejectOnceBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=False)
            self.attempts = 0

        async def fetch_ticker(self, symbol: str) -> Ticker:
            return Ticker(
                symbol=symbol,
                last=Decimal("39.95"),
                bid=Decimal("39.94"),
                ask=Decimal("39.95"),
                timestamp=1_700_000_000_000,
            )

        async def place_order(self, order: PlannedOrder) -> OrderResult:
            self.attempts += 1
            if self.attempts == 1 and order.post_only:
                raise GridOrderRejected(
                    "binance",
                    "create_order",
                    "GTX post-only rejected",
                    payload={"reason": "post_only"},
                )
            return await super().place_order(order)

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("2.00"),
        max_daily_loss_quote=Decimal("5.00"),
        max_open_positions=2,
        max_leverage=Decimal("2.0"),
        allow_live=False,
    )
    prec = _soxl_precision()
    store = IntentStore(tmp_path / "post_only_retry.sqlite")
    backend = _PostOnlyRejectOnceBackend()
    runner = ExecutionRunner(policy=policy, store=store, backend=backend)

    intent = TradeIntent(
        intent_id="po-retry-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("40.00"),
        stop_loss=Decimal("38.00"),
        take_profits=(TakeProfitTarget(price=Decimal("44.00"), ratio=Decimal("1.0")),),
        risk_budget_quote=Decimal("1.00"),
        max_notional_quote=Decimal("30.00"),
        leverage=Decimal("1.5"),
        dry_run=True,
    )
    rec = await runner.submit_intent(
        intent,
        precision=prec,
        reference_price=Decimal("40.00"),
        ts_ms=1_700_000_000_000,
    )
    assert rec.status == IntentStatus.ENTERING
    assert backend.attempts == 2
    placed = await backend.fetch_order(rec.entry_order_id, "SOXL/USDT:USDT")
    assert placed.price == Decimal("39.94")
    events = store.list_events("po-retry-001")
    assert any(e["event_type"] == "entry_post_only_repriced" for e in events)
    store.close()


@pytest.mark.asyncio
async def test_stop_limit_adapters_and_non_emergency_vs_emergency_exits(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from exbot.runner import AdapterBackend, PlannedOrder
    from exexec.config import ExchangeConfig
    from exexec.exchanges.base import Secrets
    from exexec.exchanges.binance import BinanceAdapter
    from exexec.exchanges.okx import OkxAdapter
    from exexec.models import MarginMode, OrderResult, OrderStatus, Side

    with pytest.raises(ValueError, match="stop_limit_slippage_pct"):
        RunnerConfig(stop_limit_slippage_pct=Decimal("-0.001"))

    pytest.importorskip("ccxt")
    # 1. BinanceAdapter.create_stop_limit_order (contract -> STOP, spot/margin -> STOP_LOSS_LIMIT)
    bn_cfg = ExchangeConfig(name="binance", sandbox=True)
    bn = BinanceAdapter(bn_cfg, Secrets("k", "s"), sandbox=True)
    bn._margin_mode = MarginMode.CROSS
    bn._markets_loaded = True
    bn._precision_cache["SOXL/USDT:USDT"] = _soxl_precision()
    bn._precision_cache["BTC/USDT"] = _soxl_precision()
    bn._ex = MagicMock()
    bn._ex.market = MagicMock(
        side_effect=lambda sym: (
            {"id": "SOXLUSDT", "swap": True, "contract": True}
            if ":" in sym
            else {"id": "BTCUSDT", "spot": True, "contract": False}
        )
    )
    bn._ex.create_order = AsyncMock(
        return_value={
            "id": "bn-sl-lim-1",
            "clientOrderId": "cid-sl-1",
            "status": "open",
            "side": "sell",
            "price": "27.44",
            "stopPrice": "27.50",
            "amount": "10.00",
            "filled": "0",
            "remaining": "10.00",
            "timestamp": 1_700_000_000_000,
        }
    )
    backend_bn = AdapterBackend(bn)
    sl_res = await backend_bn.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="SOXL/USDT:USDT",
            side=Side.SELL,
            order_type="stop_limit",
            qty=Decimal("10.00"),
            price=Decimal("27.44"),
            stop_price=Decimal("27.50"),
            reduce_only=True,
            margin=True,
            client_id="cid-sl-1",
        )
    )
    assert sl_res.id == "bn-sl-lim-1"
    bn_args = bn._ex.create_order.call_args[0]
    assert bn_args[1] == "STOP"
    assert bn_args[4] == "27.44"
    assert bn_args[5]["stopPrice"] == "27.5"
    assert bn_args[5]["timeInForce"] == "GTC"
    assert bn_args[5]["reduceOnly"] is True

    await bn.create_stop_limit_order(
        "BTC/USDT",
        Side.SELL,
        Decimal("1.00"),
        Decimal("27.44"),
        Decimal("27.50"),
        reduce_only=False,
        margin=False,
        client_id="cid-bn-spot-1",
    )
    bn_spot_args = bn._ex.create_order.call_args[0]
    assert bn_spot_args[1] == "STOP_LOSS_LIMIT"
    assert bn_spot_args[4] == "27.44"
    assert bn_spot_args[5]["stopPrice"] == "27.5"

    # 2. OkxAdapter.create_stop_limit_order (limit + triggerPrice)
    okx_cfg = ExchangeConfig(name="okx", sandbox=True)
    okx = OkxAdapter(okx_cfg, Secrets("k", "s", "p"), sandbox=True)
    okx._margin_mode = MarginMode.CROSS
    okx._markets_loaded = True
    okx._precision_cache["SOXL/USDT:USDT"] = _soxl_precision()
    okx._ex = MagicMock()
    okx._ex.market = MagicMock(return_value={"id": "SOXL-USDT-SWAP", "swap": True, "contract": True})
    okx._ex.create_order = AsyncMock(
        return_value={
            "id": "okx-sl-lim-1",
            "clientOrderId": "cid-okx-1",
            "status": "open",
            "side": "sell",
            "price": "27.44",
            "triggerPrice": "27.50",
            "amount": "10.00",
            "filled": "0",
            "remaining": "10.00",
            "timestamp": 1_700_000_000_000,
        }
    )
    okx_res = await okx.create_stop_limit_order(
        "SOXL/USDT:USDT",
        Side.SELL,
        Decimal("10.00"),
        Decimal("27.44"),
        Decimal("27.50"),
        reduce_only=True,
        margin=True,
        client_id="cid-okx-1",
    )
    assert okx_res.id == "okx-sl-lim-1"
    okx_args = okx._ex.create_order.call_args[0]
    assert okx_args[1] == "limit"
    assert okx_args[4] == "27.44"
    assert okx_args[5]["stopLossPrice"] == "27.5"
    assert okx_args[5]["slOrdPx"] == "27.44"

    # 3. Non-emergency force_exit_intent uses limit order; if OPEN in live, keeps SL intact & enters CLOSING
    store = IntentStore(tmp_path / "exit_limit_vs_market.sqlite")
    from exbot.store import IntentRecord
    from exexec.models import Ticker

    live_intent = _sample_soxl_intent(intent_id="exit-lim-001", dry_run=False)
    store.upsert_intent(
        IntentRecord(
            intent_id="exit-lim-001",
            status=IntentStatus.ACTIVE,
            intent=live_intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2.85",
            entry_order_id="e-1",
            stop_order_id="sl-1",
            tp_order_ids=[],
            filled_qty="10.00",
            avg_entry_price="30.00",
            created_ts_ms=1000,
            updated_ts_ms=1000,
        )
    )
    e_closed = OrderResult(
        id="e-1",
        client_id="c-e1",
        status=OrderStatus.CLOSED,
        side=Side.BUY,
        price=Decimal("30.00"),
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("30.00"),
    )
    sl_open = OrderResult(
        id="sl-1",
        client_id="c-sl",
        status=OrderStatus.OPEN,
        side=Side.SELL,
        price=Decimal("27.44"),
        stop_price=Decimal("27.50"),
        amount=Decimal("10.00"),
        filled=Decimal("0"),
        remaining=Decimal("10.00"),
    )
    exit_lim_open = OrderResult(
        id="lim-exit-1",
        client_id="c-lim-exit",
        status=OrderStatus.OPEN,
        side=Side.SELL,
        price=Decimal("31.00"),
        amount=Decimal("10.00"),
        filled=Decimal("0"),
        remaining=Decimal("10.00"),
    )
    exit_lim_closed = OrderResult(
        id="lim-exit-1",
        client_id="c-lim-exit",
        status=OrderStatus.CLOSED,
        side=Side.SELL,
        price=Decimal("31.00"),
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("31.00"),
    )

    mock_adapter = MagicMock()
    mock_adapter.fetch_ticker = AsyncMock(
        return_value=Ticker(symbol="SOXL/USDT:USDT", last=Decimal("31.00"), bid=Decimal("31.00"), ask=Decimal("31.01"))
    )
    mock_adapter.fetch_order = AsyncMock(
        side_effect=lambda oid, _sym: e_closed if oid == "e-1" else (sl_open if oid == "sl-1" else exit_lim_open)
    )
    mock_adapter.create_order = AsyncMock(return_value=exit_lim_open)
    mock_adapter.create_market_order = AsyncMock()
    mock_adapter.cancel_order = AsyncMock()

    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )
    rec_closing = await runner.force_exit_intent("exit-lim-001", reason="max_hold_exceeded", emergency=False)
    assert rec_closing.status == IntentStatus.CLOSING
    assert rec_closing.close_order_id == "lim-exit-1"
    mock_adapter.create_order.assert_awaited_once()
    req_sent = mock_adapter.create_order.call_args[0][0]
    assert req_sent.reduce_only is True
    assert req_sent.price == Decimal("31.00")
    mock_adapter.create_market_order.assert_not_called()
    mock_adapter.cancel_order.assert_not_called()

    # Once the limit exit order fills, reconcile_intent cancels SL and closes intent
    mock_adapter.fetch_order = AsyncMock(
        side_effect=lambda oid, _sym: e_closed if oid == "e-1" else (sl_open if oid == "sl-1" else exit_lim_closed)
    )
    rec_closed = await runner.reconcile_intent("exit-lim-001", precision=_soxl_precision())
    assert rec_closed.status == IntentStatus.CLOSED
    assert Decimal(rec_closed.realized_pnl) == Decimal("10.0000")
    mock_adapter.cancel_order.assert_awaited_once_with("sl-1", "SOXL/USDT:USDT")

    # 4. Emergency force_exit_intent uses market order
    emg_intent = _sample_soxl_intent(intent_id="exit-emg-001", dry_run=False)
    store.upsert_intent(
        IntentRecord(
            intent_id="exit-emg-001",
            status=IntentStatus.ACTIVE,
            intent=emg_intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2.85",
            entry_order_id="e-1",
            stop_order_id="sl-1",
            tp_order_ids=[],
            filled_qty="10.00",
            avg_entry_price="30.00",
            created_ts_ms=1000,
            updated_ts_ms=1000,
        )
    )
    mock_adapter.create_order.reset_mock()
    mock_adapter.cancel_order.reset_mock()
    mock_adapter.fetch_order = AsyncMock(
        side_effect=lambda oid, _sym: e_closed if oid == "e-1" else sl_open
    )
    mock_adapter.create_market_order = AsyncMock(
        return_value=OrderResult(
            id="mkt-emg-1",
            client_id="c-mkt",
            status=OrderStatus.CLOSED,
            side=Side.SELL,
            price=Decimal("30.50"),
            amount=Decimal("10.00"),
            filled=Decimal("10.00"),
            remaining=Decimal("0"),
            avg_price=Decimal("30.50"),
        )
    )
    rec_emg = await runner.force_exit_intent("exit-emg-001", reason="kill_switch_triggered", emergency=True)
    assert rec_emg.status == IntentStatus.CLOSED
    mock_adapter.create_market_order.assert_awaited_once()
    mock_adapter.create_order.assert_not_called()
    mock_adapter.cancel_order.assert_awaited_once_with("sl-1", "SOXL/USDT:USDT")
    store.close()


@pytest.mark.asyncio
async def test_closing_preserves_partial_tp_pnl_and_skips_retrigger_until_kill_switch(tmp_path: Path) -> None:
    """部分 TP 已成交后再非紧急限价退出进入 CLOSING：保留已成交 TP 盈亏、不重复撤挂、kill_switch 可打断。"""
    from dataclasses import replace as dc_replace
    from unittest.mock import AsyncMock, MagicMock
    from exbot.runner import AdapterBackend
    from exbot.store import IntentRecord
    from exexec.models import OrderResult, OrderStatus, Side, Ticker

    store = IntentStore(tmp_path / "closing_partial_tp.sqlite")
    intent = dc_replace(
        _sample_soxl_intent(intent_id="closing-tp-001", dry_run=False),
        macro_regime="risk_on",
    )
    store.upsert_intent(
        IntentRecord(
            intent_id="closing-tp-001",
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2.85",
            entry_order_id="e-1",
            stop_order_id="sl-1",
            tp_order_ids=["tp-1", "tp-2"],
            filled_qty="10.00",
            avg_entry_price="30.00",
            created_ts_ms=1000,
            updated_ts_ms=1000,
        )
    )

    e_closed = OrderResult(
        id="e-1",
        client_id="c-e1",
        status=OrderStatus.CLOSED,
        side=Side.BUY,
        price=Decimal("30.00"),
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("30.00"),
    )
    sl_open = OrderResult(
        id="sl-1",
        client_id="c-sl",
        status=OrderStatus.OPEN,
        side=Side.SELL,
        price=Decimal("27.44"),
        stop_price=Decimal("27.50"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("5.00"),
    )
    tp1_closed = OrderResult(
        id="tp-1",
        client_id="c-tp1",
        status=OrderStatus.CLOSED,
        side=Side.SELL,
        price=Decimal("32.00"),
        amount=Decimal("5.00"),
        filled=Decimal("5.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("32.00"),
    )
    tp2_open = OrderResult(
        id="tp-2",
        client_id="c-tp2",
        status=OrderStatus.OPEN,
        side=Side.SELL,
        price=Decimal("35.00"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("5.00"),
    )
    tp2_canceled = OrderResult(
        id="tp-2",
        client_id="c-tp2",
        status=OrderStatus.CANCELED,
        side=Side.SELL,
        price=Decimal("35.00"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("0"),
    )
    lim_exit_open = OrderResult(
        id="lim-exit-2",
        client_id="c-lim2",
        status=OrderStatus.OPEN,
        side=Side.SELL,
        price=Decimal("31.00"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("5.00"),
    )
    lim_exit_closed = OrderResult(
        id="lim-exit-2",
        client_id="c-lim2",
        status=OrderStatus.CLOSED,
        side=Side.SELL,
        price=Decimal("31.00"),
        amount=Decimal("5.00"),
        filled=Decimal("5.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("31.00"),
    )

    order_map = {
        "e-1": e_closed,
        "sl-1": sl_open,
        "tp-1": tp1_closed,
        "tp-2": tp2_open,
        "lim-exit-2": lim_exit_open,
    }
    mock_adapter = MagicMock()
    mock_adapter.fetch_ticker = AsyncMock(
        return_value=Ticker(symbol="SOXL/USDT:USDT", last=Decimal("31.00"), bid=Decimal("31.00"), ask=Decimal("31.01"))
    )
    mock_adapter.fetch_order = AsyncMock(side_effect=lambda oid, _sym: order_map[oid])
    mock_adapter.cancel_order = AsyncMock(
        side_effect=lambda oid, _sym: tp2_canceled if oid == "tp-2" else lim_exit_open
    )
    mock_adapter.create_order = AsyncMock(return_value=lim_exit_open)
    mock_adapter.create_market_order = AsyncMock()

    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )

    # First tick: macro_regime flips -> enters CLOSING with preserved tp-1 + lim-exit-2
    exited, errs, _ = await runner._evaluate_and_execute_exits(
        2000,
        precision_by_symbol={"SOXL/USDT:USDT": _soxl_precision()},
        macro_regime="risk_off",
    )
    assert errs == []
    assert len(exited) == 1
    rec = store.get_intent("closing-tp-001")
    assert rec is not None
    assert rec.status == IntentStatus.CLOSING
    assert rec.tp_order_ids == ["tp-1"]
    assert rec.close_order_id == "lim-exit-2"
    assert mock_adapter.create_order.await_count == 1
    assert mock_adapter.create_order.call_args[0][0].qty == Decimal("5.00")

    # Second tick: still CLOSING, non-emergency macro_regime_exit must NOT cancel/replace lim-exit-2
    exited2, errs2, _ = await runner._evaluate_and_execute_exits(
        3000,
        precision_by_symbol={"SOXL/USDT:USDT": _soxl_precision()},
        macro_regime="risk_off",
    )
    assert errs2 == []
    assert exited2 == []
    assert mock_adapter.create_order.await_count == 1

    # Once lim-exit-2 fills, reconcile_intent must preserve tp-1 (+10) + lim-exit-2 (+5) = +15
    order_map["lim-exit-2"] = lim_exit_closed
    rec_closed = await runner.reconcile_intent("closing-tp-001", precision=_soxl_precision(), ts_ms=4000)
    assert rec_closed.status == IntentStatus.CLOSED
    assert Decimal(rec_closed.realized_pnl) == Decimal("15.0000")
    evs = [ev["event_type"] for ev in store.list_events("closing-tp-001")]
    assert "force_exit_filled" in evs

    # Also verify kill_switch_exit CAN interrupt CLOSING and market-close remaining qty
    store.upsert_intent(
        IntentRecord(
            intent_id="closing-kill-002",
            status=IntentStatus.CLOSING,
            intent=intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2.85",
            entry_order_id="e-1",
            stop_order_id="sl-1",
            tp_order_ids=["tp-1"],
            close_order_id="lim-exit-2",
            filled_qty="10.00",
            avg_entry_price="30.00",
            created_ts_ms=1000,
            updated_ts_ms=1000,
        )
    )
    order_map["lim-exit-2"] = lim_exit_open
    mock_adapter.create_market_order = AsyncMock(
        return_value=OrderResult(
            id="mkt-kill-2",
            client_id="c-mkt2",
            status=OrderStatus.CLOSED,
            side=Side.SELL,
            price=Decimal("30.50"),
            amount=Decimal("5.00"),
            filled=Decimal("5.00"),
            remaining=Decimal("0"),
            avg_price=Decimal("30.50"),
        )
    )
    exited_k, errs_k, kill_active = await runner._evaluate_and_execute_exits(
        5000,
        precision_by_symbol={"SOXL/USDT:USDT": _soxl_precision()},
        kill_switch_fn=lambda: True,
    )
    assert kill_active is True
    assert errs_k == []
    assert len(exited_k) == 1
    rec_k = store.get_intent("closing-kill-002")
    assert rec_k is not None and rec_k.status == IntentStatus.CLOSED
    assert Decimal(rec_k.realized_pnl) == Decimal("12.5000")
    mock_adapter.create_market_order.assert_awaited_once()
    store.close()


@pytest.mark.asyncio
async def test_closing_unwedges_if_force_exit_canceled_and_short_zero_slippage(tmp_path: Path) -> None:
    """CLOSING 限价平仓单被外部撤单时应回退 ACTIVE 不卡死；SHORT 零滑点止损与限价平仓使用 ask。"""
    from dataclasses import replace as dc_replace
    from unittest.mock import AsyncMock, MagicMock
    from exbot.risk import RiskCheckResult
    from exbot.runner import AdapterBackend, build_execution_plan
    from exbot.store import IntentRecord
    from exexec.models import OrderResult, OrderStatus, Side, Ticker

    short_intent = dc_replace(
        _sample_soxl_intent(intent_id="short-zero-slip-001", dry_run=False),
        direction=TradeDirection.SHORT,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("32.00"),
        take_profits=[TakeProfitTarget(price=Decimal("26.00"), ratio=Decimal("1.0"))],
    )
    risk_res = RiskCheckResult(
        approved=True,
        suggested_qty=Decimal("5.00"),
        effective_leverage=Decimal("2.50"),
        quantized_stop_loss=Decimal("32.00"),
    )
    with pytest.raises(ValueError, match="stop_limit_slippage_pct"):
        build_execution_plan(short_intent, risk_res, _soxl_precision(), stop_limit_slippage_pct=Decimal("-0.01"))

    plan = build_execution_plan(short_intent, risk_res, _soxl_precision(), stop_limit_slippage_pct=Decimal("0"))
    assert plan.stop_loss_order.order_type == "stop_limit"
    assert plan.stop_loss_order.side == Side.BUY
    assert plan.stop_loss_order.stop_price == Decimal("32.00")
    assert plan.stop_loss_order.price == Decimal("32.00")

    store = IntentStore(tmp_path / "closing_cancel_unwedge.sqlite")
    store.upsert_intent(
        IntentRecord(
            intent_id="short-zero-slip-001",
            status=IntentStatus.CLOSING,
            intent=short_intent,
            dry_run=False,
            suggested_qty="5.00",
            effective_leverage="2.50",
            entry_order_id="e-s1",
            stop_order_id="sl-s1",
            tp_order_ids=["lim-exit-s1"],
            filled_qty="5.00",
            avg_entry_price="30.00",
            created_ts_ms=1000,
            updated_ts_ms=1000,
        )
    )
    e_s1 = OrderResult(
        id="e-s1",
        client_id="c-es1",
        status=OrderStatus.CLOSED,
        side=Side.SELL,
        price=Decimal("30.00"),
        amount=Decimal("5.00"),
        filled=Decimal("5.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("30.00"),
    )
    sl_s1 = OrderResult(
        id="sl-s1",
        client_id="c-sls1",
        status=OrderStatus.OPEN,
        side=Side.BUY,
        price=Decimal("32.00"),
        stop_price=Decimal("32.00"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("5.00"),
    )
    lim_exit_canceled = OrderResult(
        id="lim-exit-s1",
        client_id="c-lims1",
        status=OrderStatus.CANCELED,
        side=Side.BUY,
        price=Decimal("29.00"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("0"),
    )
    mock_adapter = MagicMock()
    mock_adapter.fetch_order = AsyncMock(
        side_effect=lambda oid, _sym: e_s1 if oid == "e-s1" else (sl_s1 if oid == "sl-s1" else lim_exit_canceled)
    )
    mock_adapter.fetch_ticker = AsyncMock(
        return_value=Ticker(symbol="SOXL/USDT:USDT", last=Decimal("29.05"), bid=Decimal("29.04"), ask=Decimal("29.06"))
    )
    mock_adapter.create_order = AsyncMock(
        return_value=OrderResult(
            id="lim-exit-s2",
            client_id="c-lims2",
            status=OrderStatus.CLOSED,
            side=Side.BUY,
            price=Decimal("29.06"),
            amount=Decimal("5.00"),
            filled=Decimal("5.00"),
            remaining=Decimal("0"),
            avg_price=Decimal("29.06"),
        )
    )
    mock_adapter.cancel_order = AsyncMock()
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True, stop_limit_slippage_pct=Decimal("0")),
    )
    rec_unwedged = await runner.reconcile_intent("short-zero-slip-001", precision=_soxl_precision(), ts_ms=2000)
    assert rec_unwedged.status == IntentStatus.ACTIVE
    assert rec_unwedged.tp_order_ids == []
    assert any(ev["event_type"] == "force_exit_canceled" for ev in store.list_events("short-zero-slip-001"))

    # Now SHORT non-emergency force_exit_intent places BUY limit at ticker.ask (29.06)
    rec_done = await runner.force_exit_intent("short-zero-slip-001", reason="manual_exit", emergency=False)
    assert rec_done.status == IntentStatus.CLOSED
    req_sent = mock_adapter.create_order.call_args[0][0]
    assert req_sent.side == Side.BUY
    assert req_sent.price == Decimal("29.06")
    assert req_sent.reduce_only is True
    store.close()


@pytest.mark.asyncio
async def test_force_exit_market_backfills_avg_price_and_closed_qty(tmp_path: Path) -> None:
    """市价平仓首包 avgPrice=0 时必须回查成交均价，并回写 closed_qty（否则日内熔断低估亏损）。"""
    from unittest.mock import AsyncMock, MagicMock
    from exbot.runner import AdapterBackend
    from exbot.store import IntentRecord
    from exexec.models import OrderResult, Side

    store = IntentStore(tmp_path / "state-fill.sqlite")
    intent = _sample_soxl_intent(intent_id="exit-fill-001", dry_run=False)
    store.upsert_intent(
        IntentRecord(
            intent_id="exit-fill-001",
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2.00",
            entry_order_id="e-1",
            stop_order_id=None,
            tp_order_ids=[],
            filled_qty="10.00",
            avg_entry_price="30.00",
            created_ts_ms=1000,
            updated_ts_ms=1000,
        )
    )
    e_closed = OrderResult(
        id="e-1",
        client_id="c-e1",
        status=OrderStatus.CLOSED,
        side=Side.BUY,
        price=Decimal("30.00"),
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("30.00"),
    )
    market_zero = OrderResult(
        id="mkt-fill-1",
        client_id="c-mkt-fill",
        status=OrderStatus.CLOSED,
        side=Side.SELL,
        price=None,
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("0"),
    )
    market_filled = OrderResult(
        id="mkt-fill-1",
        client_id="c-mkt-fill",
        status=OrderStatus.CLOSED,
        side=Side.SELL,
        price=None,
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("30.50"),
    )
    mock_adapter = MagicMock()
    mock_adapter.fetch_order = AsyncMock(
        side_effect=lambda oid, _sym: e_closed if oid == "e-1" else market_filled
    )
    mock_adapter.create_market_order = AsyncMock(return_value=market_zero)
    mock_adapter.cancel_order = AsyncMock()

    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True, shadow_mode=False),
    )
    rec = await runner.force_exit_intent("exit-fill-001", reason="manual_stop", emergency=True)

    assert rec.status == IntentStatus.CLOSED
    assert Decimal(rec.closed_qty) == Decimal("10.00")
    assert Decimal(rec.realized_pnl) == Decimal("5.0000")
    assert store.total_realized_pnl() == Decimal("5.0000")
    store.close()


@pytest.mark.asyncio
async def test_force_exit_market_backfills_avg_price_and_closed_qty(tmp_path: Path) -> None:
    """市价平仓首包 avgPrice=0 时必须回查成交均价，并回写 closed_qty（否则日内熔断低估亏损）。"""
    from unittest.mock import AsyncMock, MagicMock
    from exbot.runner import AdapterBackend
    from exbot.store import IntentRecord
    from exexec.models import OrderResult, Side

    store = IntentStore(tmp_path / "state-fill.sqlite")
    intent = _sample_soxl_intent(intent_id="exit-fill-001", dry_run=False)
    store.upsert_intent(
        IntentRecord(
            intent_id="exit-fill-001",
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2.00",
            entry_order_id="e-1",
            stop_order_id=None,
            tp_order_ids=[],
            filled_qty="10.00",
            avg_entry_price="30.00",
            created_ts_ms=1000,
            updated_ts_ms=1000,
        )
    )
    e_closed = OrderResult(
        id="e-1",
        client_id="c-e1",
        status=OrderStatus.CLOSED,
        side=Side.BUY,
        price=Decimal("30.00"),
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("30.00"),
    )
    market_zero = OrderResult(
        id="mkt-fill-1",
        client_id="c-mkt-fill",
        status=OrderStatus.CLOSED,
        side=Side.SELL,
        price=None,
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("0"),
    )
    market_filled = OrderResult(
        id="mkt-fill-1",
        client_id="c-mkt-fill",
        status=OrderStatus.CLOSED,
        side=Side.SELL,
        price=None,
        amount=Decimal("10.00"),
        filled=Decimal("10.00"),
        remaining=Decimal("0"),
        avg_price=Decimal("30.50"),
    )
    mock_adapter = MagicMock()
    mock_adapter.fetch_order = AsyncMock(
        side_effect=lambda oid, _sym: e_closed if oid == "e-1" else market_filled
    )
    mock_adapter.create_market_order = AsyncMock(return_value=market_zero)
    mock_adapter.cancel_order = AsyncMock()

    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True, shadow_mode=False),
    )
    rec = await runner.force_exit_intent("exit-fill-001", reason="manual_stop", emergency=True)

    assert rec.status == IntentStatus.CLOSED
    assert Decimal(rec.closed_qty) == Decimal("10.00")
    assert Decimal(rec.realized_pnl) == Decimal("5.0000")
    assert store.total_realized_pnl() == Decimal("5.0000")
    store.close()
