# -*- coding: utf-8 -*-
"""Wave 2 Developer 3 (RN + SC + Runner-WS) regression & unit tests.

Covers:
  - AUD-RN-P1-07: force_exit_intent hardening (TP fetch failure conservative qty,
                  scoped monotonic close_cid, emergency cancel-SL-first + terminal verify)
  - AUD-RN-P1-08: PersistentVirtualLedger.load() key normalization & deterministic dedup
  - AUD-SR-P1-01: Runner WS integration (_public_ws_pool ticker + _private_ws_bridge order/position hints)
  - AUD-SC-P1-05: Primary OHLCV staleness guard & reference_bars lag check against now_ms
  - AUD-SC-P1-06: Prevent _ohlcv_cache pollution on TBV fallback / <7-column degraded frames
  - AUD-SC-P1-07: Re-query equity & recompute avail_eq/alloc_equity after REVERSE flat exit
  - AUD-SC-P1-08: Small-capital notional_override & 4-decimal effective_leverage truncation fix
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest

from exbot.intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.planner import PlannedOrder
from exbot.risk import AccountRiskPolicy, RiskCheckContext, RiskGuard
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig, TF_MS
from exbot.virtual_ledger import PersistentVirtualLedger, VirtualStrategyPosition
from exbot.ws_state import PrivateAccountWsBridge, PublicMarketWsPool
from exexec.models import MarginMode, MarketPrecision, OrderResult, OrderStatus, Position, Side, Ticker
from exbacktest.models import Bar


def _prec(
    *,
    price_tick: Decimal = Decimal("0.1"),
    amount_step: Decimal = Decimal("0.01"),
    min_amount: Decimal = Decimal("0.01"),
    min_notional: Decimal = Decimal("5"),
    contract_size: Decimal = Decimal("1"),
) -> MarketPrecision:
    return MarketPrecision(
        price_tick=price_tick,
        amount_step=amount_step,
        min_amount=min_amount,
        min_notional=min_notional,
        contract_size=contract_size,
    )


def _policy(*, max_leverage: Decimal = Decimal("5"), allow_live: bool = False) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("2000"),
        max_open_positions=5,
        max_leverage=max_leverage,
        allow_live=allow_live,
    )


def _make_intent(
    intent_id: str = "w2-001",
    *,
    symbol: str = "BTC/USDT:USDT",
    direction: TradeDirection = TradeDirection.LONG,
    entry: Decimal = Decimal("100.0"),
    sl: Decimal = Decimal("95.0"),
    tps: Optional[List[TakeProfitTarget]] = None,
    dry_run: bool = True,
    account_id: str = "default",
    strategy_id: Optional[str] = "strat_a",
    max_notional_quote: Decimal = Decimal("1000"),
    leverage: Decimal = Decimal("2"),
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
        max_notional_quote=max_notional_quote,
        leverage=leverage,
        dry_run=dry_run,
        account_id=account_id,
        strategy_id=strategy_id,
    )


def _make_ohlcv_rows(
    tf: str,
    *,
    count: int,
    end_closed_ms: int,
    base_price: float = 100.0,
    include_tbv: bool = False,
) -> List[List[Any]]:
    tf_ms = TF_MS[tf]
    start = end_closed_ms - count * tf_ms
    rows: List[List[Any]] = []
    for i in range(count):
        ts = start + i * tf_ms
        p = base_price + (i % 5) * 0.2
        row: List[Any] = [ts, p, p + 1.0, p - 1.0, p + 0.1, 100.0]
        if include_tbv:
            row.append(55.0)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# 1. AUD-RN-P1-07: force_exit_intent hardening
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_rn_p1_07_tp_fetch_failure_bounds_rem_qty_conservatively(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "tp_fail.sqlite")
    inner = DryRunBackend(fill_entries_immediately=True)
    closed_qtys: List[Decimal] = []

    class _TpFailBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            return await inner.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id in tp_ids_ref:
                raise RuntimeError("tp cancel timeout")
            return await inner.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id in tp_ids_ref:
                raise RuntimeError("tp fetch timeout")
            return await inner.fetch_order(order_id, symbol)

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, **kw: Any
        ) -> OrderResult:
            closed_qtys.append(qty)
            return OrderResult(
                id="em-close-1",
                client_id=kw.get("client_id"),
                status=OrderStatus.CLOSED,
                side=side,
                price=Decimal("101.0"),
                amount=qty,
                filled=qty,
                remaining=Decimal("0"),
                avg_price=Decimal("101.0"),
            )

    tp_ids_ref: List[str] = []
    runner = ExecutionRunner(policy=_policy(), store=store, backend=_TpFailBackend())
    intent = _make_intent("rn-p1-07-tp")
    rec = await runner.submit_intent(
        intent, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    tp_ids_ref.extend(rec.tp_order_ids)
    # Simulate that 4.00 of the 10.00 position was already closed (e.g. TP1 filled earlier)
    filled_dec = Decimal(rec.filled_qty)
    assert filled_dec == Decimal("10.00")
    rec.closed_qty = "4.00"
    store.upsert_intent(rec)

    out = await runner.force_exit_intent(
        intent.intent_id,
        reason="manual_exit",
        precision=_prec(),
        ts_ms=1_700_000_010_000,
        emergency=True,
    )
    assert out.status == IntentStatus.CLOSED
    # Must close only remaining 6.00 (= 10.00 - max(4.00, 0)), NOT 10.00!
    assert closed_qtys == [Decimal("6.00")]
    store.close()


@pytest.mark.asyncio
async def test_aud_rn_p1_07_close_cid_scoped_and_monotonic_across_retries(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "cid_seq.sqlite")
    inner = DryRunBackend(fill_entries_immediately=True)
    seen_cids: List[str] = []

    class _RetryCloseBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            if order.role == "force_exit":
                seen_cids.append(str(order.client_id))
                # First attempt stays OPEN (triggers CLOSING), second attempt fills CLOSED
                is_second = len(seen_cids) >= 2
                return OrderResult(
                    id=f"cl-{len(seen_cids)}",
                    client_id=order.client_id,
                    status=OrderStatus.CLOSED if is_second else OrderStatus.OPEN,
                    side=order.side,
                    price=order.price,
                    amount=order.qty,
                    filled=order.qty if is_second else Decimal("0"),
                    remaining=Decimal("0") if is_second else order.qty,
                    avg_price=order.price,
                )
            return await inner.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            return await inner.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id.startswith("cl-"):
                is_second = order_id == "cl-2"
                return OrderResult(
                    id=order_id,
                    client_id=seen_cids[-1],
                    status=OrderStatus.CLOSED if is_second else OrderStatus.OPEN,
                    side=Side.SELL,
                    price=Decimal("100.0"),
                    amount=Decimal("10.00"),
                    filled=Decimal("10.00") if is_second else Decimal("0"),
                    remaining=Decimal("0") if is_second else Decimal("10.00"),
                    avg_price=Decimal("100.0"),
                )
            return await inner.fetch_order(order_id, symbol)

    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=_RetryCloseBackend(),
        client_id_prefix="accA",
    )
    intent = _make_intent("rn-p1-07-cid")
    await runner.submit_intent(
        intent, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )

    out1 = await runner.force_exit_intent(
        intent.intent_id,
        reason="retry_1",
        precision=_prec(),
        ts_ms=1_700_000_010_000,
        emergency=False,
        limit_price=Decimal("100.0"),
    )
    assert out1.status == IntentStatus.CLOSING

    out2 = await runner.force_exit_intent(
        intent.intent_id,
        reason="retry_2",
        precision=_prec(),
        ts_ms=1_700_000_020_000,
        emergency=False,
        limit_price=Decimal("100.0"),
    )
    assert out2.status == IntentStatus.CLOSED
    assert len(seen_cids) == 2
    assert seen_cids[0] != seen_cids[1]
    assert "acca" in seen_cids[0].lower()
    assert "acca" in seen_cids[1].lower()
    store.close()


@pytest.mark.asyncio
async def test_aud_rn_p1_07_emergency_cancel_sl_first_prevents_double_fill_and_handles_failures(
    tmp_path: Path,
) -> None:
    # Live config defaults cancel_sl_before_emergency_close=True
    assert RunnerConfig().cancel_sl_before_emergency_close is False
    assert RunnerConfig(confirm_live=True, shadow_mode=False).cancel_sl_before_emergency_close is True

    # Case A: SL canceled & verified terminal BEFORE market close
    store_a = IntentStore(tmp_path / "em_a.sqlite")
    inner_a = DryRunBackend(fill_entries_immediately=True)
    call_log_a: List[str] = []

    class _OrderLogBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            return await inner_a.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            call_log_a.append(f"cancel:{order_id}")
            return await inner_a.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            return await inner_a.fetch_order(order_id, symbol)

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, **kw: Any
        ) -> OrderResult:
            call_log_a.append("market_close")
            return OrderResult(
                id="mc-1",
                client_id=kw.get("client_id"),
                status=OrderStatus.CLOSED,
                side=side,
                price=Decimal("99.5"),
                amount=qty,
                filled=qty,
                remaining=Decimal("0"),
                avg_price=Decimal("99.5"),
            )

    runner_a = ExecutionRunner(
        policy=_policy(),
        store=store_a,
        backend=_OrderLogBackend(),
        config=RunnerConfig(cancel_sl_before_emergency_close=True),
    )
    intent_a = _make_intent("em-order-a")
    rec_a = await runner_a.submit_intent(
        intent_a, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    sl_id_a = rec_a.stop_order_id
    assert sl_id_a is not None
    call_log_a.clear()

    out_a = await runner_a.force_exit_intent(
        intent_a.intent_id,
        reason="panic",
        precision=_prec(),
        ts_ms=1_700_000_010_000,
        emergency=True,
    )
    assert out_a.status == IntentStatus.CLOSED
    assert f"cancel:{sl_id_a}" in call_log_a
    assert "market_close" in call_log_a
    assert call_log_a.index(f"cancel:{sl_id_a}") < call_log_a.index("market_close")
    store_a.close()

    # Case B: SL cancel fails -> stay CLOSING and do NOT place emergency market close
    store_b = IntentStore(tmp_path / "em_b.sqlite")
    inner_b = DryRunBackend(fill_entries_immediately=True)
    market_close_called_b = False

    class _SlCancelFailBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            return await inner_b.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id == sl_id_b:
                raise RuntimeError("exchange busy")
            return await inner_b.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            return await inner_b.fetch_order(order_id, symbol)

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, **kw: Any
        ) -> OrderResult:
            nonlocal market_close_called_b
            market_close_called_b = True
            raise AssertionError("Should not place market close when SL cancel failed")

    runner_b = ExecutionRunner(
        policy=_policy(),
        store=store_b,
        backend=_SlCancelFailBackend(),
        config=RunnerConfig(cancel_sl_before_emergency_close=True),
    )
    intent_b = _make_intent("em-fail-b")
    rec_b = await runner_b.submit_intent(
        intent_b, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    sl_id_b = rec_b.stop_order_id
    out_b = await runner_b.force_exit_intent(
        intent_b.intent_id,
        reason="panic",
        precision=_prec(),
        ts_ms=1_700_000_010_000,
        emergency=True,
    )
    # AUD-RN-P1-07: Do NOT strand in CLOSING with close_order_id=None; stay ACTIVE for retry
    assert out_b.status == IntentStatus.ACTIVE
    assert out_b.close_order_id is None
    assert market_close_called_b is False
    store_b.close()

    # Case D: SL pre-cancel succeeds (with partial fill) then market close raises ->
    # stop_order_id cleared to None & partial SL fill persisted in closed_qty BEFORE re-raising
    store_d = IntentStore(tmp_path / "em_d.sqlite")
    inner_d = DryRunBackend(fill_entries_immediately=True)

    class _SlPartialThenCloseRaiseBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            return await inner_d.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id == sl_id_d:
                return OrderResult(
                    id=sl_id_d,
                    client_id="sl-cid-d",
                    status=OrderStatus.CANCELED,
                    side=Side.SELL,
                    price=Decimal("95.0"),
                    amount=Decimal("10.00"),
                    filled=Decimal("3.00"),
                    remaining=Decimal("7.00"),
                    avg_price=Decimal("95.0"),
                )
            return await inner_d.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            return await inner_d.fetch_order(order_id, symbol)

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, **kw: Any
        ) -> OrderResult:
            raise RuntimeError("market close network timeout")

    runner_d = ExecutionRunner(
        policy=_policy(),
        store=store_d,
        backend=_SlPartialThenCloseRaiseBackend(),
        config=RunnerConfig(cancel_sl_before_emergency_close=True),
    )
    intent_d = _make_intent("em-close-raise-d")
    rec_d = await runner_d.submit_intent(
        intent_d, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    sl_id_d = rec_d.stop_order_id
    assert sl_id_d is not None
    with pytest.raises(RuntimeError, match="market close network timeout"):
        await runner_d.force_exit_intent(
            intent_d.intent_id,
            reason="panic",
            precision=_prec(),
            ts_ms=1_700_000_010_000,
            emergency=True,
        )
    persisted_d = store_d.get_intent(intent_d.intent_id)
    assert persisted_d is not None
    assert persisted_d.stop_order_id is None
    assert Decimal(persisted_d.closed_qty) == Decimal("3.00")
    store_d.close()

    # Case C: SL fills while canceling -> skip market close (no double-fill!) and mark CLOSED
    store_c = IntentStore(tmp_path / "em_c.sqlite")
    inner_c = DryRunBackend(fill_entries_immediately=True)
    market_close_called_c = False

    class _SlFilledOnCancelBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            return await inner_c.place_order(order)

        async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
            if order_id == sl_id_c:
                return OrderResult(
                    id=sl_id_c,
                    client_id="sl-cid",
                    status=OrderStatus.CLOSED,
                    side=Side.SELL,
                    price=Decimal("95.0"),
                    amount=Decimal("10.00"),
                    filled=Decimal("10.00"),
                    remaining=Decimal("0"),
                    avg_price=Decimal("95.0"),
                )
            return await inner_c.cancel_order(order_id, symbol)

        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            return await inner_c.fetch_order(order_id, symbol)

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, **kw: Any
        ) -> OrderResult:
            nonlocal market_close_called_c
            market_close_called_c = True
            raise AssertionError("Should not place market close when SL already filled")

    runner_c = ExecutionRunner(
        policy=_policy(),
        store=store_c,
        backend=_SlFilledOnCancelBackend(),
        config=RunnerConfig(cancel_sl_before_emergency_close=True),
    )
    intent_c = _make_intent("em-sl-filled-c")
    rec_c = await runner_c.submit_intent(
        intent_c, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=1_700_000_000_000
    )
    sl_id_c = rec_c.stop_order_id
    out_c = await runner_c.force_exit_intent(
        intent_c.intent_id,
        reason="panic",
        precision=_prec(),
        ts_ms=1_700_000_010_000,
        emergency=True,
    )
    assert out_c.status == IntentStatus.CLOSED
    assert market_close_called_c is False
    store_c.close()


# --------------------------------------------------------------------------- #
# 2. AUD-RN-P1-08: PersistentVirtualLedger.load() key normalization & dedup
# --------------------------------------------------------------------------- #


def test_aud_rn_p1_08_virtual_ledger_load_normalizes_and_deduplicates_keys(tmp_path: Path) -> None:
    state_file = tmp_path / "vl_dup.json"
    payload = {
        "version": "v3.3",
        "account_id": "acc1",
        "symbol": "BTC/USDT:USDT",
        "last_known_equity": "1000",
        "positions": {
            # Legacy bare key (older)
            "STRAT_A": {
                "strategy_id": "STRAT_A",
                "symbol": "BTC/USDT:USDT",
                "qty": "1.0",
                "entry_price": "50000",
                "leverage": "2.0",
                "updated_ts_ms": 1000,
            },
            # Composite key for SAME (symbol, strategy_id) (newer)
            "BTC/USDT:USDT::STRAT_A": {
                "strategy_id": "STRAT_A",
                "symbol": "BTC/USDT:USDT",
                "qty": "1.5",
                "entry_price": "51000",
                "leverage": "2.0",
                "updated_ts_ms": 2000,
            },
            # Different symbol under composite key must stay isolated
            "ETH/USDT:USDT::STRAT_A": {
                "strategy_id": "STRAT_A",
                "symbol": "ETH/USDT:USDT",
                "qty": "2.0",
                "entry_price": "3000",
                "leverage": "2.0",
                "updated_ts_ms": 1500,
            },
        },
    }
    state_file.write_text(json.dumps(payload), encoding="utf-8")

    ledger = PersistentVirtualLedger(
        state_path=state_file,
        symbol="BTC/USDT:USDT",
        account_id="acc1",
        strategy_ids=("STRAT_A",),
        auto_load=True,
    )

    # STRAT_A on BTC must appear ONLY ONCE (not under both bare & composite keys)
    btc_entries = [
        (k, p)
        for k, p in ledger.positions.items()
        if p.symbol == "BTC/USDT:USDT" and p.strategy_id == "STRAT_A"
    ]
    assert len(btc_entries) == 1
    assert btc_entries[0][1].qty == Decimal("1.5")

    # Gross notional on BTC must be 1.5 * 50000 = 75000 (NOT 2.5 * 50000 = 125000)
    gn_btc = ledger.gross_notional(Decimal("50000"), symbol="BTC/USDT:USDT")
    assert gn_btc == Decimal("75000.0")

    # ETH position preserved independently
    eth_pos = ledger.get_position("STRAT_A", symbol="ETH/USDT:USDT")
    assert eth_pos.qty == Decimal("2.0")


# --------------------------------------------------------------------------- #
# 3. AUD-SR-P1-01: Runner WS integration (_public_ws_pool & _private_ws_bridge)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p1_01_public_ws_pool_ticker_and_rest_fallback(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "ws_pub.sqlite")
    rest_calls = 0

    class _RestTickerBackend(DryRunBackend):
        exchange = "binance"

        async def fetch_ticker(self, symbol: str) -> Ticker:
            nonlocal rest_calls
            rest_calls += 1
            return Ticker(symbol=symbol, last=Decimal("999.0"), bid=Decimal("998.5"), ask=Decimal("999.5"))

    now_ref = [1_700_000_000_000]
    pool = PublicMarketWsPool(stale_ms=5_000, now_ms_fn=lambda: now_ref[0])
    key = pool._norm_key("binance", "BTC/USDT:USDT")
    pool._running = True
    pool._subscriptions.add(key)
    # Create a live dummy task that stays running
    dummy_task = asyncio.create_task(asyncio.sleep(60))
    pool._tasks[key] = dummy_task
    ws_tk = Ticker(symbol="BTC/USDT:USDT", last=Decimal("50100.0"), bid=Decimal("50099.0"), ask=Decimal("50101.0"))
    pool._tickers[key] = ws_tk
    pool._ticker_ts_ms[key] = now_ref[0]

    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=_RestTickerBackend(),
        public_ws_pool=pool,
    )
    try:
        # Healthy & fresh WS ticker -> uses WS without calling REST
        tk = await runner._fetch_ticker_prefer_ws("BTC/USDT:USDT")
        assert tk is not None
        assert tk.last == Decimal("50100.0")
        assert rest_calls == 0
        assert runner._ws_price("BTC/USDT:USDT") == Decimal("50100.0")

        # Advance clock past stale_ms -> falls back cleanly to REST
        now_ref[0] += 10_000
        tk2 = await runner._fetch_ticker_prefer_ws("BTC/USDT:USDT")
        assert tk2 is not None
        assert tk2.last == Decimal("999.0")
        assert rest_calls == 1
        assert runner._ws_price("BTC/USDT:USDT") is None
    finally:
        dummy_task.cancel()
        await asyncio.gather(dummy_task, return_exceptions=True)
        store.close()


@pytest.mark.asyncio
async def test_aud_sr_p1_01_private_ws_bridge_order_and_position_fast_path(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "ws_priv.sqlite")
    rest_order_calls = 0

    class _RestOrderBackend(DryRunBackend):
        async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
            nonlocal rest_order_calls
            rest_order_calls += 1
            return OrderResult(
                id=order_id,
                client_id="rest-cid",
                status=OrderStatus.OPEN,
                side=Side.BUY,
                price=Decimal("100.0"),
                amount=Decimal("1.0"),
                filled=Decimal("0"),
                remaining=Decimal("1.0"),
            )

    now_ref = [1_700_000_000_000]
    backend = _RestOrderBackend()
    bridge = PrivateAccountWsBridge(
        "acc1",
        backend,
        ["BTC/USDT:USDT"],
        stale_ms=5_000,
        now_ms_fn=lambda: now_ref[0],
    )
    bridge._running = True
    dummy_task = asyncio.create_task(asyncio.sleep(60))
    bridge._orders_tasks["BTC/USDT:USDT"] = dummy_task
    ws_order = OrderResult(
        id="ord-ws-1",
        client_id="ws-cid",
        status=OrderStatus.CLOSED,
        side=Side.BUY,
        price=Decimal("100.0"),
        amount=Decimal("1.0"),
        filled=Decimal("1.0"),
        remaining=Decimal("0"),
        avg_price=Decimal("100.0"),
    )
    bridge._put_order("ord-ws-1", ws_order, now_ref[0])
    bridge._last_order_ts_ms = now_ref[0]

    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
        account_id="acc1",
        private_ws_bridge=bridge,
    )
    try:
        # Healthy & fresh private WS order -> reconcile helper uses WS without REST
        got = await runner._safe_fetch_order(
            "ord-ws-1", "BTC/USDT:USDT", intent_id="i-1", role="entry", now_ms=now_ref[0]
        )
        assert got is not None
        assert got.status == OrderStatus.CLOSED
        assert rest_order_calls == 0

        # Stale private WS order -> falls back cleanly to REST
        now_ref[0] += 10_000
        got2 = await runner._safe_fetch_order(
            "ord-ws-1", "BTC/USDT:USDT", intent_id="i-1", role="entry", now_ms=now_ref[0]
        )
        assert got2 is not None
        assert got2.status == OrderStatus.OPEN
        assert rest_order_calls == 1

        # Optional position hint returns None safely when bridge doesn't expose cached_positions
        assert runner._private_ws_position_hint("BTC/USDT:USDT", now_ms=now_ref[0]) is None
    finally:
        dummy_task.cancel()
        await asyncio.gather(dummy_task, return_exceptions=True)
        store.close()


# --------------------------------------------------------------------------- #
# 4. AUD-SC-P1-05: Primary OHLCV staleness & reference_bars lag vs now_ms
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sc_p1_05_primary_ohlcv_staleness_and_reference_bars_lag(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "sc_stale.sqlite")
    runner = ExecutionRunner(policy=_policy(), store=store, backend=DryRunBackend())
    now_ms = 1_796_611_200_000
    tf = "30m"
    tf_ms = TF_MS[tf]

    # Case A: Primary OHLCV is 5 bars old (> 2.5 * bar_ms) -> data_degraded_skip
    stale_end = now_ms - 4 * tf_ms

    def _stale_ohlcv(sym: str, t: str, lim: int) -> List[List[Any]]:
        return _make_ohlcv_rows(t, count=min(lim, 80), end_closed_ms=stale_end)

    cfg_a = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="SOXL/USDT:USDT",
        kline_limit=60,
        scan_interval_sec=1.0,
    )
    scanner_a = StrategyScanner(cfg_a, ohlcv_fn=_stale_ohlcv)
    res_a = await scanner_a.scan_and_submit(runner, now_ms=now_ms)
    assert res_a.status == "data_degraded_skip"
    assert res_a.detail == "stale_primary_ohlcv"

    # Case B: reference_bars lag check compares directly against now_ms even when primary does not subscribe to 1d
    def _ref_stale_ohlcv(sym: str, t: str, lim: int) -> List[List[Any]]:
        if sym == "BTC/USDT:USDT":
            # 1d reference bars are 5 days stale relative to now_ms
            return _make_ohlcv_rows(t, count=min(lim, 80), end_closed_ms=now_ms - 5 * 86_400_000)
        return _make_ohlcv_rows(t, count=min(lim, 80), end_closed_ms=now_ms)

    cfg_b = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="SOXL/USDT:USDT",
        kline_limit=60,
        scan_interval_sec=1.0,
    )
    scanner_b = StrategyScanner(cfg_b, ohlcv_fn=_ref_stale_ohlcv)
    # Remove "1d" from primary timeframes, enable reference_symbols=("BTC/USDT:USDT",) on "1d"
    scanner_b._timeframes = ("30m", "1h")
    scanner_b._reference_symbols = ("BTC/USDT:USDT",)
    scanner_b._reference_timeframes = ("1d",)
    scanner_b._fail_closed_no_ref_bars = True
    scanner_b._ref_bars_stale_max_hours = 48

    res_b = await scanner_b.scan_and_submit(runner, now_ms=now_ms)
    assert res_b.status == "data_degraded_skip"
    assert res_b.detail == "missing_or_stale_reference_bars"
    store.close()


# --------------------------------------------------------------------------- #
# 5. AUD-SC-P1-06: Prevent _ohlcv_cache pollution on TBV degradation
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sc_p1_06_no_cache_pollution_when_tbv_degrades(tmp_path: Path) -> None:
    now_ms = 1_796_611_200_000
    tf = "1h"
    cache: Dict[Any, List[List[Any]]] = {}

    cfg = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="BTC/USDT:USDT",
        kline_limit=60,
        scan_interval_sec=1.0,
    )
    scanner = StrategyScanner(cfg, ohlcv_cache=cache)
    scanner._requires_tbv = True

    # Case 1: fetch_ohlcv_extended raises -> fallback to 6-column fetch_ohlcv -> must NOT cache
    class _ExtFailBackend:
        async def fetch_ohlcv_extended(self, sym: str, timeframe: str, limit: int) -> List[List[Any]]:
            raise RuntimeError("extended endpoint down")

        async def fetch_ohlcv(self, sym: str, timeframe: str, limit: int) -> List[List[Any]]:
            return _make_ohlcv_rows(timeframe, count=limit, end_closed_ms=now_ms, include_tbv=False)

    rows1 = await scanner._fetch_ohlcv(SimpleNamespace(backend=_ExtFailBackend()), tf, now_ms=now_ms)
    assert len(rows1) > 0
    assert len(cache) == 0

    # Case 2: fetch_ohlcv_extended succeeds but returns < 7 columns -> must NOT cache
    class _ShortColsBackend:
        async def fetch_ohlcv_extended(self, sym: str, timeframe: str, limit: int) -> List[List[Any]]:
            return _make_ohlcv_rows(timeframe, count=limit, end_closed_ms=now_ms, include_tbv=False)

    rows2 = await scanner._fetch_ohlcv(SimpleNamespace(backend=_ShortColsBackend()), tf, now_ms=now_ms)
    assert len(rows2) > 0
    assert len(cache) == 0

    # Case 3: fetch_ohlcv_extended succeeds with 7 columns -> MUST cache
    class _GoodExtBackend:
        async def fetch_ohlcv_extended(self, sym: str, timeframe: str, limit: int) -> List[List[Any]]:
            return _make_ohlcv_rows(timeframe, count=limit, end_closed_ms=now_ms, include_tbv=True)

    rows3 = await scanner._fetch_ohlcv(SimpleNamespace(backend=_GoodExtBackend()), tf, now_ms=now_ms)
    assert len(rows3) > 0
    assert len(cache) == 1


# --------------------------------------------------------------------------- #
# 6. AUD-SC-P1-07: Re-query equity after REVERSE flat exit
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sc_p1_07_requery_equity_after_reverse_flat_exit(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "sc_rev.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

    # Pre-create an open LONG intent so scanner sees an active position
    open_intent = _make_intent("prev-long-1", symbol="BTC/USDT:USDT", direction=TradeDirection.LONG)
    now_ms = 1_796_611_200_000
    await runner.submit_intent(
        open_intent, precision=_prec(), reference_price=Decimal("100.0"), ts_ms=now_ms - 3_600_000
    )

    # Balance changes from 1000 -> 1500 after flat exit realizes profit
    equity_seq = [Decimal("1000"), Decimal("1500")]
    balance_calls = 0

    def _balance_fn(_ccy: str) -> Decimal:
        nonlocal balance_calls
        idx = min(balance_calls, len(equity_seq) - 1)
        balance_calls += 1
        return equity_seq[idx]

    reverse_plan = SimpleNamespace(
        side=Side.SELL,
        hard_sl=Decimal("105.0"),
        tp1_price=Decimal("90.0"),
        tp2_price=Decimal("85.0"),
        tp1_frac=Decimal("0.5"),
        sizing=SimpleNamespace(target_leverage=Decimal("2.0")),
        reason="reverse_short",
    )

    class _ReverseStrategy:
        def __init__(self, _feed: Any, **_kw: Any) -> None:
            pass

        def evaluate_open_position(self, _ctx: Any, _bar: Any, _snap: Any, _open_pos: Any) -> Any:
            return SimpleNamespace(action="REVERSE", reason="flip_short", reverse_plan=reverse_plan)

        def generate_entry(self, _ctx: Any, _bar: Any, _snap: Any) -> Any:
            return None

    cfg = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="BTC/USDT:USDT",
        kline_limit=60,
        scan_interval_sec=1.0,
        strategy_id="strat_a",
    )
    scanner = StrategyScanner(
        cfg,
        ohlcv_fn=lambda sym, tf, lim: _make_ohlcv_rows(tf, count=min(lim, 80), end_closed_ms=now_ms),
        balance_fn=_balance_fn,
    )
    scanner._factory = _ReverseStrategy
    scanner._supports_open_pos_eval = True

    captured_submit_equities: List[Decimal] = []
    orig_submit = runner.submit_intent

    async def _spy_submit(intent: TradeIntent, **kw: Any) -> Any:
        captured_submit_equities.append(kw.get("equity_quote"))
        return await orig_submit(intent, **kw)

    runner.submit_intent = _spy_submit  # type: ignore[method-assign]

    res = await scanner.scan_and_submit(runner, now_ms=now_ms)
    assert res.status == "submitted"
    # _resolve_equity must have been called TWICE: once pre-exit (1000) and once post-exit (1500)
    assert balance_calls == 2
    assert captured_submit_equities == [Decimal("1500")]
    store.close()


# --------------------------------------------------------------------------- #
# 7. AUD-SC-P1-08: Small-capital notional_override & 4-decimal leverage fix
# --------------------------------------------------------------------------- #


def test_aud_sc_p1_08_small_capital_notional_override_no_false_rejection(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "sc_small.sqlite")
    policy = _policy(max_leverage=Decimal("3"))
    runner = ExecutionRunner(policy=policy, store=store, backend=DryRunBackend())
    prec = _prec(
        price_tick=Decimal("0.01"),
        amount_step=Decimal("0.01"),
        min_amount=Decimal("0.01"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )
    cfg = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="ETH/USDT:USDT",
        kline_limit=60,
        scan_interval_sec=1.0,
    )
    scanner = StrategyScanner(cfg)

    # Small capital: equity=30, entry=4000, 1 step (0.01) = $40.00 notional.
    # Exact effective_leverage = 40 / 30 = 1.3333333..., 4-decimal truncated = 1.3333.
    # 30 * 1.3333 = 39.999 < 40.00 -> previously dropped step to qty=0 and falsely rejected!
    bar = Bar(
        ts=1_796_611_200_000,
        open=Decimal("4000.00"),
        high=Decimal("4010.00"),
        low=Decimal("3990.00"),
        close=Decimal("4000.00"),
        volume=Decimal("100"),
    )
    plan = SimpleNamespace(
        side=Side.BUY,
        hard_sl=Decimal("3800.00"),
        tp1_price=Decimal("4200.00"),
        tp2_price=Decimal("4400.00"),
        tp1_frac=Decimal("0.5"),
        sizing=SimpleNamespace(target_leverage=Decimal("2.0")),
        reason="small_cap_entry",
    )

    intent = scanner._build_intent_from_plan(
        intent_id="small-cap-1",
        plan=plan,
        entry_bar=bar,
        precision=prec,
        equity=Decimal("30"),
        runner=runner,
        now_ms=bar.ts,
        leverage_override=Decimal("1.3333"),
        notional_override=Decimal("40.00"),
    )
    assert intent is not None
    # Must preserve quantized notional_override directly (40.00), NOT 39.99
    assert intent.max_notional_quote == Decimal("40.00")

    # RiskGuard must APPROVE qty=0.01 even with 4-decimal truncated leverage=1.3333
    guard = RiskGuard(policy)
    ctx = RiskCheckContext(
        daily_realized_pnl=Decimal("0"),
        open_positions_count=0,
        market_precision=prec,
        reference_price=Decimal("4000.00"),
        allocated_equity_quote=Decimal("30"),
        account_equity_quote=Decimal("30"),
    )
    res = guard.validate(intent, ctx)
    assert res.approved is True, f"Unexpected rejection: {res.reasons}"
    assert res.suggested_qty == Decimal("0.01")

    # Hard policy max_leverage (3x -> $90) is still strictly enforced
    excess_intent = _make_intent(
        "small-cap-excess",
        symbol="ETH/USDT:USDT",
        entry=Decimal("4000.00"),
        sl=Decimal("3800.00"),
        tps=[TakeProfitTarget(price=Decimal("4200.00"), ratio=Decimal("1.0"))],
        max_notional_quote=Decimal("120.00"),
        leverage=Decimal("3"),
    )
    res_excess = guard.validate(excess_intent, ctx)
    assert res_excess.approved is True
    assert res_excess.estimated_notional <= Decimal("90.00")
    store.close()


# --------------------------------------------------------------------------- #
# 8. AUD-EX-P0-07: RECONCILIATION_REQUIRED persists used_client_id & blocks chase
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_ex_p0_07_reconciliation_required_persists_cid_and_blocks_duplicate_chase(
    tmp_path: Path,
) -> None:
    from exbot.maker_executor import MakerPlaceOutcome, MakerPlaceStatus

    store = IntentStore(tmp_path / "recon_req.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    backend.set_price("BTC/USDT:USDT", Decimal("100.0"))
    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
        config=RunnerConfig(
            chase_enabled=True,
            chase_interval_sec=0.0,
            chase_max_reprices=3,
        ),
    )

    place_calls = 0

    async def _fake_place_entry_order(*args: Any, **kwargs: Any) -> MakerPlaceOutcome:
        nonlocal place_calls
        place_calls += 1
        return MakerPlaceOutcome(
            status=MakerPlaceStatus.RECONCILIATION_REQUIRED,
            order=None,
            used_client_id="exent-ambig-cid-1",
            reason="ambiguous_network_timeout",
            error=TimeoutError("read timed out"),
        )

    runner._maker_executor.place_entry_order = _fake_place_entry_order  # type: ignore[method-assign]

    intent = _make_intent("ex-p0-07-1", symbol="BTC/USDT:USDT")
    rec = await runner.submit_intent(
        intent,
        precision=_prec(),
        reference_price=Decimal("100.0"),
        ts_ms=1_700_000_000_000,
    )
    assert place_calls == 1
    assert rec.status == IntentStatus.ENTERING
    assert rec.client_order_ids.get("entry_cid") == "exent-ambig-cid-1"
    assert "exent-ambig-cid-1" in (rec.client_order_ids.get("pending_reconcile_cids") or [])

    events = store.list_events(intent.intent_id)
    recon_events = [e for e in events if e.get("event_type") == "entry_reconciliation_required"]
    assert len(recon_events) == 1
    assert recon_events[0]["payload"]["client_id"] == "exent-ambig-cid-1"

    # Next chase tick MUST skip this intent and NOT place a duplicate order
    errs = await runner._chase_entering_intents(1_700_000_010_000, default_precision=_prec())
    assert errs == []
    assert place_calls == 1
    store.close()


def test_aud_sr_p0_04_public_ws_sandbox_resolution(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "ws_sbx.sqlite")

    class _EnvBackend(DryRunBackend):
        exchange = "binance"
        environment = "sandbox"

    pool = PublicMarketWsPool(stale_ms=5_000)
    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=_EnvBackend(),
        public_ws_pool=pool,
    )
    # Fallback to backend.environment == "sandbox"
    assert runner._resolve_public_ws_target("BTC/USDT:USDT") == ("binance", True)
    # Explicit _public_ws_sandbox takes precedence
    runner._public_ws_sandbox = False
    assert runner._resolve_public_ws_target("BTC/USDT:USDT") == ("binance", False)
    runner._public_ws_sandbox = True
    assert runner._resolve_public_ws_target("BTC/USDT:USDT") == ("binance", True)
    store.close()


# --------------------------------------------------------------------------- #
# 9. Round-2 AUD-EX-P0-07: chase_replace_entry preserves entry_cids +
#    reconcile_intent consumes/clears pending_reconcile_cids (single & multi-leg)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_ex_p0_07_chase_replace_preserves_entry_cids_and_reconcile_claims(
    tmp_path: Path,
) -> None:
    from exbot.maker_executor import MakerPlaceOutcome, MakerPlaceStatus

    store = IntentStore(tmp_path / "chase_replace_recon.sqlite")

    class _CidLookupBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=False)
            self.by_cid: Dict[str, OrderResult] = {}

        async def fetch_order_by_client_id(
            self, client_id: str, symbol: str
        ) -> Optional[OrderResult]:
            return self.by_cid.get(client_id)

    backend = _CidLookupBackend()
    backend.set_price("BTC/USDT:USDT", Decimal("100.0"))
    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
        config=RunnerConfig(
            chase_enabled=True,
            chase_interval_sec=0.0,
            chase_max_reprices=3,
            chase_min_step_ticks=1,
            chase_max_slippage_pct=Decimal("0.05"),
        ),
    )

    intent = _make_intent("ex-p0-07-chase-rep", symbol="BTC/USDT:USDT", entry=Decimal("100.0"))
    rec = await runner.submit_intent(
        intent,
        precision=_prec(),
        reference_price=Decimal("100.0"),
        ts_ms=1_700_000_000_000,
    )
    assert rec.status == IntentStatus.ENTERING
    old_eid = rec.entry_order_id
    assert old_eid is not None

    # Move market price so _chase_entering_intents cancels old entry and attempts Track-3 replace
    backend.set_price("BTC/USDT:USDT", Decimal("101.0"))
    ambig_cid = "exent-chase-rep-ambig-1"

    async def _ambig_replace(*args: Any, **kwargs: Any) -> MakerPlaceOutcome:
        return MakerPlaceOutcome(
            status=MakerPlaceStatus.RECONCILIATION_REQUIRED,
            order=None,
            used_client_id=ambig_cid,
            reason="timeout_after_cancel",
            error=TimeoutError("read timed out"),
        )

    runner._maker_executor.place_entry_order = _ambig_replace  # type: ignore[method-assign]

    errs = await runner._chase_entering_intents(1_700_000_010_000, default_precision=_prec())
    assert any(e.get("stage") == "chase_reconciliation_required" for e in errs)

    # Verify entry_cids & pending_reconcile_cids were NOT wiped after loop exit!
    persisted = store.get_intent(intent.intent_id)
    assert persisted is not None
    assert persisted.get_entry_order_ids() == []
    assert ambig_cid in (persisted.client_order_ids.get("pending_reconcile_cids") or [])
    assert ambig_cid in (persisted.client_order_ids.get("entry_cids") or [])
    assert persisted.client_order_ids.get("entry_cid") == ambig_cid

    # Next reconcile_intent finds the order via fetch_order_by_client_id, claims it, and clears pending_reconcile_cids
    claimed_ord = OrderResult(
        id="claimed-chase-ord-1",
        client_id=ambig_cid,
        status=OrderStatus.OPEN,
        side=Side.BUY,
        price=Decimal("100.9"),
        amount=Decimal("10.00"),
        filled=Decimal("0"),
        remaining=Decimal("10.00"),
    )
    backend.orders[claimed_ord.id] = claimed_ord
    backend.by_cid[ambig_cid] = claimed_ord

    reconciled = await runner.reconcile_intent(
        intent.intent_id, precision=_prec(), ts_ms=1_700_000_020_000
    )
    assert "claimed-chase-ord-1" in reconciled.get_entry_order_ids()
    assert not (reconciled.client_order_ids.get("pending_reconcile_cids") or [])
    store.close()


@pytest.mark.asyncio
async def test_aud_ex_p0_07_multileg_pending_reconcile_cids_claim_retry_and_clear(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "multileg_recon.sqlite")

    class _MultiLegBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=False)
            self.cid_responses: Dict[str, Any] = {}

        async def fetch_order_by_client_id(
            self, client_id: str, symbol: str
        ) -> Optional[OrderResult]:
            val = self.cid_responses.get(client_id)
            if isinstance(val, BaseException):
                raise val
            return val

    backend = _MultiLegBackend()
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

    intent = _make_intent("ex-p0-07-multileg", symbol="BTC/USDT:USDT", entry=Decimal("100.0"))
    rec = await runner.submit_intent(
        intent,
        precision=_prec(),
        reference_price=Decimal("100.0"),
        ts_ms=1_700_000_000_000,
    )
    # Leg 1 is already present in entry_order_ids (non-empty!)
    leg1_id = rec.entry_order_id
    assert leg1_id is not None

    # Simulate 3 additional legs in pending_reconcile_cids:
    # - cid_live: found as OPEN order -> claimed & merged into entry_order_ids, removed from pending
    # - cid_err:  raises network error -> kept in pending_reconcile_cids for next tick
    # - cid_dead: returns None (or terminal 0-fill) -> removed from pending_reconcile_cids & entry_cids
    # - cid_canc: returns CANCELED 0-fill -> removed from pending_reconcile_cids & entry_cids
    leg2_ord = OrderResult(
        id="leg2-claimed-1",
        client_id="cid-live",
        status=OrderStatus.OPEN,
        side=Side.BUY,
        price=Decimal("99.5"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("5.00"),
    )
    canc_ord = OrderResult(
        id="leg4-canceled-1",
        client_id="cid-canc",
        status=OrderStatus.CANCELED,
        side=Side.BUY,
        price=Decimal("99.0"),
        amount=Decimal("5.00"),
        filled=Decimal("0"),
        remaining=Decimal("5.00"),
    )
    backend.orders[leg2_ord.id] = leg2_ord
    backend.cid_responses = {
        "cid-live": leg2_ord,
        "cid-err": TimeoutError("temporary network glitch"),
        "cid-dead": None,
        "cid-canc": canc_ord,
    }

    rec.client_order_ids["pending_reconcile_cids"] = ["cid-live", "cid-err", "cid-dead", "cid-canc"]
    rec.client_order_ids["entry_cids"] = list(rec.client_order_ids.get("entry_cids") or []) + [
        "cid-live",
        "cid-err",
        "cid-dead",
        "cid-canc",
    ]
    store.upsert_intent(rec)

    out1 = await runner.reconcile_intent(
        intent.intent_id, precision=_prec(), ts_ms=1_700_000_010_000
    )
    eids1 = out1.get_entry_order_ids()
    assert leg1_id in eids1
    assert "leg2-claimed-1" in eids1
    assert "leg4-canceled-1" not in eids1
    # Only cid-err remains pending; dead & canceled & claimed were removed
    assert out1.client_order_ids.get("pending_reconcile_cids") == ["cid-err"]
    assert "cid-dead" not in (out1.client_order_ids.get("entry_cids") or [])
    assert "cid-canc" not in (out1.client_order_ids.get("entry_cids") or [])

    # Next tick: cid-err resolves to None -> pending_reconcile_cids fully cleared
    backend.cid_responses["cid-err"] = None
    out2 = await runner.reconcile_intent(
        intent.intent_id, precision=_prec(), ts_ms=1_700_000_020_000
    )
    assert not (out2.client_order_ids.get("pending_reconcile_cids") or [])
    assert "cid-err" not in (out2.client_order_ids.get("entry_cids") or [])
    store.close()
