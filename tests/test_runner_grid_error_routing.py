# -*- coding: utf-8 -*-
"""Wave 1A Module 1 (§3.1.2 - §3.1.4) 验收测试：runner 异常分诊、Fail-Closed 与平仓/SL/net 闭环。"""

from __future__ import annotations

import asyncio
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from exbot.intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.planner import (
    _ALNUM_STRATEGY_CID_RE,
    _ROLE_TAG_MAP,
    PlannedOrder,
    make_strategy_client_id,
)
from exbot.risk import AccountRiskPolicy
from exbot.runner import (
    ExecutionRunner,
    OrderErrorAction,
    RunnerConfig,
    _extract_leg_position_qty,
)
from exbot.store import IntentRecord, IntentStore
from exexec.exchanges.base import (
    GridAuthError,
    GridExchangeError,
    GridNetworkTimeoutError,
    GridNotSupported,
    GridOrderRejected,
    GridRateLimitError,
    GridTemporaryNetworkError,
)
from exexec.models import (
    Balance,
    MarginMode,
    MarketPrecision,
    OrderResult,
    OrderStatus,
    Position,
    Side,
    Ticker,
)

OKX_CID_RE = re.compile(r"^[A-Za-z0-9]{1,32}$")

PRECISION = MarketPrecision(
    price_tick=Decimal("0.1"),
    amount_step=Decimal("0.001"),
    min_amount=Decimal("0.001"),
    min_notional=Decimal("5"),
    contract_size=Decimal("1"),
)


def _make_intent(
    intent_id: str = "intent-w1a-001",
    *,
    direction: TradeDirection = TradeDirection.LONG,
    execution_mode: ExecutionMode = ExecutionMode.BRACKET,
    strategy_id: Optional[str] = "RBOT",
    entry_price: Decimal = Decimal("50000"),
    stop_loss: Decimal = Decimal("49000"),
    entry_zone: Optional[tuple] = None,
    dry_run: bool = False,
) -> TradeIntent:
    if direction == TradeDirection.SHORT and stop_loss < entry_price:
        stop_loss = Decimal("51000")
    tp_price = Decimal("52000") if direction == TradeDirection.LONG else Decimal("48000")
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol="BTC/USDT:USDT",
        market_type=MarginMode.ISOLATED,
        direction=direction,
        execution_mode=execution_mode,
        entry_price=entry_price,
        entry_zone=entry_zone,
        stop_loss=stop_loss,
        take_profits=(TakeProfitTarget(price=tp_price, ratio=Decimal("1")),),
        risk_budget_quote=Decimal("100"),
        max_notional_quote=Decimal("5000"),
        leverage=Decimal("3"),
        strategy_id=strategy_id,
        account_id="acc1",
        dry_run=dry_run,
    )


def _make_runner(
    tmp_path: Path,
    backend: Any,
    *,
    api_error_pause_threshold: int = 3,
    hedge_mode: bool = True,
    confirm_live: bool = True,
    client_id_prefix: Optional[str] = "acc1",
) -> ExecutionRunner:
    store = IntentStore(tmp_path / "runner_state.sqlite")
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("2000"),
        max_open_positions=10,
        allow_live=True,
        max_leverage=Decimal("10"),
    )
    cfg = RunnerConfig(
        confirm_live=confirm_live,
        shadow_mode=False,
        api_error_pause_threshold=api_error_pause_threshold,
        chase_enabled=False,
        chase_max_reprices=0,
    )
    return ExecutionRunner(
        backend=backend,
        store=store,
        policy=policy,
        config=cfg,
        account_id="acc1",
        client_id_prefix=client_id_prefix,
        hedge_mode=hedge_mode,
    )


class _StubBackend:
    """可编程模拟后端，用于覆盖各类异常、平仓与对账路径。"""

    def __init__(self) -> None:
        self.placed: List[PlannedOrder] = []
        self.closed_market_calls: List[Dict[str, Any]] = []
        self.canceled: List[str] = []
        self.orders_by_id: Dict[str, OrderResult] = {}
        self.orders_by_cid: Dict[str, Optional[OrderResult]] = {}
        self.positions: List[Position] = []
        self.fetch_positions_error: Optional[BaseException] = None
        self.place_order_hook: Optional[Any] = None
        self.close_market_hook: Optional[Any] = None
        self.fetch_order_hook: Optional[Any] = None
        self._seq = 0

    def _next_id(self, prefix: str = "ord") -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    async def fetch_balance(self, currency: str = "USDT") -> Dict[str, Balance]:
        return {
            "USDT": Balance(
                currency="USDT",
                free=Decimal("10000"),
                used=Decimal("0"),
                total=Decimal("10000"),
            )
        }

    async def fetch_ticker(self, symbol: str) -> Ticker:
        return Ticker(
            symbol=symbol,
            bid=Decimal("50000"),
            ask=Decimal("50000.5"),
            last=Decimal("50000"),
            ts_ms=1_700_000_000_000,
        )

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        if self.fetch_positions_error is not None:
            raise self.fetch_positions_error
        if symbol is None:
            return list(self.positions)
        return [p for p in self.positions if p.symbol == symbol]

    async def place_order(self, order: PlannedOrder) -> OrderResult:
        self.placed.append(order)
        if self.place_order_hook is not None:
            return await self.place_order_hook(order)
        oid = self._next_id(order.role)
        status = OrderStatus.CLOSED if order.order_type == "market" else OrderStatus.OPEN
        filled = order.qty if status == OrderStatus.CLOSED else Decimal("0")
        res = OrderResult(
            id=oid,
            client_id=order.client_id,
            status=status,
            side=order.side,
            price=order.price or Decimal("50000"),
            amount=order.qty,
            filled=filled,
            remaining=order.qty - filled,
            avg_price=order.price or Decimal("50000") if filled > 0 else None,
        )
        self.orders_by_id[oid] = res
        if order.client_id:
            self.orders_by_cid[order.client_id] = res
        return res

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        self.closed_market_calls.append(
            {
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "client_id": client_id,
                "position_side": position_side,
            }
        )
        if self.close_market_hook is not None:
            return await self.close_market_hook(symbol, side, qty, client_id=client_id, position_side=position_side)
        oid = self._next_id("em")
        res = OrderResult(
            id=oid,
            client_id=client_id,
            status=OrderStatus.CLOSED,
            side=side,
            price=Decimal("50000"),
            amount=qty,
            filled=qty,
            remaining=Decimal("0"),
            avg_price=Decimal("50000"),
        )
        self.orders_by_id[oid] = res
        if client_id:
            self.orders_by_cid[client_id] = res
        return res

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        self.canceled.append(order_id)
        existing = self.orders_by_id.get(order_id)
        if existing is not None:
            canceled = OrderResult(
                id=existing.id,
                client_id=existing.client_id,
                status=OrderStatus.CANCELED,
                side=existing.side,
                price=existing.price,
                amount=existing.amount,
                filled=existing.filled,
                remaining=Decimal("0"),
                avg_price=existing.avg_price,
            )
            self.orders_by_id[order_id] = canceled
            return canceled
        return OrderResult(
            id=order_id,
            client_id=None,
            status=OrderStatus.CANCELED,
            side=Side.SELL,
            price=Decimal("49000"),
            amount=Decimal("0"),
            filled=Decimal("0"),
            remaining=Decimal("0"),
        )

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        if self.fetch_order_hook is not None:
            return await self.fetch_order_hook(order_id, symbol)
        return self.orders_by_id[order_id]

    async def fetch_order_by_client_id(self, client_id: str, symbol: str) -> Optional[OrderResult]:
        return self.orders_by_cid.get(client_id)


# --------------------------------------------------------------------------- #
# 1. 连续 10 次 429 / TemporaryNetwork / OrderRejected 绝不累加 _consecutive_api_errors
# --------------------------------------------------------------------------- #

def test_rate_limit_and_temp_network_and_order_rejected_never_pause_account(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path, _StubBackend(), api_error_pause_threshold=2)
    try:
        for i in range(10):
            act = runner._record_api_error(
                "reconcile_fetch_entry",
                "429 Too Many Requests",
                exc=GridRateLimitError("binance", "fetch_order", "429 Too Many Requests"),
            )
            assert act == OrderErrorAction.RATE_LIMIT_BACKOFF
        assert runner.consecutive_api_errors == 0
        assert runner._rate_limit_429_total == 10
        assert runner._last_rate_limit_backoff_s == 16.0
        assert runner.paused is False

        for i in range(10):
            act = runner._record_api_error(
                "reconcile_fetch_entry",
                "Temporary network failure",
                exc=GridTemporaryNetworkError("binance", "fetch_order", "DNS failed", payload={"outcome_unknown": False}),
            )
            assert act == OrderErrorAction.TEMP_NETWORK_BACKOFF
        assert runner.consecutive_api_errors == 0
        assert runner._transient_network_errors_total == 10
        assert runner.paused is False

        # Post-Only 拒单不计入策略拒单计数也不累加账号错误
        po_exc = GridOrderRejected("okx", "create_order", "post only rejected", payload={"reason": "post_only"})
        assert runner._record_api_error("submit_intent", str(po_exc), exc=po_exc) == OrderErrorAction.STRATEGY_REJECT
        assert runner._strategy_order_rejects_total == 0
        assert runner.consecutive_api_errors == 0

        # 非 Post-Only 业务拒单不累加账号 _consecutive_api_errors
        biz_exc = GridOrderRejected("binance", "create_order", "-4061 order position side mismatch")
        for _ in range(5):
            assert runner._record_api_error("submit_intent", str(biz_exc), exc=biz_exc) == OrderErrorAction.STRATEGY_REJECT
        assert runner._strategy_order_rejects_total == 5
        assert runner.consecutive_api_errors == 0
        assert runner.paused is False
    finally:
        runner.store.close()


# --------------------------------------------------------------------------- #
# 2. GridAuthError 1 次即触发 self.pause
# --------------------------------------------------------------------------- #

def test_auth_error_pauses_account_immediately(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path, _StubBackend(), api_error_pause_threshold=5)
    try:
        auth_exc = GridAuthError("binance", "fetch_balance", "Invalid API-key")
        act = runner._record_api_error("submit_fetch_balance", str(auth_exc), exc=auth_exc)
        assert act == OrderErrorAction.ACCOUNT_PAUSE
        assert runner.paused is True
        assert runner.pause_reason == "auth_error:submit_fetch_balance"
        assert runner.consecutive_api_errors == 0
    finally:
        runner.store.close()


# --------------------------------------------------------------------------- #
# 3. GridNetworkTimeoutError 写入 pending_reconcile_cids 且绝不重发、绝不累加错误
# --------------------------------------------------------------------------- #

def test_network_timeout_queues_pending_reconcile_cids_without_retry(tmp_path: Path) -> None:
    async def _run() -> None:
        backend = _StubBackend()

        async def _timeout_place(order: PlannedOrder) -> OrderResult:
            raise GridNetworkTimeoutError(
                "binance",
                "create_order",
                "Connection reset by peer",
                payload={"reason": "network_outcome_unknown", "outcome_unknown": True},
            )

        backend.place_order_hook = _timeout_place
        runner = _make_runner(tmp_path, backend, api_error_pause_threshold=2)
        try:
            intent = _make_intent("intent-timeout-001")
            rec = await runner.submit_intent(
                intent,
                account_equity_quote=Decimal("10000"),
                precision=PRECISION,
                reference_price=Decimal("50000"),
            )
            assert len(backend.placed) == 1  # 严禁裸重试
            assert rec.status == IntentStatus.ENTERING
            pending = rec.client_order_ids.get("pending_reconcile_cids")
            assert isinstance(pending, list) and len(pending) == 1
            assert pending[0] == backend.placed[0].client_id
            assert runner.consecutive_api_errors == 0
            assert runner.paused is False
        finally:
            runner.store.close()

    asyncio.run(_run())


# --------------------------------------------------------------------------- #
# 4. reconcile_all 遇 GridNotSupported 置 positions_fetch_ok=False 且不触发误漂移暂停
# --------------------------------------------------------------------------- #

def test_reconcile_all_grid_not_supported_is_fail_closed(tmp_path: Path) -> None:
    async def _run() -> None:
        backend = _StubBackend()
        backend.fetch_positions_error = GridNotSupported("okx", "fetch_positions", "spot has no positions")
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent("intent-gns-001")
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=False,
                suggested_qty="0.05",
                filled_qty="0.05",
                avg_entry_price="50000",
                entry_order_id="e-1",
                stop_order_id="sl-1",
                effective_leverage="3",
                created_ts_ms=1_700_000_000_000,
                updated_ts_ms=1_700_000_000_000,
            )
            backend.orders_by_id["e-1"] = OrderResult(
                id="e-1", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
                price=Decimal("50000"), amount=Decimal("0.05"), filled=Decimal("0.05"),
                remaining=Decimal("0"), avg_price=Decimal("50000"),
            )
            backend.orders_by_id["sl-1"] = OrderResult(
                id="sl-1", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
                price=Decimal("49000"), amount=Decimal("0.05"), filled=Decimal("0"),
                remaining=Decimal("0.05"),
            )
            runner.store.upsert_intent(rec)

            summary = await runner.reconcile_all(
                precision_by_symbol={"BTC/USDT:USDT": PRECISION},
                default_precision=PRECISION,
            )
            assert runner.paused is False
            assert len(summary.orphan_positions) == 0
            assert summary.closed_intents == 0
            assert any(
                e.get("stage") == "fetch_positions" and "not_supported:" in str(e.get("error", ""))
                for e in summary.errors
            )
        finally:
            runner.store.close()

    asyncio.run(_run())


# --------------------------------------------------------------------------- #
# 5. _force_close_intent 超时入队 pending_reconcile_cids/meta + reconcile_intent 分流认领
#    以及非超时明确拒单补挂止损
# --------------------------------------------------------------------------- #

def test_force_close_timeout_queues_meta_and_reconcile_settles_close(tmp_path: Path) -> None:
    async def _run() -> None:
        backend = _StubBackend()
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent("intent-fc-timeout-001")
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=False,
                suggested_qty="0.05",
                filled_qty="0.05",
                avg_entry_price="50000",
                entry_order_id="e-fc-1",
                stop_order_id="sl-fc-1",
                effective_leverage="3",
                created_ts_ms=1_700_000_000_000,
                updated_ts_ms=1_700_000_000_000,
            )
            backend.orders_by_id["e-fc-1"] = OrderResult(
                id="e-fc-1", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
                price=Decimal("50000"), amount=Decimal("0.05"), filled=Decimal("0.05"),
                remaining=Decimal("0"), avg_price=Decimal("50000"),
            )
            backend.orders_by_id["sl-fc-1"] = OrderResult(
                id="sl-fc-1", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
                price=Decimal("49000"), amount=Decimal("0.05"), filled=Decimal("0"),
                remaining=Decimal("0.05"),
            )
            runner.store.upsert_intent(rec)

            async def _timeout_close(symbol, side, qty, *, client_id=None, position_side=None):
                raise GridNetworkTimeoutError(
                    "binance",
                    "close_position_market",
                    "Connection reset by peer",
                    payload={"reason": "network_outcome_unknown", "outcome_unknown": True},
                )

            backend.close_market_hook = _timeout_close

            with pytest.raises(GridNetworkTimeoutError):
                await runner.force_exit_intent(
                    intent.intent_id,
                    precision=PRECISION,
                    reason="test_emergency_timeout",
                    event_type="auto_exit_executed",
                    emergency=True,
                    cancel_sl_first=True,
                )

            after = runner.store.get_intent(intent.intent_id)
            assert after is not None
            assert after.status == IntentStatus.CLOSING
            assert after.stop_order_id is None
            pending_cids = after.client_order_ids.get("pending_reconcile_cids")
            assert isinstance(pending_cids, list) and len(pending_cids) == 1
            assert all(isinstance(c, str) for c in pending_cids)
            close_cid = pending_cids[0]
            assert OKX_CID_RE.match(close_cid)
            meta = after.client_order_ids.get("pending_reconcile_meta", {}).get(close_cid)
            assert isinstance(meta, dict)
            assert meta["role"] == "emergency_close"
            assert Decimal(meta["qty"]) == Decimal("0.05")
            assert runner.consecutive_api_errors == 0

            # 交易所实际已全额成交该平仓单 -> reconcile_intent 认领并结单 CLOSED
            backend.orders_by_cid[close_cid] = OrderResult(
                id="close-ord-99",
                client_id=close_cid,
                status=OrderStatus.CLOSED,
                side=Side.SELL,
                price=Decimal("50100"),
                amount=Decimal("0.05"),
                filled=Decimal("0.05"),
                remaining=Decimal("0"),
                avg_price=Decimal("50100"),
            )
            reconciled = await runner.reconcile_intent(intent.intent_id, precision=PRECISION)
            assert reconciled.status == IntentStatus.CLOSED
            assert Decimal(reconciled.closed_qty) == Decimal("0.05")
            assert "pending_reconcile_cids" not in reconciled.client_order_ids
            assert "pending_reconcile_meta" not in reconciled.client_order_ids
        finally:
            runner.store.close()

    asyncio.run(_run())


def test_force_close_explicit_reject_restores_stop_loss(tmp_path: Path) -> None:
    async def _run() -> None:
        backend = _StubBackend()
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent("intent-fc-rej-001")
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=False,
                suggested_qty="0.05",
                filled_qty="0.05",
                avg_entry_price="50000",
                entry_order_id="e-rej-1",
                stop_order_id="sl-rej-1",
                effective_leverage="3",
                created_ts_ms=1_700_000_000_000,
                updated_ts_ms=1_700_000_000_000,
            )
            backend.orders_by_id["e-rej-1"] = OrderResult(
                id="e-rej-1", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
                price=Decimal("50000"), amount=Decimal("0.05"), filled=Decimal("0.05"),
                remaining=Decimal("0"), avg_price=Decimal("50000"),
            )
            backend.orders_by_id["sl-rej-1"] = OrderResult(
                id="sl-rej-1", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
                price=Decimal("49000"), amount=Decimal("0.05"), filled=Decimal("0"),
                remaining=Decimal("0.05"),
            )
            runner.store.upsert_intent(rec)

            async def _reject_close(symbol, side, qty, *, client_id=None, position_side=None):
                raise GridOrderRejected("binance", "close_position_market", "invalid qty precision")

            backend.close_market_hook = _reject_close

            with pytest.raises(GridOrderRejected):
                await runner.force_exit_intent(
                    intent.intent_id,
                    precision=PRECISION,
                    reason="test_explicit_reject",
                    event_type="auto_exit_executed",
                    emergency=True,
                    cancel_sl_first=True,
                )

            after = runner.store.get_intent(intent.intent_id)
            assert after is not None
            assert after.stop_order_id is not None  # 已尽力补挂保护性止损
            assert any(o.role == "stop_loss" for o in backend.placed)
            assert "pending_reconcile_cids" not in after.client_order_ids
        finally:
            runner.store.close()

    asyncio.run(_run())


# --------------------------------------------------------------------------- #
# 6. 多腿入场首腿已成交、次腿 RECONCILIATION_REQUIRED 不跳过 L2960 原生 SL 挂载
# --------------------------------------------------------------------------- #

def test_multileg_partial_fill_reconciliation_required_still_places_sl(tmp_path: Path) -> None:
    async def _run() -> None:
        backend = _StubBackend()
        entry_call_count = 0

        async def _hook(order: PlannedOrder) -> OrderResult:
            nonlocal entry_call_count
            if order.role == "entry":
                entry_call_count += 1
                if entry_call_count == 1:
                    oid = backend._next_id("entry")
                    res = OrderResult(
                        id=oid,
                        client_id=order.client_id,
                        status=OrderStatus.CLOSED,
                        side=order.side,
                        price=order.price or Decimal("50000"),
                        amount=order.qty,
                        filled=order.qty,
                        remaining=Decimal("0"),
                        avg_price=order.price or Decimal("50000"),
                    )
                    backend.orders_by_id[oid] = res
                    return res
                raise GridNetworkTimeoutError(
                    "binance",
                    "create_order",
                    "Connection reset by peer on leg 2",
                    payload={"reason": "network_outcome_unknown", "outcome_unknown": True},
                )
            # SL 订单正常受理
            oid = backend._next_id(order.role)
            res = OrderResult(
                id=oid,
                client_id=order.client_id,
                status=OrderStatus.OPEN,
                side=order.side,
                price=order.price or Decimal("49000"),
                amount=order.qty,
                filled=Decimal("0"),
                remaining=order.qty,
            )
            backend.orders_by_id[oid] = res
            return res

        backend.place_order_hook = _hook
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent(
                "intent-dca-sl-001",
                execution_mode=ExecutionMode.DCA,
                entry_zone=(Decimal("49500"), Decimal("50000")),
            )
            rec = await runner.submit_intent(
                intent,
                account_equity_quote=Decimal("10000"),
                precision=PRECISION,
                reference_price=Decimal("50000"),
            )
            assert Decimal(rec.filled_qty) > Decimal("0")
            assert rec.stop_order_id is not None  # 绝不跳过 L2960 原生 SL 挂载
            assert len(rec.tp_order_ids) == 0      # 认领完成前暂不挂 TP
            assert len(rec.client_order_ids.get("pending_reconcile_cids") or []) == 1
            sl_orders = [o for o in backend.placed if o.role == "stop_loss"]
            assert len(sl_orders) == 1
            assert sl_orders[0].qty == Decimal(rec.filled_qty)
        finally:
            runner.store.close()

    asyncio.run(_run())


# --------------------------------------------------------------------------- #
# 7. _heal_missing_stop_loss 与 _extract_leg_position_qty 单向 "net" 仓位兼容
# --------------------------------------------------------------------------- #

def test_extract_leg_position_qty_supports_net_long_and_short() -> None:
    net_long = [Position(symbol="BTC/USDT:USDT", side="net", contracts=Decimal("0.05"))]
    net_short = [Position(symbol="BTC/USDT:USDT", side="net", contracts=Decimal("-0.03"))]
    assert _extract_leg_position_qty(net_long, "BTC/USDT:USDT", "long") == Decimal("0.05")
    assert _extract_leg_position_qty(net_long, "BTC/USDT:USDT", "short") == Decimal("0")
    assert _extract_leg_position_qty(net_short, "BTC/USDT:USDT", "short") == Decimal("0.03")
    assert _extract_leg_position_qty(net_short, "BTC/USDT:USDT", "long") == Decimal("0")


def test_heal_missing_stop_loss_does_not_misjudge_net_position_as_flat(tmp_path: Path) -> None:
    async def _run() -> None:
        backend = _StubBackend()
        # 单向模式下交易所返回 side="net", contracts > 0（多仓）
        backend.positions = [
            Position(symbol="BTC/USDT:USDT", side="net", contracts=Decimal("0.05"))
        ]

        async def _reject_sl(order: PlannedOrder) -> OrderResult:
            raise GridOrderRejected("binance", "create_stop_limit_order", "-2022 ReduceOnly Order is rejected")

        backend.place_order_hook = _reject_sl
        runner = _make_runner(tmp_path, backend, hedge_mode=False)
        try:
            intent = _make_intent("intent-net-sl-001", direction=TradeDirection.LONG)
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=False,
                suggested_qty="0.05",
                filled_qty="0.05",
                avg_entry_price="50000",
                entry_order_id="e-net-1",
                stop_order_id=None,
                effective_leverage="3",
                created_ts_ms=1_700_000_000_000,
                updated_ts_ms=1_700_000_000_000,
            )
            runner.store.upsert_intent(rec)

            await runner._heal_missing_stop_loss(
                rec,
                PRECISION,
                1_700_000_001_000,
            )
            # 绝不误判为零仓而加入 _flat_sl_mismatch_intent_ids 或触发 missing_sl_position_mismatch 暂停
            assert intent.intent_id not in runner._flat_sl_mismatch_intent_ids
            assert runner.pause_reason != "missing_sl_position_mismatch"
            # 因为补挂 SL 失败且实仓仍在，降级执行了紧急平仓保护
            assert len(backend.closed_market_calls) == 1
        finally:
            runner.store.close()

    asyncio.run(_run())


# --------------------------------------------------------------------------- #
# 8. 4 处应急平仓/Failsafe 均产出 OKX 合规纯字母数字 client_id 且 seq 递增不撞号
#    + submit_intent place_order(market, reduce_only=True) 回退
# --------------------------------------------------------------------------- #

def test_role_tag_map_and_close_client_ids_okx_safe_monotonic(tmp_path: Path) -> None:
    assert _ROLE_TAG_MAP["trailing_stop"] == "tr"
    assert _ROLE_TAG_MAP["sl_failsafe"] == "sf"

    cid_tr = make_strategy_client_id("acc1", "RBOT", "trailing_stop", "intent-abc-123", seq=1)
    cid_sf = make_strategy_client_id("acc1", "RBOT", "sl_failsafe", "intent-abc-123", seq=2)
    assert OKX_CID_RE.match(cid_tr) and _ALNUM_STRATEGY_CID_RE.match(cid_tr)
    assert OKX_CID_RE.match(cid_sf) and _ALNUM_STRATEGY_CID_RE.match(cid_sf)
    assert "RtrH" in cid_tr
    assert "RsfH" in cid_sf

    runner = _make_runner(tmp_path, _StubBackend())
    try:
        intent = _make_intent("intent-cid-seq-001", strategy_id="RBOT")
        rec = IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="0.05",
            filled_qty="0.05",
            effective_leverage="3",
            created_ts_ms=1_700_000_000_000,
            updated_ts_ms=1_700_000_000_000,
        )
        c1 = runner._next_close_client_id(rec, "emergency_close")
        c2 = runner._next_close_client_id(rec, "sl_failsafe")
        c3 = runner._next_close_client_id(rec, "force_exit")
        c4 = runner._next_close_client_id(rec, "emergency_close")

        for cid in (c1, c2, c3, c4):
            assert OKX_CID_RE.match(cid), f"invalid OKX cid: {cid}"
            assert _ALNUM_STRATEGY_CID_RE.match(cid), f"invalid strategy cid: {cid}"
        assert len({c1, c2, c3, c4}) == 4  # 递增 seq 绝不撞号
        assert c1.endswith("Q1")
        assert c2.endswith("Q2")
        assert c3.endswith("Q3")
        assert c4.endswith("Q4")
    finally:
        runner.store.close()


def test_submit_intent_emergency_close_falls_back_to_place_order_market(tmp_path: Path) -> None:
    async def _run() -> None:
        class _NoMarketCloseBackend(_StubBackend):
            close_position_market = None  # type: ignore[assignment]

        backend = _NoMarketCloseBackend()

        async def _hook(order: PlannedOrder) -> OrderResult:
            if order.role == "entry":
                oid = backend._next_id("entry")
                res = OrderResult(
                    id=oid,
                    client_id=order.client_id,
                    status=OrderStatus.CLOSED,
                    side=order.side,
                    price=order.price or Decimal("50000"),
                    amount=order.qty,
                    filled=order.qty,
                    remaining=Decimal("0"),
                    avg_price=order.price or Decimal("50000"),
                )
                backend.orders_by_id[oid] = res
                return res
            if order.role == "stop_loss":
                raise GridOrderRejected("binance", "create_stop_limit_order", "sl rejected")
            # 回退到 place_order(market, reduce_only=True)
            oid = backend._next_id("em-fallback")
            res = OrderResult(
                id=oid,
                client_id=order.client_id,
                status=OrderStatus.CLOSED,
                side=order.side,
                price=Decimal("50000"),
                amount=order.qty,
                filled=order.qty,
                remaining=Decimal("0"),
                avg_price=Decimal("50000"),
            )
            backend.orders_by_id[oid] = res
            return res

        backend.place_order_hook = _hook
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent("intent-fallback-em-001", strategy_id="RBOT")
            with pytest.raises(GridOrderRejected):
                await runner.submit_intent(
                    intent,
                    account_equity_quote=Decimal("10000"),
                    precision=PRECISION,
                    reference_price=Decimal("50000"),
                )
            em_orders = [o for o in backend.placed if o.role == "emergency_close"]
            assert len(em_orders) == 1
            assert em_orders[0].order_type == "market"
            assert em_orders[0].reduce_only is True
            assert em_orders[0].client_id is not None
            assert OKX_CID_RE.match(em_orders[0].client_id)
            assert _ALNUM_STRATEGY_CID_RE.match(em_orders[0].client_id)
        finally:
            runner.store.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 12. reconcile_intent 平仓 pending_reconcile_cids 状态机 3 大边界分支
# ---------------------------------------------------------------------------


def test_reconcile_close_cid_not_found_reverts_closing_to_active(tmp_path: Path) -> None:
    """found is None：必须清空 close_order_id 并回退 ACTIVE，消除 CLOSING 孤岛死锁。"""
    async def _run() -> None:
        backend = _StubBackend()
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent("intent-close-none-001")
            close_cid = "acc1SrbotRecH11111111Q1"
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.CLOSING,
                intent=intent,
                dry_run=False,
                suggested_qty="0.05",
                filled_qty="0.05",
                closed_qty="0",
                avg_entry_price="50000",
                entry_order_id="e-none-1",
                stop_order_id=None,
                close_order_id=None,
                effective_leverage="3",
                created_ts_ms=1_700_000_000_000,
                updated_ts_ms=1_700_000_000_000,
                client_order_ids={
                    "pending_reconcile_cids": [close_cid],
                    "pending_reconcile_meta": {
                        close_cid: {"role": "emergency_close", "qty": "0.05", "ts_ms": 1_700_000_000_000}
                    },
                    "close_cid": close_cid,
                },
            )
            backend.orders_by_id["e-none-1"] = OrderResult(
                id="e-none-1", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
                price=Decimal("50000"), amount=Decimal("0.05"), filled=Decimal("0.05"),
                remaining=Decimal("0"), avg_price=Decimal("50000"),
            )
            # 交易所未查到该 close_cid -> found is None
            backend.orders_by_cid[close_cid] = None
            runner.store.upsert_intent(rec)

            reconciled = await runner.reconcile_intent(intent.intent_id, precision=PRECISION)
            assert reconciled.status == IntentStatus.ACTIVE
            assert reconciled.close_order_id is None
            assert "pending_reconcile_cids" not in reconciled.client_order_ids
            assert "pending_reconcile_meta" not in reconciled.client_order_ids
        finally:
            runner.store.close()

    asyncio.run(_run())


def test_reconcile_close_cid_terminal_zero_fill_reverts_closing_to_active(tmp_path: Path) -> None:
    """found.is_terminal and found.filled <= 0：必须清空 close_order_id 并回退 ACTIVE。"""
    async def _run() -> None:
        backend = _StubBackend()
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent("intent-close-zero-001")
            close_cid = "acc1SrbotRecH22222222Q1"
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.CLOSING,
                intent=intent,
                dry_run=False,
                suggested_qty="0.05",
                filled_qty="0.05",
                closed_qty="0",
                avg_entry_price="50000",
                entry_order_id="e-zero-1",
                stop_order_id=None,
                close_order_id="stale-close-id",
                effective_leverage="3",
                created_ts_ms=1_700_000_000_000,
                updated_ts_ms=1_700_000_000_000,
                client_order_ids={
                    "pending_reconcile_cids": [close_cid],
                    "pending_reconcile_meta": {
                        close_cid: {"role": "force_exit", "qty": "0.05", "ts_ms": 1_700_000_000_000}
                    },
                    "close_cid": close_cid,
                },
            )
            backend.orders_by_id["e-zero-1"] = OrderResult(
                id="e-zero-1", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
                price=Decimal("50000"), amount=Decimal("0.05"), filled=Decimal("0.05"),
                remaining=Decimal("0"), avg_price=Decimal("50000"),
            )
            backend.orders_by_cid[close_cid] = OrderResult(
                id="close-canceled-0",
                client_id=close_cid,
                status=OrderStatus.CANCELED,
                side=Side.SELL,
                price=Decimal("50000"),
                amount=Decimal("0.05"),
                filled=Decimal("0"),
                remaining=Decimal("0.05"),
            )
            runner.store.upsert_intent(rec)

            reconciled = await runner.reconcile_intent(intent.intent_id, precision=PRECISION)
            assert reconciled.status == IntentStatus.ACTIVE
            assert reconciled.close_order_id is None
            assert Decimal(reconciled.closed_qty) == Decimal("0")
            assert "pending_reconcile_cids" not in reconciled.client_order_ids
        finally:
            runner.store.close()

    asyncio.run(_run())


def test_reconcile_close_cid_terminal_partial_fill_closed_status_does_not_misclose(tmp_path: Path) -> None:
    """终态部分成交且 status=CLOSED：绝不写入 close_order_id 穿透 L5357 误结单，必须回退 ACTIVE。"""
    async def _run() -> None:
        backend = _StubBackend()
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent("intent-close-partial-001")
            close_cid = "acc1SrbotRecH33333333Q1"
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.CLOSING,
                intent=intent,
                dry_run=False,
                suggested_qty="0.05",
                filled_qty="0.05",
                closed_qty="0",
                avg_entry_price="50000",
                entry_order_id="e-part-1",
                stop_order_id=None,
                close_order_id=None,
                effective_leverage="3",
                created_ts_ms=1_700_000_000_000,
                updated_ts_ms=1_700_000_000_000,
                client_order_ids={
                    "pending_reconcile_cids": [close_cid],
                    "pending_reconcile_meta": {
                        close_cid: {"role": "emergency_close", "qty": "0.05", "ts_ms": 1_700_000_000_000}
                    },
                    "close_cid": close_cid,
                },
            )
            backend.orders_by_id["e-part-1"] = OrderResult(
                id="e-part-1", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
                price=Decimal("50000"), amount=Decimal("0.05"), filled=Decimal("0.05"),
                remaining=Decimal("0"), avg_price=Decimal("50000"),
            )
            # 模拟交易所将部分成交的平仓单直接标记为 status=CLOSED（如 IOC / 撮合截断）
            partial_close_ord = OrderResult(
                id="close-partial-closed-99",
                client_id=close_cid,
                status=OrderStatus.CLOSED,
                side=Side.SELL,
                price=Decimal("50100"),
                amount=Decimal("0.05"),
                filled=Decimal("0.02"),
                remaining=Decimal("0.03"),
                avg_price=Decimal("50100"),
            )
            backend.orders_by_cid[close_cid] = partial_close_ord
            backend.orders_by_id[partial_close_ord.id] = partial_close_ord
            runner.store.upsert_intent(rec)

            reconciled = await runner.reconcile_intent(intent.intent_id, precision=PRECISION)
            # 绝不能被误结为 CLOSED 留下 0.03 实盘裸仓
            assert reconciled.status == IntentStatus.ACTIVE
            assert reconciled.close_order_id is None
            assert Decimal(reconciled.closed_qty) == Decimal("0.02")
            assert "pending_reconcile_cids" not in reconciled.client_order_ids
        finally:
            runner.store.close()

    asyncio.run(_run())


def test_force_close_temp_network_error_restores_stop_loss(tmp_path: Path) -> None:
    """预建连失败（GridTemporaryNetworkError 且 outcome_unknown=False）撤 SL 后必须补挂保护性止损。"""
    async def _run() -> None:
        backend = _StubBackend()
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent("intent-fc-tempnet-001")
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.ACTIVE,
                intent=intent,
                dry_run=False,
                suggested_qty="0.05",
                filled_qty="0.05",
                avg_entry_price="50000",
                entry_order_id="e-tn-1",
                stop_order_id="sl-tn-1",
                effective_leverage="3",
                created_ts_ms=1_700_000_000_000,
                updated_ts_ms=1_700_000_000_000,
            )
            backend.orders_by_id["e-tn-1"] = OrderResult(
                id="e-tn-1", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
                price=Decimal("50000"), amount=Decimal("0.05"), filled=Decimal("0.05"),
                remaining=Decimal("0"), avg_price=Decimal("50000"),
            )
            backend.orders_by_id["sl-tn-1"] = OrderResult(
                id="sl-tn-1", client_id=None, status=OrderStatus.OPEN, side=Side.SELL,
                price=Decimal("49000"), amount=Decimal("0.05"), filled=Decimal("0"),
                remaining=Decimal("0.05"),
            )
            runner.store.upsert_intent(rec)

            async def _pre_connect_fail(symbol, side, qty, *, client_id=None, position_side=None):
                raise GridTemporaryNetworkError(
                    "binance",
                    "close_position_market",
                    "Temporary failure in name resolution",
                    payload={"outcome_unknown": False},
                )

            backend.close_market_hook = _pre_connect_fail

            with pytest.raises(GridTemporaryNetworkError):
                await runner.force_exit_intent(
                    intent.intent_id,
                    precision=PRECISION,
                    reason="test_pre_connect_fail",
                    event_type="auto_exit_executed",
                    emergency=True,
                    cancel_sl_first=True,
                )

            after = runner.store.get_intent(intent.intent_id)
            assert after is not None
            assert after.stop_order_id is not None  # 已补挂保护性止损
            assert any(o.role == "stop_loss" for o in backend.placed)
            assert "pending_reconcile_cids" not in after.client_order_ids
        finally:
            runner.store.close()

    asyncio.run(_run())


def test_reconcile_simultaneous_entry_and_close_claim_logs_both_events(tmp_path: Path) -> None:
    """同轮同时认领 entry 与 close 时，必须分别写入两条 order_claimed_by_client_id 事件。"""
    async def _run() -> None:
        backend = _StubBackend()
        runner = _make_runner(tmp_path, backend)
        try:
            intent = _make_intent("intent-both-claim-001")
            entry_cid = "acc1SrbotRenH44444444Q1"
            close_cid = "acc1SrbotRecH44444444Q1"
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.CLOSING,
                intent=intent,
                dry_run=False,
                suggested_qty="0.05",
                filled_qty="0.05",
                closed_qty="0",
                avg_entry_price="50000",
                entry_order_id="e-both-0",
                stop_order_id=None,
                close_order_id=None,
                effective_leverage="3",
                created_ts_ms=1_700_000_000_000,
                updated_ts_ms=1_700_000_000_000,
                client_order_ids={
                    "pending_reconcile_cids": [entry_cid, close_cid],
                    "pending_reconcile_meta": {
                        close_cid: {"role": "emergency_close", "qty": "0.05", "ts_ms": 1_700_000_000_000}
                    },
                },
            )
            backend.orders_by_id["e-both-0"] = OrderResult(
                id="e-both-0", client_id=None, status=OrderStatus.CLOSED, side=Side.BUY,
                price=Decimal("50000"), amount=Decimal("0.05"), filled=Decimal("0.05"),
                remaining=Decimal("0"), avg_price=Decimal("50000"),
            )
            backend.orders_by_cid[entry_cid] = OrderResult(
                id="e-both-claimed", client_id=entry_cid, status=OrderStatus.OPEN, side=Side.BUY,
                price=Decimal("49500"), amount=Decimal("0.01"), filled=Decimal("0"),
                remaining=Decimal("0.01"),
            )
            backend.orders_by_id["e-both-claimed"] = backend.orders_by_cid[entry_cid]
            backend.orders_by_cid[close_cid] = OrderResult(
                id="c-both-claimed", client_id=close_cid, status=OrderStatus.OPEN, side=Side.SELL,
                price=Decimal("50100"), amount=Decimal("0.05"), filled=Decimal("0"),
                remaining=Decimal("0.05"),
            )
            backend.orders_by_id["c-both-claimed"] = backend.orders_by_cid[close_cid]
            runner.store.upsert_intent(rec)

            await runner.reconcile_intent(intent.intent_id, precision=PRECISION)
            claim_events = [
                ev for ev in runner.store.list_events(intent.intent_id)
                if ev.get("event_type") == "order_claimed_by_client_id"
            ]
            roles = {ev["payload"].get("role") for ev in claim_events}
            assert roles == {"entry", "close"}
        finally:
            runner.store.close()

    asyncio.run(_run())
