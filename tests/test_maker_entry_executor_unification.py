# -*- coding: utf-8 -*-
"""Phase E3 统一 Maker/Post-Only 执行框架（MakerEntryExecutor）全量单元测试（纯 stdlib unittest）。

覆盖 EXEC_UNIFICATION_REVIEW 全部 5 项 P0 与 3 项 P1 强制修正：
1. 首单 -5022 即时重算成功 + entry_post_only_repriced + entry_cids 同步（P1-2, P1-3）
2. 首单连续 -5022 延迟入场 -> MultiAccountSupervisor.step_account() 自动追单成交并挂带 prefix 的 SL/TP（P0-1, P0-5）
3. OKX post_only 静默撤单（CANCELED & filled=0）等价 -5022（P0-2）
4. 轨道 2 前置越界 / 最小量不足递增 _chase_counts 并达上限安静收敛 CLOSED（P0-3）
5. ExecutionMode.DCA / chase_enabled=False / chase_max_reprices=0 0 挂单立即安静 CLOSED，DCA 部分成功不回滚（P0-4）
6. chase_fallback_to_taker=False 双重硬锁绝对零 post_only=False；True 时受控兜底且越界绝不吃单（P1-1）
7. 轨道 3 撤单部分成交后剩余量遇 -5022 保持 ACTIVE + 已成交 entry_order_id + 带 prefix 的 SL，零 errors（P1-2, P0-5）
8. client_id 派生压力测试：attempt_seq=1..150（含 strategy_id=None/非空）零碰撞且严格 <= 32 ASCII（P0-5）
9. 真运行异常（网络/鉴权/余额不足）严格 FATAL_ERROR -> 回滚/REJECTED/errors/api_error_breaker，与 -5022 隔离；重启 _chase_counts 恢复
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest
from typing import Any, Callable, Dict, List, Optional

from exbot import (
    AccountContext,
    AccountRiskPolicy,
    ExecutionMode,
    ExecutionRunner,
    IntentStatus,
    IntentStore,
    MakerEntryExecutor,
    MakerPlaceStatus,
    MultiAccountSupervisor,
    PlannedOrder,
    RiskGuard,
    RunnerConfig,
    TakeProfitTarget,
    TradeDirection,
    TradeIntent,
)
from exexec.exchanges.base import GridOrderRejected
from exexec.models import (
    ZERO,
    Balance,
    MarketPrecision,
    MarginMode,
    OrderResult,
    OrderStatus,
    Position,
    Side,
    Ticker,
)


class _StubBackend:
    """可控异步测试后端：精确模拟 Binance -5022、OKX 静默撤单、部分成交与真实异常。"""

    def __init__(
        self,
        *,
        ticker: Optional[Ticker] = None,
        place_handler: Optional[Callable[[PlannedOrder, int], Any]] = None,
        cancel_handler: Optional[Callable[[str, str], OrderResult]] = None,
    ) -> None:
        self.ticker = ticker or Ticker(
            symbol="ETH/USDT:USDT",
            last=Decimal("2000"),
            bid=Decimal("1999.9"),
            ask=Decimal("2000.1"),
            timestamp=1_700_000_000_000,
        )
        self.place_handler = place_handler
        self.cancel_handler = cancel_handler
        self.placed_orders: List[PlannedOrder] = []
        self.orders_by_id: Dict[str, OrderResult] = {}
        self.canceled_ids: List[str] = []
        self._seq = 0

    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        ccy = currency or "USDT"
        return {ccy: Balance(currency=ccy, total=Decimal("10000"), free=Decimal("10000"), used=ZERO)}

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        return []

    async def fetch_open_orders(self, symbol: Optional[str] = None) -> List[OrderResult]:
        return [o for o in self.orders_by_id.values() if not o.is_terminal]

    async def fetch_ticker(self, symbol: str) -> Ticker:
        return self.ticker

    async def place_order(self, order: PlannedOrder) -> OrderResult:
        self._seq += 1
        self.placed_orders.append(order)
        if self.place_handler is not None:
            res = self.place_handler(order, self._seq)
            if isinstance(res, BaseException):
                raise res
            if res.id:
                self.orders_by_id[res.id] = res
            return res
        oid = f"ord_{self._seq}"
        res = OrderResult(
            id=oid,
            client_id=order.client_id,
            symbol=order.symbol,
            side=order.side,
            order_type=order.order_type,
            status=OrderStatus.OPEN,
            price=order.price,
            amount=order.qty,
            filled=ZERO,
            remaining=order.qty,
        )
        self.orders_by_id[oid] = res
        return res

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        if order_id not in self.orders_by_id:
            raise KeyError(order_id)
        return self.orders_by_id[order_id]

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        self.canceled_ids.append(order_id)
        if self.cancel_handler is not None:
            res = self.cancel_handler(order_id, symbol)
            self.orders_by_id[order_id] = res
            return res
        orig = self.orders_by_id[order_id]
        res = OrderResult(
            id=orig.id,
            client_id=orig.client_id,
            symbol=orig.symbol,
            side=orig.side,
            order_type=orig.order_type,
            status=OrderStatus.CANCELED,
            price=orig.price,
            amount=orig.amount,
            filled=orig.filled,
            remaining=ZERO,
        )
        self.orders_by_id[order_id] = res
        return res

    async def set_leverage(self, symbol: str, leverage: int, **kwargs: Any) -> None:
        return None


def _eth_precision(*, min_amount: Decimal = Decimal("0.01")) -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.1"),
        amount_step=Decimal("0.01"),
        min_amount=min_amount,
        min_notional=Decimal("10"),
        contract_size=Decimal("1"),
    )


def _make_intent(
    intent_id: str = "intent_eth_001",
    *,
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("2000.0"),
    stop_loss: Decimal = Decimal("1900.0"),
    take_profits: Optional[List[TakeProfitTarget]] = None,
    execution_mode: ExecutionMode = ExecutionMode.BRACKET,
    strategy_id: Optional[str] = "eth_trend_a1",
    expires_at_ms: Optional[int] = None,
    entry_zone: Optional[tuple] = None,
    account_id: str = "default",
) -> TradeIntent:
    tps = (
        take_profits
        if take_profits is not None
        else [TakeProfitTarget(price=Decimal("2200.0"), ratio=Decimal("1"))]
    )
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol="ETH/USDT:USDT",
        direction=direction,
        entry_price=entry_price,
        entry_zone=entry_zone,
        stop_loss=stop_loss,
        take_profits=tps,
        risk_budget_quote=Decimal("100"),
        max_notional_quote=Decimal("2000"),
        execution_mode=execution_mode,
        market_type=MarginMode.ISOLATED,
        dry_run=False,
        strategy_id=strategy_id,
        expires_at_ms=expires_at_ms,
        account_id=account_id,
    )


def _make_runner(
    tmp_dir: str,
    backend: _StubBackend,
    *,
    config: Optional[RunnerConfig] = None,
    client_id_prefix: Optional[str] = "sub1",
    notifications: Optional[List[Dict[str, Any]]] = None,
    account_id: str = "default",
) -> ExecutionRunner:
    store = IntentStore(Path(tmp_dir) / "intents.db")
    policy = AccountRiskPolicy(
        allow_live=True,
        max_leverage=Decimal("10"),
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("2000"),
        max_open_positions=10,
    )
    cfg = config or RunnerConfig(
        confirm_live=True,
        shadow_mode=False,
        chase_enabled=True,
        chase_interval_sec=5.0,
        chase_max_reprices=3,
        chase_min_step_ticks=1,
        chase_max_slippage_pct=Decimal("0.01"),
        chase_fallback_to_taker=False,
    )

    async def _notifier(event_type: str, title: str, payload: Dict[str, Any]) -> None:
        if notifications is not None:
            notifications.append({"event_type": event_type, "title": title, "payload": payload})

    return ExecutionRunner(
        backend=backend,
        store=store,
        policy=policy,
        config=cfg,
        account_id=account_id,
        client_id_prefix=client_id_prefix,
        notifier=_notifier if notifications is not None else None,
    )


class TestMakerEntryExecutorUnification(unittest.TestCase):
    """覆盖统一 Maker/Post-Only 执行框架全部 9 项核心场景。"""

    def test_01_first_attempt_5022_immediate_reprice_and_entry_cids_sync(self) -> None:
        """场景 1（P1-2, P1-3）：首单 -5022 -> 即时重算成功 -> 记录 entry_post_only_repriced 并同步 entry_cids。"""

        def handler(order: PlannedOrder, seq: int) -> Any:
            if seq == 1:
                raise GridOrderRejected("binance", "create_order", "Binance -5022 Post Only order will be rejected", payload={"reason": "post_only"})
            return OrderResult(
                id="ord_repriced",
                client_id=order.client_id,
                symbol=order.symbol,
                side=order.side,
                order_type="limit",
                status=OrderStatus.OPEN,
                price=order.price,
                amount=order.qty,
                filled=ZERO,
                remaining=order.qty,
            )

        backend = _StubBackend(
            ticker=Ticker(
                symbol="ETH/USDT:USDT",
                last=Decimal("1999.5"),
                bid=Decimal("1999.4"),
                ask=Decimal("1999.6"),
                timestamp=1_700_000_000_000,
            ),
            place_handler=handler,
        )
        notifs: List[Dict[str, Any]] = []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            runner = _make_runner(tmp, backend, notifications=notifs)
            intent = _make_intent("intent_reprice_1")
            rec = asyncio.run(
                runner.submit_intent(
                    intent,
                    precision=_eth_precision(),
                    reference_price=Decimal("2000.0"),
                    ts_ms=1_700_000_000_000,
                )
            )
            self.assertEqual(rec.status, IntentStatus.ENTERING)
            self.assertEqual(rec.entry_order_id, "ord_repriced")
            self.assertEqual(len(backend.placed_orders), 2)
            # P1-3: entry_cids 必须同步为重算后实际挂单的 client_id
            self.assertEqual(
                rec.client_order_ids["entry_cids"],
                [backend.placed_orders[1].client_id],
            )
            self.assertNotEqual(
                backend.placed_orders[0].client_id,
                backend.placed_orders[1].client_id,
            )
            # P1-2: 必须记录 entry_post_only_repriced
            events = runner.store.list_events(intent.intent_id)
            repriced_evs = [e for e in events if e["event_type"] == "entry_post_only_repriced"]
            self.assertEqual(len(repriced_evs), 1)
            self.assertEqual(repriced_evs[0]["payload"]["order_id"], "ord_repriced")
            self.assertEqual(repriced_evs[0]["payload"]["new_price"], "1999.5")
            # 不得产生告警错误通知
            err_notifs = [n for n in notifs if "failed" in n["event_type"] or "rejected" in n["event_type"]]
            self.assertEqual(err_notifs, [])

    def test_02_deferred_entry_then_supervisor_step_account_chases_and_fills_with_prefix_sl_tp(self) -> None:
        """场景 2（P0-1, P0-5）：首单连续 -5022 延迟入场 -> MultiAccountSupervisor.step_account() 自动追单成交并挂带 prefix 的 SL/TP。"""
        phase = {"allow_fill": False}

        def handler(order: PlannedOrder, seq: int) -> Any:
            if order.role == "entry":
                if not phase["allow_fill"]:
                    raise GridOrderRejected("binance", "create_order", "code=-5022 Post Only order will be rejected", payload={"reason": "post_only"})
                return OrderResult(
                    id=f"ord_fill_{seq}",
                    client_id=order.client_id,
                    symbol=order.symbol,
                    side=order.side,
                    order_type="limit",
                    status=OrderStatus.CLOSED,
                    price=order.price,
                    avg_price=order.price,
                    amount=order.qty,
                    filled=order.qty,
                    remaining=ZERO,
                )
            # SL / TP
            return OrderResult(
                id=f"ord_{order.role}_{seq}",
                client_id=order.client_id,
                symbol=order.symbol,
                side=order.side,
                order_type=order.order_type,
                status=OrderStatus.OPEN,
                price=order.price,
                amount=order.qty,
                filled=ZERO,
                remaining=order.qty,
            )

        backend = _StubBackend(place_handler=handler)
        notifs: List[Dict[str, Any]] = []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            runner = _make_runner(tmp, backend, client_id_prefix="acc7", notifications=notifs, account_id="acc_joint")
            intent = _make_intent("intent_sup_chase_1", strategy_id="eth_trend_a1", account_id="acc_joint")
            t0 = 1_700_000_000_000
            rec = asyncio.run(runner.submit_intent(intent, precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=t0))

            # 首单连续 -5022：不回滚、不 REJECTED、滞留 ENTERING (entry_order_id=None, entry_cids=[])
            self.assertEqual(rec.status, IntentStatus.ENTERING)
            self.assertIsNone(rec.entry_order_id)
            self.assertEqual(rec.client_order_ids["entry_cids"], [])
            self.assertEqual(runner._chase_counts[intent.intent_id], 1)
            events = runner.store.list_events(intent.intent_id)
            self.assertTrue(any(e["event_type"] == "entry_post_only_deferred" for e in events))
            self.assertFalse(any(e["event_type"] == "submit_interrupted" for e in events))

            # 通过 MultiAccountSupervisor.step_account() 驱动追单（P0-1）
            ctx = AccountContext(
                account_id="acc_joint",
                exchange="binance",
                environment="live",
                runner=runner,
                precision_by_symbol={"ETH/USDT:USDT": _eth_precision()},
                symbols=("ETH/USDT:USDT",),
            )
            sup = MultiAccountSupervisor(contexts={"acc_joint": ctx})

            # 第 1 步（间隔后仍 -5022）：errors 必须为空、熔断器 0 错
            summary1 = asyncio.run(sup.step_account("acc_joint", now_ms=t0 + 6_000))
            self.assertEqual(summary1.errors, ())
            self.assertEqual(ctx.api_error_breaker.consecutive_errors, 0)
            self.assertEqual(runner._chase_counts[intent.intent_id], 2)

            # 第 2 步：放开成交 -> 追单成交转 ACTIVE 并挂载带 client_id_prefix="acc7" 的 SL/TP
            phase["allow_fill"] = True
            summary2 = asyncio.run(sup.step_account("acc_joint", now_ms=t0 + 12_000))
            self.assertEqual(summary2.errors, ())
            updated = runner.store.get_intent(intent.intent_id)
            assert updated is not None
            self.assertEqual(updated.status, IntentStatus.ACTIVE)
            self.assertIsNotNone(updated.stop_order_id)
            self.assertEqual(len(updated.tp_order_ids), 1)

            # P0-5：校验补挂的 SL/TP client_id 均携带账号前缀 "acc7" 且 <= 32 字符
            sl_orders = [o for o in backend.placed_orders if o.role == "stop_loss"]
            tp_orders = [o for o in backend.placed_orders if o.role == "take_profit"]
            self.assertEqual(len(sl_orders), 1)
            self.assertEqual(len(tp_orders), 1)
            self.assertTrue(sl_orders[0].client_id.startswith("acc7"))
            self.assertTrue(tp_orders[0].client_id.startswith("acc7"))
            self.assertLessEqual(len(sl_orders[0].client_id), 32)
            self.assertLessEqual(len(tp_orders[0].client_id), 32)

    def test_03_okx_silent_post_only_cancel_treated_as_rejection(self) -> None:
        """场景 3（P0-2）：OKX post_only 受理后 0 成交即刻撤单（非异常）等价 -5022，不写入废单 ID。"""

        def handler(order: PlannedOrder, seq: int) -> Any:
            if seq == 1:
                # OKX 静默撤单：不抛异常，直接返回 CANCELED & filled=0
                return OrderResult(
                    id="okx_dead_1",
                    client_id=order.client_id,
                    symbol=order.symbol,
                    side=order.side,
                    order_type="limit",
                    status=OrderStatus.CANCELED,
                    price=order.price,
                    amount=order.qty,
                    filled=ZERO,
                    remaining=ZERO,
                )
            # 即时重算第 2 笔成功挂出
            return OrderResult(
                id="okx_live_2",
                client_id=order.client_id,
                symbol=order.symbol,
                side=order.side,
                order_type="limit",
                status=OrderStatus.OPEN,
                price=order.price,
                amount=order.qty,
                filled=ZERO,
                remaining=order.qty,
            )

        backend = _StubBackend(place_handler=handler)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            runner = _make_runner(tmp, backend)
            intent = _make_intent("intent_okx_silent_1")
            rec = asyncio.run(
                runner.submit_intent(intent, precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=1_700_000_000_000)
            )
            self.assertEqual(rec.status, IntentStatus.ENTERING)
            self.assertEqual(rec.entry_order_id, "okx_live_2")
            self.assertNotIn("okx_dead_1", rec.entry_order_ids)

            # 若第 2 笔也静默撤单 -> 延迟入场 ENTERING (entry_order_id=None) 而非写入废单 ID
            def all_silent(order: PlannedOrder, seq: int) -> Any:
                return OrderResult(
                    id=f"okx_dead_{seq}",
                    client_id=order.client_id,
                    symbol=order.symbol,
                    side=order.side,
                    order_type="limit",
                    status=OrderStatus.CANCELED,
                    price=order.price,
                    amount=order.qty,
                    filled=ZERO,
                    remaining=ZERO,
                )

            backend2 = _StubBackend(place_handler=all_silent)
            runner2 = _make_runner(tmp + "_2", backend2)
            intent2 = _make_intent("intent_okx_silent_2")
            rec2 = asyncio.run(
                runner2.submit_intent(intent2, precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=1_700_000_000_000)
            )
            self.assertEqual(rec2.status, IntentStatus.ENTERING)
            self.assertIsNone(rec2.entry_order_id)
            self.assertEqual(rec2.client_order_ids["entry_cids"], [])

    def test_04_track2_out_of_bounds_and_below_min_qty_increment_chase_count_and_close(self) -> None:
        """场景 4（P0-3）：轨道 2 前置越界或最小量不足递增 _chase_counts，达上限安静收敛 CLOSED。"""

        def reject_all(order: PlannedOrder, seq: int) -> Any:
            raise GridOrderRejected("binance", "create_order", "-5022 post only rejected", payload={"reason": "post_only"})

        # 盘口持续单边暴走，超过 1% chase_max_slippage_pct
        backend = _StubBackend(
            ticker=Ticker(
                symbol="ETH/USDT:USDT",
                last=Decimal("2150"),
                bid=Decimal("2149.9"),
                ask=Decimal("2150.1"),
                timestamp=1_700_000_000_000,
            ),
            place_handler=reject_all,
        )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = RunnerConfig(
                confirm_live=True,
        shadow_mode=False,
                chase_enabled=True,
                chase_interval_sec=5.0,
                chase_max_reprices=3,
                chase_max_slippage_pct=Decimal("0.01"),
                chase_fallback_to_taker=False,
            )
            runner = _make_runner(tmp, backend, config=cfg)
            intent = _make_intent("intent_oob_1", entry_price=Decimal("2000.0"))
            t0 = 1_700_000_000_000
            rec = asyncio.run(runner.submit_intent(intent, precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=t0))
            self.assertEqual(rec.status, IntentStatus.ENTERING)
            self.assertEqual(runner._chase_counts[intent.intent_id], 1)

            # 第 2 轮越界 -> _chase_counts = 2，仍 ENTERING，errors 为空
            errs2 = asyncio.run(
                runner._chase_entering_intents(t0 + 6_000, default_precision=_eth_precision())
            )
            self.assertEqual(errs2, [])
            self.assertEqual(runner._chase_counts[intent.intent_id], 2)
            self.assertEqual(runner.store.get_intent(intent.intent_id).status, IntentStatus.ENTERING)

            # 第 3 轮越界 -> 达上限 3，安静收敛 CLOSED (entries_terminated_unfilled)
            errs3 = asyncio.run(
                runner._chase_entering_intents(t0 + 12_000, default_precision=_eth_precision())
            )
            self.assertEqual(errs3, [])
            final_rec = runner.store.get_intent(intent.intent_id)
            assert final_rec is not None
            self.assertEqual(final_rec.status, IntentStatus.CLOSED)
            self.assertNotIn(intent.intent_id, runner._chase_counts)
            events = runner.store.list_events(intent.intent_id)
            self.assertTrue(any(e["event_type"] == "entries_terminated_unfilled" for e in events))

            # 同时验证最小下单量不足（min_amount 过高）同样递增计次并安静收敛
            backend_min = _StubBackend(place_handler=reject_all)
            runner_min = _make_runner(tmp + "_min", backend_min, config=cfg)
            intent_min = _make_intent("intent_min_1", entry_price=Decimal("2000.0"))
            rec_m = asyncio.run(
                runner_min.submit_intent(intent_min, precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=t0)
            )
            self.assertEqual(rec_m.status, IntentStatus.ENTERING)
            big_min_prec = _eth_precision(min_amount=Decimal("999"))
            self.assertEqual(
                asyncio.run(runner_min._chase_entering_intents(t0 + 6_000, default_precision=big_min_prec)),
                [],
            )
            self.assertEqual(runner_min._chase_counts[intent_min.intent_id], 2)
            self.assertEqual(
                asyncio.run(runner_min._chase_entering_intents(t0 + 12_000, default_precision=big_min_prec)),
                [],
            )
            self.assertEqual(runner_min.store.get_intent(intent_min.intent_id).status, IntentStatus.CLOSED)

    def test_05_dca_and_chase_disabled_quiet_close_and_dca_partial_no_rollback(self) -> None:
        """场景 5（P0-4）：DCA / chase_enabled=False / chase_max_reprices=0 全拒立即安静 CLOSED；DCA 部分成功不回滚。"""

        def reject_all(order: PlannedOrder, seq: int) -> Any:
            raise GridOrderRejected("binance", "create_order", "-5022 Post Only rejected", payload={"reason": "post_only"})

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            # 5a: ExecutionMode.DCA 全拒 -> 即使 chase_enabled=True 也立即安静 CLOSED
            runner_dca = _make_runner(tmp + "_dca", _StubBackend(place_handler=reject_all))
            intent_dca = _make_intent("intent_dca_all_rej", execution_mode=ExecutionMode.DCA, entry_zone=(Decimal("1980.0"), Decimal("2000.0")))
            rec_dca = asyncio.run(
                runner_dca.submit_intent(intent_dca, precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=1_700_000_000_000)
            )
            self.assertEqual(rec_dca.status, IntentStatus.CLOSED)
            self.assertIsNone(rec_dca.entry_order_id)

            # 5b: ExecutionMode.DCA 首腿成功、其余腿 -5022 -> 保留已挂单，不回滚
            def first_ok_rest_reject(order: PlannedOrder, seq: int) -> Any:
                if seq == 1:
                    return OrderResult(
                        id="dca_leg_1",
                        client_id=order.client_id,
                        symbol=order.symbol,
                        side=order.side,
                        order_type="limit",
                        status=OrderStatus.OPEN,
                        price=order.price,
                        amount=order.qty,
                        filled=ZERO,
                        remaining=order.qty,
                    )
                raise GridOrderRejected("binance", "create_order", "-5022 Post Only rejected", payload={"reason": "post_only"})

            backend_partial = _StubBackend(place_handler=first_ok_rest_reject)
            runner_dca_p = _make_runner(tmp + "_dcap", backend_partial)
            intent_dca_p = _make_intent("intent_dca_partial", execution_mode=ExecutionMode.DCA, entry_zone=(Decimal("1980.0"), Decimal("2000.0")))
            rec_p = asyncio.run(
                runner_dca_p.submit_intent(intent_dca_p, precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=1_700_000_000_000)
            )
            self.assertEqual(rec_p.status, IntentStatus.ENTERING)
            self.assertEqual(rec_p.entry_order_ids, ["dca_leg_1"])
            self.assertEqual(backend_partial.canceled_ids, [])

            # 5c: chase_enabled=False & chase_fallback_to_taker=False -> 立即安静 CLOSED
            cfg_no_chase = RunnerConfig(
                confirm_live=True,
        shadow_mode=False,
                chase_enabled=False,
                chase_max_reprices=3,
                chase_fallback_to_taker=False,
            )
            runner_nc = _make_runner(tmp + "_nc", _StubBackend(place_handler=reject_all), config=cfg_no_chase)
            rec_nc = asyncio.run(
                runner_nc.submit_intent(
                    _make_intent("intent_no_chase"), precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=1_700_000_000_000
                )
            )
            self.assertEqual(rec_nc.status, IntentStatus.CLOSED)

            # 5d: chase_max_reprices=0 -> 立即安静 CLOSED
            cfg_zero_rep = RunnerConfig(
                confirm_live=True,
        shadow_mode=False,
                chase_enabled=True,
                chase_max_reprices=0,
                chase_fallback_to_taker=False,
            )
            runner_zr = _make_runner(tmp + "_zr", _StubBackend(place_handler=reject_all), config=cfg_zero_rep)
            rec_zr = asyncio.run(
                runner_zr.submit_intent(
                    _make_intent("intent_zero_rep"), precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=1_700_000_000_000
                )
            )
            self.assertEqual(rec_zr.status, IntentStatus.CLOSED)

    def test_06_taker_fallback_double_hard_lock_and_bounds_guard(self) -> None:
        """场景 6（P1-1）：chase_fallback_to_taker=False 双重硬锁绝不发 post_only=False；True 时受控兜底且越界不吃单。"""

        def reject_post_only(order: PlannedOrder, seq: int) -> Any:
            if order.post_only:
                raise GridOrderRejected("binance", "create_order", "-5022 Post Only rejected", payload={"reason": "post_only"})
            return OrderResult(
                id=f"ord_taker_{seq}",
                client_id=order.client_id,
                symbol=order.symbol,
                side=order.side,
                order_type="limit",
                status=OrderStatus.CLOSED,
                price=order.price,
                avg_price=order.price,
                amount=order.qty,
                filled=order.qty,
                remaining=ZERO,
            )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            # 6a: chase_fallback_to_taker=False 即使直接传 allow_taker_fallback=True 也绝对禁止 post_only=False
            backend_lock = _StubBackend(place_handler=reject_post_only)
            cfg_lock = RunnerConfig(
                confirm_live=True,
        shadow_mode=False,
                chase_enabled=True,
                chase_max_reprices=2,
                chase_fallback_to_taker=False,
            )
            ex_lock = MakerEntryExecutor(backend_lock, cfg_lock, client_id_prefix="lk")
            intent = _make_intent("intent_lock_1")
            req = PlannedOrder(
                role="entry",
                symbol="ETH/USDT:USDT",
                side=Side.BUY,
                order_type="limit",
                qty=Decimal("0.5"),
                price=Decimal("2000.0"),
                post_only=True,
                reduce_only=False,
                margin=True,
                client_id="init_cid_1",
            )
            out_lock = asyncio.run(
                ex_lock.place_entry_order(
                    req,
                    intent=intent,
                    precision=_eth_precision(),
                    attempt_seq=1,
                    allow_immediate_reprice=True,
                    allow_taker_fallback=True,
                )
            )
            self.assertEqual(out_lock.status, MakerPlaceStatus.POST_ONLY_REJECTED)
            self.assertTrue(all(o.post_only for o in backend_lock.placed_orders))

            # 6b: chase_enabled=True + chase_fallback_to_taker=True -> 首单不吃单，仅最终轮吃单兜底
            backend_fb = _StubBackend(place_handler=reject_post_only)
            cfg_fb = RunnerConfig(
                confirm_live=True,
        shadow_mode=False,
                chase_enabled=True,
                chase_interval_sec=5.0,
                chase_max_reprices=2,
                chase_fallback_to_taker=True,
            )
            runner_fb = _make_runner(tmp + "_fb", backend_fb, config=cfg_fb)
            t0 = 1_700_000_000_000
            rec1 = asyncio.run(
                runner_fb.submit_intent(_make_intent("intent_fb_1"), precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=t0)
            )
            self.assertEqual(rec1.status, IntentStatus.ENTERING)
            self.assertTrue(all(o.post_only for o in backend_fb.placed_orders))
            # 最终轮 chase_seq == 2 允许限价兜底
            errs = asyncio.run(
                runner_fb._chase_entering_intents(t0 + 6_000, default_precision=_eth_precision())
            )
            self.assertEqual(errs, [])
            rec_final = runner_fb.store.get_intent("intent_fb_1")
            assert rec_final is not None
            self.assertEqual(rec_final.status, IntentStatus.ACTIVE)
            self.assertTrue(any((not o.post_only) for o in backend_fb.placed_orders if o.role == "entry"))

            # 6c: chase_enabled=False + chase_fallback_to_taker=True -> 盘口在边界内首单受控兜底；越界绝不吃单
            backend_nc_ok = _StubBackend(place_handler=reject_post_only)
            cfg_nc_fb = RunnerConfig(
                confirm_live=True,
        shadow_mode=False,
                chase_enabled=False,
                chase_max_slippage_pct=Decimal("0.01"),
                chase_fallback_to_taker=True,
            )
            runner_nc_ok = _make_runner(tmp + "_ncok", backend_nc_ok, config=cfg_nc_fb)
            rec_ok = asyncio.run(
                runner_nc_ok.submit_intent(
                    _make_intent("intent_nc_ok"), precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=t0
                )
            )
            self.assertEqual(rec_ok.status, IntentStatus.ACTIVE)

            backend_nc_oob = _StubBackend(
                ticker=Ticker(
                    symbol="ETH/USDT:USDT",
                    last=Decimal("1880"),
                    bid=Decimal("1879.9"),
                    ask=Decimal("1880.1"),
                    timestamp=t0,
                ),
                place_handler=reject_post_only,
            )
            runner_nc_oob = _make_runner(tmp + "_ncoob", backend_nc_oob, config=cfg_nc_fb)
            rec_oob = asyncio.run(
                runner_nc_oob.submit_intent(
                    _make_intent("intent_nc_oob", entry_price=Decimal("2000.0")),
                    precision=_eth_precision(),
                    reference_price=Decimal("2000.0"),
                    ts_ms=t0,
                )
            )
            self.assertEqual(rec_oob.status, IntentStatus.CLOSED)
            self.assertTrue(all(o.post_only for o in backend_nc_oob.placed_orders))

    def test_07_track3_partial_fill_on_cancel_then_rem_post_only_rejected_preserves_active_and_sl(self) -> None:
        """场景 7（P1-2, P0-5）：轨道 3 撤单已部分成交，剩余量重挂遇 -5022 -> 保持 ACTIVE 与已成交 oid、挂载带 prefix SL、0 errors。"""

        def place_handler(order: PlannedOrder, seq: int) -> Any:
            if order.role in ("stop_loss", "take_profit"):
                return OrderResult(
                    id="sl_partial_1" if order.role == "stop_loss" else f"tp_partial_{seq}",
                    client_id=order.client_id,
                    symbol=order.symbol,
                    side=order.side,
                    order_type=order.order_type,
                    status=OrderStatus.OPEN,
                    price=order.price,
                    amount=order.qty,
                    filled=ZERO,
                    remaining=order.qty,
                )
            if seq == 1:
                return OrderResult(
                    id="entry_orig_1",
                    client_id=order.client_id,
                    symbol=order.symbol,
                    side=order.side,
                    order_type="limit",
                    status=OrderStatus.OPEN,
                    price=order.price,
                    amount=order.qty,
                    filled=ZERO,
                    remaining=order.qty,
                )
            # 剩余量重挂连续 -5022
            raise GridOrderRejected("binance", "create_order", "-5022 Post Only rejected on remainder", payload={"reason": "post_only"})

        def cancel_handler(order_id: str, symbol: str) -> OrderResult:
            # 撤单时已成交 0.4 ETH（原单 1.0 ETH）
            return OrderResult(
                id=order_id,
                client_id="orig_cid",
                symbol=symbol,
                side=Side.BUY,
                order_type="limit",
                status=OrderStatus.CANCELED,
                price=Decimal("2000.0"),
                avg_price=Decimal("2000.0"),
                amount=Decimal("1.0"),
                filled=Decimal("0.4"),
                remaining=Decimal("0.6"),
            )

        backend = _StubBackend(
            ticker=Ticker(
                symbol="ETH/USDT:USDT",
                last=Decimal("2005.0"),
                bid=Decimal("2004.9"),
                ask=Decimal("2005.1"),
                timestamp=1_700_000_000_000,
            ),
            place_handler=place_handler,
            cancel_handler=cancel_handler,
        )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            runner = _make_runner(tmp, backend, client_id_prefix="acc9")
            t0 = 1_700_000_000_000
            intent = _make_intent("intent_partial_track3")
            rec = asyncio.run(runner.submit_intent(intent, precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=t0))
            self.assertEqual(rec.status, IntentStatus.ENTERING)
            self.assertEqual(rec.entry_order_id, "entry_orig_1")

            # 触发轨道 3 撤旧重挂
            errs = asyncio.run(
                runner._chase_entering_intents(t0 + 6_000, default_precision=_eth_precision())
            )
            self.assertEqual(errs, [])
            after = runner.store.get_intent(intent.intent_id)
            assert after is not None
            self.assertEqual(after.status, IntentStatus.ACTIVE)
            self.assertEqual(Decimal(after.filled_qty), Decimal("0.4"))
            # 绝不清空已成交订单 ID
            self.assertIn("entry_orig_1", after.entry_order_ids)
            self.assertEqual(after.stop_order_id, "sl_partial_1")
            sl_orders = [o for o in backend.placed_orders if o.role == "stop_loss"]
            self.assertEqual(len(sl_orders), 1)
            self.assertTrue(sl_orders[0].client_id.startswith("acc9"))
            events = runner.store.list_events(intent.intent_id)
            self.assertTrue(any(e["event_type"] == "entry_post_only_deferred" for e in events))

    def test_08_client_id_derivation_stress_zero_collision_and_length_bound(self) -> None:
        """场景 8（P0-5）：attempt_seq=1..150 覆盖 strategy_id 非空/为空与 prefix，100% 唯一且 <= 32 ASCII。"""
        cfg = RunnerConfig(confirm_live=True)
        backend = _StubBackend()
        for strategy_id in ("eth_trend_a1", None):
            for prefix in ("sub01", None):
                ex = MakerEntryExecutor(backend, cfg, client_id_prefix=prefix)
                intent = _make_intent("intent_stress_999", strategy_id=strategy_id)
                seen: set[str] = set()
                for seq in range(1, 151):
                    for tag in ("p", "r", "t"):
                        cid = ex.derive_entry_client_id(intent, seq, tag)
                        self.assertTrue(cid.isascii(), f"non-ASCII cid: {cid}")
                        self.assertLessEqual(len(cid), 32, f"cid > 32 chars: {cid} ({len(cid)})")
                        self.assertNotIn(cid, seen, f"collision at seq={seq}, tag={tag}: {cid}")
                        seen.add(cid)
                self.assertEqual(len(seen), 150 * 3)

    def test_09_fatal_errors_strictly_isolated_and_restart_chase_count_recovery(self) -> None:
        """场景 9：真异常（余额不足/网络/鉴权）严格 FATAL_ERROR 触发回滚/REJECTED/熔断器；重启后恢复 _chase_counts。"""

        def fatal_handler(order: PlannedOrder, seq: int) -> Any:
            raise RuntimeError("Insufficient margin balance (-2019)")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            # 9a: 首单真异常 -> REJECTED + submit_interrupted
            notifs: List[Dict[str, Any]] = []
            runner = _make_runner(
                tmp + "_fatal", _StubBackend(place_handler=fatal_handler), notifications=notifs
            )
            with self.assertRaises(RuntimeError):
                asyncio.run(
                    runner.submit_intent(
                        _make_intent("intent_fatal_1"),
                        precision=_eth_precision(),
                        reference_price=Decimal("2000.0"),
                        ts_ms=1_700_000_000_000,
                    )
                )
            rec = runner.store.get_intent("intent_fatal_1")
            assert rec is not None
            self.assertEqual(rec.status, IntentStatus.REJECTED)
            events = runner.store.list_events("intent_fatal_1")
            self.assertTrue(any(e["event_type"] == "submit_interrupted" for e in events))

            # 9b: 追单期真异常 -> supervisor.step_account 写入 errors 并计入 api_error_breaker
            fail_mode = {"fatal": False}

            def delayed_fatal(order: PlannedOrder, seq: int) -> Any:
                if not fail_mode["fatal"]:
                    raise GridOrderRejected("binance", "create_order", "-5022 Post Only rejected", payload={"reason": "post_only"})
                raise ConnectionError("network reset by peer")

            backend2 = _StubBackend(place_handler=delayed_fatal)
            runner2 = _make_runner(tmp + "_fatal2", backend2, account_id="acc_err")
            t0 = 1_700_000_000_000
            rec2 = asyncio.run(
                runner2.submit_intent(_make_intent("intent_fatal_2", account_id="acc_err"), precision=_eth_precision(), reference_price=Decimal("2000.0"), ts_ms=t0)
            )
            self.assertEqual(rec2.status, IntentStatus.ENTERING)

            # 模拟进程重启：清空内存 _chase_counts，校验从 entry_post_only_deferred 事件恢复计数=1
            runner2._chase_counts.clear()
            runner2._last_chase_ts_ms.clear()

            ctx = AccountContext(
                account_id="acc_err",
                exchange="binance",
                environment="live",
                runner=runner2,
                precision_by_symbol={"ETH/USDT:USDT": _eth_precision()},
                symbols=("ETH/USDT:USDT",),
            )
            sup = MultiAccountSupervisor(contexts={"acc_err": ctx})
            fail_mode["fatal"] = True
            summary = asyncio.run(sup.step_account("acc_err", now_ms=t0 + 6_000))
            self.assertEqual(len(summary.errors), 1)
            self.assertEqual(summary.errors[0]["stage"], "chase_place_order")
            self.assertGreaterEqual(ctx.api_error_breaker.consecutive_errors, 1)
            # 确认重启后从 1 恢复（未发生误清零）
            self.assertEqual(runner2._chase_counts["intent_fatal_2"], 1)


if __name__ == "__main__":
    unittest.main()
