# -*- coding: utf-8 -*-
"""P1-1 单元测试：交易所 WS BBO (bookTicker) + watch_my_trades + MakerEntryExecutor WS 优先报价。"""

from __future__ import annotations

import asyncio
from decimal import Decimal
import logging
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from exbot.intent import ExecutionMode, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.maker_executor import MakerEntryExecutor, MakerPlaceStatus
from exbot.planner import PlannedOrder
from exbot.ws_state import PrivateAccountWsBridge, PublicMarketWsPool, WsStateBridge
from exexec.exchanges.base import ExchangeAdapter, GridNotSupported, GridOrderRejected, Secrets
from exexec.exchanges.binance import BinanceAdapter
from exexec.exchanges.okx import OkxAdapter
from exexec.models import Fill, MarginMode, MarketPrecision, OrderResult, OrderStatus, Side, Ticker


# --------------------------------------------------------------------------- #
# 辅助构造器
# --------------------------------------------------------------------------- #


class _NotSupported(Exception):
    """模拟 ccxt.NotSupported（通过类名识别）。"""


_NotSupported.__name__ = "NotSupported"


def _make_exchange_cfg(symbol: str = "BTC/USDT:USDT", default_type: str = "future") -> Any:
    return SimpleNamespace(
        symbol=symbol,
        margin_mode="cross",
        leverage=3,
        default_type=default_type,
        sandbox=False,
        strict_precision=True,
        order=SimpleNamespace(fallback="none"),
    )


def _make_binance_adapter(fake_ex: Any, *, supports_ws: bool = True) -> BinanceAdapter:
    adapter = BinanceAdapter.__new__(BinanceAdapter)
    adapter._secrets = Secrets(api_key="k", secret="s")
    adapter._ex = fake_ex
    adapter._markets_loaded = True
    adapter._precision_cache = {}
    adapter._order_cache = SimpleNamespace(get=lambda *_: None, put=lambda *_: None, clear=lambda: None)
    adapter._rate_limiter = None
    adapter.egress_ip = "default"
    adapter.account_id = "default"
    adapter.sandbox = False
    adapter._symbol = "BTC/USDT:USDT"
    adapter._default_type = "future"
    adapter._is_contract = True
    adapter.supports_ws_flag = supports_ws
    adapter.supports_ws = lambda: supports_ws  # type: ignore[method-assign]
    return adapter


def _make_okx_adapter(fake_ex: Any, *, supports_ws: bool = True) -> OkxAdapter:
    adapter = OkxAdapter.__new__(OkxAdapter)
    adapter._secrets = Secrets(api_key="k", secret="s", password="p")
    adapter._ex = fake_ex
    adapter._markets_loaded = True
    adapter._precision_cache = {}
    adapter._order_cache = SimpleNamespace(get=lambda *_: None, put=lambda *_: None, clear=lambda: None)
    adapter._rate_limiter = None
    adapter.egress_ip = "default"
    adapter.account_id = "default"
    adapter.sandbox = False
    adapter._symbol = "BTC/USDT:USDT"
    adapter._default_type = "swap"
    adapter._is_contract = True
    adapter.supports_ws_flag = supports_ws
    adapter.supports_ws = lambda: supports_ws  # type: ignore[method-assign]
    return adapter


def _make_intent(
    *,
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("100.0"),
    stop_loss: Decimal = Decimal("95.0"),
    tp_price: Decimal = Decimal("110.0"),
) -> TradeIntent:
    return TradeIntent(
        intent_id="p11_intent_001",
        exchange="binance",
        strategy_id="strat_p11",
        symbol="BTC/USDT:USDT",
        direction=direction,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profits=(TakeProfitTarget(price=tp_price, ratio=Decimal("1.0")),),
        risk_budget_quote=Decimal("100"),
        max_notional_quote=Decimal("1000"),
        execution_mode=ExecutionMode.BRACKET,
        market_type=MarginMode.ISOLATED,
    )


def _make_planned_order(
    *,
    price: Decimal = Decimal("100.0"),
    side: Side = Side.BUY,
    post_only: bool = True,
) -> PlannedOrder:
    return PlannedOrder(
        role="entry",
        symbol="BTC/USDT:USDT",
        side=side,
        order_type="limit",
        qty=Decimal("1.0"),
        price=price,
        post_only=post_only,
        client_id="exbotentryp11init01",
        reduce_only=False,
        time_in_force="GTX",
    )


# --------------------------------------------------------------------------- #
# 1. ExchangeAdapter 基类默认实现
# --------------------------------------------------------------------------- #


class _MinimalAdapter(ExchangeAdapter):
    id = "minimal"

    async def load_markets(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def market_precision(self, symbol: str) -> MarketPrecision:
        return MarketPrecision(amount_step=Decimal("0.01"), price_tick=Decimal("0.1"))

    async def fetch_ticker(self, symbol: str) -> Ticker:
        return Ticker(symbol=symbol, last=Decimal("100"))

    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Any]:
        return {}

    async def create_order(self, req: Any) -> OrderResult:
        raise NotImplementedError

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        raise NotImplementedError

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        raise NotImplementedError

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        return []

    async def fetch_my_trades(
        self, symbol: str, since: Optional[int] = None, limit: Optional[int] = None
    ) -> List[Fill]:
        return []

    async def margin_borrow(self, currency: str, amount: Decimal, symbol: Optional[str] = None) -> None:
        return None

    async def margin_repay(self, currency: str, amount: Decimal, symbol: Optional[str] = None) -> None:
        return None

    async def fetch_margin_info(self, symbol: str) -> Any:
        raise NotImplementedError

    async def fetch_borrow_interest(self, symbol: str) -> List[Any]:
        return []

    async def prepare_margin(self, symbol: str, mode: Any, leverage: int) -> None:
        return None

    async def watch_ticker(self, symbol: str) -> Ticker:
        return Ticker(symbol=symbol, last=Decimal("100"))

    async def watch_orders(self, symbol: str) -> List[OrderResult]:
        return []


@pytest.mark.asyncio
async def test_base_adapter_watch_book_ticker_and_watch_my_trades_default_not_supported():
    adapter = _MinimalAdapter(_make_exchange_cfg(), Secrets(api_key="k", secret="s"))
    with pytest.raises(GridNotSupported):
        await adapter.watch_book_ticker("BTC/USDT:USDT")
    with pytest.raises(GridNotSupported):
        await adapter.watch_my_trades("BTC/USDT:USDT")


# --------------------------------------------------------------------------- #
# 2. BinanceAdapter: watch_book_ticker / watch_my_trades / fetch_ticker BBO 合并
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_binance_watch_book_ticker_via_watch_bids_asks_and_decimal_mid():
    calls: List[Any] = []

    class FakeEx:
        has = {"watchBidsAsks": True}

        async def watch_bids_asks(self, symbols: List[str]) -> Dict[str, Any]:
            calls.append(symbols)
            return {
                "BTC/USDT:USDT": {
                    "symbol": "BTC/USDT:USDT",
                    "bid": 65000.1,
                    "ask": 65000.3,
                    "bidVolume": 12.5,
                    "askVolume": 8.25,
                    "timestamp": 1700000001000,
                }
            }

    adapter = _make_binance_adapter(FakeEx())
    tk = await adapter.watch_book_ticker("BTC/USDT:USDT")
    assert calls == [["BTC/USDT:USDT"]]
    assert tk.bid == Decimal("65000.1")
    assert tk.ask == Decimal("65000.3")
    assert tk.last == Decimal("65000.2")
    assert tk.raw["bid_size"] == Decimal("12.5")
    assert tk.raw["ask_size"] == Decimal("8.25")
    assert tk.timestamp == 1700000001000


@pytest.mark.asyncio
async def test_binance_watch_book_ticker_fallback_to_watch_ticker_book_ticker_param():
    calls: List[Any] = []

    class FakeEx:
        has = {"watchBidsAsks": True}

        async def watch_bids_asks(self, symbols: List[str]) -> Dict[str, Any]:
            raise _NotSupported("watchBidsAsks not supported")

        async def watch_ticker(self, symbol: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            calls.append((symbol, params))
            return {
                "symbol": symbol,
                "bid": "3000.10",
                "ask": "3000.20",
                "bidVolume": "5.0",
                "askVolume": "6.0",
                "timestamp": 1700000002000,
            }

    adapter = _make_binance_adapter(FakeEx())
    tk = await adapter.watch_book_ticker("ETH/USDT:USDT")
    assert calls == [("ETH/USDT:USDT", {"name": "bookTicker"})]
    assert tk.bid == Decimal("3000.10")
    assert tk.ask == Decimal("3000.20")
    assert tk.last == Decimal("3000.15")
    assert tk.raw["bid_size"] == Decimal("5.0")
    assert tk.raw["ask_size"] == Decimal("6.0")


@pytest.mark.asyncio
async def test_binance_watch_my_trades_parses_fills_and_deduplicates():
    class FakeEx:
        has = {"watchMyTrades": True}

        async def watch_my_trades(self, symbol: str) -> List[Dict[str, Any]]:
            return [
                {
                    "id": "t-1001",
                    "order": "ord-1",
                    "symbol": symbol,
                    "side": "buy",
                    "price": "65000.5",
                    "amount": "0.1",
                    "fee": {"cost": "0.002", "currency": "USDT"},
                    "timestamp": 1700000003000,
                    "takerOrMaker": "maker",
                },
                {
                    "id": "t-1001",  # 重复 trade_id 应去重
                    "order": "ord-1",
                    "symbol": symbol,
                    "side": "buy",
                    "price": "65000.5",
                    "amount": "0.1",
                    "timestamp": 1700000003000,
                },
            ]

    adapter = _make_binance_adapter(FakeEx())
    fills = await adapter.watch_my_trades("BTC/USDT:USDT")
    assert len(fills) == 1
    f = fills[0]
    assert isinstance(f, Fill)
    assert f.trade_id == "t-1001"
    assert f.order_id == "ord-1"
    assert f.side is Side.BUY
    assert f.price == Decimal("65000.5")
    assert f.amount == Decimal("0.1")
    assert f.fee_cost == Decimal("0.002")
    assert f.fee_currency == "USDT"
    assert f.timestamp == 1700000003000


@pytest.mark.asyncio
async def test_binance_watch_my_trades_not_supported_raises_grid_not_supported():
    class FakeEx:
        has = {"watchMyTrades": False}

    adapter = _make_binance_adapter(FakeEx())
    with pytest.raises(GridNotSupported):
        await adapter.watch_my_trades("BTC/USDT:USDT")

    adapter_no_ws = _make_binance_adapter(FakeEx(), supports_ws=False)
    with pytest.raises(GridNotSupported):
        await adapter_no_ws.watch_book_ticker("BTC/USDT:USDT")
    with pytest.raises(GridNotSupported):
        await adapter_no_ws.watch_my_trades("BTC/USDT:USDT")


@pytest.mark.asyncio
async def test_binance_fetch_ticker_merges_book_ticker_when_24h_missing_bbo():
    book_ticker_calls = 0

    class FakeEx:
        has = {"fetchBidsAsks": False}

        def market(self, symbol: str) -> Dict[str, Any]:
            return {"id": "BTCUSDT", "symbol": symbol, "contract": True, "swap": True}

        async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
            # 模拟 Binance /fapi/v1/ticker/24hr 缺失 bid/ask
            return {"symbol": symbol, "last": "65000.0", "bid": None, "ask": None, "timestamp": 1700000005000}

        async def fapiPublicGetTickerBookTicker(self, params: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal book_ticker_calls
            book_ticker_calls += 1
            assert params == {"symbol": "BTCUSDT"}
            return {
                "symbol": "BTCUSDT",
                "bidPrice": "64999.9",
                "bidQty": "4.2",
                "askPrice": "65000.1",
                "askQty": "3.8",
                "time": 1700000005100,
            }

    adapter = _make_binance_adapter(FakeEx())
    tk = await adapter.fetch_ticker("BTC/USDT:USDT")
    assert book_ticker_calls == 1
    assert tk.last == Decimal("65000.0")
    assert tk.bid == Decimal("64999.9")
    assert tk.ask == Decimal("65000.1")
    assert tk.raw["bid_size"] == Decimal("4.2")
    assert tk.raw["ask_size"] == Decimal("3.8")


# --------------------------------------------------------------------------- #
# 3. OkxAdapter: watch_book_ticker / watch_my_trades
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_okx_watch_book_ticker_orderbook_fallback_and_watch_my_trades():
    class FakeOkxEx:
        has = {"watchBidsAsks": False, "watchOrderBook": True, "watchMyTrades": True}

        async def watch_order_book(self, symbol: str, limit: int = 1) -> Dict[str, Any]:
            assert limit == 1
            return {
                "symbol": symbol,
                "bids": [[Decimal("64000.0"), Decimal("2.5")]],
                "asks": [[Decimal("64000.4"), Decimal("1.5")]],
                "timestamp": 1700000010000,
            }

        async def watch_my_trades(self, symbol: str) -> List[Dict[str, Any]]:
            return [
                {
                    "id": "okx-tr-1",
                    "order": "okx-ord-1",
                    "symbol": symbol,
                    "side": "sell",
                    "price": "64000.4",
                    "amount": "0.5",
                    "fee": {"cost": "0.01", "currency": "USDT"},
                    "timestamp": 1700000011000,
                }
            ]

    adapter = _make_okx_adapter(FakeOkxEx())
    tk = await adapter.watch_book_ticker("BTC/USDT:USDT")
    assert tk.bid == Decimal("64000.0")
    assert tk.ask == Decimal("64000.4")
    assert tk.last == Decimal("64000.2")
    assert tk.raw["bid_size"] == Decimal("2.5")
    assert tk.raw["ask_size"] == Decimal("1.5")

    fills = await adapter.watch_my_trades("BTC/USDT:USDT")
    assert len(fills) == 1
    assert fills[0].trade_id == "okx-tr-1"
    assert fills[0].side is Side.SELL
    assert fills[0].price == Decimal("64000.4")
    assert fills[0].amount == Decimal("0.5")
    assert fills[0].fee_cost == Decimal("0.01")


# --------------------------------------------------------------------------- #
# 4. ws_state.py: PublicMarketWsPool / WsStateBridge / PrivateAccountWsBridge
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_public_ws_pool_and_ws_bridge_prefer_book_ticker_and_fallback_once(caplog):
    class BookTickerBackend:
        def __init__(self) -> None:
            self.bt_calls = 0
            self.tk_calls = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_book_ticker(self, symbol: str) -> Ticker:
            self.bt_calls += 1
            await asyncio.sleep(0.005)
            return Ticker(
                symbol=symbol,
                last=Decimal("100.05"),
                bid=Decimal("100.0"),
                ask=Decimal("100.1"),
                timestamp=1700000000000,
            )

        async def watch_ticker(self, symbol: str) -> Ticker:
            self.tk_calls += 1
            await asyncio.sleep(0.005)
            return Ticker(symbol=symbol, last=Decimal("99.0"), timestamp=1700000000000)

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(0.05)
            return []

    now = 1700000000100
    bt_backend = BookTickerBackend()
    pool = PublicMarketWsPool(now_ms_fn=lambda: now, stale_ms=5_000, stale_exchange_ms=5_000)
    pool.subscribe("binance", "BTC/USDT:USDT", backend=bt_backend)
    assert await pool.start() is True
    await asyncio.sleep(0.03)
    await pool.stop()

    assert bt_backend.bt_calls >= 1
    assert bt_backend.tk_calls == 0
    latest = pool.latest_ticker("binance", "BTC/USDT:USDT")
    assert latest is not None
    assert latest.bid == Decimal("100.0")
    assert latest.ask == Decimal("100.1")

    # 降级测试：watch_book_ticker 抛 GridNotSupported -> 自动降级回 watch_ticker，告警仅一次且不增重连计数
    class DowngradeBackend:
        def __init__(self) -> None:
            self.bt_calls = 0
            self.tk_calls = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_book_ticker(self, symbol: str) -> Ticker:
            self.bt_calls += 1
            raise GridNotSupported("mock", "watch_book_ticker", "unsupported")

        async def watch_ticker(self, symbol: str) -> Ticker:
            self.tk_calls += 1
            await asyncio.sleep(0.005)
            return Ticker(
                symbol=symbol,
                last=Decimal("200.0"),
                bid=Decimal("199.9"),
                ask=Decimal("200.1"),
                timestamp=1700000000000,
            )

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(0.05)
            return []

    dg_backend = DowngradeBackend()
    bridge = WsStateBridge(
        dg_backend,
        ["ETH/USDT:USDT"],
        now_ms_fn=lambda: now,
        stale_ms=5_000,
        stale_exchange_ms=5_000,
    )
    with caplog.at_level(logging.WARNING, logger="exbot.ws_state"):
        assert await bridge.start() is True
        await asyncio.sleep(0.04)
        await bridge.stop()

    assert dg_backend.bt_calls == 1
    assert dg_backend.tk_calls >= 2
    assert bridge.reconnect_count == 0
    assert bridge.latest_price("ETH/USDT:USDT", now_ms=now) == Decimal("200.0")
    downgrade_warnings = [r for r in caplog.records if "bookTicker" in r.getMessage()]
    assert len(downgrade_warnings) == 1


@pytest.mark.asyncio
async def test_private_ws_bridge_my_trades_loop_closed_loop_and_unsupported_graceful_exit():
    now = 1700000020000

    class TradesBackend:
        def __init__(self) -> None:
            self.sent = False

        def supports_ws(self) -> bool:
            return True

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(0.05)
            return []

        async def watch_my_trades(self, symbol: str) -> List[Fill]:
            if not self.sent:
                self.sent = True
                return [
                    Fill(
                        trade_id="fill-999",
                        order_id="ord-999",
                        symbol=symbol,
                        side=Side.BUY,
                        price=Decimal("65000.0"),
                        amount=Decimal("0.2"),
                        fee_cost=Decimal("0.01"),
                        fee_currency="USDT",
                        timestamp=now,
                    )
                ]
            await asyncio.sleep(0.05)
            return []

    bridge = PrivateAccountWsBridge(
        "acct_p11",
        TradesBackend(),
        ["BTC/USDT:USDT"],
        enable_my_trades=True,
        now_ms_fn=lambda: now,
    )
    assert await bridge.start() is True
    await asyncio.sleep(0.03)
    st = bridge.status(now_ms=now)
    assert st["trade_events"] == 1
    assert st["cached_trades"] == 1
    assert st["healthy"] is True
    await bridge.stop()

    # 当 watch_my_trades 抛 GridNotSupported 时优雅退出，不增 reconnect_count、不污染 healthy
    class UnsupportedTradesBackend:
        def supports_ws(self) -> bool:
            return True

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(0.05)
            return []

        async def watch_my_trades(self, symbol: str) -> List[Fill]:
            raise GridNotSupported("mock", "watch_my_trades", "unsupported")

    bridge2 = PrivateAccountWsBridge(
        "acct_p11_unsup",
        UnsupportedTradesBackend(),
        ["BTC/USDT:USDT"],
        enable_my_trades=True,
        now_ms_fn=lambda: now,
    )
    assert await bridge2.start() is True
    await asyncio.sleep(0.03)
    st2 = bridge2.status(now_ms=now)
    assert st2["reconnect_count"] == 0
    assert st2["errors"] == {}
    assert st2["healthy"] is True
    await bridge2.stop()


# --------------------------------------------------------------------------- #
# 5. MakerEntryExecutor: ticker_fn 注入（构造/属性）+ REST 回退 + 双重硬锁
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_maker_executor_prefers_ws_ticker_fn_and_skips_rest_when_bbo_valid():
    rest_calls = 0
    ws_calls = 0
    placed_orders: List[PlannedOrder] = []

    class Backend:
        async def place_order(self, req: PlannedOrder) -> OrderResult:
            placed_orders.append(req)
            if len(placed_orders) == 1:
                raise GridOrderRejected("binance", "create_order", "Post Only order rejected (-5022)", payload={"reason": "post_only"})
            return OrderResult(
                id="ord-reprice-1",
                client_id=req.client_id,
                status=OrderStatus.OPEN,
                side=req.side,
                price=req.price,
                amount=req.qty,
                filled=Decimal("0"),
                remaining=req.qty,
            )

        async def fetch_ticker(self, symbol: str) -> Ticker:
            nonlocal rest_calls
            rest_calls += 1
            return Ticker(symbol=symbol, last=Decimal("100.0"), bid=Decimal("99.0"), ask=Decimal("99.5"))

    async def ws_ticker_fn(symbol: str) -> Ticker:
        nonlocal ws_calls
        ws_calls += 1
        return Ticker(symbol=symbol, last=Decimal("100.1"), bid=Decimal("100.0"), ask=Decimal("100.3"))

    cfg = SimpleNamespace(chase_max_slippage_pct=Decimal("0.01"), chase_fallback_to_taker=False)
    # 通过属性注入（验证 P0-2 ↔ P1-1 契约）
    executor = MakerEntryExecutor(Backend(), cfg)
    executor.ticker_fn = ws_ticker_fn

    outcome = await executor.place_entry_order(
        _make_planned_order(price=Decimal("100.0")),
        intent=_make_intent(),
        precision=MarketPrecision(amount_step=Decimal("0.01"), price_tick=Decimal("0.1")),
        attempt_seq=1,
    )
    assert outcome.status is MakerPlaceStatus.PLACED
    assert outcome.repriced is True
    assert outcome.fallback_taker is False
    # LONG: min(bid + tick, ask - tick) = min(100.1, 100.2) = 100.1
    assert outcome.used_price == Decimal("100.1")
    assert ws_calls == 1
    assert rest_calls == 0


@pytest.mark.asyncio
async def test_maker_executor_falls_back_to_rest_when_ws_ticker_missing_bbo_or_errors():
    rest_calls = 0
    placed_orders: List[PlannedOrder] = []

    class Backend:
        async def place_order(self, req: PlannedOrder) -> OrderResult:
            placed_orders.append(req)
            if len(placed_orders) % 2 == 1:
                raise GridOrderRejected("binance", "create_order", "post_only", payload={"reason": "post_only"})
            return OrderResult(
                id=f"ord-{len(placed_orders)}",
                client_id=req.client_id,
                status=OrderStatus.OPEN,
                side=req.side,
                price=req.price,
                amount=req.qty,
                filled=Decimal("0"),
                remaining=req.qty,
            )

        async def fetch_ticker(self, symbol: str) -> Ticker:
            nonlocal rest_calls
            rest_calls += 1
            return Ticker(symbol=symbol, last=Decimal("100.2"), bid=Decimal("100.1"), ask=Decimal("100.4"))

    # 场景 A: WS ticker 缺有效 bid/ask
    async def missing_bbo_ws(symbol: str) -> Ticker:
        return Ticker(symbol=symbol, last=Decimal("100.0"), bid=None, ask=Decimal("0"))

    cfg = SimpleNamespace(chase_max_slippage_pct=Decimal("0.01"), chase_fallback_to_taker=False)
    executor = MakerEntryExecutor(Backend(), cfg, ticker_fn=missing_bbo_ws)
    outcome_a = await executor.place_entry_order(
        _make_planned_order(price=Decimal("100.0")),
        intent=_make_intent(),
        precision=MarketPrecision(amount_step=Decimal("0.01"), price_tick=Decimal("0.1")),
        attempt_seq=1,
    )
    assert outcome_a.status is MakerPlaceStatus.PLACED
    assert outcome_a.used_price == Decimal("100.2")
    assert rest_calls == 1

    # 场景 B: WS ticker_fn 抛异常 -> 优雅降级 REST
    async def failing_ws(symbol: str) -> Ticker:
        raise RuntimeError("ws cache error")

    executor.ticker_fn = failing_ws
    outcome_b = await executor.place_entry_order(
        _make_planned_order(price=Decimal("100.0")),
        intent=_make_intent(),
        precision=MarketPrecision(amount_step=Decimal("0.01"), price_tick=Decimal("0.1")),
        attempt_seq=2,
    )
    assert outcome_b.status is MakerPlaceStatus.PLACED
    assert outcome_b.used_price == Decimal("100.2")
    assert rest_calls == 2


@pytest.mark.asyncio
async def test_maker_executor_enforces_no_taker_fallback_and_slippage_reject_with_ws_bbo():
    placed_orders: List[PlannedOrder] = []

    class AlwaysRejectBackend:
        async def place_order(self, req: PlannedOrder) -> OrderResult:
            placed_orders.append(req)
            raise GridOrderRejected("binance", "create_order", "post_only", payload={"reason": "post_only"})

        async def fetch_ticker(self, symbol: str) -> Ticker:
            return Ticker(symbol=symbol, last=Decimal("100.1"), bid=Decimal("100.0"), ask=Decimal("100.2"))

    # 1) 双重硬锁：config.chase_fallback_to_taker=False 时即使 allow_taker_fallback=True 也绝不下发 post_only=False
    async def ok_ws(symbol: str) -> Ticker:
        return Ticker(symbol=symbol, last=Decimal("100.1"), bid=Decimal("100.0"), ask=Decimal("100.2"))

    cfg = SimpleNamespace(chase_max_slippage_pct=Decimal("0.01"), chase_fallback_to_taker=False)
    executor = MakerEntryExecutor(AlwaysRejectBackend(), cfg, ticker_fn=ok_ws)
    outcome = await executor.place_entry_order(
        _make_planned_order(price=Decimal("100.0")),
        intent=_make_intent(),
        precision=MarketPrecision(amount_step=Decimal("0.01"), price_tick=Decimal("0.1")),
        attempt_seq=1,
        allow_taker_fallback=True,
    )
    assert outcome.status is MakerPlaceStatus.POST_ONLY_REJECTED
    assert outcome.fallback_taker is False
    assert all(o.post_only is True for o in placed_orders)

    # 2) WS BBO 突破滑点上限 -> SKIPPED_OUT_OF_BOUNDS
    async def oob_ws(symbol: str) -> Ticker:
        return Ticker(symbol=symbol, last=Decimal("105.0"), bid=Decimal("104.9"), ask=Decimal("105.1"))

    executor.ticker_fn = oob_ws
    outcome_oob = await executor.place_entry_order(
        _make_planned_order(price=Decimal("100.0")),
        intent=_make_intent(),
        precision=MarketPrecision(amount_step=Decimal("0.01"), price_tick=Decimal("0.1")),
        attempt_seq=2,
        allow_taker_fallback=True,
    )
    assert outcome_oob.status is MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS
    assert outcome_oob.reason == "maker_reprice_out_of_bounds"
