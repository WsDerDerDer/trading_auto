# -*- coding: utf-8 -*-
"""Comprehensive deterministic tests for Shadow Paper Trading core engine (M1 + M3)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from exbot.paper_backend import (
    PaperBackend,
    PaperConfig,
    ReadOnlyMarketDataProxy,
    load_paper_state_summary,
    reset_paper_state_file,
)
from exbot.planner import PlannedOrder, make_strategy_client_id
from exexec.models import (
    ONE,
    ZERO,
    FundingRate,
    MarginMode,
    MarketPrecision,
    OrderStatus,
    Side,
    Ticker,
)


class FakeMarketDataSource:
    """Mock public market data + poisoned private write methods to verify isolation."""

    def __init__(self) -> None:
        self.tickers: Dict[str, Ticker] = {}
        self.precisions: Dict[str, MarketPrecision] = {
            "BTC/USDT:USDT": MarketPrecision(
                amount_step=Decimal("0.001"),
                price_tick=Decimal("0.1"),
                min_notional=Decimal("5"),
                contract_size=Decimal("1"),
                min_amount=Decimal("0.001"),
            ),
            "ETH/USDT:USDT": MarketPrecision(
                amount_step=Decimal("0.001"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                contract_size=Decimal("1"),
                min_amount=Decimal("0.001"),
            ),
        }
        self.ohlcv: Dict[str, List[List[Any]]] = {}
        self.funding_history: Dict[str, List[Any]] = {}
        self.funding_history_calls: int = 0
        self.ohlcv_calls: int = 0
        self.ohlcv_error: Optional[Exception] = None
        self.closed: bool = False
        self.markets_loaded: bool = False
        self.private_calls: List[str] = []

        # Poisoned attributes that must NEVER be accessible via proxy
        self._adapter = object()
        self.adapter = object()

    async def load_markets(self) -> None:
        self.markets_loaded = True

    async def market_precision(self, symbol: str) -> MarketPrecision:
        if symbol in self.precisions:
            return self.precisions[symbol]
        raise KeyError(symbol)

    async def fetch_ticker(self, symbol: str) -> Ticker:
        return self.tickers[symbol]

    async def fetch_ohlcv(
        self, symbol: str, *, timeframe: str = "4h", limit: int = 60
    ) -> List[List[Any]]:
        self.ohlcv_calls += 1
        if self.ohlcv_error is not None:
            raise self.ohlcv_error
        return list(self.ohlcv.get(symbol, []))[-limit:]

    async def fetch_ohlcv_extended(
        self, symbol: str, *, timeframe: str = "4h", limit: int = 200
    ) -> List[List[Any]]:
        return list(self.ohlcv.get(symbol, []))[-limit:]

    async def fetch_funding_rate_history(
        self, symbol: str, *, since: Optional[int] = None, limit: int = 30
    ) -> List[Any]:
        self.funding_history_calls += 1
        return list(self.funding_history.get(symbol, []))[:limit]

    async def fetch_funding_rate(self, symbol: str) -> Optional[FundingRate]:
        rows = self.funding_history.get(symbol, [])
        return rows[-1] if rows else None

    async def watch_ticker(self, symbol: str) -> Ticker:
        return self.tickers[symbol]

    def supports_ws(self) -> bool:
        return True

    async def close(self) -> None:
        self.closed = True

    # Private / write methods that must NEVER be called or exposed
    async def place_order(self, *args: Any, **kwargs: Any) -> Any:
        self.private_calls.append("place_order")
        raise AssertionError("place_order must never be called on live source")

    async def create_order(self, *args: Any, **kwargs: Any) -> Any:
        self.private_calls.append("create_order")
        raise AssertionError("create_order must never be called on live source")

    async def cancel_order(self, *args: Any, **kwargs: Any) -> Any:
        self.private_calls.append("cancel_order")
        raise AssertionError("cancel_order must never be called on live source")

    async def prepare_margin(self, *args: Any, **kwargs: Any) -> Any:
        self.private_calls.append("prepare_margin")
        raise AssertionError("prepare_margin must never be called on live source")

    async def fetch_balance(self, *args: Any, **kwargs: Any) -> Any:
        self.private_calls.append("fetch_balance")
        raise AssertionError("fetch_balance must never be called on live source")

    async def fetch_positions(self, *args: Any, **kwargs: Any) -> Any:
        self.private_calls.append("fetch_positions")
        raise AssertionError("fetch_positions must never be called on live source")

    async def fetch_open_orders(self, *args: Any, **kwargs: Any) -> Any:
        self.private_calls.append("fetch_open_orders")
        raise AssertionError("fetch_open_orders must never be called on live source")

    async def fetch_my_trades(self, *args: Any, **kwargs: Any) -> Any:
        self.private_calls.append("fetch_my_trades")
        raise AssertionError("fetch_my_trades must never be called on live source")


class MutableClock:
    def __init__(self, start_ms: int = 1_700_000_000_000) -> None:
        self.now_ms = start_ms

    def __call__(self) -> int:
        return self.now_ms

    def advance(self, delta_ms: int) -> int:
        self.now_ms += delta_ms
        return self.now_ms


def _make_ticker(
    symbol: str,
    last: str,
    *,
    bid: Optional[str] = None,
    ask: Optional[str] = None,
    mark: Optional[str] = None,
    ts_ms: int = 1_700_000_000_000,
) -> Ticker:
    raw: Dict[str, Any] = {}
    if mark is not None:
        raw["markPrice"] = mark
    return Ticker(
        symbol=symbol,
        last=Decimal(last),
        bid=Decimal(bid) if bid is not None else Decimal(last),
        ask=Decimal(ask) if ask is not None else Decimal(last),
        timestamp=ts_ms,
        raw=raw,
    )


def _make_backend(
    source: Optional[FakeMarketDataSource] = None,
    *,
    hedge_mode: bool = False,
    config: Optional[PaperConfig] = None,
    clock: Optional[MutableClock] = None,
    account_id: str = "shadow_acc",
) -> PaperBackend:
    src = source if source is not None else FakeMarketDataSource()
    clk = clock if clock is not None else MutableClock()
    return PaperBackend(
        src,
        account_id=account_id,
        exchange="binance",
        hedge_mode=hedge_mode,
        config=config or PaperConfig(),
        clock_ms_fn=clk,
    )


# --------------------------------------------------------------------------- #
# 1. PaperConfig
# --------------------------------------------------------------------------- #


def test_paper_config_defaults_and_frozen() -> None:
    cfg = PaperConfig()
    assert cfg.initial_equity == Decimal("10000")
    assert cfg.quote_currency == "USDT"
    assert cfg.maker_fee_rate == Decimal("0.0002")
    assert cfg.taker_fee_rate == Decimal("0.0005")
    assert cfg.taker_slippage_bps == Decimal("3")
    assert cfg.stop_slippage_bps == Decimal("5")
    assert cfg.default_mmr == Decimal("0.005")
    assert cfg.default_leverage == 1
    assert cfg.enable_intrabar_fill is True
    assert cfg.enable_funding is True
    assert cfg.state_path is None
    assert cfg.audit_path is None
    with pytest.raises(Exception):
        cfg.initial_equity = Decimal("20000")  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_equity": Decimal("0")},
        {"initial_equity": Decimal("-100")},
        {"maker_fee_rate": Decimal("-0.0001")},
        {"taker_fee_rate": Decimal("-0.0005")},
        {"taker_slippage_bps": Decimal("-1")},
        {"stop_slippage_bps": Decimal("-1")},
        {"default_mmr": Decimal("-0.001")},
        {"default_leverage": 0},
        {"default_leverage": -2},
        {"quote_currency": "  "},
    ],
)
def test_paper_config_validation_errors(kwargs: Dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        PaperConfig(**kwargs)


def test_paper_config_from_mapping_full_and_fallbacks() -> None:
    cfg = PaperConfig.from_mapping(
        {
            "initial_equity": "25000",
            "quote_currency": "usdc",
            "maker_fee_rate": "0.0001",
            "taker_fee_rate": "0.0004",
            "taker_slippage_bps": "2",
            "stop_slippage_bps": "6",
            "default_mmr": "0.004",
            "default_leverage": 3,
            "enable_intrabar_fill": "false",
            "enable_funding": "0",
            "state_path": "state/custom.json",
            "audit_path": "logs/custom.jsonl",
        }
    )
    assert cfg.initial_equity == Decimal("25000")
    assert cfg.quote_currency == "USDC"
    assert cfg.maker_fee_rate == Decimal("0.0001")
    assert cfg.taker_fee_rate == Decimal("0.0004")
    assert cfg.taker_slippage_bps == Decimal("2")
    assert cfg.stop_slippage_bps == Decimal("6")
    assert cfg.default_mmr == Decimal("0.004")
    assert cfg.default_leverage == 3
    assert cfg.enable_intrabar_fill is False
    assert cfg.enable_funding is False
    assert cfg.state_path == "state/custom.json"
    assert cfg.audit_path == "logs/custom.jsonl"


def test_paper_config_from_mapping_none_uses_fallbacks() -> None:
    cfg = PaperConfig.from_mapping(
        None,
        fallback_equity=Decimal("5000"),
        default_state_path="state/fb.json",
        default_audit_path="logs/fb.jsonl",
        default_leverage=4,
    )
    assert cfg.initial_equity == Decimal("5000")
    assert cfg.state_path == "state/fb.json"
    assert cfg.audit_path == "logs/fb.jsonl"
    assert cfg.default_leverage == 4


# --------------------------------------------------------------------------- #
# 2. ReadOnlyMarketDataProxy & Zero-Leakage
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_readonly_proxy_whitelisted_methods_work() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000")
    src.ohlcv["BTC/USDT:USDT"] = [[1000, 1, 2, 0.5, 1.5, 10]]
    proxy = ReadOnlyMarketDataProxy(src)

    await proxy.load_markets()
    assert src.markets_loaded is True
    assert (await proxy.market_precision("BTC/USDT:USDT")).price_tick == Decimal("0.1")
    assert (await proxy.fetch_ticker("BTC/USDT:USDT")).last == Decimal("50000")
    assert len(await proxy.fetch_ohlcv("BTC/USDT:USDT")) == 1
    assert len(await proxy.fetch_ohlcv_extended("BTC/USDT:USDT")) == 1
    assert await proxy.fetch_funding_rate_history("BTC/USDT:USDT") == []
    assert await proxy.fetch_funding_rate("BTC/USDT:USDT") is None
    assert (await proxy.watch_ticker("BTC/USDT:USDT")).last == Decimal("50000")
    assert proxy.supports_ws() is True
    await proxy.close()
    assert src.closed is True


@pytest.mark.parametrize(
    "blocked_attr",
    [
        "_adapter",
        "adapter",
        "place_order",
        "create_order",
        "cancel_order",
        "prepare_margin",
        "fetch_balance",
        "fetch_positions",
        "fetch_open_orders",
        "fetch_my_trades",
        "private_calls",
    ],
)
def test_readonly_proxy_blocks_non_whitelisted_attributes(blocked_attr: str) -> None:
    src = FakeMarketDataSource()
    proxy = ReadOnlyMarketDataProxy(src)
    assert not hasattr(proxy, blocked_attr)
    with pytest.raises(AttributeError):
        getattr(proxy, blocked_attr)


def test_readonly_proxy_immutable() -> None:
    proxy = ReadOnlyMarketDataProxy(FakeMarketDataSource())
    with pytest.raises(AttributeError):
        proxy._adapter = object()  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        del proxy._source


@pytest.mark.asyncio
async def test_paper_backend_zero_leakage_invariants() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49999", ask="50001")
    backend = _make_backend(src)

    assert backend.is_paper_backend is True
    assert backend.environment == "paper"
    assert backend.supports_ws() is False
    assert not hasattr(backend, "_adapter")
    assert not hasattr(backend, "adapter")

    await backend.prepare_margin("BTC/USDT:USDT", MarginMode.CROSS, 3)
    await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="market",
            qty=Decimal("0.1"),
            price=Decimal("50000"),
        )
    )
    assert src.private_calls == []


# --------------------------------------------------------------------------- #
# 3. Market Orders, Slippage, Fees, Accounting
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_market_buy_slippage_and_taker_fee() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49990", ask="50010")
    cfg = PaperConfig(
        initial_equity=Decimal("10000"),
        taker_fee_rate=Decimal("0.0005"),
        taker_slippage_bps=Decimal("3"),
    )
    backend = _make_backend(src, config=cfg)

    res = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="market",
            qty=Decimal("0.1"),
            price=None,
            client_id="mkt_buy_1",
        )
    )
    expected_px = Decimal("50010") * (ONE + Decimal("3") / Decimal("10000"))
    expected_fee = expected_px * Decimal("0.1") * Decimal("0.0005")
    assert res.status == OrderStatus.CLOSED
    assert res.filled == Decimal("0.1")
    assert res.remaining == ZERO
    assert res.avg_price == expected_px
    assert res.fee_cost == expected_fee
    assert res.fee_currency == "USDT"

    positions = await backend.fetch_positions("BTC/USDT:USDT")
    assert len(positions) == 1
    assert positions[0].side == "long"
    assert positions[0].contracts == Decimal("0.1")
    assert positions[0].entry_price == expected_px


@pytest.mark.asyncio
async def test_market_roundtrip_realized_pnl_and_wallet_balance() -> None:
    src = FakeMarketDataSource()
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2000", bid="2000", ask="2000")
    cfg = PaperConfig(
        initial_equity=Decimal("10000"),
        taker_fee_rate=Decimal("0.0005"),
        taker_slippage_bps=Decimal("0"),
    )
    backend = _make_backend(src, config=cfg)

    await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="ETH/USDT:USDT",
            side=Side.BUY,
            order_type="market",
            qty=Decimal("2"),
            price=None,
        )
    )
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2100", bid="2100", ask="2100")
    await backend.fetch_ticker("ETH/USDT:USDT")

    close_res = await backend.close_position_market("ETH/USDT:USDT", Side.SELL, Decimal("2"))
    assert close_res.status == OrderStatus.CLOSED
    assert close_res.avg_price == Decimal("2100")

    # Gross PnL = (2100 - 2000) * 2 = +200
    # Entry fee = 4000 * 0.0005 = 2.0, Exit fee = 4200 * 0.0005 = 2.1 -> total fee = 4.1
    bal = (await backend.fetch_balance("USDT"))["USDT"]
    assert bal.total == Decimal("10000") + Decimal("200") - Decimal("4.1")
    assert bal.used == ZERO
    assert await backend.fetch_positions() == []


@pytest.mark.asyncio
async def test_position_add_weighted_avg_and_oneway_flip() -> None:
    src = FakeMarketDataSource()
    cfg = PaperConfig(
        initial_equity=Decimal("10000"),
        taker_fee_rate=ZERO,
        taker_slippage_bps=ZERO,
    )
    backend = _make_backend(src, config=cfg, hedge_mode=False)

    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2000")
    await backend.place_order(
        PlannedOrder(role="entry", symbol="ETH/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("1"), price=None)
    )
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2200")
    await backend.fetch_ticker("ETH/USDT:USDT")
    await backend.place_order(
        PlannedOrder(role="entry", symbol="ETH/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("1"), price=None)
    )
    pos = (await backend.fetch_positions("ETH/USDT:USDT"))[0]
    assert pos.contracts == Decimal("2")
    assert pos.entry_price == Decimal("2100")

    # Flip from +2 to -1 by selling 3 at 2300
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2300")
    await backend.fetch_ticker("ETH/USDT:USDT")
    await backend.place_order(
        PlannedOrder(role="entry", symbol="ETH/USDT:USDT", side=Side.SELL, order_type="market", qty=Decimal("3"), price=None)
    )
    pos2 = (await backend.fetch_positions("ETH/USDT:USDT"))[0]
    assert pos2.side == "short"
    assert pos2.contracts == Decimal("1")
    assert pos2.entry_price == Decimal("2300")
    # Realized PnL from closing +2 at 2300 vs 2100 = +400
    bal = (await backend.fetch_balance("USDT"))["USDT"]
    assert bal.total == Decimal("10400")


# --------------------------------------------------------------------------- #
# 4. Limit Orders: GTX, Crossing Taker, Resting Maker, IOC/FOK, Cancel
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_limit_post_only_and_gtx_crossing_rejected() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49999", ask="50001")
    backend = _make_backend(src)
    await backend.fetch_ticker("BTC/USDT:USDT")

    r1 = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.1"),
            price=Decimal("50001"),
            post_only=True,
            client_id="po_cross_buy",
        )
    )
    assert r1.status == OrderStatus.CANCELED
    assert r1.filled == ZERO
    assert r1.raw.get("code") == -5022

    r2 = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.SELL,
            order_type="limit",
            qty=Decimal("0.1"),
            price=Decimal("49999"),
            post_only=False,
            time_in_force="GTX",
            client_id="gtx_cross_sell",
        )
    )
    assert r2.status == OrderStatus.CANCELED
    assert r2.filled == ZERO
    assert await backend.fetch_positions() == []


@pytest.mark.asyncio
async def test_limit_non_post_only_crossing_fills_immediately_as_taker() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49995", ask="50005")
    cfg = PaperConfig(maker_fee_rate=Decimal("0.0002"), taker_fee_rate=Decimal("0.0005"))
    backend = _make_backend(src, config=cfg)
    await backend.fetch_ticker("BTC/USDT:USDT")

    res = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.2"),
            price=Decimal("50020"),
            post_only=False,
        )
    )
    assert res.status == OrderStatus.CLOSED
    assert res.avg_price == Decimal("50005")  # filled at ask
    assert res.fee_cost == Decimal("50005") * Decimal("0.2") * Decimal("0.0005")
    trades = await backend.fetch_my_trades("BTC/USDT:USDT")
    assert trades[0]["maker"] is False
    assert trades[0]["takerOrMaker"] == "taker"


@pytest.mark.asyncio
async def test_limit_resting_fills_as_maker_on_ticker_touch() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49995", ask="50005")
    cfg = PaperConfig(maker_fee_rate=Decimal("0.0002"), taker_fee_rate=Decimal("0.0005"))
    backend = _make_backend(src, config=cfg)
    await backend.fetch_ticker("BTC/USDT:USDT")

    placed = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.1"),
            price=Decimal("49500"),
            post_only=True,
        )
    )
    assert placed.status == OrderStatus.OPEN
    assert len(await backend.fetch_open_orders("BTC/USDT:USDT")) == 1

    # Price drops to touch limit
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "49490", bid="49485", ask="49495")
    await backend.fetch_ticker("BTC/USDT:USDT")

    fetched = await backend.fetch_order(placed.id or "", "BTC/USDT:USDT")
    assert fetched.status == OrderStatus.CLOSED
    assert fetched.avg_price == Decimal("49500")
    assert fetched.fee_cost == Decimal("49500") * Decimal("0.1") * Decimal("0.0002")
    assert await backend.fetch_open_orders("BTC/USDT:USDT") == []
    trades = await backend.fetch_my_trades("BTC/USDT:USDT")
    assert trades[0]["maker"] is True


@pytest.mark.asyncio
async def test_limit_ioc_unfilled_expires() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49995", ask="50005")
    backend = _make_backend(src)
    await backend.fetch_ticker("BTC/USDT:USDT")

    res = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.1"),
            price=Decimal("49000"),
            time_in_force="IOC",
        )
    )
    assert res.status == OrderStatus.EXPIRED
    assert res.filled == ZERO
    assert await backend.fetch_open_orders("BTC/USDT:USDT") == []


@pytest.mark.asyncio
async def test_cancel_order_checks_cached_ticker_before_canceling() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49995", ask="50005")
    backend = _make_backend(src)
    await backend.fetch_ticker("BTC/USDT:USDT")

    o1 = await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="limit", qty=Decimal("0.1"), price=Decimal("49000"))
    )
    canceled = await backend.cancel_order(o1.id or "", "BTC/USDT:USDT")
    assert canceled.status == OrderStatus.CANCELED

    o2 = await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="limit", qty=Decimal("0.1"), price=Decimal("49500"))
    )
    # Simulate cached ticker updated directly to touching price before cancel
    backend._last_tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "49400", bid="49395", ask="49405")
    res2 = await backend.cancel_order(o2.id or "", "BTC/USDT:USDT")
    assert res2.status == OrderStatus.CLOSED
    assert res2.filled == Decimal("0.1")


# --------------------------------------------------------------------------- #
# 5. 1m Intrabar Wick Fill
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_intrabar_fill_triggers_only_on_post_order_bars() -> None:
    clock = MutableClock(start_ms=1_700_000_100_000)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49995", ask="50005", ts_ms=clock.now_ms)
    backend = _make_backend(src, clock=clock, config=PaperConfig(enable_intrabar_fill=True))
    await backend.fetch_ticker("BTC/USDT:USDT")

    placed = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.1"),
            price=Decimal("49200"),
            post_only=True,
        )
    )
    assert placed.status == OrderStatus.OPEN

    # Pre-order 1m bar dipped to 49000 -> MUST NOT trigger!
    pre_order_bar = [clock.now_ms - 60_000, 49900, 50000, 49000, 49950, 100]
    changed = await backend.step_symbol("BTC/USDT:USDT", ohlcv_1m=[pre_order_bar])
    assert changed == []
    assert (await backend.fetch_order(placed.id or "", "BTC/USDT:USDT")).status == OrderStatus.OPEN

    # Post-order 1m bar dips to 49150 -> MUST trigger maker fill at 49200
    post_order_bar = [clock.now_ms + 60_000, 49950, 50000, 49150, 49800, 120]
    changed2 = await backend.step_symbol("BTC/USDT:USDT", ohlcv_1m=[pre_order_bar, post_order_bar])
    assert len(changed2) == 1
    assert changed2[0].status == OrderStatus.CLOSED
    assert changed2[0].avg_price == Decimal("49200")


@pytest.mark.asyncio
async def test_intrabar_fill_disabled_ignores_bars() -> None:
    clock = MutableClock(start_ms=1_700_000_100_000)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49995", ask="50005", ts_ms=clock.now_ms)
    backend = _make_backend(src, clock=clock, config=PaperConfig(enable_intrabar_fill=False))
    await backend.fetch_ticker("BTC/USDT:USDT")

    placed = await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="limit", qty=Decimal("0.1"), price=Decimal("49200"))
    )
    post_bar = [clock.now_ms + 60_000, 49950, 50000, 48000, 49800, 120]
    changed = await backend.step_symbol("BTC/USDT:USDT", ohlcv_1m=[post_bar])
    assert changed == []
    assert (await backend.fetch_order(placed.id or "", "BTC/USDT:USDT")).status == OrderStatus.OPEN


# --------------------------------------------------------------------------- #
# 6. Conditional Stop Orders (stop_market & stop_limit + gap-through)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_stop_market_sell_triggers_with_stop_slippage() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="50000", ask="50000")
    cfg = PaperConfig(stop_slippage_bps=Decimal("5"), taker_slippage_bps=ZERO, taker_fee_rate=Decimal("0.0005"))
    backend = _make_backend(src, config=cfg)

    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.1"), price=None)
    )
    sl = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="BTC/USDT:USDT",
            side=Side.SELL,
            order_type="stop_market",
            qty=Decimal("0.1"),
            price=None,
            stop_price=Decimal("49000"),
            reduce_only=True,
        )
    )
    assert sl.status == OrderStatus.OPEN
    assert len(await backend.fetch_open_orders("BTC/USDT:USDT")) == 1

    # Above stop -> still open
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "49100", bid="49100", ask="49100")
    await backend.fetch_ticker("BTC/USDT:USDT")
    assert (await backend.fetch_order(sl.id or "", "BTC/USDT:USDT")).status == OrderStatus.OPEN

    # Drops to 48950 -> triggers stop_market
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "48950", bid="48950", ask="48955")
    await backend.fetch_ticker("BTC/USDT:USDT")
    sl_after = await backend.fetch_order(sl.id or "", "BTC/USDT:USDT")
    expected_fill = Decimal("48950") * (ONE - Decimal("5") / Decimal("10000"))
    assert sl_after.status == OrderStatus.CLOSED
    assert sl_after.avg_price == expected_fill
    assert await backend.fetch_positions() == []


@pytest.mark.asyncio
async def test_stop_limit_triggers_and_fills_within_limit() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000")
    backend = _make_backend(src, config=PaperConfig(taker_slippage_bps=ZERO))

    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.1"), price=None)
    )
    sl = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="BTC/USDT:USDT",
            side=Side.SELL,
            order_type="stop_limit",
            qty=Decimal("0.1"),
            price=Decimal("48900"),
            stop_price=Decimal("49000"),
            reduce_only=True,
        )
    )
    assert sl.status == OrderStatus.OPEN

    # Price drops to 48950 (<= stop 49000, >= limit 48900) -> fills immediately
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "48950", bid="48950", ask="48960")
    await backend.fetch_ticker("BTC/USDT:USDT")
    sl_after = await backend.fetch_order(sl.id or "", "BTC/USDT:USDT")
    assert sl_after.status == OrderStatus.CLOSED
    assert sl_after.avg_price == Decimal("48950")
    assert await backend.fetch_positions() == []


@pytest.mark.asyncio
async def test_stop_limit_gap_through_stays_open_for_failsafe_and_fills_on_rebound() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000")
    backend = _make_backend(src, config=PaperConfig(taker_slippage_bps=ZERO))

    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.1"), price=None)
    )
    sl = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="BTC/USDT:USDT",
            side=Side.SELL,
            order_type="stop_limit",
            qty=Decimal("0.1"),
            price=Decimal("48900"),
            stop_price=Decimal("49000"),
            reduce_only=True,
        )
    )

    # Flash crash gaps past limit 48900 straight to 48200!
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "48200", bid="48200", ask="48210")
    await backend.fetch_ticker("BTC/USDT:USDT")
    sl_gapped = await backend.fetch_order(sl.id or "", "BTC/USDT:USDT")
    assert sl_gapped.status == OrderStatus.OPEN
    assert sl_gapped.raw.get("triggered") is True
    assert len(await backend.fetch_positions()) == 1  # still exposed!

    # If price rebounds back to 48910, resting triggered limit fills at 48900
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "48910", bid="48910", ask="48920")
    await backend.fetch_ticker("BTC/USDT:USDT")
    sl_filled = await backend.fetch_order(sl.id or "", "BTC/USDT:USDT")
    assert sl_filled.status == OrderStatus.CLOSED
    assert sl_filled.avg_price == Decimal("48900")
    assert await backend.fetch_positions() == []


@pytest.mark.asyncio
async def test_stop_limit_short_buy_gap_through_stays_open() -> None:
    src = FakeMarketDataSource()
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2000")
    backend = _make_backend(src, config=PaperConfig(taker_slippage_bps=ZERO))

    await backend.place_order(
        PlannedOrder(role="entry", symbol="ETH/USDT:USDT", side=Side.SELL, order_type="market", qty=Decimal("1"), price=None)
    )
    sl = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="ETH/USDT:USDT",
            side=Side.BUY,
            order_type="stop_limit",
            qty=Decimal("1"),
            price=Decimal("2060"),
            stop_price=Decimal("2050"),
            reduce_only=True,
        )
    )
    # Gap up straight to 2120 -> triggered but stays OPEN
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2120", bid="2119", ask="2120")
    await backend.fetch_ticker("ETH/USDT:USDT")
    sl_after = await backend.fetch_order(sl.id or "", "ETH/USDT:USDT")
    assert sl_after.status == OrderStatus.OPEN
    assert sl_after.raw.get("triggered") is True


@pytest.mark.asyncio
async def test_stop_market_triggered_by_intrabar_wick() -> None:
    clock = MutableClock(start_ms=1_700_000_200_000)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", ts_ms=clock.now_ms)
    backend = _make_backend(src, clock=clock, config=PaperConfig(stop_slippage_bps=ZERO, taker_slippage_bps=ZERO))

    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.1"), price=None)
    )
    sl = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="BTC/USDT:USDT",
            side=Side.SELL,
            order_type="stop_market",
            qty=Decimal("0.1"),
            price=None,
            stop_price=Decimal("49000"),
            reduce_only=True,
        )
    )
    # Pre-order bar ignored
    await backend.step_symbol("BTC/USDT:USDT", ohlcv_1m=[[clock.now_ms - 60_000, 50000, 50100, 48000, 50000, 50]])
    assert (await backend.fetch_order(sl.id or "", "BTC/USDT:USDT")).status == OrderStatus.OPEN

    # Post-order bar hits 48900 -> triggers stop_market at stop_price 49000
    await backend.step_symbol("BTC/USDT:USDT", ohlcv_1m=[[clock.now_ms + 60_000, 50000, 50050, 48900, 49800, 50]])
    sl_after = await backend.fetch_order(sl.id or "", "BTC/USDT:USDT")
    assert sl_after.status == OrderStatus.CLOSED
    assert sl_after.avg_price == Decimal("49000")


# --------------------------------------------------------------------------- #
# 7. Hedge Mode vs One-Way, reduce_only, client_id Idempotency, Quantization
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_hedge_mode_rejects_invalid_position_side_4061() -> None:
    backend = _make_backend(hedge_mode=True)
    for bad_ps in (None, "BOTH"):
        with pytest.raises(ValueError, match="-4061"):
            await backend.place_order(
                PlannedOrder(
                    role="entry",
                    symbol="BTC/USDT:USDT",
                    side=Side.BUY,
                    order_type="limit",
                    qty=Decimal("0.1"),
                    price=Decimal("50000"),
                    position_side=bad_ps,
                )
            )


@pytest.mark.asyncio
async def test_oneway_mode_rejects_hedge_position_side_4061() -> None:
    backend = _make_backend(hedge_mode=False)
    for bad_ps in ("LONG", "SHORT"):
        with pytest.raises(ValueError, match="-4061"):
            await backend.place_order(
                PlannedOrder(
                    role="entry",
                    symbol="BTC/USDT:USDT",
                    side=Side.BUY,
                    order_type="limit",
                    qty=Decimal("0.1"),
                    price=Decimal("50000"),
                    position_side=bad_ps,
                )
            )


@pytest.mark.asyncio
async def test_hedge_mode_independent_long_and_short_legs() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000")
    backend = _make_backend(src, hedge_mode=True, config=PaperConfig(taker_slippage_bps=ZERO, taker_fee_rate=ZERO))

    await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="market",
            qty=Decimal("0.2"),
            price=None,
            position_side="LONG",
        )
    )
    await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.SELL,
            order_type="market",
            qty=Decimal("0.15"),
            price=None,
            position_side="SHORT",
        )
    )
    positions = await backend.fetch_positions("BTC/USDT:USDT")
    assert len(positions) == 2
    by_side = {p.side: p for p in positions}
    assert by_side["long"].contracts == Decimal("0.2")
    assert by_side["short"].contracts == Decimal("0.15")

    # Close only LONG leg; SHORT leg remains untouched
    await backend.close_position_market("BTC/USDT:USDT", Side.SELL, Decimal("0.2"), position_side="LONG")
    positions_after = await backend.fetch_positions("BTC/USDT:USDT")
    assert len(positions_after) == 1
    assert positions_after[0].side == "short"
    assert positions_after[0].contracts == Decimal("0.15")


@pytest.mark.asyncio
async def test_reduce_only_rejects_flat_and_clamps_excess_and_cancels_stale() -> None:
    src = FakeMarketDataSource()
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2000")
    backend = _make_backend(src, config=PaperConfig(taker_slippage_bps=ZERO, taker_fee_rate=ZERO))

    # Flat -> reduce_only rejected
    rej = await backend.place_order(
        PlannedOrder(
            role="take_profit",
            symbol="ETH/USDT:USDT",
            side=Side.SELL,
            order_type="limit",
            qty=Decimal("1"),
            price=Decimal("2100"),
            reduce_only=True,
        )
    )
    assert rej.status == OrderStatus.REJECTED

    # Open 1.0 ETH long
    await backend.place_order(
        PlannedOrder(role="entry", symbol="ETH/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("1"), price=None)
    )
    # Place reduce_only limit for 2.0 ETH -> clamped to 1.0
    tp = await backend.place_order(
        PlannedOrder(
            role="take_profit",
            symbol="ETH/USDT:USDT",
            side=Side.SELL,
            order_type="limit",
            qty=Decimal("2"),
            price=Decimal("2100"),
            reduce_only=True,
        )
    )
    assert tp.status == OrderStatus.OPEN
    assert tp.amount == Decimal("1")

    # Place another reduce_only SL
    sl = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="ETH/USDT:USDT",
            side=Side.SELL,
            order_type="stop_market",
            qty=Decimal("1"),
            price=None,
            stop_price=Decimal("1900"),
            reduce_only=True,
        )
    )
    # TP fills first at 2100
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2105")
    await backend.fetch_ticker("ETH/USDT:USDT")
    assert (await backend.fetch_order(tp.id or "", "ETH/USDT:USDT")).status == OrderStatus.CLOSED
    assert await backend.fetch_positions() == []

    # Later price crashes to 1850 -> stale reduce_only SL must cancel instead of opening short!
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "1850")
    await backend.fetch_ticker("ETH/USDT:USDT")
    assert (await backend.fetch_order(sl.id or "", "ETH/USDT:USDT")).status == OrderStatus.CANCELED
    assert await backend.fetch_positions() == []


@pytest.mark.asyncio
async def test_client_id_idempotency_and_lookup() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000")
    backend = _make_backend(src, config=PaperConfig(taker_slippage_bps=ZERO))

    order = PlannedOrder(
        role="entry",
        symbol="BTC/USDT:USDT",
        side=Side.BUY,
        order_type="market",
        qty=Decimal("0.1"),
        price=None,
        client_id="idemp_cid_001",
    )
    r1 = await backend.place_order(order)
    r2 = await backend.place_order(order)
    assert r1.id == r2.id
    assert len(await backend.fetch_my_trades("BTC/USDT:USDT")) == 1
    assert (await backend.fetch_positions("BTC/USDT:USDT"))[0].contracts == Decimal("0.1")

    found = await backend.fetch_order_by_client_id("idemp_cid_001", "BTC/USDT:USDT")
    assert found is not None
    assert found.id == r1.id
    assert await backend.fetch_order_by_client_id("missing_cid", "BTC/USDT:USDT") is None


@pytest.mark.asyncio
async def test_precision_quantization_applied() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000")
    backend = _make_backend(src)
    await backend.fetch_ticker("BTC/USDT:USDT")

    res = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.1239"),  # step 0.001 -> 0.123
            price=Decimal("49000.14"),  # tick 0.1 -> 49000.1
        )
    )
    assert res.amount == Decimal("0.123")
    assert res.price == Decimal("49000.1")


# --------------------------------------------------------------------------- #
# 8. Balance, MarginInfo, Trades, Drawdown & Strategy Breakdown
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_balance_margin_info_and_liquidation_price() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000")
    cfg = PaperConfig(
        initial_equity=Decimal("10000"),
        taker_slippage_bps=ZERO,
        taker_fee_rate=ZERO,
        default_mmr=Decimal("0.005"),
        default_leverage=2,
    )
    backend = _make_backend(src, config=cfg)

    # Flat margin_info
    mi_flat = await backend.fetch_margin_info("BTC/USDT:USDT")
    assert mi_flat.equity == Decimal("10000")
    assert mi_flat.margin_ratio == Decimal("999999")
    assert mi_flat.degraded is False

    # Open 0.4 BTC long @ 50000 -> notional 20000, leverage 2 -> used 10000, mm 100
    await backend.prepare_margin("BTC/USDT:USDT", MarginMode.CROSS, 2)
    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.4"), price=None)
    )
    # Mark rises to 55000 -> upnl = +2000, equity = 12000, notional = 22000, used = 11000, free = 1000, mm = 110
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "55000", mark="55000")
    await backend.fetch_ticker("BTC/USDT:USDT")

    bal = (await backend.fetch_balance("USDT"))["USDT"]
    assert bal.total == Decimal("12000")
    assert bal.used == Decimal("11000")
    assert bal.free == Decimal("1000")

    mi = await backend.fetch_margin_info("BTC/USDT:USDT")
    assert mi.equity == Decimal("12000")
    assert mi.margin_ratio == (Decimal("12000") / Decimal("110")) * Decimal("100")
    assert mi.liquidation_price is not None
    assert mi.liquidation_price < Decimal("55000")


@pytest.mark.asyncio
async def test_drawdown_and_strategy_breakdown_in_status_summary() -> None:
    src = FakeMarketDataSource()
    cfg = PaperConfig(initial_equity=Decimal("10000"), taker_slippage_bps=ZERO, taker_fee_rate=ZERO)
    backend = _make_backend(src, config=cfg)

    cid_open = make_strategy_client_id("acc", "RBOT", "entry", "intent1", seq=0)
    cid_close = make_strategy_client_id("acc", "RBOT", "take_profit", "intent1", seq=1)

    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2000")
    await backend.place_order(
        PlannedOrder(role="entry", symbol="ETH/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("5"), price=None, client_id=cid_open)
    )
    # Peak at 2200 -> equity = 11000
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2200")
    await backend.fetch_ticker("ETH/USDT:USDT")
    # Drop to 1980 -> equity = 9900 -> drawdown from 11000 is 1100/11000 = 10%
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "1980")
    await backend.fetch_ticker("ETH/USDT:USDT")
    await backend.close_position_market("ETH/USDT:USDT", Side.SELL, Decimal("5"), client_id=cid_close)

    summary = backend.status_summary()
    assert Decimal(summary["peak_equity"]) == Decimal("11000")
    assert Decimal(summary["max_drawdown_pct"]) == Decimal("10")
    assert "RBOT" in summary["strategy_breakdown"]
    assert summary["strategy_breakdown"]["RBOT"]["trades"] == 2
    assert Decimal(summary["strategy_breakdown"]["RBOT"]["realized_pnl"]) == Decimal("-100")


# --------------------------------------------------------------------------- #
# 9. 8h Funding Rate Settlement (Sign, Timing, Idempotency, Throttling)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_funding_positive_rate_long_pays_short_receives() -> None:
    base_ts = 1_700_000_000_000
    clock = MutableClock(start_ms=base_ts)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", ts_ms=base_ts)
    cfg = PaperConfig(initial_equity=Decimal("10000"), taker_slippage_bps=ZERO, taker_fee_rate=ZERO, enable_funding=True)
    backend = _make_backend(src, hedge_mode=True, config=cfg, clock=clock)

    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.2"), price=None, position_side="LONG")
    )
    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.SELL, order_type="market", qty=Decimal("0.1"), price=None, position_side="SHORT")
    )

    f_ts = base_ts + 3_600_000
    src.funding_history["BTC/USDT:USDT"] = [
        FundingRate(
            symbol="BTC/USDT:USDT",
            funding_rate=Decimal("0.0001"),
            funding_timestamp=f_ts,
            mark_price=Decimal("50000"),
        )
    ]
    clock.advance(4_000_000)
    settled = await backend.settle_funding_if_due("BTC/USDT:USDT")
    assert len(settled) == 2

    by_leg = {row["leg"]: Decimal(row["payment_quote"]) for row in settled}
    # LONG notional 10000 * 0.0001 = -1.0; SHORT notional 5000 * 0.0001 = +0.5
    assert by_leg["LONG"] == Decimal("-1.00000")
    assert by_leg["SHORT"] == Decimal("0.50000")
    bal = (await backend.fetch_balance("USDT"))["USDT"]
    assert bal.total == Decimal("9999.5")


@pytest.mark.asyncio
async def test_funding_ignores_pre_open_and_future_timestamps() -> None:
    base_ts = 1_700_000_000_000
    clock = MutableClock(start_ms=base_ts)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", ts_ms=base_ts)
    backend = _make_backend(src, config=PaperConfig(taker_slippage_bps=ZERO, taker_fee_rate=ZERO), clock=clock)

    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.1"), price=None)
    )
    src.funding_history["BTC/USDT:USDT"] = [
        {"timestamp": base_ts - 1000, "fundingRate": "0.001", "markPrice": "50000"},  # before open
        {"timestamp": base_ts + 5000, "fundingRate": "0.001", "markPrice": "50000"},  # future
    ]
    settled = await backend.settle_funding_if_due("BTC/USDT:USDT", now_ms=base_ts + 1000)
    assert settled == []
    assert (await backend.fetch_balance("USDT"))["USDT"].total == Decimal("10000")


@pytest.mark.asyncio
async def test_funding_idempotent_across_restart_and_throttled(tmp_path: Path) -> None:
    state_file = tmp_path / "paper_funding.json"
    base_ts = 1_700_000_000_000
    clock = MutableClock(start_ms=base_ts)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", ts_ms=base_ts)
    cfg = PaperConfig(
        initial_equity=Decimal("10000"),
        taker_slippage_bps=ZERO,
        taker_fee_rate=ZERO,
        state_path=str(state_file),
    )
    backend = _make_backend(src, config=cfg, clock=clock)
    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.2"), price=None)
    )

    f_ts = base_ts + 1000
    src.funding_history["BTC/USDT:USDT"] = [
        FundingRate(symbol="BTC/USDT:USDT", funding_rate=Decimal("0.0001"), funding_timestamp=f_ts, mark_price=Decimal("50000"))
    ]
    clock.advance(2000)
    s1 = await backend.settle_funding_if_due("BTC/USDT:USDT")
    assert len(s1) == 1
    assert src.funding_history_calls == 1

    # Within 60s cooldown in same 8h window -> throttled, no extra API call
    clock.advance(10_000)
    s2 = await backend.settle_funding_if_due("BTC/USDT:USDT")
    assert s2 == []
    assert src.funding_history_calls == 1

    # Advance past 8h boundary -> queries API again, but same f_ts is NOT double-settled
    clock.advance(8 * 3600 * 1000)
    s3 = await backend.settle_funding_if_due("BTC/USDT:USDT")
    assert s3 == []
    assert src.funding_history_calls == 2

    # Restart from persisted state file -> still idempotent!
    backend2 = _make_backend(src, config=cfg, clock=clock)
    s4 = await backend2.settle_funding_if_due("BTC/USDT:USDT")
    assert s4 == []
    assert (await backend2.fetch_balance("USDT"))["USDT"].total == Decimal("9999")
    payments = await backend2.fetch_funding_payments("BTC/USDT:USDT", since_ms=base_ts)
    assert len(payments) == 1


# --------------------------------------------------------------------------- #
# 10. Atomic Persistence, Audit JSONL, Reset & Module Helpers
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_atomic_persistence_restart_recovery_and_audit_jsonl(tmp_path: Path) -> None:
    state_file = tmp_path / "state" / "paper_acc.json"
    audit_file = tmp_path / "logs" / "paper_audit.jsonl"
    clock = MutableClock(start_ms=1_700_000_000_000)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", ts_ms=clock.now_ms)
    cfg = PaperConfig(
        initial_equity=Decimal("10000"),
        taker_slippage_bps=ZERO,
        taker_fee_rate=Decimal("0.0005"),
        state_path=str(state_file),
        audit_path=str(audit_file),
    )

    b1 = _make_backend(src, hedge_mode=True, config=cfg, clock=clock, account_id="joint_v45")
    await b1.prepare_margin("BTC/USDT:USDT", MarginMode.CROSS, 3)
    entry = await b1.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="market",
            qty=Decimal("0.2"),
            price=None,
            client_id="c_entry_1",
            position_side="LONG",
        )
    )
    sl = await b1.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="BTC/USDT:USDT",
            side=Side.SELL,
            order_type="stop_limit",
            qty=Decimal("0.2"),
            price=Decimal("48900"),
            stop_price=Decimal("49000"),
            reduce_only=True,
            client_id="c_sl_1",
            position_side="LONG",
        )
    )
    await b1.close()

    assert state_file.is_file()
    assert audit_file.is_file()
    audit_lines = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    event_types = [ev["event_type"] for ev in audit_lines]
    assert "paper_prepare_margin" in event_types
    assert "paper_order_filled" in event_types
    assert "paper_order_placed" in event_types

    # Reload into a brand new PaperBackend instance
    b2 = _make_backend(src, hedge_mode=True, config=cfg, clock=clock, account_id="joint_v45")
    positions = await b2.fetch_positions("BTC/USDT:USDT")
    assert len(positions) == 1
    assert positions[0].contracts == Decimal("0.2")
    assert positions[0].leverage == Decimal("3")
    open_orders = await b2.fetch_open_orders("BTC/USDT:USDT")
    assert len(open_orders) == 1
    assert open_orders[0].id == sl.id
    assert (await b2.fetch_order_by_client_id("c_entry_1", "BTC/USDT:USDT")).id == entry.id  # type: ignore[union-attr]
    assert len(await b2.fetch_my_trades("BTC/USDT:USDT")) == 1
    # Wallet = 10000 - (50000 * 0.2 * 0.0005 = 5) = 9995
    assert (await b2.fetch_balance("USDT"))["USDT"].total == Decimal("9995")


@pytest.mark.asyncio
async def test_reset_state_creates_backup_and_clears_ledger(tmp_path: Path) -> None:
    state_file = tmp_path / "paper_reset.json"
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000")
    cfg = PaperConfig(initial_equity=Decimal("10000"), state_path=str(state_file))
    backend = _make_backend(src, config=cfg)

    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.1"), price=None)
    )
    bak = backend.reset_state(Decimal("25000"), backup=True)
    assert bak is not None
    assert Path(bak).is_file()
    assert await backend.fetch_positions() == []
    assert await backend.fetch_open_orders("BTC/USDT:USDT") == []
    assert await backend.fetch_my_trades("BTC/USDT:USDT") == []
    assert (await backend.fetch_balance("USDT"))["USDT"].total == Decimal("25000")
    assert backend.config.initial_equity == Decimal("25000")


def test_module_level_load_summary_and_reset_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    empty_summary = load_paper_state_summary(missing)
    assert empty_summary["exists"] is False
    assert empty_summary["open_positions_count"] == 0

    state_file = tmp_path / "offline.json"
    bak1 = reset_paper_state_file(
        state_file,
        initial_equity=Decimal("15000"),
        account_id="acc_offline",
        hedge_mode=True,
        backup=True,
    )
    assert bak1 is None  # didn't exist yet
    summary = load_paper_state_summary(state_file)
    assert summary["exists"] is True
    assert summary["account_id"] == "acc_offline"
    assert summary["hedge_mode"] is True
    assert Decimal(summary["initial_equity"]) == Decimal("15000")
    assert Decimal(summary["equity"]) == Decimal("15000")

    bak2 = reset_paper_state_file(
        state_file,
        initial_equity=Decimal("20000"),
        account_id="acc_offline",
        hedge_mode=False,
        backup=True,
    )
    assert bak2 is not None
    assert Path(bak2).is_file()
    summary2 = load_paper_state_summary(state_file)
    assert Decimal(summary2["initial_equity"]) == Decimal("20000")
    assert summary2["hedge_mode"] is False


# --------------------------------------------------------------------------- #
# 11. Adversarial Review Regression Tests (MAJOR 1-2 & MINOR 1-3)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_intrabar_auto_fetch_only_with_open_orders_and_throttled() -> None:
    clock = MutableClock(start_ms=1_700_001_000_000)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49995", ask="50005", ts_ms=clock.now_ms)
    backend = _make_backend(src, clock=clock, config=PaperConfig(enable_intrabar_fill=True))

    # Flat (no open orders): fetch_ticker must NOT call fetch_ohlcv
    await backend.fetch_ticker("BTC/USDT:USDT")
    assert src.ohlcv_calls == 0

    # Place resting limit BUY at 49200
    placed = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.1"),
            price=Decimal("49200"),
            post_only=True,
        )
    )
    assert placed.status == OrderStatus.OPEN

    # First fetch_ticker with open order fetches 1m bars (no wick yet)
    src.ohlcv["BTC/USDT:USDT"] = [[clock.now_ms + 1000, 50000, 50050, 49500, 49900, 10]]
    await backend.fetch_ticker("BTC/USDT:USDT")
    assert src.ohlcv_calls == 1
    assert (await backend.fetch_order(placed.id or "", "BTC/USDT:USDT")).status == OrderStatus.OPEN

    # Rapid tick within 30s cooldown: throttled (no extra fetch_ohlcv call)
    clock.advance(10_000)
    src.ohlcv["BTC/USDT:USDT"] = [[clock.now_ms, 50000, 50050, 49100, 49900, 10]]
    await backend.fetch_ticker("BTC/USDT:USDT")
    assert src.ohlcv_calls == 1
    assert (await backend.fetch_order(placed.id or "", "BTC/USDT:USDT")).status == OrderStatus.OPEN

    # Advance past 30s cooldown: fetches 1m bar and fills on wick!
    clock.advance(25_000)
    await backend.fetch_ticker("BTC/USDT:USDT")
    assert src.ohlcv_calls == 2
    filled = await backend.fetch_order(placed.id or "", "BTC/USDT:USDT")
    assert filled.status == OrderStatus.CLOSED
    assert filled.avg_price == Decimal("49200")


@pytest.mark.asyncio
async def test_intrabar_auto_fetch_transient_error_does_not_break_fetch_ticker() -> None:
    clock = MutableClock(start_ms=1_700_001_000_000)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49995", ask="50005", ts_ms=clock.now_ms)
    backend = _make_backend(src, clock=clock, config=PaperConfig(enable_intrabar_fill=True))
    await backend.fetch_ticker("BTC/USDT:USDT")

    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="limit", qty=Decimal("0.1"), price=Decimal("49000"))
    )
    src.ohlcv_error = RuntimeError("transient 503")
    ticker = await backend.fetch_ticker("BTC/USDT:USDT")
    assert ticker.last == Decimal("50000")
    assert src.ohlcv_calls == 1


@pytest.mark.asyncio
async def test_intrabar_unsorted_bars_are_sorted_chronologically() -> None:
    clock = MutableClock(start_ms=1_700_002_000_000)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", ts_ms=clock.now_ms)
    backend = _make_backend(src, clock=clock, config=PaperConfig(taker_slippage_bps=ZERO, taker_fee_rate=ZERO))

    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.1"), price=None)
    )
    sl = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="BTC/USDT:USDT",
            side=Side.SELL,
            order_type="stop_limit",
            qty=Decimal("0.1"),
            price=Decimal("48900"),
            stop_price=Decimal("49000"),
            reduce_only=True,
        )
    )
    # Remove cached ticker so stop_limit relies on bar_last_close
    backend._last_tickers.pop("BTC/USDT:USDT", None)

    # Pass unsorted bars: newer bar (ts + 120s) has close 48500 (< 48900), older bar (ts + 60s) has close 49500 (>= 48900)
    # Because bars are sorted by timestamp, bar_last_close MUST be 48500 -> stays OPEN!
    unsorted_bars = [
        [clock.now_ms + 120_000, 49000, 49100, 48400, 48500, 10],
        [clock.now_ms + 60_000, 49800, 49900, 48950, 49500, 10],
    ]
    await backend.step_symbol("BTC/USDT:USDT", ohlcv_1m=unsorted_bars)
    sl_after = await backend.fetch_order(sl.id or "", "BTC/USDT:USDT")
    assert sl_after.status == OrderStatus.OPEN
    assert sl_after.raw.get("triggered") is True


@pytest.mark.asyncio
async def test_load_state_preserves_zero_wallet_balance_without_resurrection(tmp_path: Path) -> None:
    state_file = tmp_path / "zero_wallet.json"
    src = FakeMarketDataSource()
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "2000")
    cfg = PaperConfig(
        initial_equity=Decimal("1000"),
        taker_slippage_bps=ZERO,
        taker_fee_rate=ZERO,
        state_path=str(state_file),
    )
    b1 = _make_backend(src, config=cfg)
    # Lose entire 1000 USDT: buy 1 ETH @ 2000, close @ 1000 -> wallet_balance == Decimal("0")
    await b1.place_order(
        PlannedOrder(role="entry", symbol="ETH/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("1"), price=None)
    )
    src.tickers["ETH/USDT:USDT"] = _make_ticker("ETH/USDT:USDT", "1000")
    await b1.fetch_ticker("ETH/USDT:USDT")
    await b1.close_position_market("ETH/USDT:USDT", Side.SELL, Decimal("1"))
    assert (await b1.fetch_balance("USDT"))["USDT"].total == ZERO

    # Reload from disk: wallet_balance MUST stay 0, NOT resurrect to 1000!
    b2 = _make_backend(src, config=cfg)
    bal2 = (await b2.fetch_balance("USDT"))["USDT"]
    assert bal2.total == ZERO
    assert bal2.free == ZERO

    # Also test peak_equity == Decimal("0") directly in JSON
    raw_state = json.loads(state_file.read_text(encoding="utf-8"))
    raw_state["wallet_balance"] = "0"
    raw_state["peak_equity"] = "0"
    state_file.write_text(json.dumps(raw_state), encoding="utf-8")
    b3 = _make_backend(src, config=cfg)
    summary3 = b3.status_summary()
    assert Decimal(summary3["wallet_balance"]) == ZERO
    assert Decimal(summary3["peak_equity"]) == ZERO


@pytest.mark.asyncio
async def test_limit_order_lazy_fetches_ticker_when_cache_empty() -> None:
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="49995", ask="50005")
    backend = _make_backend(src, config=PaperConfig(taker_fee_rate=Decimal("0.0005")))

    # Cold backend (no prior fetch_ticker): post_only crossing ask must still cancel (-5022)
    r_po = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.1"),
            price=Decimal("50010"),
            post_only=True,
        )
    )
    assert r_po.status == OrderStatus.CANCELED
    assert r_po.raw.get("code") == -5022

    # Fresh cold backend: non-post-only crossing ask must immediately fill at ask as taker
    backend2 = _make_backend(src, config=PaperConfig(taker_fee_rate=Decimal("0.0005")))
    r_cross = await backend2.place_order(
        PlannedOrder(
            role="entry",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.1"),
            price=Decimal("50020"),
            post_only=False,
        )
    )
    assert r_cross.status == OrderStatus.CLOSED
    assert r_cross.avg_price == Decimal("50005")


@pytest.mark.asyncio
async def test_stop_limit_intrabar_wick_caps_fill_price_at_stop_price() -> None:
    clock = MutableClock(start_ms=1_700_003_000_000)
    src = FakeMarketDataSource()
    src.tickers["BTC/USDT:USDT"] = _make_ticker("BTC/USDT:USDT", "50000", bid="50000", ask="50000", ts_ms=clock.now_ms)
    backend = _make_backend(src, hedge_mode=True, clock=clock, config=PaperConfig(taker_slippage_bps=ZERO, taker_fee_rate=ZERO))

    # Open both LONG and SHORT legs
    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.BUY, order_type="market", qty=Decimal("0.1"), price=None, position_side="LONG")
    )
    await backend.place_order(
        PlannedOrder(role="entry", symbol="BTC/USDT:USDT", side=Side.SELL, order_type="market", qty=Decimal("0.1"), price=None, position_side="SHORT")
    )

    sl_long = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="BTC/USDT:USDT",
            side=Side.SELL,
            order_type="stop_limit",
            qty=Decimal("0.1"),
            price=Decimal("48900"),
            stop_price=Decimal("49000"),
            reduce_only=True,
            position_side="LONG",
        )
    )
    sl_short = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="BTC/USDT:USDT",
            side=Side.BUY,
            order_type="stop_limit",
            qty=Decimal("0.1"),
            price=Decimal("51100"),
            stop_price=Decimal("51000"),
            reduce_only=True,
            position_side="SHORT",
        )
    )

    # Ticker is STILL at 50000 (not triggering either stop), while 1m wick swept both 48950 and 51050
    wick_bar = [clock.now_ms + 60_000, 50000, 51050, 48950, 50000, 100]
    await backend.step_symbol("BTC/USDT:USDT", ohlcv_1m=[wick_bar])

    # SELL stop_limit capped at min(50000, 49000) == 49000 (NOT 50000!)
    # BUY stop_limit capped at max(50000, 51000) == 51000 (NOT 50000!)
    res_long = await backend.fetch_order(sl_long.id or "", "BTC/USDT:USDT")
    res_short = await backend.fetch_order(sl_short.id or "", "BTC/USDT:USDT")
    assert res_long.status == OrderStatus.CLOSED
    assert res_long.avg_price == Decimal("49000")
    assert res_short.status == OrderStatus.CLOSED
    assert res_short.avg_price == Decimal("51000")


def test_reset_paper_state_file_custom_exchange_and_quote_currency(tmp_path: Path) -> None:
    state_file = tmp_path / "okx_usdc.json"
    reset_paper_state_file(
        state_file,
        initial_equity=Decimal("12500"),
        account_id="okx_paper_1",
        hedge_mode=True,
        exchange="OKX",
        quote_currency="usdc",
        backup=False,
    )
    summary = load_paper_state_summary(state_file)
    assert summary["exists"] is True
    assert summary["exchange"] == "okx"
    assert summary["quote_currency"] == "USDC"
    assert Decimal(summary["initial_equity"]) == Decimal("12500")


# --------------------------------------------------------------------------- #
# Regression tests for persistence on fill, cold-boot init, and op_lock
# --------------------------------------------------------------------------- #


def test_init_creates_initial_state_file_on_cold_boot(tmp_path: Path) -> None:
    state_file = tmp_path / "cold_boot_paper_state.json"
    assert not state_file.exists()

    src = FakeMarketDataSource()
    cfg = PaperConfig(initial_equity=Decimal("10000"), state_path=str(state_file))
    _ = _make_backend(src, account_id="cold_boot_acc", hedge_mode=True, config=cfg)

    assert state_file.is_file()
    raw = json.loads(state_file.read_text(encoding="utf-8"))
    assert raw["account_id"] == "cold_boot_acc"
    assert raw["hedge_mode"] is True
    assert Decimal(raw["wallet_balance"]) == Decimal("10000")
    assert raw["positions"] == []


@pytest.mark.asyncio
async def test_execute_fill_persists_state_even_if_next_order_in_step_symbol_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "eth_fill_persist.json"
    audit_file = tmp_path / "eth_fill_audit.jsonl"
    clock = MutableClock(start_ms=1_700_010_000_000)
    src = FakeMarketDataSource()
    src.tickers["ETH/USDT:USDT"] = _make_ticker(
        "ETH/USDT:USDT", "2600", bid="2599", ask="2601", ts_ms=clock.now_ms
    )
    cfg = PaperConfig(
        initial_equity=Decimal("10000"),
        maker_fee_rate=ZERO,
        taker_fee_rate=ZERO,
        enable_intrabar_fill=False,
        state_path=str(state_file),
        audit_path=str(audit_file),
    )
    backend = _make_backend(src, account_id="eth_acc", hedge_mode=True, config=cfg, clock=clock)

    o1 = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="ETH/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.193"),
            price=Decimal("2500"),
            position_side="LONG",
        )
    )
    o2 = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="ETH/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.776"),
            price=Decimal("2500"),
            position_side="LONG",
        )
    )
    assert o1.status == OrderStatus.OPEN
    assert o2.status == OrderStatus.OPEN

    orig_exec_fill = backend._execute_fill
    call_count = 0

    def _flaky_exec_fill(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("boom_on_order_2")
        return orig_exec_fill(*args, **kwargs)

    monkeypatch.setattr(backend, "_execute_fill", _flaky_exec_fill)

    clock.advance(5_000)
    trigger_ticker = _make_ticker(
        "ETH/USDT:USDT", "2490", bid="2489", ask="2490", ts_ms=clock.now_ms
    )
    with pytest.raises(RuntimeError, match="boom_on_order_2"):
        await backend.step_symbol("ETH/USDT:USDT", trigger_ticker)

    # Audit emitted 1 fill -> disk state MUST already have that position & trade persisted!
    audit_lines = [
        json.loads(line)
        for line in audit_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    fill_events = [row for row in audit_lines if row.get("event_type") == "paper_order_filled"]
    assert len(fill_events) == 1

    reloaded = _make_backend(src, account_id="eth_acc", hedge_mode=True, config=cfg, clock=clock)
    pos_list = await reloaded.fetch_positions("ETH/USDT:USDT")
    assert len(pos_list) == 1
    assert pos_list[0].side == "long"
    assert pos_list[0].contracts == Decimal("0.193")
    trades = await reloaded.fetch_my_trades("ETH/USDT:USDT")
    assert len(trades) == 1


@pytest.mark.asyncio
async def test_concurrent_fetch_ticker_place_order_cancel_order_no_deadlock_or_corruption(
    tmp_path: Path,
) -> None:
    import asyncio as _asyncio

    class _SlowAsyncMarketData(FakeMarketDataSource):
        async def fetch_ticker(self, symbol: str) -> Ticker:
            await _asyncio.sleep(0.005)
            return self.tickers[symbol]

        async def fetch_ohlcv(
            self, symbol: str, *, timeframe: str = "4h", limit: int = 60
        ) -> List[List[Any]]:
            await _asyncio.sleep(0.005)
            return list(self.ohlcv.get((symbol, timeframe), []))

    clock = MutableClock(start_ms=1_700_020_000_000)
    src = _SlowAsyncMarketData()
    src.tickers["ETH/USDT:USDT"] = _make_ticker(
        "ETH/USDT:USDT", "2500", bid="2499", ask="2501", ts_ms=clock.now_ms
    )
    cfg = PaperConfig(
        initial_equity=Decimal("20000"),
        taker_slippage_bps=ZERO,
        taker_fee_rate=ZERO,
        maker_fee_rate=ZERO,
        state_path=str(tmp_path / "concurrent_state.json"),
    )
    backend = _make_backend(src, account_id="conc_acc", hedge_mode=True, config=cfg, clock=clock)

    # Pre-place a resting limit order far from market to cancel concurrently
    resting = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="ETH/USDT:USDT",
            side=Side.BUY,
            order_type="limit",
            qty=Decimal("0.500"),
            price=Decimal("2000"),
            position_side="LONG",
        )
    )

    async def _market_buy(idx: int) -> OrderResult:
        return await backend.place_order(
            PlannedOrder(
                role="entry",
                symbol="ETH/USDT:USDT",
                side=Side.BUY,
                order_type="market",
                qty=Decimal("0.100"),
                price=None,
                position_side="LONG",
                client_id=f"conc_buy_{idx}",
            )
        )

    results = await _asyncio.wait_for(
        _asyncio.gather(
            backend.fetch_ticker("ETH/USDT:USDT"),
            _market_buy(1),
            backend.cancel_order(resting.id, "ETH/USDT:USDT"),
            _market_buy(2),
            backend.fetch_open_orders("ETH/USDT:USDT"),
            backend.fetch_ticker("ETH/USDT:USDT"),
            _market_buy(3),
        ),
        timeout=5.0,
    )
    cancel_res = results[2]
    assert cancel_res.status == OrderStatus.CANCELED

    positions = await backend.fetch_positions("ETH/USDT:USDT")
    assert len(positions) == 1
    assert positions[0].side == "long"
    assert positions[0].contracts == Decimal("0.300")
    trades = await backend.fetch_my_trades("ETH/USDT:USDT")
    assert len(trades) == 3


@pytest.mark.asyncio
async def test_stop_limit_trigger_without_immediate_fill_persists_triggered_flag(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "sl_gap_trigger.json"
    clock = MutableClock(start_ms=1_700_030_000_000)
    src = FakeMarketDataSource()
    src.tickers["ETH/USDT:USDT"] = _make_ticker(
        "ETH/USDT:USDT", "2500", bid="2499", ask="2501", ts_ms=clock.now_ms
    )
    cfg = PaperConfig(
        initial_equity=Decimal("10000"),
        taker_slippage_bps=ZERO,
        taker_fee_rate=ZERO,
        enable_intrabar_fill=False,
        state_path=str(state_file),
    )
    backend = _make_backend(src, account_id="gap_acc", hedge_mode=True, config=cfg, clock=clock)

    await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="ETH/USDT:USDT",
            side=Side.BUY,
            order_type="market",
            qty=Decimal("0.5"),
            price=None,
            position_side="LONG",
        )
    )
    sl_ord = await backend.place_order(
        PlannedOrder(
            role="stop_loss",
            symbol="ETH/USDT:USDT",
            side=Side.SELL,
            order_type="stop_limit",
            qty=Decimal("0.5"),
            price=Decimal("2445"),
            stop_price=Decimal("2450"),
            reduce_only=True,
            position_side="LONG",
        )
    )
    assert sl_ord.status == OrderStatus.OPEN

    # Gap down below both stop_price (2450) and limit price (2445) -> triggers but stays OPEN
    clock.advance(5_000)
    gap_ticker = _make_ticker(
        "ETH/USDT:USDT", "2400", bid="2399", ask="2401", mark="2400", ts_ms=clock.now_ms
    )
    changed = await backend.step_symbol("ETH/USDT:USDT", gap_ticker)
    assert changed == []

    # Verify state.json on disk persisted triggered=True!
    raw = json.loads(state_file.read_text(encoding="utf-8"))
    sl_rows = [o for o in raw["orders"] if o["order_id"] == sl_ord.id]
    assert len(sl_rows) == 1
    assert sl_rows[0]["status"] == "open"
    assert sl_rows[0]["triggered"] is True


@pytest.mark.asyncio
async def test_execute_fill_persists_state_before_audit_and_avoids_double_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "order_seq.json"
    audit_file = tmp_path / "order_seq_audit.jsonl"
    clock = MutableClock(start_ms=1_700_040_000_000)
    src = FakeMarketDataSource()
    src.tickers["ETH/USDT:USDT"] = _make_ticker(
        "ETH/USDT:USDT", "2500", bid="2499", ask="2501", ts_ms=clock.now_ms
    )
    cfg = PaperConfig(
        initial_equity=Decimal("10000"),
        taker_slippage_bps=ZERO,
        taker_fee_rate=ZERO,
        enable_intrabar_fill=False,
        state_path=str(state_file),
        audit_path=str(audit_file),
    )
    backend = _make_backend(src, account_id="seq_acc", hedge_mode=True, config=cfg, clock=clock)

    events_order: List[str] = []
    orig_save = backend.save_state
    orig_audit = backend._audit

    def _spy_save() -> None:
        events_order.append("save_state")
        orig_save()

    def _spy_audit(event_type: str, payload: Mapping[str, Any]) -> None:
        events_order.append(f"audit:{event_type}")
        orig_audit(event_type, payload)

    monkeypatch.setattr(backend, "save_state", _spy_save)
    monkeypatch.setattr(backend, "_audit", _spy_audit)

    res = await backend.place_order(
        PlannedOrder(
            role="entry",
            symbol="ETH/USDT:USDT",
            side=Side.BUY,
            order_type="market",
            qty=Decimal("0.2"),
            price=None,
            position_side="LONG",
        )
    )
    assert res.status == OrderStatus.CLOSED
    assert events_order == ["save_state", "audit:paper_order_filled"]
