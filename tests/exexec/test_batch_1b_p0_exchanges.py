# -*- coding: utf-8 -*-
"""Batch 1B (P0-05 / P0-06 / P0-07 exexec) 生产加固回归单测。"""

from __future__ import annotations

import asyncio
from decimal import Decimal
import logging
from typing import Any, Dict, List, Optional

import pytest

from exexec.config import ExchangeConfig
from exexec.exchanges import (
    BinanceAdapter,
    GridDuplicateOrderError,
    GridExchangeError,
    GridNetworkTimeoutError,
    GridOrderNotFoundError,
    GridOrderRejected,
    GridRateLimitError,
    OkxAdapter,
    Secrets,
    translate_error,
    validate_client_id,
)
from exexec.exchanges.common import ensure_okx_response_ok
from exexec.models import MarginMode, OrderRequest, OrderStatus, Side

pytestmark = pytest.mark.offline

D = Decimal
FAKE_SECRETS = Secrets(
    "test-api-key-12345678",
    "test-api-secret-12345678",
    "test-passphrase-1234",
)

BINANCE_PERP_MARKET: Dict[str, Any] = {
    "id": "BTCUSDT",
    "symbol": "BTC/USDT:USDT",
    "base": "BTC",
    "quote": "USDT",
    "settle": "USDT",
    "type": "swap",
    "swap": True,
    "contract": True,
    "linear": True,
    "inverse": False,
    "contractSize": 1,
    "precision": {"amount": 0.001, "price": 0.1},
    "limits": {"amount": {"min": 0.01}, "cost": {"min": 10}},
}

BINANCE_SPOT_MARKET: Dict[str, Any] = {
    "id": "BTCUSDT",
    "symbol": "BTC/USDT",
    "base": "BTC",
    "quote": "USDT",
    "type": "spot",
    "spot": True,
    "contract": False,
    "precision": {"amount": 0.0001, "price": 0.1},
    "limits": {"amount": {"min": 0.01}, "cost": {"min": 10}},
}

OKX_PERP_MARKET: Dict[str, Any] = {
    "id": "BTC-USDT-SWAP",
    "symbol": "BTC/USDT:USDT",
    "base": "BTC",
    "quote": "USDT",
    "settle": "USDT",
    "type": "swap",
    "swap": True,
    "contract": True,
    "linear": True,
    "inverse": False,
    "contractSize": 0.01,
    "precision": {"amount": 0.1, "price": 0.1},
    "limits": {"amount": {"min": 1}, "cost": {"min": 10}},
}


class _FakeInvalidOrder(Exception):
    pass


_FakeInvalidOrder.__name__ = "InvalidOrder"


class _FakeOrderNotFound(Exception):
    pass


_FakeOrderNotFound.__name__ = "OrderNotFound"


class _FakeExchangeError(Exception):
    pass


_FakeExchangeError.__name__ = "ExchangeError"


def _run(coro):
    return asyncio.run(coro)


class _StubExchange:
    precisionMode = 4

    def __init__(self, markets: Dict[str, Dict[str, Any]]) -> None:
        self.markets = dict(markets)
        self.markets_by_id = {m["id"]: [m] for m in markets.values()}
        self.timeframes = {"4h": "4h", "1h": "1h"}
        self.calls: List[Any] = []
        self.last_response_headers: Dict[str, str] = {}

        self.create_order_fn = None
        self.fetch_order_fn = None
        self.fetch_funding_rate_history_fn = None
        self.fapi_klines_fn = None
        self.fetch_ohlcv_fn = None
        self.okx_close_position_fn = None

    def market(self, symbol: str) -> Dict[str, Any]:
        return self.markets[symbol]

    def market_id(self, symbol: str) -> str:
        return self.markets[symbol]["id"]

    def set_sandbox_mode(self, enabled: bool) -> None:
        self.sandbox = enabled

    def enable_demo_trading(self, enabled: bool) -> None:
        self.sandbox = enabled

    async def load_markets(self) -> Dict[str, Any]:
        return self.markets

    async def close(self) -> None:
        return None

    async def create_order(self, symbol, order_type, side, amount, price=None, params=None):
        p = dict(params or {})
        self.calls.append(("create_order", symbol, order_type, side, amount, price, p))
        if self.create_order_fn is not None:
            return await self.create_order_fn(symbol, order_type, side, amount, price, p)
        return {
            "id": "ORD-100",
            "clientOrderId": p.get("clientOrderId") or p.get("clientAlgoId"),
            "symbol": symbol,
            "side": side,
            "status": "open",
            "price": price or "60000",
            "amount": amount or "0",
            "filled": "0",
            "remaining": amount or "0",
            "info": {"sCode": "0", "ordId": "ORD-100", "clientAlgoId": p.get("clientAlgoId")},
        }

    async def fetch_order(self, order_id, symbol=None, params=None):
        p = dict(params or {})
        self.calls.append(("fetch_order", order_id, symbol, p))
        if self.fetch_order_fn is not None:
            return await self.fetch_order_fn(order_id, symbol, p)
        raise _FakeOrderNotFound("order not found")

    async def fetch_funding_rate_history(self, symbol, limit=30):
        self.calls.append(("fetch_funding_rate_history", symbol, limit))
        if self.fetch_funding_rate_history_fn is not None:
            return await self.fetch_funding_rate_history_fn(symbol, limit)
        return []

    async def fapiPublicGetKlines(self, params=None):
        p = dict(params or {})
        self.calls.append(("fapiPublicGetKlines", p))
        if self.fapi_klines_fn is not None:
            return await self.fapi_klines_fn(p)
        return [
            [1700000000000, "60000", "61000", "59500", "60500", "123.4", 1700014399999, "7400000", 100, "65.2", "3912000", "0"]
        ]

    async def fetch_ohlcv(self, symbol, timeframe="4h", since=None, limit=200):
        self.calls.append(("fetch_ohlcv", symbol, timeframe, since, limit))
        if self.fetch_ohlcv_fn is not None:
            return await self.fetch_ohlcv_fn(symbol, timeframe, since, limit)
        return [[1700000000000, 60000.0, 61000.0, 59500.0, 60500.0, 123.4]]

    async def privatePostTradeClosePosition(self, params=None):
        p = dict(params or {})
        self.calls.append(("privatePostTradeClosePosition", p))
        if self.okx_close_position_fn is not None:
            return await self.okx_close_position_fn(p)
        return {"code": "0", "data": [{"instId": p.get("instId"), "posSide": p.get("posSide", "net")}]}


def _make_binance(
    monkeypatch,
    *,
    markets: Optional[Dict[str, Dict[str, Any]]] = None,
    symbol: str = "BTC/USDT:USDT",
    margin_mode: MarginMode = MarginMode.ISOLATED,
    hedge_mode: bool = False,
) -> tuple[BinanceAdapter, _StubExchange]:
    mkts = markets or {BINANCE_PERP_MARKET["symbol"]: BINANCE_PERP_MARKET}
    stub = _StubExchange(mkts)
    monkeypatch.setattr(BinanceAdapter, "_new_client", staticmethod(lambda _cfg: (stub, False)))
    cfg = ExchangeConfig(name="binance", sandbox=False)
    cfg.margin_mode = margin_mode
    cfg.symbol = symbol
    cfg.hedge_mode = hedge_mode
    adapter = BinanceAdapter(cfg, FAKE_SECRETS, sandbox=False)
    _run(adapter.load_markets())
    return adapter, stub


def _make_okx(
    monkeypatch,
    *,
    markets: Optional[Dict[str, Dict[str, Any]]] = None,
    symbol: str = "BTC/USDT:USDT",
    margin_mode: MarginMode = MarginMode.ISOLATED,
    hedge_mode: bool = False,
) -> tuple[OkxAdapter, _StubExchange]:
    mkts = markets or {OKX_PERP_MARKET["symbol"]: OKX_PERP_MARKET}
    stub = _StubExchange(mkts)
    monkeypatch.setattr(OkxAdapter, "_new_client", staticmethod(lambda _cfg: (stub, False)))
    cfg = ExchangeConfig(name="okx", sandbox=False)
    cfg.margin_mode = margin_mode
    cfg.symbol = symbol
    cfg.hedge_mode = hedge_mode
    adapter = OkxAdapter(cfg, FAKE_SECRETS, sandbox=False)
    _run(adapter.load_markets())
    return adapter, stub


# =========================================================================== #
# P0-05: 强制 client_id、长度/字符集校验、模糊超时与重复单号错误码、Algo 对齐
# =========================================================================== #


@pytest.mark.parametrize("bad_cid", [None, "", "   "])
def test_p0_05_binance_rejects_missing_client_id_on_all_write_ops(monkeypatch, bad_cid):
    bn, stub = _make_binance(monkeypatch)
    sym = "BTC/USDT:USDT"

    with pytest.raises(GridOrderRejected) as e1:
        _run(bn.create_order(OrderRequest(symbol=sym, side=Side.BUY, qty=D("0.1"), price=D("60000"), client_id=bad_cid)))
    assert "client_id_required" in str(e1.value)
    assert e1.value.payload.get("reason") == "client_id_required"

    with pytest.raises(GridOrderRejected) as e2:
        _run(bn.create_market_order(sym, Side.SELL, D("0.1"), client_id=bad_cid))
    assert "client_id_required" in str(e2.value)

    with pytest.raises(GridOrderRejected) as e3:
        _run(bn.create_stop_market_order(sym, Side.SELL, D("0.1"), D("58000"), client_id=bad_cid))
    assert "client_id_required" in str(e3.value)

    with pytest.raises(GridOrderRejected) as e4:
        _run(bn.create_stop_limit_order(sym, Side.SELL, D("0.1"), D("57900"), D("58000"), client_id=bad_cid))
    assert "client_id_required" in str(e4.value)

    assert stub.calls == []


@pytest.mark.parametrize("bad_cid", [None, "", "   "])
def test_p0_05_okx_rejects_missing_client_id_on_all_write_ops(monkeypatch, bad_cid):
    okx, stub = _make_okx(monkeypatch)
    sym = "BTC/USDT:USDT"

    with pytest.raises(GridOrderRejected) as e1:
        _run(okx.create_order(OrderRequest(symbol=sym, side=Side.BUY, qty=D("1"), price=D("60000"), client_id=bad_cid)))
    assert "client_id_required" in str(e1.value)

    with pytest.raises(GridOrderRejected) as e2:
        _run(okx.create_market_order(sym, Side.SELL, D("1"), client_id=bad_cid))
    assert "client_id_required" in str(e2.value)

    with pytest.raises(GridOrderRejected) as e3:
        _run(okx.create_stop_market_order(sym, Side.SELL, D("1"), D("58000"), client_id=bad_cid))
    assert "client_id_required" in str(e3.value)

    with pytest.raises(GridOrderRejected) as e4:
        _run(okx.create_stop_limit_order(sym, Side.SELL, D("1"), D("57900"), D("58000"), client_id=bad_cid))
    assert "client_id_required" in str(e4.value)

    assert stub.calls == []


def test_p0_05_client_id_length_and_charset_validation():
    # Binance: <=36, 字母数字及 ._:/-
    assert validate_client_id("a" * 36, exchange="binance", operation="create_order") == "a" * 36
    assert validate_client_id("bn_sl-01:v2/ok.1", exchange="binance", operation="create_order") == "bn_sl-01:v2/ok.1"
    with pytest.raises(GridOrderRejected):
        validate_client_id("a" * 37, exchange="binance", operation="create_order")
    with pytest.raises(GridOrderRejected):
        validate_client_id("bad cid$", exchange="binance", operation="create_order")

    # OKX: <=32, 字母数字及 _-
    assert validate_client_id("b" * 32, exchange="okx", operation="create_order") == "b" * 32
    assert validate_client_id("okx_sl-01", exchange="okx", operation="create_order") == "okx_sl-01"
    with pytest.raises(GridOrderRejected):
        validate_client_id("b" * 33, exchange="okx", operation="create_order")
    with pytest.raises(GridOrderRejected):
        validate_client_id("okx.invalid:char", exchange="okx", operation="create_order")


@pytest.mark.parametrize(
    ("exchange", "msg"),
    [
        ("binance", 'binance {"code":-1001,"msg":"Internal error; unable to process your request."}'),
        ("binance", 'binance {"code":-1007,"msg":"Timeout waiting for response from backend server."}'),
        ("binance", "HTTP 502 Bad Gateway"),
        ("binance", "HTTP 503 Service Unavailable"),
        ("binance", "504 Gateway Timeout"),
        ("okx", 'okx {"code":"50001","msg":"Service temporarily unavailable"}'),
        ("okx", 'okx {"code":"50004","msg":"Endpoint request timeout"}'),
        ("okx", 'okx {"code":"50013","msg":"System is busy, please try again later"}'),
    ],
)
def test_p0_05_translate_error_ambiguous_timeout_codes_set_outcome_unknown(exchange, msg):
    translated = translate_error(_FakeExchangeError(msg), exchange, "create_order")
    assert isinstance(translated, GridNetworkTimeoutError)
    assert translated.payload.get("outcome_unknown") is True


@pytest.mark.parametrize(
    ("exchange", "exc"),
    [
        ("okx", _FakeInvalidOrder('okx {"code":"1","data":[{"sCode":"51016","sMsg":"Client order ID already exists"}]}')),
        ("binance", _FakeInvalidOrder('binance {"code":-2010,"msg":"Duplicate order sent."}')),
        ("binance", _FakeInvalidOrder('binance {"code":-4116,"msg":"ClientOrderId is duplicated."}')),
    ],
)
def test_p0_05_translate_error_duplicate_order_codes(exchange, exc):
    translated = translate_error(exc, exchange, "create_order")
    assert isinstance(translated, GridDuplicateOrderError)
    assert isinstance(translated, GridExchangeError)
    assert translated.payload.get("reason") == "duplicate_order"


def test_p0_05_translate_error_okx_50011_and_51603():
    rate_err = translate_error(_FakeExchangeError('okx {"code":"50011","msg":"Rate limit reached"}'), "okx", "create_order")
    assert isinstance(rate_err, GridRateLimitError)

    nf_err = translate_error(_FakeExchangeError('okx {"code":"51603","msg":"Order does not exist"}'), "okx", "fetch_order")
    assert isinstance(nf_err, GridOrderNotFoundError)


def test_p0_05_ensure_okx_response_ok_maps_explicit_error_codes():
    for code in ("50001", "50004", "50013"):
        with pytest.raises(GridNetworkTimeoutError) as ei:
            ensure_okx_response_ok({"code": code, "msg": "timeout"}, operation="create_order", symbol="BTC/USDT:USDT")
        assert ei.value.payload.get("outcome_unknown") is True

    with pytest.raises(GridDuplicateOrderError):
        ensure_okx_response_ok(
            {"code": "1", "data": [{"sCode": "51016", "sMsg": "Client order ID already exists"}]},
            operation="create_order",
            symbol="BTC/USDT:USDT",
        )
    # code="0" 但 data[0].sCode="51016" 也必须识别为 GridDuplicateOrderError
    with pytest.raises(GridDuplicateOrderError):
        ensure_okx_response_ok(
            {"code": "0", "data": [{"sCode": "51016", "sMsg": "Client order ID already exists"}]},
            operation="create_order",
            symbol="BTC/USDT:USDT",
        )

    with pytest.raises(GridRateLimitError):
        ensure_okx_response_ok({"code": "50011", "msg": "Requests too frequent"}, operation="fetch_order")

    with pytest.raises(GridOrderNotFoundError):
        ensure_okx_response_ok(
            {"code": "1", "data": [{"sCode": "51603", "sMsg": "Order does not exist"}]},
            operation="fetch_order",
        )


def test_p0_05_binance_conditional_order_client_algo_id_alignment(monkeypatch):
    bn, stub = _make_binance(monkeypatch)
    sym = "BTC/USDT:USDT"
    cid = "bn_sl_algo_001"

    # 1. 下 Stop-Market 条件单：同时透传 clientOrderId / newClientOrderId / clientAlgoId
    _run(bn.create_stop_market_order(sym, Side.SELL, D("0.1"), D("58000"), client_id=cid))
    sm_params = [c for c in stub.calls if c[0] == "create_order"][-1][6]
    assert sm_params["clientOrderId"] == cid
    assert sm_params["newClientOrderId"] == cid
    assert sm_params["clientAlgoId"] == cid

    # 2. 下 Stop-Limit 条件单：同样对齐
    cid_sl = "bn_stoplim_002"
    _run(bn.create_stop_limit_order(sym, Side.SELL, D("0.1"), D("57900"), D("58000"), client_id=cid_sl))
    sl_params = [c for c in stub.calls if c[0] == "create_order"][-1][6]
    assert sl_params["clientOrderId"] == cid_sl
    assert sl_params["newClientOrderId"] == cid_sl
    assert sl_params["clientAlgoId"] == cid_sl

    # 3. 模拟模糊超时后按 client_id 幂等回查 Algo 条件单
    async def fake_fetch(order_id, symbol, params):
        if params.get("trigger") is True and params.get("clientAlgoId") == cid:
            return {
                "id": "ALGO-777",
                "symbol": symbol,
                "side": "sell",
                "status": "open",
                "amount": "0.1",
                "filled": "0",
                "remaining": "0.1",
                "info": {
                    "algoId": "ALGO-777",
                    "clientAlgoId": cid,
                    "algoStatus": "NEW",
                    "stopPrice": "58000",
                },
            }
        raise _FakeOrderNotFound("not found in regular orders")

    stub.fetch_order_fn = fake_fetch
    found = _run(bn.fetch_order_by_client_id(cid, sym))
    assert found is not None
    assert found.id == "ALGO-777"
    assert found.client_id == cid


# =========================================================================== #
# P0-06: OKX NameError 修复、Binance 止损 MARK_PRICE/close_position、粉尘 reduceOnly
# =========================================================================== #


def test_p0_06_okx_fetch_funding_rate_history_no_name_error(monkeypatch):
    okx, stub = _make_okx(monkeypatch)

    async def fake_history(symbol, limit):
        return [
            {"symbol": symbol, "fundingRate": "0.0001", "timestamp": 1700000000000, "info": {"fundingRate": "0.0001"}},
            {"symbol": symbol, "fundingRate": "-0.0002", "timestamp": 1700028800000, "info": {"fundingRate": "-0.0002"}},
        ]

    stub.fetch_funding_rate_history_fn = fake_history
    rows = _run(okx.fetch_funding_rate_history("BTC/USDT:USDT", limit=2))
    assert len(rows) == 2
    assert rows[0].funding_rate == D("0.0001")
    assert rows[1].funding_rate == D("-0.0002")


def test_p0_06_binance_stop_orders_default_mark_price_override_and_close_position(monkeypatch):
    bn, stub = _make_binance(monkeypatch, hedge_mode=False)
    sym = "BTC/USDT:USDT"

    # 默认 workingType=MARK_PRICE
    _run(bn.create_stop_market_order(sym, Side.SELL, D("0.1"), D("58000"), client_id="bn_wt_1"))
    p1 = [c for c in stub.calls if c[0] == "create_order"][-1][6]
    assert p1["workingType"] == "MARK_PRICE"
    assert p1.get("reduceOnly") is True
    assert "closePosition" not in p1

    # 显式覆写 CONTRACT_PRICE
    _run(
        bn.create_stop_limit_order(
            sym, Side.SELL, D("0.1"), D("57900"), D("58000"),
            client_id="bn_wt_2", working_type="CONTRACT_PRICE",
        )
    )
    p2 = [c for c in stub.calls if c[0] == "create_order"][-1][6]
    assert p2["workingType"] == "CONTRACT_PRICE"

    # 非法 working_type 被拒绝
    with pytest.raises(GridOrderRejected):
        _run(bn.create_stop_market_order(sym, Side.SELL, D("0.1"), D("58000"), client_id="bn_wt_bad", working_type="LAST_PRICE"))

    # close_position=True 与 reduceOnly 严格互斥，且不传 quantity
    _run(
        bn.create_stop_market_order(
            sym, Side.SELL, D("0"), D("58000"),
            reduce_only=True, close_position=True, client_id="bn_cp_1",
        )
    )
    cp_call = [c for c in stub.calls if c[0] == "create_order"][-1]
    assert cp_call[4] is None  # amount=None
    assert cp_call[6]["closePosition"] is True
    assert "reduceOnly" not in cp_call[6]
    assert cp_call[6]["workingType"] == "MARK_PRICE"


def test_p0_06_dust_reduce_only_bypass_and_zero_qty_still_rejected(monkeypatch):
    # Binance: min_amount=0.01, min_notional=10; qty=0.001 (notional=60 or 0.1 < 10)
    bn, bn_stub = _make_binance(monkeypatch)
    sym = "BTC/USDT:USDT"

    # 非 reduce_only 被拦截
    with pytest.raises(GridOrderRejected):
        _run(bn.create_order(OrderRequest(symbol=sym, side=Side.BUY, qty=D("0.001"), price=D("100"), reduce_only=False, client_id="bn_dust_no1")))
    with pytest.raises(GridOrderRejected):
        _run(bn.create_market_order(sym, Side.BUY, D("0.001"), reduce_only=False, client_id="bn_dust_no2"))

    # reduce_only=True 放行粉尘平仓（4 个入口）
    _run(bn.create_order(OrderRequest(symbol=sym, side=Side.SELL, qty=D("0.001"), price=D("100"), reduce_only=True, client_id="bn_dust_ok1")))
    _run(bn.create_market_order(sym, Side.SELL, D("0.001"), reduce_only=True, client_id="bn_dust_ok2"))
    _run(bn.create_stop_market_order(sym, Side.SELL, D("0.001"), D("100"), reduce_only=True, client_id="bn_dust_ok3"))
    _run(bn.create_stop_limit_order(sym, Side.SELL, D("0.001"), D("99"), D("100"), reduce_only=True, client_id="bn_dust_ok4"))
    assert len([c for c in bn_stub.calls if c[0] == "create_order"]) == 4

    # qty <= 0 仍必须拦截
    with pytest.raises(GridOrderRejected):
        _run(bn.create_market_order(sym, Side.SELL, D("0"), reduce_only=True, client_id="bn_zero_1"))
    with pytest.raises(GridOrderRejected):
        _run(bn.create_order(OrderRequest(symbol=sym, side=Side.SELL, qty=D("0"), price=D("100"), reduce_only=True, client_id="bn_zero_2")))

    # OKX: min_amount=1, step=0.1 -> qty=0.1 为粉尘
    okx, okx_stub = _make_okx(monkeypatch)
    with pytest.raises(GridOrderRejected):
        _run(okx.create_market_order(sym, Side.BUY, D("0.1"), reduce_only=False, client_id="okx_dust_no1"))
    _run(okx.create_order(OrderRequest(symbol=sym, side=Side.SELL, qty=D("0.1"), price=D("100"), reduce_only=True, client_id="okx_dust_ok1")))
    _run(okx.create_market_order(sym, Side.SELL, D("0.1"), reduce_only=True, client_id="okx_dust_ok2"))
    _run(okx.create_stop_market_order(sym, Side.SELL, D("0.1"), D("100"), reduce_only=True, client_id="okx_dust_ok3"))
    _run(okx.create_stop_limit_order(sym, Side.SELL, D("0.1"), D("99"), D("100"), reduce_only=True, client_id="okx_dust_ok4"))
    assert len([c for c in okx_stub.calls if c[0] == "create_order"]) == 4

    # OKX qty <= 0 仍拦截
    with pytest.raises(GridOrderRejected):
        _run(okx.create_market_order(sym, Side.SELL, D("0"), reduce_only=True, client_id="okx_zero_1"))

    # OKX 交易所拒绝粉尘市价平仓时走 /api/v5/trade/close-position 兜底
    async def reject_dust(*_args, **_kwargs):
        raise _FakeInvalidOrder("okx 51006 Order amount is less than minimum")

    okx_stub.create_order_fn = reject_dust
    res = _run(okx.create_market_order(sym, Side.SELL, D("0.1"), reduce_only=True, client_id="okx_dust_fb"))
    assert res.status is OrderStatus.CLOSED
    assert res.raw.get("close_position_fallback") is True
    cp_calls = [c for c in okx_stub.calls if c[0] == "privatePostTradeClosePosition"]
    assert len(cp_calls) == 1
    assert cp_calls[0][1]["instId"] == "BTC-USDT-SWAP"


# =========================================================================== #
# P0-07 (exexec 侧): forbid_spot_ohlcv_fallback 合约校验与禁止静默丢 TBV
# =========================================================================== #


def test_p0_07_forbid_spot_fallback_rejects_spot_market(monkeypatch):
    bn, stub = _make_binance(
        monkeypatch,
        markets={BINANCE_SPOT_MARKET["symbol"]: BINANCE_SPOT_MARKET},
        symbol="BTC/USDT",
        margin_mode=MarginMode.SPOT,
    )

    with pytest.raises(GridExchangeError) as e1:
        _run(bn.fetch_ohlcv("BTC/USDT", "4h", 10, forbid_spot_fallback=True))
    assert "spot_ohlcv_fallback_forbidden" in str(e1.value)
    assert e1.value.payload.get("reason") == "spot_ohlcv_fallback_forbidden"

    with pytest.raises(GridExchangeError) as e2:
        _run(bn.fetch_ohlcv_extended("BTC/USDT", "4h", 10, forbid_spot_fallback=True))
    assert "spot_ohlcv_fallback_forbidden" in str(e2.value)
    assert stub.calls == []


def test_p0_07_fetch_ohlcv_extended_strict_raises_and_logs_on_fapi_failure(monkeypatch, caplog):
    bn, stub = _make_binance(monkeypatch)

    async def fail_fapi(_params):
        raise _FakeExchangeError("fapi klines temporary failure")

    stub.fapi_klines_fn = fail_fapi

    # 1. require_tbv=True 时禁止静默降级，必须打 ERROR 日志并抛 GridExchangeError
    with caplog.at_level(logging.WARNING):
        with pytest.raises(GridExchangeError):
            _run(bn.fetch_ohlcv_extended("BTC/USDT:USDT", "4h", 10, require_tbv=True))
    assert any(r.levelno >= logging.ERROR and "fapiPublicGetKlines" in r.message for r in caplog.records)
    assert not any(c[0] == "fetch_ohlcv" for c in stub.calls)

    # 2. forbid_spot_fallback=True 时同样禁止静默降级丢 TBV
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(GridExchangeError):
            _run(bn.fetch_ohlcv_extended("BTC/USDT:USDT", "4h", 10, forbid_spot_fallback=True))
    assert any(r.levelno >= logging.ERROR and "fapiPublicGetKlines" in r.message for r in caplog.records)
    assert not any(c[0] == "fetch_ohlcv" for c in stub.calls)

    # 3. 非 strict 模式下回退标准 fetch_ohlcv，但必须打 WARNING 日志（禁止静默 pass）
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        rows = _run(bn.fetch_ohlcv_extended("BTC/USDT:USDT", "4h", 10, forbid_spot_fallback=False, require_tbv=False))
    assert len(rows) == 1
    assert any(r.levelno == logging.WARNING and "fapiPublicGetKlines" in r.message for r in caplog.records)
    assert any(c[0] == "fetch_ohlcv" for c in stub.calls)


def test_p0_07_fetch_ohlcv_extended_contract_happy_path(monkeypatch):
    bn, _ = _make_binance(monkeypatch)
    rows = _run(bn.fetch_ohlcv_extended("BTC/USDT:USDT", "4h", 10, forbid_spot_fallback=True, require_tbv=True))
    assert len(rows) == 1
    assert len(rows[0]) == 7
    assert rows[0][6] == 65.2


def test_p0_06_binance_dust_market_close_rejected_falls_back_to_close_position(monkeypatch, caplog):
    """P0-06: Binance 合约 reduce_only=True 粉尘市价平仓因 -4164/MIN_NOTIONAL 或 LOT_SIZE 被拒时兜底 closePosition=True。"""
    bn, stub = _make_binance(monkeypatch, hedge_mode=False)
    sym = "BTC/USDT:USDT"
    attempts = {"n": 0}

    async def reject_first_then_accept(symbol, order_type, side, amount, price, params):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise _FakeInvalidOrder('binance {"code":-4164,"msg":"Order notional must be no smaller than 5 (MIN_NOTIONAL)"}')
        return {
            "id": "BN-CP-FALLBACK-1",
            "clientOrderId": params.get("clientOrderId"),
            "symbol": symbol,
            "side": side,
            "status": "closed",
            "amount": "0",
            "filled": "0",
            "remaining": "0",
            "info": {"orderId": "BN-CP-FALLBACK-1", "closePosition": "true"},
        }

    stub.create_order_fn = reject_first_then_accept
    with caplog.at_level(logging.WARNING):
        res = _run(bn.create_market_order(sym, Side.SELL, D("0.001"), reduce_only=True, client_id="bn_dust_cp1"))

    assert res.id == "BN-CP-FALLBACK-1"
    assert res.raw.get("close_position_fallback") is True
    assert res.raw.get("closePosition") is True
    create_calls = [c for c in stub.calls if c[0] == "create_order"]
    assert len(create_calls) == 2
    # 第二次兜底调用：amount=None（剥离 quantity），closePosition=True，且严禁同时携带 reduceOnly
    fb_call = create_calls[1]
    assert fb_call[4] is None
    assert fb_call[6].get("closePosition") is True
    assert "reduceOnly" not in fb_call[6]
    assert fb_call[6]["clientOrderId"] != "bn_dust_cp1"
    assert any(r.levelno == logging.WARNING and "closePosition=True" in r.message for r in caplog.records)
