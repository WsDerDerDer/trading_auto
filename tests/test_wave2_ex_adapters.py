# -*- coding: utf-8 -*-
"""Wave 2 EX Adapter 审计修复验证测试（AUD-EX-P0-02/04/06, AUD-EX-P1-01/04/05/06）。"""

from __future__ import annotations

import asyncio
import inspect
from decimal import Decimal
from typing import Any, Dict, List, Optional

import pytest

from exexec.config import ExchangeConfig, OrderConfig
from exexec.exchanges.base import (
    ExchangeAdapter,
    GridExchangeError,
    GridOrderNotFoundError,
    GridOrderRejected,
    Secrets,
)
from exexec.exchanges.binance import BinanceAdapter
from exexec.exchanges.common import derive_fallback_client_id, parse_order_result
from exexec.exchanges.okx import OkxAdapter
from exexec.models import MarginMode, OrderRequest, OrderResult, OrderStatus, Side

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
    "limits": {"amount": {"min": 0.001}, "cost": {"min": 5}},
}

BINANCE_COINM_MARKET: Dict[str, Any] = {
    "id": "BTCUSD_PERP",
    "symbol": "BTC/USD:BTC",
    "base": "BTC",
    "quote": "USD",
    "settle": "BTC",
    "type": "swap",
    "swap": True,
    "contract": True,
    "linear": False,
    "inverse": True,
    "contractSize": 100,
    "precision": {"amount": 1, "price": 0.1},
    "limits": {"amount": {"min": 1}, "cost": {"min": None}},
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
    "precision": {"amount": 1, "price": 0.1},
    "limits": {"amount": {"min": 1}, "cost": {"min": None}},
}


class _FakeOrderNotFound(Exception):
    pass


_FakeOrderNotFound.__name__ = "OrderNotFound"


class _FakeOrderImmediatelyFillable(Exception):
    pass


_FakeOrderImmediatelyFillable.__name__ = "OrderImmediatelyFillable"


class _FakeNetworkError(Exception):
    pass


_FakeNetworkError.__name__ = "NetworkError"


def _run(coro):
    return asyncio.run(coro)


async def _noop_sleep(*_args, **_kwargs):
    return None


class _MockExchange:
    """轻量可编程异步交易所 mock。"""

    precisionMode = 4

    def __init__(self, markets: Dict[str, Dict[str, Any]]) -> None:
        self.markets = dict(markets)
        self.markets_by_id = {m["id"]: [m] for m in markets.values()}
        self.calls: List[Any] = []
        self.last_response_headers: Dict[str, str] = {}

        self.create_order_fn = None
        self.cancel_order_fn = None
        self.fetch_order_fn = None
        self.set_margin_mode_fn = None
        self.set_leverage_fn = None
        self.set_position_mode_fn = None
        self.fetch_position_mode_fn = None
        self.fapi_position_risk_fn = None
        self.dapi_position_risk_fn = None
        self.okx_account_config_fn = None
        self.okx_order_algo_fn = None

    def market(self, symbol: str) -> Dict[str, Any]:
        return self.markets[symbol]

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
            "id": "ORD-1",
            "clientOrderId": p.get("clientOrderId"),
            "symbol": symbol,
            "side": side,
            "status": "open",
            "price": price or "60000",
            "amount": amount,
            "filled": "0",
            "remaining": amount,
            "info": {"sCode": "0", "ordId": "ORD-1"},
        }

    async def cancel_order(self, order_id, symbol=None, params=None):
        p = dict(params or {})
        self.calls.append(("cancel_order", order_id, symbol, p))
        if self.cancel_order_fn is not None:
            return await self.cancel_order_fn(order_id, symbol, p)
        return {"id": order_id, "symbol": symbol, "status": "canceled", "side": "buy", "amount": "1", "filled": "0"}

    async def fetch_order(self, order_id, symbol=None, params=None):
        p = dict(params or {})
        self.calls.append(("fetch_order", order_id, symbol, p))
        if self.fetch_order_fn is not None:
            return await self.fetch_order_fn(order_id, symbol, p)
        raise _FakeOrderNotFound("order not found")

    async def set_margin_mode(self, mode, symbol=None, params=None):
        p = dict(params or {})
        self.calls.append(("set_margin_mode", mode, symbol, p))
        if self.set_margin_mode_fn is not None:
            return await self.set_margin_mode_fn(mode, symbol, p)
        return {"code": "0"}

    async def set_leverage(self, leverage, symbol=None, params=None):
        p = dict(params or {})
        self.calls.append(("set_leverage", leverage, symbol, p))
        if self.set_leverage_fn is not None:
            return await self.set_leverage_fn(leverage, symbol, p)
        return {"code": "0"}

    async def set_position_mode(self, hedged, symbol=None, params=None):
        p = dict(params or {})
        self.calls.append(("set_position_mode", hedged, symbol, p))
        if self.set_position_mode_fn is not None:
            return await self.set_position_mode_fn(hedged, symbol, p)
        return {"code": "0"}

    async def fetch_position_mode(self, symbol=None, params=None):
        self.calls.append(("fetch_position_mode", symbol))
        if self.fetch_position_mode_fn is not None:
            return await self.fetch_position_mode_fn(symbol)
        return {"hedged": False}

    async def fapiPrivateV2GetPositionRisk(self, params=None):
        p = dict(params or {})
        self.calls.append(("fapiPrivateV2GetPositionRisk", p))
        if self.fapi_position_risk_fn is not None:
            return await self.fapi_position_risk_fn(p)
        return []

    async def dapiPrivateGetPositionRisk(self, params=None):
        p = dict(params or {})
        self.calls.append(("dapiPrivateGetPositionRisk", p))
        if self.dapi_position_risk_fn is not None:
            return await self.dapi_position_risk_fn(p)
        return []

    async def privateGetAccountConfig(self, params=None):
        self.calls.append(("privateGetAccountConfig", dict(params or {})))
        if self.okx_account_config_fn is not None:
            return await self.okx_account_config_fn(params)
        return {"code": "0", "data": [{"posMode": "net_mode"}]}

    async def privateGetTradeOrderAlgo(self, params=None):
        p = dict(params or {})
        self.calls.append(("privateGetTradeOrderAlgo", p))
        if self.okx_order_algo_fn is not None:
            return await self.okx_order_algo_fn(p)
        return {"code": "0", "data": []}


def _make_okx(
    monkeypatch,
    *,
    sandbox: bool = False,
    hedge_mode: bool = False,
    allow_switch: bool = False,
    fallback: str = "limit",
) -> tuple[OkxAdapter, _MockExchange]:
    mock_ex = _MockExchange({OKX_PERP_MARKET["symbol"]: OKX_PERP_MARKET})
    monkeypatch.setattr(OkxAdapter, "_new_client", staticmethod(lambda _cfg: (mock_ex, False)))
    cfg = ExchangeConfig(name="okx", sandbox=sandbox)
    cfg.margin_mode = MarginMode.ISOLATED
    cfg.symbol = OKX_PERP_MARKET["symbol"]
    cfg.hedge_mode = hedge_mode
    cfg.allow_position_mode_switch = allow_switch
    cfg.order = OrderConfig(fallback=fallback)
    adapter = OkxAdapter(cfg, FAKE_SECRETS, sandbox=sandbox)
    adapter._markets_loaded = True
    return adapter, mock_ex


def _make_binance(
    monkeypatch,
    *,
    symbol: str = "BTC/USDT:USDT",
    margin_mode: MarginMode = MarginMode.CROSS,
    hedge_mode: bool = False,
    fallback: str = "limit",
) -> tuple[BinanceAdapter, _MockExchange]:
    markets = {
        BINANCE_PERP_MARKET["symbol"]: BINANCE_PERP_MARKET,
        BINANCE_COINM_MARKET["symbol"]: BINANCE_COINM_MARKET,
    }
    mock_ex = _MockExchange(markets)
    monkeypatch.setattr(BinanceAdapter, "_new_client", staticmethod(lambda _cfg: (mock_ex, False)))
    cfg = ExchangeConfig(name="binance")
    cfg.margin_mode = margin_mode
    cfg.symbol = symbol
    cfg.hedge_mode = hedge_mode
    cfg.order = OrderConfig(fallback=fallback)
    adapter = BinanceAdapter(cfg, FAKE_SECRETS)
    adapter._markets_loaded = True
    return adapter, mock_ex


# =========================================================================== #
# 1. AUD-EX-P0-02: Never fabricate CANCELED(filled=0) on OrderNotFound / async
# =========================================================================== #


def test_aud_ex_p0_02_okx_cancel_polls_non_terminal_until_canceled(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    adapter, ex = _make_okx(monkeypatch)

    async def ack_only(order_id, symbol, params):
        return {"id": order_id, "info": {"ordId": order_id, "sCode": "0"}}

    poll_states = ["open", "open", "canceled"]

    async def fetch_seq(order_id, symbol, params):
        st = poll_states.pop(0)
        return {
            "id": order_id,
            "symbol": symbol,
            "side": "buy",
            "status": st,
            "amount": "2",
            "filled": "0",
            "remaining": "2",
            "info": {"state": "live" if st == "open" else "canceled"},
        }

    ex.cancel_order_fn = ack_only
    ex.fetch_order_fn = fetch_seq

    res = _run(adapter.cancel_order("OKX-ASYNC-1", "BTC/USDT:USDT"))
    assert res.status is OrderStatus.CANCELED
    assert res.id == "OKX-ASYNC-1"
    assert len([c for c in ex.calls if c[0] == "fetch_order"]) == 3


def test_aud_ex_p0_02_okx_cancel_polls_non_terminal_and_returns_real_fill(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    adapter, ex = _make_okx(monkeypatch)

    async def ack_only(order_id, symbol, params):
        return {"id": order_id, "info": {"ordId": order_id, "sCode": "0"}}

    poll_states = [("open", "0"), ("closed", "2")]

    async def fetch_seq(order_id, symbol, params):
        st, filled = poll_states.pop(0)
        return {
            "id": order_id,
            "symbol": symbol,
            "side": "buy",
            "status": st,
            "amount": "2",
            "filled": filled,
            "remaining": "0" if st == "closed" else "2",
            "average": "60100" if st == "closed" else None,
        }

    ex.cancel_order_fn = ack_only
    ex.fetch_order_fn = fetch_seq

    res = _run(adapter.cancel_order("OKX-ASYNC-FILL", "BTC/USDT:USDT"))
    assert res.status is OrderStatus.CLOSED
    assert res.filled == D("2")


def test_aud_ex_p0_02_okx_cancel_raises_when_still_open_after_retries(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    adapter, ex = _make_okx(monkeypatch)

    async def ack_only(order_id, symbol, params):
        return {"id": order_id, "info": {"ordId": order_id, "sCode": "0"}}

    async def always_open(order_id, symbol, params):
        return {
            "id": order_id,
            "symbol": symbol,
            "side": "buy",
            "status": "open",
            "amount": "2",
            "filled": "0",
            "remaining": "2",
            "info": {"state": "live"},
        }

    ex.cancel_order_fn = ack_only
    ex.fetch_order_fn = always_open

    with pytest.raises(GridExchangeError) as exc_info:
        _run(adapter.cancel_order("OKX-STUCK-OPEN", "BTC/USDT:USDT"))
    assert exc_info.value.payload.get("reason") == "cancel_non_terminal"
    # 1 initial fetch + 3 backoff retries = 4 fetches
    assert len([c for c in ex.calls if c[0] == "fetch_order"]) == 4


def test_aud_ex_p0_02_okx_and_binance_never_synthesize_cancel_on_order_not_found(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)

    # OKX: OrderNotFound on cancel + OrderNotFound on fetch -> GridOrderNotFoundError
    okx, okx_ex = _make_okx(monkeypatch)

    async def okx_nf(*_args, **_kwargs):
        raise _FakeOrderNotFound("51603 Order does not exist")

    okx_ex.cancel_order_fn = okx_nf
    okx_ex.fetch_order_fn = okx_nf

    with pytest.raises(GridOrderNotFoundError):
        _run(okx.cancel_order("OKX-MISSING", "BTC/USDT:USDT"))

    # Even with a cached OPEN order, must NOT fabricate CANCELED
    okx._cache_order(
        OrderResult(
            id="OKX-CACHED-OPEN",
            client_id="cid1",
            status=OrderStatus.OPEN,
            side=Side.BUY,
            price=D("60000"),
            amount=D("1"),
            filled=D("0"),
            remaining=D("1"),
            symbol="BTC/USDT:USDT",
        )
    )
    with pytest.raises(GridOrderNotFoundError):
        _run(okx.cancel_order("OKX-CACHED-OPEN", "BTC/USDT:USDT"))

    # Binance: OrderNotFound on cancel + OrderNotFound on fetch -> GridOrderNotFoundError
    bn, bn_ex = _make_binance(monkeypatch)

    async def bn_nf(*_args, **_kwargs):
        raise _FakeOrderNotFound("-2011 Unknown order sent")

    bn_ex.cancel_order_fn = bn_nf
    bn_ex.fetch_order_fn = bn_nf

    with pytest.raises(GridOrderNotFoundError):
        _run(bn.cancel_order("BN-MISSING", "BTC/USDT:USDT"))

    # Even with a cached OPEN order on Binance, must NOT fabricate CANCELED
    bn._cache_order(
        OrderResult(
            id="BN-CACHED-OPEN",
            client_id="cid2",
            status=OrderStatus.OPEN,
            side=Side.SELL,
            price=D("61000"),
            amount=D("0.5"),
            filled=D("0"),
            remaining=D("0.5"),
            symbol="BTC/USDT:USDT",
        )
    )
    with pytest.raises(GridOrderNotFoundError):
        _run(bn.cancel_order("BN-CACHED-OPEN", "BTC/USDT:USDT"))


# =========================================================================== #
# 2. AUD-EX-P0-04: OKX net_mode vs long_short_mode + base.py signature
# =========================================================================== #


def test_aud_ex_p0_04_base_adapter_signatures_accept_position_side():
    for method_name in (
        "create_market_order",
        "create_stop_market_order",
        "create_stop_limit_order",
    ):
        sig = inspect.signature(getattr(ExchangeAdapter, method_name))
        assert "position_side" in sig.parameters
        assert sig.parameters["position_side"].default is None


def test_aud_ex_p0_04_okx_net_mode_strips_pos_side_and_keeps_reduce_only(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    adapter, ex = _make_okx(monkeypatch, hedge_mode=False)

    # 1. create_order (reduce_only=True, explicit position_side="long" should be stripped!)
    _run(
        adapter.create_order(
            OrderRequest(
                symbol="BTC/USDT:USDT",
                side=Side.SELL,
                qty=D("1"),
                price=D("60000"),
                post_only=False,
                reduce_only=True,
                position_side="long",
                client_id="cidw2net1",
            )
        )
    )
    # 2. create_market_order
    _run(
        adapter.create_market_order(
            "BTC/USDT:USDT", Side.SELL, D("1"), reduce_only=True, position_side="long", client_id="cidw2net2"
        )
    )
    # 3. create_stop_market_order
    _run(
        adapter.create_stop_market_order(
            "BTC/USDT:USDT", Side.SELL, D("1"), D("58000"), reduce_only=True, position_side="long", client_id="cidw2net3"
        )
    )
    # 4. create_stop_limit_order
    _run(
        adapter.create_stop_limit_order(
            "BTC/USDT:USDT",
            Side.SELL,
            D("1"),
            D("57900"),
            D("58000"),
            reduce_only=True,
            position_side="long",
            client_id="cidw2net4",
        )
    )

    create_calls = [c for c in ex.calls if c[0] == "create_order"]
    assert len(create_calls) == 4
    for call in create_calls:
        params = call[6]
        assert "posSide" not in params
        assert params.get("reduceOnly") is True


def test_aud_ex_p0_04_okx_long_short_mode_sets_pos_side_and_strips_reduce_only(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    adapter, ex = _make_okx(monkeypatch, hedge_mode=True)

    # 1. create_order: open long (BUY, reduce_only=False, position_side=None -> posSide="long")
    _run(
        adapter.create_order(
            OrderRequest(
                symbol="BTC/USDT:USDT",
                side=Side.BUY,
                qty=D("1"),
                price=D("60000"),
                post_only=False,
                reduce_only=False,
                position_side=None,
                client_id="cidw2hdg1",
            )
        )
    )
    # 2. create_market_order: close long (SELL, reduce_only=True, position_side="BOTH" -> posSide="long")
    _run(
        adapter.create_market_order(
            "BTC/USDT:USDT", Side.SELL, D("1"), reduce_only=True, position_side="BOTH", client_id="cidw2hdg2"
        )
    )
    # 3. create_stop_market_order: close short (BUY, reduce_only=True, position_side=None -> posSide="short")
    _run(
        adapter.create_stop_market_order(
            "BTC/USDT:USDT", Side.BUY, D("1"), D("62000"), reduce_only=True, client_id="cidw2hdg3"
        )
    )
    # 4. create_stop_limit_order: explicit position_side="SHORT" -> posSide="short"
    _run(
        adapter.create_stop_limit_order(
            "BTC/USDT:USDT",
            Side.BUY,
            D("1"),
            D("62100"),
            D("62000"),
            reduce_only=True,
            position_side="SHORT",
            client_id="cidw2hdg4",
        )
    )

    create_calls = [c for c in ex.calls if c[0] == "create_order"]
    assert len(create_calls) == 4
    expected_pos_sides = ["long", "long", "short", "short"]
    for call, expected_ps in zip(create_calls, expected_pos_sides):
        params = call[6]
        assert params.get("posSide") == expected_ps
        assert "reduceOnly" not in params

    # Invalid position_side in hedge mode is rejected
    with pytest.raises(GridOrderRejected):
        _run(
            adapter.create_market_order(
                "BTC/USDT:USDT", Side.BUY, D("1"), reduce_only=False, position_side="sideways", client_id="cidw2hdg5"
            )
        )


def test_aud_ex_p0_04_okx_prepare_margin_respects_hedge_mode(monkeypatch):
    adapter, ex = _make_okx(monkeypatch, hedge_mode=True, allow_switch=True)

    async def cfg_net(_params):
        return {"code": "0", "data": [{"posMode": "net_mode"}]}

    ex.okx_account_config_fn = cfg_net
    _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 5))
    assert ("set_position_mode", True, "BTC/USDT:USDT", {}) in ex.calls


# =========================================================================== #
# 3. AUD-EX-P0-06: Binance Algo child-order penetration & closePosition=True
# =========================================================================== #


def test_aud_ex_p0_06_binance_algo_triggered_penetrates_to_child_order(monkeypatch):
    adapter, ex = _make_binance(monkeypatch)

    async def fake_fetch(order_id, symbol, params):
        if order_id == "ALGO-100":
            return {
                "id": "ALGO-100",
                "symbol": symbol,
                "side": "sell",
                "status": "closed",
                "amount": "0",
                "filled": "0",
                "remaining": "0",
                "info": {
                    "algoId": "ALGO-100",
                    "algoStatus": "TRIGGERED",
                    "actualOrderId": "CHILD-999",
                    "closePosition": "true",
                },
            }
        if order_id == "CHILD-999":
            return {
                "id": "CHILD-999",
                "symbol": symbol,
                "side": "sell",
                "status": "open",
                "amount": "0.5",
                "filled": "0.2",
                "remaining": "0.3",
                "average": "59500",
                "info": {"orderId": "CHILD-999", "status": "PARTIALLY_FILLED"},
            }
        raise _FakeOrderNotFound("not found")

    ex.fetch_order_fn = fake_fetch
    res = _run(adapter.fetch_order("ALGO-100", "BTC/USDT:USDT"))
    assert res.id == "CHILD-999"
    assert res.status is OrderStatus.OPEN
    assert res.filled == D("0.2")
    assert res.avg_price == D("59500")
    assert res.raw.get("parent_algo_id") == "ALGO-100"
    assert res.raw.get("closePosition") is True
    assert res.raw.get("close_position") is True


def test_aud_ex_p0_06_binance_algo_finished_penetrates_via_client_id(monkeypatch):
    adapter, ex = _make_binance(monkeypatch)

    async def fake_fetch(order_id, symbol, params):
        if order_id is None and params.get("trigger"):
            return {
                "id": "ALGO-200",
                "clientOrderId": "sl-cid-200",
                "symbol": symbol,
                "side": "sell",
                "status": "closed",
                "amount": "0",
                "filled": "0",
                "info": {
                    "algoId": "ALGO-200",
                    "algoStatus": "FINISHED",
                    "actualOrderId": "CHILD-200",
                },
            }
        if order_id == "CHILD-200":
            return {
                "id": "CHILD-200",
                "symbol": symbol,
                "side": "sell",
                "status": "closed",
                "amount": "1.0",
                "filled": "1.0",
                "remaining": "0",
                "average": "58000",
            }
        raise _FakeOrderNotFound("-2013 Order does not exist")

    ex.fetch_order_fn = fake_fetch
    res = _run(adapter.fetch_order_by_client_id("sl-cid-200", "BTC/USDT:USDT"))
    assert res is not None
    assert res.id == "CHILD-200"
    assert res.status is OrderStatus.CLOSED
    assert res.filled == D("1.0")


def test_aud_ex_p0_06_parse_order_result_preserves_close_position_metadata():
    parsed = parse_order_result(
        {
            "id": "SL-CP-1",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "status": "open",
            "amount": "0",
            "filled": "0",
            "info": {"closePosition": "true", "stopPrice": "57000"},
        },
        exchange="binance",
        operation="fetch_order",
    )
    assert parsed.amount == D("0")
    assert parsed.raw.get("closePosition") is True
    assert parsed.raw.get("close_position") is True


# =========================================================================== #
# 4. AUD-EX-P1-01: Binance prepare_margin idempotency & error propagation
# =========================================================================== #


def test_aud_ex_p1_01_binance_prepare_margin_usdtm_crossed_normalization_and_idempotency(monkeypatch):
    adapter, ex = _make_binance(monkeypatch, symbol="BTC/USDT:USDT", margin_mode=MarginMode.CROSS)

    async def risk_crossed_5x(params):
        assert params == {"symbol": "BTCUSDT"}
        return [{"symbol": "BTCUSDT", "marginType": "crossed", "leverage": "5"}]

    ex.fapi_position_risk_fn = risk_crossed_5x
    assert _run(adapter._fetch_margin_type("BTC/USDT:USDT")) == "cross"

    ex.calls.clear()
    _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.CROSS, 5))
    # Already cross + 5x -> skip BOTH set_margin_mode and set_leverage
    assert not [c for c in ex.calls if c[0] in ("set_margin_mode", "set_leverage")]

    # Leverage differs -> call set_leverage only
    ex.calls.clear()
    _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.CROSS, 10))
    assert not [c for c in ex.calls if c[0] == "set_margin_mode"]
    assert ("set_leverage", 10, "BTC/USDT:USDT", {}) in ex.calls


def test_aud_ex_p1_01_binance_prepare_margin_coinm_uses_dapi_position_risk(monkeypatch):
    adapter, ex = _make_binance(monkeypatch, symbol="BTC/USD:BTC", margin_mode=MarginMode.CROSS)

    async def dapi_risk(params):
        assert params == {"pair": "BTCUSD"}
        return [{"symbol": "BTCUSD_PERP", "marginType": "crossed", "leverage": "3"}]

    async def fapi_should_not_be_called(_params):
        raise AssertionError("COIN-M must not call fapiPrivateV2GetPositionRisk")

    ex.dapi_position_risk_fn = dapi_risk
    ex.fapi_position_risk_fn = fapi_should_not_be_called

    _run(adapter.prepare_margin("BTC/USD:BTC", MarginMode.CROSS, 3))
    assert any(c[0] == "dapiPrivateGetPositionRisk" for c in ex.calls)
    assert not [c for c in ex.calls if c[0] in ("set_margin_mode", "set_leverage")]


def test_aud_ex_p1_01_binance_prepare_margin_propagates_query_error(monkeypatch):
    adapter, ex = _make_binance(monkeypatch, symbol="BTC/USDT:USDT", margin_mode=MarginMode.ISOLATED)

    async def risk_fails(_params):
        raise _FakeNetworkError("positionRisk timeout")

    ex.fapi_position_risk_fn = risk_fails

    with pytest.raises(GridExchangeError):
        _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 5))
    # Must NOT blindly call set_margin_mode or set_leverage after query error
    assert not [c for c in ex.calls if c[0] in ("set_margin_mode", "set_leverage")]


# =========================================================================== #
# 5. AUD-EX-P1-04: Live OKX post-only async cancel re-check
# =========================================================================== #


def test_aud_ex_p1_04_live_okx_post_only_recheck_triggers_fallback(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    adapter, ex = _make_okx(monkeypatch, sandbox=False, fallback="limit")

    created_ids: List[Dict[str, Any]] = []

    async def fake_create(symbol, order_type, side, amount, price, params):
        created_ids.append(dict(params))
        if params.get("ordType") == "post_only":
            return {
                "id": "OKX-PO-1",
                "clientOrderId": params.get("clientOrderId"),
                "symbol": symbol,
                "side": side,
                "status": "open",
                "price": price,
                "amount": amount,
                "filled": "0",
                "info": {"sCode": "0", "ordId": "OKX-PO-1"},
            }
        return {
            "id": "OKX-FB-2",
            "clientOrderId": params.get("clientOrderId"),
            "symbol": symbol,
            "side": side,
            "status": "open",
            "price": price,
            "amount": amount,
            "filled": "0",
            "info": {"sCode": "0", "ordId": "OKX-FB-2"},
        }

    async def fake_fetch(order_id, symbol, params):
        return {
            "id": order_id,
            "symbol": symbol,
            "side": "buy",
            "status": "canceled",
            "amount": "1",
            "filled": "0",
            "remaining": "1",
            "info": {"state": "canceled"},
        }

    ex.create_order_fn = fake_create
    ex.fetch_order_fn = fake_fetch

    res = _run(
        adapter.create_order(
            OrderRequest(
                symbol="BTC/USDT:USDT",
                side=Side.BUY,
                qty=D("1"),
                price=D("60000"),
                post_only=True,
                client_id="okxlivepo1",
            )
        )
    )
    assert res.id == "OKX-FB-2"
    assert len(created_ids) == 2
    assert created_ids[0].get("ordType") == "post_only"
    assert created_ids[1].get("ordType") != "post_only"
    assert created_ids[1].get("clientOrderId") == derive_fallback_client_id("okxlivepo1")


# =========================================================================== #
# 6. AUD-EX-P1-05: Binance post-only fallback derives new client_id
# =========================================================================== #


def test_aud_ex_p1_05_binance_post_only_fallback_derives_new_client_id(monkeypatch):
    adapter, ex = _make_binance(monkeypatch, fallback="limit")
    seen_cids: List[Optional[str]] = []

    async def fake_create(symbol, order_type, side, amount, price, params):
        seen_cids.append(params.get("clientOrderId"))
        if params.get("timeInForce") == "GTX":
            raise _FakeOrderImmediatelyFillable("Order would immediately match and take")
        return {
            "id": "BN-FB-1",
            "clientOrderId": params.get("clientOrderId"),
            "symbol": symbol,
            "side": side,
            "status": "open",
            "price": price,
            "amount": amount,
            "filled": "0",
        }

    ex.create_order_fn = fake_create
    res = _run(
        adapter.create_order(
            OrderRequest(
                symbol="BTC/USDT:USDT",
                side=Side.BUY,
                qty=D("0.1"),
                price=D("60000"),
                post_only=True,
                client_id="bnpo001",
            )
        )
    )
    assert res.id == "BN-FB-1"
    assert len(seen_cids) == 2
    assert seen_cids[0] == "bnpo001"
    assert seen_cids[1] == derive_fallback_client_id("bnpo001")
    assert seen_cids[1] != seen_cids[0]


# =========================================================================== #
# 7. AUD-EX-P1-06: OKX ensure_okx_response_ok on algo + tightened hints
# =========================================================================== #


def test_aud_ex_p1_06_okx_fetch_order_by_client_id_checks_algo_response_code(monkeypatch):
    adapter, ex = _make_okx(monkeypatch)

    async def normal_nf(*_args, **_kwargs):
        raise _FakeOrderNotFound("51603 Order does not exist")

    ex.fetch_order_fn = normal_nf

    # Non-zero API error (e.g. 50011 rate limit / 51000 param error) MUST raise, not return None
    async def algo_api_error(_params):
        return {"code": "50011", "msg": "Requests too frequent", "data": []}

    ex.okx_order_algo_fn = algo_api_error
    with pytest.raises(GridExchangeError) as exc_info:
        _run(adapter.fetch_order_by_client_id("cid-err", "BTC/USDT:USDT"))
    assert exc_info.value.payload.get("code") == "50011"

    # Explicit 51603 order-not-found returns None cleanly
    async def algo_not_found(_params):
        return {"code": "51603", "msg": "Order does not exist", "data": []}

    ex.okx_order_algo_fn = algo_not_found
    assert _run(adapter.fetch_order_by_client_id("cid-missing", "BTC/USDT:USDT")) is None


def test_aud_ex_p1_06_okx_is_already_set_excludes_conflict_codes():
    # Conflict codes 59000, 51023, 51000 must NEVER be swallowed even if text contains "already"/"same"
    for code, msg in (
        ("59000", "Your settings failed as you already have positions or open orders"),
        ("51023", "Position doesn't exist for same instrument"),
        ("51000", "Parameter posSide error already set"),
        ("", "Order already exists for open order"),
    ):
        err = GridExchangeError("okx", "prepare_margin", msg, payload={"code": code, "detail": msg})
        assert OkxAdapter._is_already_set(err) is False

    # Genuine idempotent message is still recognized
    ok_err = GridExchangeError(
        "okx", "prepare_margin", "No need to change leverage", payload={"detail": "No need to change leverage"}
    )
    assert OkxAdapter._is_already_set(ok_err) is True


def test_aud_ex_p0_02_binance_cancel_unknown_status_falls_through_to_fetch_order(monkeypatch):
    """Binance cancel_order 返回 UNKNOWN 状态时不得伪造 CANCELED，必须回落 fetch_order 核实。"""
    adapter, ex = _make_binance(monkeypatch)

    async def cancel_unknown(order_id, symbol, params):
        return {
            "id": order_id,
            "symbol": symbol,
            "side": "buy",
            "status": None,
            "amount": "1",
            "filled": "0",
        }

    async def fetch_closed(order_id, symbol, params):
        return {
            "id": order_id,
            "symbol": symbol,
            "side": "buy",
            "status": "closed",
            "amount": "1",
            "filled": "1",
            "remaining": "0",
            "average": "60200",
        }

    ex.cancel_order_fn = cancel_unknown
    ex.fetch_order_fn = fetch_closed

    res = _run(adapter.cancel_order("BN-UNK-1", "BTC/USDT:USDT"))
    assert res.status is OrderStatus.CLOSED
    assert res.filled == D("1")

    # If fetch_order also returns OrderNotFound, must raise GridOrderNotFoundError
    async def fetch_nf(*_args, **_kwargs):
        raise _FakeOrderNotFound("-2013 Order does not exist")

    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    ex.fetch_order_fn = fetch_nf
    with pytest.raises(GridOrderNotFoundError):
        _run(adapter.cancel_order("BN-UNK-2", "BTC/USDT:USDT"))


def test_aud_ex_p0_06_binance_concurrent_algo_penetration_isolated_per_call(monkeypatch):
    """两个并发协程同时 fetch_order 同一已触发 Algo 单时，per-call _visited 互不干扰。"""
    adapter, ex = _make_binance(monkeypatch)

    async def fake_fetch(order_id, symbol, params):
        await asyncio.sleep(0)
        if order_id == "ALGO-CONC":
            return {
                "id": "ALGO-CONC",
                "symbol": symbol,
                "side": "sell",
                "status": "closed",
                "amount": "0",
                "filled": "0",
                "info": {
                    "algoId": "ALGO-CONC",
                    "algoStatus": "TRIGGERED",
                    "actualOrderId": "CHILD-CONC",
                },
            }
        if order_id == "CHILD-CONC":
            return {
                "id": "CHILD-CONC",
                "symbol": symbol,
                "side": "sell",
                "status": "closed",
                "amount": "0.5",
                "filled": "0.5",
                "remaining": "0",
                "average": "59000",
            }
        raise _FakeOrderNotFound("not found")

    ex.fetch_order_fn = fake_fetch

    async def run_both():
        return await asyncio.gather(
            adapter.fetch_order("ALGO-CONC", "BTC/USDT:USDT"),
            adapter.fetch_order("ALGO-CONC", "BTC/USDT:USDT"),
        )

    r1, r2 = _run(run_both())
    assert r1.id == "CHILD-CONC" and r1.filled == D("0.5")
    assert r2.id == "CHILD-CONC" and r2.filled == D("0.5")
