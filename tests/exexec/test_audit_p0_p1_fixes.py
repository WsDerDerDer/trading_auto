# -*- coding: utf-8 -*-
"""Wave 1 执行层（exexec）P0 / P1 / P2-01 离线回归测试（无 ccxt 依赖）。"""

from __future__ import annotations

import asyncio
from decimal import Decimal
import importlib.util
import logging
import os
from pathlib import Path
import stat
import sys
import types
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from exexec.exchanges.base import (
    ExchangeAdapter,
    GridAuthError,
    GridExchangeError,
    GridNetworkTimeoutError,
    GridNotSupported,
    GridOrderNotFoundError,
    GridOrderRejected,
    GridRateLimitError,
    GridTemporaryNetworkError,
    Secrets,
)
from exexec.exchanges.binance import BinanceAdapter
from exexec.exchanges.common import (
    BoundedOrderCache,
    _CcxtSecretLogScrubber,
    calc_notional_quote,
    derive_fallback_client_id,
    parse_order_result,
    translate_error,
)
from exexec.exchanges.okx import OkxAdapter
from exexec.grid_models import GridSpec as GridSpecDirect
from exexec.models import (
    Direction,
    Fill,
    GridSpec,
    GridType,
    MarginMode,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Side,
)


def _run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- #
# 轻量离线 Fake CCXT 客户端与异常桩（不依赖外部 ccxt 安装）
# --------------------------------------------------------------------------- #

class _FakeCcxtOrderNotFound(Exception):
    pass


_FakeCcxtOrderNotFound.__name__ = "OrderNotFound"


class _FakeCcxtNotSupported(Exception):
    pass


_FakeCcxtNotSupported.__name__ = "NotSupported"


class _FakeCcxtRequestTimeout(Exception):
    pass


_FakeCcxtRequestTimeout.__name__ = "RequestTimeout"


class _FakeCcxtRateLimitExceeded(Exception):
    pass


_FakeCcxtRateLimitExceeded.__name__ = "RateLimitExceeded"


class _FakeCcxtNetworkError(Exception):
    pass


_FakeCcxtNetworkError.__name__ = "NetworkError"


class _FakeCcxtOrderImmediatelyFillable(Exception):
    pass


_FakeCcxtOrderImmediatelyFillable.__name__ = "OrderImmediatelyFillable"


class _FakeCcxtAuthenticationError(Exception):
    pass


_FakeCcxtAuthenticationError.__name__ = "AuthenticationError"


class _FakeClient:
    """最小异步 ccxt 客户端桩。"""

    precisionMode = 4  # TICK_SIZE

    def __init__(self, markets: Dict[str, Dict[str, Any]], config: Optional[Dict[str, Any]] = None):
        self._markets = dict(markets)
        self.config = dict(config or {})
        self.options = dict(self.config.get("options") or {})
        self.calls: List[tuple] = []
        self.logger = logging.getLogger("test.fake_ccxt_client")
        self.balance_response: Dict[str, Any] = {}
        self.positions_response: List[Dict[str, Any]] = []
        self.positions_exc: Optional[BaseException] = None
        self.open_orders_response: List[Dict[str, Any]] = []
        self.algo_open_orders_response: List[Dict[str, Any]] = []
        self.algo_open_orders_exc: Optional[BaseException] = None
        self.fetch_order_fn = None
        self.cancel_order_fn = None
        self.create_order_fn = None
        self.set_margin_mode_exc: Optional[BaseException] = None
        self.set_leverage_exc: Optional[BaseException] = None
        self.set_position_mode_exc: Optional[BaseException] = None
        self.dual_side_position: Optional[bool] = False
        self.okx_pos_mode: str = "net_mode"
        self.close_exc: Optional[BaseException] = None
        self.watch_orders_response: List[Dict[str, Any]] = []
        self.borrow_interest_exc: Optional[BaseException] = None
        self.last_response_headers: Dict[str, Any] = {}
        self.trades_response: List[Dict[str, Any]] = []

    def set_sandbox_mode(self, enabled: bool) -> None:
        self.calls.append(("set_sandbox_mode", enabled))

    def enable_demo_trading(self, enabled: bool) -> None:
        self.calls.append(("enable_demo_trading", enabled))

    async def load_markets(self) -> Dict[str, Any]:
        self.calls.append(("load_markets",))
        return self._markets

    def market(self, symbol: str) -> Dict[str, Any]:
        if symbol not in self._markets:
            raise KeyError(f"unknown symbol {symbol}")
        return self._markets[symbol]

    async def close(self) -> None:
        self.calls.append(("close",))
        if self.close_exc is not None:
            raise self.close_exc

    async def fetch_balance(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.calls.append(("fetch_balance", dict(params or {})))
        return self.balance_response

    async def fetch_positions(self, symbols: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        self.calls.append(("fetch_positions", symbols))
        if self.positions_exc is not None:
            raise self.positions_exc
        return self.positions_response

    async def fetch_order(
        self,
        order_id: Optional[str],
        symbol: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.calls.append(("fetch_order", order_id, symbol, dict(params or {})))
        if self.fetch_order_fn is not None:
            return await self.fetch_order_fn(order_id, symbol, dict(params or {}))
        raise _FakeCcxtOrderNotFound("order not found")

    async def cancel_order(
        self,
        order_id: str,
        symbol: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.calls.append(("cancel_order", order_id, symbol, dict(params or {})))
        if self.cancel_order_fn is not None:
            return await self.cancel_order_fn(order_id, symbol, dict(params or {}))
        return {"id": order_id, "symbol": symbol, "status": "canceled", "side": "buy", "amount": "1", "filled": "0"}

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: str,
        price: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.calls.append(("create_order", symbol, order_type, side, amount, price, dict(params or {})))
        if self.create_order_fn is not None:
            return await self.create_order_fn(symbol, order_type, side, amount, price, dict(params or {}))
        return {
            "id": "ORD-1",
            "clientOrderId": (params or {}).get("clientOrderId"),
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "price": price,
            "amount": amount,
            "filled": "0",
            "remaining": amount,
            "status": "open",
        }

    async def fetch_open_orders(
        self,
        symbol: str,
        since: Any = None,
        limit: Any = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        p = dict(params or {})
        self.calls.append(("fetch_open_orders", symbol, p))
        if p.get("trigger"):
            if self.algo_open_orders_exc is not None:
                raise self.algo_open_orders_exc
            return list(self.algo_open_orders_response)
        return list(self.open_orders_response)

    async def set_margin_mode(self, mode: str, symbol: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.calls.append(("set_margin_mode", mode, symbol, dict(params or {})))
        if self.set_margin_mode_exc is not None:
            raise self.set_margin_mode_exc
        return {"ok": True}

    async def set_leverage(self, leverage: int, symbol: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.calls.append(("set_leverage", leverage, symbol, dict(params or {})))
        if self.set_leverage_exc is not None:
            raise self.set_leverage_exc
        return {"ok": True}

    async def set_position_mode(self, hedged: bool, symbol: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.calls.append(("set_position_mode", hedged, symbol, dict(params or {})))
        if self.set_position_mode_exc is not None:
            raise self.set_position_mode_exc
        return {"ok": True}

    async def fapiPrivateGetPositionSideDual(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.calls.append(("fapiPrivateGetPositionSideDual", dict(params or {})))
        return {"dualSidePosition": self.dual_side_position}

    async def privateGetAccountConfig(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.calls.append(("privateGetAccountConfig", dict(params or {})))
        return {"code": "0", "data": [{"posMode": self.okx_pos_mode}]}

    async def private_get_account_quick_margin_borrow_repay_history(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"code": "0", "data": []}

    async def fetch_borrow_interest(self, code: str, symbol: str, since=None, limit=None, params=None):
        self.calls.append(("fetch_borrow_interest", code, symbol, dict(params or {})))
        if self.borrow_interest_exc is not None:
            raise self.borrow_interest_exc
        return []

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        self.calls.append(("fetch_ticker", symbol))
        return {"symbol": symbol, "last": "60000", "bid": "59999", "ask": "60001", "timestamp": 1700000000000}

    async def fetch_my_trades(
        self,
        symbol: str,
        since: Any = None,
        limit: Any = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        self.calls.append(("fetch_my_trades", symbol, since, limit, dict(params or {})))
        return list(self.trades_response)

    async def watch_orders(self, symbol: str) -> List[Dict[str, Any]]:
        return list(self.watch_orders_response)


def _make_binance(
    monkeypatch: pytest.MonkeyPatch,
    *,
    symbol: str = "BTC/USDT:USDT",
    margin_mode: MarginMode = MarginMode.ISOLATED,
    markets: Optional[Dict[str, Dict[str, Any]]] = None,
    allow_position_mode_switch: bool = False,
    recv_window_ms: int = 5000,
    timeout_ms: int = 10000,
    strict_precision: bool = True,
) -> tuple[BinanceAdapter, _FakeClient]:
    default_markets = markets or {
        "BTC/USDT:USDT": {
            "id": "BTCUSDT",
            "symbol": "BTC/USDT:USDT",
            "contract": True,
            "swap": True,
            "linear": True,
            "inverse": False,
            "contractSize": 0.01,
            "precision": {"amount": 1, "price": 0.1},
            "limits": {"amount": {"min": 1}, "cost": {"min": 5.0}},
        },
        "BTC/USDT": {
            "id": "BTCUSDT",
            "symbol": "BTC/USDT",
            "contract": False,
            "spot": True,
            "contractSize": 1,
            "precision": {"amount": 0.0001, "price": 0.1},
            "limits": {"amount": {"min": 0.0001}, "cost": {"min": 5.0}},
        },
    }
    holder: Dict[str, _FakeClient] = {}

    def fake_new_client(config: Dict[str, Any]):
        cli = _FakeClient(default_markets, config)
        holder["cli"] = cli
        return cli, False

    monkeypatch.setattr(BinanceAdapter, "_new_client", staticmethod(fake_new_client))
    cfg = SimpleNamespace(
        name="binance",
        sandbox=False,
        symbol=symbol,
        margin_mode=margin_mode,
        leverage=3,
        allow_position_mode_switch=allow_position_mode_switch,
        recv_window_ms=recv_window_ms,
        timeout_ms=timeout_ms,
        strict_precision=strict_precision,
        order=SimpleNamespace(fallback="limit"),
    )
    secrets = Secrets(api_key="BN_KEY_SECRET_12345", secret="BN_SEC_SECRET_99999", sandbox=False)
    adapter = BinanceAdapter(cfg, secrets, sandbox=False)
    _run(adapter.load_markets())
    return adapter, holder["cli"]


def _make_okx(
    monkeypatch: pytest.MonkeyPatch,
    *,
    symbol: str = "BTC/USDT:USDT",
    margin_mode: MarginMode = MarginMode.ISOLATED,
    markets: Optional[Dict[str, Dict[str, Any]]] = None,
    allow_position_mode_switch: bool = False,
    recv_window_ms: int = 5000,
    timeout_ms: int = 10000,
    strict_precision: bool = True,
    fallback: str = "limit",
) -> tuple[OkxAdapter, _FakeClient]:
    default_markets = markets or {
        "BTC/USDT:USDT": {
            "id": "BTC-USDT-SWAP",
            "symbol": "BTC/USDT:USDT",
            "contract": True,
            "swap": True,
            "linear": True,
            "inverse": False,
            "contractSize": 0.01,
            "precision": {"amount": 1, "price": 0.1},
            "limits": {"amount": {"min": 1}, "cost": {"min": 5.0}},
        },
        "BTC/USDT": {
            "id": "BTC-USDT",
            "symbol": "BTC/USDT",
            "contract": False,
            "spot": True,
            "contractSize": 1,
            "precision": {"amount": 0.0001, "price": 0.1},
            "limits": {"amount": {"min": 0.0001}, "cost": {"min": 5.0}},
        },
    }
    holder: Dict[str, _FakeClient] = {}

    def fake_new_client(config: Dict[str, Any]):
        cli = _FakeClient(default_markets, config)
        holder["cli"] = cli
        return cli, False

    monkeypatch.setattr(OkxAdapter, "_new_client", staticmethod(fake_new_client))
    cfg = SimpleNamespace(
        name="okx",
        sandbox=False,
        symbol=symbol,
        margin_mode=margin_mode,
        leverage=3,
        allow_position_mode_switch=allow_position_mode_switch,
        recv_window_ms=recv_window_ms,
        timeout_ms=timeout_ms,
        strict_precision=strict_precision,
        order=SimpleNamespace(fallback=fallback),
    )
    secrets = Secrets(
        api_key="OKX_KEY_12345",
        secret="OKX_SEC_99999",
        password="OKX_PASS_88888",
        sandbox=False,
    )
    adapter = OkxAdapter(cfg, secrets, sandbox=False)
    _run(adapter.load_markets())
    return adapter, holder["cli"]


# --------------------------------------------------------------------------- #
# P0-01: fetch_margin_info 查仓失败绝不伪造 999999
# --------------------------------------------------------------------------- #

def test_p0_01_binance_fetch_margin_info_fail_closed_on_positions_error(monkeypatch, caplog):
    adapter, cli = _make_binance(monkeypatch)
    cli.balance_response = {"info": {"totalMarginBalance": "1000"}}
    cli.positions_exc = RuntimeError("network glitch")

    with caplog.at_level(logging.WARNING):
        info = _run(adapter.fetch_margin_info("BTC/USDT:USDT"))

    assert info.margin_ratio is None
    assert info.degraded is True
    assert any("fail-closed" in r.message for r in caplog.records)

    # 持仓查询成功且确认空仓时，才允许返回 999999
    cli.positions_exc = None
    cli.positions_response = []
    info_ok = _run(adapter.fetch_margin_info("BTC/USDT:USDT"))
    assert info_ok.margin_ratio == Decimal("999999")
    assert info_ok.degraded is False


def test_p0_01_okx_fetch_margin_info_fail_closed_on_positions_error(monkeypatch, caplog):
    adapter, cli = _make_okx(monkeypatch)
    cli.balance_response = {"info": {"data": [{"totalEq": "1000", "details": []}]}}
    cli.positions_exc = RuntimeError("positions api down")

    with caplog.at_level(logging.WARNING):
        info = _run(adapter.fetch_margin_info("BTC/USDT:USDT"))

    assert info.margin_ratio is None
    assert info.degraded is True
    assert any("fail-closed" in r.message for r in caplog.records)


# --------------------------------------------------------------------------- #
# P0-02: Binance prepare_margin 不强切持仓模式且不吞 -4048
# --------------------------------------------------------------------------- #

def test_p0_02_binance_prepare_margin_does_not_swallow_4048(monkeypatch):
    adapter, cli = _make_binance(monkeypatch)
    cli.dual_side_position = False
    cli.set_margin_mode_exc = RuntimeError(
        "binance -4048 Margin type cannot be changed if there exists position"
    )
    with pytest.raises(GridExchangeError) as exc_info:
        _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 5))
    assert "-4048" in str(exc_info.value)


def test_p0_02_binance_position_mode_check_only_by_default(monkeypatch):
    adapter, cli = _make_binance(monkeypatch, allow_position_mode_switch=False)
    # 已是单向持仓：不调 set_position_mode
    cli.dual_side_position = False
    _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 5))
    assert not [c for c in cli.calls if c[0] == "set_position_mode"]

    # 双向持仓且未授权：直接拒绝启动
    cli.dual_side_position = True
    with pytest.raises(GridExchangeError):
        _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 5))
    assert not [c for c in cli.calls if c[0] == "set_position_mode"]

    # 显式授权 allow_position_mode_switch=True 后才切换
    adapter_allow, cli_allow = _make_binance(monkeypatch, allow_position_mode_switch=True)
    cli_allow.dual_side_position = True
    _run(adapter_allow.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 5))
    assert ("set_position_mode", False, "BTC/USDT:USDT", {}) in cli_allow.calls


# --------------------------------------------------------------------------- #
# P0-04: calc_notional_quote 全链路 contract_size 折算
# --------------------------------------------------------------------------- #

def test_p0_04_calc_notional_quote_linear_and_inverse(monkeypatch):
    # 正向合约：1 张 = 0.01 BTC，价 60000 -> 1 张名义额 = 600 USDT
    assert calc_notional_quote(Decimal("60000"), Decimal("1"), Decimal("0.01")) == Decimal("600.00")
    # 反向合约：1 张 = 100 USD -> 3 张名义额 = 300 USD
    assert calc_notional_quote(Decimal("60000"), Decimal("3"), Decimal("100"), is_inverse=True) == Decimal("300")

    req = OrderRequest(symbol="BTC/USDT:USDT", side=Side.BUY, qty=Decimal("2"), price=Decimal("50000"))
    assert req.notional_quote(contract_size=Decimal("0.01")) == Decimal("1000.00")

    fill = Fill(trade_id="t1", order_id="o1", symbol="BTC/USDT:USDT", side=Side.BUY, price=Decimal("50000"), amount=Decimal("2"))
    assert fill.notional_quote(contract_size=Decimal("0.01")) == Decimal("1000.00")

    # OKX _place: price=100, qty=1, contract_size=0.01 -> notional=1 < min_notional=5 -> 必须被拒绝
    okx, _ = _make_okx(monkeypatch)
    with pytest.raises(GridOrderRejected):
        _run(okx.create_order(OrderRequest(symbol="BTC/USDT:USDT", side=Side.BUY, qty=Decimal("1"), price=Decimal("100"), client_id="cidp004okx")))

    # Binance _place 同理
    bn, _ = _make_binance(monkeypatch)
    with pytest.raises(GridOrderRejected):
        _run(bn.create_order(OrderRequest(symbol="BTC/USDT:USDT", side=Side.BUY, qty=Decimal("1"), price=Decimal("100"), client_id="cidp004bn")))


# --------------------------------------------------------------------------- #
# P0-05: cancel_order 不覆写 CLOSED 终态、OrderNotFound 先查 fetch_order、OKX 保留 stop_price
# --------------------------------------------------------------------------- #

def test_p0_05_binance_cancel_order_preserves_closed_and_verifies_on_not_found(monkeypatch):
    adapter, cli = _make_binance(monkeypatch)
    # 先写入旧缓存（filled=0）
    adapter._cache_order(
        OrderResult(
            id="ORD-99",
            client_id="cid99",
            status=OrderStatus.OPEN,
            side=Side.BUY,
            price=Decimal("50000"),
            amount=Decimal("2"),
            filled=Decimal("0"),
            remaining=Decimal("2"),
        )
    )

    # 场景1：正常撤单返回部分成交/已全成快照，不得被旧缓存覆盖或强改 CANCELED
    async def cancel_returns_closed(order_id, symbol, params):
        return {
            "id": order_id,
            "symbol": symbol,
            "status": "closed",
            "side": "buy",
            "price": "50000",
            "amount": "2",
            "filled": "2",
            "remaining": "0",
            "average": "50001",
        }

    cli.cancel_order_fn = cancel_returns_closed
    res = _run(adapter.cancel_order("ORD-99", "BTC/USDT:USDT"))
    assert res.status is OrderStatus.CLOSED
    assert res.filled == Decimal("2")
    assert res.avg_price == Decimal("50001")

    # 场景2：撤单前瞬间全成触发 OrderNotFound -> 先调 fetch_order 核实终态
    async def cancel_not_found(order_id, symbol, params):
        raise _FakeCcxtOrderNotFound("-2011 Unknown order sent")

    async def fetch_returns_closed(order_id, symbol, params):
        return {
            "id": order_id,
            "symbol": symbol,
            "status": "closed",
            "side": "buy",
            "price": "50000",
            "amount": "2",
            "filled": "2",
            "remaining": "0",
        }

    cli.cancel_order_fn = cancel_not_found
    cli.fetch_order_fn = fetch_returns_closed
    res2 = _run(adapter.cancel_order("ORD-99", "BTC/USDT:USDT"))
    assert res2.status is OrderStatus.CLOSED
    assert res2.filled == Decimal("2")


def test_p0_05_okx_cancel_order_verifies_not_found_and_preserves_stop_price(monkeypatch):
    adapter, cli = _make_okx(monkeypatch)
    # _cancelled_from 必须拷贝 stop_price
    orig = OrderResult(
        id="SL-1",
        client_id="csl1",
        status=OrderStatus.OPEN,
        side=Side.SELL,
        price=Decimal("49000"),
        stop_price=Decimal("49500"),
        amount=Decimal("1"),
        filled=Decimal("0"),
        remaining=Decimal("1"),
    )
    cancelled = adapter._cancelled_from(orig, order_id="SL-1")
    assert cancelled.stop_price == Decimal("49500")

    # 撤单遇 OrderNotFound -> 必须先调 fetch_order 核实终态
    adapter._cache_order(orig)

    async def cancel_not_found(order_id, symbol, params):
        raise _FakeCcxtOrderNotFound("51400 order does not exist")

    async def fetch_returns_filled(order_id, symbol, params):
        return {
            "id": order_id,
            "symbol": symbol,
            "status": "closed",
            "side": "sell",
            "price": "49000",
            "stopPrice": "49500",
            "amount": "1",
            "filled": "1",
            "remaining": "0",
        }

    cli.cancel_order_fn = cancel_not_found
    cli.fetch_order_fn = fetch_returns_filled
    res = _run(adapter.cancel_order("SL-1", "BTC/USDT:USDT"))
    assert res.status is OrderStatus.CLOSED
    assert res.filled == Decimal("1")
    assert res.stop_price == Decimal("49500")


# --------------------------------------------------------------------------- #
# P0-06: OKX Post-Only 回退派生新 client_id、异常分类、fetch_order_by_client_id
# --------------------------------------------------------------------------- #

def test_p0_06_okx_post_only_fallback_derives_new_client_id(monkeypatch):
    adapter, cli = _make_okx(monkeypatch)
    seen_cids: List[str] = []

    async def fake_create(symbol, order_type, side, amount, price, params):
        seen_cids.append(params.get("clientOrderId"))
        if params.get("ordType") == "post_only":
            raise _FakeCcxtOrderImmediatelyFillable("post only order rejected")
        return {
            "id": "ORD-FB",
            "clientOrderId": params.get("clientOrderId"),
            "symbol": symbol,
            "status": "open",
            "side": side,
            "price": price,
            "amount": amount,
            "filled": "0",
            "remaining": amount,
        }

    cli.create_order_fn = fake_create
    res = _run(
        adapter.create_order(
            OrderRequest(
                symbol="BTC/USDT:USDT",
                side=Side.BUY,
                qty=Decimal("1"),
                price=Decimal("60000"),
                post_only=True,
                client_id="gb12345678l1",
            )
        )
    )
    assert len(seen_cids) == 2
    assert seen_cids[0] == "gb12345678l1"
    assert seen_cids[1] != seen_cids[0]
    assert len(seen_cids[1]) <= 32
    assert seen_cids[1].isalnum()
    assert res.client_id == seen_cids[1]

    # 满 32 字符的 client_id 派生后仍 <= 32 且不重复
    long_cid = "a" * 32
    derived = derive_fallback_client_id(long_cid)
    assert derived is not None and derived != long_cid and len(derived) <= 32 and derived.isalnum()


def test_p0_06_translate_error_precise_subclasses():
    assert isinstance(translate_error(_FakeCcxtRateLimitExceeded("429"), "binance", "op"), GridRateLimitError)
    assert isinstance(translate_error(RuntimeError("OKX 50011 too many requests"), "okx", "op"), GridRateLimitError)
    assert isinstance(translate_error(_FakeCcxtRequestTimeout("timed out"), "binance", "op"), GridNetworkTimeoutError)
    assert isinstance(translate_error(TimeoutError("socket timeout"), "okx", "op"), GridNetworkTimeoutError)
    assert isinstance(translate_error(_FakeCcxtNetworkError("connection reset"), "okx", "op"), GridTemporaryNetworkError)
    assert isinstance(translate_error(_FakeCcxtOrderNotFound("not found"), "binance", "op"), GridOrderNotFoundError)


def test_p0_06_fetch_order_by_client_id_binance_and_okx(monkeypatch):
    bn, bn_cli = _make_binance(monkeypatch)

    async def bn_fetch(order_id, symbol, params):
        if params.get("origClientOrderId") == "cid_hit":
            return {
                "id": "BN-100",
                "clientOrderId": "cid_hit",
                "symbol": symbol,
                "status": "closed",
                "side": "buy",
                "amount": "1",
                "filled": "1",
                "remaining": "0",
            }
        raise _FakeCcxtOrderNotFound("-2013 Order does not exist")

    bn_cli.fetch_order_fn = bn_fetch
    hit = _run(bn.fetch_order_by_client_id("cid_hit", "BTC/USDT:USDT"))
    assert hit is not None and hit.id == "BN-100" and hit.status is OrderStatus.CLOSED
    miss = _run(bn.fetch_order_by_client_id("cid_miss", "BTC/USDT:USDT"))
    assert miss is None

    okx, okx_cli = _make_okx(monkeypatch)

    async def okx_fetch(order_id, symbol, params):
        if params.get("trigger") and params.get("algoClOrdId") == "cid_algo":
            return {
                "id": "OKX-ALGO-1",
                "clientOrderId": "cid_algo",
                "symbol": symbol,
                "status": "open",
                "side": "sell",
                "amount": "1",
                "filled": "0",
                "remaining": "1",
            }
        raise _FakeCcxtOrderNotFound("51603 order does not exist")

    okx_cli.fetch_order_fn = okx_fetch
    algo_hit = _run(okx.fetch_order_by_client_id("cid_algo", "BTC/USDT:USDT"))
    assert algo_hit is not None and algo_hit.id == "OKX-ALGO-1"
    okx_miss = _run(okx.fetch_order_by_client_id("cid_none", "BTC/USDT:USDT"))
    assert okx_miss is None


# --------------------------------------------------------------------------- #
# P0-09: Binance Algo 异常上抛、OKX 现货杠杆 tdMode、现货不传 reduceOnly、Binance 现货止损
# --------------------------------------------------------------------------- #

def test_p0_09_binance_fetch_open_orders_raises_on_algo_error(monkeypatch):
    adapter, cli = _make_binance(monkeypatch)
    cli.open_orders_response = []
    cli.algo_open_orders_exc = RuntimeError("algo endpoint 500")
    with pytest.raises(GridExchangeError):
        _run(adapter.fetch_open_orders("BTC/USDT:USDT"))


def test_p0_09_spot_margin_tdmode_and_reduce_only_guard(monkeypatch):
    # OKX 现货杠杆 create_market_order 必须带 tdMode=isolated 且不带 reduceOnly
    okx_margin, okx_cli = _make_okx(monkeypatch, symbol="BTC/USDT", margin_mode=MarginMode.ISOLATED)
    _run(okx_margin.create_market_order("BTC/USDT", Side.SELL, Decimal("0.01"), reduce_only=True, client_id="cidp009okxmkt"))
    call = [c for c in okx_cli.calls if c[0] == "create_order"][-1]
    assert call[6]["tdMode"] == "isolated"
    assert "reduceOnly" not in call[6]

    # OKX 现货止损不传 reduceOnly
    _run(okx_margin.create_stop_market_order("BTC/USDT", Side.SELL, Decimal("0.01"), Decimal("49000"), reduce_only=True, client_id="cidp009okxsm"))
    stop_call = [c for c in okx_cli.calls if c[0] == "create_order"][-1]
    assert "reduceOnly" not in stop_call[6]

    # Binance 现货 create_stop_market_order 抛 GridNotSupported
    bn_spot, bn_cli = _make_binance(monkeypatch, symbol="BTC/USDT", margin_mode=MarginMode.SPOT)
    with pytest.raises(GridNotSupported):
        _run(bn_spot.create_stop_market_order("BTC/USDT", Side.SELL, Decimal("0.01"), Decimal("49000"), client_id="cidp009bnsm"))

    # Binance 现货 create_stop_limit_order 走 STOP_LOSS_LIMIT 且不带 reduceOnly
    _run(
        bn_spot.create_stop_limit_order(
            "BTC/USDT", Side.SELL, Decimal("0.01"), Decimal("48900"), Decimal("49000"), reduce_only=True, client_id="cidp009bnsl"
        )
    )
    sl_call = [c for c in bn_cli.calls if c[0] == "create_order"][-1]
    assert sl_call[2] == "STOP_LOSS_LIMIT"
    assert "reduceOnly" not in sl_call[6]

    # Binance 现货 create_market_order 不带 reduceOnly
    _run(bn_spot.create_market_order("BTC/USDT", Side.SELL, Decimal("0.01"), reduce_only=True, client_id="cidp009bnmkt"))
    mkt_call = [c for c in bn_cli.calls if c[0] == "create_order"][-1]
    assert "reduceOnly" not in mkt_call[6]


# --------------------------------------------------------------------------- #
# P0-11: 统一日志脱敏 + 密钥脚本权限与防注入加固
# --------------------------------------------------------------------------- #

def test_p0_11_log_scrubber_covers_binance_okx_telegram_and_literals(monkeypatch):
    adapter, _ = _make_binance(monkeypatch)
    ccxt_logger = logging.getLogger("ccxt.base.exchange")
    scrubber = getattr(ccxt_logger, "_gridbot_secret_scrubber", None)
    assert isinstance(scrubber, _CcxtSecretLogScrubber)

    raw_msg = (
        "Headers: {'OK-ACCESS-KEY': 'okxkey1', 'OK-ACCESS-SIGN': 'okxsign2', "
        "'OK-ACCESS-PASSPHRASE': 'okxpass3', 'X-MBX-APIKEY': 'bnkey4'} "
        "URL: https://fapi.binance.com/fapi/v1/order?symbol=BTCUSDT&signature=abcdef1234567890 "
        "TG: https://api.telegram.org/bot123456789:AAHxyz_SecretToken123/sendMessage "
        "Literal: BN_SEC_SECRET_99999"
    )
    record = logging.LogRecord("ccxt.base.exchange", logging.DEBUG, __file__, 1, raw_msg, (), None)
    assert scrubber.filter(record) is True
    out = record.getMessage()
    for secret_val in (
        "okxkey1",
        "okxsign2",
        "okxpass3",
        "bnkey4",
        "abcdef1234567890",
        "123456789:AAHxyz_SecretToken123",
        "BN_SEC_SECRET_99999",
    ):
        assert secret_val not in out


def _load_script_module(script_rel_path: str, module_name: str):
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / script_rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p0_11_set_binance_secrets_hardening(tmp_path: Path):
    mod = _load_script_module("scripts/set_binance_secrets.py", "test_set_binance_secrets")
    env_file = tmp_path / ".env"

    mod._upsert_dotenv(env_file, {"BINANCE_API_KEY": "mykey", "BINANCE_API_SECRET": "mysec"})
    assert env_file.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert "BINANCE_API_KEY=mykey" in env_file.read_text(encoding="utf-8")

    # 非法变量名（含 = 或小写）必须拒绝
    with pytest.raises(ValueError):
        mod._upsert_dotenv(env_file, {"bad=key": "val"})
    with pytest.raises(ValueError):
        mod._upsert_dotenv(env_file, {"lower_key": "val"})

    # 换行注入必须拒绝
    with pytest.raises(ValueError):
        mod._upsert_dotenv(env_file, {"BINANCE_API_KEY": "abc\nINJECTED=1"})
    with pytest.raises(ValueError):
        mod._upsert_dotenv(env_file, {"BINANCE_API_KEY": "abc\rINJECTED=1"})

    assert mod.MAX_BODY_BYTES == 64 * 1024


# --------------------------------------------------------------------------- #
# P1-01 & P1-04: 有界 LRU 缓存、时间同步/timeout、OKX 去重/TIF/fallback/NotSupported、parse_order_result、close
# --------------------------------------------------------------------------- #

def test_p1_01_bounded_order_cache_lru():
    cache = BoundedOrderCache(maxsize=3)
    for i in range(5):
        cache.put(
            str(i),
            OrderResult(
                id=str(i),
                client_id=None,
                status=OrderStatus.OPEN,
                side=Side.BUY,
                price=Decimal("100"),
                amount=Decimal("1"),
                filled=Decimal("0"),
                remaining=Decimal("1"),
            ),
        )
    assert len(cache) == 3
    assert "0" not in cache and "1" not in cache
    assert "2" in cache and "3" in cache and "4" in cache


def test_p1_04_ccxt_time_sync_timeout_and_okx_params(monkeypatch):
    bn, bn_cli = _make_binance(monkeypatch, recv_window_ms=7000, timeout_ms=15000)
    assert bn_cli.options["adjustForTimeDifference"] is True
    assert bn_cli.options["recvWindow"] == 7000
    assert bn_cli.config["timeout"] == 15000

    okx, okx_cli = _make_okx(monkeypatch, recv_window_ms=6000, timeout_ms=12000, fallback="limit")
    assert okx_cli.options["adjustForTimeDifference"] is True
    assert okx_cli.options["recvWindow"] == 6000
    assert okx_cli.config["timeout"] == 12000

    # OKX 尊重 req.time_in_force=IOC
    _run(
        okx.create_order(
            OrderRequest(
                symbol="BTC/USDT:USDT",
                side=Side.BUY,
                qty=Decimal("1"),
                price=Decimal("60000"),
                post_only=False,
                time_in_force="IOC",
                client_id="cidp104ioc",
            )
        )
    )
    ioc_call = [c for c in okx_cli.calls if c[0] == "create_order"][-1]
    assert ioc_call[6]["ordType"] == "ioc"

    # OKX 尊重 req.fallback="none"（即使适配器默认 fallback="limit"）
    async def reject_post_only(*args, **kwargs):
        raise _FakeCcxtOrderImmediatelyFillable("post only rejected")

    okx_cli.create_order_fn = reject_post_only
    with pytest.raises(GridOrderRejected):
        _run(
            okx.create_order(
                OrderRequest(
                    symbol="BTC/USDT:USDT",
                    side=Side.BUY,
                    qty=Decimal("1"),
                    price=Decimal("60000"),
                    post_only=True,
                    fallback="none",
                    client_id="cidp104fbnone",
                )
            )
        )

    # OKX fetch_open_orders 去重
    okx_cli.open_orders_response = [
        {"id": "DUP-1", "symbol": "BTC/USDT:USDT", "status": "open", "side": "buy", "amount": "1", "filled": "0"},
    ]
    okx_cli.algo_open_orders_response = [
        {"id": "DUP-1", "symbol": "BTC/USDT:USDT", "status": "open", "side": "buy", "amount": "1", "filled": "0"},
        {"id": "ALGO-2", "symbol": "BTC/USDT:USDT", "status": "open", "side": "sell", "amount": "1", "filled": "0"},
    ]
    open_orders = _run(okx.fetch_open_orders("BTC/USDT:USDT"))
    assert [o.id for o in open_orders] == ["DUP-1", "ALGO-2"]

    # OKX fetch_borrow_interest 捕获 NotSupported 不崩溃
    okx_spot, okx_spot_cli = _make_okx(monkeypatch, symbol="BTC/USDT", margin_mode=MarginMode.ISOLATED)
    okx_spot_cli.borrow_interest_exc = _FakeCcxtNotSupported("not supported")
    assert _run(okx_spot.fetch_borrow_interest("BTC/USDT")) == []


def test_p1_04_parse_order_result_watch_orders_and_close(monkeypatch):
    # parse_order_result 非 create_* 操作时，未知状态 + sCode=="0" 不再误判为 OPEN
    res = parse_order_result(
        {"id": "1", "side": "buy", "status": None, "amount": "1", "info": {"sCode": "0"}},
        exchange="okx",
        operation="fetch_order",
    )
    assert res.status is OrderStatus.UNKNOWN

    # watch_orders 缺 side 且无缓存时抛 GridExchangeError，不再默认 Side.BUY
    bn, bn_cli = _make_binance(monkeypatch)
    bn.supports_ws_flag = True
    monkeypatch.setattr(bn, "supports_ws", lambda: True)
    bn_cli.watch_orders_response = [{"id": "NO-SIDE-1", "status": "open", "amount": "1"}]
    with pytest.raises(GridExchangeError):
        _run(bn.watch_orders("BTC/USDT:USDT"))

    # close() 不抛异常且清空缓存
    bn_cli.close_exc = RuntimeError("socket already closed")
    bn._cache_order(
        OrderResult(
            id="C1",
            client_id=None,
            status=OrderStatus.OPEN,
            side=Side.BUY,
            price=Decimal("100"),
            amount=Decimal("1"),
            filled=Decimal("0"),
            remaining=Decimal("1"),
        )
    )
    _run(bn.close())
    assert len(bn._order_cache) == 0
    assert len(bn._precision_cache) == 0


# --------------------------------------------------------------------------- #
# P2-01: OrderRequest/OrderResult 扩展字段、market_precision fail-closed、GridSpec 兼容导出
# --------------------------------------------------------------------------- #

def test_p2_01_models_and_strict_precision_fail_closed(monkeypatch):
    assert GridSpec is GridSpecDirect

    req = OrderRequest(
        symbol="BTC/USDT:USDT",
        side=Side.SELL,
        qty=Decimal("1"),
        price=Decimal("49000"),
        order_type="stop_limit",
        stop_price=Decimal("49500"),
    )
    assert req.order_type == "stop_limit"
    assert req.stop_price == Decimal("49500")

    res = parse_order_result(
        {
            "id": "O-201",
            "symbol": "BTC/USDT:USDT",
            "type": "limit",
            "timeInForce": "GTC",
            "reduceOnly": True,
            "side": "sell",
            "status": "open",
            "price": "50000",
            "amount": "1",
            "filled": "0",
        },
        exchange="binance",
        operation="fetch_order",
    )
    assert res.symbol == "BTC/USDT:USDT"
    assert res.order_type == "limit"
    assert res.time_in_force == "GTC"
    assert res.reduce_only is True
    assert res.raw["id"] == "O-201"

    # market_precision 缺失步长时默认 fail-closed 抛 GridExchangeError
    broken_markets = {
        "BROKEN/USDT": {
            "id": "BROKENUSDT",
            "symbol": "BROKEN/USDT",
            "precision": {"amount": None, "price": 0.01},
            "limits": {},
        }
    }
    bn, _ = _make_binance(monkeypatch, symbol="BROKEN/USDT", margin_mode=MarginMode.SPOT, markets=broken_markets)
    with pytest.raises(GridExchangeError):
        _run(bn.market_precision("BROKEN/USDT"))

    # 显式 strict_precision=False 时允许回退
    prec = _run(bn.market_precision("BROKEN/USDT", strict_precision=False))
    assert prec.amount_step == Decimal("0.00000001")


# --------------------------------------------------------------------------- #
# Review 1 修复回归：R1-MAJOR-1 / R1-MAJOR-2 / R1-MAJOR-4 / R1-MINOR-3
# --------------------------------------------------------------------------- #

def test_r1_major_1_fetch_order_quiet_fail_closed_binance_and_okx(monkeypatch):
    # Binance: cancel_order 遇 OrderNotFound 后，_fetch_order_quiet 遇到超时/限频/网络/认证错误必须上抛，不得合成 CANCELED
    bn, bn_cli = _make_binance(monkeypatch)

    async def cancel_not_found(order_id, symbol, params):
        raise _FakeCcxtOrderNotFound("-2011 Unknown order sent")

    bn_cli.cancel_order_fn = cancel_not_found

    for exc_factory, expected_err in (
        (lambda: _FakeCcxtRequestTimeout("read timed out"), GridNetworkTimeoutError),
        (lambda: _FakeCcxtRateLimitExceeded("429 too many requests"), GridRateLimitError),
        (lambda: _FakeCcxtNetworkError("connection reset"), GridTemporaryNetworkError),
        (lambda: _FakeCcxtAuthenticationError("invalid api key"), GridAuthError),
    ):
        async def fetch_fails(order_id, symbol, params, _f=exc_factory):
            raise _f()

        bn_cli.fetch_order_fn = fetch_fails
        with pytest.raises(expected_err):
            _run(bn.cancel_order("ORD-TIMEOUT", "BTC/USDT:USDT"))

    # AUD-EX-P0-02: cancel_order 与 fetch_order 均返回 OrderNotFound 时，严禁伪造 CANCELED，必须上抛 GridOrderNotFoundError
    async def fetch_not_found(order_id, symbol, params):
        raise _FakeCcxtOrderNotFound("-2013 Order does not exist")

    monkeypatch.setattr(asyncio, "sleep", lambda *_a, **_kw: _noop_coro())
    bn_cli.fetch_order_fn = fetch_not_found
    with pytest.raises(GridOrderNotFoundError):
        _run(bn.cancel_order("ORD-GONE", "BTC/USDT:USDT"))

    # OKX: 同样 fail-closed，且 trigger 回退遇非 NotFound 异常必须保留原异常上抛
    okx, okx_cli = _make_okx(monkeypatch)
    okx_cli.cancel_order_fn = cancel_not_found

    for exc_factory, expected_err in (
        (lambda: _FakeCcxtRequestTimeout("timeout"), GridNetworkTimeoutError),
        (lambda: _FakeCcxtRateLimitExceeded("50011 rate limit"), GridRateLimitError),
        (lambda: _FakeCcxtNetworkError("network down"), GridTemporaryNetworkError),
        (lambda: _FakeCcxtAuthenticationError("auth failed"), GridAuthError),
    ):
        async def okx_fetch_fails(order_id, symbol, params, _f=exc_factory):
            raise _f()

        okx_cli.fetch_order_fn = okx_fetch_fails
        with pytest.raises(expected_err):
            _run(okx.cancel_order("OKX-TIMEOUT", "BTC/USDT:USDT"))

    # OKX 普通单报 NotFound、条件单回退报 Timeout -> 必须上抛 GridNetworkTimeoutError
    async def okx_normal_nf_trigger_timeout(order_id, symbol, params):
        if params.get("trigger"):
            raise _FakeCcxtRequestTimeout("algo timeout")
        raise _FakeCcxtOrderNotFound("51603 order does not exist")

    okx_cli.fetch_order_fn = okx_normal_nf_trigger_timeout
    with pytest.raises(GridNetworkTimeoutError):
        _run(okx.cancel_order("OKX-TRIG-TO", "BTC/USDT:USDT"))

    # AUD-EX-P0-02: OKX cancel_order 与 fetch_order 均报 OrderNotFound 时，严禁伪造 CANCELED，必须上抛 GridOrderNotFoundError
    async def okx_both_nf(order_id, symbol, params):
        raise _FakeCcxtOrderNotFound("51603 order does not exist")

    okx_cli.fetch_order_fn = okx_both_nf
    with pytest.raises(GridOrderNotFoundError):
        _run(okx.cancel_order("OKX-GONE", "BTC/USDT:USDT"))


async def _noop_coro():
    return None


def test_r1_major_2_dual_layer_rate_limiter_wired_into_binance_and_okx(monkeypatch):
    from exexec.exchanges import DualLayerRateLimiter

    now = [100.0]
    limiter = DualLayerRateLimiter(
        ip_capacity=100.0,
        ip_refill_per_sec=10.0,
        account_order_capacity=20.0,
        account_order_refill_per_sec=5.0,
        clock=lambda: now[0],
    )

    # Binance 接入限流器 + 响应头 X-MBX-USED-WEIGHT-1M 回馈
    bn, bn_cli = _make_binance(monkeypatch)
    bn._rate_limiter = limiter
    bn.account_id = "bn_acc1"
    bn.egress_ip = "10.0.0.1"

    ip_bucket = limiter.get_ip_bucket("binance", "10.0.0.1")
    acc_bucket = limiter.get_account_bucket("bn_acc1")

    # REST 读请求仅消耗 IP 权重桶，不消耗账号下单桶
    _run(bn.fetch_ticker("BTC/USDT:USDT"))
    _run(bn.fetch_balance())
    assert ip_bucket.available_tokens == pytest.approx(98.0)
    assert acc_bucket.available_tokens == pytest.approx(20.0)

    # 四类下单方法均消耗 IP 权重桶 + 账号下单桶
    _run(
        bn.create_order(
            OrderRequest(symbol="BTC/USDT:USDT", side=Side.BUY, qty=Decimal("1"), price=Decimal("60000"), client_id="cidr1bn1")
        )
    )
    _run(bn.create_stop_market_order("BTC/USDT:USDT", Side.SELL, Decimal("1"), Decimal("58000"), client_id="cidr1bn2"))
    _run(bn.create_stop_limit_order("BTC/USDT:USDT", Side.SELL, Decimal("1"), Decimal("57900"), Decimal("58000"), client_id="cidr1bn3"))
    _run(bn.create_market_order("BTC/USDT:USDT", Side.SELL, Decimal("1"), client_id="cidr1bn4"))
    assert ip_bucket.available_tokens == pytest.approx(94.0)
    assert acc_bucket.available_tokens == pytest.approx(16.0)

    # Binance 响应头 X-MBX-USED-WEIGHT-1M 触发动态降速
    base_refill = ip_bucket.refill_per_sec
    bn_cli.last_response_headers = {"X-MBX-USED-WEIGHT-1M": "1140"}
    _run(bn.fetch_ticker("BTC/USDT:USDT"))
    assert ip_bucket.refill_per_sec < base_refill

    # OKX 同样接入限流器（REST 读扣 IP 桶，四类下单扣 IP 桶 + 账号桶）
    okx, _ = _make_okx(monkeypatch)
    okx._rate_limiter = limiter
    okx.account_id = "okx_acc1"
    okx.egress_ip = "10.0.0.2"
    okx_ip = limiter.get_ip_bucket("okx", "10.0.0.2")
    okx_acc = limiter.get_account_bucket("okx_acc1")

    _run(okx.fetch_ticker("BTC/USDT:USDT"))
    assert okx_ip.available_tokens == pytest.approx(99.0)
    assert okx_acc.available_tokens == pytest.approx(20.0)

    _run(
        okx.create_order(
            OrderRequest(symbol="BTC/USDT:USDT", side=Side.BUY, qty=Decimal("1"), price=Decimal("60000"), client_id="cidr1okx1")
        )
    )
    _run(okx.create_stop_market_order("BTC/USDT:USDT", Side.SELL, Decimal("1"), Decimal("58000"), client_id="cidr1okx2"))
    _run(okx.create_stop_limit_order("BTC/USDT:USDT", Side.SELL, Decimal("1"), Decimal("57900"), Decimal("58000"), client_id="cidr1okx3"))
    _run(okx.create_market_order("BTC/USDT:USDT", Side.SELL, Decimal("1"), client_id="cidr1okx4"))
    # AUD-EX-P1-04: 实盘 OKX post-only 下单后执行异步撤单复查（fetch_order 普通+条件各扣 1 IP 权重），95 - 2 = 93
    assert okx_ip.available_tokens == pytest.approx(93.0)
    assert okx_acc.available_tokens == pytest.approx(16.0)


def test_r1_major_4_fetch_my_trades_passes_limit_param(monkeypatch):
    import inspect

    sig = inspect.signature(ExchangeAdapter.fetch_my_trades)
    assert "limit" in sig.parameters
    assert sig.parameters["limit"].default is None

    bn, bn_cli = _make_binance(monkeypatch)
    bn_cli.trades_response = [
        {
            "id": "T-BN-1",
            "order": "O-1",
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "price": "60000",
            "amount": "1",
            "timestamp": 1700000000100,
        }
    ]
    bn_fills = _run(bn.fetch_my_trades("BTC/USDT:USDT", since=1700000000000, limit=50))
    assert len(bn_fills) == 1 and bn_fills[0].trade_id == "T-BN-1"
    bn_call = [c for c in bn_cli.calls if c[0] == "fetch_my_trades"][-1]
    assert bn_call[1] == "BTC/USDT:USDT"
    assert bn_call[2] == 1700000000000
    assert bn_call[3] == 50

    okx, okx_cli = _make_okx(monkeypatch)
    okx_cli.trades_response = [
        {
            "id": "T-OKX-1",
            "order": "O-2",
            "symbol": "BTC/USDT:USDT",
            "side": "sell",
            "price": "60100",
            "amount": "1",
            "timestamp": 1700000000200,
        }
    ]
    okx_fills = _run(okx.fetch_my_trades("BTC/USDT:USDT", since=1700000000000, limit=25))
    assert len(okx_fills) == 1 and okx_fills[0].trade_id == "T-OKX-1"
    okx_call = [c for c in okx_cli.calls if c[0] == "fetch_my_trades"][-1]
    assert okx_call[1] == "BTC/USDT:USDT"
    assert okx_call[2] == 1700000000000
    assert okx_call[3] == 25


def test_r1_minor_3_okx_fetch_open_orders_raises_on_algo_error(monkeypatch, caplog):
    okx, okx_cli = _make_okx(monkeypatch)
    okx_cli.open_orders_response = [
        {"id": "NORM-1", "symbol": "BTC/USDT:USDT", "status": "open", "side": "buy", "amount": "1", "filled": "0"},
    ]
    okx_cli.algo_open_orders_exc = RuntimeError("okx algo endpoint 500")

    with caplog.at_level(logging.ERROR):
        with pytest.raises(GridExchangeError):
            _run(okx.fetch_open_orders("BTC/USDT:USDT"))
    assert any(r.levelno >= logging.ERROR and "Algo" in r.message for r in caplog.records)
