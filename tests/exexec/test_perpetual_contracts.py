# -*- coding: utf-8 -*-
"""永续/交割合约适配器离线测试（OKX & Binance）。"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any, Dict, List

import pytest

from exexec.config import (
    AccountConfig,
    BotConfig,
    ExchangeConfig,
    GridConfig,
    MarketConfig,
    OrderConfig,
    StateConfig,
    validate_config,
)
from exexec.exchanges import (
    BinanceAdapter,
    GridExchangeError,
    GridNotSupported,
    GridOrderRejected,
    OkxAdapter,
    Secrets,
    build_adapter,
)
from exexec.models import Direction, GridType, MarginMode, OrderRequest, Side


FAKE_SECRETS = Secrets(api_key="test-key", secret="test-secret", password="test-pass")


def _run(coro):
    return asyncio.run(coro)


def _make_cfg(
    exchange: str,
    symbol: str = "BTC/USDT:USDT",
    margin_mode: MarginMode = MarginMode.ISOLATED,
    leverage: int = 5,
    sandbox: bool = False,
) -> BotConfig:
    return BotConfig(
        exchange=ExchangeConfig(name=exchange, sandbox=sandbox),
        account=AccountConfig(
            api_key_env="KEY",
            secret_env="SEC",
            password_env="PASS" if exchange == "okx" else None,
        ),
        market=MarketConfig(symbol=symbol, margin_mode=margin_mode, leverage=leverage),
        grid=GridConfig(
            type=GridType.ARITHMETIC,
            bounds=[Decimal("60000"), Decimal("70000")],
            count=5,
            order_size_quote=Decimal("100"),
            direction=Direction.NEUTRAL,
        ),
        order=OrderConfig(prefer_post_only=True, fallback="limit"),
        state=StateConfig(path="state.db", event_log_path="events.jsonl"),
    )


class _FakeExchange:
    precisionMode = 4

    def __init__(self, market_data: Dict[str, Any]) -> None:
        self._markets = market_data
        self.calls: List[tuple] = []
        self.balance_response: Dict[str, Any] = {}
        self.positions_response: List[Dict[str, Any]] = []
        self.funding_response: Dict[str, Any] = {}
        self.set_margin_mode_exc: Any = None
        self.set_leverage_exc: Any = None
        self.set_position_mode_exc: Any = None
        self.pos_mode: str = "net_mode"

    def market(self, symbol: str) -> Dict[str, Any]:
        return self._markets[symbol]

    async def load_markets(self) -> Dict[str, Any]:
        return self._markets

    async def close(self) -> None:
        return None

    async def fetch_balance(self, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
        self.calls.append(("fetch_balance", dict(params or {})))
        return self.balance_response

    async def create_order(self, symbol: str, order_type: str, side: str,
                           amount: str, price: str, params: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append(("create_order", symbol, order_type, side, amount, price, dict(params)))
        return {
            "id": "ORD-PERP-1",
            "clientOrderId": params.get("clientOrderId"),
            "status": "open",
            "side": side,
            "price": price,
            "amount": amount,
            "filled": "0",
            "remaining": amount,
            "info": {"sCode": "0"},
        }

    async def set_margin_mode(self, mode: str, symbol: str,
                              params: Dict[str, Any] | None = None) -> Dict[str, Any]:
        self.calls.append(("set_margin_mode", mode, symbol, dict(params or {})))
        if self.set_margin_mode_exc is not None:
            raise self.set_margin_mode_exc
        return {"ok": True}

    async def set_leverage(self, leverage: int, symbol: str,
                           params: Dict[str, Any] | None = None) -> Dict[str, Any]:
        self.calls.append(("set_leverage", leverage, symbol, dict(params or {})))
        if self.set_leverage_exc is not None:
            raise self.set_leverage_exc
        return {"ok": True}

    async def set_position_mode(self, hedged: bool, symbol: str | None = None,
                                params: Dict[str, Any] | None = None) -> Dict[str, Any]:
        self.calls.append(("set_position_mode", hedged, symbol, dict(params or {})))
        if self.set_position_mode_exc is not None:
            raise self.set_position_mode_exc
        return {"ok": True}

    async def privateGetAccountConfig(self, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
        self.calls.append(("privateGetAccountConfig", dict(params or {})))
        return {"code": "0", "data": [{"posMode": self.pos_mode}]}

    async def fetch_positions(self, symbols: List[str] | None = None) -> List[Dict[str, Any]]:
        self.calls.append(("fetch_positions", symbols))
        return self.positions_response

    async def fetch_funding_rate(self, symbol: str) -> Dict[str, Any]:
        self.calls.append(("fetch_funding_rate", symbol))
        return self.funding_response


OKX_SWAP_MARKET = {
    "BTC/USDT:USDT": {
        "id": "BTC-USDT-SWAP",
        "symbol": "BTC/USDT:USDT",
        "swap": True,
        "future": False,
        "contract": True,
        "linear": True,
        "inverse": False,
        "contractSize": 0.01,
        "precision": {"amount": 1.0, "price": 0.1},
        "limits": {"amount": {"min": 1.0}, "cost": {"min": None}},
    }
}

BINANCE_SWAP_MARKET = {
    "BTC/USDT:USDT": {
        "id": "BTCUSDT",
        "symbol": "BTC/USDT:USDT",
        "swap": True,
        "future": False,
        "contract": True,
        "linear": True,
        "inverse": False,
        "contractSize": 1.0,
        "precision": {"amount": 0.001, "price": 0.1},
        "limits": {"amount": {"min": 0.001}, "cost": {"min": 5.0}},
    },
    "BTC/USD:BTC": {
        "id": "BTCUSD_PERP",
        "symbol": "BTC/USD:BTC",
        "swap": True,
        "future": False,
        "contract": True,
        "linear": False,
        "inverse": True,
        "contractSize": 100.0,
        "precision": {"amount": 1.0, "price": 0.1},
        "limits": {"amount": {"min": 1.0}, "cost": {"min": None}},
    },
}


def test_config_rejects_spot_margin_mode_for_contract_symbol():
    cfg = _make_cfg("okx", symbol="BTC/USDT:USDT", margin_mode=MarginMode.SPOT, leverage=1)
    errors = validate_config(cfg)
    assert any("market.margin_mode" in err and "不支持 spot" in err for err in errors)


def test_okx_swap_adapter_lifecycle_orders_positions_funding():
    cfg = _make_cfg("okx", symbol="BTC/USDT:USDT", margin_mode=MarginMode.ISOLATED, leverage=5)
    adapter = build_adapter(cfg, FAKE_SECRETS)
    assert isinstance(adapter, OkxAdapter)
    assert adapter._ex.options["defaultType"] == "swap"

    fake = _FakeExchange(OKX_SWAP_MARKET)
    fake.balance_response = {
        "USDT": {"free": 1000.0, "used": 100.0, "total": 1100.0},
        "info": {"data": [{"totalEq": "1100", "mgnRatio": "5.0", "details": []}]},
    }
    fake.positions_response = [
        {
            "symbol": "BTC/USDT:USDT",
            "side": "long",
            "contracts": 2,
            "contractSize": 0.01,
            "notional": 1300,
            "entryPrice": 65000,
            "markPrice": 65100,
            "liquidationPrice": 52000,
            "unrealizedPnl": 2.0,
            "leverage": 5,
            "marginMode": "isolated",
            "info": {"mgnRatio": "3.2"},
        }
    ]
    fake.funding_response = {
        "symbol": "BTC/USDT:USDT",
        "fundingRate": 0.0001,
        "nextFundingRate": 0.00012,
        "fundingTimestamp": 1700000000000,
        "markPrice": 65100,
        "indexPrice": 65090,
    }
    adapter._ex = fake
    _run(adapter.load_markets())

    _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 5))
    assert ("set_leverage", 5, "BTC/USDT:USDT", {"marginMode": "isolated", "lever": 5}) in fake.calls
    # 账户已是 net_mode：只校验，不得静默调用账户级 set_position_mode
    assert not [c for c in fake.calls if c[0] == "set_position_mode"]

    # 双向持仓模式：默认拒绝启动（不得静默改账户级设置）
    fake.pos_mode = "long_short_mode"
    with pytest.raises(GridExchangeError):
        _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 5))
    assert not [c for c in fake.calls if c[0] == "set_position_mode"]

    # 显式授权后才允许切换（P2-03：实例级 allow_position_mode_switch，不再读全局环境变量）
    adapter._allow_position_mode_switch = True
    try:
        fake.pos_mode = "long_short_mode"
        _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 5))
        assert ("set_position_mode", False, "BTC/USDT:USDT", {}) in fake.calls
    finally:
        adapter._allow_position_mode_switch = False
    fake.pos_mode = "net_mode"

    bal = _run(adapter.fetch_balance())
    assert ("fetch_balance", {"type": "swap"}) in fake.calls
    assert bal["USDT"].free == Decimal("1000")

    order = _run(
        adapter.create_order(
            OrderRequest(
                symbol="BTC/USDT:USDT",
                side=Side.SELL,
                qty=Decimal("2"),
                price=Decimal("66000"),
                post_only=True,
                client_id="gb12345678l1",
                margin=True,
                reduce_only=True,
            )
        )
    )
    assert order.id == "ORD-PERP-1"
    create_call = [c for c in fake.calls if c[0] == "create_order"][0]
    assert create_call[6]["tdMode"] == "isolated"
    assert create_call[6]["ordType"] == "post_only"
    assert create_call[6]["reduceOnly"] is True

    positions = _run(adapter.fetch_positions("BTC/USDT:USDT"))
    assert len(positions) == 1
    assert positions[0].liquidation_price == Decimal("52000")
    assert positions[0].margin_ratio == Decimal("320.0")

    margin_info = _run(adapter.fetch_margin_info("BTC/USDT:USDT"))
    assert margin_info.liquidation_price == Decimal("52000")
    assert margin_info.debt_base == Decimal("0")
    assert margin_info.debt_quote == Decimal("0")

    funding = _run(adapter.fetch_funding_rate("BTC/USDT:USDT"))
    assert funding.funding_rate == Decimal("0.0001")

    assert _run(adapter.fetch_borrow_interest("BTC/USDT:USDT")) == []
    with pytest.raises(GridNotSupported):
        _run(adapter.margin_borrow("USDT", Decimal("100"), "BTC/USDT:USDT"))


def test_binance_linear_and_inverse_contract_adapter():
    # 1. Linear USD-M perpetual with sandbox=True (testnet.binancefuture.com supports fapi)
    cfg = _make_cfg("binance", symbol="BTC/USDT:USDT", margin_mode=MarginMode.ISOLATED, leverage=10, sandbox=True)
    adapter = build_adapter(cfg, FAKE_SECRETS)
    assert isinstance(adapter, BinanceAdapter)
    assert adapter._ex.options["defaultType"] == "future"

    fake = _FakeExchange(BINANCE_SWAP_MARKET)
    fake.set_margin_mode_exc = Exception('binance {"code":-4046,"msg":"No need to change margin type."}')
    fake.set_position_mode_exc = Exception('binance {"code":-4059,"msg":"No need to change position side."}')
    fake.balance_response = {
        "USDT": {"free": 500.0, "used": 50.0, "total": 550.0},
        "info": {"totalMarginBalance": "550", "totalMaintMargin": "110"},
    }
    fake.positions_response = [
        {
            "symbol": "BTC/USDT:USDT",
            "side": "long",
            "contracts": 0.01,
            "contractSize": 1.0,
            "liquidationPrice": 48000,
            "marginMode": "isolated",
            "leverage": 10,
        }
    ]
    fake.funding_response = {
        "symbol": "BTC/USDT:USDT",
        "fundingRate": 0.00015,
        "fundingTimestamp": 1700000000000,
    }
    adapter._ex = fake
    _run(adapter.load_markets())

    # Sandbox + contract prepare_margin succeeds (swallowing -4046; P0-02 does not silently call set_position_mode)
    _run(adapter.prepare_margin("BTC/USDT:USDT", MarginMode.ISOLATED, 10))
    assert ("set_margin_mode", "isolated", "BTC/USDT:USDT", {}) in fake.calls
    assert ("set_leverage", 10, "BTC/USDT:USDT", {}) in fake.calls
    assert not [c for c in fake.calls if c[0] == "set_position_mode"]

    _run(adapter.fetch_balance())
    assert ("fetch_balance", {"type": "future"}) in fake.calls

    _run(
        adapter.create_order(
            OrderRequest(
                symbol="BTC/USDT:USDT",
                side=Side.BUY,
                qty=Decimal("0.01"),
                price=Decimal("65000"),
                post_only=True,
                client_id="gb12345678l2",
                margin=True,
            )
        )
    )
    create_call = [c for c in fake.calls if c[0] == "create_order"][0]
    assert "marginMode" not in create_call[6]
    assert create_call[6]["timeInForce"] == "GTX"

    margin_info = _run(adapter.fetch_margin_info("BTC/USDT:USDT"))
    assert margin_info.equity == Decimal("550")
    assert margin_info.margin_ratio == Decimal("500")
    assert margin_info.liquidation_price == Decimal("48000")

    funding = _run(adapter.fetch_funding_rate("BTC/USDT:USDT"))
    assert funding.funding_rate == Decimal("0.00015")

    assert _run(adapter.fetch_borrow_interest("BTC/USDT:USDT")) == []
    with pytest.raises(GridNotSupported):
        _run(adapter.margin_borrow("USDT", Decimal("100"), "BTC/USDT:USDT"))

    # 2. Inverse COIN-M perpetual selects defaultType="delivery"
    inv_cfg = _make_cfg("binance", symbol="BTC/USD:BTC", margin_mode=MarginMode.CROSS, leverage=3)
    inv_adapter = build_adapter(inv_cfg, FAKE_SECRETS)
    assert inv_adapter._ex.options["defaultType"] == "delivery"


def test_contract_margin_info_zero_maint_zero_values_and_coinm():
    # OKX: no open position (mgnRatio=""), positive equity -> healthy sentinel 999999
    okx_cfg = _make_cfg("okx", symbol="BTC/USDT:USDT", margin_mode=MarginMode.CROSS, leverage=5)
    okx_adapter = build_adapter(okx_cfg, FAKE_SECRETS)
    okx_fake = _FakeExchange(OKX_SWAP_MARKET)
    okx_fake.balance_response = {
        "USDT": {"free": 1000.0, "used": 0.0, "total": 1000.0},
        "info": {"data": [{"totalEq": "1000", "mgnRatio": "", "details": []}]},
    }
    okx_fake.positions_response = [
        {"symbol": "BTC/USDT:USDT", "side": "net", "contracts": 0, "unrealizedPnl": 0.0}
    ]
    okx_fake.funding_response = {"symbol": "BTC/USDT:USDT", "fundingRate": 0.0}
    okx_adapter._ex = okx_fake
    _run(okx_adapter.load_markets())

    mi_okx = _run(okx_adapter.fetch_margin_info("BTC/USDT:USDT"))
    assert mi_okx.margin_ratio == Decimal("999999")
    pos_okx = _run(okx_adapter.fetch_positions("BTC/USDT:USDT"))
    assert pos_okx[0].unrealized_pnl == Decimal("0.0")
    fr_okx = _run(okx_adapter.fetch_funding_rate("BTC/USDT:USDT"))
    assert fr_okx.funding_rate == Decimal("0.0")

    # Binance USD-M: no open position (totalMaintMargin="0"), positive equity -> 999999
    bn_cfg = _make_cfg("binance", symbol="BTC/USDT:USDT", margin_mode=MarginMode.CROSS, leverage=5)
    bn_adapter = build_adapter(bn_cfg, FAKE_SECRETS)
    bn_fake = _FakeExchange(BINANCE_SWAP_MARKET)
    bn_fake.balance_response = {
        "USDT": {"free": 500.0, "used": 0.0, "total": 500.0},
        "info": {"totalMarginBalance": "500", "totalMaintMargin": "0"},
    }
    bn_fake.positions_response = []
    bn_fake.funding_response = {"symbol": "BTC/USDT:USDT", "fundingRate": 0.0}
    bn_adapter._ex = bn_fake
    _run(bn_adapter.load_markets())

    mi_bn = _run(bn_adapter.fetch_margin_info("BTC/USDT:USDT"))
    assert mi_bn.margin_ratio == Decimal("999999")
    bn_fake.positions_response = [
        {"symbol": "BTC/USDT:USDT", "side": "long", "contracts": 0.1, "marginRatio": 0.05, "unrealizedPnl": 0.0}
    ]
    pos_bn = _run(bn_adapter.fetch_positions("BTC/USDT:USDT"))
    # Binance marginRatio=0.05 (maint/collateral) -> 2000% (equity/maint*100)
    assert pos_bn[0].margin_ratio == Decimal("2000")
    assert pos_bn[0].unrealized_pnl == Decimal("0.0")
    fr_bn = _run(bn_adapter.fetch_funding_rate("BTC/USDT:USDT"))
    assert fr_bn.funding_rate == Decimal("0.0")

    # Binance COIN-M (delivery): reads equity & maintMargin from info["assets"]
    inv_cfg = _make_cfg("binance", symbol="BTC/USD:BTC", margin_mode=MarginMode.CROSS, leverage=3)
    inv_adapter = build_adapter(inv_cfg, FAKE_SECRETS)
    inv_fake = _FakeExchange(BINANCE_SWAP_MARKET)
    inv_fake.balance_response = {
        "BTC": {"free": 1.0, "used": 0.5, "total": 1.5},
        "info": {"assets": [{"asset": "BTC", "marginBalance": "1.5", "maintMargin": "0.15"}]},
    }
    inv_adapter._ex = inv_fake
    _run(inv_adapter.load_markets())
    mi_inv = _run(inv_adapter.fetch_margin_info("BTC/USD:BTC"))
    assert mi_inv.equity == Decimal("1.5")
    assert mi_inv.margin_ratio == Decimal("1000")
