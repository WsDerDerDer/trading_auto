# -*- coding: utf-8 -*-
"""交易所适配层离线冒烟测试（**绝不联网**）。

覆盖范围（对应分发单里点名的断言，外加我从 ccxt 源码实测推导出的边界）：

* 用全零 UUID 假密钥构造 OKX / Binance 两个适配器，``has['createOrder']``
  与 ``has['fetchOpenOrders']`` 为真；
* OKX 适配器确实暴露
  ``private_post_account_quick_margin_borrow_repay``（以及 history 端点），
  且借/还最终打到这个原生端点上，而非 ccxt 的 ``borrow_isolated_margin`` 桩；
* ``quantize_to_step`` / ``floor_to_step`` / ``check_min_notional`` /
  ``make_client_id`` 的边界：Decimal 精度、tick 未对齐、float 拒绝、
  min_notional 拒绝、长度与字符集；
* ``Secrets`` 的 ``repr``/``str`` 掩码，以及异常消息里不出现密钥明文。

"不联网"的保证方式：所有会发请求的 ccxt 私有方法在测试里都被替换成记录
参数的假函数（或直接替换 ``fetch``）。适配器的 ``load_markets`` 也不调用，
而是手工注入 ``markets`` 并置 ``_markets_loaded = True``——这正是
``check`` 离线路径所依赖的"构造不联网"契约。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal, ROUND_DOWN

import pytest

import exexec.config as config
from exexec.exchanges import (
    BinanceAdapter,
    GridAuthError,
    GridExchangeError,
    GridNotSupported,
    GridOrderRejected,
    OkxAdapter,
    Secrets,
    build_adapter,
)
from exexec.exchanges.common import (
    CLIENT_ID_MAX_LEN,
    check_min_notional,
    ceil_to_step,
    floor_to_step,
    make_client_id,
    quantize_to_step,
    scrub_secrets,
    translate_error,
)
from exexec.models import (
    MarginMode,
    OrderRequest,
    OrderStatus,
    Side,
)

pytestmark = pytest.mark.offline

#: 全零 UUID —— 一眼就能看出是假密钥，且绝不会被误当成真实凭证。
FAKE_API_KEY = "00000000-0000-0000-0000-000000000000"
FAKE_SECRET = "00000000-0000-0000-0000-000000000000"
FAKE_PASSWORD = "00000000-0000-0000-0000-000000000000"

FAKE_SECRETS = Secrets(FAKE_API_KEY, FAKE_SECRET, FAKE_PASSWORD)

#: 手工注入的市场元数据（数值取自 CONTRACT.md §15 的实测记录）。
OKX_MARKET = {
    "id": "BTC-USDT",
    "symbol": "BTC/USDT",
    "base": "BTC",
    "quote": "USDT",
    "baseId": "BTC",
    "quoteId": "USDT",
    "type": "spot",
    "spot": True,
    "margin": True,
    "swap": False,
    "future": False,
    "option": False,
    "contract": False,
    "linear": None,
    "inverse": None,
    # 实测 OKX BTC/USDT：amount 1e-08、price 0.1、limits.cost.min = None
    "precision": {"amount": 1e-08, "price": 0.1},
    "limits": {"amount": {"min": 0.00001}, "price": {}, "cost": {"min": None}},
    "info": {"orderTypes": ["LIMIT", "LIMIT_MAKER", "MARKET"], "filters": []},
}

BINANCE_MARKET = {
    "id": "BTCUSDT",
    "symbol": "BTC/USDT",
    "base": "BTC",
    "quote": "USDT",
    "baseId": "BTC",
    "quoteId": "USDT",
    "type": "spot",
    "spot": True,
    "margin": True,
    "swap": False,
    "future": False,
    "option": False,
    "contract": False,
    "linear": None,
    "inverse": None,
    # 实测 Binance BTC/USDT：amount 1e-05、price 0.01、limits.cost.min = 5.0
    "precision": {"amount": 0.00001, "price": 0.01},
    "limits": {"amount": {"min": 0.00001}, "price": {}, "cost": {"min": 5.0}},
    "info": {"orderTypes": ["LIMIT", "LIMIT_MAKER", "MARKET"], "filters": []},
}


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #

def _exchange_cfg(name: str, mode: MarginMode = MarginMode.SPOT, sandbox: bool = False):
    """构造 ``ExchangeConfig`` 并把 ``margin_mode`` 挂上去。

    ``exexec.config.ExchangeConfig`` 的契约字段只有 ``name``/``sandbox``；
    保证金模式实际来自 ``BotConfig.market``。适配器两种都支持（见
    ``common.resolve_margin_mode``），这里用"挂在 exchange_cfg 上"的最直接形态。
    """
    cfg = config.ExchangeConfig(name=name, sandbox=sandbox)
    cfg.margin_mode = mode
    return cfg


def _offline_ready(adapter, market) -> None:
    """注入市场元数据，等价于已经 ``load_markets()``，但完全不联网。"""
    adapter._ex.markets = {market["symbol"]: market}
    adapter._ex.markets_by_id = {market["id"]: [market]}
    adapter._ex.currencies = {
        "BTC": {"id": "BTC", "code": "BTC"},
        "USDT": {"id": "USDT", "code": "USDT"},
    }
    adapter._markets_loaded = True


def _run(coro):
    """在独立事件循环里跑一段协程（每个测试自建 loop，避免跨 loop 复用连接）。"""
    return asyncio.run(coro)


def _close_all(*adapters) -> None:
    async def _shutdown():
        for adapter in adapters:
            await adapter.close()
    _run(_shutdown())


# --------------------------------------------------------------------------- #
# 0. 构造与能力：两个适配器都能离线构建
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "name, adapter_cls",
    [("okx", OkxAdapter), ("binance", BinanceAdapter)],
)
def test_build_adapter_constructs_offline(name, adapter_cls):
    """假密钥构造 + has 标志。构造与 close 都不产生网络 IO。"""
    adapter = build_adapter(_exchange_cfg(name), FAKE_SECRETS)
    try:
        assert isinstance(adapter, adapter_cls)
        assert adapter.id == name
        # 分发单点名要求的两条能力断言
        assert adapter._ex.has["createOrder"] is True
        assert adapter._ex.has["fetchOpenOrders"] is True
        assert adapter.margin_mode is MarginMode.SPOT
    finally:
        _close_all(adapter)


def test_build_adapter_rejects_unknown_exchange():
    with pytest.raises(ValueError, match="okx"):
        build_adapter(_exchange_cfg("kraken"), FAKE_SECRETS)


@pytest.mark.parametrize("name", ["okx", "binance"])
def test_margin_mode_selects_default_type(name):
    spot = build_adapter(_exchange_cfg(name, MarginMode.SPOT), FAKE_SECRETS)
    isolated = build_adapter(_exchange_cfg(name, MarginMode.ISOLATED), FAKE_SECRETS)
    cross = build_adapter(_exchange_cfg(name, MarginMode.CROSS), FAKE_SECRETS)
    try:
        assert spot._ex.options["defaultType"] == "spot"
        assert isolated._ex.options["defaultType"] == "margin"
        assert cross._ex.options["defaultType"] == "margin"
        assert isolated.margin_mode is MarginMode.ISOLATED
        assert cross.margin_mode is MarginMode.CROSS
    finally:
        _close_all(spot, isolated, cross)


@pytest.mark.parametrize("name", ["okx", "binance"])
def test_margin_mode_read_from_botconfig_market(name):
    """把完整 ``BotConfig`` 传给工厂时也能解析 ``market.margin_mode``/leverage。

    ``config.ExchangeConfig`` 按契约只有 ``name``/``sandbox``；保证金模式真正
    挂在 ``BotConfig.market`` 上，因此工厂必须接受整个 ``BotConfig``。
    """
    bot_cfg = config.BotConfig()
    bot_cfg.exchange = config.ExchangeConfig(name=name)
    bot_cfg.market = config.MarketConfig(symbol="BTC/USDT",
                                         margin_mode=MarginMode.CROSS, leverage=3)
    adapter = build_adapter(bot_cfg, FAKE_SECRETS)
    try:
        assert adapter.margin_mode is MarginMode.CROSS
        assert adapter._symbol == "BTC/USDT"
        assert adapter._leverage == 3
        assert adapter._ex.options["defaultType"] == "margin"
    finally:
        _close_all(adapter)


def test_okx_sandbox_sets_header_without_changing_rest_url():
    """实测：OKX 的 sandbox **不换 REST URL**，只加请求头 ``x-simulated-trading: 1``。

    注意 ccxt 的 ``okx.set_sandbox_mode`` 会把 ``urls['api']['ws']`` 换成
    ``wss://wspap.okx.com:443/ws/v5``（模拟盘 WS 网关），所以这里只断言
    **REST** 端点不变——那是 "sandbox 走 demo trading header" 的关键。
    """
    plain = build_adapter(_exchange_cfg("okx", sandbox=False), FAKE_SECRETS)
    sandboxed = build_adapter(_exchange_cfg("okx", sandbox=True), FAKE_SECRETS)
    try:
        assert "x-simulated-trading" not in plain._ex.headers
        assert sandboxed._ex.headers.get("x-simulated-trading") == "1"
        assert sandboxed._ex.options.get("sandboxMode") is True
        assert sandboxed._ex.urls["api"]["rest"] == plain._ex.urls["api"]["rest"]
    finally:
        _close_all(plain, sandboxed)


def test_binance_sandbox_switches_to_testnet():
    adapter = build_adapter(_exchange_cfg("binance", sandbox=True), FAKE_SECRETS)
    try:
        assert adapter._ex.urls["api"]["public"].startswith(
            "https://demo-api.binance.com"
        )
        assert adapter._ex.urls["api"]["fapiPublic"].startswith(
            "https://demo-fapi.binance.com"
        )
    finally:
        _close_all(adapter)


@pytest.mark.parametrize("name", ["okx", "binance"])
def test_supports_ws_is_sync_bool(name):
    adapter = build_adapter(_exchange_cfg(name), FAKE_SECRETS)
    try:
        flag = adapter.supports_ws()
        assert isinstance(flag, bool)
        assert adapter.supports_ws_flag is flag or isinstance(adapter.supports_ws_flag, bool)
    finally:
        _close_all(adapter)


# --------------------------------------------------------------------------- #
# 1. OKX 原生 quick-margin 能力（禁止 ccxt 桩函数）
# --------------------------------------------------------------------------- #

def test_okx_exposes_native_quick_margin_endpoints():
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    try:
        ex = adapter._ex
        assert hasattr(ex, "private_post_account_quick_margin_borrow_repay")
        assert hasattr(ex, "private_get_account_quick_margin_borrow_repay_history")
        assert callable(ex.private_post_account_quick_margin_borrow_repay)
        # ccxt 的 borrow_isolated_margin 在 OKX 上是 BaseExchange 的 NotSupported 桩
        import ccxt

        defining_class = next(
            cls.__name__ for cls in ccxt.okx.__mro__
            if "borrow_isolated_margin" in cls.__dict__
        )
        assert defining_class == "BaseExchange"
    finally:
        _close_all(adapter)


def test_okx_borrow_and_repay_hit_native_endpoint():
    """借/还必须打到 quick-margin 端点，且请求体是契约规定的四个字段。"""
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    calls = []

    async def fake_quick_margin(request):
        calls.append(dict(request))
        return {"code": "0", "data": [request], "msg": ""}

    async def forbidden_borrow_isolated_margin(*args, **kwargs):  # pragma: no cover
        raise AssertionError("不得调用 ccxt 的 borrow_isolated_margin 桩函数")

    adapter._ex.private_post_account_quick_margin_borrow_repay = fake_quick_margin
    adapter._ex.borrow_isolated_margin = forbidden_borrow_isolated_margin
    adapter._ex.repay_isolated_margin = forbidden_borrow_isolated_margin

    async def scenario():
        await adapter.margin_borrow("USDT", Decimal("12.5"), "BTC/USDT")
        await adapter.margin_repay("USDT", Decimal("5"), "BTC/USDT")
        # 非正数必须 no-op
        await adapter.margin_borrow("USDT", Decimal("0"), "BTC/USDT")
        await adapter.margin_repay("USDT", Decimal("-1"), "BTC/USDT")

    try:
        _run(scenario())
    finally:
        _close_all(adapter)

    assert len(calls) == 2, f"amount<=0 不应发起请求，实际 {len(calls)} 次"
    assert calls[0] == {
        "instId": "BTC-USDT",
        "ccy": "USDT",
        "side": "borrow",
        "amt": "12.5",
    }
    assert calls[1]["side"] == "repay"
    assert calls[1]["amt"] == "5"
    assert calls[1]["instId"] == "BTC-USDT"


def test_okx_borrow_surfaces_exchange_error():
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)

    async def failing(request):
        return {"code": "1", "data": [{"sCode": "51008", "sMsg": "insufficient balance"}],
                "msg": ""}

    adapter._ex.private_post_account_quick_margin_borrow_repay = failing
    try:
        with pytest.raises(GridExchangeError) as info:
            _run(adapter.margin_borrow("USDT", Decimal("1"), "BTC/USDT"))
        assert info.value.payload["sCode"] == "51008"
        assert FAKE_SECRET not in str(info.value)
    finally:
        _close_all(adapter)


def test_okx_interest_history_uses_native_history_endpoint():
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    requests = []

    async def fake_history(request):
        requests.append(dict(request))
        return {
            "code": "0",
            "data": [
                {"instId": "BTC-USDT", "ccy": "USDT", "side": "borrow", "amt": "10",
                 "interest": "0.01", "interestRate": "0.0001", "ts": "1700000000000"},
                # 这条没有 interest 字段：必须被跳过，不能拿 amt 冒充利息
                {"instId": "BTC-USDT", "ccy": "USDT", "side": "borrow", "amt": "10"},
            ],
            "msg": "",
        }

    adapter._ex.private_get_account_quick_margin_borrow_repay_history = fake_history
    try:
        records = _run(adapter.fetch_borrow_interest("BTC/USDT"))
    finally:
        _close_all(adapter)

    assert [r.amount for r in records] == [Decimal("0.01")]
    assert records[0].currency == "USDT"
    assert records[0].timestamp == 1700000000000
    # 两个币种各查一次（base + quote），参数是契约要求的 instId + ccy
    assert {r["ccy"] for r in requests} == {"BTC", "USDT"}
    assert all(r["instId"] == "BTC-USDT" for r in requests)


def test_okx_prepare_margin_single_set_leverage_call():
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    captured = []

    async def fake_set_leverage(leverage, symbol=None, params=None):
        captured.append((leverage, symbol, dict(params or {})))
        return {"code": "0", "data": []}

    adapter._ex.set_leverage = fake_set_leverage

    async def scenario():
        await adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 3)
        # SPOT 必须直接返回，不调任何设置接口
        await adapter.prepare_margin("BTC/USDT", MarginMode.SPOT, 3)

    try:
        _run(scenario())
    finally:
        _close_all(adapter)

    assert captured == [(3, "BTC/USDT", {"marginMode": "isolated", "lever": 3})]


def test_okx_prepare_margin_noop_is_idempotent():
    """交易所报"无需修改"一类消息时视为成功。"""
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    import ccxt

    async def already_set(*args, **kwargs):
        raise ccxt.ExchangeError("okx Leverage not modified")

    adapter._ex.set_leverage = already_set
    try:
        _run(adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 3))
    finally:
        _close_all(adapter)


# --------------------------------------------------------------------------- #
# 2. OKX 下单：tdMode / post_only / 量化
# --------------------------------------------------------------------------- #

def test_okx_create_order_spot_uses_cash_tdmode_and_post_only():
    adapter = build_adapter(_exchange_cfg("okx"), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    captured = {}

    async def fake_batch(request):
        captured["request"] = request
        # OKX 下单响应只有 clOrdId/ordId/sCode/sMsg（实测）
        return {"code": "1", "data": [{"clOrdId": "gb-test-1", "ordId": "777",
                                       "sCode": "0", "sMsg": ""}], "msg": ""}

    adapter._ex.privatePostTradeBatchOrders = fake_batch
    req = OrderRequest(
        symbol="BTC/USDT",
        side=Side.BUY,
        qty=Decimal("0.001234567"),
        price=Decimal("50000.05"),
        post_only=True,
        client_id="gb-test-1",
        margin=False,
    )
    try:
        result = _run(adapter.create_order(req))
    finally:
        _close_all(adapter)

    body = captured["request"][0]
    assert body["tdMode"] == "cash"
    assert body["ordType"] == "post_only"
    assert body["clOrdId"] == "gb-test-1"
    assert body["instId"] == "BTC-USDT"
    # 数量 floor 到 1e-08，买单价格按 P1-06 向下舍入到 0.1
    assert body["sz"] == "0.00123456"
    assert body["px"] == "50000"
    assert result.id == "777"
    assert result.status is OrderStatus.OPEN
    assert result.client_id == "gb-test-1"
    assert result.amount == Decimal("0.00123456")


def test_okx_create_order_margin_requires_tdmode():
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    captured = {}

    async def fake_batch(request):
        captured["request"] = request
        return {"code": "1", "data": [{"clOrdId": "gb-m", "ordId": "888",
                                       "sCode": "0", "sMsg": ""}], "msg": ""}

    adapter._ex.privatePostTradeBatchOrders = fake_batch
    req = OrderRequest(
        symbol="BTC/USDT",
        side=Side.SELL,
        qty=Decimal("0.001"),
        price=Decimal("51000"),
        post_only=True,
        client_id="gb-m",
        margin=True,
    )
    try:
        _run(adapter.create_order(req))
    finally:
        _close_all(adapter)

    body = captured["request"][0]
    assert body["tdMode"] == "isolated"
    assert body["ordType"] == "post_only"


def test_okx_post_only_rejection_falls_back_to_limit():
    """maker 被拒 -> 先抛 GridOrderRejected(reason=post_only)，再回退普通限价。"""
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    seen = []
    import ccxt

    async def fake_batch(request):
        seen.append(dict(request[0]))
        if request[0].get("ordType") == "post_only":
            raise ccxt.OrderImmediatelyFillable(
                "Order would immediately match and take."
            )
        return {"code": "1", "data": [{"clOrdId": "gb-f", "ordId": "999",
                                       "sCode": "0", "sMsg": ""}], "msg": ""}

    adapter._ex.privatePostTradeBatchOrders = fake_batch
    req = OrderRequest(
        symbol="BTC/USDT",
        side=Side.BUY,
        qty=Decimal("0.001"),
        price=Decimal("50000"),
        post_only=True,
        client_id="gb-f",
        margin=True,
    )
    try:
        result = _run(adapter.create_order(req))
    finally:
        _close_all(adapter)

    assert len(seen) == 2
    assert seen[0]["ordType"] == "post_only"
    # 回退后是普通 limit（ccxt 会显式写 ordType='limit'），绝不能还是 post_only
    assert seen[1].get("ordType") != "post_only"
    assert seen[1]["tdMode"] == "isolated"
    assert result.id == "999"


def test_okx_post_only_rejection_without_fallback_raises():
    """``order.fallback == "none"`` 时不得自行回退，必须把 maker 被拒上抛。"""
    cfg = _exchange_cfg("okx", MarginMode.ISOLATED)
    cfg.order = config.OrderConfig(fallback="none")
    adapter = build_adapter(cfg, FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    attempts = []
    import ccxt

    async def fake_batch(request):
        attempts.append(dict(request[0]))
        raise ccxt.OrderImmediatelyFillable("post only would take")

    adapter._ex.privatePostTradeBatchOrders = fake_batch
    req = OrderRequest(
        symbol="BTC/USDT", side=Side.BUY, qty=Decimal("0.001"),
        price=Decimal("50000"), post_only=True, client_id="gb-n", margin=True,
    )
    try:
        with pytest.raises(GridOrderRejected) as info:
            _run(adapter.create_order(req))
    finally:
        _close_all(adapter)

    assert info.value.payload["reason"] == "post_only"
    assert len(attempts) == 1


def test_okx_create_order_quantizes_unadjusted_tick():
    """未对齐的 tick 必须在适配器里再量化一次（不变量 2）。"""
    adapter = build_adapter(_exchange_cfg("okx"), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    captured = {}

    async def fake_batch(request):
        captured["request"] = request
        return {"code": "1", "data": [{"ordId": "1", "sCode": "0", "sMsg": ""}], "msg": ""}

    adapter._ex.privatePostTradeBatchOrders = fake_batch
    req = OrderRequest(
        symbol="BTC/USDT", side=Side.BUY, qty=Decimal("0.000019999"),
        price=Decimal("50000.07"), post_only=False, client_id="gb-quantize-1",
    )
    try:
        _run(adapter.create_order(req))
    finally:
        _close_all(adapter)

    body = captured["request"][0]
    assert body["px"] == "50000"        # P1-06: 买单 0.1 tick 向下舍入
    assert body["sz"] == "0.00001999"   # 1e-08 step 向下取整（不是 0.00002）
    assert body["tdMode"] == "cash"


# --------------------------------------------------------------------------- #
# 3. Binance 下单：GTX / 逐仓参数 / 回退
# --------------------------------------------------------------------------- #

def test_binance_create_order_post_only_uses_gtx():
    adapter = build_adapter(_exchange_cfg("binance"), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    captured = {}

    async def fake_spot(request):
        captured["request"] = request
        return {
            "symbol": "BTCUSDT", "orderId": 11, "clientOrderId": request.get("newClientOrderId"),
            "transactTime": 1, "price": request["price"], "origQty": request["quantity"],
            "executedQty": "0", "status": "NEW", "type": "LIMIT", "side": "BUY",
        }

    adapter._ex.privatePostOrder = fake_spot
    req = OrderRequest(
        symbol="BTC/USDT", side=Side.BUY, qty=Decimal("0.001234567"),
        price=Decimal("50000.055"), post_only=True, client_id="gb-b1",
    )
    try:
        result = _run(adapter.create_order(req))
    finally:
        _close_all(adapter)

    body = captured["request"]
    assert "timeInForce" not in body
    assert body["type"] == "LIMIT_MAKER"
    assert body["newClientOrderId"] == "gb-b1"
    assert body["quantity"] == "0.00123"    # 1e-05 step 向下取整
    assert body["price"] == "50000.05"      # P1-06: 买单 0.01 tick 向下舍入
    assert result.id == "11"
    assert result.status is OrderStatus.OPEN


def test_binance_create_order_isolated_sets_margin_mode():
    adapter = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    captured = {}

    async def fake_margin(request):
        captured["request"] = request
        return {
            "symbol": "BTCUSDT", "orderId": 12, "clientOrderId": request.get("newClientOrderId"),
            "transactTime": 1, "price": request["price"], "origQty": request["quantity"],
            "executedQty": "0", "status": "NEW", "type": "LIMIT", "side": "SELL",
        }

    adapter._ex.sapiPostMarginOrder = fake_margin
    req = OrderRequest(
        symbol="BTC/USDT", side=Side.SELL, qty=Decimal("0.001"),
        price=Decimal("51000"), post_only=True, client_id="gb-b2", margin=True,
    )
    try:
        _run(adapter.create_order(req))
    finally:
        _close_all(adapter)

    body = captured["request"]
    # ccxt 会按 marginMode=isolated 补 isIsolated=True 并走 sapiPostMarginOrder；
    # 现货/杠杆 post_only 映射为 type='LIMIT_MAKER'（不带 timeInForce='GTX'）。
    assert body["isIsolated"] is True
    assert "timeInForce" not in body
    assert body["type"] == "LIMIT_MAKER"
    assert body["side"] == "SELL"


def test_binance_post_only_rejection_falls_back_to_gtc_limit():
    adapter = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    seen = []
    import ccxt

    async def fake_margin(request):
        seen.append(dict(request))
        if request.get("type") == "LIMIT_MAKER":
            raise ccxt.OrderImmediatelyFillable(
                "Order would immediately match and take."
            )
        return {
            "symbol": "BTCUSDT", "orderId": 13,
            "clientOrderId": request.get("newClientOrderId"),
            "transactTime": 1, "price": request["price"],
            "origQty": request["quantity"], "executedQty": "0",
            "status": "NEW", "type": "LIMIT", "side": "BUY",
        }

    adapter._ex.sapiPostMarginOrder = fake_margin
    req = OrderRequest(
        symbol="BTC/USDT", side=Side.BUY, qty=Decimal("0.001"),
        price=Decimal("50000"), post_only=True, client_id="gb-b3", margin=True,
    )
    try:
        result = _run(adapter.create_order(req))
    finally:
        _close_all(adapter)

    assert [r["type"] for r in seen] == ["LIMIT_MAKER", "LIMIT"]
    assert seen[1]["timeInForce"] == "GTC"
    assert result.id == "13"


def test_binance_min_notional_rejected_by_adapter():
    """名义金额不足 5 USDT 时适配器直接拒绝，不浪费一次请求。"""
    adapter = build_adapter(_exchange_cfg("binance"), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    calls = []

    async def fake_spot(request):  # pragma: no cover - 不应被调用
        calls.append(request)
        return {}

    adapter._ex.privatePostOrder = fake_spot
    req = OrderRequest(
        symbol="BTC/USDT", side=Side.BUY, qty=Decimal("0.00001"),
        price=Decimal("100"), post_only=True, client_id="gb-min-notional",   # 0.00001 * 100 = 0.001 USDT < 5
    )
    try:
        with pytest.raises(GridOrderRejected) as info:
            _run(adapter.create_order(req))
    finally:
        _close_all(adapter)

    assert info.value.payload["min_notional"] == "5.0"
    assert calls == []


def test_binance_spot_borrow_not_supported():
    adapter = build_adapter(_exchange_cfg("binance", MarginMode.SPOT), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    try:
        with pytest.raises(GridNotSupported):
            _run(adapter.margin_borrow("USDT", Decimal("1"), "BTC/USDT"))
    finally:
        _close_all(adapter)


def test_binance_borrow_dispatch_isolated_vs_cross():
    isolated = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    cross = build_adapter(_exchange_cfg("binance", MarginMode.CROSS), FAKE_SECRETS)
    _offline_ready(isolated, BINANCE_MARKET)
    _offline_ready(cross, BINANCE_MARKET)
    iso_calls, cross_calls = [], []

    async def fake_iso(symbol, code, amount, params=None):
        iso_calls.append((symbol, code, amount))
        return {"tranId": 1}

    async def fake_cross(code, amount, params=None):
        cross_calls.append((code, amount))
        return {"tranId": 2}

    for adapter in (isolated, cross):
        adapter._ex.borrow_isolated_margin = fake_iso
        adapter._ex.repay_isolated_margin = fake_iso
        adapter._ex.borrow_cross_margin = fake_cross
        adapter._ex.repay_cross_margin = fake_cross

    async def scenario():
        await isolated.margin_borrow("USDT", Decimal("10.5"), "BTC/USDT")
        await isolated.margin_repay("USDT", Decimal("4"), "BTC/USDT")
        await cross.margin_borrow("USDT", Decimal("3"), "BTC/USDT")
        await cross.margin_repay("USDT", Decimal("1"), "BTC/USDT")

    try:
        _run(scenario())
    finally:
        _close_all(isolated, cross)

    # isolated 必须带 symbol；cross 不带（签名里就没有）
    assert iso_calls == [
        ("BTC/USDT", "USDT", "10.5"),
        ("BTC/USDT", "USDT", "4"),
    ]
    assert cross_calls == [("USDT", "3"), ("USDT", "1")]


def test_binance_isolated_borrow_requires_symbol():
    cfg = _exchange_cfg("binance", MarginMode.ISOLATED)
    cfg.market = config.MarketConfig(symbol="")   # 没有默认标的
    adapter = build_adapter(cfg, FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    calls = []

    async def fake_iso(*args, **kwargs):  # pragma: no cover
        calls.append(args)
        return {}

    adapter._ex.borrow_isolated_margin = fake_iso
    try:
        with pytest.raises(GridExchangeError) as info:
            _run(adapter.margin_borrow("USDT", Decimal("1"), None))
    finally:
        _close_all(adapter)

    assert "symbol" in str(info.value)
    assert calls == []


# --------------------------------------------------------------------------- #
# 4. 市场精度
# --------------------------------------------------------------------------- #

def test_okx_precision_keeps_min_notional_none():
    """实测 OKX ``limits.cost.min`` 为 None：必须留 None，不许编造。"""
    adapter = build_adapter(_exchange_cfg("okx"), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    try:
        precision = _run(adapter.market_precision("BTC/USDT"))
    finally:
        _close_all(adapter)

    assert precision.amount_step == Decimal("1E-8")
    assert precision.price_tick == Decimal("0.1")
    assert precision.min_notional is None
    assert precision.contract_size == Decimal("1")


def test_binance_precision_uses_limits_cost_min():
    adapter = build_adapter(_exchange_cfg("binance"), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    try:
        precision = _run(adapter.market_precision("BTC/USDT"))
    finally:
        _close_all(adapter)

    assert precision.amount_step == Decimal("0.00001")
    assert precision.price_tick == Decimal("0.01")
    assert precision.min_notional == Decimal("5.0")


@pytest.mark.parametrize("name, market", [("okx", OKX_MARKET), ("binance", BINANCE_MARKET)])
def test_market_precision_before_load_markets_raises(name, market):
    """未 load_markets 时必须报错，**不许偷偷联网**。"""
    adapter = build_adapter(_exchange_cfg(name), FAKE_SECRETS)
    try:
        with pytest.raises(GridExchangeError) as info:
            _run(adapter.market_precision("BTC/USDT"))
        assert "load_markets" in str(info.value)
    finally:
        _close_all(adapter)


# --------------------------------------------------------------------------- #
# 5. common.py 纯函数边界
# --------------------------------------------------------------------------- #

def test_quantize_to_step_decimal_precision():
    assert quantize_to_step("123.456789", "0.001") == Decimal("123.457")
    assert quantize_to_step("123.456789", "0.001", ROUND_DOWN) == Decimal("123.456")
    # 非 10 的幂的 step（用 quantize(step) 会抛 InvalidOperation 的那个坑）
    assert quantize_to_step("1.05", "0.1") == Decimal("1.1")
    assert quantize_to_step("100.005", "0.01") == Decimal("100.01")
    # 结果精度与 step 对齐
    assert str(quantize_to_step("1", "0.001")) == "1.000"


def test_floor_and_ceil_to_step():
    assert floor_to_step("0.000019999", "0.00001") == Decimal("0.00001")
    assert ceil_to_step("0.000010001", "0.00001") == Decimal("0.00002")
    assert floor_to_step("1.999", "0.1") == Decimal("1.9")
    assert ceil_to_step("1.001", "0.1") == Decimal("1.1")


@pytest.mark.parametrize("func", [quantize_to_step, floor_to_step, ceil_to_step])
def test_float_input_is_rejected(func):
    """float 会破坏 tick 对齐（G1/G2），必须直接 TypeError。"""
    with pytest.raises(TypeError):
        func(1.5, "0.1")
    with pytest.raises(TypeError):
        func("1.5", 0.1)


def test_step_must_be_positive():
    with pytest.raises(ValueError):
        quantize_to_step("1", "0")
    with pytest.raises(ValueError):
        floor_to_step("1", "-0.1")


def test_check_min_notional_boundaries():
    assert check_min_notional("50000", "0.0001", "5") is True
    assert check_min_notional("50000", "0.00001", "5") is False
    # 交易所没给限制时放行
    assert check_min_notional("50000", "0.00001", None) is True
    # 恰好等于限制算通过
    assert check_min_notional("5", "1", "5") is True
    # 零/负数量直接 False
    assert check_min_notional("50000", "0", "5") is False
    assert check_min_notional("0", "1", "5") is False


def test_make_client_id_deterministic_and_legal():
    first = make_client_id("gb", "BTC/USDT", 3)
    second = make_client_id("gb", "BTC/USDT", 3)
    # 形状 <prefix><sha1(symbol)[:8]>l<level>：OKX clOrdId 只接受字母数字
    # （docs-v5 "case-sensitive alphanumerics, all numbers, or all letters"，
    # 连字符会让每笔 OKX 订单被拒），见 test_regression_common_p16_1.py。
    assert first == second == "gb7ba5aa66l3"
    assert len(first) == 12
    assert len(first) <= CLIENT_ID_MAX_LEN
    # 只含两家交易所交集的字符集（纯字母数字；OKX 连 ``-``/``_`` 都不收）
    assert all(ch.isalnum() for ch in first)
    # 不同 symbol / level 必须区分开
    assert make_client_id("gb", "ETH/USDT", 3) != first
    assert make_client_id("gb", "BTC/USDT", 4) != first
    # 非法字符被剔除（prefix "g b!" -> "gb"，symbol 摘要不变）
    assert make_client_id("g b!", "BTC/USDT", 0) == "gb" + first[2:10] + "l0"


def test_make_client_id_length_capped_with_extra():
    long_id = make_client_id("verylongprefix", "BTC/USDT", 12345, extra="retry-42")
    assert len(long_id) <= CLIENT_ID_MAX_LEN
    assert make_client_id("gb", "BTC/USDT", 0).endswith("l0")


def test_make_client_id_rejects_negative_level():
    with pytest.raises(ValueError):
        make_client_id("gb", "BTC/USDT", -1)


# --------------------------------------------------------------------------- #
# 6. 密钥掩码
# --------------------------------------------------------------------------- #

def test_secrets_repr_and_str_mask_every_field():
    secrets = Secrets("AKIA-REAL-KEY", "REAL-SECRET", "REAL-PASSWORD")
    for text in (repr(secrets), str(secrets), f"{secrets}"):
        assert "AKIA-REAL-KEY" not in text
        assert "REAL-SECRET" not in text
        assert "REAL-PASSWORD" not in text
        assert "***" in text
        assert "Secrets(" in text
    # 无 passphrase 时显式显示 None（便于区分"没配"与"配了被掩码"）
    assert "password=None" in repr(Secrets("k", "s"))
    assert bool(Secrets("", "s")) is False
    assert bool(Secrets("k", "s")) is True

    with pytest.raises(Exception):  # frozen dataclass
        secrets.api_key = "x"  # type: ignore[misc]


def test_scrub_secrets_removes_values_even_by_content():
    secrets = Secrets(FAKE_API_KEY, FAKE_SECRET, FAKE_PASSWORD)
    payload = {
        "apiKey": FAKE_API_KEY,
        "nested": {"secret": FAKE_SECRET, "note": f"leaked {FAKE_API_KEY} here"},
        "list": [FAKE_PASSWORD, "safe"],
        "entropy": 42,
    }
    cleaned = scrub_secrets(payload, secrets)
    text = repr(cleaned)
    assert FAKE_API_KEY not in text
    assert FAKE_SECRET not in text
    assert FAKE_PASSWORD not in text
    assert "safe" in text
    assert cleaned["entropy"] == 42


def test_exchange_error_message_never_contains_secret():
    """异常翻译必须掩码密钥（G5 / 不变量 6）。"""
    import ccxt

    secrets = Secrets("AKIA-VERY-REAL", "SUPER-SECRET", "PASS-123")
    error = translate_error(
        ccxt.AuthenticationError(f"invalid key AKIA-VERY-REAL / SUPER-SECRET / PASS-123"),
        "okx", "fetch_balance", secrets=secrets,
    )
    assert isinstance(error, GridAuthError)
    assert "AKIA-VERY-REAL" not in str(error)
    assert "SUPER-SECRET" not in str(error)
    assert "PASS-123" not in str(error)
    assert "okx.fetch_balance" in str(error)


def test_translate_error_classification():
    import ccxt

    assert isinstance(translate_error(ccxt.NotSupported("nope"), "okx", "x"),
                      GridNotSupported)
    assert isinstance(translate_error(ccxt.ExchangeError("boom"), "okx", "x"),
                      GridExchangeError)
    # 只有 post_only 语境下的"会立即成交"才是 maker 被拒
    fillable = ccxt.OrderImmediatelyFillable("Order would immediately match and take.")
    rejected = translate_error(fillable, "binance", "create_order", post_only=True)
    assert isinstance(rejected, GridOrderRejected)
    assert rejected.payload["reason"] == "post_only"
    generic = translate_error(fillable, "binance", "create_order", post_only=False)
    assert generic.payload.get("reason") is None


# --------------------------------------------------------------------------- #
# 7. 解析容错（不编造字段）
# --------------------------------------------------------------------------- #

def test_okx_margin_info_leaves_unavailable_fields_none():
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    payload = {
        "code": "0",
        "data": [{
            "adjEq": "",
            "details": [
                {"availBal": "100", "ccy": "USDT", "crossLiab": "5", "eq": "150",
                 "isoLiab": "20", "liab": "30", "uTime": "1"},
                {"availBal": "0.001", "ccy": "BTC", "crossLiab": "", "eq": "0.001",
                 "isoLiab": "0", "liab": "0", "uTime": "1"},
            ],
            "imr": "", "mgnRatio": "", "mmr": "", "totalEq": "250", "uTime": "1",
        }],
        "msg": "",
    }

    async def fake_balance(params=None):
        return payload

    adapter._ex.privateGetAccountBalance = fake_balance
    try:
        info = _run(adapter.fetch_margin_info("BTC/USDT"))
    finally:
        _close_all(adapter)

    # BTC 有价格风险敞口 -> margin_ratio 缺失时必须留 None（风控会据此 HALT）
    assert info.margin_ratio is None
    assert info.liquidation_price is None       # OKX 不给逐交易对强平价
    assert info.debt_base == Decimal("0")       # liab+isoLiab，不掺 USD 计的 crossLiab
    assert info.debt_quote == Decimal("50")     # 30 + 20（live 的 crossLiab=5 不参与）
    assert info.equity == Decimal("250")        # USDT 计价，可安全采用


def test_okx_margin_info_non_usd_quote_leaves_equity_none():
    """计价币不是 USD 系时，USD 计的 totalEq 不能直接填进 equity。"""
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    market = dict(OKX_MARKET)
    market.update({"id": "BTC-EUR", "symbol": "BTC/EUR", "quote": "EUR", "quoteId": "EUR"})
    _offline_ready(adapter, market)
    payload = {"code": "0", "data": [{"details": [], "totalEq": "250", "mgnRatio": ""}],
               "msg": ""}

    async def fake_balance(params=None):
        return payload

    adapter._ex.privateGetAccountBalance = fake_balance
    try:
        info = _run(adapter.fetch_margin_info("BTC/EUR"))
    finally:
        _close_all(adapter)

    assert info.equity is None


def test_binance_margin_info_isolated_normalizes_ratio_to_percent():
    adapter = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    payload = {
        "assets": [{
            "baseAsset": {"asset": "BTC", "borrowed": "0.0002", "free": "0.001",
                          "interest": "0.00001", "locked": "0", "netAsset": "0.00079"},
            "quoteAsset": {"asset": "USDT", "borrowed": "20", "free": "10",
                           "interest": "0.001", "locked": "0", "netAsset": "-10.001"},
            "symbol": "BTCUSDT", "marginLevel": "3.2",
            "marginRatio": "0.31", "liquidatePrice": "10000",
        }],
    }

    async def fake_balance(params=None):
        return payload

    adapter._ex.sapiGetMarginIsolatedAccount = fake_balance
    try:
        info = _run(adapter.fetch_margin_info("BTC/USDT"))
    finally:
        _close_all(adapter)

    # Binance 的 marginLevel 是**比率**，必须归一化成百分比数值（3.2 -> 320）
    assert info.margin_ratio == Decimal("320.0")
    assert info.liquidation_price == Decimal("10000")
    assert info.debt_base == Decimal("0.00021")     # borrowed + interest
    assert info.debt_quote == Decimal("20.001")
    # base 腿非 0 且没有标记价 -> equity 留 None（不拿强平价当标记价）
    assert info.equity is None


def test_binance_margin_info_isolated_equity_only_when_base_leg_empty():
    """base 腿为 0（纯计价币敞口）时，quote 腿的 netAsset 就是正确的计价币权益。"""
    adapter = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    payload = {
        "assets": [{
            "baseAsset": {"asset": "BTC", "borrowed": "0", "free": "0",
                          "interest": "0", "locked": "0", "netAsset": "0"},
            "quoteAsset": {"asset": "USDT", "borrowed": "20", "free": "10",
                           "interest": "0", "locked": "0", "netAsset": "80"},
            "symbol": "BTCUSDT", "marginLevel": "1.5",
        }],
    }

    async def fake_balance(params=None):
        return payload

    adapter._ex.sapiGetMarginIsolatedAccount = fake_balance
    try:
        info = _run(adapter.fetch_margin_info("BTC/USDT"))
    finally:
        _close_all(adapter)

    assert info.margin_ratio == Decimal("150.0")
    assert info.equity == Decimal("80")
    assert info.liquidation_price is None


def test_binance_margin_info_cross_never_returns_btc_denominated_equity():
    adapter = build_adapter(_exchange_cfg("binance", MarginMode.CROSS), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    payload = {
        "borrowEnabled": True,
        "marginLevel": "2.5",
        "totalAssetOfBtc": "0.01",
        "totalLiabilityOfBtc": "0.002",
        "totalNetAssetOfBtc": "0.008",
        "userAssets": [],
    }

    async def fake_balance(params=None):
        return payload

    adapter._ex.sapiGetMarginAccount = fake_balance
    try:
        info = _run(adapter.fetch_margin_info("BTC/USDT"))
    finally:
        _close_all(adapter)

    assert info.margin_ratio == Decimal("250.0")
    assert info.liquidation_price is None
    # totalAssetOfBtc 是 BTC 计量，绝不能塞进按计价币比较的 equity
    assert info.equity is None


# --------------------------------------------------------------------------- #
# 8. 余额 / 成交 / 撤单幂等
# --------------------------------------------------------------------------- #

def test_okx_fetch_balance_fills_debt_from_info():
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    payload = {
        "code": "0",
        "data": [{"details": [
            {"availBal": "100", "ccy": "USDT", "crossLiab": "9", "eq": "150",
             "isoLiab": "20", "liab": "30", "uTime": "1"},
            {"availBal": "0.001", "ccy": "BTC", "crossLiab": "", "eq": "0.001",
             "isoLiab": "0", "liab": "0", "uTime": "1"},
        ], "mgnRatio": "2.5", "totalEq": "250", "uTime": "1"}],
        "msg": "",
    }

    async def fake_balance(params=None):
        return payload

    adapter._ex.privateGetAccountBalance = fake_balance
    try:
        balances = _run(adapter.fetch_balance())
    finally:
        _close_all(adapter)

    assert balances["USDT"].total == Decimal("150")
    assert balances["USDT"].debt == Decimal("50")   # 30 + 20，不加 USD 计的 9
    assert balances["USDT"].net == Decimal("100")
    assert balances["BTC"].debt == Decimal("0")


def test_binance_fetch_balance_routes_isolated_endpoint():
    """isolated 必须打到 ``sapiGetMarginIsolatedAccount``（ccxt 会消费掉
    ``marginMode`` 参数并据此选端点，所以断言点在**路由**而不是参数字典）。"""
    adapter = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    routes = []

    async def fake_isolated(params=None):
        routes.append(("isolated", dict(params or {})))
        return {
            "assets": [{
                "baseAsset": {"asset": "BTC", "borrowed": "0.001", "free": "1",
                              "interest": "0", "locked": "0", "netAsset": "0.999"},
                "quoteAsset": {"asset": "USDT", "borrowed": "5", "free": "10",
                               "interest": "0.01", "locked": "0", "netAsset": "4.99"},
                "symbol": "BTCUSDT",
            }],
        }

    async def fake_cross(params=None):  # pragma: no cover - 不应被调用
        routes.append(("cross", dict(params or {})))
        return {"userAssets": []}

    adapter._ex.sapiGetMarginIsolatedAccount = fake_isolated
    adapter._ex.sapiGetMarginAccount = fake_cross
    try:
        balances = _run(adapter.fetch_balance())
    finally:
        _close_all(adapter)

    assert [name for name, _ in routes] == ["isolated"]
    assert balances["USDT"].debt == Decimal("5.01")
    assert balances["BTC"].debt == Decimal("0.001")


def test_okx_fetch_my_trades_requires_stable_trade_id():
    import ccxt

    adapter = build_adapter(_exchange_cfg("okx"), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)
    trades = [{
        "id": "107601752", "order": "317321390244397056", "symbol": "BTC/USDT",
        "side": "buy", "price": "2654.98", "amount": "0.007533",
        "fee": {"cost": "0.0000075", "currency": "BTC"},
        "timestamp": 1621927314985, "info": {"tradeId": "107601752"},
    }]

    async def fake_trades(*args, **kwargs):
        return trades

    adapter._ex.fetch_my_trades = fake_trades
    try:
        fills = _run(adapter.fetch_my_trades("BTC/USDT", 1700000000000))
        assert [f.trade_id for f in fills] == ["107601752"]
        assert fills[0].fee_cost == Decimal("0.0000075")

        # 缺唯一 id 的记录必须报错，不能编一个 id 破坏幂等
        async def no_id_trades(*args, **kwargs):
            return [{"symbol": "BTC/USDT", "side": "buy", "price": "1", "amount": "1"}]

        adapter._ex.fetch_my_trades = no_id_trades
        with pytest.raises(GridExchangeError) as info:
            _run(adapter.fetch_my_trades("BTC/USDT"))
        assert "幂等键" in str(info.value)
    finally:
        _close_all(adapter)


def test_cancel_order_is_idempotent_when_order_missing():
    import ccxt
    from exexec.exchanges.base import GridOrderNotFoundError

    for name, market in (("okx", OKX_MARKET), ("binance", BINANCE_MARKET)):
        adapter = build_adapter(_exchange_cfg(name, MarginMode.ISOLATED), market and FAKE_SECRETS)
        _offline_ready(adapter, market)

        async def missing(*args, **kwargs):
            raise ccxt.OrderNotFound(f"{name} order does not exist")

        adapter._ex.cancel_order = missing
        adapter._ex.fetch_order = missing
        try:
            # AUD-EX-P0-02: 双重 OrderNotFound 无法确认终态，严禁伪造 CANCELED，必须上抛 GridOrderNotFoundError
            with pytest.raises(GridOrderNotFoundError):
                _run(adapter.cancel_order("12345", "BTC/USDT"))
        finally:
            _close_all(adapter)


def test_okx_cancel_order_reuses_cached_snapshot():
    """OKX 撤单响应缺 side/price/amount 时，用下单时的快照补全。"""
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)

    async def fake_batch(request):
        return {"code": "1", "data": [{"clOrdId": "gb-c", "ordId": "4242",
                                       "sCode": "0", "sMsg": ""}], "msg": ""}

    async def fake_cancel(order_id, symbol=None, params=None):
        # 实测 OKX 撤单响应只有 ordId/clOrdId/sCode/sMsg
        return {"code": "1", "data": [{"clOrdId": "gb-c", "ordId": order_id,
                                       "sCode": "0", "sMsg": ""}], "msg": ""}

    async def fake_fetch_order(order_id, symbol=None, params=None):
        return {"id": order_id, "clientOrderId": "gb-c", "status": "canceled", "side": "buy", "amount": "0.002", "price": "50000", "filled": "0", "remaining": "0.002", "info": {"state": "canceled"}}

    adapter._ex.privatePostTradeBatchOrders = fake_batch
    adapter._ex.cancel_order = fake_cancel
    adapter._ex.fetch_order = fake_fetch_order

    async def scenario():
        created = await adapter.create_order(OrderRequest(
            symbol="BTC/USDT", side=Side.BUY, qty=Decimal("0.002"),
            price=Decimal("50000"), post_only=True, client_id="gb-c",
            margin=True,
        ))
        assert created.id == "4242"
        return await adapter.cancel_order("4242", "BTC/USDT")

    try:
        result = _run(scenario())
    finally:
        _close_all(adapter)

    assert result.status is OrderStatus.CANCELED
    assert result.id == "4242"
    assert result.side is Side.BUY
    assert result.amount == Decimal("0.002")
    assert result.price == Decimal("50000")


# --------------------------------------------------------------------------- #
# 9. prepare_margin（契约要求：set_margin_mode + set_leverage，幂等）
# --------------------------------------------------------------------------- #

def test_binance_prepare_margin_calls_both_setters_in_order():
    """契约要求：``set_margin_mode`` + ``set_leverage(..., {'marginMode': mode})``。"""
    adapter = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)
    calls = []

    async def fake_set_margin_mode(mode, symbol=None, params=None):
        calls.append(("set_margin_mode", mode, symbol))
        return {"msg": "success"}

    async def fake_set_leverage(leverage, symbol=None, params=None):
        calls.append(("set_leverage", leverage, symbol, dict(params or {})))
        return {"msg": "success"}

    adapter._ex.set_margin_mode = fake_set_margin_mode
    adapter._ex.set_leverage = fake_set_leverage
    try:
        _run(adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 3))
        # SPOT 必须直接返回，不触碰任何设置接口
        _run(adapter.prepare_margin("BTC/USDT", MarginMode.SPOT, 3))
    finally:
        _close_all(adapter)

    assert calls == [
        ("set_margin_mode", "isolated", "BTC/USDT"),
        ("set_leverage", 3, "BTC/USDT", {"marginMode": "isolated"}),
    ]


def test_binance_prepare_margin_swallows_already_set_errors():
    """交易所报 "No need to change margin type" 时必须转换为成功，不抛异常。"""
    import ccxt

    adapter = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)

    async def already_set(*args, **kwargs):
        raise ccxt.OperationRejected(
            '{"code":-4046,"msg":"No need to change margin type."}'
        )

    adapter._ex.set_margin_mode = already_set
    adapter._ex.set_leverage = already_set
    try:
        _run(adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 5))
    finally:
        _close_all(adapter)


def test_binance_prepare_margin_degrades_on_spot_markets():
    """实测 ccxt 对现货交易对 raise NotSupported：必须降级为一次只读校验，
    而不是把"设置杠杆失败"当致命错误。"""
    import ccxt

    adapter = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)

    async def not_supported(*args, **kwargs):
        raise ccxt.NotSupported(
            "binance setMarginMode() supports linear and inverse contracts only"
        )

    checked = []

    async def fake_isolated(params=None):
        checked.append(dict(params or {}))
        return {"assets": []}

    adapter._ex.set_margin_mode = not_supported
    adapter._ex.set_leverage = not_supported
    adapter._ex.sapiGetMarginIsolatedAccount = fake_isolated
    try:
        _run(adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 3))
    finally:
        _close_all(adapter)

    assert len(checked) == 1, "降级路径必须做一次只读的杠杆账户校验"


def test_binance_prepare_margin_does_not_swallow_real_errors():
    import ccxt

    adapter = build_adapter(_exchange_cfg("binance", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, BINANCE_MARKET)

    async def auth_error(*args, **kwargs):
        raise ccxt.AuthenticationError("invalid api key")

    adapter._ex.set_margin_mode = auth_error
    adapter._ex.set_leverage = auth_error
    try:
        with pytest.raises(GridAuthError):
            _run(adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 3))
    finally:
        _close_all(adapter)


@pytest.mark.parametrize("name", ["okx", "binance"])
def test_prepare_margin_spot_is_noop(name):
    """``mode == SPOT`` 必须直接返回，不调用任何设置接口。"""
    adapter = build_adapter(_exchange_cfg(name, MarginMode.SPOT), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET if name == "okx" else BINANCE_MARKET)
    touched = []

    async def forbidden(*args, **kwargs):  # pragma: no cover - 不应被调用
        touched.append(args)
        return {}

    adapter._ex.set_margin_mode = forbidden
    adapter._ex.set_leverage = forbidden
    try:
        _run(adapter.prepare_margin("BTC/USDT", MarginMode.SPOT, 3))
    finally:
        _close_all(adapter)

    assert touched == []


# --------------------------------------------------------------------------- #
# 10. 不变量：适配器不能把密钥泄漏进异常
# --------------------------------------------------------------------------- #

def test_adapter_error_is_wrapped_and_masked():
    adapter = build_adapter(_exchange_cfg("okx", MarginMode.ISOLATED), FAKE_SECRETS)
    _offline_ready(adapter, OKX_MARKET)

    async def failing(request):
        raise RuntimeError(f"network broke while using {FAKE_SECRET}")

    adapter._ex.private_post_account_quick_margin_borrow_repay = failing
    try:
        with pytest.raises(GridExchangeError) as info:
            _run(adapter.margin_borrow("USDT", Decimal("1"), "BTC/USDT"))
        assert info.value.exchange == "okx"
        assert info.value.operation == "margin_borrow"
        assert FAKE_SECRET not in str(info.value)
        assert "***" in str(info.value)
    finally:
        _close_all(adapter)


def test_all_abstract_methods_implemented():
    """两个适配器都必须能实例化（抽象方法全部实现）。"""
    for cls in (OkxAdapter, BinanceAdapter):
        missing = getattr(cls, "__abstractmethods__", frozenset())
        assert not missing, f"{cls.__name__} 仍有未实现的抽象方法: {sorted(missing)}"
