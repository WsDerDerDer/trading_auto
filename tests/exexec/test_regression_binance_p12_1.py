# -*- coding: utf-8 -*-
"""回归测试 P12 缺陷 1：Binance isolated ``fetch_balance`` 必须按交易对范围查询。

评审发现的缺陷（修复前 ``binance.py`` 的 ``fetch_balance``）：

    isolated 模式不传 ``symbols``，ccxt 返回**所有**逐仓交易对的聚合资产，
    ``merge_balance_account`` 把同一币种的 ``free``/``total``/``debt`` 跨对
    相加；本交易对的可用量与负债被其它逐仓对污染——借币缺口
    （``runner.py`` ``qty - free``）、可还负债（``min(debt, fill.amount)``）、
    short_only 方向判定（``debt > 0``）全部算错。

离线复现方式
------------

替换 ccxt 的隐式端点方法 ``sapiGetMarginIsolatedAccount``，假端点模拟真实
语义：**不带 ``symbols`` 请求参数时返回全部逐仓对，带了只返回该对**。
聚合污染发生在 ccxt 真实的 ``parse_balance_custom`` /
``merge_balance_account`` 里（本测试不 mock 这一层），因此被测对象就是
适配器发出的范围参数（``params['symbols']=['BTC/USDT']`` -> 请求体
``symbols='BTCUSDT'``）与最终余额数值。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

import exexec.config as config
from exexec.exchanges import BinanceAdapter, Secrets
from exexec.models import MarginMode

pytestmark = pytest.mark.offline

#: 全零假密钥（与 test_exchange_smoke.py 同一约定）。
SECRETS = Secrets("00000000-0000-0000-0000-000000000000",
                  "00000000-0000-0000-0000-000000000000", None)

BTC_USDT_MARKET = {
    "id": "BTCUSDT", "symbol": "BTC/USDT", "base": "BTC", "quote": "USDT",
    "baseId": "BTC", "quoteId": "USDT", "type": "spot", "spot": True,
    "margin": True, "swap": False, "future": False, "option": False,
    "contract": False, "linear": None, "inverse": None,
    "precision": {"amount": 0.00001, "price": 0.01},
    "limits": {"amount": {"min": 0.00001}, "price": {}, "cost": {"min": 5.0}},
    "info": {"filters": []},
}

#: 第二个逐仓对（同 base 币种 BTC）——污染源。
BTC_USDC_MARKET = {
    "id": "BTCUSDC", "symbol": "BTC/USDC", "base": "BTC", "quote": "USDC",
    "baseId": "BTC", "quoteId": "USDC", "type": "spot", "spot": True,
    "margin": True, "swap": False, "future": False, "option": False,
    "contract": False, "linear": None, "inverse": None,
    "precision": {"amount": 0.00001, "price": 0.01},
    "limits": {"amount": {"min": 0.00001}, "price": {}, "cost": {"min": 5.0}},
    "info": {"filters": []},
}

#: 账户里有两个逐仓对，两个对的 base 都是 BTC：
#: BTC/USDT 自有 1 BTC、借 0.001 + 利息 0.00001；
#: BTC/USDC 自有 2 BTC、借 0.5 + 利息 0.00001。
#: 修复前 ccxt 把 BTC 聚合成 free=3.0 / debt=0.50102 —— 本交易对余额被污染。
ACCOUNT_TWO_PAIRS = {
    "assets": [
        {
            "symbol": "BTCUSDT",
            "baseAsset": {"asset": "BTC", "borrowed": "0.001", "free": "1",
                          "interest": "0.00001", "locked": "0",
                          "netAsset": "0.99899"},
            "quoteAsset": {"asset": "USDT", "borrowed": "0", "free": "100",
                           "interest": "0", "locked": "0", "netAsset": "100"},
        },
        {
            "symbol": "BTCUSDC",
            "baseAsset": {"asset": "BTC", "borrowed": "0.5", "free": "2",
                          "interest": "0.00001", "locked": "0",
                          "netAsset": "1.49999"},
            "quoteAsset": {"asset": "USDC", "borrowed": "0", "free": "200",
                           "interest": "0", "locked": "0", "netAsset": "200"},
        },
    ],
}


def _make_isolated_adapter(with_symbol: bool) -> BinanceAdapter:
    """isolated 模式适配器；``with_symbol`` 控制配置里有没有默认标的。"""
    cfg = config.ExchangeConfig(name="binance")
    cfg.margin_mode = MarginMode.ISOLATED
    if with_symbol:
        cfg.symbol = "BTC/USDT"
    adapter = BinanceAdapter(cfg, SECRETS)
    adapter._ex.markets = {"BTC/USDT": BTC_USDT_MARKET, "BTC/USDC": BTC_USDC_MARKET}
    adapter._ex.markets_by_id = {"BTCUSDT": [BTC_USDT_MARKET],
                                 "BTCUSDC": [BTC_USDC_MARKET]}
    adapter._ex.currencies = {
        "BTC": {"id": "BTC", "code": "BTC"},
        "USDT": {"id": "USDT", "code": "USDT"},
        "USDC": {"id": "USDC", "code": "USDC"},
    }
    adapter._markets_loaded = True
    return adapter


def _close(adapter: BinanceAdapter) -> None:
    asyncio.run(adapter.close())


def test_isolated_fetch_balance_scopes_to_configured_symbol():
    """配置了标的时，请求必须带 ``symbols=BTCUSDT``，余额只含本交易对的数。

    修复前：请求不带 ``symbols`` -> 假端点返回两个逐仓对 -> ccxt 跨对相加
    -> ``BTC free/total/debt = 3.0 3.0 0.50102``（本测试的红态）。
    """
    adapter = _make_isolated_adapter(with_symbol=True)
    captured: list = []

    async def fake_isolated(request=None):
        captured.append(dict(request or {}))
        # 真实端点语义：带了 symbols 只返回该对；没带返回全部逐仓对。
        if (request or {}).get("symbols") == "BTCUSDT":
            return {"assets": ACCOUNT_TWO_PAIRS["assets"][:1]}
        return ACCOUNT_TWO_PAIRS

    adapter._ex.sapiGetMarginIsolatedAccount = fake_isolated
    try:
        balances = asyncio.run(adapter.fetch_balance())
    finally:
        _close(adapter)

    # 请求体必须带范围参数（ccxt 把 ['BTC/USDT'] 折成 market id 串）。
    assert captured, "fetch_balance 必须打到 sapiGetMarginIsolatedAccount"
    assert captured[0].get("symbols") == "BTCUSDT"

    # 本交易对余额 = 对内数值，绝不能混入 BTC/USDC 的自有/负债。
    btc = balances["BTC"]
    assert btc.free == Decimal("1")
    assert btc.total == Decimal("1")
    assert btc.debt == Decimal("0.00101")   # borrowed 0.001 + interest 0.00001

    # 只有本交易对的两个币种，第二个逐仓对的 USDC 不得出现。
    assert "USDC" not in balances
    assert balances["USDT"].debt == Decimal("0")


def test_isolated_fetch_balance_without_symbol_keeps_unscoped_fallback():
    """没配置默认标的时无从确定范围：退回全量查询（不带 symbols 参数）。

    这是文档化的降级路径（见 ``fetch_balance`` docstring）：逐仓借贷在
    无 symbol 时本来就不能用（``margin_borrow`` 直接报错），这里只锁定
    "不传范围参数"这一请求形态，防止未来有人悄悄编造一个范围。
    """
    adapter = _make_isolated_adapter(with_symbol=False)
    captured: list = []

    async def fake_isolated(request=None):
        captured.append(dict(request or {}))
        return ACCOUNT_TWO_PAIRS

    adapter._ex.sapiGetMarginIsolatedAccount = fake_isolated
    try:
        balances = asyncio.run(adapter.fetch_balance())
    finally:
        _close(adapter)

    assert captured
    assert "symbols" not in captured[0]
    # 全量口径下同一币种跨对聚合（ccxt 语义），这里只锁定"降级路径存在"。
    assert balances["BTC"].free == Decimal("3")
