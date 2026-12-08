# -*- coding: utf-8 -*-
"""回归测试 P12 缺陷 3：Binance cross 模式拉利息不得带 ``isolatedSymbol``。

评审发现的缺陷（修复前 ``binance.py`` 的 ``fetch_borrow_interest``）：

    cross 模式仍把 symbol 传给 ccxt 的 ``fetch_borrow_interest``，而 ccxt
    （4.5.93 ``binance.fetch_borrow_interest``）在 ``symbol is not None`` 时
    **无条件**写 ``requestUntil['isolatedSymbol'] = market['id']``；Binance
    的 Get Interest History 明确 "If isolatedSymbol is not sent, crossed
    margin data will be returned" —— 于是 cross 账户的利息实际查的是逐仓桶
    （实测请求 query 出现 ``isolatedSymbol=BTCUSDT``），累计利息在 cross
    模式下算错或恒为 0。

离线复现方式
------------

替换 ccxt 的隐式端点方法 ``sapiGetMarginInterestHistory``，捕获它收到的
请求参数（即 ccxt 组装完 ``asset`` / ``isolatedSymbol`` 之后的最终形态），
并返回**全仓风格**的行（无 ``isolatedSymbol`` 字段，Binance cross 数据的
真实形态）。断言三点：cross 模式请求里绝不出现 ``isolatedSymbol``；两个
币种各查一次且 ``asset`` 正确；全仓风格的行能被解析成 ``InterestRecord``。
同时锁定 isolated 模式仍按对 scope（防止把修复做过头）。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

import exexec.config as config
from exexec.exchanges import BinanceAdapter, Secrets
from exexec.models import MarginMode

pytestmark = pytest.mark.offline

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

#: 全仓风格的利息行（Binance cross 数据没有 ``isolatedSymbol`` 字段）。
CROSS_ROWS = {
    "BTC": [{"asset": "BTC", "interest": "0.00012345",
             "interestAccuredTime": 1700000000000,
             "interestRate": "0.00010000", "principal": "1.0",
             "type": "ON_BORROW"}],
    "USDT": [{"asset": "USDT", "interest": "0.02414667",
              "interestAccuredTime": 1700003600000,
              "interestRate": "0.00060000", "principal": "40.0",
              "type": "ON_BORROW"}],
}

#: 逐仓风格的利息行（带 ``isolatedSymbol``，Binance isolated 数据的形态）。
ISOLATED_ROWS = {
    "BTC": [{"isolatedSymbol": "BTCUSDT", "asset": "BTC",
             "interest": "0.00012345", "interestAccuredTime": 1700000000000,
             "interestRate": "0.00010000", "principal": "1.0",
             "type": "ON_BORROW"}],
    "USDT": [{"isolatedSymbol": "BTCUSDT", "asset": "USDT",
              "interest": "0.02414667", "interestAccuredTime": 1700003600000,
              "interestRate": "0.00060000", "principal": "40.0",
              "type": "ON_BORROW"}],
}


def _make_adapter(mode: MarginMode) -> BinanceAdapter:
    cfg = config.ExchangeConfig(name="binance")
    cfg.margin_mode = mode
    cfg.symbol = "BTC/USDT"
    adapter = BinanceAdapter(cfg, SECRETS)
    adapter._ex.markets = {"BTC/USDT": BTC_USDT_MARKET}
    adapter._ex.markets_by_id = {"BTCUSDT": [BTC_USDT_MARKET]}
    adapter._ex.currencies = {
        "BTC": {"id": "BTC", "code": "BTC"},
        "USDT": {"id": "USDT", "code": "USDT"},
    }
    adapter._markets_loaded = True
    return adapter


def _close(adapter: BinanceAdapter) -> None:
    asyncio.run(adapter.close())


def _install_fake_history(adapter: BinanceAdapter, rows_by_asset: dict) -> list:
    """替换利息历史端点；返回捕获到的请求参数列表（每次调用一条）。"""
    calls: list = []

    async def fake_history(request=None):
        req = dict(request or {})
        calls.append(req)
        return {"rows": rows_by_asset.get(req.get("asset"), []),
                "total": len(rows_by_asset.get(req.get("asset"), []))}

    adapter._ex.sapiGetMarginInterestHistory = fake_history
    return calls


def test_cross_fetch_borrow_interest_must_not_send_isolated_symbol():
    """cross 模式：请求不得带 ``isolatedSymbol``，全仓风格的行要能解析。

    修复前：ccxt 把 symbol 无条件折成 ``isolatedSymbol='BTCUSDT'`` 塞进
    请求 —— 本测试的第一个断言在修复前必然失败（红态）。
    """
    adapter = _make_adapter(MarginMode.CROSS)
    calls = _install_fake_history(adapter, CROSS_ROWS)
    try:
        records = asyncio.run(adapter.fetch_borrow_interest("BTC/USDT"))
    finally:
        _close(adapter)

    assert calls, "fetch_borrow_interest 必须打到 sapiGetMarginInterestHistory"
    # 修复前请求里会带 isolatedSymbol=BTCUSDT（查成逐仓桶）。
    for req in calls:
        assert "isolatedSymbol" not in req, (
            f"cross 模式利息请求不得带 isolatedSymbol，实际: {req}"
        )
    # base 与 quote 各查一次，asset 正确。
    assert {req.get("asset") for req in calls} == {"BTC", "USDT"}
    # 全仓风格的行被完整解析成 InterestRecord（累计利息的数据源）。
    by_ccy = {r.currency: r for r in records}
    assert set(by_ccy) == {"BTC", "USDT"}
    assert by_ccy["BTC"].amount == Decimal("0.00012345")
    assert by_ccy["USDT"].amount == Decimal("0.02414667")
    assert by_ccy["BTC"].timestamp == 1700000000000


def test_isolated_fetch_borrow_interest_still_scoped_to_pair():
    """isolated 模式必须保留 ``isolatedSymbol=BTCUSDT``（按对 scope）。

    修复只针对 cross：逐仓的利息本来就该 scope 到本交易对，不能把
    symbol 一刀切去掉。
    """
    adapter = _make_adapter(MarginMode.ISOLATED)
    calls = _install_fake_history(adapter, ISOLATED_ROWS)
    try:
        records = asyncio.run(adapter.fetch_borrow_interest("BTC/USDT"))
    finally:
        _close(adapter)

    assert calls
    for req in calls:
        assert req.get("isolatedSymbol") == "BTCUSDT"
    assert {req.get("asset") for req in calls} == {"BTC", "USDT"}
    by_ccy = {r.currency: r for r in records}
    assert set(by_ccy) == {"BTC", "USDT"}
    assert by_ccy["BTC"].amount == Decimal("0.00012345")
