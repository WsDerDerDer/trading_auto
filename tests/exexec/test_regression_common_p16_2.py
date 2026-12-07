# -*- coding: utf-8 -*-
"""回归：余额不足等**业务性拒绝**必须翻译成 ``GridOrderRejected``（不计熔断）。

缺陷（``src/exexec/exchanges/common.py:505-512`` / :func:`translate_error`）
------------------------------------------------------------------------
``translate_error`` 只给 ``AuthenticationError``/``PermissionDenied``/
``NotSupported``/``OrderImmediatelyFillable``/``OrderNotFillable``/
``InvalidOrder`` 做了专门映射，其余一律 ``return GridExchangeError(...)``。
而 ccxt 的 ``InsufficientFunds`` **不在** ``InvalidOrder`` 的 MRO 里
（实测 ccxt 4.5.93：``InsufficientFunds -> ExchangeError``、
``InvalidOrder -> ExchangeError``，两者是兄弟），于是"余额不足"落到普通
``GridExchangeError``。

后果链：``runner.py:1156`` 只把 ``GridOrderRejected`` 送进
``_reject_level``（回滚在途标记、退避、**不计入熔断**），其余
``GridExchangeError`` 走 ``_fail_level`` -> ``_record_error`` ->
``CircuitBreaker.record_error``（``risk.py:177-190``，连续 5 次 trip）。
同一文件 ``runner.py:1184-1191`` 的注释明确写着：

    # 业务性拒绝（余额不足 / 低于最小额 / 参数不合法）：
    # 属于"这一格现在下不了"，不是基础设施故障。
    # 不能计入熔断器的连续错误——否则一个买不起的格会把整个
    # 网格停机

但 ``translate_error`` 把"余额不足"归到了另一支，注释的承诺在真实
ccxt 异常族下并不成立：一个买不起的格连挂 5 次就把整机熔断。

实测（修复前，ccxt 4.5.93）::

    ccxt.InsufficientFunds -> GridExchangeError；isinstance GridOrderRejected: False
    ccxt.OperationRejected -> GridExchangeError；isinstance GridOrderRejected: False

修复
----
把 ccxt 里语义为"这笔业务操作被交易所规则拒绝"的异常族统一映射到
:class:`GridOrderRejected`：``InsufficientFunds``（余额/保证金不足）与
``OperationRejected``（超持仓上限、无可借额度、达到最大挂单数等）。
两者都不是基础设施故障，重试时机（价格/余额/额度变化）到了就能成功。
``InvalidOrder`` 原有的映射保持不变；``ExchangeError``/``ExchangeNotAvailable``
等真正的故障仍然返回 ``GridExchangeError``，继续计入熔断。

本文件同时验证适配器端到端：OKX 假端点抛 ``ccxt.InsufficientFunds`` 时，
``create_order`` 抛出的本地异常是 ``GridOrderRejected`` 且**不是**
post-only 原因（不会被误当成 maker 拒绝而触发回退）。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

import ccxt

from exexec.config import ExchangeConfig
from exexec.exchanges import Secrets, build_adapter
from exexec.exchanges.base import (
    GridExchangeError,
    GridOrderRejected,
)
from exexec.exchanges.common import (
    is_post_only_rejection,
    translate_error,
)
from exexec.models import OrderRequest, Side

pytestmark = pytest.mark.offline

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


def _okx_adapter():
    adapter = build_adapter(
        ExchangeConfig(name="okx", sandbox=False),
        Secrets("fake-key", "fake-secret", "fake-pass"),
    )
    adapter._ex.markets = {OKX_MARKET["symbol"]: OKX_MARKET}
    adapter._ex.markets_by_id = {OKX_MARKET["id"]: [OKX_MARKET]}
    adapter._ex.currencies = {
        "BTC": {"id": "BTC", "code": "BTC"},
        "USDT": {"id": "USDT", "code": "USDT"},
    }
    adapter._markets_loaded = True
    return adapter


# --------------------------------------------------------------------------- #
# 1. 纯函数层：异常族 -> 本地异常族
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("exchange", ["okx", "binance"])
def test_insufficient_funds_is_business_rejection(exchange):
    """余额不足 = 这一格现在买不起，不是系统生病（不得进熔断）。"""
    translated = translate_error(
        ccxt.InsufficientFunds("Order placement failed due to insufficient balance"),
        exchange,
        "create_order",
    )
    assert isinstance(translated, GridOrderRejected), type(translated).__name__
    assert isinstance(translated, GridExchangeError)  # 仍是适配器异常族
    # 不能被误判成 post-only 被拒（否则会触发 limit 回退再打一次）
    assert is_post_only_rejection(translated) is False
    assert translated.payload["ccxt_error"] == "InsufficientFunds"
    if exchange == "okx":
        assert translated.exchange == "okx"
    assert "insufficient" in str(translated).lower()


@pytest.mark.parametrize("exchange", ["okx", "binance"])
def test_operation_rejected_is_business_rejection(exchange):
    """``OperationRejected`` 同类：超持仓/无额度/挂单数上限都是业务条件。"""
    translated = translate_error(
        ccxt.OperationRejected("Exceeded the maximum allowable position"),
        exchange,
        "create_order",
    )
    assert isinstance(translated, GridOrderRejected), type(translated).__name__
    assert is_post_only_rejection(translated) is False


def test_real_failures_stay_infra_errors():
    """反向不变量：真正的系统故障**不能**被当成业务拒绝（必须继续计熔断）。"""
    for exc in (
        ccxt.ExchangeError("boom"),
        ccxt.ExchangeNotAvailable("502 bad gateway"),
        ccxt.RequestTimeout("timeout"),
        ccxt.NetworkError("connection reset"),
    ):
        translated = translate_error(exc, "okx", "create_order")
        assert isinstance(translated, GridExchangeError)
        assert not isinstance(translated, GridOrderRejected), exc.__class__.__name__


# --------------------------------------------------------------------------- #
# 2. 适配器端到端：OKX 假端点抛 InsufficientFunds
# --------------------------------------------------------------------------- #

def test_okx_create_order_insufficient_funds_is_order_rejected():
    adapter = _okx_adapter()
    attempts = []

    async def fake_batch(request):
        attempts.append(request)
        raise ccxt.InsufficientFunds("51119 Order placement failed due to insufficient balance")

    adapter._ex.privatePostTradeBatchOrders = fake_batch
    req = OrderRequest(
        symbol="BTC/USDT",
        side=Side.BUY,
        qty=Decimal("0.001"),
        price=Decimal("50000"),
        post_only=True,
        client_id="gb7ba5aa66l3",
        margin=False,
    )

    async def scenario():
        try:
            return await adapter.create_order(req)
        finally:
            await adapter.close()

    with pytest.raises(GridOrderRejected) as info:
        asyncio.run(scenario())

    # 只打了一次：余额不足不是 post-only 被拒，适配器不该再回退重试
    assert len(attempts) == 1
    error = info.value
    assert isinstance(error, GridExchangeError)
    assert is_post_only_rejection(error) is False
    assert error.payload["ccxt_error"] == "InsufficientFunds"
    assert "insufficient" in str(error).lower()


def test_okx_create_order_margin_insufficient_funds_is_order_rejected():
    """杠杆模式同一条路径（``tdMode=isolated`` 时也不该进熔断）。"""
    adapter = build_adapter(
        _margin_cfg("okx"),
        Secrets("fake-key", "fake-secret", "fake-pass"),
    )
    adapter._ex.markets = {OKX_MARKET["symbol"]: OKX_MARKET}
    adapter._ex.markets_by_id = {OKX_MARKET["id"]: [OKX_MARKET]}
    adapter._ex.currencies = {
        "BTC": {"id": "BTC", "code": "BTC"},
        "USDT": {"id": "USDT", "code": "USDT"},
    }
    adapter._markets_loaded = True

    async def fake_batch(request):
        assert request[0]["tdMode"] == "isolated"
        raise ccxt.InsufficientFunds("51008 insufficient margin")

    adapter._ex.privatePostTradeBatchOrders = fake_batch
    req = OrderRequest(
        symbol="BTC/USDT",
        side=Side.SELL,
        qty=Decimal("0.001"),
        price=Decimal("51000"),
        post_only=True,
        client_id="gb7ba5aa66l3",
        margin=True,
    )

    async def scenario():
        try:
            return await adapter.create_order(req)
        finally:
            await adapter.close()

    with pytest.raises(GridOrderRejected):
        asyncio.run(scenario())


def _margin_cfg(name: str):
    from exexec.models import MarginMode

    cfg = ExchangeConfig(name=name, sandbox=False)
    cfg.margin_mode = MarginMode.ISOLATED
    return cfg
