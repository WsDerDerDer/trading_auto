# -*- coding: utf-8 -*-
"""回归：OKX post-only "受理后立即撤销" 必须触发普通限价回退。

审计缺陷（P10-2）：OKX 的 post-only 被拒有两种形态——下单即抛异常（ccxt
``OrderImmediatelyFillable``），以及**受理成功后立即撤销**（REST 返回
``sCode=0``、订单 ``state`` 已是 ``canceled``，不抛任何异常）。OKX 文档
（POST /trade/order ``ordType=post_only``，本次修复时重新核对）原文：

    "Post-only order, which the order can only provide liquidity to the market
     and be a maker. If the order would have executed on placement, it will be
     canceled instead."

原 ``create_order`` 只在 ``except GridOrderRejected`` 分支里回退，第二形态
返回的 ``CANCELED`` 订单永远不会触发回退——该格被 runner 标成 CANCELLED 后
又被维护循环以 post_only 重挂，网格在该价位永远拿不到成交。

修复后：``post_only`` 请求返回**零成交**的 ``CANCELED`` 时，与异常形态一样
回退一次普通限价（``order.fallback != "none"`` 时）。

测试**完全离线**：注入假市场元数据、替换 ``privatePostTradeBatchOrders``，
绝不联网。响应结构取自 OKX 实测（ccxt okx.py 注释样例）。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any, Dict, List

import pytest

from exexec.config import ExchangeConfig
from exexec.exchanges import OkxAdapter, Secrets
from exexec.models import (
    MarginMode,
    OrderRequest,
    OrderStatus,
    Side,
)

pytestmark = pytest.mark.offline

D = Decimal

FAKE_SECRETS = Secrets("00000000-0000-0000-0000-000000000000",
                       "00000000-0000-0000-0000-000000000000",
                       "00000000-0000-0000-0000-000000000000")

OKX_MARKET: Dict[str, Any] = {
    "id": "BTC-USDT",
    "symbol": "BTC/USDT",
    "base": "BTC",
    "quote": "USDT",
    "type": "spot",
    "spot": True,
    "margin": True,
    "precision": {"amount": 1e-08, "price": 0.1},
    "limits": {"amount": {"min": 0.00001}, "price": {}, "cost": {"min": None}},
}


def _adapter(fallback: str = "limit") -> OkxAdapter:
    cfg = ExchangeConfig(name="okx")
    cfg.margin_mode = MarginMode.ISOLATED
    if fallback is not None:
        from exexec.config import OrderConfig

        cfg.order = OrderConfig(fallback=fallback)
    adapter = OkxAdapter(cfg, FAKE_SECRETS)
    adapter._ex.markets = {OKX_MARKET["symbol"]: OKX_MARKET}
    adapter._ex.markets_by_id = {OKX_MARKET["id"]: [OKX_MARKET]}
    adapter._markets_loaded = True
    return adapter


def _request(post_only: bool = True) -> OrderRequest:
    return OrderRequest(
        symbol="BTC/USDT",
        side=Side.BUY,
        qty=D("0.001"),
        price=D("50000"),
        post_only=post_only,
        client_id="gb-regression",
        margin=True,
    )


def _run(coro):
    return asyncio.run(coro)


def _close(adapter) -> None:
    _run(adapter.close())


def _canceled_row(order_id: str, client_id: str, *, filled: str = "0") -> Dict[str, Any]:
    """OKX 真实形态：post-only 挂单即会成交时，受理成功（sCode=0）但已撤销。"""
    return {
        "ordId": order_id,
        "clOrdId": client_id,
        "sCode": "0",
        "sMsg": "",
        "state": "canceled",
        "accFillSz": filled,
    }


def _accepted_row(order_id: str, client_id: str) -> Dict[str, Any]:
    return {"clOrdId": client_id, "ordId": order_id, "sCode": "0", "sMsg": ""}


def _batch_recorder(rows_by_call: List[Dict[str, Any]]):
    """构造记录请求体的假 batch 端点；按顺序返回 ``rows_by_call`` 里的响应。"""
    calls: List[Dict[str, Any]] = []

    async def fake_batch(request):
        body = dict(request[0])
        calls.append(body)
        rows = rows_by_call[min(len(calls) - 1, len(rows_by_call) - 1)]
        code = "0" if any("state" in row for row in rows) else "1"
        return {"code": code, "data": [dict(rows[0])], "msg": ""}

    return fake_batch, calls


# --------------------------------------------------------------------------- #
# 缺陷本体：sCode=0 + state=canceled 不抛异常，必须回退普通限价
# --------------------------------------------------------------------------- #

def test_okx_post_only_placed_then_canceled_falls_back_to_limit():
    """受理后立即撤销（sCode=0/state=canceled）-> 自动重试一次普通限价。"""
    adapter = _adapter()
    fake_batch, calls = _batch_recorder(
        [
            [_canceled_row("777", "gb-regression")],
            [_accepted_row("999", "gb-regression")],
        ]
    )
    adapter._ex.privatePostTradeBatchOrders = fake_batch
    try:
        result = _run(adapter.create_order(_request(post_only=True)))
    finally:
        _close(adapter)

    assert len(calls) == 2, (
        f"post-only 被受理但立即撤销时必须回退普通限价，实际只发了 {len(calls)} 次请求"
    )
    assert calls[0]["ordType"] == "post_only"
    # 第二次必须是普通限价（不写 post_only 的 ordType），tdMode 等参数保持
    assert calls[1].get("ordType") != "post_only"
    assert calls[1]["tdMode"] == "isolated"
    assert calls[1]["clOrdId"] == "gbregressionxf"
    # 返回的是回退订单（不是那张已撤销的 777）
    assert result.id == "999"
    assert result.status is not OrderStatus.CANCELED


def test_okx_post_only_canceled_without_fallback_returns_result():
    """``order.fallback == "none"``：不回退，原样返回 CANCELED（不许静默重试）。"""
    adapter = _adapter(fallback="none")
    fake_batch, calls = _batch_recorder(
        [[_canceled_row("778", "gb-regression")]]
    )
    adapter._ex.privatePostTradeBatchOrders = fake_batch
    try:
        result = _run(adapter.create_order(_request(post_only=True)))
    finally:
        _close(adapter)

    assert len(calls) == 1
    assert result.id == "778"
    assert result.status is OrderStatus.CANCELED
    assert result.filled == D("0")


def test_okx_normal_limit_canceled_is_not_retried():
    """普通限价（非 post_only）被撤不是 maker 被拒，不触发回退。"""
    adapter = _adapter()
    fake_batch, calls = _batch_recorder(
        [[_canceled_row("779", "gb-regression")]]
    )
    adapter._ex.privatePostTradeBatchOrders = fake_batch
    try:
        result = _run(adapter.create_order(_request(post_only=False)))
    finally:
        _close(adapter)

    assert len(calls) == 1
    assert "ordType" not in calls[0] or calls[0]["ordType"] != "post_only"
    assert result.status is OrderStatus.CANCELED


def test_okx_post_only_canceled_with_fills_is_never_replaced():
    """防双倍仓位：撤销回包带了成交量（accFillSz>0）时绝不重发。"""
    adapter = _adapter()
    fake_batch, calls = _batch_recorder(
        [[_canceled_row("780", "gb-regression", filled="0.0005")]]
    )
    adapter._ex.privatePostTradeBatchOrders = fake_batch
    try:
        result = _run(adapter.create_order(_request(post_only=True)))
    finally:
        _close(adapter)

    assert len(calls) == 1
    assert result.status is OrderStatus.CANCELED
    assert result.filled == D("0.0005")
