# -*- coding: utf-8 -*-
"""回归：OKX **模拟盘** post-only "受理后异步撤销" 必须被短复查认出来。

审计发现（2026-11-22 OKX 模拟盘全生命周期 + 单点取证）：OKX 文档的 post-only
语义是"下单即会成交则受理后立即撤销"，适配器 ``_is_post_only_placed_then_canceled``
靠**受理瞬间**的返回值识别。但模拟盘实测撤销是**异步**落地的：

    create → state=live（open）→ 0.2s 后 state=canceled

于是受理瞬间返回的 ``OPEN`` 既不满足"已撤销"条件、也不会抛异常，回退普通限价
这一步被整个漏掉——该格挂着一张注定被撤的 post-only 单，要等下一轮对账才发现。
实测证据：``.tmp/diag_postonly.py`` 的时间线 ``canceled@0.2s``，并记录在
``docs/OKX_SANDBOX_NOTES.md``。

修复：``create_order`` 在**模拟盘**（``sandbox=True``）且"请求是 post_only +
``order.fallback != "none"`` + 受理结果还活着且零成交"时，做一次短复查
（最多 3 次、间隔 0.15s）；查到 ``canceled`` 就按第二形态回退普通限价。
实盘不复查（文档是同步撤销，多加查询只有延迟与限频代价）；复查失败不改变
返回值（对账能兜底，下单路径不该因此抛错）。

测试完全离线：替换 ``privatePostTradeBatchOrders`` 与 ``_ex.fetch_order``。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any, Dict, List

import pytest

from exexec.config import ExchangeConfig, OrderConfig
from exexec.exchanges import OkxAdapter, Secrets
from exexec.models import MarginMode, OrderRequest, OrderStatus, Side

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
    "limits": {"amount": {"min": 0.00002}, "price": {}, "cost": {"min": None}},
}


def _adapter(*, sandbox: bool = True, fallback: str = "limit") -> OkxAdapter:
    cfg = ExchangeConfig(name="okx", sandbox=sandbox)
    cfg.margin_mode = MarginMode.SPOT
    cfg.order = OrderConfig(fallback=fallback)
    adapter = OkxAdapter(cfg, FAKE_SECRETS)
    adapter._ex.markets = {OKX_MARKET["symbol"]: OKX_MARKET}
    adapter._ex.markets_by_id = {OKX_MARKET["id"]: [OKX_MARKET]}
    adapter._markets_loaded = True
    return adapter


def _request(post_only: bool = True) -> OrderRequest:
    return OrderRequest(
        symbol="BTC/USDT", side=Side.BUY, qty=D("0.0002"),
        price=D("60000"), post_only=post_only, client_id="gbp20", margin=False,
    )


def _run(coro):
    return asyncio.run(coro)


def _accepted_row(order_id: str, client_id: str) -> Dict[str, Any]:
    """OKX 下单受理回包：只有 ordId/clOrdId/sCode，没有状态字段。"""
    return {"clOrdId": client_id, "ordId": order_id, "sCode": "0", "sMsg": ""}


def _order_payload(order_id: str, status: str, *, filled: str = "0") -> Dict[str, Any]:
    """``fetch_order`` 的 ccxt 形状（``_order_from_payload`` 认的那套键）。"""
    return {
        "id": order_id,
        "clientOrderId": "gbp20",
        "symbol": "BTC/USDT",
        "side": "buy",
        "price": "60000",
        "amount": "0.0002",
        "filled": filled,
        "remaining": str(D("0.0002") - D(filled)),
        "status": status,
        "info": {"ordId": order_id, "sCode": "0", "clOrdId": "gbp20"},
    }


def _batch(rows: List[Dict[str, Any]], calls: List[Dict[str, Any]]):
    async def fake_batch(request):
        calls.append(dict(request[0]))
        return {"code": "1", "data": [dict(rows[0])], "msg": ""}

    return fake_batch


# --------------------------------------------------------------------------- #
# 1. 模拟盘：受理瞬间 open、复查见到 canceled -> 回退普通限价
# --------------------------------------------------------------------------- #

def test_sandbox_post_only_recheck_detects_async_cancel():
    adapter = _adapter()
    calls: List[Dict[str, Any]] = []
    adapter._ex.privatePostTradeBatchOrders = _batch(
        [_accepted_row("900", "gbp20")], calls
    )
    polled: List[str] = []

    async def fake_fetch_order(order_id, symbol=None, params=None):
        polled.append(str(order_id))
        # 第一次（受理后立即查）还活着，第二次（0.15s 后）已撤销 —— 实测时间线。
        if len(polled) == 1:
            return _order_payload("900", "open")
        return _order_payload("900", "canceled")

    adapter._ex.fetch_order = fake_fetch_order
    try:
        result = _run(adapter.create_order(_request(post_only=True)))
    finally:
        _run(adapter.close())

    assert len(polled) >= 2, f"模拟盘必须复查 post-only 受理结果，实际查询 {polled}"
    assert len(calls) == 2, (
        f"复查发现异步撤销后必须回退一次普通限价，实际下单请求 {len(calls)} 次"
    )
    assert calls[0]["ordType"] == "post_only"
    assert calls[1].get("ordType") != "post_only"
    assert result.status is not OrderStatus.CANCELED


# --------------------------------------------------------------------------- #
# 2. 复查看到成交 -> 以成交结果为准，绝不回退（防双倍仓位）
# --------------------------------------------------------------------------- #

def test_sandbox_post_only_recheck_keeps_order_when_filled():
    adapter = _adapter()
    calls: List[Dict[str, Any]] = []
    adapter._ex.privatePostTradeBatchOrders = _batch(
        [_accepted_row("901", "gbp20")], calls
    )

    async def fake_fetch_order(order_id, symbol=None, params=None):
        return _order_payload("901", "closed", filled="0.0002")

    adapter._ex.fetch_order = fake_fetch_order
    try:
        result = _run(adapter.create_order(_request(post_only=True)))
    finally:
        _run(adapter.close())

    assert len(calls) == 1
    assert result.status is OrderStatus.CLOSED
    assert result.filled == D("0.0002")


# --------------------------------------------------------------------------- #
# 3. 复查失败不能把下单路径搞挂：原样返回"已受理"
# --------------------------------------------------------------------------- #

def test_sandbox_post_only_recheck_failure_returns_result():
    adapter = _adapter()
    calls: List[Dict[str, Any]] = []
    adapter._ex.privatePostTradeBatchOrders = _batch(
        [_accepted_row("902", "gbp20")], calls
    )

    async def fake_fetch_order(order_id, symbol=None, params=None):
        raise RuntimeError("network down")

    adapter._ex.fetch_order = fake_fetch_order
    try:
        result = _run(adapter.create_order(_request(post_only=True)))
    finally:
        _run(adapter.close())

    # 复查失败 -> 不回退、不抛错：交给对账
    assert len(calls) == 1
    assert result.id == "902"


# --------------------------------------------------------------------------- #
# 4. 实盘不复查（不多打查询），普通限价也不复查
# --------------------------------------------------------------------------- #

def test_live_post_only_no_recheck():
    """AUD-EX-P1-04: 实盘 OKX post-only 同样执行异步撤单复查并在被撤时回退普通限价。"""
    adapter = _adapter(sandbox=False)
    calls: List[Dict[str, Any]] = []
    adapter._ex.privatePostTradeBatchOrders = _batch(
        [_accepted_row("903", "gbp20")], calls
    )
    polled: List[str] = []

    async def fake_fetch_order(order_id, symbol=None, params=None):
        polled.append(str(order_id))
        return _order_payload("903", "canceled")

    adapter._ex.fetch_order = fake_fetch_order
    try:
        _run(adapter.create_order(_request(post_only=True)))
    finally:
        _run(adapter.close())

    assert polled == ["903"], "AUD-EX-P1-04: 实盘 OKX post-only 必须复查异步撤单状态"
    assert len(calls) == 2


def test_sandbox_normal_limit_no_recheck():
    adapter = _adapter()
    calls: List[Dict[str, Any]] = []
    adapter._ex.privatePostTradeBatchOrders = _batch(
        [_accepted_row("904", "gbp20")], calls
    )
    polled: List[str] = []

    async def fake_fetch_order(order_id, symbol=None, params=None):  # pragma: no cover
        polled.append(str(order_id))
        return _order_payload("904", "canceled")

    adapter._ex.fetch_order = fake_fetch_order
    try:
        _run(adapter.create_order(_request(post_only=False)))
    finally:
        _run(adapter.close())

    assert polled == []
    assert len(calls) == 1
