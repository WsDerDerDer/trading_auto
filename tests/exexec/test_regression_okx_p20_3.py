# -*- coding: utf-8 -*-
"""回归：OKX 借/还端点的降级链路（quick-margin 404 → 统一借还）。

审计发现（2026-11-22 OKX 模拟盘借贷实测）：
* ``POST /api/v5/account/quick-margin-borrow-repay`` 实测返回 **HTTP 404
  "Not Found"**（ccxt 源码里该端点本来就被标为 ``# not documented``，
  OKX 已下线）——逐仓模式的借贷 100% 失效，而适配器把 404 当成致命错误上抛；
* ``.../quick-margin-borrow-repay-history``（利息历史）同样 404，导致
  ``fetch_borrow_interest`` 抛错，``runner`` 每 60 秒刷一条告警、
  利息永远同步不到。

修复：
1. 借/还：逐仓遇到 404 时降级到文档化的 ``POST /api/v5/account/borrow-repay``
   （参数形态相同）；非 404 错误（业务拒绝/限频）照常上抛。
2. 利息：404 时降级到 ``interest-accrued``（ccxt ``fetch_borrow_interest``），
   且不再对第二个币种重试同一个 404。

测试完全离线：替换 ``_ex`` 上的私有端点方法。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any, Dict, List

import pytest

from exexec.config import ExchangeConfig
from exexec.exchanges import OkxAdapter, Secrets
from exexec.exchanges.okx import _is_endpoint_gone, _is_endpoint_gone_text
from exexec.models import MarginMode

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

#: 实测响应体（demo，2026-11-22）：HTTP 404 被 ccxt 抛成 ExchangeError。
_NOT_FOUND = ('okx {"code":404,"data":{},"detailMsg":"","error_code":"404",'
              '"error_message":"Not Found","msg":"Not Found"}')


def _adapter(mode: MarginMode = MarginMode.ISOLATED) -> OkxAdapter:
    cfg = ExchangeConfig(name="okx", sandbox=True)
    cfg.margin_mode = mode
    adapter = OkxAdapter(cfg, FAKE_SECRETS)
    adapter._ex.markets = {OKX_MARKET["symbol"]: OKX_MARKET}
    adapter._ex.markets_by_id = {OKX_MARKET["id"]: [OKX_MARKET]}
    adapter._markets_loaded = True
    return adapter


def _run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- #
# 1. 判定函数：只认 404，不把 429/5xx/业务错误当端点下线
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "text, expected",
    [
        (_NOT_FOUND, True),
        ('okx {"code":"50011","msg":"Rate limit"} 429 Too Many Requests', False),
        ('okx {"code":"50001","msg":"Service temporarily unavailable"} 503', False),
        ('okx {"code":"59307","data":[],"msg":"You are not eligible for VIP loan"}', False),
        ('okx {"code":"59410","msg":"You can only borrow this crypto if it supports borrowing"}', False),
        ("", False),
    ],
)
def test_endpoint_gone_text_detection(text, expected):
    assert _is_endpoint_gone_text(text) is expected


def test_endpoint_gone_rejects_rate_limit_class():
    class RateLimitExceeded(Exception):
        pass

    exc = RateLimitExceeded("404-ish text with Not Found")  # 文本像 404 但类别是限频
    assert _is_endpoint_gone(exc) is False


# --------------------------------------------------------------------------- #
# 2. 逐仓借/还：quick-margin 404 -> 降级统一端点
# --------------------------------------------------------------------------- #

def test_isolated_borrow_falls_back_to_unified_when_quick_margin_404():
    adapter = _adapter(MarginMode.ISOLATED)
    calls: List[Dict[str, Any]] = []

    async def gone(_request):
        raise RuntimeError(_NOT_FOUND)

    async def unified(request):
        calls.append(dict(request))
        return {"code": "0", "data": [{"ccy": "USDT", "amt": request["amt"]}], "msg": ""}

    adapter._ex.private_post_account_quick_margin_borrow_repay = gone
    adapter._ex.private_post_account_borrow_repay = unified
    try:
        _run(adapter.margin_borrow("USDT", D("10"), "BTC/USDT"))
    finally:
        _run(adapter.close())

    assert len(calls) == 1, "quick-margin 404 后必须降级到统一借还端点"
    assert calls[0]["instId"] == "BTC-USDT"
    assert calls[0]["ccy"] == "USDT"
    assert calls[0]["side"] == "borrow"
    assert calls[0]["amt"] == "10"


def test_isolated_repay_falls_back_with_repay_side():
    adapter = _adapter(MarginMode.ISOLATED)
    calls: List[Dict[str, Any]] = []

    async def gone(_request):
        raise RuntimeError(_NOT_FOUND)

    async def unified(request):
        calls.append(dict(request))
        return {"code": "0", "data": [], "msg": ""}

    adapter._ex.private_post_account_quick_margin_borrow_repay = gone
    adapter._ex.private_post_account_borrow_repay = unified
    try:
        _run(adapter.margin_repay("USDT", D("10"), "BTC/USDT"))
    finally:
        _run(adapter.close())

    assert len(calls) == 1
    assert calls[0]["side"] == "repay"


def test_business_rejection_is_not_silently_swallowed():
    """业务拒绝（59307 不符合 VIP 贷款资格）不得当成端点下线去降级掩盖。"""
    adapter = _adapter(MarginMode.ISOLATED)
    unified_calls: List[Any] = []

    async def rejected(_request):
        raise RuntimeError('okx {"code":"59307","data":[],"msg":"You are not eligible for VIP loan"}')

    async def unified(request):  # pragma: no cover - 不应被调用
        unified_calls.append(request)
        return {"code": "0", "data": [], "msg": ""}

    adapter._ex.private_post_account_quick_margin_borrow_repay = rejected
    adapter._ex.private_post_account_borrow_repay = unified
    try:
        with pytest.raises(Exception) as info:
            _run(adapter.margin_borrow("USDT", D("10"), "BTC/USDT"))
    finally:
        _run(adapter.close())

    assert "59307" in str(info.value) or "eligible" in str(info.value)
    assert unified_calls == []


def test_zero_amount_borrow_is_noop_without_requests():
    adapter = _adapter(MarginMode.ISOLATED)
    calls: List[Any] = []

    async def quick(request):  # pragma: no cover
        calls.append(request)
        return {}

    adapter._ex.private_post_account_quick_margin_borrow_repay = quick
    try:
        _run(adapter.margin_borrow("USDT", D("0"), "BTC/USDT"))
    finally:
        _run(adapter.close())

    assert calls == []


# --------------------------------------------------------------------------- #
# 3. 利息：quick-margin history 404 -> 降级 interest-accrued（且只试一次）
# --------------------------------------------------------------------------- #

def test_interest_history_404_degrades_to_accrued():
    adapter = _adapter(MarginMode.ISOLATED)
    history_calls: List[Dict[str, Any]] = []

    async def gone(request):
        history_calls.append(dict(request))
        raise RuntimeError(_NOT_FOUND)

    async def accrued(ccy, symbol=None, since=None, limit=None, params=None):
        return ([{"interest": "0.01", "currency": "USDT", "interestRate": "0.00000115",
                  "timestamp": 1795285428462}] if ccy == "USDT" else [])

    adapter._ex.private_get_account_quick_margin_borrow_repay_history = gone
    adapter._ex.fetch_borrow_interest = accrued
    try:
        records = _run(adapter.fetch_borrow_interest("BTC/USDT"))
    finally:
        _run(adapter.close())

    # 命中 404 后不再对第二个币种重试（只查一次）
    assert len(history_calls) == 1, f"404 后不该对每个币种都重试，实际 {history_calls}"
    assert len(records) == 1
    assert records[0].currency == "USDT"
    assert records[0].amount == D("0.01")


def test_interest_history_other_errors_still_raise():
    """非 404 的失败（限频/5xx）必须上抛，不能静默返回"没有利息"。"""
    adapter = _adapter(MarginMode.ISOLATED)

    async def rate_limited(_request):
        raise RuntimeError('okx 429 Too Many Requests')

    adapter._ex.private_get_account_quick_margin_borrow_repay_history = rate_limited
    try:
        with pytest.raises(Exception) as info:
            _run(adapter.fetch_borrow_interest("BTC/USDT"))
    finally:
        _run(adapter.close())

    assert "429" in str(info.value) or "Many" in str(info.value)


def test_interest_history_rows_are_parsed_when_endpoint_works():
    """端点可用时仍按原路径解析带利息字段的行。"""
    adapter = _adapter(MarginMode.ISOLATED)

    async def history(request):
        return {
            "code": "0",
            "data": [{"ccy": request["ccy"], "interest": "0.005",
                      "interestRate": "0.00000115", "ts": "1795285428462"}],
            "msg": "",
        }

    adapter._ex.private_get_account_quick_margin_borrow_repay_history = history
    try:
        records = _run(adapter.fetch_borrow_interest("BTC/USDT"))
    finally:
        _run(adapter.close())

    assert len(records) == 2  # base + quote 各一条
    assert {r.currency for r in records} == {"BTC", "USDT"}
    assert all(r.amount == D("0.005") for r in records)
