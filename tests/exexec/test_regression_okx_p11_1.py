# -*- coding: utf-8 -*-
"""回归：OKX 借/还端点必须按保证金模式分派（isolated=quick-margin，cross=manual）。

审计缺陷（P11-1）：``OkxAdapter._quick_margin`` 完全不看 ``self._margin_mode``，
cross 配置下也把借/还打到 quick-margin 端点。OKX 官方文档（本次修复时重新
抓取核对）：

* ``quickMgnType``："Quick Margin type, **Only applicable to Quick Margin Mode
  of isolated margin**"；
* 错误码 51152/51153/51154 均限定 "in Quick margin mode"；
* ``POST /api/v5/account/spot-manual-borrow-repay`` —— "Manual borrow / repay
  **Only applicable to Spot mode (enabled borrowing)**"，请求体只有
  ``{"ccy", "side", "amt"}``（没有 ``instId``，按币种记账）；
* set-leverage 文档佐证："MARGIN instruments under cross-margin trade mode
  and Spot mode (enabled borrow)" 即 MARGIN ``cross``。

因此 cross 配置下卖空借币与 auto_repay 走 quick-margin 必然被交易所拒绝。
修复后：``margin_borrow``/``margin_repay`` 经 :meth:`_borrow_or_repay` 分派——
``ISOLATED`` 走 quick-margin（CONTRACT §15 的原生端点约定不变），``CROSS``
走 spot-manual-borrow-repay。

测试**完全离线**：注入市场元数据、替换 ccxt 私有方法，绝不联网。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any, Dict, List

import pytest

from exexec.config import ExchangeConfig
from exexec.exchanges import (
    GridExchangeError,
    OkxAdapter,
    Secrets,
)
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
    "limits": {"amount": {"min": 0.00001}, "price": {}, "cost": {"min": None}},
}


def _adapter(mode: MarginMode) -> OkxAdapter:
    cfg = ExchangeConfig(name="okx")
    cfg.margin_mode = mode
    adapter = OkxAdapter(cfg, FAKE_SECRETS)
    adapter._ex.markets = {OKX_MARKET["symbol"]: OKX_MARKET}
    adapter._ex.markets_by_id = {OKX_MARKET["id"]: [OKX_MARKET]}
    adapter._ex.currencies = {"BTC": {"id": "BTC", "code": "BTC"},
                              "USDT": {"id": "USDT", "code": "USDT"}}
    adapter._markets_loaded = True
    return adapter


def _run(coro):
    return asyncio.run(coro)


def _close(adapter) -> None:
    _run(adapter.close())


class _Recorder:
    """记录某个 ccxt 端点收到的请求体；``forbid=True`` 时被调用即测试失败。"""

    def __init__(self, name: str, *, forbid: bool = False) -> None:
        self.name = name
        self.forbid = forbid
        self.calls: List[Dict[str, Any]] = []

    async def __call__(self, request):
        if self.forbid:  # pragma: no cover - 触发即断言失败
            raise AssertionError(f"不得调用 {self.name}，收到 {dict(request)}")
        self.calls.append(dict(request))
        return {"code": "0", "data": [dict(request)], "msg": ""}


# --------------------------------------------------------------------------- #
# 缺陷本体：cross 模式不得再打 quick-margin
# --------------------------------------------------------------------------- #

def test_okx_cross_borrow_and_repay_use_spot_manual_borrow_repay():
    """CROSS 配置：借/都必须打到 spot-manual-borrow-repay，且请求体按文档
    只有 ``ccy``/``side``/``amt``（没有 instId）；quick-margin 端点一次都不碰。"""
    adapter = _adapter(MarginMode.CROSS)
    quick = _Recorder("quick-margin-borrow-repay", forbid=True)
    manual = _Recorder("spot-manual-borrow-repay")
    adapter._ex.private_post_account_quick_margin_borrow_repay = quick
    adapter._ex.private_post_account_spot_manual_borrow_repay = manual
    try:
        _run(adapter.margin_borrow("USDT", D("10.5"), "BTC/USDT"))
        _run(adapter.margin_repay("USDT", D("4"), "BTC/USDT"))
    finally:
        _close(adapter)

    assert quick.calls == [], (
        f"quick-margin 端点仅适用于逐仓，cross 不得调用；实际 {quick.calls}"
    )
    assert manual.calls == [
        {"ccy": "USDT", "side": "borrow", "amt": "10.5"},
        {"ccy": "USDT", "side": "repay", "amt": "4"},
    ]
    for body in manual.calls:
        assert "instId" not in body, (
            "spot-manual-borrow-repay 按币种记账，请求体没有 instId 字段"
        )


def test_okx_isolated_borrow_still_uses_quick_margin():
    """ISOLATED 配置保持 CONTRACT §15 的原生 quick-margin 端点与请求体不变。"""
    adapter = _adapter(MarginMode.ISOLATED)
    quick = _Recorder("quick-margin-borrow-repay")
    manual = _Recorder("spot-manual-borrow-repay", forbid=True)
    adapter._ex.private_post_account_quick_margin_borrow_repay = quick
    adapter._ex.private_post_account_spot_manual_borrow_repay = manual
    try:
        _run(adapter.margin_borrow("USDT", D("10.5"), "BTC/USDT"))
    finally:
        _close(adapter)

    assert manual.calls == []
    assert quick.calls == [
        {"instId": "BTC-USDT", "ccy": "USDT", "side": "borrow", "amt": "10.5"},
    ]


def test_okx_cross_repay_surfaces_exchange_error():
    """cross 借/还同样要校验 OKX 响应 code：非 0 抛带 sCode 的适配器错误。"""
    adapter = _adapter(MarginMode.CROSS)

    async def failing(request):
        return {"code": "1", "data": [{"sCode": "51008", "sMsg": "insufficient balance"}],
                "msg": ""}

    adapter._ex.private_post_account_spot_manual_borrow_repay = failing
    try:
        with pytest.raises(GridExchangeError) as info:
            _run(adapter.margin_repay("USDT", D("1"), "BTC/USDT"))
    finally:
        _close(adapter)

    assert info.value.payload["sCode"] == "51008"


def test_okx_borrow_nonpositive_amount_is_noop_both_modes():
    """``amount <= 0`` 幂等 no-op 的约定在两种模式下都成立。"""
    for mode in (MarginMode.CROSS, MarginMode.ISOLATED):
        adapter = _adapter(mode)
        quick = _Recorder("quick-margin-borrow-repay", forbid=True)
        manual = _Recorder("spot-manual-borrow-repay", forbid=True)
        adapter._ex.private_post_account_quick_margin_borrow_repay = quick
        adapter._ex.private_post_account_spot_manual_borrow_repay = manual
        try:
            _run(adapter.margin_borrow("USDT", D("0"), "BTC/USDT"))
            _run(adapter.margin_repay("USDT", D("-1"), "BTC/USDT"))
        finally:
            _close(adapter)
        assert quick.calls == [] and manual.calls == []
