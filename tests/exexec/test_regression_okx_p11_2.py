# -*- coding: utf-8 -*-
"""回归：OKX set-leverage 请求体不得带 ``posSide``。

审计缺陷（P11-2）：``OkxAdapter.prepare_margin`` 逐仓时走 ccxt 的
``set_leverage``，ccxt 4.5.93 对 ``mgnMode='isolated'`` **无条件**注入
``posSide='net'``（源码：``request['posSide'] = posSide``，默认 'net'；
传非法值只会 ``BadRequest``，参数无法抑制）。实测请求体：

    {"lever": 3, "mgnMode": "isolated", "instId": "BTC-USDT", "posSide": "net"}

而 OKX 官方文档（本次修复时重新抓取核对）：

* set-leverage 的 ``posSide`` 参数为 Conditional："Only required when margin
  mode is isolated in long/short mode for **FUTURES / SWAP**"，且取值表里
  只有 ``long`` / ``short``——``net`` 甚至不是合法值；
* MARGIN 的官方示例体 ``{"instId": "BTC-USDT", "lever": "5",
  "mgnMode": "isolated"}`` 不带 ``posSide``。

多余字段可能被判 51000 参数错误，让启动阶段 ``prepare_margin`` 直接失败
（runner.py 的启动序列会中断）。

修复后：适配器构造 client 时在传输层（``privatePostAccountSetLeverage``）
包一层剥掉 ``posSide``——本适配器只做现货杠杆，不存在需要该字段的
FUTURES/SWAP 多空场景；无论走 ccxt 的哪个入口，实际发出的请求体都是
文档形态。"已是目标状态"类消息仍视为成功（幂等）。

测试从**传输层**观测真实 wire body（替换 ``client.fetch``：捕获签名后的
请求体再立即失败），完全离线——修复前捕获到的请求体带 posSide（红），
修复后不带（绿）。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Tuple

import pytest

from exexec.config import ExchangeConfig
from exexec.exchanges import GridAuthError, GridExchangeError, OkxAdapter, Secrets
from exexec.models import MarginMode

pytestmark = pytest.mark.offline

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
    adapter._markets_loaded = True
    return adapter


def _run(coro):
    return asyncio.run(coro)


def _close(adapter) -> None:
    _run(adapter.close())


class _TransportCapture:
    """替换 ccxt 的 ``fetch``：捕获签名后的 (url, body) 再立即失败——
    请求在真实网络之前就停住，测试保持完全离线。"""

    def __init__(self) -> None:
        self.calls: List[Tuple[str, str]] = []

    async def __call__(self, url, method="GET", headers=None, body=None):
        self.calls.append((str(url), body if isinstance(body, str) else str(body)))
        raise RuntimeError("offline-stub")

    @property
    def bodies(self) -> List[Dict[str, Any]]:
        return [json.loads(text) for _, text in self.calls]


def _prepare_offline(adapter) -> List[Dict[str, Any]]:
    """离线跑一次 prepare_margin，返回传输层捕获到的请求体列表。"""
    transport = _TransportCapture()
    adapter._ex.fetch = transport
    try:
        with pytest.raises(GridExchangeError):
            _run(adapter.prepare_margin("BTC/USDT", adapter.margin_mode, 3))
    finally:
        _close(adapter)
    return transport.bodies


# --------------------------------------------------------------------------- #
# 缺陷本体：MARGIN 的 set-leverage wire body 必须与文档一致（无 posSide）
# --------------------------------------------------------------------------- #

def test_okx_prepare_margin_isolated_wire_body_has_no_pos_side():
    """逐仓：实际发出的 set-leverage 请求体 = {"instId","lever","mgnMode"}，
    不含 posSide（ccxt 默认会注入 'net'）。"""
    adapter = _adapter(MarginMode.ISOLATED)
    bodies = _prepare_offline(adapter)

    assert bodies, "必须发出 set-leverage 请求"
    assert bodies[0] == {
        "instId": "BTC-USDT",
        "lever": 3,
        "mgnMode": "isolated",
    }, f"set-leverage wire body 应为文档形态，实际 {bodies[0]}"
    for body in bodies:
        assert "posSide" not in body, (
            f"OKX 文档规定 MARGIN set-leverage 不得发送 posSide（仅 "
            f"FUTURES/SWAP 逐仓多空模式需要，且取值只有 long/short），"
            f"实际 {body}"
        )


def test_okx_prepare_margin_cross_wire_body_has_no_pos_side():
    """全仓：ccxt 本就不注入 posSide，但 wire body 仍须保持文档形态。"""
    adapter = _adapter(MarginMode.CROSS)
    bodies = _prepare_offline(adapter)

    assert bodies, "必须发出 set-leverage 请求"
    for body in bodies:
        assert "posSide" not in body
        assert body["mgnMode"] == "cross"
        assert body["instId"] == "BTC-USDT"


def test_okx_prepare_margin_hits_the_set_leverage_endpoint():
    """请求确实打到 /account/set-leverage（不是别的端点）。"""
    adapter = _adapter(MarginMode.ISOLATED)
    transport = _TransportCapture()
    adapter._ex.fetch = transport
    try:
        with pytest.raises(GridExchangeError):
            _run(adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 3))
    finally:
        _close(adapter)

    assert transport.calls, "必须发出请求"
    assert "set-leverage" in transport.calls[0][0]


def test_okx_prepare_margin_spot_is_still_noop():
    """``SPOT`` 直接返回，不发任何请求。"""
    adapter = _adapter(MarginMode.ISOLATED)
    transport = _TransportCapture()
    adapter._ex.fetch = transport
    try:
        _run(adapter.prepare_margin("BTC/USDT", MarginMode.SPOT, 3))
    finally:
        _close(adapter)

    assert transport.calls == []


def test_okx_prepare_margin_already_set_is_idempotent():
    """交易所回报"无需修改"类消息时视为成功，不抛异常。"""
    import ccxt

    adapter = _adapter(MarginMode.ISOLATED)

    async def already_set(request):
        raise ccxt.ExchangeError("okx Leverage not modified")

    adapter._ex.privatePostAccountSetLeverage = already_set
    try:
        _run(adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 3))
    finally:
        _close(adapter)


def test_okx_prepare_margin_real_errors_still_raise():
    """真正的失败（如鉴权错误）必须上抛，不能被幂等逻辑吞掉。"""
    import ccxt

    adapter = _adapter(MarginMode.ISOLATED)

    async def auth_error(request):
        raise ccxt.AuthenticationError("invalid api key")

    adapter._ex.privatePostAccountSetLeverage = auth_error
    try:
        with pytest.raises(GridAuthError):
            _run(adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 3))
    finally:
        _close(adapter)
