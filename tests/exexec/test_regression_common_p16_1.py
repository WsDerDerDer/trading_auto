# -*- coding: utf-8 -*-
"""回归：client order id 必须**只含字母数字**（OKX ``clOrdId`` 不接受 ``-``）。

缺陷（``src/exexec/exchanges/common.py:68`` / :func:`make_client_id`）
----------------------------------------------------------------------
``make_client_id`` 用 ``"-".join(parts)``（common.py:196）拼 id，产出形如
``"gb-7ba5aa66-3"`` 的字符串；模块注释还把 ``-`` 说成"两家交易所字符集
的交集"（common.py:66-68）。这个前提对 OKX 不成立：

* OKX 官方文档（docs-v5，``POST / Place order`` 的请求参数表 ``clOrdId``；
  同段说明也出现在 ``Get order details`` 的响应字段）原文：
  "A combination of case-sensitive alphanumerics, all numbers, or all
  letters of up to 32 characters."（本次实测抓取
  https://www.okx.com/docs-v5/en/ 得到该段；连字符不在合法字符集内，
  NautilusTrader 的 OKX 集成文档亦写明 "Hyphens (-) are rejected"）
* ccxt 的 OKX 适配器把这个 ``clientOrderId`` 原样塞进请求体：

      clientOrderId = self.safe_string_2(params, 'clOrdId', 'clientOrderId')
      ...
      request['clOrdId'] = clientOrderId
  （``.venv/lib/site-packages/ccxt/okx.py:3158`` / ``:3391``）；
  本仓库 ``okx.py:449-450`` 也是 ``params["clientOrderId"] = req.client_id``。

于是**所有 OKX live 订单**都会因非法 ``clOrdId`` 被拒（Binance 的
``newClientOrderId`` 才允许 ``-``）。未做真实下单验证（仓库禁止实盘）。

旁证：``docs/EVENTS.md`` 里的 ``client_id`` 示例全是纯字母数字
（``"gbBTCUSDTr0"``、``"gbBTCUSDTwarmup"``），即文档早已假定不出现 ``-``；
实现层的连字符格式反而与自家文档不一致。

修复
----
``make_client_id`` 改为只用 ``[A-Za-z0-9]``，并用**字段内标记**而不是
分隔符保证可区分：``<prefix>`` + sha1(symbol)[:8] + ``l<level>`` +
可选 ``x<extra>``。``l``/``x`` 是字母（合法），且 level 是连续十进制
数字、只能被 ``x`` 或字符串结尾终止，因此 ``(level=1, extra="2")`` 与
``(level=12)`` 这类不同入参不会撞号。超长时退回整体摘要，绝不截断出碰撞。

本文件同时验证端到端：OKX 适配器最终发出的请求体里 ``clOrdId`` 就是
``make_client_id`` 的返回值，且只含字母数字。
"""

from __future__ import annotations

import asyncio
import re
from decimal import Decimal

import pytest

from exexec.config import ExchangeConfig
from exexec.exchanges import Secrets, build_adapter
from exexec.exchanges.common import CLIENT_ID_MAX_LEN, make_client_id
from exexec.models import OrderRequest, Side

pytestmark = pytest.mark.offline

#: OKX 文档对 ``clOrdId`` 的合法形态：1..32 个大小写字母/数字。
_ALNUM = re.compile(r"[A-Za-z0-9]{1,32}")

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
    """构造一个"已 load_markets"的 OKX 适配器（完全离线，不联网）。"""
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


def test_client_id_is_alphanumeric_only():
    """核心断言：修复前 ``"gb-7ba5aa66-3"`` 含 ``-``，OKX 会整单拒绝。"""
    client_id = make_client_id("gb", "BTC/USDT", 3)
    assert _ALNUM.fullmatch(client_id), f"{client_id!r} 不是 OKX 合法 clOrdId"
    assert "-" not in client_id
    assert "_" not in client_id
    assert len(client_id) <= CLIENT_ID_MAX_LEN


def test_client_id_deterministic_and_distinct():
    first = make_client_id("gb", "BTC/USDT", 3)
    assert make_client_id("gb", "BTC/USDT", 3) == first
    assert make_client_id("gb", "ETH/USDT", 3) != first
    assert make_client_id("gb", "BTC/USDT", 4) != first
    assert make_client_id("gb", "BTC/USDT", 3, extra="r3") != first


def test_client_id_level_and_extra_never_collide():
    """``l<level>`` + ``x<extra>`` 必须对 (level, extra) 单射。

    旧实现的 ``level=1, extra="2"`` -> ``...-1-2``、``level=12`` ->
    ``...-12``（恰好不同）；但去掉分隔符后朴素拼接会让 ``1|2`` 与 ``12``
    撞号。这里把易混组合全部算一遍，要求两两不同。
    """
    combos = [
        (1, "2"),
        (12, None),
        (1, "23"),
        (12, "3"),
        (1, None),
        (1, "r1"),
        (11, "r1"),
    ]
    ids = {make_client_id("gb", "BTC/USDT", level, extra=extra)
           for level, extra in combos}
    assert len(ids) == len(combos), f"撞号：{sorted(ids)}"
    assert all(_ALNUM.fullmatch(item) for item in ids)


def test_client_id_sanitizes_hyphen_in_prefix_and_extra():
    """调用方传入的 ``-`` 也必须被剔除，不能漏进 clOrdId。"""
    client_id = make_client_id("g-b!", "BTC/USDT", 0, extra="r-1")
    assert _ALNUM.fullmatch(client_id), client_id
    assert client_id.startswith("gb")


def test_client_id_length_capped_without_breaking_alnum():
    # ``extra`` 上限 8 字符 + prefix 上限 8 字符 + 摘要 8 + 标记/数字：
    # 正常情况下限长路径只是"safety net"。这里用超长 level 逼出摘要路径。
    long_id = make_client_id(
        "verylongprefix", "BTC/USDT", 123456789012345, extra="retry-42"
    )
    assert len(long_id) <= CLIENT_ID_MAX_LEN
    assert _ALNUM.fullmatch(long_id), long_id
    # 超长走整体摘要路径时仍然确定
    assert make_client_id("verylongprefix", "BTC/USDT", 123456789012345,
                          extra="retry-42") == long_id
    # 截断不能把两个不同入参压成同一个 id（撞号会被交易所判重 51016）
    other = make_client_id("verylongprefix", "BTC/USDT", 123456789012346,
                           extra="retry-42")
    assert other != long_id
    assert _ALNUM.fullmatch(other), other


def test_client_id_rejects_negative_level():
    with pytest.raises(ValueError):
        make_client_id("gb", "BTC/USDT", -1)


def test_okx_request_body_carries_alphanumeric_clordid():
    """端到端：runner 生成的 id 经 OKX 适配器进入请求体 ``clOrdId``。

    ccxt 把 ``params['clientOrderId']`` 映射为 ``request['clOrdId']``
    （``.venv/lib/site-packages/ccxt/okx.py:3391``），所以请求体里的值就是
    交易所看到的 clOrdId——这里直接断言它的字符集。
    """
    adapter = _okx_adapter()
    captured = []

    async def fake_batch(request):
        captured.append(request)
        return {
            "code": "1",
            "data": [{"clOrdId": "gb-x", "ordId": "777", "sCode": "0", "sMsg": ""}],
            "msg": "",
        }

    adapter._ex.privatePostTradeBatchOrders = fake_batch
    client_id = make_client_id("gb", "BTC/USDT", 3)
    req = OrderRequest(
        symbol="BTC/USDT",
        side=Side.BUY,
        qty=Decimal("0.001"),
        price=Decimal("50000"),
        post_only=True,
        client_id=client_id,
        margin=False,
    )

    async def scenario():
        try:
            return await adapter.create_order(req)
        finally:
            await adapter.close()

    asyncio.run(scenario())

    assert captured, "适配器没有发出下单请求"
    body = captured[0][0]
    assert body["clOrdId"] == client_id
    assert _ALNUM.fullmatch(body["clOrdId"]), f"OKX 会拒绝 {body['clOrdId']!r}"
