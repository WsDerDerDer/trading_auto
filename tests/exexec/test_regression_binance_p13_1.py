# -*- coding: utf-8 -*-
"""回归测试 P13：Binance 沙盒（testnet）+ 杠杆模式必须在启动阶段被明确拦截。

评审发现的缺陷（修复前 ``binance.py`` 的 ``prepare_margin``）：

    Binance 测试网（testnet.binance.vision）没有 sapi 端点——ccxt 实测
    ``set_sandbox_mode(True)`` 后 ``urls['sapi']`` 为 ``None``，任何 sapi 调用
    （杠杆余额、下单、借贷）都在发起网络请求前抛
    ``NotSupported: binance does not have a testnet/sandbox URL for sapi
    endpoints``。``prepare_margin`` 的降级路径又调 ``fetch_balance``（margin
    参数），于是 ``--live`` + sandbox + 杠杆配置在启动阶段必然失败，且报错
    被包装得像一次网络/权限故障；``validate_config`` 也不拦截该组合。

修复：``prepare_margin`` 对非 spot 模式在进入**任何**端点尝试之前检查
``self.sandbox``，直接抛 :class:`GridNotSupported`，消息写明测试网限制并给
出两条出路（``exchange.sandbox=False`` 真网小额度 / ``margin_mode=spot``）。

离线性说明：``set_sandbox_mode`` 与 sapi URL 缺失都是 ccxt 客户端行为
（实测 ``NotSupported`` 在发请求前抛出），本测试再把相关端点方法替换成
记录调用的假函数，绝不联网。
"""

from __future__ import annotations

import asyncio

import pytest

import ccxt

import exexec.config as config
from exexec.exchanges import BinanceAdapter, GridNotSupported, Secrets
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


def _make_adapter(mode: MarginMode, sandbox: bool) -> BinanceAdapter:
    cfg = config.ExchangeConfig(name="binance", sandbox=sandbox)
    cfg.margin_mode = mode
    cfg.symbol = "BTC/USDT"
    adapter = BinanceAdapter(cfg, SECRETS, sandbox=sandbox)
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


def _install_fakes(adapter: BinanceAdapter, calls: list) -> None:
    """把 set_margin_mode / set_leverage / fetch_balance 换成记录型假函数。

    ``fetch_balance`` 假函数模拟沙盒下的真实行为：sapi 端点 URL 缺失，
    ccxt 在发请求前抛 NotSupported。合约方法假函数模拟 ccxt 对现货交易对
    的 ``setMarginType() supports linear and inverse contracts only``。
    """
    async def fake_set_margin_mode(mode, symbol):
        calls.append(("set_margin_mode", mode, symbol))
        raise ccxt.NotSupported(
            "setMarginType() supports linear and inverse contracts only")

    async def fake_set_leverage(leverage, symbol, params=None):
        calls.append(("set_leverage", leverage, symbol))
        raise ccxt.NotSupported(
            "setLeverage() supports linear and inverse contracts only")

    async def fake_fetch_balance(params=None):
        calls.append(("fetch_balance", dict(params or {})))
        raise ccxt.NotSupported(
            "binance does not have a testnet/sandbox URL for sapi endpoints")

    adapter._ex.set_margin_mode = fake_set_margin_mode
    adapter._ex.set_leverage = fake_set_leverage
    adapter._ex.fetch_balance = fake_fetch_balance


@pytest.mark.parametrize("mode", [MarginMode.ISOLATED, MarginMode.CROSS])
def test_sandbox_margin_prepare_margin_rejected_before_any_endpoint_call(mode):
    """沙盒 + 杠杆：启动阶段抛明确 GridNotSupported，且不发起任何端点调用。

    修复前（红态）：prepare_margin 先尝试 set_margin_mode/set_leverage
    （各记一次调用），降级路径再调 fetch_balance，被 ccxt 的
    "does not have a testnet/sandbox URL for sapi endpoints" 打死并包装成
    一条像网络故障的报错——既发起过端点尝试，消息也没有出路。
    """
    adapter = _make_adapter(mode, sandbox=True)
    calls: list = []
    _install_fakes(adapter, calls)
    try:
        with pytest.raises(GridNotSupported) as info:
            asyncio.run(adapter.prepare_margin("BTC/USDT", mode, 3))
    finally:
        _close(adapter)

    # 1) 拦截发生在任何端点尝试之前（set_margin_mode/set_leverage/
    #    fetch_balance 都不该被调用）。
    assert calls == [], f"沙盒下不应发起任何端点调用，实际: {calls}"

    # 2) 消息必须写明测试网限制并给出可执行的出路（真网 / 改 spot）。
    message = str(info.value)
    assert "测试网" in message
    assert "sapi" in message.lower()
    assert f"margin_mode={mode.value}" in message
    assert "spot" in message  # 出路之一：改 margin_mode=spot

    # 3) 结构化原因可被上层（runner 启动失败日志）直接消费。
    assert info.value.payload["sandbox"] is True
    assert info.value.payload["margin_mode"] == mode.value
    assert info.value.payload["symbol"] == "BTC/USDT"
    assert info.value.operation == "prepare_margin"


def test_sandbox_spot_prepare_margin_still_succeeds():
    """沙盒 + 纯现货不受影响：SPOT 模式直接返回，不碰任何杠杆端点。"""
    adapter = _make_adapter(MarginMode.SPOT, sandbox=True)
    calls: list = []
    _install_fakes(adapter, calls)
    try:
        result = asyncio.run(adapter.prepare_margin("BTC/USDT", MarginMode.SPOT, 1))
    finally:
        _close(adapter)

    assert result is None
    assert calls == []


def test_live_margin_prepare_margin_degraded_path_intact():
    """非沙盒 + 杠杆：原有降级路径保持不变（现货对上合约方法必 NotSupport，
    降级为一次杠杆账户只读校验并成功返回）。"""
    adapter = _make_adapter(MarginMode.ISOLATED, sandbox=False)
    calls: list = []

    async def fake_set_margin_mode(mode, symbol):
        calls.append(("set_margin_mode", mode, symbol))
        raise ccxt.NotSupported(
            "setMarginType() supports linear and inverse contracts only")

    async def fake_set_leverage(leverage, symbol, params=None):
        calls.append(("set_leverage", leverage, symbol))
        raise ccxt.NotSupported(
            "setLeverage() supports linear and inverse contracts only")

    async def fake_fetch_balance(params=None):
        calls.append(("fetch_balance", dict(params or {})))
        return {}

    adapter._ex.set_margin_mode = fake_set_margin_mode
    adapter._ex.set_leverage = fake_set_leverage
    adapter._ex.fetch_balance = fake_fetch_balance
    try:
        result = asyncio.run(
            adapter.prepare_margin("BTC/USDT", MarginMode.ISOLATED, 3))
    finally:
        _close(adapter)

    assert result is None
    assert [name for name, *_ in calls] == [
        "set_margin_mode", "set_leverage", "fetch_balance"]
    assert calls[-1][1] == {"type": "margin", "marginMode": "isolated"}
