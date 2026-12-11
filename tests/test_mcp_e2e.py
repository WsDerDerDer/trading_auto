# -*- coding: utf-8 -*-
"""MCP 端到端回环测试：真的起一个 stdio 子进程，像 ZCode 那样握手、列工具、逐个调用。

这是唯一能证明「注册到 config.json 后 agent 能用」的测试——单元测试只证明函数对，
这里证明协议层也对（工具可见、schema 合法、返回能序列化、错误不炸连接）。
"""
import asyncio
import json
import os
import sys

import pytest

mcp = pytest.importorskip("mcp")
ClientSession = mcp.ClientSession
StdioServerParameters = mcp.StdioServerParameters
stdio_client = pytest.importorskip("mcp.client.stdio").stdio_client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = os.path.join(ROOT, "src", "exdata", "server.py")

EXPECTED_TOOLS = {
    "ex_list_instruments", "ex_instrument_spec", "ex_tickers", "ex_orderbook",
    "ex_klines", "ex_technicals",
    "ex_funding", "ex_open_interest", "ex_long_short",
    "ex_leverage_tiers", "ex_health", "ex_macro_regime",
    "ex_news_search", "ex_econ_calendar", "ex_verify_narrative",
}


def _run(coro_factory):
    return asyncio.run(coro_factory())


async def _session(handler):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    params = StdioServerParameters(command=sys.executable, args=[SERVER], cwd=ROOT, env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            return await handler(session, init)


def _payload(result):
    """把 CallToolResult 还原成 dict：优先 structuredContent，退回解析文本。"""
    if result.structured_content is not None:
        return result.structured_content
    for block in result.content:
        if block.type == "text":
            return json.loads(block.text)
    raise AssertionError("工具没有任何输出")


def test_handshake_and_tool_list():
    async def handler(session, init):
        assert init.server_info.name == "exchange-data"
        tools = await session.list_tools()
        names = {t.name for t in tools.tools}
        assert names == EXPECTED_TOOLS, "工具集不符: %s" % (names ^ EXPECTED_TOOLS,)
        for t in tools.tools:
            assert t.description and len(t.description) > 20, "%s 缺描述" % t.name
            assert t.input_schema.get("type") == "object"
        return names

    assert _run(lambda: _session(handler)) == EXPECTED_TOOLS


def test_every_tool_callable_end_to_end():
    """逐个真调：断言 ok=True 且关键字段存在。任何异常都会让测试失败。"""
    async def handler(session, init):
        results = {}

        async def call(name, args):
            res = await session.call_tool(name, args)
            assert not res.is_error, "%s 返回 isError: %s" % (name, res.content)
            payload = _payload(res)
            assert isinstance(payload, dict)
            assert "ok" in payload, "%s 缺 ok 字段" % name
            results[name] = payload
            return payload

        # 1 标的清单：三家市场都要能列
        for mtype, exch in (("futures", "binance"), ("futures", "okx"), ("spot", "okx")):
            p = await call("ex_list_instruments", {"exchange": exch, "market_type": mtype,
                                                   "base": "BTC"})
            assert p["ok"] and p["count"] >= 1, "%s/%s 没列到 BTC" % (exch, mtype)

        # 2 精确规格：三个市场各一个
        p = await call("ex_instrument_spec",
                       {"symbols": ["BTCUSDT", "BTC-USDT-SWAP", "BTC-USDT"],
                        "market_type": "futures"})
        assert p["ok"] and p["count"] == 3
        envs = {i["symbol"]: i for i in p["instruments"]}
        assert envs["BTC/USDT:USDT"]["tick_size"] == 0.1
        assert envs["BTC-USDT-SWAP"]["contract_value"] == 0.01

        # 3 行情（精确 + 榜单）
        p = await call("ex_tickers", {"symbols": ["BTCUSDT", "BTC-USDT-SWAP"]})
        assert p["ok"] and p["count"] == 2
        for t in p["tickers"]:
            assert t["last"] > 0
            assert t["mark_price"] is not None, "%s 合约应有标记价" % t["symbol"]
        p = await call("ex_tickers", {"market_type": "futures", "quote": "USDT", "limit": 5})
        assert p["count"] == 5
        vols = [t["quote_volume_24h"] for t in p["tickers"]]
        assert vols == sorted(vols, reverse=True), "榜单未按成交额降序"

        # 4 盘口：滑点必须真的算出来，且价差为正
        for s in ("BTCUSDT", "BTC-USDT-SWAP"):
            p = await call("ex_orderbook", {"symbol": s, "depth": 10})
            assert p["ok"] and p["best_ask"] >= p["best_bid"]
            assert p["spread_bp"] >= 0
            assert p["slippage_probe"]["buy"]["vwap"] >= p["best_ask"] * 0.999
            assert p["slippage_probe"]["sell"]["vwap"] <= p["best_bid"] * 1.001

        # 5 K 线：正序 + OHLC 自洽
        for args in ({"symbol": "BTCUSDT"}, {"symbol": "BTC-USDT-SWAP"},
                     {"symbol": "BTCUSDT", "market_type": "spot"}):
            p = await call("ex_klines", dict(args, timeframe="1h", limit=10))
            rows = p["klines"]
            assert len(rows) == 10
            assert [r["ts"] for r in rows] == sorted(r["ts"] for r in rows), "K 线未按时间正序"
            for r in rows:
                assert r["low"] <= r["open"] <= r["high"]
                assert r["low"] <= r["close"] <= r["high"]

        # 6 技术指标：三个市场都要能算，且默认只用已收盘 bar
        for args in ({"symbols": ["BTCUSDT"]},
                     {"symbols": ["BTC-USDT-SWAP"]},
                     {"symbols": ["BTC-USDT"], "exchange": "okx", "market_type": "spot"}):
            p = await call("ex_technicals", dict(args, timeframe="1h", limit=260))
            assert p["ok"] and p["count"] == 1, p
            inst = p["instruments"][0]
            assert inst["basis"] == "closed_bars_only"
            assert inst["close"] > 0
            # EMA200 要有值就必须 warmup 为 True，两者不能不一致
            assert (inst["trend"]["ema200"] is not None) == inst["warmup"]["ema200"]
            assert inst["volatility"]["atr14"] > 0
            assert inst["momentum"]["rsi14"] is not None
            assert 0 <= inst["momentum"]["rsi14"] <= 100
            assert inst["levels"]["prev_day"]["high"] >= inst["levels"]["prev_day"]["low"]

        # 6b 盘中口径必须显式标注
        p = await call("ex_technicals", {"symbols": ["BTCUSDT"], "timeframe": "1h",
                                         "limit": 260, "include_unclosed": True})
        assert p["instruments"][0]["basis"] in ("closed_bars_only", "includes_unclosed_bar")

        # 6c groups 过滤真的少算
        p = await call("ex_technicals", {"symbols": ["BTCUSDT"], "limit": 200,
                                         "groups": ["momentum"]})
        inst = p["instruments"][0]
        assert "momentum" in inst and "volatility" not in inst

        # 7 资金费：倒计时必须为正
        for s in ("BTCUSDT", "BTC-USDT-SWAP"):
            p = await call("ex_funding", {"symbol": s, "history_limit": 5})
            assert p["current"]["funding_rate"] is not None
            assert p["current"]["seconds_to_next_funding"] is not None
            assert 0 <= p["current"]["seconds_to_next_funding"] <= 8 * 3600 + 60
            assert len(p["history"]) == 5

        # 8 OI
        for s in ("BTCUSDT", "BTC-USDT-SWAP"):
            p = await call("ex_open_interest", {"symbol": s, "timeframe": "1h", "limit": 5})
            assert p["current"]["oi_base"] > 0
            assert len(p["history"]) == 5

        # 9 多空比
        p = await call("ex_long_short", {"symbol": "BTCUSDT", "timeframe": "1h", "limit": 5})
        assert p["ok"] and p["latest"]
        assert set(p["latest"]) == {"global_account_ratio", "top_account_ratio",
                                    "top_position_ratio", "taker_buy_sell"}
        p = await call("ex_long_short", {"symbol": "BTC-USDT-SWAP", "timeframe": "1h", "limit": 5})
        assert p["latest"] and len(p["latest"]) >= 3

        # 10 杠杆档位
        p = await call("ex_leverage_tiers", {"symbol": "BTCUSDT"})
        assert p["tier_count"] >= 5 and p["max_leverage"] >= 20
        p = await call("ex_leverage_tiers", {"symbol": "BTC-USDT-SWAP"})
        assert p["tier_count"] >= 5

        # 11 健康
        p = await call("ex_health", {})
        assert p["ok"] and p["reachable"] >= 1
        for c in p["checks"]:
            assert "latency_ms" in c

        # 12 宏观状态：只查一个篮子 + 不取资金费，避免 E2E 太慢
        p = await call("ex_macro_regime", {"baskets": ["equity_core"], "limit": 40,
                                           "timeframe": "1d", "include_funding": False})
        assert p["ok"], p
        assert p["regime"] in ("risk_off_systemic", "risk_off_broad", "risk_off_mild",
                              "risk_on", "mixed", "liquidity_squeeze", "rate_shock")
        assert p["breadth"]["sample"] >= 3
        # closed 口径不得引用未收盘 bar
        assert p["breadth"]["basis"] == "closed"
        for inst in p["instruments"]:
            assert inst["bar_closed"] is True

        # 13 新闻搜索：第三方 RSS 偶发限流，限流时跳过内容断言
        p = await call("ex_news_search", {"preset": "fed", "limit": 5,
                                          "include_feeds": False})
        if p.get("ok"):
            assert p["count"] >= 1
            for it in p["items"]:
                assert it["title"] and "link" in it
        else:
            assert p["error"]["code"] in ("upstream_error", "rate_limited"), p

        # 14 事件日历：第三方源限流很硬（约每分钟数次就 429），
        # 这是上游可用性问题而非本工具缺陷，因此限流时跳过内容断言。
        p = await call("ex_econ_calendar", {"impact": "High", "limit": 10})
        if p.get("ok"):
            for ev in p["events"]:
                assert ev["title"] and "impact" in ev
        else:
            assert p["error"]["code"] in ("upstream_error", "rate_limited"), p

        # 15 叙事校验：吃上一步的新闻 + 宏观读数
        p = await call("ex_verify_narrative", {
            "headlines": ["Fed hawkish rate hike bets rise", "gold slides on rate hike fears"],
            "macro_result": {
                "ok": True,
                "flight_to_quality": {"haven_median_pct": -4.3, "risk_median_pct": -3.5},
                "liquidity_stress": {"funding_sector_median_pct": -2.5,
                                     "equity_core_median_pct": -3.6},
                "instruments": [{"basket": "equity_core", "funding_rate_pct": 0.0001}],
            },
        })
        assert p["ok"], p
        assert p["verdict"] in ("narrative_consistent_with_price",
                                "narrative_conflicts_with_price", "unverified")
        assert p["observables"]["haven_down"] is True

        return results

    results = _run(lambda: _session(handler))
    assert len(results) == len(EXPECTED_TOOLS)


def test_error_paths_return_structured_errors():
    """两层错误契约（这两种都必须可读，且都不能让连接挂掉）：

    - 业务错误（标的不存在、参数超上限、现货没有衍生数据）→ {ok:false,error:{...}}，
      协议层 isError=False，agent 能读到 hint 并自我纠正。
    - schema 错误（exchange 不在 enum 里）→ 协议层 isError=True，
      但消息必须直接点名允许值，agent 看得懂就能改。
    """
    async def handler(session, init):
        cases = [
            # 解析不到真实标的 → not_found（旧版误报 bad_argument）
            ("ex_instrument_spec", {"symbols": ["NOTAREALCOIN"]}, "not_found"),
            ("ex_klines", {"symbol": "BTCUSDT", "timeframe": "7h"}, "bad_argument"),
            ("ex_klines", {"symbol": "BTC-USDT-SWAP", "limit": 9999}, "bad_argument"),
            # depth 不再报错而是就近取到服务端合法档位（实测合约只接受固定档位），
            # 所以换一个真正无法满足的：OKX 超过 400 是硬上限
            ("ex_orderbook", {"symbol": "BTC-USDT-SWAP", "depth": 99999}, "bad_argument"),
            ("ex_long_short", {"symbol": "BTCUSDT", "market_type": "spot"}, "unsupported"),
            ("ex_tickers", {"symbols": ["NOTAREALCOIN"]}, "not_found"),
            ("ex_leverage_tiers", {"symbol": "BTCUSDT", "market_type": "spot"}, "unsupported"),
            # 技术指标：标的不存在 → not_found（不是 no_data，也不能是 ok:true/空）
            ("ex_technicals", {"symbols": ["NOTAREALCOIN"]}, "not_found"),
            # 现货没有资金费，但技术指标现货必须有——这条保证别把现货误挡掉
        ]
        seen = []
        for name, args, want_code in cases:
            res = await session.call_tool(name, args)
            assert not res.is_error, "%s 不该在协议层报错" % name
            payload = _payload(res)
            assert payload["ok"] is False, "%s 应返回 ok=false，实际: %s" % (name, payload)
            err = payload["error"]
            assert err["code"] == want_code, "%s 期望 %s 实际 %s" % (name, want_code, err["code"])
            assert err.get("message")
            seen.append((name, args, err["code"]))

        # schema 层：非法 exchange 被 enum 挡住，消息里要出现允许值
        res = await session.call_tool("ex_tickers",
                                      {"symbols": ["BTCUSDT"], "exchange": "kraken"})
        assert res.is_error is True
        text = " ".join(c.text for c in res.content if c.type == "text")
        assert "binance" in text and "okx" in text, "枚举错误没告诉模型允许值: %s" % text

        # 反过来：合法 enum 必须能过
        res = await session.call_tool("ex_tickers",
                                      {"symbols": ["BTCUSDT"], "exchange": "okx"})
        assert res.is_error is False
        assert _payload(res)["ok"] is True
        return seen

    seen = _run(lambda: _session(handler))
    assert len(seen) == 8


def test_enum_is_declared_in_schema():
    """枚举要写进 schema，让模型在调用前就看到允许值，而不是调用后吃报错。

    Optional[Literal[...]] 会被展成 {"anyOf": [{enum: [...]}, {type: null}]}，
    所以要在 anyOf 里找 enum，不能直接取 properties[x]["enum"]。
    """
    def find_enum(prop):
        if "enum" in prop:
            return prop["enum"]
        for branch in prop.get("anyOf", []) or []:
            if "enum" in branch:
                return branch["enum"]
        return None

    async def handler(session, init):
        tools = {t.name: t for t in (await session.list_tools()).tools}
        props = tools["ex_tickers"].input_schema["properties"]
        assert find_enum(props["exchange"]) == ["binance", "okx"]
        assert find_enum(props["market_type"]) == ["futures", "spot"]
        return True

    assert _run(lambda: _session(handler)) is True


def test_instruments_spec_partial_failure_is_isolated():
    """一批里混入一个坏标的，好的那些仍要返回——不能让一个 typo 毁掉整次查询。"""
    async def handler(session, init):
        res = await session.call_tool("ex_instrument_spec",
                                      {"symbols": ["BTCUSDT", "NOTAREALCOIN", "ETHUSDT"]})
        payload = _payload(res)
        assert payload["ok"] is True
        assert payload["count"] == 2
        assert payload["failed"] and payload["failed"][0]["symbol"] == "NOTAREALCOIN"
        return payload

    payload = _run(lambda: _session(handler))
    assert [i["base"] for i in payload["instruments"]] == ["BTC", "ETH"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
