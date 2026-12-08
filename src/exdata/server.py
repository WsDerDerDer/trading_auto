# -*- coding: utf-8 -*-
"""MCP 服务入口（stdio）。工具名统一 ex_ 前缀，避免与其它服务撞名。

设计约定（给后来改代码的人）：
- 工具**永不抛异常**：可预期失败一律 `{"ok": false, "error": {...}}`。
  agent 拿到 error.code 就能决定是改参数重试还是换标的。
- 每个工具都返回 `ok` 字段，模型可以据此先判断再解析。
- 所有时间同时给 epoch ms 与 ISO8601(UTC)，避免时区歧义。
- 返回值里带 `_meta` 说明数据口径（size 单位、缓存/限频），让模型别按错单位算。
- 所有 `@server.tool` 均为 `async def`，通过 `asyncio.to_thread` 卸载同步 HTTP/计算，不阻塞事件循环。
"""
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Literal, Optional  # noqa: E402

try:
    from mcp.server.mcpserver import MCPServer  # noqa: E402
except ImportError:  # pragma: no cover
    class MCPServer:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            self._tools = {}

        def tool(self, name=None, description=None, **kwargs):
            def decorator(fn):
                self._tools[name or fn.__name__] = fn
                return fn
            return decorator

        def run(self, *args, **kwargs):
            raise RuntimeError("mcp 未安装，无法启动 MCP 服务")

from exdata import api, errors, macro, news  # noqa: E402

logger = logging.getLogger(__name__)

SERVER_VERSION = "1.0.0"
MAX_SYMBOLS = 100

server = MCPServer(
    name="exchange-data",
    version=SERVER_VERSION,
    instructions=(
        "只读的交易所行情/衍生数据工具集，覆盖 Binance 与 OKX 的合约(futures)与现货(spot)。"
        "全部工具不涉及下单或账户，只读公开数据。"
        "典型用法：先用 ex_list_instruments 定位标的，用 ex_instrument_spec 拿下单规格"
        "（tick/step/最小名义额），再取行情、盘口、K 线、资金费、持仓量、多空比。"
        "失败时返回 {ok:false, error:{code,message,hint}}，按 hint 调参重试。"
    ),
)

MarketType = Literal["futures", "spot"]
ExchangeName = Literal["binance", "okx"]


def _validate_symbols_limit(symbols: Optional[list[str]], max_len: int = MAX_SYMBOLS) -> None:
    if symbols is not None and len(symbols) > max_len:
        raise errors.bad_argument(
            "symbols 数量不能超过 %d 个（当前 %d 个）" % (max_len, len(symbols)),
            hint="请分批查询，每批最多 %d 个标的。" % (max_len,),
            max_symbols=max_len,
            received=len(symbols),
        )


def _wrap(fn, *args, **kwargs):
    """同步错误边界：可预期失败转成结构化错误，意外异常记录日志并兜住。"""
    try:
        return fn(*args, **kwargs)
    except errors.ExDataError as exc:
        return exc.to_dict()
    except Exception as exc:  # noqa: BLE001 - 工具边界必须兜底
        logger.exception("MCP tool %s raised unexpected error", getattr(fn, "__name__", repr(fn)))
        return {"ok": False,
                "error": {"code": "internal_error",
                          "message": "%s: %s" % (type(exc).__name__, str(exc)[:300]),
                          "hint": "这是本工具的 bug 或上游返回了未预期的结构；"
                                  "先用 ex_health 确认连通性，再重试一次。"}}


async def _wrap_async(fn, *args, **kwargs):
    """异步错误边界：通过 asyncio.to_thread 卸载同步 I/O，避免阻塞事件循环。"""
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except errors.ExDataError as exc:
        return exc.to_dict()
    except Exception as exc:  # noqa: BLE001 - 工具边界必须兜底
        logger.exception("MCP tool %s raised unexpected error", getattr(fn, "__name__", repr(fn)))
        return {"ok": False,
                "error": {"code": "internal_error",
                          "message": "%s: %s" % (type(exc).__name__, str(exc)[:300]),
                          "hint": "这是本工具的 bug 或上游返回了未预期的结构；"
                                  "先用 ex_health 确认连通性，再重试一次。"}}


@server.tool(
    name="ex_list_instruments",
    description=(
        "列出 Binance / OKX 的合约或现货交易标的，可按 base/quote/关键字/合约类型过滤。"
        "不传 exchange 就两家都列。用于「有哪些标的」「某币在哪儿有合约」这类摸底。"
        "返回标的清单（不含价格）；要看价格用 ex_tickers。"
    ),
)
async def ex_list_instruments(
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
    base: Optional[str] = None,
    quote: Optional[str] = None,
    search: Optional[str] = None,
    contract_type: Optional[str] = None,
    limit: int = 200,
) -> dict[str, Any]:
    """contract_type 例：PERPETUAL / TRADIFI_PERPETUAL / SWAP / INVERSE_SWAP。"""
    return await _wrap_async(
        api.list_instruments, exchange=exchange, market_type=market_type, base=base,
        quote=quote, search=search, contract_type=contract_type, limit=limit,
    )


@server.tool(
    name="ex_instrument_spec",
    description=(
        "取标的的**下单精确规格**：tick_size（价格最小变动）、step_size（数量最小步长）、"
        "min_qty、min_notional（最小名义额）、合约面值 contract_value、最大杠杆、状态。"
        "下单/算仓位前必须先调这个，不要凭印象假设精度。支持一次查多个标的（最多 100 个）。"
    ),
)
async def ex_instrument_spec(
    symbols: list[str],
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
) -> dict[str, Any]:
    """symbols 例：["BTCUSDT"] / ["BTC/USDT:USDT"] / ["BTC-USDT-SWAP"]。"""
    try:
        _validate_symbols_limit(symbols)
    except errors.ExDataError as exc:
        return exc.to_dict()
    return await _wrap_async(
        api.instrument_spec, symbols=symbols, exchange=exchange, market_type=market_type,
    )


@server.tool(
    name="ex_tickers",
    description=(
        "24h 行情：最新价、买卖一、涨跌幅、成交量、成交额。合约另带标记价/指数价/资金费率/"
        "下次结算时间。传 symbols 精确查（最多 100 个）；不传则按成交额出榜单（可用 quote 过滤本币）。"
    ),
)
async def ex_tickers(
    symbols: Optional[list[str]] = None,
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
    quote: Optional[str] = "USDT",
    sort_by: Optional[str] = "quote_volume_24h",
    limit: int = 50,
) -> dict[str, Any]:
    """榜单模式只查一家（默认 binance futures）；指定 symbols 时可跨家。"""
    try:
        _validate_symbols_limit(symbols)
    except errors.ExDataError as exc:
        return exc.to_dict()
    return await _wrap_async(
        api.tickers, symbols=symbols, exchange=exchange, market_type=market_type,
        quote=quote, sort_by=sort_by, limit=limit,
    )


@server.tool(
    name="ex_orderbook",
    description=(
        "盘口深度前 N 档 + 微观结构：spread(bp)、中间价、两侧累计深度，"
        "以及按指定名义额（notional）或「两侧较小深度」探测的走完滑点(VWAP 与 bp)。"
        "每档为 [价格, 币数, 计价金额]，币数已从交易所原始单位（张/币）统一折成币。"
    ),
)
async def ex_orderbook(
    symbol: str,
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
    depth: int = 20,
    notional: Optional[float] = None,
) -> dict[str, Any]:
    """depth 上限：币安合约 1000 / 币安现货 5000 / OKX 400；notional 为可选滑点探测名义额。"""
    return await _wrap_async(
        api.orderbook, symbol=symbol, exchange=exchange, market_type=market_type,
        depth=depth, notional=notional,
    )


@server.tool(
    name="ex_klines",
    description=(
        "K 线（OHLCV），正序返回。成交量同时给 base_volume 与 quote_volume，"
        "合约已按面值折成币数。closed 字段标识最后一根是否已收线。"
        "单次上限：币安合约 1500 / 币安现货 1000 / OKX 300 根；"
        "传 start_time / end_time 可自动翻页拉取更长历史（最多 5000 根）。"
    ),
)
async def ex_klines(
    symbol: str,
    timeframe: str = "1h",
    limit: int = 200,
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> dict[str, Any]:
    """timeframe 支持 1m/3m/5m/15m/30m/1h/2h/4h/6h/8h/12h/1d/3d/1w/1M（大小写不敏感）。"""
    return await _wrap_async(
        api.klines, symbol=symbol, timeframe=timeframe, limit=limit,
        exchange=exchange, market_type=market_type,
        start_time=start_time, end_time=end_time,
    )


@server.tool(
    name="ex_technicals",
    description=(
        "技术指标（纯计算，无方向判断）：EMA20/50/200 排列、ADX+DI、RSI14、MACD、"
        "ATR14 与历史分位、布林带与带宽分位、已实现波动、量能与 VWAP、成交量分布"
        "（POC/VAH/VAL）、摆动高低、支撑阻力、斐波那契、前一日高低、跳空。"
        "支持合约与现货（含 OKX xStocks 的 XSOXL/XSOXS 现货）、币安与 OKX。"
        "**默认只用已收盘 K 线**：未收盘 bar 每根都在变，拿它算指标会得到下一分钟就失效的信号。"
        "要看盘中状态传 include_unclosed=True，返回的 basis 会标注为 includes_unclosed_bar。"
        "数值依赖 timeframe 与是否含未收盘 bar，跨口径不可比。"
    ),
)
async def ex_technicals(
    symbols: list[str],
    timeframe: str = "1h",
    limit: int = 300,
    groups: Optional[list[str]] = None,
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
    include_unclosed: bool = False,
    profile_bins: int = 20,
) -> dict[str, Any]:
    """groups 可选 trend/momentum/volatility/volume/levels/all；不传=全部。"""
    try:
        _validate_symbols_limit(symbols)
    except errors.ExDataError as exc:
        return exc.to_dict()
    return await _wrap_async(
        api.technicals, symbols=symbols, timeframe=timeframe, limit=limit,
        groups=groups, exchange=exchange, market_type=market_type,
        include_unclosed=include_unclosed, profile_bins=profile_bins,
    )


@server.tool(
    name="ex_funding",
    description=(
        "资金费率：当前费率、下次结算时间与倒计时(秒)、结算间隔小时数、年化。"
        "history_limit>0 时附带历史序列与统计（均值/极值/负费率占比）。"
        "注意：结算间隔不是恒定 8h，以 funding_interval_hours 为准。"
    ),
)
async def ex_funding(
    symbol: str,
    history_limit: int = 0,
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> dict[str, Any]:
    """history_limit 单次上限：币安 1000 / OKX 300；传 start_time / end_time 可翻页。"""
    return await _wrap_async(
        api.funding, symbol=symbol, history_limit=history_limit, exchange=exchange,
        market_type=market_type, start_time=start_time, end_time=end_time,
    )


@server.tool(
    name="ex_open_interest",
    description=(
        "持仓量：当前 OI（币数/张数/名义额三口径）与可选历史序列。"
        "给 timeframe 且 limit>0 时返回历史及区间变化率。"
    ),
)
async def ex_open_interest(
    symbol: str,
    timeframe: Optional[str] = None,
    limit: int = 0,
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> dict[str, Any]:
    """历史条数单次上限：币安 500 / OKX 100；传 start_time / end_time 可翻页。"""
    return await _wrap_async(
        api.open_interest, symbol=symbol, timeframe=timeframe, limit=limit,
        exchange=exchange, market_type=market_type,
        start_time=start_time, end_time=end_time,
    )


@server.tool(
    name="ex_long_short",
    description=(
        "合约多空情绪四件套（仅合约）：全局账户多空比、大户账户多空比、大户持仓多空比、"
        "主动买卖量比。返回各类的时间序列 + latest 最新值。"
        "两家口径不同：币安按账户数/持仓量，OKX 按账户数与成交张数。"
    ),
)
async def ex_long_short(
    symbol: str,
    timeframe: str = "1h",
    limit: int = 100,
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
) -> dict[str, Any]:
    """条数上限：币安 500 / OKX 100。"""
    return await _wrap_async(
        api.long_short, symbol=symbol, timeframe=timeframe, limit=limit,
        exchange=exchange, market_type=market_type,
    )


@server.tool(
    name="ex_leverage_tiers",
    description=(
        "风险限额档位：每档的最大杠杆、名义额区间、初始/维持保证金率。"
        "OKX 走官方公开 position-tiers（99 档，单位=张）；"
        "币安 REST 需签名，改走公开 bapi（12 档，单位=计价名义额）。"
        "算强平价/最大可开仓位时用这里的 mmr，不要用固定值。"
    ),
)
async def ex_leverage_tiers(
    symbol: str,
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
) -> dict[str, Any]:
    return await _wrap_async(
        api.leverage_tiers, symbol=symbol, exchange=exchange, market_type=market_type,
    )


@server.tool(
    name="ex_verify_narrative",
    description=(
        "叙事校验：把新闻标题与 ex_macro_regime 的行情读数对撞，检验「这个说法」有没有行情支撑。"
        "这是本工具链最重要的一层——同一个表象（黄金与股票同跌）可由机制相反的两套叙事造成："
        "折现率冲击（加息，银行相对抗跌，不必离场）vs 流动性挤兑（信用端先坏，只有现金安全）。"
        "三个判别器：haven_down（黄金跌）、financials_lead_down（金融跌超科技=信用端）、"
        "equity_funding_negative（股票端资金费转负=被强制出清，只统计非加密篮子）。"
        "输出逐条判据的符合情况与明确冲突，并给出 verdict："
        "narrative_consistent_with_price / narrative_conflicts_with_price。"
        "冲突本身是信息：要么市场没定价，要么叙事是错的。"
    ),
)
async def ex_verify_narrative(
    headlines: list[Any],
    macro_result: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """headlines 传 ex_news_search 的 items（dict 列表）或纯字符串列表。"""
    return await _wrap_async(macro.verify_narrative, headlines=headlines, macro_result=macro_result)


@server.tool(
    name="ex_news_search",
    description=(
        "新闻搜索（Google News RSS + 固定财经源）：返回标题/来源/时间/链接，**不含正文**。"
        "用于给 ex_macro_regime 的读数找叙事佐证，或查某个事件是否真实发生。"
        "支持 preset（crypto/fed/gold/oil/ai_trade/semis/geopolitics 等）或自由 query。"
        "标题用于判断「有没有这件事」；要引用具体数字必须打开 link 核对原文。"
        "注意：转载与标题党普遍，同一事件多源出现才可信。"
    ),
)
async def ex_news_search(
    query: Optional[str] = None,
    preset: Optional[str] = None,
    locale: str = "us",
    limit: int = 40,
    include_feeds: bool = True,
    dedup: bool = True,
) -> dict[str, Any]:
    """locale: us / uk / cn / hk / jp。自由查询建议 include_feeds=False 免得结果混杂。"""
    return await _wrap_async(
        news.news_search, query=query, preset=preset, locale=locale,
        limit=limit, include_feeds=include_feeds, dedup=dedup,
    )


@server.tool(
    name="ex_econ_calendar",
    description=(
        "本周宏观事件日历（ForexFactory）：议息、CPI、非农、PMI 等的日期/时间/国家/"
        "重要度/实际值/预期值，并算出 surprise（actual - forecast）。"
        "这是**前瞻**信息：补充 ex_macro_regime 看不到的「还没发生的事」。"
        "可按 country（USD/EUR/JPY/CNY）与 impact（High/Medium/Low）过滤。"
    ),
)
async def ex_econ_calendar(
    country: Optional[str] = None,
    impact: Optional[str] = None,
    limit: int = 60,
) -> dict[str, Any]:
    """只覆盖本周；历史事件请用 ex_news_search 回溯。"""
    return await _wrap_async(news.econ_calendar, country=country, impact=impact, limit=limit)


@server.tool(
    name="ex_health",
    description=(
        "连通性与时钟检查：三家上游（币安现货/币安合约/OKX）的延迟与服务器时间偏差。"
        "数据异常、报错不明、或怀疑本机时钟导致签名失败时先跑这个。"
    ),
)
async def ex_health() -> dict[str, Any]:
    return await _wrap_async(api.health)


@server.tool(
    name="ex_macro_regime",
    description=(
        "跨资产宏观状态读数：把行情折成 regime 标签，用于判断这是板块轮动还是系统性风险事件。"
        "输出广度（下跌占比/中位涨跌/离散度）、篮子聚合、传导链排序、flight-to-quality 有效性、"
        "融资端压力（金融股 vs 科技核心）、杠杆拥挤度（谁还在付正资金费扛单）、"
        "跨资产相关性（QQQ vs BTC / XAU），以及 risk_off_systemic / liquidity_squeeze / "
        "rotation 等机器可读标签。"
        "不抓新闻：宏观叙事由调用方核对；叙事与本工具读数冲突时，说明市场未定价或叙事有误。"
    ),
)
async def ex_macro_regime(
    baskets: Optional[list[str]] = None,
    exchange: Optional[ExchangeName] = None,
    market_type: Optional[MarketType] = None,
    timeframe: str = "1d",
    limit: int = 120,
    lookback: int = 1,
    include_funding: bool = True,
) -> dict[str, Any]:
    """lookback = 横截面涨跌用几根 K 线（1=当日，5=近一周，20=近一月）。"""
    return await _wrap_async(
        macro.macro_regime,
        baskets=baskets,
        exchange=exchange or "binance",
        market_type=market_type or "futures",
        timeframe=timeframe,
        limit=limit,
        lookback=lookback,
        include_funding=include_funding,
    )


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
