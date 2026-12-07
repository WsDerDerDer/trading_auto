# -*- coding: utf-8 -*-
"""异步 WebSocket 公开行情流：支持 Binance（现货 / U 本位 / 币本位）与 OKX（现货 / 永续 / 交割）。

只读公开频道，不涉及账户或下单。
所有 size 字段统一折算成币数（base），与 REST 层口径一致。
"""
import asyncio
import json
from typing import Any, AsyncIterator, Optional

import websockets

from . import errors
from . import exchanges as ex
from . import symbols as sym

BINANCE_WS_SPOT = "wss://stream.binance.com:9443/ws"
BINANCE_WS_FUT = "wss://fstream.binance.com/ws"
BINANCE_WS_COINM = "wss://dstream.binance.com/ws"
OKX_WS_PUBLIC = "wss://ws.okx.com:8443/ws/v5/public"
OKX_WS_BUSINESS = "wss://ws.okx.com:8443/ws/v5/business"

VALID_CHANNELS = ("ticker", "orderbook", "kline", "trades", "mark_price")

_OKX_WS_BAR = {
    "1m": "candle1m", "3m": "candle3m", "5m": "candle5m", "15m": "candle15m",
    "30m": "candle30m", "1h": "candle1H", "2h": "candle2H", "4h": "candle4H",
    "6h": "candle6H", "12h": "candle12H", "1d": "candle1D", "2d": "candle2D",
    "3d": "candle3D", "1w": "candle1W", "1M": "candle1M",
}


def ws_url(inst: dict[str, Any], channel: str = "ticker") -> str:
    """根据标的与频道返回对应的公开 WebSocket 接入点。"""
    if inst["exchange"] == "binance":
        if inst["market_type"] == "spot":
            return BINANCE_WS_SPOT
        if ex._is_coinm(inst):
            return BINANCE_WS_COINM
        return BINANCE_WS_FUT
    if (channel or "").strip().lower() == "kline":
        return OKX_WS_BUSINESS
    return OKX_WS_PUBLIC


def build_subscribe(
    inst: dict[str, Any],
    channel: str,
    timeframe: str = "1m",
    depth: int = 20,
    req_id: int = 1,
) -> dict[str, Any]:
    """构造交易所原生订阅帧。"""
    ch = (channel or "").strip().lower()
    if ch not in VALID_CHANNELS:
        raise errors.bad_argument(
            "不支持的 WS 频道: %s" % (channel,),
            hint="支持 %s" % (" / ".join(VALID_CHANNELS),),
        )
    if ch == "mark_price" and inst["market_type"] == "spot":
        raise errors.unsupported("现货没有 mark_price 频道")

    if inst["exchange"] == "binance":
        ns = inst["native_symbol"].lower()
        if ch == "ticker":
            stream = "%s@ticker" % (ns,)
        elif ch == "orderbook":
            d = int(depth or 20)
            lvl = 5 if d <= 5 else (10 if d <= 10 else 20)
            stream = "%s@depth%d@100ms" % (ns, lvl)
        elif ch == "kline":
            tf = ex.canon_timeframe(timeframe)
            interval = ex._BINANCE_INTERVAL.get(tf)
            if interval is None:
                raise errors.bad_argument("不支持的周期: %s" % (timeframe,))
            stream = "%s@kline_%s" % (ns, interval)
        elif ch == "trades":
            stream = "%s@trade" % (ns,)
        else:  # mark_price
            stream = "%s@markPrice@1s" % (ns,)
        return {"method": "SUBSCRIBE", "params": [stream], "id": req_id}

    # OKX
    inst_id = inst["native_symbol"]
    if ch == "ticker":
        arg = {"channel": "tickers", "instId": inst_id}
    elif ch == "orderbook":
        d = int(depth or 20)
        okx_ch = "books5" if d <= 5 else "books"
        arg = {"channel": okx_ch, "instId": inst_id}
    elif ch == "kline":
        tf = ex.canon_timeframe(timeframe)
        okx_bar = _OKX_WS_BAR.get(tf)
        if okx_bar is None:
            raise errors.bad_argument("OKX WS 不支持的周期: %s" % (timeframe,))
        arg = {"channel": okx_bar, "instId": inst_id}
    elif ch == "trades":
        arg = {"channel": "trades", "instId": inst_id}
    else:  # mark_price
        arg = {"channel": "mark-price", "instId": inst_id}
    return {"op": "subscribe", "args": [arg]}


def parse_message(raw_msg: Any, inst: dict[str, Any], channel: str) -> Optional[dict[str, Any]]:
    """把原生 WS JSON 消息折成统一口径；订阅回执/心跳返回 None。"""
    if raw_msg is None:
        return None
    if isinstance(raw_msg, (bytes, bytearray)):
        raw_msg = raw_msg.decode("utf-8", errors="replace")
    if isinstance(raw_msg, str):
        s = raw_msg.strip()
        if not s or s == "pong":
            return None
        try:
            msg = json.loads(s)
        except ValueError:
            return None
    elif isinstance(raw_msg, dict):
        msg = raw_msg
    else:
        return None

    if not isinstance(msg, dict):
        return None

    if inst["exchange"] == "binance":
        # 订阅回执 {"result": null, "id": 1}
        if "result" in msg and "e" not in msg and "lastUpdateId" not in msg and "bids" not in msg:
            return None
        # 兼容 combined stream {"stream": ..., "data": {...}}
        data = msg.get("data") if ("stream" in msg and isinstance(msg.get("data"), dict)) else msg
        ev = data.get("e")
        base_out = {
            "channel": channel,
            "exchange": "binance",
            "market_type": inst["market_type"],
            "symbol": inst["symbol"],
            "native_symbol": inst["native_symbol"],
            "size_unit": "base",
        }
        coinm = ex._is_coinm(inst)
        if channel == "ticker" or ev == "24hrTicker":
            ts = ex._i(data.get("E")) or ex._i(data.get("C"))
            base_vol = ex._f(data.get("q")) if coinm else ex._f(data.get("v"))
            quote_vol = (ex._f(data.get("v")) * inst["contract_value"]) if (coinm and ex._f(data.get("v")) is not None) else ex._f(data.get("q"))
            return {
                **base_out,
                "ts": ts,
                "datetime": ex._ms_to_iso(ts),
                "last": ex._f(data.get("c")),
                "open_24h": ex._f(data.get("o")),
                "high_24h": ex._f(data.get("h")),
                "low_24h": ex._f(data.get("l")),
                "base_volume_24h": base_vol,
                "quote_volume_24h": quote_vol,
            }
        if channel == "orderbook" or ev == "depthUpdate" or ("bids" in data and "asks" in data):
            ts = ex._i(data.get("E")) or ex._i(data.get("T"))
            raw_bids = data.get("b") if "b" in data else data.get("bids", [])
            raw_asks = data.get("a") if "a" in data else data.get("asks", [])
            bids = []
            for p in raw_bids:
                px, sz = ex._f(p[0]), ex._f(p[1])
                if px and sz is not None:
                    qty = ex.size_to_base(sz, inst, px) if coinm else sz
                    bids.append([px, ex._round(qty, 10), ex._round(px * (qty or 0), 4)])
            asks = []
            for p in raw_asks:
                px, sz = ex._f(p[0]), ex._f(p[1])
                if px and sz is not None:
                    qty = ex.size_to_base(sz, inst, px) if coinm else sz
                    asks.append([px, ex._round(qty, 10), ex._round(px * (qty or 0), 4)])
            return {
                **base_out,
                "ts": ts,
                "datetime": ex._ms_to_iso(ts),
                "bids": bids,
                "asks": asks,
            }
        if channel == "kline" or ev == "kline":
            k = data.get("k") or {}
            ts = ex._i(k.get("t"))
            if coinm:
                bv = ex._f(k.get("V")) or ex._f(k.get("q"))
                contracts = ex._f(k.get("v"))
                qv = (contracts * inst["contract_value"]) if contracts is not None else None
            else:
                bv = ex._f(k.get("v"))
                qv = ex._f(k.get("q"))
            return {
                **base_out,
                "ts": ts,
                "datetime": ex._ms_to_iso(ts),
                "open": ex._f(k.get("o")),
                "high": ex._f(k.get("h")),
                "low": ex._f(k.get("l")),
                "close": ex._f(k.get("c")),
                "base_volume": bv,
                "quote_volume": qv,
                "closed": bool(k.get("x")),
            }
        if channel == "trades" or ev == "trade":
            ts = ex._i(data.get("T")) or ex._i(data.get("E"))
            px = ex._f(data.get("p"))
            sz = ex._f(data.get("q"))
            qty = ex.size_to_base(sz, inst, px) if coinm else sz
            return {
                **base_out,
                "ts": ts,
                "datetime": ex._ms_to_iso(ts),
                "trade_id": data.get("t"),
                "price": px,
                "qty": ex._round(qty, 10) if coinm else qty,
                "side": "sell" if data.get("m") else "buy",
            }
        if channel == "mark_price" or ev == "markPriceUpdate":
            ts = ex._i(data.get("E"))
            return {
                **base_out,
                "ts": ts,
                "datetime": ex._ms_to_iso(ts),
                "mark_price": ex._f(data.get("p")),
                "index_price": ex._f(data.get("i")),
                "funding_rate": ex._f(data.get("r")),
                "next_funding_time": ex._i(data.get("T")),
            }
        return None

    # OKX
    if msg.get("event") in ("subscribe", "unsubscribe", "notice"):
        return None
    if msg.get("event") == "error":
        raise errors.upstream("okx", "OKX WS 错误: %s (code=%s)" % (msg.get("msg"), msg.get("code")))
    rows = msg.get("data")
    if not rows:
        return None
    arg = msg.get("arg") or {}
    okx_ch = arg.get("channel") or ""
    r = rows[0]
    base_out = {
        "channel": channel,
        "exchange": "okx",
        "market_type": inst["market_type"],
        "symbol": inst["symbol"],
        "native_symbol": inst["native_symbol"],
        "size_unit": "base",
    }
    is_contract = inst["market_type"] != "spot"
    if channel == "ticker" or okx_ch == "tickers":
        ts = ex._i(r.get("ts"))
        bid_p, ask_p = ex._f(r.get("bidPx")), ex._f(r.get("askPx"))
        base_vol = ex._f(r.get("volCcy24h")) if is_contract else ex._f(r.get("vol24h"))
        return {
            **base_out,
            "ts": ts,
            "datetime": ex._ms_to_iso(ts),
            "last": ex._f(r.get("last")),
            "bid": bid_p,
            "ask": ask_p,
            "bid_qty": ex._round(ex.size_to_base(ex._f(r.get("bidSz")), inst, bid_p), 10),
            "ask_qty": ex._round(ex.size_to_base(ex._f(r.get("askSz")), inst, ask_p), 10),
            "open_24h": ex._f(r.get("open24h")),
            "high_24h": ex._f(r.get("high24h")),
            "low_24h": ex._f(r.get("low24h")),
            "base_volume_24h": base_vol,
        }
    if channel == "orderbook" or okx_ch.startswith("books"):
        ts = ex._i(r.get("ts"))
        bids = []
        for p in r.get("bids", []):
            px, sz = ex._f(p[0]), ex._f(p[1])
            if px and sz is not None:
                qty = ex.size_to_base(sz, inst, px)
                bids.append([px, ex._round(qty, 10), ex._round(px * (qty or 0), 4)])
        asks = []
        for p in r.get("asks", []):
            px, sz = ex._f(p[0]), ex._f(p[1])
            if px and sz is not None:
                qty = ex.size_to_base(sz, inst, px)
                asks.append([px, ex._round(qty, 10), ex._round(px * (qty or 0), 4)])
        return {
            **base_out,
            "ts": ts,
            "datetime": ex._ms_to_iso(ts),
            "action": msg.get("action") or "snapshot",
            "bids": bids,
            "asks": asks,
        }
    if channel == "kline" or okx_ch.startswith("candle"):
        ts = ex._i(r[0])
        bv = ex._f(r[5]) if inst["market_type"] == "spot" else ex._f(r[6])
        qv = ex._f(r[7])
        return {
            **base_out,
            "ts": ts,
            "datetime": ex._ms_to_iso(ts),
            "open": ex._f(r[1]),
            "high": ex._f(r[2]),
            "low": ex._f(r[3]),
            "close": ex._f(r[4]),
            "base_volume": ex._round(bv, 10),
            "quote_volume": ex._round(qv, 4),
            "closed": (str(r[8]) == "1") if len(r) > 8 else None,
        }
    if channel == "trades" or okx_ch == "trades":
        ts = ex._i(r.get("ts"))
        px, sz = ex._f(r.get("px")), ex._f(r.get("sz"))
        qty = ex.size_to_base(sz, inst, px)
        return {
            **base_out,
            "ts": ts,
            "datetime": ex._ms_to_iso(ts),
            "trade_id": r.get("tradeId"),
            "price": px,
            "qty": ex._round(qty, 10),
            "side": r.get("side"),
        }
    if channel == "mark_price" or okx_ch == "mark-price":
        ts = ex._i(r.get("ts"))
        return {
            **base_out,
            "ts": ts,
            "datetime": ex._ms_to_iso(ts),
            "mark_price": ex._f(r.get("markPx")),
        }
    return None


async def stream(
    symbol: str,
    channel: str = "ticker",
    timeframe: str = "1m",
    depth: int = 20,
    exchange: Optional[str] = None,
    market_type: Optional[str] = None,
    max_messages: Optional[int] = None,
    reconnect: bool = True,
    max_reconnects: int = 5,
    ping_interval: float = 20.0,
) -> AsyncIterator[dict[str, Any]]:
    """异步订阅公开 WebSocket 流，逐条产出归一化 dict。"""
    e, m, raw = sym.normalize_params(symbol, exchange, market_type)
    inst = await asyncio.to_thread(ex.find_instrument, e, m, raw)
    url = ws_url(inst, channel=channel)
    sub_payload = build_subscribe(inst, channel, timeframe=timeframe, depth=depth)

    emitted = 0
    attempt = 0
    while True:
        try:
            async with websockets.connect(
                url, ping_interval=ping_interval, ping_timeout=10, close_timeout=1.0
            ) as conn:
                await conn.send(json.dumps(sub_payload))
                attempt = 0
                while True:
                    try:
                        raw_msg = await asyncio.wait_for(conn.recv(), timeout=ping_interval + 5)
                    except asyncio.TimeoutError:
                        if inst["exchange"] == "okx":
                            await conn.send("ping")
                        continue
                    if raw_msg == "ping":
                        await conn.send("pong")
                        continue
                    parsed = parse_message(raw_msg, inst, channel)
                    if parsed is None:
                        continue
                    yield parsed
                    emitted += 1
                    if max_messages is not None and emitted >= max_messages:
                        return
        except errors.ExDataError:
            raise
        except (websockets.WebSocketException, OSError) as exc:
            if not reconnect or attempt >= max_reconnects:
                raise errors.upstream(inst["exchange"], "WebSocket 连接中断: %s" % (str(exc)[:160],))
            attempt += 1
            await asyncio.sleep(min(0.5 * (2 ** (attempt - 1)), 10.0))


async def collect(
    symbol: str,
    channel: str = "ticker",
    count: int = 5,
    timeout: float = 10.0,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """在指定超时内收集最多 count 条 WS 消息（适合脚本/测试）。"""
    items: list[dict[str, Any]] = []

    async def _run():
        async for item in stream(symbol, channel=channel, max_messages=count, **kwargs):
            items.append(item)

    try:
        await asyncio.wait_for(_run(), timeout=timeout)
    except asyncio.TimeoutError:
        pass
    return items


def stream_ticker(symbol: str, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
    return stream(symbol, channel="ticker", **kwargs)


def stream_orderbook(symbol: str, depth: int = 20, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
    return stream(symbol, channel="orderbook", depth=depth, **kwargs)


def stream_klines(symbol: str, timeframe: str = "1m", **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
    return stream(symbol, channel="kline", timeframe=timeframe, **kwargs)


def stream_trades(symbol: str, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
    return stream(symbol, channel="trades", **kwargs)


def stream_mark_price(symbol: str, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
    return stream(symbol, channel="mark_price", **kwargs)
