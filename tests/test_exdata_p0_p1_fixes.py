# -*- coding: utf-8 -*-
"""Wave 1 `exdata` 模块 P0-12 / P1-02 / P1-06 / P1-07 离线单元测试套件。"""
import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import inspect
import json
import logging
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from exdata import api, errors, macro, news, server, transport, ws  # noqa: E402
from exdata import exchanges as ex  # noqa: E402
from exdata import symbols as sym  # noqa: E402
from exexec.exchanges.common import is_contract_symbol, is_inverse_contract_symbol  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_state():
    transport.clear_cache()
    ex._CATALOG_CACHE.clear()
    news.clear_cache()
    yield
    transport.clear_cache()
    ex._CATALOG_CACHE.clear()
    news.clear_cache()


# ========================================================================
# 1. P0-12: OKX WS 批量帧不丢消息 + 跨模块符号统一 + 连字符解析修正
# ========================================================================
def test_p0_12_okx_ws_parse_messages_yields_all_rows_and_stream_emits_all(monkeypatch):
    okx_swap = {
        "exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
        "native_symbol": "BTC-USDT-SWAP", "contract_value": 0.01, "is_inverse": False,
    }
    batch_frame = json.dumps({
        "arg": {"channel": "trades", "instId": "BTC-USDT-SWAP"},
        "data": [
            {"ts": str(1700000000000 + i), "px": str(50000 + i), "sz": "10", "tradeId": f"t{i}", "side": "buy"}
            for i in range(5)
        ],
    })
    msgs = ws.parse_messages(batch_frame, okx_swap, "trades")
    assert len(msgs) == 5
    assert [m["trade_id"] for m in msgs] == ["t0", "t1", "t2", "t3", "t4"]
    assert all(m["qty"] == pytest.approx(0.1) for m in msgs)

    # 向后兼容：parse_message 返回首条
    first = ws.parse_message(batch_frame, okx_swap, "trades")
    assert first["trade_id"] == "t0"

    # stream() 逐条 yield 全部 5 条
    monkeypatch.setattr(ex, "find_instrument", lambda e, m, r: okx_swap)
    incoming = iter([batch_frame])

    class FakeConn:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def send(self, msg):
            pass

        async def recv(self):
            try:
                return next(incoming)
            except StopIteration:
                await asyncio.sleep(0.05)
                return "pong"

    monkeypatch.setattr(ws.websockets, "connect", lambda *a, **kw: FakeConn())
    collected = asyncio.run(ws.collect("BTC-USDT-SWAP", channel="trades", count=5, timeout=2.0))
    assert len(collected) == 5
    assert [m["trade_id"] for m in collected] == ["t0", "t1", "t2", "t3", "t4"]


def test_p0_12_to_ccxt_symbol_and_delivery_disambiguation(monkeypatch):
    # OKX 永续与交割
    assert sym.to_ccxt_symbol("BTC-USDT-SWAP") == "BTC/USDT:USDT"
    assert sym.to_ccxt_symbol("BTC-USD-SWAP") == "BTC/USD:BTC"
    assert sym.to_ccxt_symbol("BTC-USDT-261225") == "BTC/USDT:USDT-261225"
    assert sym.to_ccxt_symbol("BTC-USD-261225") == "BTC/USD:BTC-261225"
    # Binance 永续、币本位永续、交割
    assert sym.to_ccxt_symbol("BTCUSDT") == "BTC/USDT:USDT"
    assert sym.to_ccxt_symbol("BTCUSD_PERP") == "BTC/USD:BTC"
    assert sym.to_ccxt_symbol("BTCUSDT_261225") == "BTC/USDT:USDT-261225"
    assert sym.to_ccxt_symbol("BTCUSD_261225") == "BTC/USD:BTC-261225"
    # 现货
    assert sym.to_ccxt_symbol("BTC-USDT") == "BTC/USDT"
    assert sym.to_ccxt_symbol("BTCUSDT", market_type="spot") == "BTC/USDT"

    # 跨模块契约：exexec.common.is_contract_symbol 必须全部识别为 True
    assert is_contract_symbol(sym.to_ccxt_symbol("BTC-USDT-SWAP")) is True
    assert is_contract_symbol(sym.to_ccxt_symbol("BTCUSDT_261225")) is True
    assert is_contract_symbol(sym.to_ccxt_symbol("BTCUSD_261225")) is True
    assert is_inverse_contract_symbol(sym.to_ccxt_symbol("BTCUSD_261225")) is True
    assert is_contract_symbol(sym.to_ccxt_symbol("BTC-USDT")) is False

    # Binance 目录中交割合约与永续不再撞名
    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        if "/fapi/v1/exchangeInfo" in url:
            return {"symbols": [
                {"symbol": "BTCUSDT", "status": "TRADING", "baseAsset": "BTC", "quoteAsset": "USDT",
                 "marginAsset": "USDT", "contractType": "PERPETUAL", "filters": []},
                {"symbol": "BTCUSDT_261225", "status": "TRADING", "baseAsset": "BTC", "quoteAsset": "USDT",
                 "marginAsset": "USDT", "contractType": "CURRENT_QUARTER", "filters": []},
            ]}
        if "/dapi/v1/exchangeInfo" in url:
            return {"symbols": []}
        raise AssertionError(url)

    monkeypatch.setattr(ex, "request_json", fake)
    cat = ex.catalog("binance", "futures")
    assert cat["BTCUSDT"]["symbol"] == "BTC/USDT:USDT"
    assert cat["BTCUSDT_261225"]["symbol"] == "BTC/USDT:USDT-261225"
    assert cat["BTCUSDT"]["symbol"] != cat["BTCUSDT_261225"]["symbol"]
    assert is_contract_symbol(cat["BTCUSDT_261225"]["symbol"]) is True


def test_p0_12_normalize_params_hyphen_matches_docstring():
    # 未显式指定 exchange/market_type 时，连字符写法默认 binance spot
    assert sym.normalize_params("BTC-USDT") == ("binance", "spot", "BTC-USDT")
    assert sym.normalize_params("BTC-USDT", None, None) == ("binance", "spot", "BTC-USDT")
    # 显式指定 exchange="okx" 或 market_type="futures" 时严格尊重显式参数
    assert sym.normalize_params("BTC-USDT", "okx", "futures") == ("okx", "futures", "BTC-USDT")
    assert sym.normalize_params("BTC-USDT", "binance", "futures") == ("binance", "futures", "BTC-USDT")


# ========================================================================
# 2. P1-02: WS 无限重连 + 首条有效消息重置 attempt + Binance 错误帧 + OKX pong 验活 + books seqId
# ========================================================================
def test_p1_02_binance_ws_error_frame_raises():
    bn_fut = {
        "exchange": "binance", "market_type": "futures", "symbol": "BTC/USDT:USDT",
        "native_symbol": "BTCUSDT", "contract_value": 1.0, "is_inverse": False,
    }
    with pytest.raises(errors.ExDataError) as ei:
        ws.parse_messages('{"code": 2, "msg": "Invalid request: property name must be a string"}', bn_fut, "ticker")
    assert ei.value.code == "upstream_error"
    assert "Invalid request" in ei.value.message


def test_p1_02_stream_infinite_reconnect_and_attempt_reset_only_after_business_msg(monkeypatch):
    inst = {
        "exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
        "native_symbol": "BTC-USDT-SWAP", "contract_value": 0.01, "is_inverse": False,
    }
    monkeypatch.setattr(ex, "find_instrument", lambda e, m, r: inst)

    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(ws.asyncio, "sleep", fake_sleep)

    conn_count = {"n": 0}

    class FlakyConn:
        def __init__(self, idx):
            self.idx = idx
            self.step = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def send(self, msg):
            pass

        async def recv(self):
            self.step += 1
            # 前 3 次连接只发订阅回执就断线（无有效业务消息 -> attempt 不得重置，退避递增）
            if self.idx <= 3:
                if self.step == 1:
                    return json.dumps({"event": "subscribe", "arg": {"channel": "tickers"}})
                raise OSError("connection reset")
            # 第 4 次连接收到有效业务消息
            return json.dumps({
                "arg": {"channel": "tickers", "instId": "BTC-USDT-SWAP"},
                "data": [{"last": "50000", "open24h": "49000", "bidPx": "49999", "askPx": "50001",
                          "bidSz": "10", "askSz": "10", "volCcy24h": "1", "ts": "1700000000000"}],
            })

    def fake_connect(*a, **kw):
        conn_count["n"] += 1
        return FlakyConn(conn_count["n"])

    monkeypatch.setattr(ws.websockets, "connect", fake_connect)
    # 默认 max_reconnects=None（允许无限重连）
    sig = inspect.signature(ws.stream)
    assert sig.parameters["max_reconnects"].default is None

    items = asyncio.run(ws.collect("BTC-USDT-SWAP", channel="ticker", count=1, timeout=5.0))
    assert len(items) == 1
    assert conn_count["n"] == 4
    # 前 3 次失败后退避必须递增（未在 subscribe 回执时清零）
    assert len(sleeps) == 3
    assert sleeps[1] > sleeps[0]
    assert sleeps[2] > sleeps[1]


def test_p1_02_okx_pong_timeout_triggers_reconnect(monkeypatch):
    inst = {
        "exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
        "native_symbol": "BTC-USDT-SWAP", "contract_value": 0.01, "is_inverse": False,
    }
    monkeypatch.setattr(ex, "find_instrument", lambda e, m, r: inst)

    async def fast_sleep(_):
        pass

    monkeypatch.setattr(ws.asyncio, "sleep", fast_sleep)

    conn_idx = {"n": 0}
    sent_pings = []

    class SilentThenGoodConn:
        def __init__(self, idx):
            self.idx = idx

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def send(self, msg):
            if msg == "ping":
                sent_pings.append(self.idx)

        async def recv(self):
            if self.idx == 1:
                # 第 1 次连接沉默，既不回数据也不回 pong，触发心跳超时重连
                await asyncio.Event().wait()
                return ""
            return json.dumps({
                "arg": {"channel": "tickers", "instId": "BTC-USDT-SWAP"},
                "data": [{"last": "60000", "open24h": "59000", "bidPx": "59999", "askPx": "60001",
                          "bidSz": "10", "askSz": "10", "volCcy24h": "1", "ts": "1700000000000"}],
            })

    def fake_connect(*a, **kw):
        conn_idx["n"] += 1
        return SilentThenGoodConn(conn_idx["n"])

    monkeypatch.setattr(ws.websockets, "connect", fake_connect)
    items = asyncio.run(
        ws.collect("BTC-USDT-SWAP", channel="ticker", count=1, timeout=3.0,
                   ping_interval=0.03, pong_timeout=0.03)
    )
    assert len(items) == 1
    assert items[0]["last"] == pytest.approx(60000.0)
    assert conn_idx["n"] == 2
    assert 1 in sent_pings


def test_p1_02_okx_books_incremental_state_and_seqid_gap():
    book = ws.OkxOrderBookState()
    snap = {
        "action": "snapshot",
        "seq_id": 100,
        "prev_seq_id": -1,
        "bids": [[100.0, 2.0, 200.0], [99.0, 3.0, 297.0]],
        "asks": [[101.0, 1.0, 101.0], [102.0, 4.0, 408.0]],
    }
    res1 = book.apply(snap)
    assert [b[0] for b in res1["bids"]] == [100.0, 99.0]
    assert [a[0] for a in res1["asks"]] == [101.0, 102.0]

    # 正常增量：删除 100.0，新增 100.5
    upd = {
        "action": "update",
        "seq_id": 101,
        "prev_seq_id": 100,
        "bids": [[100.0, 0.0, 0.0], [100.5, 5.0, 502.5]],
        "asks": [[101.5, 2.0, 203.0]],
    }
    res2 = book.apply(upd)
    assert [b[0] for b in res2["bids"]] == [100.5, 99.0]
    assert [a[0] for a in res2["asks"]] == [101.0, 101.5, 102.0]

    # seqId 断层必须抛出 OrderBookSyncError
    bad_upd = {
        "action": "update",
        "seq_id": 105,
        "prev_seq_id": 103,
        "bids": [],
        "asks": [],
    }
    with pytest.raises(ws.OrderBookSyncError):
        book.apply(bad_upd)


# ========================================================================
# 3. P1-06: transport.py & exchanges.py
# ========================================================================
class _FakeResp:
    def __init__(self, status_code=200, payload=None, headers=None, text=None, raw_bytes=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text if text is not None else (json.dumps(payload) if payload is not None else "")
        self._raw = raw_bytes if raw_bytes is not None else self.text.encode("utf-8")

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self._raw), chunk_size):
            yield self._raw[i:i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_p1_06_retries_binance_418_and_okx_50011_and_http_date_retry_after(monkeypatch):
    sleeps = []
    monkeypatch.setattr(transport.time, "sleep", lambda s: sleeps.append(s))

    # HTTP-date Retry-After 解析
    future_dt = datetime.now(timezone.utc) + timedelta(seconds=3)
    ra_secs = transport._parse_retry_after(format_datetime(future_dt, usegmt=True))
    assert ra_secs is not None and 0.5 <= ra_secs <= 5.0
    assert transport._parse_retry_after("2.5") == pytest.approx(2.5)

    # Binance 418 重试后成功
    bn_resps = iter([
        _FakeResp(418, {"code": -1003, "msg": "IP banned"}, headers={"Retry-After": "1"}),
        _FakeResp(200, {"ok": True}, headers={"X-MBX-USED-WEIGHT-1M": "2100"}),
    ])

    class FakeSession:
        def get(self, *a, **kw):
            return next(bn_resps)

    monkeypatch.setattr(transport, "_session", lambda: FakeSession())
    res = transport.request_json("binance", "https://fapi.binance.com/fapi/v1/time", ttl=0)
    assert res == {"ok": True}
    assert len(sleeps) >= 1
    # 权重感知限流生效（2100 / 2400 = 87.5% >= 80%）
    lim = transport._limiter("fapi.binance.com")
    assert lim._used_weight_1m == 2100
    assert lim._weight_pause_until > time.monotonic() - 1.0

    # OKX HTTP 200 + code="50011" 重试后成功
    okx_resps = iter([
        _FakeResp(200, {"code": "50011", "msg": "Too Many Requests", "data": []}),
        _FakeResp(200, {"code": "0", "data": [{"ts": "1700000000000"}]}),
    ])

    class FakeOkxSession:
        def get(self, *a, **kw):
            return next(okx_resps)

    monkeypatch.setattr(transport, "_session", lambda: FakeOkxSession())
    res_okx = transport.request_json("okx", "https://www.okx.com/api/v5/public/time", ttl=0)
    assert res_okx["code"] == "0"


def test_p1_06_ttl_lru_eviction_deepcopy_and_cache_key_params_plus_body(monkeypatch):
    cache = transport.TTL(maxsize=3)
    cache.set("k1", {"v": [1]}, ttl=60)
    cache.set("k2", {"v": [2]}, ttl=60)
    cache.set("k3", {"v": [3]}, ttl=60)
    # 访问 k1 使其成为最近使用
    got1 = cache.get("k1")
    got1["v"].append(999)  # 外部修改不得污染缓存
    assert cache.get("k1") == {"v": [1]}
    # 插入 k4 仅淘汰最久未用的 k2，不得全清
    cache.set("k4", {"v": [4]}, ttl=60)
    assert len(cache) == 3
    assert cache.get("k2") is None
    assert cache.get("k1") == {"v": [1]}
    assert cache.get("k3") == {"v": [3]}
    assert cache.get("k4") == {"v": [4]}

    # 缓存键同时纳入 params 与 json_body
    k_a = transport._make_cache_key("POST", "https://x/api", {"a": 1}, {"b": 1})
    k_b = transport._make_cache_key("POST", "https://x/api", {"a": 1}, {"b": 2})
    k_c = transport._make_cache_key("POST", "https://x/api", {"a": 2}, {"b": 1})
    assert len({k_a, k_b, k_c}) == 3


def test_p1_06_single_flight_and_thread_local_session(monkeypatch):
    calls = {"n": 0}
    gate = threading.Event()

    def slow_do(*args, **kwargs):
        calls["n"] += 1
        gate.wait(timeout=1.0)
        return {"value": 42}

    monkeypatch.setattr(transport, "_do_request_json", slow_do)

    results = []
    errors_list = []

    def worker():
        try:
            r = transport.request_json("binance", "https://fapi.binance.com/test", ttl=30.0)
            results.append(r)
        except Exception as e:  # noqa: BLE001
            errors_list.append(e)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    gate.set()
    for t in threads:
        t.join(timeout=2.0)

    assert not errors_list
    assert len(results) == 6
    assert calls["n"] == 1  # Single-flight：6 个并发 miss 只发 1 次上游请求

    # 验证 threading.local() 会话隔离与 pool_maxsize=32
    sess_ids = []

    def check_sess():
        s = transport._session()
        adapter = s.get_adapter("https://fapi.binance.com")
        assert adapter._pool_maxsize == 32
        sess_ids.append(s)

    t1 = threading.Thread(target=check_sess)
    t2 = threading.Thread(target=check_sess)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert len({id(s) for s in sess_ids}) == 2


def test_p1_06_ttl_kline_open_and_okx_distant_start_time(monkeypatch):
    assert ex.TTL_KLINE_OPEN == pytest.approx(2.0)

    inst = {
        "exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
        "native_symbol": "BTC-USDT-SWAP", "is_inverse": False, "contract_value": 0.01,
    }
    hour_ms = 3_600_000
    now_ts = 1795000000000
    # 远期 start_time：距今 10,000 小时（远超 MAX_PAGES * 100 = 5,000）
    distant_start = now_ts - 10_000 * hour_ms
    calls = []

    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        calls.append((url, dict(params)))
        if "after" not in params:
            # 最新 300 根
            return {"code": "0", "data": [
                [str(now_ts - i * hour_ms), "100", "101", "99", "100", "10", "1", "100", "1"]
                for i in range(300)
            ]}
        after = int(params["after"])
        lim = int(params["limit"])
        # 按 after 向前返回 lim 根 1h K 线
        base_ts = ((after - 1) // hour_ms) * hour_ms
        return {"code": "0", "data": [
            [str(base_ts - i * hour_ms), "100", "101", "99", "100", "10", "1", "100", "1"]
            for i in range(lim)
        ]}

    monkeypatch.setattr(ex, "request_json", fake)
    rows = ex.klines(inst, "1h", limit=10, start_time=distant_start)
    assert len(rows) == 10
    assert rows[0]["ts"] >= distant_start
    assert rows[0]["ts"] <= distant_start + hour_ms
    assert len(calls) < 10  # 跳转后几页内即命中，不会耗尽 50 页


# ========================================================================
# 4. P1-07: macro.py, news.py, server.py
# ========================================================================
def test_p1_07_macro_aligned_corr_none_filter_live_split_and_exchange_filter(monkeypatch):
    # 1) 跨资产相关性按日期对齐：BTC 有周末 bar，QQQ 只有工作日 bar，但工作日完全同向 -> 相关系数应接近 +1
    qqq_rows = []
    btc_rows = []
    # 构造 10 个工作日，穿插周末
    base_dt = datetime(2026, 1, 5, tzinfo=timezone.utc)  # 周一
    q_px = 100.0
    b_px = 100.0
    moves = [0.02, -0.01, 0.03, -0.02, 0.015, 0.025, -0.03, 0.01, 0.02, -0.015]
    m_idx = 0
    for day in range(14):
        d = base_dt + timedelta(days=day)
        d_str = d.strftime("%Y-%m-%dT00:00:00Z")
        ts = int(d.timestamp() * 1000)
        if d.weekday() < 5 and m_idx < len(moves):
            mv = moves[m_idx]
            m_idx += 1
            q_px *= (1.0 + mv)
            b_px *= (1.0 + mv)
            qqq_rows.append({"ts": ts, "datetime": d_str, "open": q_px, "high": q_px, "low": q_px, "close": q_px, "closed": True})
            btc_rows.append({"ts": ts, "datetime": d_str, "open": b_px, "high": b_px, "low": b_px, "close": b_px, "closed": True})
        else:
            # 周末 BTC 反向剧烈波动，若不对齐会破坏相关性；对齐后应完全忽略周末
            b_px *= 0.90 if day % 2 == 0 else 1.11
            btc_rows.append({"ts": ts, "datetime": d_str, "open": b_px, "high": b_px, "low": b_px, "close": b_px, "closed": True})

    aligned = macro._aligned_corr(qqq_rows, btc_rows, bars=30, by_date=True)
    assert aligned is not None and aligned > 0.7

    # 2) 按交易所过滤篮子
    okx_baskets = macro.baskets_for_exchange("okx", "futures")
    assert "BTC-USDT-SWAP" in okx_baskets["risk_high_beta"]
    assert okx_baskets["funding_stress"] == []

    # 3) best/worst 过滤 change_pct is None + live/closed 口径分离
    def fake_find(exchange, market_type, raw):
        base = raw.replace("USDT", "")
        return {"exchange": exchange, "market_type": market_type, "symbol": f"{base}/USDT:USDT",
                "native_symbol": raw, "base": base, "quote": "USDT"}

    def fake_klines(inst, tf, limit):
        b = inst["base"]
        if b == "JPM":
            # 只有 1 根收盘 K 线 -> closed change_pct=None（绝不能被当成 0 赢走 best！）
            return [
                {"ts": 1, "datetime": "2026-01-01T00:00:00Z", "high": 100.0, "close": 100.0, "closed": True},
                {"ts": 2, "datetime": "2026-01-02T00:00:00Z", "high": 100.0, "close": 95.0, "closed": False},
            ]
        if b == "GS":
            # 收盘跌 -5%（金融比科技跌得狠 -> closed liquidity_stress > 0），但盘中反弹 +4%
            return [
                {"ts": 1, "datetime": "2026-01-01T00:00:00Z", "high": 100.0, "close": 100.0, "closed": True},
                {"ts": 2, "datetime": "2026-01-02T00:00:00Z", "high": 100.0, "close": 95.0, "closed": True},
                {"ts": 3, "datetime": "2026-01-03T00:00:00Z", "high": 105.0, "close": 98.8, "closed": False},
            ]
        # 科技核心：收盘跌 -3%，盘中继续跌到 -4%
        return [
            {"ts": 1, "datetime": "2026-01-01T00:00:00Z", "high": 100.0, "close": 100.0, "closed": True},
            {"ts": 2, "datetime": "2026-01-02T00:00:00Z", "high": 100.0, "close": 97.0, "closed": True},
            {"ts": 3, "datetime": "2026-01-03T00:00:00Z", "high": 97.0, "close": 93.12, "closed": False},
        ]

    monkeypatch.setattr(ex, "find_instrument", fake_find)
    monkeypatch.setattr(ex, "klines", fake_klines)
    res = macro.macro_regime(baskets=["equity_core", "funding_stress"], include_funding=False)
    # JPM 的 change_pct 是 None，绝不能成为 best！
    assert res["breadth"]["best"]["symbol"] != "JPM/USDT:USDT"
    assert res["breadth"]["best"]["change_pct"] == pytest.approx(-3.0)
    assert res["breadth"]["worst"]["symbol"] == "GS/USDT:USDT"
    # 盘中口径独立计算：盘中金融(-0.5%) 优于科技(-4.0%)，而收盘金融(-5.0%) 弱于科技(-3.0%)
    assert res["basket_stats_live"]["funding_stress"]["median_change_pct"] > res["basket_stats_live"]["equity_core"]["median_change_pct"]
    assert res["basket_stats"]["funding_stress"]["median_change_pct"] < res["basket_stats"]["equity_core"]["median_change_pct"]


def test_p1_07_news_elementtree_atom_kmb_utc_and_size_limit(monkeypatch):
    # Atom XML 解析
    atom_xml = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>Fed signals steady rates</title>
        <link rel="alternate" href="https://example.com/fed"/>
        <updated>2026-12-08T01:00:00Z</updated>
        <author><name>Bloomberg</name></author>
      </entry>
    </feed>"""
    items = news._parse_rss(atom_xml)
    assert len(items) == 1
    assert items[0]["title"] == "Fed signals steady rates"
    assert items[0]["link"] == "https://example.com/fed"
    assert items[0]["source"] == "Bloomberg"

    # K/M/B 数值解析与显式 UTC 时区
    cal_xml = """<weeklyevents>
      <event>
        <title>Non-Farm Employment Change</title>
        <country>USD</country>
        <date><![CDATA[11-20-2026]]></date>
        <time><![CDATA[8:30am]]></time>
        <impact><![CDATA[High]]></impact>
        <actual><![CDATA[250K]]></actual>
        <forecast><![CDATA[200K]]></forecast>
        <previous><![CDATA[180K]]></previous>
      </event>
      <event>
        <title>Trade Balance</title>
        <country>USD</country>
        <date><![CDATA[11-20-2026]]></date>
        <time><![CDATA[1:30pm]]></time>
        <impact><![CDATA[Medium]]></impact>
        <actual><![CDATA[-1.5B]]></actual>
        <forecast><![CDATA[-1.2B]]></forecast>
        <previous><![CDATA[-1.1B]]></previous>
      </event>
    </weeklyevents>"""
    monkeypatch.setattr(news, "_get", lambda url, timeout=15: cal_xml)
    cal = news.econ_calendar()
    assert cal["timezone"] == "UTC"
    ev0, ev1 = cal["events"]
    assert ev0["surprise"] == pytest.approx(50_000.0)
    assert ev0["datetime_utc"] == "2026-11-20T08:30:00Z"
    assert ev0["timestamp_ms"] == int(datetime(2026, 11, 20, 8, 30, tzinfo=timezone.utc).timestamp() * 1000)
    assert ev1["surprise"] == pytest.approx(-300_000_000.0)
    assert ev1["datetime_utc"] == "2026-11-20T13:30:00Z"

    # 响应体 5MB 上限保护
    big_bytes = b"x" * (1024 * 1024 + 10)

    class BigSession:
        def get(self, *a, **kw):
            return _FakeResp(200, raw_bytes=big_bytes)

    monkeypatch.setattr(transport, "_session", lambda: BigSession())
    with pytest.raises(errors.ExDataError) as ei:
        transport.request_text("news_rss", "https://example.com/big.xml", max_bytes=1024 * 1024)
    assert ei.value.code == "upstream_error"
    assert "上限" in ei.value.message


def test_p1_07_server_async_tools_logging_symbols_limit_and_orderbook_notional(monkeypatch, caplog):
    # 所有 MCP 工具均为 async def
    tool_fns = [
        server.ex_list_instruments, server.ex_instrument_spec, server.ex_tickers,
        server.ex_orderbook, server.ex_klines, server.ex_technicals,
        server.ex_funding, server.ex_open_interest, server.ex_long_short,
        server.ex_leverage_tiers, server.ex_verify_narrative, server.ex_news_search,
        server.ex_econ_calendar, server.ex_health, server.ex_macro_regime,
    ]
    for fn in tool_fns:
        assert inspect.iscoroutinefunction(fn), f"{fn.__name__} 必须是 async def"

    # symbols 长度上限校验（> 100 拒绝）
    too_many = [f"COIN{i}USDT" for i in range(101)]
    r_spec = asyncio.run(server.ex_instrument_spec(symbols=too_many))
    assert r_spec["ok"] is False and r_spec["error"]["code"] == "bad_argument"
    r_tk = asyncio.run(server.ex_tickers(symbols=too_many))
    assert r_tk["ok"] is False and r_tk["error"]["code"] == "bad_argument"
    r_tech = asyncio.run(server.ex_technicals(symbols=too_many))
    assert r_tech["ok"] is False and r_tech["error"]["code"] == "bad_argument"

    # ex_orderbook 暴露并透传 notional 参数
    seen_kwargs = {}

    def fake_orderbook(**kwargs):
        seen_kwargs.update(kwargs)
        return {"ok": True, "symbol": kwargs["symbol"], "notional_seen": kwargs["notional"]}

    monkeypatch.setattr(api, "orderbook", fake_orderbook)
    r_ob = asyncio.run(server.ex_orderbook(symbol="BTCUSDT", depth=10, notional=25000.0))
    assert r_ob["ok"] is True
    assert seen_kwargs["notional"] == pytest.approx(25000.0)

    # _wrap / _wrap_async 记录未预期异常日志
    def boom():
        raise RuntimeError("kaboom_test_error")

    with caplog.at_level(logging.ERROR, logger=server.__name__):
        r_err = asyncio.run(server._wrap_async(boom))
    assert r_err["ok"] is False
    assert r_err["error"]["code"] == "internal_error"
    assert any("kaboom_test_error" in rec.getMessage() or (rec.exc_info and "kaboom_test_error" in str(rec.exc_info[1]))
               for rec in caplog.records)


# ========================================================================
# 5. Review 3 修复回归：R3-MAJOR-1 / R3-MINOR-4 / R3-MINOR-5
# ========================================================================
def test_r3_major_1_normalize_params_binance_delivery_ccxt_symbol_not_hijacked_to_okx():
    # ccxt 交割合约写法带 ":"，不得被 OKX 交割后缀正则误劫持至 okx
    assert sym.normalize_params("BTC/USDT:USDT-261225", exchange="binance") == (
        "binance", "futures", "BTC/USDT:USDT-261225",
    )
    assert sym.normalize_params("BTC/USDT:USDT-261225") == (
        "binance", "futures", "BTC/USDT:USDT-261225",
    )
    assert sym.normalize_params("BTC/USD:BTC-261225", exchange="binance") == (
        "binance", "futures", "BTC/USD:BTC-261225",
    )
    assert sym.normalize_params("BTC/USDT:USDT-261225", exchange="okx") == (
        "okx", "futures", "BTC/USDT:USDT-261225",
    )
    # 原生 OKX 永续与交割写法仍自动识别为 okx futures
    assert sym.normalize_params("BTC-USDT-SWAP") == ("okx", "futures", "BTC-USDT-SWAP")
    assert sym.normalize_params("BTC-USDT-261225") == ("okx", "futures", "BTC-USDT-261225")


def test_r3_minor_4_parse_econ_number_signed_currency_prefix():
    assert news._parse_econ_number("-$2.5M") == pytest.approx(-2_500_000.0)
    assert news._parse_econ_number("+$1.5K") == pytest.approx(1_500.0)
    assert news._parse_econ_number("- €3.2B") == pytest.approx(-3_200_000_000.0)
    assert news._parse_econ_number("$4.0T") == pytest.approx(4_000_000_000_000.0)
    assert news._parse_econ_number("-£500") == pytest.approx(-500.0)
    assert news._parse_econ_number("+¥1,200") == pytest.approx(1_200.0)


def test_r3_minor_5_single_flight_propagates_base_exception_to_waiters(monkeypatch):
    class _SimulatedBaseExc(BaseException):
        pass

    leader_entered = threading.Event()
    release_leader = threading.Event()

    def boom_do(*args, **kwargs):
        leader_entered.set()
        release_leader.wait(timeout=2.0)
        raise _SimulatedBaseExc("cancelled_or_fatal")

    monkeypatch.setattr(transport, "_do_request_json", boom_do)

    outcomes = []

    def worker(role):
        try:
            res = transport.request_json("binance", "https://fapi.binance.com/base-exc", ttl=30.0)
            outcomes.append((role, "ok", res))
        except BaseException as exc:  # noqa: BLE001
            outcomes.append((role, "exc", type(exc), str(exc)))

    t_leader = threading.Thread(target=worker, args=("leader",))
    t_leader.start()
    assert leader_entered.wait(timeout=2.0)

    t_waiter = threading.Thread(target=worker, args=("waiter",))
    t_waiter.start()
    time.sleep(0.05)
    release_leader.set()

    t_leader.join(timeout=2.0)
    t_waiter.join(timeout=2.0)

    assert len(outcomes) == 2
    by_role = {row[0]: row[1:] for row in outcomes}
    # 领航与等待线程都必须收到 _SimulatedBaseExc，而不是返回 None
    assert by_role["leader"] == ("exc", _SimulatedBaseExc, "cancelled_or_fatal")
    assert by_role["waiter"] == ("exc", _SimulatedBaseExc, "cancelled_or_fatal")
    assert not transport._INFLIGHT
