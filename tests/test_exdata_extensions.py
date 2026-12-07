# -*- coding: utf-8 -*-
"""离线单元测试：覆盖 COIN-M、OKX 交割合约、时间范围翻页、WebSocket 流式模块。"""
import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from exdata import api, errors, ws  # noqa: E402
from exdata import exchanges as ex  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_catalog_cache():
    ex._CATALOG_CACHE.clear()
    yield
    ex._CATALOG_CACHE.clear()


# ---------------------------------------------------------------- 1. Binance COIN-M
def _coinm_catalog_payload():
    return {
        "symbols": [
            {
                "symbol": "BTCUSD_PERP",
                "pair": "BTCUSD",
                "contractType": "PERPETUAL",
                "contractStatus": "TRADING",
                "baseAsset": "BTC",
                "quoteAsset": "USD",
                "marginAsset": "BTC",
                "contractSize": 100,
                "filters": [
                    {"filterType": "PRICE_FILTER", "tickSize": "0.1"},
                    {"filterType": "LOT_SIZE", "stepSize": "1", "minQty": "1", "maxQty": "100000"},
                ],
            },
            {
                "symbol": "BTCUSD_261225",
                "pair": "BTCUSD",
                "contractType": "CURRENT_QUARTER",
                "contractStatus": "TRADING",
                "baseAsset": "BTC",
                "quoteAsset": "USD",
                "marginAsset": "BTC",
                "contractSize": 100,
                "filters": [
                    {"filterType": "PRICE_FILTER", "tickSize": "0.1"},
                    {"filterType": "LOT_SIZE", "stepSize": "1", "minQty": "1", "maxQty": "100000"},
                ],
            },
        ]
    }


def test_coinm_catalog_and_size_unit(monkeypatch):
    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        if "/fapi/v1/exchangeInfo" in url:
            return {"symbols": []}
        if "/dapi/v1/exchangeInfo" in url:
            return _coinm_catalog_payload()
        raise AssertionError("unexpected url: %s" % url)

    monkeypatch.setattr(ex, "request_json", fake)
    cat = ex.catalog("binance", "futures")
    assert "BTCUSD_PERP" in cat
    assert "BTCUSD_261225" in cat
    perp = cat["BTCUSD_PERP"]
    assert perp["is_inverse"] is True
    assert perp["contract_value"] == 100.0
    assert perp["contract_value_ccy"] == "USD"
    assert ex.size_unit(perp) == "contracts(1=100.0 USD)"


def test_coinm_tickers_orderbook_klines_and_delivery_funding(monkeypatch):
    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        if "/fapi/v1/exchangeInfo" in url:
            return {"symbols": []}
        if "/dapi/v1/exchangeInfo" in url:
            return _coinm_catalog_payload()
        if "/dapi/v1/ticker/24hr" in url:
            return [{"symbol": "BTCUSD_PERP", "lastPrice": "50000", "openPrice": "49000",
                     "highPrice": "51000", "lowPrice": "48000", "priceChangePercent": "2.04",
                     "volume": "1000", "baseVolume": "2.0", "closeTime": 1700000000000}]
        if "/dapi/v1/ticker/bookTicker" in url:
            return [{"symbol": "BTCUSD_PERP", "bidPrice": "50000", "askPrice": "50010",
                     "bidQty": "10", "askQty": "5"}]
        if "/dapi/v1/premiumIndex" in url:
            return [{"symbol": "BTCUSD_PERP", "markPrice": "50005", "indexPrice": "50000",
                     "lastFundingRate": "0.0001", "nextFundingTime": 1700028800000}]
        if "/dapi/v1/depth" in url:
            assert params["limit"] in (5, 10, 20, 50, 100, 500, 1000)
            return {"bids": [["50000", "10"]], "asks": [["50010", "20"]]}
        if "/dapi/v1/klines" in url:
            return [[1700000000000, "50000", "50500", "49500", "50200", "100",
                     1700003599999, "0.2", 42]]
        raise AssertionError("unexpected url: %s" % url)

    monkeypatch.setattr(ex, "request_json", fake)
    tk = api.tickers(["BTCUSD_PERP"])
    row = tk["tickers"][0]
    assert row["base_volume_24h"] == pytest.approx(2.0)
    assert row["quote_volume_24h"] == pytest.approx(100_000.0)
    assert row["bid_qty"] == pytest.approx(10 * 100 / 50000)
    assert row["mark_price"] == pytest.approx(50005.0)
    assert row["funding_rate"] == pytest.approx(0.0001)

    ob = api.orderbook("BTCUSD_PERP", depth=3)
    assert ob["bids"][0][1] == pytest.approx(10 * 100 / 50000)

    kl = api.klines("BTCUSD_PERP", timeframe="1h", limit=1)
    assert kl["klines"][0]["base_volume"] == pytest.approx(0.2)
    assert kl["klines"][0]["quote_volume"] == pytest.approx(10_000.0)

    with pytest.raises(errors.ExDataError) as ei:
        api.funding("BTCUSD_261225")
    assert ei.value.code == "unsupported"


def test_coinm_oi_and_long_short_use_pair(monkeypatch):
    seen_params = {}

    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        if "/fapi/v1/exchangeInfo" in url:
            return {"symbols": []}
        if "/dapi/v1/exchangeInfo" in url:
            return _coinm_catalog_payload()
        if "/dapi/v1/openInterest" in url:
            return {"openInterest": "500", "time": 1700000000000}
        if "/dapi/v1/ticker/price" in url:
            return [{"price": "50000"}]
        if url == ex.BINANCE_COINM + "/futures/data/openInterestHist":
            seen_params["oi"] = params
            return [{"timestamp": 1700000000000, "sumOpenInterest": "500", "sumOpenInterestValue": "1.0"}]
        if "/bapi/futures/v1/public/future/common/brackets" in url:
            return {"data": {"brackets": [{"symbol": "BTCUSD_PERP", "riskBrackets": [
                {"bracketSeq": 1, "maxOpenPosLeverage": 125, "bracketNotionalFloor": 0,
                 "bracketNotionalCap": 5, "bracketMaintenanceMarginRate": 0.004,
                 "cumFastMaintenanceAmount": 0}
            ]}]}}
        if "/futures/data/" in url:
            seen_params[url] = params
            return [{"timestamp": 1700000000000, "longShortRatio": "1.5",
                     "longAccount": "0.6", "shortAccount": "0.4",
                     "takerBuyVol": "300", "takerSellVol": "200"}]
        raise AssertionError("unexpected url: %s" % url)

    monkeypatch.setattr(ex, "request_json", fake)
    oi = api.open_interest("BTCUSD_PERP", timeframe="1h", limit=1)
    assert oi["current"]["oi_contracts"] == pytest.approx(500.0)
    assert oi["current"]["oi_quote"] == pytest.approx(50_000.0)
    assert oi["current"]["oi_base"] == pytest.approx(1.0)
    assert seen_params["oi"]["pair"] == "BTCUSD"
    assert seen_params["oi"]["contractType"] == "PERPETUAL"

    ls = api.long_short("BTCUSD_PERP", timeframe="1h", limit=1)
    assert ls["latest"]["taker_buy_sell"]["buy_sell_ratio"] == pytest.approx(1.5)

    tiers = api.leverage_tiers("BTCUSD_PERP")
    assert tiers["size_unit"] == "base_notional"
    assert tiers["max_leverage"] == pytest.approx(125.0)


# ---------------------------------------------------------------- 2. OKX FUTURES (交割合约)
def test_okx_delivery_futures_catalog_tickers_oi_tiers(monkeypatch):
    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        if "/api/v5/public/instruments" in url:
            if params["instType"] == "SWAP":
                return {"code": "0", "data": [{
                    "instId": "BTC-USDT-SWAP", "instFamily": "BTC-USDT", "instType": "SWAP",
                    "ctVal": "0.01", "ctValCcy": "BTC", "ctType": "linear", "settleCcy": "USDT",
                    "tickSz": "0.1", "lotSz": "0.01", "minSz": "0.01", "lever": "100", "state": "live",
                }]}
            return {"code": "0", "data": [{
                "instId": "BTC-USDT-261225", "instFamily": "BTC-USDT", "instType": "FUTURES",
                "ctVal": "0.01", "ctValCcy": "BTC", "ctType": "linear", "settleCcy": "USDT",
                "tickSz": "0.1", "lotSz": "0.01", "minSz": "0.01", "lever": "50", "state": "live",
            }]}
        if "/api/v5/market/tickers" in url:
            assert params["instType"] == "FUTURES"
            return {"code": "0", "data": [{
                "instId": "BTC-USDT-261225", "last": "52000", "open24h": "51000",
                "bidPx": "51990", "askPx": "52010", "bidSz": "100", "askSz": "100",
                "vol24h": "500", "volCcy24h": "5", "high24h": "52500", "low24h": "50500",
                "ts": "1700000000000",
            }]}
        if "/api/v5/public/mark-price" in url:
            assert params["instType"] == "FUTURES"
            return {"code": "0", "data": [{"instId": "BTC-USDT-261225", "markPx": "52005"}]}
        if "/api/v5/public/funding-rate" in url:
            raise AssertionError("交割合约不应该查资金费率")
        if "/api/v5/public/open-interest" in url:
            assert params["instType"] == "FUTURES"
            return {"code": "0", "data": [{"instId": "BTC-USDT-261225", "oi": "1000",
                                           "oiCcy": "10", "oiUsd": "520000", "ts": "1700000000000"}]}
        if "/api/v5/public/position-tiers" in url:
            assert params["instType"] == "FUTURES"
            assert params["instFamily"] == "BTC-USDT"
            return {"code": "0", "data": [{"tier": "1", "maxLever": "50", "minSz": "0",
                                           "maxSz": "1000", "imr": "0.02", "mmr": "0.01"}]}
        raise AssertionError("unexpected url: %s" % url)

    monkeypatch.setattr(ex, "request_json", fake)
    tk = api.tickers(["BTC-USDT-261225"])
    assert tk["tickers"][0]["contract_type"] == "FUTURES"
    assert tk["tickers"][0]["mark_price"] == pytest.approx(52005.0)
    assert tk["tickers"][0]["funding_rate"] is None

    oi = api.open_interest("BTC-USDT-261225")
    assert oi["current"]["oi_base"] == pytest.approx(10.0)

    tiers = api.leverage_tiers("BTC-USDT-261225")
    assert tiers["max_leverage"] == pytest.approx(50.0)

    with pytest.raises(errors.ExDataError) as ei:
        api.funding("BTC-USDT-261225")
    assert ei.value.code == "unsupported"


# ---------------------------------------------------------------- 3. 时间范围翻页
@pytest.mark.parametrize("val,expect", [
    (None, None),
    ("", None),
    (1700000000000, 1700000000000),
    (1700000000, 1700000000000),
    ("2026-11-01T00:00:00Z", 1793491200000),
])
def test_parse_time_ms(val, expect):
    assert ex.parse_time_ms(val) == expect


@pytest.mark.parametrize("bad", ["not-a-date", True, -1])
def test_parse_time_ms_rejects_bad(bad):
    with pytest.raises(errors.ExDataError) as ei:
        ex.parse_time_ms(bad)
    assert ei.value.code == "bad_argument"


def test_klines_single_request_still_enforces_cap(monkeypatch):
    inst = {"exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
            "native_symbol": "BTC-USDT-SWAP"}
    with pytest.raises(errors.ExDataError) as ei:
        ex.klines(inst, "1h", 9999)
    assert ei.value.code == "bad_argument"


def test_klines_binance_forward_pagination(monkeypatch):
    inst = {"exchange": "binance", "market_type": "futures", "symbol": "BTC/USDT:USDT",
            "native_symbol": "BTCUSDT", "is_inverse": False, "contract_value": 1.0}
    calls = []
    t0 = 1700000000000

    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        calls.append(dict(params))
        st = params["startTime"]
        if st == t0:
            return [
                [t0 + i * 3600000, "100", "101", "99", "100", "10", t0 + (i + 1) * 3600000 - 1, "1000", 5]
                for i in range(1500)
            ]
        return [
            [st + i * 3600000, "100", "101", "99", "100", "10", st + (i + 1) * 3600000 - 1, "1000", 5]
            for i in range(200)
        ]

    monkeypatch.setattr(ex, "request_json", fake)
    rows = ex.klines(inst, "1h", limit=1700, start_time=t0)
    assert len(rows) == 1700
    assert len(calls) == 2
    assert rows[0]["ts"] == t0
    assert [r["ts"] for r in rows] == sorted(r["ts"] for r in rows)


def test_klines_okx_backward_pagination(monkeypatch):
    inst = {"exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
            "native_symbol": "BTC-USDT-SWAP", "is_inverse": False, "contract_value": 0.01}
    t_end = 1700000003000

    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        after = int(params["after"])
        if "/api/v5/market/candles" in url:
            if after > t_end:
                return {"code": "0", "data": [
                    [str(t_end - i), "100", "101", "99", "100", "10", "1", "100", "1"]
                    for i in range(300)
                ]}
            return {"code": "0", "data": []}
        if "/api/v5/market/history-candles" in url:
            return {"code": "0", "data": [
                [str(after - 1 - i), "100", "101", "99", "100", "10", "1", "100", "1"]
                for i in range(100)
            ]}
        raise AssertionError("unexpected url: %s" % url)

    monkeypatch.setattr(ex, "request_json", fake)
    rows = ex.klines(inst, "1h", limit=350, end_time=t_end)
    assert len(rows) == 350
    assert [r["ts"] for r in rows] == sorted(r["ts"] for r in rows)
    assert len({r["ts"] for r in rows}) == 350


def test_klines_okx_start_time_small_limit_reaches_start(monkeypatch):
    inst = {"exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
            "native_symbol": "BTC-USDT-SWAP", "is_inverse": False, "contract_value": 0.01}
    start_ts = 1700000000000

    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        if "after" not in params:
            # First page (newest): 300 bars far after start_ts
            return {"code": "0", "data": [
                [str(start_ts + (599 - i) * 1000), "100", "101", "99", "100", "10", "1", "100", "1"]
                for i in range(300)
            ]}
        after = int(params["after"])
        return {"code": "0", "data": [
            [str(after - (i + 1) * 1000), "100", "101", "99", "100", "10", "1", "100", "1"]
            for i in range(300)
        ]}

    monkeypatch.setattr(ex, "request_json", fake)
    rows = ex.klines(inst, "1h", limit=5, start_time=start_ts)
    assert len(rows) == 5
    assert rows[0]["ts"] == start_ts
    assert rows[-1]["ts"] == start_ts + 4000


def test_funding_and_oi_pagination(monkeypatch):
    inst_bn = {"exchange": "binance", "market_type": "futures", "symbol": "BTC/USDT:USDT",
               "native_symbol": "BTCUSDT", "is_inverse": False, "contract_value": 1.0,
               "contract_type": "PERPETUAL"}
    t0 = 1700000000000

    def fake_bn(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        if "/fapi/v1/fundingRate" in url:
            st = params["startTime"]
            if st == t0:
                return [{"fundingTime": t0 + i, "fundingRate": "0.0001", "markPrice": "100"} for i in range(1000)]
            return [{"fundingTime": st + i, "fundingRate": "0.0002", "markPrice": "101"} for i in range(100)]
        if "/futures/data/openInterestHist" in url:
            st = params["startTime"]
            if st == t0:
                return [{"timestamp": t0 + i, "sumOpenInterest": "100", "sumOpenInterestValue": "10000"} for i in range(500)]
            return [{"timestamp": st + i, "sumOpenInterest": "110", "sumOpenInterestValue": "11000"} for i in range(50)]
        raise AssertionError("unexpected url: %s" % url)

    monkeypatch.setattr(ex, "request_json", fake_bn)
    fr = ex.funding_history(inst_bn, limit=1100, start_time=t0)
    assert len(fr) == 1100
    oi = ex.open_interest_history(inst_bn, "1h", limit=550, start_time=t0)
    assert len(oi) == 550


# ---------------------------------------------------------------- 4. WebSocket 模块
def test_ws_urls_and_subscribe_frames():
    bn_spot = {"exchange": "binance", "market_type": "spot", "native_symbol": "BTCUSDT", "is_inverse": False}
    bn_fut = {"exchange": "binance", "market_type": "futures", "native_symbol": "BTCUSDT", "is_inverse": False}
    bn_coinm = {"exchange": "binance", "market_type": "futures", "native_symbol": "BTCUSD_PERP", "is_inverse": True}
    okx_swap = {"exchange": "okx", "market_type": "futures", "native_symbol": "BTC-USDT-SWAP", "is_inverse": False}

    assert ws.ws_url(bn_spot) == ws.BINANCE_WS_SPOT
    assert ws.ws_url(bn_fut) == ws.BINANCE_WS_FUT
    assert ws.ws_url(bn_coinm) == ws.BINANCE_WS_COINM
    assert ws.ws_url(okx_swap) == ws.OKX_WS_PUBLIC
    assert ws.ws_url(okx_swap, channel="kline") == ws.OKX_WS_BUSINESS

    assert ws.build_subscribe(bn_coinm, "kline", timeframe="1H")["params"] == ["btcusd_perp@kline_1h"]
    assert ws.build_subscribe(okx_swap, "kline", timeframe="1h")["args"] == [
        {"channel": "candle1H", "instId": "BTC-USDT-SWAP"}
    ]
    with pytest.raises(errors.ExDataError) as ei:
        ws.build_subscribe(bn_spot, "mark_price")
    assert ei.value.code == "unsupported"
    with pytest.raises(errors.ExDataError) as ei2:
        ws.build_subscribe(bn_spot, "unknown_ch")
    assert ei2.value.code == "bad_argument"


def test_ws_parse_messages_normalizes_sizes():
    okx_swap = {"exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
                "native_symbol": "BTC-USDT-SWAP", "contract_value": 0.01, "is_inverse": False}
    bn_coinm = {"exchange": "binance", "market_type": "futures", "symbol": "BTC/USD:BTC",
                "native_symbol": "BTCUSD_PERP", "contract_value": 100.0, "is_inverse": True}

    assert ws.parse_message('{"event":"subscribe","arg":{}}', okx_swap, "ticker") is None
    assert ws.parse_message("pong", okx_swap, "ticker") is None
    assert ws.parse_message('{"result":null,"id":1}', bn_coinm, "ticker") is None

    okx_book = json.dumps({
        "arg": {"channel": "books5", "instId": "BTC-USDT-SWAP"},
        "data": [{"ts": "1700000000000", "bids": [["50000", "100"]], "asks": [["50010", "50"]]}],
    })
    parsed_ob = ws.parse_message(okx_book, okx_swap, "orderbook")
    assert parsed_ob["bids"][0][1] == pytest.approx(1.0)
    assert parsed_ob["asks"][0][1] == pytest.approx(0.5)

    coinm_trade = json.dumps({
        "e": "trade", "E": 1700000000000, "T": 1700000000000,
        "t": 123, "p": "50000", "q": "10", "m": True,
    })
    parsed_tr = ws.parse_message(coinm_trade, bn_coinm, "trades")
    assert parsed_tr["qty"] == pytest.approx(10 * 100 / 50000)
    assert parsed_tr["side"] == "sell"


def test_ws_collect_handles_ping_and_messages(monkeypatch):
    inst = {"exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
            "native_symbol": "BTC-USDT-SWAP", "contract_value": 0.01, "is_inverse": False}
    monkeypatch.setattr(ex, "find_instrument", lambda e, m, r: inst)

    sent = []
    incoming = iter([
        json.dumps({"event": "subscribe", "arg": {"channel": "tickers", "instId": "BTC-USDT-SWAP"}}),
        "ping",
        json.dumps({
            "arg": {"channel": "tickers", "instId": "BTC-USDT-SWAP"},
            "data": [{"instId": "BTC-USDT-SWAP", "last": "50000", "open24h": "49000",
                      "bidPx": "49999", "askPx": "50001", "bidSz": "100", "askSz": "100",
                      "volCcy24h": "123.4", "high24h": "51000", "low24h": "48000",
                      "ts": "1700000000000"}],
        }),
    ])

    class FakeConn:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def send(self, msg):
            sent.append(msg)

        async def recv(self):
            try:
                return next(incoming)
            except StopIteration:
                await asyncio.sleep(0.1)
                return "pong"

    monkeypatch.setattr(ws.websockets, "connect", lambda *a, **kw: FakeConn())
    items = asyncio.run(ws.collect("BTC-USDT-SWAP", channel="ticker", count=1, timeout=2.0))
    assert len(items) == 1
    assert items[0]["last"] == pytest.approx(50000.0)
    assert items[0]["bid_qty"] == pytest.approx(1.0)
    assert "pong" in sent
