# -*- coding: utf-8 -*-
"""离线单元测试：只测纯函数与折算逻辑，不触网。

单位折算是这套工具最容易出错的地方（OKX 张/币、反向合约 USD 名义），
所以每条都用**实测样本**（下方注释里的原始响应）作为基准，而不是自造数据。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from exdata import errors  # noqa: E402
from exdata import exchanges as ex  # noqa: E402
from exdata import symbols as sym  # noqa: E402


# ---------------------------------------------------------------- 标的解析
@pytest.mark.parametrize("raw,exchange,mtype,expect", [
    ("BTCUSDT", "binance", "futures", ("binance", "futures", "BTCUSDT")),
    ("BTC/USDT", "binance", "futures", ("binance", "futures", "BTC/USDT")),
    ("BTC/USDT:USDT", "binance", "futures", ("binance", "futures", "BTC/USDT:USDT")),
    ("btcusdt", "binance", "futures", ("binance", "futures", "BTCUSDT")),
    ("BTCUSDT", "binance", "spot", ("binance", "spot", "BTCUSDT")),
    ("BTC-USDT", "binance", "spot", ("binance", "spot", "BTC-USDT")),
    ("BTC-USDT-SWAP", "binance", "futures", ("okx", "futures", "BTC-USDT-SWAP")),
    ("BTC-USDT-SWAP", "okx", "futures", ("okx", "futures", "BTC-USDT-SWAP")),
    ("BTCUSDT", "okx", "futures", ("okx", "futures", "BTCUSDT")),
    ("BTC-USDT", "okx", "futures", ("okx", "futures", "BTC-USDT")),
    ("BTC-USDT", "okx", "spot", ("okx", "spot", "BTC-USDT")),
    ("ETH/USDC:USDC", "binance", "futures", ("binance", "futures", "ETH/USDC:USDC")),
])
def test_normalize_params(raw, exchange, mtype, expect):
    """normalize_params 只做参数校验与规范化，不做标的解析（解析要查真实目录）。"""
    assert sym.normalize_params(raw, exchange, mtype) == expect


def test_okx_swap_suffix_overrides_exchange_and_market():
    """带 -SWAP 后缀的写法本身就确定了场所与市场，不该被参数带偏。"""
    e, m, _ = sym.normalize_params("BTC-USDT-SWAP", "binance", "spot")
    assert (e, m) == ("okx", "futures")


@pytest.mark.parametrize("bad", ["", "   ", None, 123])
def test_normalize_params_rejects_garbage(bad):
    with pytest.raises(errors.ExDataError) as ei:
        sym.normalize_params(bad)
    assert ei.value.code == "bad_argument"


def test_normalize_params_rejects_bad_exchange_and_market():
    with pytest.raises(errors.ExDataError) as ei:
        sym.normalize_params("BTCUSDT", "kraken")
    assert ei.value.code == "bad_argument"
    with pytest.raises(errors.ExDataError) as ei:
        sym.normalize_params("BTCUSDT", "binance", "perp")
    assert ei.value.code == "bad_argument"


def test_split_candidates_returns_all_possibilities_longest_first():
    """关键：不再"按顺序选一个"，而是列出所有候选交给目录验证。

    ARBUSD 必须同时给出 ("ARB","USD") 和 ("ARB","...") 之类候选，
    再由 find_instrument 用真实目录筛掉不存在的，而不是靠字符串排序猜。
    """
    cands = sym.split_candidates("ARBUSD")
    assert ("ARB", "USD") in cands
    # 更长的后缀必须先试（USDT 比 USD 更具体）
    quotes = [q for _, q in cands]
    assert quotes == sorted(quotes, key=len, reverse=True)


def test_split_candidates_handles_explicit_separator():
    assert sym.split_candidates("BTC-USDT") == [("BTC", "USDT")]
    assert sym.split_candidates("BTC/USDT") == [("BTC", "USDT")]
    assert sym.split_candidates("BTC_USDT") == [("BTC", "USDT")]


def test_split_candidates_never_returns_empty_parts():
    assert sym.split_candidates("-") == []
    assert sym.split_candidates("") == []


# ---------------------------------------------------------------- 单位折算
def _inst(market_type="futures", exchange="okx", ct=1.0, ccy="BTC", inverse=False):
    return {"market_type": market_type, "exchange": exchange, "contract_value": ct,
            "contract_value_ccy": ccy, "is_inverse": inverse}


def test_size_to_base_spot_is_identity():
    assert ex.size_to_base(2.5, _inst("spot", "okx", 1.0)) == 2.5


def test_size_to_base_okx_linear_multiplies_ctval():
    """实测：BTC-USDT-SWAP ctVal=0.01，100 张 = 1 BTC。"""
    assert ex.size_to_base(100, _inst(ct=0.01)) == pytest.approx(1.0)


def test_size_to_base_doge_ctval_1000():
    """DOGE ctVal=1000 是最容易差 1000 倍的地方。"""
    assert ex.size_to_base(3, _inst(ct=1000, ccy="DOGE")) == pytest.approx(3000.0)


def test_size_to_base_inverse_needs_price():
    """实测：BTC-USD-SWAP ctVal=100 USD/张。10 张 @ 62000 → 0.016129 BTC。"""
    inst = _inst(ct=100, ccy="USD", inverse=True)
    assert ex.size_to_base(10, inst, 62000) == pytest.approx(10 * 100 / 62000)
    assert ex.size_to_base(10, inst, None) is None  # 没价格不能猜


def test_binance_futures_size_unit_is_base():
    """币安合约的数量单位就是币，不是张——这是与 OKX 的关键差异。"""
    inst = _inst("futures", "binance", 1.0, "BTC")
    assert ex.size_unit(inst) == "base"


def test_okx_futures_size_unit_names_contract_value():
    assert "0.01" in ex.size_unit(_inst(ct=0.01))


# ---------------------------------------------------------------- OKX 错误码
def test_okx_check_raises_on_nonzero_code():
    """OKX 用 HTTP 200 + code!=0 报错，不检查就会把错误当数据。"""
    with pytest.raises(errors.ExDataError) as ei:
        ex.okx_check({"code": "51000", "msg": "Parameter bar error", "data": []}, "取 K 线")
    assert ei.value.code == "upstream_error"
    assert "51000" in ei.value.message


def test_okx_check_returns_data_on_success():
    assert ex.okx_check({"code": "0", "data": [1, 2]}, "x") == [1, 2]


def test_okx_check_handles_empty_code():
    assert ex.okx_check({"code": "", "data": []}, "x") == []


# ---------------------------------------------------------------- 周期归一
@pytest.mark.parametrize("raw,expect", [
    ("1h", "1h"), ("1H", "1h"), ("1d", "1d"), ("1D", "1d"),
    ("4H", "4h"), ("1M", "1M"), ("1mo", "1M"), ("15m", "15m"),
])
def test_canon_timeframe(raw, expect):
    assert ex.canon_timeframe(raw) == expect


def test_okx_bar_map_covers_requested_lowercase():
    """把常见小写周期映射到 OKX 原生枚举，避免 51000 Parameter bar error。"""
    for tf in ("1m", "5m", "15m", "30m", "1h", "4h", "12h", "1d", "1w"):
        assert tf in ex._OKX_BAR
    assert ex._OKX_BAR["1h"] == "1H"
    assert ex._OKX_BAR["1d"] == "1D"


def test_okx_bar_does_not_offer_8h():
    """实测 OKX 没有 8H 周期（返回 51000），映射表里不能有它。"""
    assert "8h" not in ex._OKX_BAR


# ---------------------------------------------------------------- 行情折算
class _FakeTransport:
    """把 request_json 替换成固定响应，验证解析层不依赖真实网络。"""

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def __call__(self, exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0,
                 method="GET"):
        self.calls.append({"exchange": exchange, "url": url, "params": params, "method": method})
        for key, value in self.responses.items():
            if key in url:
                return value
        raise AssertionError("未预期的请求: %s" % (url,))


def test_okx_ticker_uses_volccy_as_base_volume(monkeypatch):
    """实测 DOGE-USDT-SWAP：vol24h=2752876.84(张), volCcy24h=2752876840(=币, ctVal=1000)。

    币数成交量必须取 volCcy24h，不能再乘 ctVal（会大 1000 倍）。
    """
    fake = _FakeTransport({
        "/api/v5/market/tickers": {"code": "0", "data": [{
            "instId": "DOGE-USDT-SWAP", "last": "0.05717", "open24h": "0.05841",
            "bidPx": "0.05716", "askPx": "0.05717", "vol24h": "2752876.84",
            "volCcy24h": "2752876840", "high24h": "0.05984", "low24h": "0.05674",
            "ts": "1795142888176",
        }]},
    })
    monkeypatch.setattr(ex, "request_json", fake)
    inst = _inst(ct=1000, ccy="DOGE")
    inst.update({"native_symbol": "DOGE-USDT-SWAP", "symbol": "DOGE-USDT-SWAP",
                 "base": "DOGE", "quote": "USDT"})
    out = ex._okx_tickers([inst])["DOGE-USDT-SWAP"]
    assert out["base_volume_24h"] == pytest.approx(2752876840.0)
    assert out["quote_volume_24h"] == pytest.approx(2752876840.0 * 0.05717, rel=1e-6)


def test_okx_inverse_ticker_quote_volume_is_usd_notional(monkeypatch):
    """反向合约：vol24h(张)×ctVal(USD/张) 直接就是 USD 名义，不能再乘价格。"""
    fake = _FakeTransport({
        "/api/v5/market/tickers": {"code": "0", "data": [{
            "instId": "BTC-USD-SWAP", "last": "61745.7", "open24h": "62539.1",
            "bidPx": "61752.2", "askPx": "61752.3", "vol24h": "4244456.9",
            "volCcy24h": "6776.4773", "high24h": "63984", "low24h": "61183.9",
            "ts": "1795143179669",
        }]},
    })
    monkeypatch.setattr(ex, "request_json", fake)
    inst = _inst(ct=100, ccy="USD", inverse=True)
    inst.update({"native_symbol": "BTC-USD-SWAP", "symbol": "BTC-USD-SWAP",
                 "base": "BTC", "quote": "USD"})
    out = ex._okx_tickers([inst])["BTC-USD-SWAP"]
    assert out["base_volume_24h"] == pytest.approx(6776.4773)
    assert out["quote_volume_24h"] == pytest.approx(4244456.9 * 100, rel=1e-6)


def test_okx_kline_spot_uses_vol_for_base(monkeypatch):
    """现货 K 线：vol(第6列)=币, volCcy(第7列)=计价 —— 取币数要用第 6 列。"""
    fake = _FakeTransport({
        "/api/v5/market/candles": {"code": "0", "data": [
            # ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm
            ["1795140000000", "61579.7", "62107.8", "61293.8", "62085.1",
             "387.196896", "23856976.004168117", "23856976.004168117", "1"],
        ]},
    })
    monkeypatch.setattr(ex, "request_json", fake)
    inst = _inst("spot", "okx")
    inst.update({"native_symbol": "BTC-USDT", "symbol": "BTC-USDT"})
    row = ex.klines(inst, "1h", 10)[0]
    assert row["base_volume"] == pytest.approx(387.196896)
    assert row["quote_volume"] == pytest.approx(23856976.004168117)


def test_okx_kline_swap_uses_volccy_for_base(monkeypatch):
    """合约 K 线：vol(第6列)=张, volCcy(第7列)=币 —— 取币数要用第 7 列。"""
    fake = _FakeTransport({
        "/api/v5/market/candles": {"code": "0", "data": [
            ["1795140000000", "61547.1", "62083.7", "61258", "62055.2",
             "884376.46", "8843.7646", "544660407.75124", "1"],
        ]},
    })
    monkeypatch.setattr(ex, "request_json", fake)
    inst = _inst(ct=0.01)
    inst.update({"native_symbol": "BTC-USDT-SWAP", "symbol": "BTC-USDT-SWAP"})
    row = ex.klines(inst, "1h", 10)[0]
    assert row["base_volume"] == pytest.approx(8843.7646)
    assert row["quote_volume"] == pytest.approx(544660407.75124)


def test_okx_orderbook_converts_contract_size_to_base(monkeypatch):
    """实测 BTC-USDT-SWAP 卖1 130.84 张 × ctVal 0.01 = 1.3084 BTC。"""
    fake = _FakeTransport({
        "/api/v5/market/books": {"code": "0", "data": [{
            "bids": [["61715.5", "586.44", "0", "10"]],
            "asks": [["61715.6", "130.84", "0", "15"]],
        }]},
    })
    monkeypatch.setattr(ex, "request_json", fake)
    inst = _inst(ct=0.01)
    inst.update({"native_symbol": "BTC-USDT-SWAP", "symbol": "BTC-USDT-SWAP"})
    book = ex.order_book(inst, 5)
    assert book["asks"][0][1] == pytest.approx(1.3084)
    assert book["asks"][0][2] == pytest.approx(61715.6 * 1.3084, rel=1e-6)


def test_okx_orderbook_klines_descending_is_sorted_ascending(monkeypatch):
    """OKX 返回新→旧，统一转成正序，否则时间序列工具会算反方向。"""
    fake = _FakeTransport({
        "/api/v5/market/candles": {"code": "0", "data": [
            ["1795143600000", "1", "1", "1", "1", "1", "1", "1", "0"],
            ["1795140000000", "1", "1", "1", "1", "1", "1", "1", "1"],
        ]},
    })
    monkeypatch.setattr(ex, "request_json", fake)
    inst = _inst(ct=0.01)
    inst.update({"native_symbol": "BTC-USDT-SWAP", "symbol": "BTC-USDT-SWAP"})
    rows = ex.klines(inst, "1h", 10)
    assert [r["ts"] for r in rows] == [1795140000000, 1795143600000]


def test_binance_ticker_falls_back_when_too_many_symbols(monkeypatch):
    """700+ 个 symbols 拼进 query 会 HTTP 414，必须走全量端点。"""
    insts = []
    for i in range(300):
        insts.append({"native_symbol": "S%dUSDT" % i, "symbol": "S%d/USDT:USDT" % i,
                      "market_type": "futures", "exchange": "binance",
                      "contract_value": 1.0, "contract_value_ccy": "S%d" % i, "is_inverse": False})
    fake = _FakeTransport({
        "/fapi/v1/ticker/24hr": [
            {"symbol": i["native_symbol"], "lastPrice": "1", "openPrice": "1",
             "highPrice": "1", "lowPrice": "1", "priceChangePercent": "0",
             "volume": "1", "quoteVolume": "1", "closeTime": 1795140000000}
            for i in insts
        ],
        "/fapi/v1/ticker/bookTicker": [
            {"symbol": i["native_symbol"], "bidPrice": "1", "askPrice": "1",
             "bidQty": "1", "askQty": "1"} for i in insts
        ],
    })
    monkeypatch.setattr(ex, "request_json", fake)
    out = ex.tickers("binance", insts)
    assert len(out) == 300
    ticker_call = next(c for c in fake.calls if "ticker/24hr" in c["url"])
    assert ticker_call["params"] is None


# ---------------------------------------------------------------- 错误契约
def test_error_to_dict_shape():
    exc = errors.bad_argument("坏的参数", hint="这样写")
    d = exc.to_dict()
    assert d["ok"] is False
    assert d["error"]["code"] == "bad_argument"
    assert d["error"]["hint"] == "这样写"


def test_rate_limited_has_default_hint():
    d = errors.rate_limited("okx").to_dict()
    assert d["error"]["code"] == "rate_limited"
    assert "重试" in d["error"]["hint"] or "稍等" in d["error"]["hint"]
