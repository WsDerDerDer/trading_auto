# -*- coding: utf-8 -*-
"""回归测试：每一条都对应独立审计实测发现的一个真实缺陷。

这些不是"假如可能错"的理论风险，是**曾经真的错了**的地方。改动相关代码前先跑这个文件。
每条注释写明当时的实测证据，避免后人以为可以在没有证据的情况下"简化"掉。
所有用例均为确定性离线测试，不触碰外部网络。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from exdata import api, errors, transport  # noqa: E402
from exdata import exchanges as ex  # noqa: E402
from exdata import symbols as sym  # noqa: E402


def _make_binance_fut_entry(native, base, quote="USDT", ctype="PERPETUAL"):
    return {
        "symbol": native,
        "status": "TRADING",
        "baseAsset": base,
        "quoteAsset": quote,
        "marginAsset": quote,
        "contractType": ctype,
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.1"},
            {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001", "maxQty": "1000"},
            {"filterType": "MIN_NOTIONAL", "notional": "5"},
        ],
    }


def _make_binance_spot_entry(native, base, quote="USDT"):
    return {
        "symbol": native,
        "status": "TRADING",
        "isSpotTradingAllowed": True,
        "baseAsset": base,
        "quoteAsset": quote,
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
            {"filterType": "LOT_SIZE", "stepSize": "0.00001", "minQty": "0.00001", "maxQty": "9000"},
            {"filterType": "NOTIONAL", "minNotional": "5"},
        ],
    }


def _offline_binance_catalog_mock(monkeypatch):
    """提供确定性离线币安合约/现货目录，替代真实触网请求。"""
    fut_payload = {
        "symbols": [
            _make_binance_fut_entry("BTCUSDT", "BTC", "USDT", "PERPETUAL"),
            _make_binance_fut_entry("BTCUSDT_261225", "BTC", "USDT", "CURRENT_QUARTER"),
            _make_binance_fut_entry("ARUSDT", "AR", "USDT", "PERPETUAL"),
            _make_binance_fut_entry("ARBUSDT", "ARB", "USDT", "PERPETUAL"),
            _make_binance_fut_entry("ONUSDT", "ON", "USDT", "PERPETUAL"),
            _make_binance_fut_entry("ONTUSDT", "ONT", "USDT", "PERPETUAL"),
            _make_binance_fut_entry("XAUUSDT", "XAU", "USDT", "PERPETUAL"),
            _make_binance_fut_entry("XAUTUSDT", "XAUT", "USDT", "PERPETUAL"),
            _make_binance_fut_entry("MEUSDT", "ME", "USDT", "PERPETUAL"),
            _make_binance_fut_entry("METUSDT", "MET", "USDT", "PERPETUAL"),
        ]
    }
    spot_payload = {
        "symbols": [
            _make_binance_spot_entry("BTCUSDT", "BTC", "USDT"),
        ]
    }
    fake = _Fake({
        "/fapi/v1/exchangeInfo": fut_payload,
        "/dapi/v1/exchangeInfo": {"symbols": []},
        "/api/v3/exchangeInfo": spot_payload,
    })
    monkeypatch.setattr(ex, "request_json", fake)
    return fake


@pytest.fixture(autouse=True)
def _isolate_caches():
    ex._CATALOG_CACHE.clear()
    transport.clear_cache()
    yield
    ex._CATALOG_CACHE.clear()
    transport.clear_cache()


# ---------------------------------------------------------------- 缺陷 1：静默换标的
@pytest.mark.parametrize("bad,real_coin", [
    ("ARBUSD", "AR"),    # 实测 ARB 0.1176 vs AR 2.383，差 20 倍
    ("ONTUSD", "ON"),    # 实测 ONT 0.03518 vs ON 0.1189，差 3.4 倍
    ("XAUTUSD", "XAU"),
    ("METUSD", "ME"),
])
def test_does_not_silently_resolve_to_a_different_coin(bad, real_coin, monkeypatch):
    """审计实测：旧版把 ARBUSD 解析成 AR 的规格/行情，还返回 ok:true。

    根因是 _split_pair 把结尾的 TUSD/BUSD 当计价币，加上"单标的 base 兜底"。
    现在必须报错并给出候选，绝不能让调用方拿到另一个币的数据。
    """
    _offline_binance_catalog_mock(monkeypatch)
    with pytest.raises(errors.ExDataError) as ei:
        ex.find_instrument("binance", "futures", bad)
    assert ei.value.code == "not_found"
    # 错误信息必须点名真实的同 base 标的，帮 agent 自我纠正
    hint = ei.value.hint or ""
    assert real_coin in hint, "错误提示应指出 %s 存在，实际: %s" % (real_coin, hint)


def test_find_instrument_prefers_single_candidate_on_exact_match(monkeypatch):
    """正常标的仍要能解析出来，别因为修 bug 把正常路径也堵死。"""
    _offline_binance_catalog_mock(monkeypatch)
    inst = ex.find_instrument("binance", "futures", "BTCUSDT")
    assert inst["base"] == "BTC" and inst["quote"] == "USDT"
    assert inst["contract_type"] == "PERPETUAL"


def test_find_instrument_prefers_perpetual_over_quarterly(monkeypatch):
    """币安有 BTCUSDT 与 BTCUSDT_261225 同时映射到同一 base/quote，优先永续。"""
    _offline_binance_catalog_mock(monkeypatch)
    inst = ex.find_instrument("binance", "futures", "BTC/USDT:USDT")
    assert inst["contract_type"] == "PERPETUAL"


# ---------------------------------------------------------------- 缺陷 2：现货查衍生数据
def test_funding_rejects_spot(monkeypatch):
    """审计实测：旧版 funding("BTCUSDT", market_type="spot") 返回 ok:true，
    但 funding_rate 与永续逐位相等（-2.551e-05），symbol 却标成 BTC/USDT。
    agent 会拿根本不属于现货的费率做 carry 判断。"""
    _offline_binance_catalog_mock(monkeypatch)
    with pytest.raises(errors.ExDataError) as ei:
        api.funding("BTCUSDT", market_type="spot")
    assert ei.value.code == "unsupported"


def test_open_interest_rejects_spot(monkeypatch):
    """审计实测：旧版现货 OI 返回 97441.272，与永续完全相等。"""
    _offline_binance_catalog_mock(monkeypatch)
    with pytest.raises(errors.ExDataError) as ei:
        api.open_interest("BTCUSDT", market_type="spot")
    assert ei.value.code == "unsupported"


# ---------------------------------------------------------------- 缺陷 3：单位自相矛盾
def test_okx_ticker_bid_qty_is_converted_to_base(monkeypatch):
    """审计实测：旧版同一行里 base_volume_24h 是币、bid_qty 是张。

    BTC-USDT-SWAP 原始 bidSz=269.48（张），若按 size_unit='contracts(1=0.01 BTC)' 读，
    agent 会算出 100 倍错误的名义额。现在 bid_qty 已折成币，整条记录 size_unit='base'。
    """
    fake = _Fake({
        "/api/v5/market/tickers": {"code": "0", "data": [{
            "instId": "BTC-USDT-SWAP", "last": "61685.5", "open24h": "62634.4",
            "bidPx": "61685.5", "askPx": "61685.6", "bidSz": "269.48", "askSz": "100",
            "vol24h": "15000000", "volCcy24h": "150000", "high24h": "64054",
            "low24h": "61256.6", "ts": "1795142888176",
        }]},
    })
    monkeypatch.setattr(ex, "request_json", fake)
    inst = _okx_swap()
    out = ex._okx_tickers([inst])["BTC-USDT-SWAP"]
    assert out["bid_qty"] == pytest.approx(269.48 * 0.01)  # 张 → 币
    assert out["ask_qty"] == pytest.approx(100 * 0.01)
    assert out["size_unit"] == "base"
    # 整条记录的 size 都是币，所以 价×量 就是正确名义额
    assert out["bid"] * out["bid_qty"] == pytest.approx(61685.5 * 2.6948, rel=1e-6)


def test_okx_inverse_ticker_bid_qty_uses_price():
    """反向合约 1 张 = 100 USD 名义，折币要除价格。审计实测放大 620.8 倍。"""
    fake = _Fake({
        "/api/v5/market/tickers": {"code": "0", "data": [{
            "instId": "BTC-USD-SWAP", "last": "61745.7", "open24h": "62539.1",
            "bidPx": "61752.2", "askPx": "61752.3", "bidSz": "100", "askSz": "100",
            "vol24h": "4244456.9", "volCcy24h": "6776.4773", "high24h": "63984",
            "low24h": "61183.9", "ts": "1795143179669",
        }]},
    })
    import exdata.exchanges as mod
    orig = mod.request_json
    mod.request_json = fake
    try:
        inst = _okx_inverse()
        out = mod._okx_tickers([inst])["BTC-USD-SWAP"]
    finally:
        mod.request_json = orig
    assert out["bid_qty"] == pytest.approx(100 * 100 / 61752.2, rel=1e-9)


# ---------------------------------------------------------------- 缺陷 4：K线 closed 撒谎
def test_okx_kline_closed_comes_from_confirm_column():
    """审计实测：旧版硬编码 closed=True，而原始 confirm=0 的那根还在变
    （三次采样收盘价 61799.6 → 61809.7 → 61810.1）。agent 会把未收线当定稿信号。"""
    fake = _Fake({
        "/api/v5/market/candles": {"code": "0", "data": [
            ["1795143600000", "1", "2", "0.5", "1.5", "10", "0.1", "6", "0"],  # 未收线
            ["1795140000000", "1", "2", "0.5", "1.5", "10", "0.1", "6", "1"],  # 已收线
        ]},
    })
    import exdata.exchanges as mod
    orig = mod.request_json
    mod.request_json = fake
    try:
        rows = mod.klines(_okx_swap(), "1h", 10)
    finally:
        mod.request_json = orig
    by_ts = {r["ts"]: r for r in rows}
    assert by_ts[1795140000000]["closed"] is True
    assert by_ts[1795143600000]["closed"] is False


# ---------------------------------------------------------------- 缺陷 5：资金费间隔硬编码
def test_okx_funding_interval_inferred_from_prev_funding_time():
    """审计实测：60 个 USDT 永续里 24 个是 4h。旧版硬编码 8h，
    导致 WIF 年化 -2.2057%（真值 -4.4114%）、OKB 5.475%（真值 10.95%）正好差一倍。"""
    fake = _Fake({
        "/api/v5/public/funding-rate": {"code": "0", "data": [{
            "instId": "OKB-USDT-SWAP", "fundingRate": "0.000125",
            "fundingTime": "1795161600000", "prevFundingTime": "1795147200000",  # 相差 4h
        }]},
    })
    import exdata.exchanges as mod
    orig = mod.request_json
    mod.request_json = fake
    try:
        cur = mod.funding_current(_okx_swap())
    finally:
        mod.request_json = orig
    assert cur["funding_interval_hours"] == 4.0
    # 年化必须按 4h 算：0.0125% × 6 次/天 × 365
    assert cur["annualized_pct"] == pytest.approx(0.000125 * 6 * 365 * 100, rel=1e-6)


def test_funding_interval_falls_back_to_8h_when_unknown():
    fake = _Fake({
        "/api/v5/public/funding-rate": {"code": "0", "data": [{
            "instId": "BTC-USDT-SWAP", "fundingRate": "0.00001",
            "fundingTime": "1795161600000",
        }]},
        "/api/v5/public/funding-rate-history": {"code": "0", "data": []},
    })
    import exdata.exchanges as mod
    orig = mod.request_json
    mod.request_json = fake
    try:
        cur = mod.funding_current(_okx_swap())
    finally:
        mod.request_json = orig
    assert cur["funding_interval_hours"] == 8.0


# ---------------------------------------------------------------- 缺陷 6：fillable 谎言
def test_slippage_fillable_is_false_when_book_too_shallow():
    """审计实测：旧版 fillable 恒为 True，而两侧都可能返回 None，语义自相矛盾。
    实测币安合约 depth=1000 时 37.5% 的侧返回 null 却标 fillable=true。"""
    bids = [[100.0, 1.0, 100.0]]
    asks = [[101.0, 1.0, 101.0]]
    res = api._walk_slippage(bids, asks, 100.5, 10_000.0)  # 要 1 万，深度只有 100
    assert res["buy"] is None and res["sell"] is None
    assert res["fillable"] is False


def test_slippage_fillable_is_true_when_deep_enough():
    bids = [[100.0, 100.0, 10_000.0]]
    asks = [[101.0, 100.0, 10_100.0]]
    res = api._walk_slippage(bids, asks, 100.5, 5_000.0)
    assert res["fillable"] is True
    assert res["buy"]["filled_quote"] == pytest.approx(5_000.0)
    # 买是吃卖盘，VWAP 应 ≥ best_ask
    assert res["buy"]["vwap"] >= 101.0


# ---------------------------------------------------------------- 缺陷 7：榜单静默残缺
def test_okx_leaderboard_does_not_fetch_funding_per_symbol(monkeypatch):
    """审计实测：旧版榜单模式对 531 个标的逐个拉 funding-rate = 531 请求 / 75 秒，
    且 531 个缓存 key 会把 TTL 缓存整体挤爆，第二次仍然 79 秒。"""
    calls = []

    def fake_request(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0,
                     method="GET"):
        calls.append(url)
        if "/api/v5/public/instruments" in url:
            return {"code": "0", "data": [{
                "instId": "BTC-USDT-SWAP", "instFamily": "BTC-USDT", "instType": "SWAP",
                "ctVal": "0.01", "ctValCcy": "BTC", "ctType": "linear", "settleCcy": "USDT",
                "tickSz": "0.1", "lotSz": "0.01", "minSz": "0.01", "lever": "100",
                "state": "live", "baseCcy": "", "quoteCcy": "",
            }]}
        if "/api/v5/market/tickers" in url:
            return {"code": "0", "data": [
                {"instId": "BTC-USDT-SWAP", "last": "100", "open24h": "99",
                 "bidPx": "99.9", "askPx": "100.1", "bidSz": "10", "askSz": "10",
                 "vol24h": "1000", "volCcy24h": "10", "high24h": "101",
                 "low24h": "98", "ts": "1795142888176"},
            ]}
        raise AssertionError("榜单模式不该调用 %s" % (url,))

    monkeypatch.setattr(ex, "request_json", fake_request)
    r = api.tickers(exchange="okx", market_type="futures", limit=5)
    assert r["ok"] is True
    assert not any("funding-rate" in c for c in calls), "榜单模式仍在逐标的查资金费"


def test_ticker_symbol_mode_still_fetches_funding(monkeypatch):
    """传 symbols 时仍要补资金费（这时 N 很小，代价可接受）。"""
    fake = _Fake({
        "/api/v5/public/instruments": {"code": "0", "data": [{
            "instId": "BTC-USDT-SWAP", "instFamily": "BTC-USDT", "instType": "SWAP",
            "ctVal": "0.01", "ctValCcy": "BTC", "ctType": "linear", "settleCcy": "USDT",
            "tickSz": "0.1", "lotSz": "0.01", "minSz": "0.01", "lever": "100",
            "state": "live", "baseCcy": "", "quoteCcy": "",
        }]},
        "/api/v5/market/tickers": {"code": "0", "data": [
            {"instId": "BTC-USDT-SWAP", "last": "100", "open24h": "99",
             "bidPx": "99.9", "askPx": "100.1", "bidSz": "10", "askSz": "10",
             "vol24h": "1000", "volCcy24h": "10", "high24h": "101",
             "low24h": "98", "ts": "1795142888176"}]},
        "/api/v5/public/mark-price": {"code": "0", "data": [
            {"instId": "BTC-USDT-SWAP", "markPx": "100.05"}]},
        "/api/v5/public/funding-rate": {"code": "0", "data": [
            {"instId": "BTC-USDT-SWAP", "fundingRate": "0.0001",
             "fundingTime": "1795161600000", "prevFundingTime": "1795132800000"}]},
    })
    monkeypatch.setattr(ex, "request_json", fake)
    r = api.tickers(["BTC-USDT-SWAP"])
    t = r["tickers"][0]
    assert t["mark_price"] == pytest.approx(100.05)
    assert t["funding_rate"] == pytest.approx(0.0001)


# ---------------------------------------------------------------- 缺陷 8：health ok 语义
def test_health_ok_requires_all_three(monkeypatch):
    """审计实测：旧版 1/3 可用时 ok=true，agent 拿 ok 做门禁会被放行。"""
    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        if "okx.com" in url:
            raise errors.upstream("okx", "模拟不可达")
        return {"serverTime": 1795142888176}

    monkeypatch.setattr(ex, "request_json", fake)
    r = api.health()
    assert r["ok"] is False
    assert r["reachable"] == 2 and r["total"] == 3
    assert r["partial"] is True


def test_health_all_failed_reports_error_object(monkeypatch):
    """审计实测：旧版全失败时 ok=false 却没有 error 字段，违反错误契约。"""
    def fake(*a, **kw):
        raise errors.upstream("x", "模拟不可达")

    monkeypatch.setattr(ex, "request_json", fake)
    r = api.health()
    assert r["ok"] is False
    assert r["error"]["code"] == "upstream_error"


# ---------------------------------------------------------------- 缺陷 9：目录失败静默返回空
def test_list_instruments_raises_when_catalog_unavailable(monkeypatch):
    """审计实测：旧版目录失败时返回 ok:true/count:0，
    agent 会读成"这个标的不存在"而不是"这次没取到目录"。"""
    monkeypatch.setattr(ex, "catalog", lambda e, m: (_ for _ in ()).throw(
        errors.upstream(e, "模拟目录失败")))
    with pytest.raises(errors.ExDataError) as ei:
        api.list_instruments(exchange="binance", market_type="futures")
    assert ei.value.code == "upstream_error"


def test_instrument_spec_all_failed_raises_instead_of_empty_ok(monkeypatch):
    """审计实测：旧版全部标的失败时返回 ok:true/count:0。"""
    _offline_binance_catalog_mock(monkeypatch)
    with pytest.raises(errors.ExDataError) as ei:
        api.instrument_spec(["NOTAREALCOIN1", "NOTAREALCOIN2"])
    assert ei.value.code == "not_found"


# ---------------------------------------------------------------- 缺陷 10：单项失败不可见
def test_long_short_reports_partial_failures(monkeypatch):
    """审计实测：旧版单项失败只把 series 置 null，agent 无法区分
    "该交易所没这项数据"和"这次被限频了"。"""
    def fake(exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0, method="GET"):
        if "/api/v5/public/instruments" in url:
            return {"code": "0", "data": [{
                "instId": "BTC-USDT-SWAP", "instFamily": "BTC-USDT", "instType": "SWAP",
                "ctVal": "0.01", "ctValCcy": "BTC", "ctType": "linear", "settleCcy": "USDT",
                "tickSz": "0.1", "lotSz": "0.01", "minSz": "0.01", "lever": "100",
                "state": "live", "baseCcy": "", "quoteCcy": "",
            }]}
        if "taker-volume" in url:
            raise errors.rate_limited("okx")
        return {"code": "0", "data": [["1795140000000", "1.23"]]}

    monkeypatch.setattr(ex, "request_json", fake)
    r = api.long_short("BTC-USDT-SWAP", timeframe="1h", limit=5)
    assert r["ok"] is True
    assert r["partial"] is True
    assert "taker_buy_sell" in r["failed_series"]


# ---------------------------------------------------------------- helpers
class _Fake:
    def __init__(self, responses):
        self.responses = responses

    def __call__(self, exchange, url, params=None, json_body=None, ttl=0.0, timeout=15.0,
                 method="GET"):
        for key, value in self.responses.items():
            if key in url:
                return value
        raise AssertionError("未预期的请求: %s" % (url,))


def _okx_swap():
    return {"exchange": "okx", "market_type": "futures", "symbol": "BTC-USDT-SWAP",
            "native_symbol": "BTC-USDT-SWAP", "base": "BTC", "quote": "USDT",
            "contract_value": 0.01, "contract_value_ccy": "BTC", "is_inverse": False}


def _okx_inverse():
    return {"exchange": "okx", "market_type": "futures", "symbol": "BTC-USD-SWAP",
            "native_symbol": "BTC-USD-SWAP", "base": "BTC", "quote": "USD",
            "contract_value": 100.0, "contract_value_ccy": "USD", "is_inverse": True}
