# -*- coding: utf-8 -*-
"""技术指标的离线测试：纯计算，不触网。

每条断言都用**可手算的构造序列**，而不是"跑一遍看不像报错"。
指标最容易错的三处：EMA 种子与对齐、Wilder 平滑的窗口长度、除零边界。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from exdata import errors  # noqa: E402
from exdata import technicals as ti  # noqa: E402


def bars(closes, highs=None, lows=None, opens=None, vols=None, start_ts=0, step_h=3600000,
         closed=True):
    """从收盘价序列造**原始 K 线行**（ex_klines 的键名），再交给 to_series 规格化。

    不要在这里直接产出短键名：那样 to_series 会把每行都当缺价丢掉，
    测试会因为「没有数据」而通过，验证不到任何东西。
    """
    out = []
    for i, c in enumerate(closes):
        h = highs[i] if highs else c + 1
        l = lows[i] if lows else c - 1
        o = opens[i] if opens else c
        v = vols[i] if vols else 10.0
        out.append({"ts": start_ts + i * step_h, "open": o, "high": h, "low": l,
                    "close": c, "base_volume": v, "quote_volume": v * c,
                    "closed": closed})
    return out


# ---------------------------------------------------------------- 序列规格化
def test_to_series_maps_keys_and_drops_incomplete_rows():
    rows = [
        {"ts": 1, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5,
         "base_volume": 3.0, "quote_volume": 4.5, "closed": True},
        # close 缺失 → 整行丢弃，否则后面所有窗口都会错位一格
        {"ts": 2, "open": 1.0, "high": 2.0, "low": 0.5, "close": None,
         "base_volume": 3.0, "quote_volume": 4.5, "closed": True},
        {"ts": 3, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.7},
    ]
    got = ti.to_series(rows)
    assert [r["ts"] for r in got] == [1, 3]
    assert got[0] == {"ts": 1, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5,
                      "bv": 3.0, "qv": 4.5, "closed": True}
    assert got[1]["closed"] is None


def test_to_series_handles_empty():
    assert ti.to_series(None) == []
    assert ti.to_series([]) == []


# ---------------------------------------------------------------- EMA
def test_ema_series_is_aligned_and_hand_checkable():
    """n=2 的 EMA 可手算：seed=(1+2)/2=1.5，下一根 = 3*2/3 + 1.5*1/3 = 2.5。

    等长对齐是硬要求：早期版本返回的列表比输入短，快慢线相减时索引越界。
    """
    vals = [1.0, 2.0, 3.0]
    got = ti._ema_series(vals, 2)
    assert len(got) == len(vals), "EMA 序列必须与输入等长"
    assert got[0] is None
    assert got[1] == pytest.approx(1.5)
    assert got[2] == pytest.approx(2.5)


def test_ema_equals_sma_when_window_exactly_fills_series():
    """len(vals)==n 时 EMA 的精确定义就等于 SMA(n)——这是该定义的边界，不是近似。"""
    vals = [5.0, 7.0, 9.0, 11.0, 13.0]
    assert ti.ema(vals, 5) == pytest.approx(sum(vals) / 5)


def test_ema_of_constant_series_is_the_constant():
    assert ti.ema([42.0] * 50, 20) == pytest.approx(42.0)


def test_ema_returns_none_below_window():
    assert ti.ema([1.0, 2.0, 3.0], 5) is None


# ---------------------------------------------------------------- ATR
def test_atr_of_constant_range_is_that_range():
    """每根 TR 恒为 high-low=2 → ATR 必须收敛到 2，与种子口径无关。"""
    closes = [100.0] * 40
    s = ti.to_series(bars(closes, highs=[101.0] * 40, lows=[99.0] * 40))
    assert ti.atr(s, 14) == pytest.approx(2.0)


def test_atr_uses_previous_close_for_gaps():
    """跳空必须计入 TR：前收 100、本根高 120 低 119 → TR=20，不是 1。"""
    s = ti.to_series([
        {"ts": 0, "open": 100, "high": 100.5, "low": 99.5, "close": 100},
        {"ts": 1, "open": 119, "high": 120, "low": 119, "close": 119.5},
    ])
    trs = [ti.true_range(s[1]["h"], s[1]["l"], s[0]["c"])]
    assert trs[0] == pytest.approx(20.0)


def test_atr_none_when_too_short():
    assert ti.atr(ti.to_series(bars([1.0] * 5)), 14) is None


def test_atr_pct_is_atr_over_last_close():
    s = ti.to_series(bars([100.0] * 40, highs=[101.0] * 40, lows=[99.0] * 40))
    assert ti.atr_pct(s, 14) == pytest.approx(2.0)


def test_atr_percentile_of_rising_volatility_is_high():
    """波动持续放大时，当前 ATR% 应处在历史高分位。"""
    closes, highs, lows = [], [], []
    for i in range(120):
        c = 100.0
        rng = 1.0 + i * 0.1
        closes.append(c)
        highs.append(c + rng)
        lows.append(c - rng)
    s = ti.to_series(bars(closes, highs=highs, lows=lows))
    p = ti.atr_percentile(s, 14, 200)
    assert p is not None and p > 90


def test_atr_percentile_normalizes_by_price_not_absolute_atr():
    """**回归：绝对 ATR 会随价格崩塌而萎缩，必须按 ATR% 算分位。**

    实测 XSOXL 从 169.78 跌到 30.77（-82%）后：绝对 ATR 掉到历史低位（分位 26），
    但 ATR/价格 是历史最高（100）。用绝对口径会误报「波动平静、可以加仓」，
    方向完全反了。

    构造：先 80 根在 200 横盘 ±2%，再 60 根每根跌 2% 且区间仍是 ±2%。
    每根 K 线的百分比区间全程恒定（TR%% ≈ 4%%），但绝对 ATR 从 8.0 掉到 2.4。
    """
    closes = [200.0] * 80
    p = 200.0
    for _ in range(60):
        p *= 0.98
        closes.append(p)
    highs = [c * 1.02 for c in closes]
    lows = [c * 0.98 for c in closes]
    s = ti.to_series(bars(closes, highs=highs, lows=lows))

    abs_atr = ti.atr_series(s, 14)
    assert abs_atr[-1] < abs_atr[10] * 0.5, "构造失败：价格崩了但绝对 ATR 没萎缩"

    pct = ti.atr_percentile(s, 14, 200)
    assert pct == pytest.approx(100.0), (
        "百分比区间全程恒定时应是最高分位；返回低分位说明又用回了绝对 ATR")


# ---------------------------------------------------------------- 布林
def test_bollinger_of_constant_series_has_zero_bandwidth_and_no_pct_b():
    """价格恒定时上下轨重合，%B 是 0/0。必须返回 None 而不是抛除零异常。"""
    s = ti.to_series(bars([50.0] * 30))
    b = ti.bollinger(s, 20, 2.0)
    assert b["bandwidth_pct"] == pytest.approx(0.0)
    assert b["pct_b"] is None
    assert b["upper"] == pytest.approx(b["lower"]) == pytest.approx(50.0)


def test_bollinger_pct_b_above_one_when_close_above_upper():
    s = ti.to_series(bars([10.0] * 19 + [100.0]))
    b = ti.bollinger(s, 20, 2.0)
    assert b["pct_b"] > 1.0
    assert b["upper"] < 100.0


def test_bollinger_none_below_window():
    assert ti.bollinger(ti.to_series(bars([1.0] * 5)), 20) is None


def test_bandwidth_percentile_of_expanding_bands_is_high():
    closes = [100.0 + (i % 2) * (0.2 + i * 0.08) for i in range(120)]
    s = ti.to_series(bars(closes))
    p = ti.bollinger_bandwidth_percentile(s, 20, 2.0, 200)
    assert p is not None and p > 80


# ---------------------------------------------------------------- ADX
def test_adx_on_monotonic_uptrend_points_up():
    closes = [100.0 + i for i in range(80)]
    s = ti.to_series(bars(closes, highs=[c + 1 for c in closes],
                          lows=[c - 1 for c in closes]))
    a = ti.adx(s, 14)
    assert a["dir"] == "up"
    assert a["di_plus"] > a["di_minus"]
    assert a["adx"] > 25 and a["state"] == "trending"


def test_adx_on_monotonic_downtrend_points_down():
    closes = [200.0 - i for i in range(80)]
    s = ti.to_series(bars(closes, highs=[c + 1 for c in closes],
                          lows=[c - 1 for c in closes]))
    a = ti.adx(s, 14)
    assert a["dir"] == "down"
    assert a["di_minus"] > a["di_plus"]


def test_adx_flat_series_is_range_not_trend():
    s = ti.to_series(bars([100.0] * 80, highs=[101.0] * 80, lows=[99.0] * 80))
    a = ti.adx(s, 14)
    assert a["state"] == "range"


def test_adx_needs_two_windows():
    """ADX 要两轮修氏平滑（DX 一轮 + ADX 一轮），所以至少 2n 根。"""
    assert ti.adx(ti.to_series(bars([1.0] * 27)), 14) is None
    assert ti.adx(ti.to_series(bars([float(i) for i in range(28)])), 14) is not None


# ---------------------------------------------------------------- RSI
def test_rsi_extremes_and_flat():
    up = ti.to_series(bars([100.0 + i for i in range(40)]))
    down = ti.to_series(bars([200.0 - i for i in range(40)]))
    flat = ti.to_series(bars([100.0] * 40))
    assert ti.rsi(up, 14) == pytest.approx(100.0)
    assert ti.rsi(down, 14) == pytest.approx(0.0)
    # 全平：涨跌都是 0，RS 是 0/0。返回 50（中性）而不是 None 或崩掉。
    assert ti.rsi(flat, 14) == pytest.approx(50.0)


def test_rsi_none_below_window():
    assert ti.rsi(ti.to_series(bars([1.0] * 14)), 14) is None


# ---------------------------------------------------------------- MACD
def test_macd_bar_count_matches_alignment():
    """MACD 线从慢线的第 slow 根开始有值，条数必须是 len-slow+1。"""
    closes = [float(100 + (i % 7)) for i in range(60)]
    m = ti.macd(ti.to_series(bars(closes)))
    assert m["macd_bars"] == len(closes) - 26 + 1


def test_macd_hist_equals_macd_minus_signal():
    closes = [float(100 + (i % 11)) for i in range(60)]
    m = ti.macd(ti.to_series(bars(closes)))
    assert m["hist"] == pytest.approx(m["macd"] - m["signal"], rel=1e-6, abs=1e-8)


def test_macd_measures_acceleration_not_slope():
    """**这条是语义基线，不是实现细节。**

    线性等速上涨时 MACD 收敛到一个正常数，信号线也追上来，hist≈0、above_signal=False。
    所以「MACD 在信号线上方」不等于「在涨」——它衡量的是**加速度**。
    早期我按「持续上涨 → above_signal 必为 True」写断言，是错的；
    真实上涨中 MACD 走平正是健康的等速趋势。
    """
    linear = [100.0 + i * 2 for i in range(80)]
    m = ti.macd(ti.to_series(bars(linear)))
    assert m["macd"] == pytest.approx(14.0, abs=1e-6)
    assert m["hist"] == pytest.approx(0.0, abs=1e-6)
    assert m["above_signal"] is False


def test_macd_positive_hist_when_uptrend_accelerates():
    accelerating = [100.0 + 0.05 * i * i for i in range(80)]
    m = ti.macd(ti.to_series(bars(accelerating)))
    assert m["macd"] > 0
    assert m["above_signal"] is True


def test_macd_negative_hist_when_uptrend_decelerates():
    """仍在上涨但斜率变小 → 柱状转负。这就是「顶背离」的算术来源。"""
    decelerating = [100.0 + 8 * i - 0.05 * i * i for i in range(80)]
    m = ti.macd(ti.to_series(bars(decelerating)))
    assert m["macd"] > 0
    assert m["above_signal"] is False


def test_macd_negative_on_persistent_downtrend():
    closes = [300.0 - i * 2 for i in range(80)]
    m = ti.macd(ti.to_series(bars(closes)))
    assert m["macd"] < 0


def test_macd_none_when_series_too_short():
    assert ti.macd(ti.to_series(bars([1.0] * 34))) is None


def test_macd_bull_cross_detected_after_turn():
    """先跌后涨，末端应出现 bull 交叉或至少 already above_signal。"""
    closes = [200.0 - i for i in range(50)] + [150.0 + i for i in range(30)]
    m = ti.macd(ti.to_series(bars(closes)))
    assert m["above_signal"] is True


# ---------------------------------------------------------------- 量能
def test_volume_stats_compares_against_previous_bars_only():
    """均量窗口不能包含当前 bar，否则放量会把基准一起抬高。"""
    vols = [10.0] * 20 + [40.0]
    closes = [100.0] * 21
    s = bars(closes, vols=vols, highs=[101.0] * 21, lows=[99.0] * 21)
    v = ti.volume_stats(ti.to_series(s), 20)
    assert v["avg_vol_quote"] == pytest.approx(10.0 * 100.0)
    assert v["ratio"] == pytest.approx(4.0)
    assert v["state"] == "spike"


def test_volume_stats_light_state():
    vols = [10.0] * 20 + [5.0]
    closes = [100.0] * 21
    v = ti.volume_stats(ti.to_series(bars(closes, vols=vols)), 20)
    assert v["state"] == "light"


def test_vwap_of_constant_price_is_that_price():
    closes = [77.0] * 60
    assert ti.vwap(ti.to_series(bars(closes)), 50) == pytest.approx(77.0)


def test_volume_profile_poc_lands_in_densest_bucket():
    """构造 20 根在 100 附近、1 根在 200 的序列：POC 必须落在低价区。"""
    closes = [100.0] * 20 + [200.0]
    highs = [100.5] * 20 + [200.5]
    lows = [99.5] * 20 + [199.5]
    v = ti.volume_profile(ti.to_series(bars(closes, highs=highs, lows=lows)), 20, 200)
    assert v["poc_price"] < 130
    assert v["poc_volume_pct"] > 90


def test_volume_profile_value_area_brackets_poc():
    v = ti.volume_profile(ti.to_series(bars([float(100 + i) for i in range(60)])), 20, 200)
    assert v["val"] <= v["poc_price"] <= v["vah"]
    assert v["range_low"] <= v["val"] and v["vah"] <= v["range_high"]


def test_volume_profile_none_when_flat_range():
    """所有价格相同 → 区间为 0，分箱无意义，返回 None 而不是崩。"""
    assert ti.volume_profile(ti.to_series(bars([50.0] * 30, highs=[50.0] * 30,
                                               lows=[50.0] * 30)), 20, 200) is None


# ---------------------------------------------------------------- 结构位
def test_swing_finds_extreme_with_ts():
    closes = [100.0] * 10 + [150.0] + [100.0] * 10
    highs = [c + 1 for c in closes]
    lows = [c - 1 for c in closes]
    s = ti.to_series(bars(closes, highs=highs, lows=lows))
    sw = ti.swing(s, 50)
    assert sw["high"] == pytest.approx(151.0)
    assert sw["high_ts"] == 10 * 3600000


def test_sr_zones_split_above_and_below_price():
    s = ti.to_series(bars([100.0] * 40 + [130.0] + [100.0] * 40 + [80.0] + [100.0] * 40,
                          highs=[101.0] * 40 + [131.0] + [101.0] * 40 + [81.0] + [101.0] * 40,
                          lows=[99.0] * 40 + [129.0] + [99.0] * 40 + [79.0] + [99.0] * 40))
    z = ti.sr_zones(s, 100.0, 200, 3)
    assert all(p["price"] > 100 for p in z["resistance"])
    assert all(p["price"] < 100 for p in z["support"])


def test_fib_levels_descend_from_high():
    s = ti.to_series(bars([100.0 + i for i in range(60)]))
    f = ti.fib_levels(s, 100)
    levels = f["levels"]
    assert levels["78.6%"] < levels["61.8%"] < levels["50.0%"] < levels["38.2%"] < levels["23.6%"]
    assert f["high"] >= levels["23.6%"]


def test_prev_day_levels_aggregates_by_utc_day():
    """1h 序列：前一日的高/低/收必须来自整日聚合，不是上一根 bar。"""
    rows = []
    for day in (0, 1):
        for hour in range(24):
            base = 100.0 + day * 10
            rows.append({"ts": day * 86400000 + hour * 3600000,
                         "open": base, "high": base + 5, "low": base - 5,
                         "close": base + hour * 0.1, "base_volume": 1.0,
                         "quote_volume": 100.0, "closed": True})
    p = ti.prev_day_levels(ti.to_series(rows))
    assert p["high"] == pytest.approx(105.0)
    assert p["low"] == pytest.approx(95.0)
    assert p["close"] == pytest.approx(102.3)


def test_prev_day_levels_none_with_single_day():
    assert ti.prev_day_levels(ti.to_series(bars([100.0] * 5))) is None


def test_gap_reports_max_absolute_gap():
    closes = [100.0, 100.0, 100.0, 100.0]
    opens = [100.0, 100.0, 100.0, 130.0]
    s = ti.to_series(bars(closes, opens=opens))
    g = ti.gap(s, 3)
    assert g["max_abs_gap_pct"] == pytest.approx(30.0)


# ---------------------------------------------------------------- 聚合与口径
def test_annualization_bars_per_timeframe():
    assert ti.annualization_bars("1h") == 8760
    assert ti.annualization_bars("1d") == 365
    assert ti.annualization_bars("4h") == 2190
    assert ti.annualization_bars("7h") is None


def test_realized_vol_of_constant_price_is_zero():
    r = ti.realized_vol(ti.to_series(bars([100.0] * 40)), 20, 8760)
    assert r["stdev_pct"] == pytest.approx(0.0)


def test_realized_vol_scales_with_sqrt_of_annualization():
    r1 = ti.realized_vol(ti.to_series(bars([100.0 + (i % 5) for i in range(40)])), 20, 365)
    r2 = ti.realized_vol(ti.to_series(bars([100.0 + (i % 5) for i in range(40)])), 20, 4 * 365)
    assert r2["annualized_pct"] == pytest.approx(r1["annualized_pct"] * 2, rel=1e-6)


def test_realized_vol_carries_annualization_assumption():
    r = ti.realized_vol(ti.to_series(bars([100.0 + (i % 5) for i in range(40)])), 20, 8760)
    assert r["annualization_bars"] == 8760


def test_compute_reports_warmup_honestly():
    """只有 30 根时 ema200 是 None，warmup 必须同时说 False。

    否则 None 会被读成「算出来是 0」或「价格就在 EMA200 上」。
    """
    out = ti.compute(ti.to_series(bars([100.0 + i for i in range(30)])), "1h")
    assert out["trend"]["ema200"] is None
    assert out["warmup"]["ema200"] is False
    assert out["warmup"]["ema20"] is True
    assert out["warmup"]["adx14"] is True
    assert out["warmup"]["macd"] is False


def test_compute_separates_computable_from_converged():
    """**有值 ≠ 值可信。** EMA200 要 600 根才脱开种子，200 根时是「算得出但临界」。

    实测 XSOXL 现货日线只有 130 根（2026-07-15 起）：EMA200 算不出来。
    SOXL 期货日线 190 根：EMA200 同样算不出来。这个区分就是为了不让
    「有了一个数」被当成「这个数能用来判断长期趋势」。
    """
    out = ti.compute(ti.to_series(bars([100.0 + (i % 5) for i in range(250)])), "1d")
    assert out["warmup"]["ema200"] is True
    assert out["converged"]["ema200"] is False
    assert out["warmup"]["ema20"] is True
    assert out["converged"]["ema20"] is True


def test_compute_groups_filter():
    s = ti.to_series(bars([100.0 + (i % 9) for i in range(120)]))
    out = ti.compute(s, "1h", groups=["momentum"])
    assert "momentum" in out
    for absent in ("trend", "volatility", "volume", "levels"):
        assert absent not in out


def test_compute_all_keyword():
    s = ti.to_series(bars([100.0 + (i % 9) for i in range(120)]))
    out = ti.compute(s, "1h", groups=["all"])
    for present in ("trend", "momentum", "volatility", "volume", "levels"):
        assert present in out


def test_compute_unknown_group_falls_back_to_all():
    """拼错的 group 不能静默返回空 dict——那会让调用方以为标的没数据。"""
    s = ti.to_series(bars([100.0 + (i % 9) for i in range(120)]))
    out = ti.compute(s, "1h", groups=["nonsense"])
    assert "trend" in out and "momentum" in out


def test_compute_empty_series_reports_error_not_exception():
    assert ti.compute([], "1h") == {"error": "no_bars_bypassed_all_filters"}


def test_compute_notes_never_contain_directional_advice():
    """notes 只陈述读数，不出现买卖建议词。指标层不该替调用方下决定。"""
    out = ti.compute(ti.to_series(bars([100.0 + (i % 13) for i in range(120)])), "1h")
    joined = " ".join(out["notes"])
    for banned in ("买入", "卖出", "做多", "做空", "建议", "目标价"):
        assert banned not in joined


def test_ema_stack_labels():
    assert ti._ema_stack(3.0, 2.0, 1.0) == "bull_stack"
    assert ti._ema_stack(1.0, 2.0, 3.0) == "bear_stack"
    assert ti._ema_stack(2.0, 1.0, 3.0) == "tangled"
    assert ti._ema_stack(2.0, 1.0, None) == "up_short"
    assert ti._ema_stack(None, 1.0, 3.0) is None


# ---------------------------------------------------------------- api 层：未收盘过滤
@pytest.fixture
def stub_klines(monkeypatch):
    """替换 exchanges.klines，返回带一根未收盘 bar 的固定序列。

    未收盘 bar 的 close 故意写成 999：如果它漏进了计算，close 会是 999。
    """
    from exdata import api as api_mod

    rows = [
        {"ts": i * 3600000, "datetime": None,
         "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
         "base_volume": 5.0, "quote_volume": 500.0, "trades": None, "closed": True}
        for i in range(60)
    ]
    rows.append({"ts": 60 * 3600000, "datetime": None,
                 "open": 100.0, "high": 999.0, "low": 99.0, "close": 999.0,
                 "base_volume": 5.0, "quote_volume": 500.0, "trades": None,
                 "closed": False})

    inst = {"exchange": "okx", "market_type": "spot", "symbol": "XSOXL-USDT",
            "native_symbol": "XSOXL-USDT", "base": "XSOXL", "quote": "USDT",
            "contract_type": None, "settle": None, "status": "live",
            "tick_size": 0.01, "step_size": 0.01, "min_qty": 0.01,
            "min_notional": 1.0, "contract_value": None, "max_leverage": None,
            "tiers": None}

    def fake_resolve(raw, exchange, market_type):
        return inst

    def fake_klines(i, tf, limit):
        return list(rows)

    monkeypatch.setattr(api_mod, "_resolve", fake_resolve)
    monkeypatch.setattr(api_mod.ex, "klines", fake_klines)
    return rows


def test_technicals_drops_unclosed_bar_by_default(stub_klines):
    r = api_technicals(["XSOXL-USDT"], exchange="okx", market_type="spot")
    i = r["instruments"][0]
    assert i["bars_dropped_unclosed"] == 1
    assert i["basis"] == "closed_bars_only"
    assert i["unclosed_included"] is False
    assert i["close"] == pytest.approx(100.0), "未收盘 bar 的 close=999 漏进了计算"


def test_technicals_includes_unclosed_when_asked_and_labels_it(stub_klines):
    r = api_technicals(["XSOXL-USDT"], exchange="okx", market_type="spot",
                       include_unclosed=True)
    i = r["instruments"][0]
    assert i["bars_dropped_unclosed"] == 0
    assert i["unclosed_included"] is True
    assert i["basis"] == "includes_unclosed_bar"
    assert i["close"] == pytest.approx(999.0)


def test_technicals_labels_basis_closed_when_no_unclosed_exists(monkeypatch):
    from exdata import api as api_mod
    rows = [{"ts": i * 3600000, "datetime": None, "open": 10.0, "high": 11.0,
             "low": 9.0, "close": 10.0, "base_volume": 1.0, "quote_volume": 10.0,
             "trades": None, "closed": True} for i in range(60)]
    monkeypatch.setattr(api_mod, "_resolve", lambda *a, **k: {
        "exchange": "okx", "market_type": "spot", "symbol": "X-USDT",
        "native_symbol": "X-USDT", "base": "X", "quote": "USDT"})
    monkeypatch.setattr(api_mod.ex, "klines", lambda i, tf, limit: list(rows))
    r = api_technicals(["X-USDT"], exchange="okx", market_type="spot",
                       include_unclosed=True)
    # 全为已收盘时，即使传了 include_unclosed 也不能标成含未收盘
    assert r["instruments"][0]["basis"] == "closed_bars_only"


def test_technicals_empty_symbols_is_bad_argument():
    with pytest.raises(errors.ExDataError) as ei:
        api_technicals([])
    assert ei.value.code == "bad_argument"


def test_technicals_limit_validated(stub_klines):
    with pytest.raises(errors.ExDataError) as ei:
        api_technicals(["XSOXL-USDT"], limit="abc")
    assert ei.value.code == "bad_argument"


def test_technicals_partial_failure_isolated(monkeypatch):
    """一个坏标的不能毁掉整次调用——和 ex_instrument_spec 的契约一致。"""
    from exdata import api as api_mod
    good_rows = [{"ts": i * 3600000, "datetime": None, "open": 10.0, "high": 11.0,
                  "low": 9.0, "close": 10.0, "base_volume": 1.0, "quote_volume": 10.0,
                  "trades": None, "closed": True} for i in range(60)]

    def resolve(raw, exchange, market_type):
        if raw.upper() == "BADCOIN":
            raise errors.not_found("找不到 BADCOIN")
        return {"exchange": "okx", "market_type": "spot", "symbol": "X-USDT",
                "native_symbol": "X-USDT", "base": "X", "quote": "USDT"}

    monkeypatch.setattr(api_mod, "_resolve", resolve)
    monkeypatch.setattr(api_mod.ex, "klines", lambda i, tf, limit: list(good_rows))
    r = api_technicals(["X-USDT", "BADCOIN"], exchange="okx", market_type="spot")
    assert r["ok"] is True and r["count"] == 1
    assert r["failed"][0]["symbol"] == "BADCOIN"
    assert r["failed"][0]["error"]["code"] == "not_found"


def test_technicals_all_failed_raises_first_error(monkeypatch):
    from exdata import api as api_mod
    monkeypatch.setattr(api_mod, "_resolve",
                        lambda *a, **k: (_ for _ in ()).throw(errors.not_found("没有这个标的")))
    with pytest.raises(errors.ExDataError) as ei:
        api_technicals(["NOPE"])
    assert ei.value.code == "not_found"


def test_technicals_no_closed_bars_reports_no_data(monkeypatch):
    from exdata import api as api_mod
    rows = [{"ts": 0, "datetime": None, "open": 1.0, "high": 2.0, "low": 0.5,
             "close": 1.0, "base_volume": 1.0, "quote_volume": 1.0,
             "trades": None, "closed": False}]
    monkeypatch.setattr(api_mod, "_resolve", lambda *a, **k: {
        "exchange": "okx", "market_type": "spot", "symbol": "X-USDT",
        "native_symbol": "X-USDT", "base": "X", "quote": "USDT"})
    monkeypatch.setattr(api_mod.ex, "klines", lambda i, tf, limit: list(rows))
    with pytest.raises(errors.ExDataError) as ei:
        api_technicals(["X-USDT"], exchange="okx", market_type="spot")
    assert ei.value.code == "no_data"


# api.technicals 用短名字导进来，避免与 pytest 的模块同名混淆
from exdata.api import technicals as api_technicals  # noqa: E402
