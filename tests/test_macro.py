# -*- coding: utf-8 -*-
"""宏观引擎的离线测试：只测判定逻辑与纯函数，不触网。

宏观判定的价值全在「区分系统性抛售与板块轮动」。这里用两组构造出来的横截面
（一组全跌且离散度低，一组有涨有跌离散度高）验证 regime 确实分得开，
以及「避险失效」「多头扛单」这些判据不会因为缺少某个篮子就崩掉。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from exdata import errors  # noqa: E402
from exdata import macro  # noqa: E402


def _breadth(changes, sample=None):
    """按 macro.macro_regime 的产物形状造一个 breadth 字典。"""
    stdev = macro._stdev(changes)
    med = macro._median(changes)
    return {
        "sample": sample if sample is not None else len(changes),
        "down_ratio": sum(1 for c in changes if c < 0) / len(changes),
        "median_change_pct": med,
        "stdev_change_pct": stdev,
    }


def _disp(b):
    if b["stdev_change_pct"] is None or b["median_change_pct"] in (None, 0):
        return None
    return b["stdev_change_pct"] / abs(b["median_change_pct"])


# ---------------------------------------------------------------- 纯函数
def test_median_and_stdev():
    assert macro._median([1, 2, 3]) == 2
    assert macro._median([1, 2, 3, 4]) == 2.5
    assert macro._median([]) is None
    assert macro._stdev([5]) is None
    assert macro._stdev([2, 4]) == pytest.approx(1.41421356, rel=1e-6)


def test_corr_sign():
    """同向序列相关系数为 +1，反向为 -1，常量序列返回 None。"""
    up = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert macro._corr(up, up) == pytest.approx(1.0)
    assert macro._corr(up, [-x for x in up]) == pytest.approx(-1.0)
    assert macro._corr([1, 1, 1], up) is None
    assert macro._corr([1.0], [1.0]) is None  # 样本不足


def test_window_return_respects_closed():
    """未收盘 bar 默认不参与；include_unclosed=True 时才计入。"""
    rows = [
        {"close": 100.0, "closed": True},
        {"close": 110.0, "closed": True},
        {"close": 121.0, "closed": False},  # 还在变
    ]
    assert macro._window_return(rows, 1) == pytest.approx(10.0)
    # 把未收盘 bar 算进来：110 -> 121
    assert macro._window_return(rows, 1, include_unclosed=True) == pytest.approx(10.0)
    assert macro._window_return(rows, 2) is None  # 只有 2 根已收盘，不够 3 根
    assert macro._window_return(rows, 2, include_unclosed=True) == pytest.approx(21.0)


def test_drawdown_from_high():
    rows = [
        {"high": 100.0, "close": 100.0, "closed": True},
        {"high": 120.0, "close": 120.0, "closed": True},
        {"high": 120.0, "close": 90.0, "closed": True},
    ]
    dd, high = macro._drawdown_from_high(rows, 10)
    assert high == 120.0
    assert dd == pytest.approx(-25.0)


# ---------------------------------------------------------------- regime 判定
def test_systemic_selloff_is_labelled():
    """全部下跌且离散度低 -> risk_off_systemic。"""
    changes = [-3.10, -3.20, -2.90, -3.05, -2.95, -3.15]
    b = _breadth(changes)
    regime, reasons = macro._classify(
        b, _disp(b), haven_works=None, liquidity_stress=None,
        crowding={}, basket_stats={})
    assert regime == "risk_off_systemic"
    assert any("系统性" in r for r in reasons)


def test_haven_failure_with_credit_stress_is_squeeze():
    """避险失效 + 金融股跌更狠（信用端先坏）→ liquidity_squeeze。"""
    changes = [-3.0, -3.1, -2.9, -3.2, -2.8, -3.05]
    b = _breadth(changes)
    # liquidity_stress > 0 = 金融跌幅超过科技核心
    regime, reasons = macro._classify(
        b, _disp(b), haven_works=False, liquidity_stress=1.5,
        crowding={}, basket_stats={})
    assert regime == "liquidity_squeeze"
    assert any("挤兑" in r for r in reasons)


def test_haven_failure_without_credit_stress_is_rate_shock():
    """避险失效但金融股相对抗跌 → rate_shock，不是挤兑。

    这是 2026-11-20 的真实教训：仅凭「黄金与股票同跌」就判挤兑是错的。
    当天 GS/JPM -2.57% 优于科技核心 -3.59%，正是加息冲击的指纹。
    两者操作相反：挤兑要清仓避险资产，利率冲击不必。
    """
    changes = [-3.0, -3.1, -2.9, -3.2, -2.8, -3.05]
    b = _breadth(changes)
    # liquidity_stress < 0 = 金融股抗跌（跌得比科技少）
    regime, reasons = macro._classify(
        b, _disp(b), haven_works=False, liquidity_stress=-1.02,
        crowding={}, basket_stats={})
    assert regime == "rate_shock"
    assert not any("升级为 liquidity_squeeze" in r for r in reasons)
    assert any("折现率冲击" in r for r in reasons)


def test_haven_failure_without_financials_data_is_conservative():
    """没有金融股数据时不能凭空判定挤兑，应保持 risk_off 基础标签。"""
    changes = [-3.0, -3.1, -2.9, -3.2, -2.8, -3.05]
    b = _breadth(changes)
    regime, _ = macro._classify(
        b, _disp(b), haven_works=False, liquidity_stress=None,
        crowding={}, basket_stats={})
    assert regime == "risk_off_systemic"


def test_rotation_is_not_systemic():
    """有涨有跌、离散度高 -> 不判系统性。"""
    changes = [-12.0, -9.0, 2.0, 3.0, -1.0, 1.5]
    b = _breadth(changes)
    assert b["down_ratio"] == pytest.approx(0.5)
    regime, _ = macro._classify(
        b, _disp(b), haven_works=None, liquidity_stress=None,
        crowding={}, basket_stats={})
    assert regime in ("mixed", "risk_off_mild")


def test_risk_on_when_mostly_up():
    changes = [2.0, 1.5, 3.0, 2.2, 1.0, 2.6]
    b = _breadth(changes)
    regime, _ = macro._classify(
        b, _disp(b), haven_works=None, liquidity_stress=None,
        crowding={}, basket_stats={})
    assert regime == "risk_on"


def test_crowding_flags_unexited_longs():
    """下跌中还付高额正资金费 = 多头扛单未出清，必须被点出来。"""
    crowding = {
        "positive_ratio": 0.8,
        "still_paying_longs": [
            {"symbol": "SOXL/USDT:USDT", "annualized_pct": 38.0, "change_pct": -29.0},
            {"symbol": "QQQ/USDT:USDT", "annualized_pct": 15.0, "change_pct": -4.8},
        ],
        "capitulated_longs": [],
    }
    changes = [-5.0, -4.5, -5.5, -4.8, -5.2]
    b = _breadth(changes)
    _, reasons = macro._classify(
        b, _disp(b), haven_works=None, liquidity_stress=None,
        crowding=crowding, basket_stats={})
    joined = " ".join(reasons)
    assert "扛单未出清" in joined
    assert "SOXL" in joined


def test_classify_survives_empty_crowding():
    """crowding 为空字典时不得抛异常（个别标的取不到资金费是常态）。"""
    b = _breadth([-1.0, -2.0, -3.0])
    regime, _ = macro._classify(b, _disp(b), haven_works=None, liquidity_stress=None,
                                crowding={}, basket_stats={})
    assert isinstance(regime, str)


def test_unknown_basket_rejected():
    """未知篮子名必须报 bad_argument，而不是静默返回空结果。"""
    with pytest.raises(errors.ExDataError) as ei:
        macro.macro_regime(baskets=["not_a_basket"])
    assert ei.value.to_dict()["error"]["code"] == "bad_argument"


def test_baskets_have_no_duplicate_symbols():
    """同一标的不应出现在两个篮子里，否则横截面广度会被同一资产重复加权。"""
    seen = {}
    for key, members in macro.BASKETS.items():
        for s in members:
            assert s not in seen, "%s 同时出现在 %s 与 %s" % (s, seen.get(s), key)
            seen[s] = key


# ---------------------------------------------------------------- 叙事校验
def _macro_stub(haven_pct, core_pct, fin_pct, equity_funding):
    """造一个最小 macro_result，只带 verify_narrative 需要的字段。"""
    return {
        "ok": True,
        "flight_to_quality": {"haven_median_pct": haven_pct,
                              "risk_median_pct": core_pct,
                              "haven_effective": haven_pct >= core_pct},
        "liquidity_stress": {"funding_sector_median_pct": fin_pct,
                             "equity_core_median_pct": core_pct},
        "leverage_crowding": {"positive_ratio": 0.5},
        "instruments": [
            {"basket": "equity_core", "funding_rate_pct": equity_funding[0]},
            {"basket": "equity_core", "funding_rate_pct": equity_funding[1]},
            {"basket": "haven", "funding_rate_pct": equity_funding[2]},
            {"basket": "funding_stress", "funding_rate_pct": equity_funding[3]},
        ],
    }


def test_verify_rejects_empty_headlines():
    with pytest.raises(errors.ExDataError) as ei:
        macro.verify_narrative([])
    assert ei.value.to_dict()["error"]["code"] == "bad_argument"


def test_verify_detects_rate_shock_not_squeeze():
    """2026-11-20 真实场景：黄金跌 + 金融抗跌 + 股票端资金费仍正 → 折现率冲击。

    这是本工具存在的核心理由。若只有行情（regime=liquidity_squeeze），
    会得出「清仓避险资产」的结论；叙事校验给出相反且正确的判断。
    """
    headlines = [
        "Fed's Waller says central bank may need to 'shock people' with half-point rate hike",
        "Fed Minutes Show Almost All Officials Expect More Rate Hikes",
        "Gold's slide deepens as rate hike bets hurt bullion",
    ]
    m = _macro_stub(haven_pct=-4.35, core_pct=-3.59, fin_pct=-2.57,
                    equity_funding=(0.012, 0.005, 0.01, 0.0))
    v = macro.verify_narrative(headlines, m)
    assert v["best"]["mechanism"] == "discount_rate_shock"
    assert v["verdict"] == "narrative_consistent_with_price"
    # 金融抗跌 + 股票端资金费未转负，两条都符合加息冲击
    obs = v["observables"]
    assert obs["haven_down"] is True
    assert obs["financials_lead_down"] is False
    assert obs["equity_funding_negative"] is False


def test_verify_detects_squeeze_when_financials_lead_down():
    """金融股跌更狠 + 股票端资金费转负 → 挤兑叙事被行情证实。"""
    headlines = ["Mass liquidations as margin calls force selling",
                 "Bank run fears spread, credit stress widens"]
    m = _macro_stub(haven_pct=-5.0, core_pct=-3.0, fin_pct=-6.5,
                    equity_funding=(-0.01, -0.02, -0.03, -0.04))
    v = macro.verify_narrative(headlines, m)
    assert v["best"]["mechanism"] == "liquidity_squeeze"
    assert v["verdict"] == "narrative_consistent_with_price"
    assert v["observables"]["financials_lead_down"] is True
    assert v["observables"]["equity_funding_negative"] is True


def test_verify_flags_conflict_when_narrative_unsupported():
    """叙事说 AI 板块重定价，但黄金也大跌 → 该叙事与行情冲突。

    AI 重定价不该让黄金跟跌，所以 haven_down 判据会冲突。
    """
    headlines = ["AI trade unwind: Nvidia and datacenter stocks slump",
                 "Anthropic IPO fails to quell AI nerves"]
    m = _macro_stub(haven_pct=-4.35, core_pct=-3.59, fin_pct=-3.6,
                    equity_funding=(0.01, 0.01, 0.01, 0.01))
    v = macro.verify_narrative(headlines, m)
    assert v["verdict"] == "narrative_conflicts_with_price"
    assert any(c["condition"] == "haven_down" for c in v["conflicts"])


def test_verify_crypto_funding_does_not_pollute_equity_signal():
    """加密资金费转负不得让股票端被判为「已出清」。

    加密每轮下跌都最先投降，混进聚合会把「股票端还在扛单」读成「已出清」。
    """
    headlines = ["Bitcoin liquidations top $800 million"]
    m = {
        "ok": True,
        "flight_to_quality": {"haven_median_pct": -4.0, "risk_median_pct": -3.0},
        "liquidity_stress": {"funding_sector_median_pct": -2.0, "equity_core_median_pct": -3.0},
        "instruments": [
            # 加密全负（已投降）
            {"basket": "risk_high_beta", "funding_rate_pct": -0.0002},
            {"basket": "risk_high_beta", "funding_rate_pct": -0.0002},
            # 股票端全正（还在扛）
            {"basket": "equity_core", "funding_rate_pct": 0.0001},
            {"basket": "equity_core", "funding_rate_pct": 0.0002},
            {"basket": "haven", "funding_rate_pct": 0.0001},
        ],
    }
    v = macro.verify_narrative(headlines, m)
    assert v["observables"]["equity_funding_negative"] is False


def test_verify_without_macro_result_is_unverified():
    """命中机制但不给行情 → unverified，不能凭空判定自洽。"""
    v = macro.verify_narrative(["Fed hawkish rate hike bets rise"], None)
    assert v["verdict"] == "unverified"
    assert v["matched"], "应命中折现率冲击机制"
    assert v.get("best") is None


def test_verify_unknown_mechanism_not_forced():
    """标题不命中任何已知机制时，不得强行套框架。"""
    v = macro.verify_narrative(["Local bakery wins regional award"], None)
    assert v["verdict"] == "no_known_mechanism"
    assert v["matched"] == []


def test_keyword_match_uses_word_boundary():
    """`war` 不得命中 `award`/`software`/`warehouse`。

    朴素子串匹配在真实新闻里的假阳性率极高：
    war→award, ai→said/wait/chain, hike→hiker。
    """
    assert macro._keyword_hit("local bakery wins regional award", "war") is False
    assert macro._keyword_hit("software company earnings", "war") is False
    assert macro._keyword_hit("warehouse demand rises", "war") is False
    assert macro._keyword_hit("war risk escalates in region", "war") is True
    assert macro._keyword_hit("US declares war", "war") is True


def test_keyword_match_chinese_uses_substring():
    """中文关键词用子串匹配（无空格分词）。"""
    assert macro._keyword_hit("美联储宣布加息", "加息") is True
    assert macro._keyword_hit("地缘冲突升级", "冲突") is True


# ---------------------------------------------------------------- 新闻解析
def test_clean_strips_cdata_before_tags():
    """CDATA 必须先剥再删标签。

    ForexFactory 的每个字段都是 `<date><![CDATA[11-15-2026]]></date>`。
    若先跑去标签正则，`<![CDATA[...]]>` 会被整段当标签删掉，结果是空字符串——
    这是实测踩过的坑，会让日历的 date/time/impact 全部变成空串。
    """
    from exdata import news

    assert news._clean("<![CDATA[11-15-2026]]>") == "11-15-2026"
    assert news._clean("<![CDATA[High]]>") == "High"
    assert news._clean("<![CDATA[9:30pm]]>") == "9:30pm"
    # 普通标签仍要去掉，HTML 实体仍要反转义
    assert news._clean("<b>Gold</b>&amp;Silver") == "Gold&Silver"
    assert news._clean("") == ""


def test_parse_calendar_keeps_fields():
    """用真实结构（含 CDATA）的样本验证日历解析。"""
    from exdata import news

    sample = """
    <weeklyevents><event>
        <title>Non-Farm Employment Change</title>
        <country>USD</country>
        <date><![CDATA[11-20-2026]]></date>
        <time><![CDATA[8:30am]]></time>
        <impact><![CDATA[High]]></impact>
        <forecast><![CDATA[150K]]></forecast>
        <previous><![CDATA[119K]]></previous>
    </event><event>
        <title>CPI m/m</title>
        <country>USD</country>
        <date><![CDATA[11-21-2026]]></date>
        <time><![CDATA[8:30am]]></time>
        <impact><![CDATA[High]]></impact>
        <actual><![CDATA[0.4%]]></actual>
        <forecast><![CDATA[0.3%]]></forecast>
        <previous><![CDATA[0.2%]]></previous>
    </event></weeklyevents>
    """
    rows = news._parse_ff_calendar(sample)
    assert len(rows) == 2
    assert rows[0]["date"] == "11-20-2026"
    assert rows[0]["time"] == "8:30am"
    assert rows[0]["impact"] == "High"
    assert rows[0]["country"] == "USD"
    assert rows[0]["title"] == "Non-Farm Employment Change"
    assert rows[1]["actual"] == "0.4%"


def test_rss_parse_tolerates_malformed():
    """RSS 结构随时会变，坏条目要跳过而不是整份失败。"""
    from exdata import news

    sample = """<rss><channel>
    <item><title>Good headline</title><link>http://x/1</link>
      <pubDate>Fri, 20 Nov 2026 12:00:00 GMT</pubDate><source>Reuters</source></item>
    <item><link>http://x/2</link></item>
    <item><title></title></item>
    <item><title>Second &amp; last</title></item>
    </channel></rss>"""
    rows = news._parse_rss(sample)
    assert len(rows) == 2
    assert rows[0]["title"] == "Good headline"
    assert rows[0]["source"] == "Reuters"
    assert rows[1]["title"] == "Second & last"


def test_news_search_rejects_bad_args_without_network():
    """参数校验必须在触网前完成（这些用例不会真的发请求）。"""
    from exdata import news

    with pytest.raises(errors.ExDataError) as ei:
        news.news_search(query=None, preset=None, include_feeds=False)
    assert ei.value.to_dict()["error"]["code"] == "bad_argument"

    with pytest.raises(errors.ExDataError) as ei:
        news.news_search(preset="no_such_preset", include_feeds=False)
    assert ei.value.to_dict()["error"]["code"] == "bad_argument"

    with pytest.raises(errors.ExDataError) as ei:
        news.news_search(query="x", locale="mars", include_feeds=False)
    assert ei.value.to_dict()["error"]["code"] == "bad_argument"


# ---------------------------------------------------------------- 见顶阶梯（起点定位）
def _bars(specs):
    """specs: [(date, high, close)] -> 已收盘 K 线列表。"""
    return [{"datetime": d + "T00:00:00Z", "open": h, "high": h, "low": c,
             "close": c, "closed": True} for d, h, c in specs]


def test_peak_ladder_finds_peak_and_drawdown():
    from exdata import macro

    rows = _bars([("2026-01-01", 100, 98), ("2026-01-02", 120, 110),
                  ("2026-01-03", 90, 80), ("2026-01-04", 85, 84),
                  ("2026-01-05", 88, 87), ("2026-01-06", 86, 60)])
    pl = macro._peak_ladder(rows, 120)
    assert pl["peak_date"] == "2026-01-02"
    assert pl["peak_price"] == 120
    assert pl["drawdown_pct"] == pytest.approx(-50.0, abs=0.01)
    assert pl["truncated"] is False


def test_peak_ladder_flags_truncation_at_window_start():
    """峰值贴着窗口起点时必须标记 truncated。

    实测：SOXL 用 150 根算出峰值 6/30，扩到 400 根才是真实的 6/22。
    不标记就会把「窗口起点」误当成「真实见顶日」。
    """
    from exdata import macro

    # 窗口外还有数据、峰值恰好落在窗口起点 → 无法排除窗口外有更高的峰
    prefix = _bars([("2025-12-30", 130, 125), ("2025-12-31", 125, 122)])
    rows = prefix + _bars([("2026-01-01", 120, 100), ("2026-01-02", 110, 99),
                           ("2026-01-03", 105, 98), ("2026-01-04", 100, 97),
                           ("2026-01-05", 99, 96), ("2026-01-06", 98, 50)])
    pl = macro._peak_ladder(rows, 6)
    assert pl["truncated"] is True, "峰值在窗口起点却没标记截断"


def test_peak_ladder_uses_closed_bars_only():
    """未收盘 bar 的盘中新高不能进峰值计算。"""
    from exdata import macro

    rows = _bars([("2026-01-01", 100, 98), ("2026-01-02", 110, 105),
                  ("2026-01-03", 108, 107), ("2026-01-04", 106, 106),
                  ("2026-01-05", 104, 104)])
    rows.append({"datetime": "2026-01-06T00:00:00Z", "open": 104, "high": 999,
                 "low": 50, "close": 60, "closed": False})
    pl = macro._peak_ladder(rows, 120)
    assert pl["peak_price"] == 110, "未收盘 bar 的高点污染了峰值"


def test_onset_reading_uses_median_not_outlier():
    """篮子形态用中位峰值日，不能被单个离群值带偏。

    实测：GOOGL 在 2026-08-05 单独见顶，但 QQQ/NVDA 到 10-06 才见顶。
    取「最早那个成员」会错误得出「科技核心先于高贝塔见顶」。
    """
    from exdata import macro

    ladder = [
        # 科技核心：一个离群早峰 + 两个主流晚峰，中位应是 10-06
        {"symbol": "GOOGL", "basket": "equity_core", "peak_date": "2026-08-05", "drawdown_pct": -29.5},
        {"symbol": "QQQ", "basket": "equity_core", "peak_date": "2026-10-06", "drawdown_pct": -19.0},
        {"symbol": "NVDA", "basket": "equity_core", "peak_date": "2026-10-06", "drawdown_pct": -46.7},
        # 高贝塔：中位 09-21
        {"symbol": "BTC", "basket": "risk_high_beta", "peak_date": "2026-09-21", "drawdown_pct": -32.6},
        {"symbol": "ETH", "basket": "risk_high_beta", "peak_date": "2026-09-21", "drawdown_pct": -42.2},
        {"symbol": "MSTR", "basket": "risk_high_beta", "peak_date": "2026-09-23", "drawdown_pct": -54.2},
    ]
    text = macro._onset_reading(ladder, [])
    assert "高贝塔先见顶" in text, text
    assert "核心先出问题" not in text, "离群值把中位算错了: %s" % text


def test_onset_reading_detects_same_day_peak():
    from exdata import macro

    ladder = [
        {"symbol": "QQQ", "basket": "equity_core", "peak_date": "2026-10-06", "drawdown_pct": -19.0},
        {"symbol": "NVDA", "basket": "equity_core", "peak_date": "2026-10-06", "drawdown_pct": -46.7},
        {"symbol": "BTC", "basket": "risk_high_beta", "peak_date": "2026-10-06", "drawdown_pct": -32.6},
        {"symbol": "SOL", "basket": "risk_high_beta", "peak_date": "2026-10-06", "drawdown_pct": -44.9},
    ]
    text = macro._onset_reading(ladder, [])
    assert "同日见顶" in text and "单一事件冲击" in text, text


def test_onset_reading_surfaces_truncated_warning():
    from exdata import macro

    ladder = [{"symbol": "SOXL", "basket": "risk_high_beta",
               "peak_date": "2026-06-22", "drawdown_pct": -89.0}]
    text = macro._onset_reading(ladder, ["SOXL"])
    assert "SOXL" in text and "真实峰值可能更早" in text, text
