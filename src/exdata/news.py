# -*- coding: utf-8 -*-
"""新闻 / 事件日历：给宏观读数提供「叙事佐证」与「前瞻日历」。

## 为什么必须有这一层

`macro.py` 只从横截面行情推断市场状态，它能告诉你「发生了什么」，
但说不出**为什么**，也看不到**还没发生的事**（议息、CPI、财报）。

实测教训（2026-11-20）：纯行情读数判定为 `liquidity_squeeze`（避险失效 = 挤兑），
新闻一搜才发现真实驱动是 **Fed 转鹰（Waller 提 0.5 个基点加息）+ AI 交易估值崩塌**。
两者机制完全不同：
- 流动性挤兑 → 被迫卖出换现金 → 现金最优
- 折现率冲击 → 无风险利率上行 → 黄金与成长股**同时**被折现，但银行股相对抗跌

同一个「黄金与股票同跌」的表象，结论和操作完全相反。所以行情与新闻必须**互相校验**。

## 数据源（实测可用性 2026-11-21）

| 源 | 状态 | 用途 |
|---|---|---|
| Google News RSS search | 可用，100 条/次，带 pubDate | 主搜索 |
| CoinTelegraph RSS | 可用 | 加密补充 |
| CNBC / WSJ / FT / Bloomberg / SeekingAlpha RSS | 可用 | 财经补充 |
| Yahoo Finance chart | 可用 | 现货报价交叉验证 |
| ForexFactory 周历 XML | 可用 | 事件日历（前瞻） |
| Binance 公告 API | 可用 | 交易所层面事件 |
| FRED CSV | 超时 | 不可用，利率请走新闻源 |
| Reuters 旧 RSS / Investing.com | 404 / 403 | 不可用，已弃用 |

**本模块不解析网页正文**（脆且慢），只取 RSS/JSON 的结构化字段：标题、来源、时间、链接。
标题足够判断「有没有这件事」，细节由 agent 按需打开链接。
"""
import html
import re
import time
import urllib.parse
import urllib.request

from . import errors

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

# 进程内缓存：新闻源普遍有硬限流（ForexFactory 约每分钟数次就 429），
# 同一 URL 在 TTL 内直接复用，避免 agent 连续调用把自己打挂。
_CACHE = {}
_TTL = {
    "calendar": 600,   # 周历一天只变几次，10 分钟足够
    "feeds": 180,      # 固定源 3 分钟
    "search": 120,     # 搜索结果 2 分钟
}


def _cache_get(key):
    hit = _CACHE.get(key)
    if hit is None:
        return None
    ts, val, ttl = hit
    if time.monotonic() - ts > ttl:
        _CACHE.pop(key, None)
        return None
    return val


def _cache_put(key, val, ttl):
    # 简单容量控制：超过 64 条就清最旧的
    if len(_CACHE) > 64:
        oldest = min(_CACHE.items(), key=lambda kv: kv[1][0])[0]
        _CACHE.pop(oldest, None)
    _CACHE[key] = (time.monotonic(), val, ttl)

# Google News 搜索：可当通用新闻搜索用
_GNEWS = ("https://news.google.com/rss/search?q={q}"
          "&hl={hl}&gl={gl}&ceid={gl}:{lang}")

# 固定主题源：query 为空时的补充
FEEDS = {
    "cointelegraph": "https://cointelegraph.com/rss",
    "cnbc_finance": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
    "wsj_markets": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
    "ft_home": "https://www.ft.com/rss/home",
    "seekingalpha": "https://seekingalpha.com/market_currents.xml",
    "bloomberg_markets": "https://feeds.bloomberg.com/markets/news.rss",
}

# 预设查询：写报告时直接拿来用
PRESETS = {
    "crypto": "bitcoin ethereum crypto market",
    "us_equities": "stock market Nasdaq S&P selloff rally",
    "fed": "Federal Reserve rate decision FOMC",
    "gold": "gold price dollar bullion",
    "oil": "oil price OPEC crude",
    "ai_trade": "AI trade Nvidia datacenter valuation",
    "semis": "semiconductor chips stocks",
    "geopolitics": "geopolitical risk sanctions war markets",
    "china": "China economy stimulus stocks",
}

_FF_CAL = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"


def _get(url, timeout=15):
    """取回 RSS/XML 文本。统一解码成 str——下游全部用 str 正则，
    返回 bytes 会在 re.findall 处报 "cannot use a string pattern on a bytes-like object"。"""
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    # RSS 常见编码：utf-8 / windows-1252 / gb18030。先试 utf-8，再退回声明编码。
    for enc in ("utf-8", "windows-1252", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def _get_cached(url, ttl, timeout=15):
    """带 TTL 缓存的取数。新闻源限流很硬，重复调用必须走缓存。"""
    key = ("GET", url)
    hit = _cache_get(key)
    if hit is not None:
        return hit
    body = _get(url, timeout=timeout)
    _cache_put(key, body, ttl)
    return body


def _clean(s):
    """RSS/CDATA 里常混 CDATA 包裹、HTML 实体与标签，只留纯文本。

    注意 CDATA 必须先剥：`<date><![CDATA[11-15-2026]]></date>` 若先跑去标签正则，
    会把 `<![CDATA[...]]>` 整段当成标签删掉，结果是空字符串（这是实测踩过的坑，
    ForexFactory 日历的每个字段都被 CDATA 包着）。
    """
    if not s:
        return ""
    s = re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", s, flags=re.S)  # 先剥 CDATA
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", "", s)                                # 再去标签
    return re.sub(r"\s+", " ", s).strip()


def _parse_rss(body):
    """极简 RSS/Atom 解析：只取 item 的 title / link / pubDate / source。

    不引入 feedparser 依赖（它要装包，且对本用途过度）。字段都做存在性检查，
    任何一条解析失败都跳过而不是抛错——新闻源结构随时会变，不能因此整份失败。
    """
    out = []
    for item in re.findall(r"<item>(.*?)</item>", body, re.S):
        def field(tag):
            m = re.search(r"<%s[^>]*>(.*?)</%s>" % (tag, tag), item, re.S)
            return _clean(m.group(1)) if m else ""
        title = field("title")
        if not title:
            continue
        src = field("source")
        link = field("link")
        out.append({
            "title": title,
            "link": link,
            "published": field("pubDate"),
            "source": src,
        })
    return out


def _parse_ff_calendar(body):
    """ForexFactory 周历：取本周宏观事件。时间字段是本地表时间（无时区）。"""
    out = []
    for ev in re.findall(r"<event>(.*?)</event>", body, re.S):
        def f(tag):
            m = re.search(r"<%s>(.*?)</%s>" % (tag, tag), ev, re.S)
            return _clean(m.group(1)) if m else ""
        title = f("title")
        if not title:
            continue
        out.append({
            "date": f("date"),
            "time": f("time"),
            "country": f("country"),
            "impact": f("impact"),
            "title": title,
            "actual": f("actual"),
            "forecast": f("forecast"),
            "previous": f("previous"),
        })
    return out


def _dedup(items, key="title"):
    """同一事件常被多家转载，去重能显著提升可读性。保留首次出现的来源。"""
    seen = set()
    out = []
    for it in items:
        k = (it.get(key) or "").strip().lower()
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def news_search(
    query=None,
    preset=None,
    locale="us",
    limit=40,
    include_feeds=True,
    dedup=True,
):
    """新闻搜索：走 Google News RSS，可用 preset 或自由 query。

    参数
    ----
    query : str | None
        自由查询词。支持 Google News 语法（如 `"rate hike"`、`fed OR fomc`）。
    preset : str | None
        预设主题，见 PRESETS。与 query 二选一（都给则合并）。
    locale : {"us", "cn", "hk", "jp", "uk"}
        地区/语言。us=英文美国，cn=简体中文，hk=繁体香港。
    include_feeds : bool
        是否并入固定主题源（CoinTelegraph/CNBC/WSJ/FT 等）。
        自由查询时应设 False，否则结果混杂。

    返回
    ----
    `{"ok": true, "queries": [...], "count": N, "items": [{title, link, published, source}]}`
    注意：**没有正文**。标题用于判断「有没有这件事」，细节自行打开 link。
    """
    loc = {
        "us": ("en-US", "US", "en"),
        "uk": ("en-GB", "GB", "en"),
        "cn": ("zh-CN", "CN", "zh"),
        "hk": ("zh-HK", "HK", "zh"),
        "jp": ("ja", "JP", "ja"),
    }.get((locale or "us").lower())
    if not loc:
        raise errors.bad_argument("locale 只支持 us / uk / cn / hk / jp",
                                  detail={"locale": locale})

    queries = []
    if query:
        queries.append(str(query))
    if preset:
        p = str(preset).strip().lower()
        if p not in PRESETS:
            raise errors.bad_argument("未知 preset: %s" % (p,),
                                      hint="可用: %s" % (" / ".join(PRESETS),))
        queries.append(PRESETS[p])
    if not queries and not include_feeds:
        raise errors.bad_argument("query / preset / include_feeds 至少要给一个")

    items = []
    used = []
    failures = {}

    for q in queries:
        url = _GNEWS.format(q=urllib.parse.quote(q), hl=loc[0], gl=loc[1], lang=loc[2])
        try:
            items.extend(_parse_rss(_get_cached(url, _TTL["search"])))
            used.append("google_news:%s" % (q,))
        except Exception as exc:  # noqa: BLE001 - 单源失败不应拖垮整体
            failures["google_news:%s" % (q,)] = "%s: %s" % (type(exc).__name__, str(exc)[:120])

    if include_feeds:
        for name, url in FEEDS.items():
            try:
                items.extend(_parse_rss(_get_cached(url, _TTL["feeds"])))
                used.append(name)
            except Exception as exc:  # noqa: BLE001
                failures[name] = "%s: %s" % (type(exc).__name__, str(exc)[:120])

    if not items:
        raise errors.upstream(
            "news_rss",
            "所有新闻源都没取到数据",
            hint="检查网络；或减少 query 数量重试。RSS 源偶发限流。",
            failures=failures or None)

    if dedup:
        items = _dedup(items)

    limit = max(1, min(int(limit or 40), 200))
    items = items[:limit]
    return {
        "ok": True,
        "queries": used,
        "locale": locale,
        "count": len(items),
        "items": items,
        "failed": failures or None,
        "_meta": {
            "no_body": "只返回标题/来源/时间/链接，不含正文。标题用于判断事件是否存在。",
            "published_format": "RSS 原文的 pubDate，多为 RFC822（GMT）。",
            "caution": "转载与标题党普遍。同一事件多源出现才可信；"
                       "标题里的数字与措辞不可直接引用为事实，需打开原文核对。",
        },
    }


def econ_calendar(country=None, impact=None, limit=60):
    """本周宏观事件日历（ForexFactory 周历）。

    这是**前瞻**信息：`ex_macro_regime` 告诉你现在处于什么状态，
    本工具告诉你接下来几天有哪些能改变状态的事件（议息、CPI、非农）。

    impact 过滤：High / Medium / Low / Holiday。
    country 过滤：USD / EUR / JPY / CNY / GBP 等。
    """
    try:
        rows = _parse_ff_calendar(_get_cached(_FF_CAL, _TTL["calendar"]))
    except Exception as exc:  # noqa: BLE001
        raise errors.upstream(
            "forexfactory",
            "事件日历取不到",
            hint="ForexFactory 周历偶发不可用；可改用 news_search(preset='fed') 拿事件线索。",
            detail={"reason": "%s: %s" % (type(exc).__name__, str(exc)[:160])})

    if country:
        c = str(country).strip().upper()
        rows = [r for r in rows if (r.get("country") or "").upper() == c]
    if impact:
        i = str(impact).strip().lower()
        rows = [r for r in rows if (r.get("impact") or "").lower() == i]

    limit = max(1, min(int(limit or 60), 300))
    rows = rows[:limit]

    def _num(x):
        try:
            return float(str(x).replace("%", "").replace(",", "").strip())
        except (TypeError, ValueError):
            return None

    for r in rows:
        # 实际值 vs 预期：正数表示超预期。文本型（如 "0.25%"）先尝试转数
        a, f = _num(r.get("actual")), _num(r.get("forecast"))
        r["surprise"] = None if a is None or f is None else round(a - f, 4)

    return {
        "ok": True,
        "count": len(rows),
        "events": rows,
        "_meta": {
            "source": "ForexFactory weekly calendar XML",
            "time_note": "date/time 为日历原始字段，无时区标注，按源站本地时间理解。",
            "surprise": "actual - forecast，仅两者都能转成数字时有值。",
            "no_fetch_of_past": "只覆盖本周；历史已公布事件请用 news_search 回溯。",
        },
    }
