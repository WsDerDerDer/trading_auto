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

**本模块不解析网页正文**（脆且慢），只取 RSS/Atom/XML 的结构化字段：标题、来源、时间、链接。
标题足够判断「有没有这件事」，细节由 agent 按需打开链接。
"""
from collections import OrderedDict
from datetime import datetime, timezone
import html
import re
import threading
import time
import urllib.parse
import logging
import defusedxml.ElementTree as ET
from defusedxml import DefusedXmlException

logger = logging.getLogger(__name__)
_SECURITY_BLOCKED_XML_COUNT = 0

from . import errors
from . import transport

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5MB 响应体上限，防超大/恶意流 OOM

# 进程内线程安全 LRU 缓存：新闻源普遍有硬限流（ForexFactory 约每分钟数次就 429），
# 同一 URL 在 TTL 内直接复用，避免 agent 连续调用把自己打挂。
_CACHE = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_MAXSIZE = 64
_TTL = {
    "calendar": 600,   # 周历一天只变几次，10 分钟足够
    "feeds": 180,      # 固定源 3 分钟
    "search": 120,     # 搜索结果 2 分钟
}


def _cache_get(key):
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is None:
            return None
        ts, val, ttl = hit
        if now - ts > ttl:
            _CACHE.pop(key, None)
            return None
        _CACHE.move_to_end(key)
        return val


def _cache_put(key, val, ttl):
    now = time.monotonic()
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE[key] = (now, val, ttl)
            _CACHE.move_to_end(key)
            return
        if len(_CACHE) >= _CACHE_MAXSIZE:
            expired = [k for k, (ts, _, t) in _CACHE.items() if now - ts > t]
            for k in expired:
                _CACHE.pop(k, None)
        while len(_CACHE) >= _CACHE_MAXSIZE:
            _CACHE.popitem(last=False)
        _CACHE[key] = (now, val, ttl)


def clear_cache():
    with _CACHE_LOCK:
        _CACHE.clear()


def cache_stats():
    """返回本地 TTL 缓存状态与 XML 安全拦截统计。"""
    now = time.monotonic()
    with _CACHE_LOCK:
        active = sum(1 for _, (ts, _, ttl) in _CACHE.items() if (now - ts) <= ttl)
        total = len(_CACHE)
    return {
        "entries": total,
        "active_entries": active,
        "maxsize": _CACHE_MAXSIZE,
        "ttl_sec": dict(_TTL),
        "security_blocked_xml_count": _SECURITY_BLOCKED_XML_COUNT,
    }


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


def _get(url, timeout=15, max_bytes=MAX_RESPONSE_BYTES):
    """取回 RSS/XML 文本：接入 transport 统一限频、重试与 5MB 响应体上限。"""
    return transport.request_text(
        "news_rss",
        url,
        timeout=timeout,
        headers={"User-Agent": UA, "Accept": "application/xml, application/rss+xml, text/xml, */*"},
        max_bytes=max_bytes,
    )


def _get_cached(url, ttl, timeout=15):
    """带线程安全 TTL 缓存的取数。新闻源限流很硬，重复调用必须走缓存。"""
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


def _local_tag(tag):
    """剥离 XML 命名空间前缀，如 `{http://www.w3.org/2005/Atom}entry` -> `entry`。"""
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def parse_xml_strict(body):
    """使用 ``defusedxml.ElementTree`` 严格解析 XML，遇到 XXE/DTD/实体扩展攻击直接抛出 ``DefusedXmlException``。"""
    if not body or not isinstance(body, str):
        return None
    text = body.strip()
    if not text:
        return None
    return ET.fromstring(text)


def _parse_xml_root(body):
    """使用 ``defusedxml.ElementTree`` 安全解析 XML（防 XXE / 实体扩展攻击）；容忍少量未转义 `&` 字符。"""
    global _SECURITY_BLOCKED_XML_COUNT
    if not body or not isinstance(body, str):
        return None
    text = body.strip()
    if not text:
        return None
    try:
        return ET.fromstring(text)
    except DefusedXmlException as exc:
        _SECURITY_BLOCKED_XML_COUNT += 1
        logger.warning("exdata.news 拦截不安全 XML（防 XXE/实体扩展）: %s", exc)
        return None
    except ET.ParseError:
        # 容忍部分源未转义孤立的 `&`
        sanitized = re.sub(r"&(?!#?\w+;)", "&amp;", text)
        try:
            return ET.fromstring(sanitized)
        except DefusedXmlException as exc:
            _SECURITY_BLOCKED_XML_COUNT += 1
            logger.warning("exdata.news 拦截不安全 XML（sanitized 后防 XXE/实体扩展）: %s", exc)
            return None
        except ET.ParseError:
            return None


def _child_text(elem, *names):
    wanted = {n.lower() for n in names}
    for child in elem:
        if _local_tag(child.tag).lower() in wanted:
            return _clean("".join(child.itertext()))
    return ""


def _parse_rss(body):
    """使用 xml.etree.ElementTree 解析 RSS 2.0 (`<item>`) 与 Atom (`<entry>`)。

    字段都做存在性检查，缺少标题的条目跳过而不是整份失败。
    """
    root = _parse_xml_root(body)
    if root is None:
        return []
    out = []
    for elem in root.iter():
        ltag = _local_tag(elem.tag).lower()
        if ltag == "item":
            title = _child_text(elem, "title")
            if not title:
                continue
            link = _child_text(elem, "link")
            published = _child_text(elem, "pubDate", "published", "updated", "date")
            src = _child_text(elem, "source", "author")
            out.append({
                "title": title,
                "link": link,
                "published": published,
                "source": src,
            })
        elif ltag == "entry":
            title = _child_text(elem, "title")
            if not title:
                continue
            link = ""
            for child in elem:
                if _local_tag(child.tag).lower() == "link":
                    href = child.attrib.get("href")
                    rel = child.attrib.get("rel", "alternate")
                    if href and (not link or rel == "alternate"):
                        link = href.strip()
                    elif not link and child.text:
                        link = _clean(child.text)
            published = _child_text(elem, "published", "updated")
            src = ""
            for child in elem:
                ctag = _local_tag(child.tag).lower()
                if ctag == "source":
                    src = _child_text(child, "title") or _clean("".join(child.itertext()))
                    if src:
                        break
                elif ctag == "author" and not src:
                    src = _child_text(child, "name") or _clean("".join(child.itertext()))
            out.append({
                "title": title,
                "link": link,
                "published": published,
                "source": src,
            })
    return out


def _parse_ff_datetime_utc(date_str, time_str):
    """把 ForexFactory 的 date/time 解析为显式 UTC 的 (timestamp_ms, datetime_utc)。"""
    d = (date_str or "").strip()
    if not d:
        return None, None
    parsed_date = None
    for fmt in ("%m-%d-%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            parsed_date = datetime.strptime(d, fmt)
            break
        except ValueError:
            continue
    if parsed_date is None:
        return None, None

    t = (time_str or "").strip().lower()
    hour, minute = 0, 0
    if t and t not in ("all day", "tentative", "day 1", "day 2", "day 3"):
        m = re.match(r"^(\d{1,2}):(\d{2})\s*(am|pm)?$", t)
        if m:
            hour = int(m.group(1))
            minute = int(m.group(2))
            ampm = m.group(3)
            if ampm == "pm" and hour < 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                return None, None
        else:
            return None, None

    dt = datetime(
        parsed_date.year, parsed_date.month, parsed_date.day,
        hour, minute, 0, tzinfo=timezone.utc,
    )
    return int(dt.timestamp() * 1000), dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ff_calendar(body):
    """使用 xml.etree.ElementTree 解析 ForexFactory 周历，并附带显式 UTC 时间字段。"""
    root = _parse_xml_root(body)
    if root is None:
        return []
    out = []
    for elem in root.iter():
        if _local_tag(elem.tag).lower() != "event":
            continue
        title = _child_text(elem, "title")
        if not title:
            continue
        date_str = _child_text(elem, "date")
        time_str = _child_text(elem, "time")
        ts_ms, dt_utc = _parse_ff_datetime_utc(date_str, time_str)
        out.append({
            "date": date_str,
            "time": time_str,
            "timezone": "UTC",
            "timestamp_ms": ts_ms,
            "datetime_utc": dt_utc,
            "country": _child_text(elem, "country"),
            "impact": _child_text(elem, "impact"),
            "title": title,
            "actual": _child_text(elem, "actual"),
            "forecast": _child_text(elem, "forecast"),
            "previous": _child_text(elem, "previous"),
        })
    return out


_UNIT_MULTIPLIERS = {
    "K": 1_000.0,
    "M": 1_000_000.0,
    "B": 1_000_000_000.0,
    "T": 1_000_000_000_000.0,
}


def _parse_econ_number(x):
    """解析宏观指标数值，支持 `%`、千分位逗号、货币符号以及 `K/M/B/T` 后缀。"""
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    s = s.replace(",", "").replace("%", "").strip()
    s = re.sub(r"^([+-]?)\s*[\$€£¥]", r"\1", s).strip()
    if not s:
        return None
    mult = 1.0
    last = s[-1].upper()
    if last in _UNIT_MULTIPLIERS:
        mult = _UNIT_MULTIPLIERS[last]
        s = s[:-1].strip()
    try:
        return float(s) * mult
    except (TypeError, ValueError):
        return None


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
    """新闻搜索：走 Google News RSS，可用 preset 或自由 query。"""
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
    """本周宏观事件日历（ForexFactory 周历），带 K/M/B 数值解析与显式 UTC 时间戳。"""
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

    for r in rows:
        # 实际值 vs 预期：正数表示超预期。支持 % 与 K/M/B/T 后缀
        a, f = _parse_econ_number(r.get("actual")), _parse_econ_number(r.get("forecast"))
        r["surprise"] = None if a is None or f is None else round(a - f, 4)

    return {
        "ok": True,
        "count": len(rows),
        "timezone": "UTC",
        "events": rows,
        "_meta": {
            "source": "ForexFactory weekly calendar XML",
            "time_note": "已解析为显式 UTC（timezone='UTC', timestamp_ms, datetime_utc）；同时保留原始 date/time 字段。",
            "surprise": "actual - forecast，支持 % 与 K/M/B/T 数值后缀，仅两者都能转成数字时有值。",
            "no_fetch_of_past": "只覆盖本周；历史已公布事件请用 news_search 回溯。",
        },
    }
