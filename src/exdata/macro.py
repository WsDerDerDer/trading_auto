# -*- coding: utf-8 -*-
"""宏观 / 时政分析引擎：把行情数据折成「宏观状态读数」。

## 为什么是量化而不是新闻

宏观分析最容易出错的地方，是把「我读到的新闻」当成「市场已定价的事实」。
本模块**不抓新闻、不编叙事**，只做三件事：

1. **横截面**：用一篮子风险/避险/周期标的的同步涨跌，判断这是一次板块轮动、还是
   整个市场的流动性事件。判据是「跌幅的离散度」与「相关性符号」。
2. **纵深**：用不同资产对同一冲击的响应幅度排序，推出传导链的起点。
   例：金融股跌幅 > 防御性科技 = 融资端紧张，而非盈利预期下修。
3. **杠杆拥挤度**：资金费 + 持仓量 + 多空比，判断「谁还在扛单」。
   扛单的一方就是下一段行情的燃料。

新闻驱动的部分留给调用方的 agent：它读到的宏观事件应当**与本模块读出的状态对齐**，
若不一致，说明市场还没定价，或叙事是错的。本模块给出的数字就是那个校准锚。

## 关键判据（都在代码里可查）

- `breadth`：下跌标的占比。>0.8 且中位跌幅 >3% = 系统性抛售，不是轮动。
- `dispersion`：跌幅标准差。系统性事件时离散度**低**（全都跌）；轮动时**高**。
- `flight_to_quality`：避险资产跌幅 - 风险资产跌幅。为负说明避险失效。
- `liquidity_stress`：黄金、长债类、金融股同跌 → 保证金追缴特征（卖一切换现金）。
- `leverage_crowding`：资金费为正且下跌 = 多头扛单，下跌未完成。
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import re

from . import errors
from . import exchanges as ex
from . import symbols as sym


# ---------------------------------------------------------------- 篮子定义
# 分组的依据是「对流动性的敏感度」而非行业分类。同一个标的不重复出现。
BASKETS = {
    # 高贝塔风险资产：流动性收缩时最先被卖
    "risk_high_beta": [
        "BTCUSDT", "ETHUSDT", "SOLUSDT",
        "SOXLUSDT", "TQQQUSDT", "MSTRUSDT", "COINUSDT",
    ],
    # 大盘核心：机构底仓，跌得慢但代表真实配置意愿
    "equity_core": [
        "QQQUSDT", "NVDAUSDT", "MSFTUSDT", "AAPLUSDT", "GOOGLUSDT", "METAUSDT",
    ],
    # 融资端：金融股。跌得比科技还狠 = 信用/流动性问题，不是盈利问题
    "funding_stress": ["GSUSDT", "JPMUSDT"],
    # 传统避险：这次与风险资产同跌 = 流动性挤兑
    "haven": ["XAUUSDT", "GDXUSDT"],
    # 实物 / 周期：需求侧定价
    "commodity": ["CLUSDT", "COPPERUSDT", "NATGASUSDT"],
    # 非美股票：判断是全球性还是美国局部
    "intl_equity": ["EWJUSDT", "EWYUSDT", "EWZUSDT", "IWMUSDT"],
}

# 各交易所实际在架的篮子标的映射（避免在 OKX 上盲查仅币安在架的美股 TradFi 永续）
OKX_BASKETS = {
    "risk_high_beta": ["BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP"],
    "equity_core": [],
    "funding_stress": [],
    "haven": ["XAU-USDT-SWAP"],
    "commodity": [],
    "intl_equity": [],
}

OKX_SPOT_BASKETS = {
    "risk_high_beta": ["BTC-USDT", "ETH-USDT", "SOL-USDT"],
    "equity_core": [],
    "funding_stress": [],
    "haven": [],
    "commodity": [],
    "intl_equity": [],
}


def baskets_for_exchange(exchange="binance", market_type="futures", keys=None):
    """按交易所与市场类型过滤篮子标的，避免对未上线的跨所标的发起无效请求。"""
    exch = (exchange or "binance").strip().lower()
    mtype = (market_type or "futures").strip().lower()
    sel_keys = list(BASKETS.keys()) if keys is None else list(keys)
    if exch == "okx":
        mapping = OKX_SPOT_BASKETS if mtype == "spot" else OKX_BASKETS
        filtered = {k: list(mapping.get(k, [])) for k in sel_keys}
        if any(filtered.values()):
            return filtered
    return {k: list(BASKETS[k]) for k in sel_keys}


# 判定「风险资产」与「避险资产」的成员，用于算 flight_to_quality
_RISK_KEYS = ("risk_high_beta", "equity_core")
_HAVEN_KEYS = ("haven",)

# 见顶阶梯的观察窗口（日线根数）。≈6 个月，对应一轮完整下跌。
# 不要调大：窗口过宽会把上一个周期的顶部混进当前阶梯（实测 400 根会串到
# 2025-10 的加密顶部），算出「起点横跨 20 个日期」的假结论。
ONSET_WINDOW_BARS = 120

# 回撤小于该值的标的视为「没参与这轮下跌」，不进入见顶阶梯。
# 否则横盘标的的峰值日期只是噪声，会被误读成「最后一个见顶」。
ONSET_MIN_DRAWDOWN_PCT = 5.0


def _pct(a, b):
    """b 相对 a 的百分比变化。"""
    if a in (None, 0) or b is None:
        return None
    return (b / a - 1.0) * 100.0


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def _stdev(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    mu = sum(xs) / len(xs)
    return (sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def _last_closed(rows):
    """取最后一根**已收盘**的 K 线。未收盘的 bar 还在变，不能当信号。"""
    for r in reversed(rows):
        if r.get("closed"):
            return r
    return rows[-1] if rows else None


def _window_return(rows, bars, include_unclosed=False):
    """最近 `bars` 根 K 线的收益率。

    include_unclosed=False 时只用已收盘 K 线——这是默认口径，
    因为未收盘 bar 还在变，拿它当收盘信号会误判。
    include_unclosed=True 时把当前未收盘 bar 也算进去，用于「现在发生了什么」。
    """
    if include_unclosed:
        if len(rows) <= bars:
            return None
        base = rows[-(bars + 1)]
        last = rows[-1]
        return _pct(base["close"], last["close"])
    closed = [r for r in rows if r.get("closed")]
    if len(closed) <= bars:
        return None
    return _pct(closed[-(bars + 1)]["close"], closed[-1]["close"])


def _drawdown_from_high(rows, bars):
    """距最近 `bars` 根内最高价的回撤。"""
    closed = [r for r in rows if r.get("closed")]
    if not closed:
        return None, None
    window = closed[-bars:] if len(closed) > bars else closed
    high = max(r["high"] for r in window)
    last = closed[-1]["close"]
    return _pct(high, last), high


def _peak_ladder(rows, window_bars=120):
    """见顶阶梯：在最近 `window_bars` 根内找峰值，回答「谁先被折现」。

    宏观分析的常见缺口是只报「跌了多少」，不报「什么时候开始跌」。但起点往往
    不是同一个：高久期资产先见顶，核心资产后见顶。把峰值日期排成阶梯，就能看出
    这是「长端利率先打久期」还是「一起崩」。

    `window_bars` 必须独立于取数的 `limit`，且不能太大。实测把窗口放到 400 根会
    把 2025-10 的加密顶部和 2026-10 的股票顶部混进同一个阶梯，算出「横跨 20 个
    日期」的假结论。默认 120 根（≈6 个月）对应一轮完整下跌。

    两个必须防的坑：
    1. **窗口截断**：峰值贴着窗口起点时，真实峰值可能在窗口之外，`peak_date`
       不可信，必须标记 `truncated=True`。实测 SOXL 用 150 根算出峰值 6/30，
       扩到 400 根才是真实的 6/22。
    2. **未收盘 bar**：只用 closed bar，否则盘中新高会污染峰值日期。
    """
    closed = [r for r in rows if r.get("closed")]
    if len(closed) < 5:
        return None
    window = closed[-window_bars:] if len(closed) > window_bars else closed
    peak = max(window, key=lambda r: r["high"])
    peak_idx = window.index(peak)
    last = closed[-1]["close"]
    return {
        "peak_date": peak["datetime"][:10],
        "peak_price": peak["high"],
        "last_price": last,
        "drawdown_pct": round(_pct(peak["high"], last), 4),
        "bars_since_peak": len(window) - 1 - peak_idx,
        # 峰值在窗口最早两根、且窗口外还有数据 → 无法排除窗口外有更高的峰。
        # 只有「确实被窗口切掉」才算截断；数据本身就这么短时峰值是可信的。
        "truncated": peak_idx <= 1 and len(closed) > len(window),
    }


def _corr(xs, ys):
    """皮尔逊相关系数。样本不足或方差为 0 时返回 None。"""
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    n = len(pairs)
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    num = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    dx = sum((p[0] - mx) ** 2 for p in pairs) ** 0.5
    dy = sum((p[1] - my) ** 2 for p in pairs) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def _daily_returns(rows, bars=30):
    """近 `bars` 根已收盘 K 线的日收益率序列。"""
    closed = [r for r in rows if r.get("closed")]
    if len(closed) < 2:
        return []
    tail = closed[-(bars + 1):]
    return [_pct(tail[i - 1]["close"], tail[i]["close"]) for i in range(1, len(tail))]


def _returns_by_key(rows, by_date=True):
    """把已收盘 K 线折成 {日期或时间戳: 收益率}，用于跨资产按时间轴内连接对齐。"""
    closed = [r for r in rows if r.get("closed")]
    if len(closed) < 2:
        return {}
    out = {}
    for i in range(1, len(closed)):
        cur = closed[i]
        prev = closed[i - 1]
        if by_date and cur.get("datetime"):
            key = str(cur["datetime"])[:10]
        elif cur.get("ts") is not None:
            key = cur["ts"]
        elif cur.get("datetime"):
            key = str(cur["datetime"])
        else:
            continue
        ret = _pct(prev.get("close"), cur.get("close"))
        if ret is not None:
            out[key] = ret
    return out


def _aligned_corr(rows_a, rows_b, bars=30, by_date=True):
    """先按日期/时间戳内连接对齐两条收益率序列，再算皮尔逊相关系数。"""
    map_a = _returns_by_key(rows_a, by_date=by_date)
    map_b = _returns_by_key(rows_b, by_date=by_date)
    common = sorted(set(map_a) & set(map_b))
    if len(common) > bars:
        common = common[-bars:]
    if len(common) < 3:
        return None
    return _corr([map_a[k] for k in common], [map_b[k] for k in common])


# ---------------------------------------------------------------- 取数
def _fetch_basket(symbols_list, exchange, market_type, timeframe, limit, max_workers=8):
    """并发批量拉 K 线。单个标的失败不影响其它标的——宏观读数要尽量宽的样本。"""
    out = {}
    failed = []
    if not symbols_list:
        return out, failed

    def _one(raw):
        inst = ex.find_instrument(exchange, market_type, raw)
        rows = ex.klines(inst, timeframe, limit)
        return raw, {"inst": inst, "rows": rows}

    workers = max(1, min(int(max_workers or 8), len(symbols_list)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut_to_raw = {pool.submit(_one, raw): raw for raw in symbols_list}
        for fut in as_completed(fut_to_raw):
            raw = fut_to_raw[fut]
            try:
                k, payload = fut.result()
                out[k] = payload
            except errors.ExDataError as exc:
                failed.append({"symbol": raw, "error": exc.to_dict()["error"]})
    return out, failed


def _funding_snapshot(inst):
    """单标的资金费。取不到就返回 None，不阻断整体分析。"""
    try:
        cur = ex.funding_current(inst)
        return cur.get("funding_rate_pct"), cur.get("funding_interval_hours"), \
            cur.get("annualized_pct")
    except errors.ExDataError:
        return None, None, None


# ---------------------------------------------------------------- 主入口
def macro_regime(
    baskets=None,
    exchange="binance",
    market_type="futures",
    timeframe="1d",
    limit=120,
    lookback=1,
    include_funding=True,
):
    """跨资产宏观状态读数。

    参数
    ----
    baskets : list[str] | None
        要分析的篮子名，取自 BASKETS 的键。None = 全部。
    lookback : int
        横截面涨跌用几根 K 线。1 = 当日，5 = 近一周，20 = 近一月。
    include_funding : bool
        是否为合约标的补资金费拥挤度（每个标的 +8~9 次请求）。

    返回
    ----
    横截面广度、离散度、传导链排序、避险有效性、杠杆拥挤度，以及一个
    **机器可读的 regime 标签**（`risk_off_systemic` / `rotation` / `mixed` 等）。
    """
    if baskets is None:
        keys = list(BASKETS.keys())
    else:
        if isinstance(baskets, str):
            baskets = [baskets]
        keys = []
        for k in baskets:
            k = str(k).strip().lower()
            if k not in BASKETS:
                raise errors.bad_argument(
                    "未知篮子: %s" % (k,),
                    hint="可用篮子: %s" % (" / ".join(BASKETS.keys()),))
            keys.append(k)

    timeframe = ex.canon_timeframe(timeframe)
    limit = max(30, min(int(limit or 120), 1000))
    lookback = max(1, min(int(lookback or 1), 60))

    # ---- 按交易所过滤篮子标的并并发批量取数
    active_baskets = baskets_for_exchange(exchange, market_type, keys)
    all_syms = []
    for k in keys:
        all_syms.extend(active_baskets.get(k, []))
    data, failed = _fetch_basket(all_syms, exchange, market_type, timeframe, limit)
    if not data:
        raise errors.upstream(
            exchange,
            "所有标的都取数失败，宏观分析无法进行",
            hint="先用 ex_health 确认连通性；若只是个别标的缺失可以忽略 failed 列表。",
            failed=failed)

    # ---- 并发拉取资金费率快照
    funding_by_raw = {}
    if include_funding:
        fut_items = [
            (raw, payload["inst"])
            for raw, payload in data.items()
            if payload["inst"].get("market_type") == "futures"
        ]
        if fut_items:
            workers = max(1, min(8, len(fut_items)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(_funding_snapshot, inst): raw for raw, inst in fut_items}
                for fut in as_completed(fut_map):
                    raw = fut_map[fut]
                    try:
                        funding_by_raw[raw] = fut.result()
                    except Exception:  # noqa: BLE001
                        funding_by_raw[raw] = (None, None, None)

    # ---- 逐标的指标
    rows = []
    for basket_key in keys:
        for raw in active_baskets.get(basket_key, []):
            if raw not in data:
                continue
            rows_d = data[raw]["rows"]
            inst = data[raw]["inst"]
            last = _last_closed(rows_d)
            if not last:
                continue
            chg = _window_return(rows_d, lookback)
            chg_live = _window_return(rows_d, lookback, include_unclosed=True)
            dd, high = _drawdown_from_high(rows_d, min(limit, 120))
            fund_pct, fund_iv, fund_ann = funding_by_raw.get(raw, (None, None, None))
            rows.append({
                "symbol": inst["symbol"],
                "base": inst["base"],
                "basket": basket_key,
                "last": last["close"],
                "change_pct": None if chg is None else round(chg, 4),
                "change_pct_live": None if chg_live is None else round(chg_live, 4),
                "drawdown_pct": None if dd is None else round(dd, 4),
                "window_high": high,
                "funding_rate_pct": fund_pct,
                "funding_interval_hours": fund_iv,
                "funding_annualized_pct": fund_ann,
                "bar_closed": bool(last.get("closed")),
                "peak_ladder": _peak_ladder(rows_d, ONSET_WINDOW_BARS),
            })

    by_basket = {}
    for r in rows:
        by_basket.setdefault(r["basket"], []).append(r)

    def _agg_basket_stats(field):
        stats = {}
        for k in keys:
            members = by_basket.get(k, [])
            chgs = [m[field] for m in members if m[field] is not None]
            dds = [m["drawdown_pct"] for m in members if m["drawdown_pct"] is not None]
            stats[k] = {
                "count": len(members),
                "median_change_pct": None if not chgs else round(_median(chgs), 4),
                "mean_change_pct": None if not chgs else round(sum(chgs) / len(chgs), 4),
                "median_drawdown_pct": None if not dds else round(_median(dds), 4),
                "down_ratio": None if not chgs else round(sum(1 for c in chgs if c < 0) / len(chgs), 4),
            }
        return stats

    # ---- 篮子聚合（严格拆分收盘与盘中两套口径）
    basket_stats = _agg_basket_stats("change_pct")
    basket_stats_live = _agg_basket_stats("change_pct_live")

    # ---- 横截面广度与离散度（判断「系统性」还是「轮动」）
    valid_closed_rows = [r for r in rows if r["change_pct"] is not None]
    valid_live_rows = [r for r in rows if r["change_pct_live"] is not None]
    all_chg = [r["change_pct"] for r in valid_closed_rows]
    live_chg = [r["change_pct_live"] for r in valid_live_rows]
    breadth = {
        "sample": len(all_chg),
        "basis": "closed",
        "down_ratio": None if not all_chg else round(sum(1 for c in all_chg if c < 0) / len(all_chg), 4),
        "median_change_pct": None if not all_chg else round(_median(all_chg), 4),
        "stdev_change_pct": None if len(all_chg) < 2 else round(_stdev(all_chg), 4),
        "worst": None,
        "best": None,
    }
    if valid_closed_rows:
        worst = min(valid_closed_rows, key=lambda r: r["change_pct"])
        best = max(valid_closed_rows, key=lambda r: r["change_pct"])
        breadth["worst"] = {"symbol": worst["symbol"], "change_pct": worst["change_pct"]}
        breadth["best"] = {"symbol": best["symbol"], "change_pct": best["change_pct"]}

    # 盘中口径：把未收盘 bar 算进来，反映「此刻正在发生什么」。
    breadth_live = None
    if valid_live_rows:
        breadth_live = {
            "basis": "live_including_unclosed_bar",
            "sample": len(live_chg),
            "down_ratio": round(sum(1 for c in live_chg if c < 0) / len(live_chg), 4),
            "median_change_pct": round(_median(live_chg), 4),
            "stdev_change_pct": None if len(live_chg) < 2 else round(_stdev(live_chg), 4),
        }
        live_worst = min(valid_live_rows, key=lambda r: r["change_pct_live"])
        live_best = max(valid_live_rows, key=lambda r: r["change_pct_live"])
        breadth_live["worst"] = {"symbol": live_worst["symbol"],
                                 "change_pct": live_worst["change_pct_live"]}
        breadth_live["best"] = {"symbol": live_best["symbol"],
                                "change_pct": live_best["change_pct_live"]}

    # 离散度相对化：离散度 / 中位跌幅绝对值。系统性事件 → 该比值低
    disp_ratio = None
    if breadth["stdev_change_pct"] is not None and breadth["median_change_pct"] not in (None, 0):
        disp_ratio = breadth["stdev_change_pct"] / abs(breadth["median_change_pct"])

    # ---- 传导链：按跌幅排序，找出领跌端
    ranked = sorted([r for r in rows if r["change_pct"] is not None],
                    key=lambda r: r["change_pct"])
    transmission = [{"symbol": r["symbol"], "basket": r["basket"],
                     "change_pct": r["change_pct"]} for r in ranked]

    # ---- 避险有效性
    risk_chg = [r["change_pct"] for r in rows
                if r["basket"] in _RISK_KEYS and r["change_pct"] is not None]
    haven_chg = [r["change_pct"] for r in rows
                 if r["basket"] in _HAVEN_KEYS and r["change_pct"] is not None]
    risk_med = _median(risk_chg)
    haven_med = _median(haven_chg)
    flight_to_quality = None
    haven_works = None
    if risk_med is not None and haven_med is not None:
        flight_to_quality = round(haven_med - risk_med, 4)
        # 避险有效 = 风险资产跌时避险至少不跟跌（差值 >= 0）
        haven_works = flight_to_quality >= 0

    # ---- 流动性压力：融资端 vs 核心股权
    fund_med = basket_stats.get("funding_stress", {}).get("median_change_pct")
    core_med = basket_stats.get("equity_core", {}).get("median_change_pct")
    liquidity_stress = None
    liquidity_note = None
    if fund_med is not None and core_med is not None:
        # 金融跌得比科技核心更狠 → 融资端先出问题
        liquidity_stress = round(core_med - fund_med, 4)
        if fund_med < core_med and core_med < 0:
            liquidity_note = "金融股跌幅大于科技核心，融资端承压优先于盈利预期"
        elif fund_med >= core_med and core_med < 0:
            liquidity_note = "科技核心跌幅不小于金融股，属估值/盈利驱动"
        else:
            liquidity_note = "金融与科技同步，无明确融资端信号"

    # ---- 杠杆拥挤度：资金费为正 + 下跌 = 多头扛单
    funded = [r for r in rows if r["funding_rate_pct"] is not None]
    pos_fund = [r for r in funded if r["funding_rate_pct"] > 0]
    neg_fund = [r for r in funded if r["funding_rate_pct"] < 0]
    crowding = {
        "sample": len(funded),
        "positive_ratio": None if not funded else round(len(pos_fund) / len(funded), 4),
        "mean_annualized_pct": None if not funded else round(
            sum(r["funding_annualized_pct"] for r in funded
                if r["funding_annualized_pct"] is not None)
            / max(1, len([r for r in funded if r["funding_annualized_pct"] is not None])), 4),
        "still_paying_longs": [
            {"symbol": r["symbol"], "annualized_pct": r["funding_annualized_pct"],
             "change_pct": r["change_pct"]}
            for r in pos_fund
            if r["funding_annualized_pct"] is not None
            and r["funding_annualized_pct"] > 5
            and (r["change_pct"] or 0) < -3
        ],
        "capitulated_longs": [
            {"symbol": r["symbol"], "annualized_pct": r["funding_annualized_pct"],
             "change_pct": r["change_pct"]}
            for r in neg_fund
                if r["funding_annualized_pct"] is not None
                and r["funding_annualized_pct"] < -5
        ],
    }

    # ---- 相关性（先按日期/时间戳对齐再算相关性，避免股票 5 天/周与加密 7 天/周错位）
    corr_note = None
    corr_matrix = {}
    rows_by_base = {}
    for raw, payload in data.items():
        rows_by_base[payload["inst"]["base"]] = payload["rows"]
    align_by_date = (timeframe == "1d")
    if "QQQ" in rows_by_base and "BTC" in rows_by_base:
        c = _aligned_corr(rows_by_base["QQQ"], rows_by_base["BTC"], bars=30, by_date=align_by_date)
        corr_matrix["QQQ_vs_BTC"] = None if c is None else round(c, 4)
    if "QQQ" in rows_by_base and "XAU" in rows_by_base:
        c = _aligned_corr(rows_by_base["QQQ"], rows_by_base["XAU"], bars=30, by_date=align_by_date)
        corr_matrix["QQQ_vs_XAU"] = None if c is None else round(c, 4)
    qx = corr_matrix.get("QQQ_vs_XAU")
    if qx is not None:
        if qx > 0.2:
            corr_note = "股票与黄金正相关，二者被同一流动性因子驱动（避险属性失效）"
        elif qx < -0.2:
            corr_note = "股票与黄金负相关，避险关系正常"
        else:
            corr_note = "股票与黄金相关性接近 0，无统一定价因子"

    # ---- 起点定位：见顶阶梯
    # 回答「这轮下跌从哪天开始、谁先被折现」——只报跌了多少不报起点是分析缺口。
    # 剔除回撤小于 ONSET_MIN_DRAWDOWN_PCT 的标的：它们没有参与这轮下跌，
    # 峰值日期只是噪声（实测 NATGAS 回撤 0.6% 却排在阶梯最末端，会被误读成
    # 「最后一个见顶」）。
    ladder_rows = []
    for r in rows:
        pl = r.get("peak_ladder")
        if not pl:
            continue
        if abs(pl["drawdown_pct"] or 0) < ONSET_MIN_DRAWDOWN_PCT:
            continue
        ladder_rows.append({"symbol": r["symbol"], "basket": r["basket"],
                            "peak_date": pl["peak_date"],
                            "drawdown_pct": pl["drawdown_pct"],
                            "bars_since_peak": pl["bars_since_peak"],
                            "truncated": pl["truncated"]})
    onset = None
    if ladder_rows:
        ladder_rows.sort(key=lambda x: (x["peak_date"], x["drawdown_pct"]))
        truncated = [x["symbol"] for x in ladder_rows if x["truncated"]]
        onset = {
            "ladder": ladder_rows,
            "excluded_flat": sorted(r["symbol"] for r in rows
                                    if r.get("peak_ladder")
                                    and abs(r["peak_ladder"]["drawdown_pct"] or 0)
                                    < ONSET_MIN_DRAWDOWN_PCT),
            "first_peak": ladder_rows[0]["peak_date"],
            "last_peak": ladder_rows[-1]["peak_date"],
            "truncated_symbols": truncated or None,
            "reading": _onset_reading(ladder_rows, truncated),
        }

    # ---- regime 判定：已收盘口径给主标签，盘中口径独立用 live 避险/流动性指标判定
    regime, regime_reasons = _classify(breadth, disp_ratio, haven_works, liquidity_stress,
                                       crowding, basket_stats)
    regime_live, live_reasons = (None, [])
    if breadth_live:
        live_disp = None
        if breadth_live["stdev_change_pct"] is not None and breadth_live["median_change_pct"] not in (None, 0):
            live_disp = breadth_live["stdev_change_pct"] / abs(breadth_live["median_change_pct"])
        risk_live_chg = [r["change_pct_live"] for r in rows
                         if r["basket"] in _RISK_KEYS and r["change_pct_live"] is not None]
        haven_live_chg = [r["change_pct_live"] for r in rows
                          if r["basket"] in _HAVEN_KEYS and r["change_pct_live"] is not None]
        risk_live_med = _median(risk_live_chg)
        haven_live_med = _median(haven_live_chg)
        haven_works_live = (
            (haven_live_med - risk_live_med) >= 0
            if (risk_live_med is not None and haven_live_med is not None)
            else None
        )
        fund_live_med = basket_stats_live.get("funding_stress", {}).get("median_change_pct")
        core_live_med = basket_stats_live.get("equity_core", {}).get("median_change_pct")
        liquidity_stress_live = (
            round(core_live_med - fund_live_med, 4)
            if (fund_live_med is not None and core_live_med is not None)
            else None
        )
        regime_live, live_reasons = _classify(breadth_live, live_disp, haven_works_live,
                                              liquidity_stress_live, crowding, basket_stats_live)

    return {
        "ok": True,
        "exchange": exchange,
        "market_type": market_type,
        "timeframe": timeframe,
        "lookback_bars": lookback,
        "baskets_analyzed": keys,
        "regime": regime,
        "regime_reasons": regime_reasons,
        "regime_live": regime_live,
        "regime_live_reasons": live_reasons,
        "breadth": breadth,
        "breadth_live": breadth_live,
        "basket_stats": basket_stats,
        "basket_stats_live": basket_stats_live,
        "transmission_chain": transmission,
        "flight_to_quality": {
            "value_pct": flight_to_quality,
            "risk_median_pct": None if risk_med is None else round(risk_med, 4),
            "haven_median_pct": None if haven_med is None else round(haven_med, 4),
            "haven_effective": haven_works,
        },
        "liquidity_stress": {
            "spread_pct": liquidity_stress,
            "reading": liquidity_note,
            "funding_sector_median_pct": fund_med,
            "equity_core_median_pct": core_med,
        },
        "leverage_crowding": crowding,
        "drawdown_onset": onset,
        "cross_asset_corr": corr_matrix,
        "corr_reading": corr_note,
        "instruments": rows,
        "failed": failed or None,
        "_meta": {
            "baskets": BASKETS,
            "note": "本工具只从行情推算宏观状态，不抓新闻。"
                    "宏观叙事（政策、地缘、财报）需调用方另行核对；"
                    "若叙事与 regime 冲突，说明市场尚未定价或叙事有误。",
            "closed_only": "所有涨跌幅仅用已收盘 K 线；未收盘 bar 不参与计算。",
        },
    }


def _onset_reading(ladder, truncated):
    """把见顶阶梯的形状翻译成「谁先被折现」的结论。

    形状比日期本身重要：
    - 高贝塔先见顶、核心后见顶 → 长端利率/久期定价（折现率冲击的典型形状）
    - 金融股先见顶 → 信用端先坏（挤兑形状，与折现率冲击操作相反）
    - 全部同一天见顶 → 单一事件冲击，不是渐进折现

    用**篮子内峰值日期的中位数**而非最早那个成员。实测 GOOGL 在 2026-08-05
    单独见顶、而 QQQ/NVDA 到 10-06 才见顶，取最早值会错误地得出「科技核心先于
    高贝塔见顶」——那是单个离群值，不是篮子的共同形态。
    """
    if not ladder:
        return None
    notes = []
    by_basket = {}
    for x in ladder:
        by_basket.setdefault(x["basket"], []).append(x)

    def _median_peak(basket):
        xs = [x["peak_date"] for x in (by_basket.get(basket) or [])]
        if not xs:
            return None
        xs = sorted(xs)
        n = len(xs)
        return xs[n // 2] if n % 2 else xs[n // 2 - 1]

    hb = _median_peak("risk_high_beta")
    core = _median_peak("equity_core")
    fin = _median_peak("funding_stress")
    if hb and core:
        if hb < core:
            notes.append("高贝塔先见顶（中位 %s）早于科技核心（%s）：长端折现率先打久期"
                         % (hb, core))
        elif hb == core:
            notes.append("高贝塔与科技核心同日见顶（%s）：单一事件冲击，非渐进折现" % (core,))
        else:
            notes.append("科技核心先见顶（中位 %s）早于高贝塔（%s）：核心先出问题"
                         % (core, hb))
    if fin and core:
        if fin < core:
            notes.append("金融股先见顶（中位 %s）早于科技核心（%s）：信用端先于盈利端定价"
                         % (fin, core))
        else:
            notes.append("金融股见顶（中位 %s）不早于科技核心（%s）：不是信用端主导"
                         % (fin, core))

    span = len({x["peak_date"] for x in ladder})
    if span >= 3:
        notes.append("峰值横跨 %d 个不同日期：逐层折现，不是一次性崩盘" % (span,))

    if truncated:
        notes.append("注意：%s 的峰值贴着窗口起点，真实峰值可能更早（扩大 ONSET_WINDOW_BARS 重查）"
                     % ("/".join(truncated),))
    return "；".join(notes) if notes else None


def _classify(breadth, disp_ratio, haven_works, liquidity_stress, crowding, basket_stats):
    """把横截面读数折成一个 regime 标签 + 可核对的理由列表。

    规则刻意保守：证据不足时返回 mixed，不给强判断。
    """
    reasons = []
    down_ratio = breadth.get("down_ratio")
    med = breadth.get("median_change_pct")

    # 1) 是不是系统性抛售
    systemic = (down_ratio is not None and down_ratio >= 0.75
                and med is not None and med <= -2.0)

    # 2) 离散度：系统性事件时离散度低
    low_dispersion = disp_ratio is not None and disp_ratio <= 1.2

    if down_ratio is not None:
        reasons.append("下跌标的占比 %.0f%%（样本 %d）" % (down_ratio * 100, breadth.get("sample") or 0))
    if med is not None:
        reasons.append("中位涨跌 %.2f%%" % (med,))
    if disp_ratio is not None:
        reasons.append("离散度/中位跌幅 = %.2f（<1.2 表示一齐跌，非轮动）" % (disp_ratio,))

    if systemic and low_dispersion:
        regime = "risk_off_systemic"
        reasons.append("广度与离散度同时指向系统性抛售")
    elif systemic:
        regime = "risk_off_broad"
        reasons.append("广度高但离散度大，属分化式普跌")
    elif down_ratio is not None and down_ratio >= 0.55:
        regime = "risk_off_mild"
        reasons.append("下跌略占多数，未形成系统性")
    elif down_ratio is not None and down_ratio <= 0.35:
        regime = "risk_on"
        reasons.append("多数标的上涨")
    else:
        regime = "mixed"
        reasons.append("涨跌参半，无一致方向")

    # 3) 避险是否失效 —— 但要先区分「折现率冲击」与「流动性挤兑」
    #
    # 两者都表现为「黄金与风险资产同跌」，但机制与操作相反：
    #   折现率冲击：无风险利率上行同时折现黄金与成长股。银行因息差改善相对抗跌。
    #               → 不是挤兑，不需要清仓避险资产。
    #   流动性挤兑：补保证金被迫卖出一切。信用端先坏，银行跌幅超过科技核心。
    #               → 只有现金安全。
    #
    # 唯一可靠的区分器是**金融股相对表现**（liquidity_stress > 0 表示金融跌更狠，
    # 即信用端先坏 = 挤兑）。这个判别器是 2026-11-20 一次误判换来的：
    # 当时仅凭「黄金与股票同跌」就判定挤兑，新闻显示真实驱动是 Fed 转鹰；
    # 而当日 GS/JPM -2.57% 优于科技核心 -3.59%，正是加息冲击的指纹。
    squeeze_signal = liquidity_stress is not None and liquidity_stress > 0
    if haven_works is False:
        if liquidity_stress is None:
            # 没有金融股数据时**不下结论**：两种机制都解释得通，
            # 猜错会把操作方向搞反（清仓避险 vs 保留避险）。
            reasons.append("避险资产与风险资产同跌，但缺金融股数据，"
                           "无法区分折现率冲击与流动性挤兑——保持 risk_off 不升级")
        elif squeeze_signal:
            reasons.append("避险资产与风险资产同跌，且金融股跌幅超过科技核心 %.2f 个百分点"
                           "（信用端先坏）→ 流动性挤兑" % (liquidity_stress,))
            if regime.startswith("risk_off"):
                regime = "liquidity_squeeze"
                reasons.append("regime 升级为 liquidity_squeeze：无资产可避险，现金为主")
        else:
            reasons.append("避险资产与风险资产同跌，但金融股相对抗跌（跌幅未超科技核心）"
                           "→ 折现率冲击而非挤兑")
            if regime.startswith("risk_off"):
                regime = "rate_shock"
                reasons.append("regime 判为 rate_shock：加息/利率上行同时压制黄金与成长股，"
                               "银行相对受益；不必清仓避险资产")
    elif haven_works is True:
        reasons.append("避险资产有效（跌幅小于风险资产）")

    # 4) 融资端压力
    if liquidity_stress is not None and liquidity_stress > 0:
        reasons.append("金融股跌幅超过科技核心 %.2f 个百分点，融资端承压" % (liquidity_stress,))

    # 5) 杠杆是否出清
    pr = crowding.get("positive_ratio")
    still = crowding.get("still_paying_longs") or []
    if pr is not None:
        reasons.append("资金费为正的标的占 %.0f%%" % (pr * 100,))
    if still:
        reasons.append("%d 个标的在下跌中仍付正资金费（多头扛单未出清）：%s"
                       % (len(still), ", ".join(s["symbol"].split("/")[0] for s in still[:5])))
    else:
        capt = crowding.get("capitulated_longs") or []
        if capt:
            reasons.append("%d 个标的资金费深度为负（多头已投降）" % (len(capt),))

    return regime, reasons


# ---------------------------------------------------------------- 叙事校验
# 关键词 → 因果机制。新闻标题命中后，用**同一份行情读数**检验该机制是否留下指纹。
#
# 为什么需要这一层：行情只说「谁在跌」，叙事才说「为什么」。而同一个表象
# （黄金与股票同跌）可以由机制完全相反的两种叙事造成，操作截然相反：
#
#   折现率冲击：无风险利率上行 → 黄金与成长股同时被折现
#               → 银行相对受益（加息改善息差），不必减仓避险资产
#   流动性挤兑：补保证金被迫卖出 → 黄金与股票相关性趋同
#               → 银行先受创（信用端），只有现金安全
#
# 实测教训（2026-11-20）：纯行情判定为 liquidity_squeeze，新闻显示真实驱动是
# Fed 转鹰（Waller 提 0.5 个基点加息）。两者的关键分歧在**金融股相对表现**：
# 当日 GS/JPM -2.57% 优于科技核心 -3.59%，正是加息冲击的指纹，不是挤兑。
#
# 三个判别器（都从 macro_result 直接可得，无需额外取数）：
#   haven_down          避险资产下跌（黄金跌）
#   financials_lead_down 金融股跌幅超过科技核心（信用端先坏）
#   equity_funding_negative 股票端资金费转负（多头被强制出清）
#
# 注意 equity_funding_negative 只看股票/黄金篮子：加密在每轮下跌里都最先投降，
# 把它混进聚合会把「股票端还在扛单」读成「已出清」。这个混淆会直接导致误判。
MECHANISMS = {
    "discount_rate_shock": {
        "label": "折现率冲击（加息/鹰派转向）",
        "keywords": ["rate hike", "rate hikes", "hawkish", "fed minutes", "fomc",
                     "tighter", "waller", "higher for longer", "rate decision",
                     "inflation remain", "yield surge", "bond selloff",
                     "加息", "鹰派", "紧缩", "美联储"],
        "expects": {
            "haven_down": True,
            "financials_lead_down": False,   # 加息改善银行息差，相对抗跌
            "equity_funding_negative": False,
        },
        "explain": "无风险利率上行同时压制黄金（零息资产）与长久期成长股；"
                   "银行因息差改善相对抗跌。黄金与股票同跌但不是挤兑。",
        "action": "折现率冲击通常不引发强制平仓，跌势可长可短但无序抛售概率低。"
                  "盯加息路径被充分定价的信号（资金费回落、波动率收敛），"
                  "而不是盯强制平仓。",
    },
    "liquidity_squeeze": {
        "label": "流动性挤兑（保证金追缴）",
        "keywords": ["liquidation", "liquidations", "margin call", "margin calls",
                     "forced sell", "credit stress", "funding stress", "bank run",
                     "contagion", "deleveraging", "repo", "counterparty",
                     "清算", "爆仓", "挤兑", "去杠杆"],
        "expects": {
            "haven_down": True,
            "financials_lead_down": True,    # 信用端先坏，银行跌更狠
            "equity_funding_negative": True, # 强制平仓 → 资金费转负
        },
        "explain": "为补保证金卖出一切可变现资产，黄金与股票相关性趋同；"
                   "信用端先受创，银行跌幅超过科技。此时没有资产能避险。",
        "action": "挤兑型下跌急且深，出清速度快。等资金费转向与放量止跌，"
                  "不要中途接刀；持仓以现金为主。",
    },
    "ai_valuation_reset": {
        "label": "AI / 科技估值重定价",
        "keywords": ["ai trade", "ai sell-off", "ai selloff", "ai nerves", "nvidia",
                     "datacenter", "anthropic", "openai", "capex", "bubble", "ai stocks",
                     "artificial intelligence", "半导体", "人工智能", "算力"],
        "expects": {
            "haven_down": False,             # 黄金与 AI 无关，不该跟跌
            "financials_lead_down": False,
            "equity_funding_negative": False,
        },
        "explain": "杀的是 AI 相关久期最长的资产（半导体、3x 杠杆 ETF）；"
                   "黄金与防御性资产相对抗跌，属板块内部重定价。",
        "action": "结构性调整而非系统性风险；分散到非 AI 板块可对冲，不必全面离场。",
    },
    "recession_demand": {
        "label": "衰退 / 需求走弱",
        "keywords": ["recession", "slowdown", "demand weak", "layoffs", "gdp miss",
                     "unemployment", "consumer weak", "衰退", "放缓", "裁员", "需求"],
        "expects": {
            "haven_down": False,             # 避险有效，黄金受益
            "financials_lead_down": True,
            "equity_funding_negative": True,
        },
        "explain": "周期品与工业先跌，黄金与长债受益（避险有效）。",
        "action": "看避险资产是否走强来确认；若黄金也跌，则不是衰退定价。",
    },
    "geopolitical": {
        "label": "地缘政治冲击",
        "keywords": ["war", "sanction", "conflict", "missile", "attack", "invasion",
                     "tariff", "strait", "military",
                     "战争", "制裁", "关税", "冲突", "军事"],
        "expects": {
            "haven_down": False,             # 地缘冲击里黄金通常走强
            "financials_lead_down": False,
            "equity_funding_negative": False,
        },
        "explain": "典型地缘冲击里黄金与美元同强、股票承压；"
                   "若黄金不涨，说明市场不认这是地缘事件。",
        "action": "地缘冲击多为脉冲式，除非升级为供给中断（看原油与运费）。",
    },
}


def _keyword_hit(text, keyword):
    """关键词匹配，拉丁词用词边界。

    不能用朴素子串匹配：`war` 会命中 `award`/`software`/`warehouse`/`warning`，
    `ai` 会命中 `said`/`wait`/`chain`，在真实新闻里会产生大量假阳性。
    中文没有空格分词，仍用子串匹配（中文关键词本身足够具体）。
    """
    low = text.lower()
    kw = keyword.lower()
    if not kw:
        return False
    # 全 ASCII 的关键词加词边界；含中文的直接子串
    if re.fullmatch(r"[a-z0-9 _\-']+", kw):
        return re.search(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])", low) is not None
    return kw in low


def verify_narrative(headlines, macro_result=None):
    """把新闻标题与行情读数对撞，检验叙事是否有行情支撑。

    参数
    ----
    headlines : list[str] | list[dict]
        新闻标题（`news_search` 的 items 或纯字符串列表）。
    macro_result : dict | None
        `macro_regime` 的返回。为 None 时只做叙事归类。

    返回
    ----
    候选机制按契合度排序，每个给出逐条判据的符合情况，以及**明确标出的冲突**。
    冲突本身就是信息：要么市场还没定价该叙事，要么叙事是错的。
    """
    if not headlines:
        raise errors.bad_argument("headlines 不能为空",
                                  hint="把 ex_news_search 返回的 items 传进来。")
    texts = []
    for h in headlines:
        if isinstance(h, dict):
            texts.append(str(h.get("title") or ""))
        else:
            texts.append(str(h))
    if not any(t.strip() for t in texts):
        raise errors.bad_argument("headlines 里没有非空标题")

    hits = []
    for mech_key, mech in MECHANISMS.items():
        matched = [t for t in texts
                   if any(_keyword_hit(t, k) for k in mech["keywords"])]
        if matched:
            hits.append({
                "mechanism": mech_key,
                "label": mech["label"],
                "hit_count": len(matched),
                "evidence_titles": matched[:6],
                "explain": mech["explain"],
                "action": mech["action"],
            })
    hits.sort(key=lambda x: -x["hit_count"])

    if not hits:
        return {
            "ok": True,
            "matched": [],
            "verdict": "no_known_mechanism",
            "note": "标题未命中任何已知机制。可能是新叙事，或查询词与事件不匹配。"
                    "此时不要强行套用旧框架——换查询词或直接读原文。",
        }

    out = {"ok": True, "matched": hits, "checks": None, "conflicts": None, "best": None}

    if not macro_result or not macro_result.get("ok"):
        out["verdict"] = "unverified"
        out["note"] = "未提供 macro_result，只做叙事归类，未校验与行情的自洽性。"
        return out

    # ---- 抽取三个判别器（全部来自已有读数，不额外取数）
    ftq = macro_result.get("flight_to_quality") or {}
    haven_median = ftq.get("haven_median_pct")
    observed = {}

    if haven_median is not None:
        observed["haven_down"] = haven_median < 0

    liq = macro_result.get("liquidity_stress") or {}
    fund_med = liq.get("funding_sector_median_pct")
    core_med = liq.get("equity_core_median_pct")
    if fund_med is not None and core_med is not None:
        observed["financials_lead_down"] = fund_med < core_med

    # 股票端资金费：只看非加密、非商品篮子，避免被加密的投降率带偏
    eq_members = []
    for r in macro_result.get("instruments") or []:
        if r.get("basket") in ("equity_core", "funding_stress", "haven", "intl_equity"):
            if r.get("funding_rate_pct") is not None:
                eq_members.append(r)
    if eq_members:
        neg = sum(1 for r in eq_members if r["funding_rate_pct"] < 0)
        observed["equity_funding_negative"] = (neg / len(eq_members)) >= 0.5
        out["equity_funding_sample"] = len(eq_members)

    out["observables"] = observed

    # ---- 逐机制评分
    scored = []
    all_checks = []
    all_conflicts = []
    for hit in hits:
        mech = MECHANISMS[hit["mechanism"]]
        checks = []
        agree_n = 0
        tested = 0
        for cond, expected in mech["expects"].items():
            got = observed.get(cond)
            if got is None:
                continue
            tested += 1
            agree = (got == expected)
            if agree:
                agree_n += 1
            row = {
                "mechanism": hit["mechanism"],
                "condition": cond,
                "expected": expected,
                "observed": got,
                "agree": agree,
            }
            checks.append(row)
            all_checks.append(row)
            if not agree:
                all_conflicts.append(row)
        scored.append({
            "mechanism": hit["mechanism"],
            "label": hit["label"],
            "hit_count": hit["hit_count"],
            "tested": tested,
            "agree": agree_n,
            "score": None if tested == 0 else round(agree_n / tested, 4),
            "checks": checks,
        })

    # 样本数不同的机制不直接比原始分数：先按契合度、再按新闻命中数排序
    tested_any = [x for x in scored if x["score"] is not None]
    tested_any.sort(key=lambda x: (-x["score"], -x["hit_count"]))
    out["candidates"] = tested_any or scored
    out["checks"] = all_checks
    out["conflicts"] = all_conflicts or None
    out["best"] = tested_any[0] if tested_any else None

    # ---- 结论：只看**最优候选**的自洽性，不被次优机制的冲突带偏
    if not tested_any:
        out["verdict"] = "insufficient_price_evidence"
        out["note"] = "行情读数不足以检验这些叙事（缺关键篮子）。加全篮子重跑 macro_regime。"
    else:
        top = tested_any[0]
        top_conflicts = [c for c in top["checks"] if not c["agree"]]
        if top_conflicts:
            out["verdict"] = "narrative_conflicts_with_price"
            out["note"] = (
                "最契合的叙事「%s」有 %d 条判据与行情矛盾（%s）。"
                "这对矛盾本身最有价值：要么市场还没定价该叙事，要么叙事是错的（或只是标题党）。"
                "不要拿未经校验的叙事当交易依据。"
                % (top["label"], len(top_conflicts),
                   "、".join(c["condition"] for c in top_conflicts)))
        else:
            out["verdict"] = "narrative_consistent_with_price"
            out["note"] = "叙事「%s」与行情读数完全自洽（%d/%d 判据符合），可作为解释框架写入报告。" % (
                top["label"], top["agree"], top["tested"])
            if len(tested_any) > 1 and tested_any[1]["score"] == top["score"]:
                out["note"] += (" 但「%s」得分相同——两者在现有判别器下不可区分，"
                                "需要补充美元指数或信用利差数据。"
                                % (tested_any[1]["label"],))
        # 被淘汰的机制单独列出，避免读者误以为也成立
        out["rejected"] = [
            {"mechanism": c["mechanism"], "label": c["label"], "score": c["score"],
             "conflicts": [k["condition"] for k in c["checks"] if not k["agree"]]}
            for c in tested_any[1:] if c["score"] < (top["score"] or 0)
        ] or None
    return out

