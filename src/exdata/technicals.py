# -*- coding: utf-8 -*-
"""技术指标：纯计算，无 IO。

与 `exchanges.klines` 的分工：那边只给原始 OHLCV，这里把 OHLCV 折成读数。
**不给方向判断**——只输出可证伪的读数（价格在哪、趋势多强、波动在放大还是收缩），
买卖决定由调用方结合 regime / 资金费 / 仓位一起做。

三条实现约定，都是踩过坑才写死的：

1. **EMA 用 SMA(n) 做种子，不用首根收盘价**。用首根做种子时 EMA200 在只有 200 根
   数据的情况下严重偏向第一根的价格，算出来的「价格在 EMA200 上方 40%」是假的。
2. **ATR/ADX 的 Wilders 平滑用均值种子**（除以 n）。Wilder 原文用 n 根求和做种子，
   两者只差一个常数因子 n；DI/DX/ADX 全是比值，因子自动约掉。用均值数值更稳。
3. **不丢未收盘 bar 是调用方的责任**——本模块不知道哪根没收线，它只算传入的序列。
   过滤在 `api.technicals` 里做，因为那里能读到 `closed` 字段。
"""
import math


# ---------------------------------------------------------------- 序列规格化
def to_series(rows):
    """把 ex_klines 的行转成本模块的短键序列，并丢掉缺价的行。

    ex_klines 用 open/high/low/close/base_volume，这里统一成 o/h/l/c/bv/qv。
    缺 close 的行直接丢：保留下来会让后续所有窗口错位一格。
    """
    out = []
    for r in rows or []:
        c = r.get("close")
        h = r.get("high")
        l = r.get("low")
        o = r.get("open")
        if c is None or h is None or l is None or o is None:
            continue
        out.append({
            "ts": r.get("ts"),
            "o": o, "h": h, "l": l, "c": c,
            "bv": r.get("base_volume"),
            "qv": r.get("quote_volume"),
            "closed": r.get("closed"),
        })
    return out


# ---------------------------------------------------------------- 基础统计
def sma(vals, n):
    if len(vals) < n:
        return None
    return sum(vals[-n:]) / n


def stdev(vals, n):
    """总体标准差（除以 n，不是 n-1）。布林带惯例用总体口径。"""
    if len(vals) < n:
        return None
    xs = vals[-n:]
    mean = sum(xs) / n
    return math.sqrt(sum((x - mean) ** 2 for x in xs) / n)


def ema(vals, n):
    """指数均线，用前 n 根的 SMA 做种子。

    种子影响收敛速度：len(vals)==n 时结果就等于 SMA(n)（这是该定义的精确值），
    要到 len>=3n 才基本脱开种子。warmup 标记就是给这件事用的。
    """
    if len(vals) < n:
        return None
    k = 2.0 / (n + 1)
    e = sum(vals[:n]) / n
    for v in vals[n:]:
        e = v * k + e * (1 - k)
    return e


def _wilder(vals, n):
    """Wilder 平滑序列。返回长度 len(vals)-n+1；不足 n 个返回 None。"""
    if len(vals) < n:
        return None
    a = sum(vals[:n]) / n
    out = [a]
    for v in vals[n:]:
        a = (a * (n - 1) + v) / n
        out.append(a)
    return out


def true_range(h, l, pc):
    return max(h - l, abs(h - pc), abs(l - pc))


# ---------------------------------------------------------------- 波动
def atr_series(series, n=14):
    """ATR 序列（Wilder）。长度 len(series)-n；不足 2n 根时太短，返回 None。"""
    if len(series) < n + 1:
        return None
    trs = [true_range(series[i]["h"], series[i]["l"], series[i - 1]["c"])
           for i in range(1, len(series))]
    return _wilder(trs, n)


def atr(series, n=14):
    s = atr_series(series, n)
    return s[-1] if s else None


def atr_pct(series, n=14):
    a = atr(series, n)
    if a is None or not series:
        return None
    return a / series[-1]["c"] * 100


def atr_percentile(series, n=14, lookback=200):
    """当前 **ATR 占价格的比例** 在最近 lookback 个同类值中的分位（0-100）。

    **必须归一化，不能用绝对 ATR。** 实测 XSOXL 从 169.78 跌到 30.77（-82%）后，
    绝对 ATR 随之萎缩到历史低位（分位 26），而 ATR/价格 是历史最高（分位 100）。
    用绝对口径会得出「波动很平静、可以加仓」——方向完全反了。
    仓位上限由 ATR% 决定，所以分位也必须按 ATR% 算。
    """
    s = atr_series(series, n)
    if not s:
        return None
    # atr_series 的长度是 len(series)-n，对应来源序列的后 len(s) 根
    tail = series[-len(s):]
    pcts = []
    for a, r in zip(s, tail):
        if a is None or not r["c"]:
            continue
        pcts.append(a / r["c"] * 100)
    if len(pcts) < 2:
        return None
    cur = pcts[-1]
    window = pcts[-min(lookback, len(pcts)):]
    return sum(1 for x in window if x <= cur) / len(window) * 100


def bollinger(series, n=20, k=2.0):
    """布林带 + %B + 带宽。价格恒定时带宽为 0，此时 %B 返回 None 而不是除零。"""
    if len(series) < n:
        return None
    closes = [r["c"] for r in series]
    mid = sma(closes, n)
    sd = stdev(closes, n)
    if mid is None or sd is None:
        return None
    up, lo = mid + k * sd, mid - k * sd
    close = closes[-1]
    span = up - lo
    return {
        "mid": _r(mid), "upper": _r(up), "lower": _r(lo),
        "pct_b": _r((close - lo) / span, 4) if span else None,
        "bandwidth_pct": _r(span / mid * 100, 4) if mid else None,
        "n": n, "k": k,
    }


def bollinger_bandwidth_percentile(series, n=20, k=2.0, lookback=200):
    """当前带宽在最近 lookback 个带宽值中的分位（0-100）。

    低位 = 挤压（squeeze），高位 = 扩张。3 倍杠杆产品在扩张期持有成本极高。
    """
    closes = [r["c"] for r in series]
    if len(closes) < n + 1:
        return None
    widths = []
    for end in range(n, len(closes) + 1):
        window = closes[end - n:end]
        mid = sum(window) / n
        if not mid:
            continue
        sd = math.sqrt(sum((x - mid) ** 2 for x in window) / n)
        widths.append((2 * k * sd) / mid * 100)
    if not widths:
        return None
    cur = widths[-1]
    win = widths[-min(lookback, len(widths)):]
    return sum(1 for x in win if x <= cur) / len(win) * 100


def realized_vol(series, lookback=20, annualize_bars=None):
    """已实现波动率：对数收益的标准差，可选年化。

    annualize_bars 必须由调用方按周期给（1d=365、1h=8760）。
    **注意**：股票底层资产（SOXL/SOXS 之类）的波动集中在美股 RTH，
    按 24/7 日历年化会低估；RTH 口径约高 2.3 倍。返回里带上假设值，别当成唯一答案。
    """
    closes = [r["c"] for r in series]
    if len(closes) < lookback + 1:
        return None
    rets = []
    for i in range(len(closes) - lookback, len(closes)):
        pc = closes[i - 1]
        if pc and pc > 0 and closes[i] > 0:
            rets.append(math.log(closes[i] / pc))
    if len(rets) < 2:
        return None
    mean = sum(rets) / len(rets)
    sd = math.sqrt(sum((x - mean) ** 2 for x in rets) / len(rets))
    out = {"stdev_pct": _r(sd * 100, 4), "lookback_bars": lookback}
    if annualize_bars:
        out["annualized_pct"] = _r(sd * math.sqrt(annualize_bars) * 100, 4)
        out["annualization_bars"] = annualize_bars
    return out


# ---------------------------------------------------------------- 趋势 / 动量
def adx(series, n=14):
    """ADX + DI+/DI-（Wilder）。趋势强度看 ADX，方向看 DI 谁大。"""
    if len(series) < n * 2:
        return None
    trs, dps, dms = [], [], []
    for i in range(1, len(series)):
        h, l = series[i]["h"], series[i]["l"]
        pc = series[i - 1]["c"]
        ph, pl = series[i - 1]["h"], series[i - 1]["l"]
        trs.append(true_range(h, l, pc))
        up, down = h - ph, pl - l
        dps.append(up if (up > down and up > 0) else 0.0)
        dms.append(down if (down > up and down > 0) else 0.0)

    tr_s, dp_s, dm_s = _wilder(trs, n), _wilder(dps, n), _wilder(dms, n)
    if not tr_s or not dp_s or not dm_s:
        return None
    dxs = []
    for i in range(len(tr_s)):
        if not tr_s[i]:
            dxs.append(0.0)
            continue
        dip = 100 * dp_s[i] / tr_s[i]
        dim = 100 * dm_s[i] / tr_s[i]
        dxs.append(100 * abs(dip - dim) / (dip + dim) if (dip + dim) else 0.0)
    adx_s = _wilder(dxs, n)
    if not adx_s:
        return None
    dip_now = 100 * dp_s[-1] / tr_s[-1] if tr_s[-1] else 0.0
    dim_now = 100 * dm_s[-1] / tr_s[-1] if tr_s[-1] else 0.0
    val = adx_s[-1]
    return {
        "adx": _r(val, 3), "di_plus": _r(dip_now, 3), "di_minus": _r(dim_now, 3),
        "state": "trending" if val >= 25 else "weak" if val >= 20 else "range",
        "dir": "up" if dip_now > dim_now else "down",
        "n": n,
    }


def _ema_series(vals, n, seed_from=0):
    """与 vals **等长对齐**的 EMA 序列，前 n-1 个位置是 None。

    对齐是必须的：快慢线各自在自己的第 n 根起算，只有在同一索引上相减才是 MACD。
    旧版让慢线晚 fast 根启动，等于把 fast/slow 的相位错开了 fast 根，
    算出的 MACD 线系统性地偏向快线。
    """
    out = [None] * len(vals)
    if len(vals) < seed_from + n:
        return out
    k = 2.0 / (n + 1)
    e = sum(vals[seed_from:seed_from + n]) / n
    out[seed_from + n - 1] = e
    for i in range(seed_from + n, len(vals)):
        e = vals[i] * k + e * (1 - k)
        out[i] = e
    return out


def macd(series, fast=12, slow=26, signal=9):
    """MACD 快慢线 + 信号线 + 柱状 + 交叉状态。

    快慢线都从第 0 根起算（各用自己的 n 根做种子），在对齐的索引上相减。
    """
    closes = [r["c"] for r in series]
    if len(closes) < slow + signal:
        return None
    ef = _ema_series(closes, fast)
    es = _ema_series(closes, slow)
    line = [ef[i] - es[i] for i in range(len(closes))
            if ef[i] is not None and es[i] is not None]
    if len(line) < signal:
        return None
    vals = _ema_series(line, signal)
    sigs = [v for v in vals if v is not None]
    if len(sigs) < 2:
        return None
    cur, prev = line[-1], line[-2]
    cur_s, prev_s = sigs[-1], sigs[-2]
    return {
        "macd": _r(cur), "signal": _r(cur_s), "hist": _r(cur - cur_s),
        "above_signal": cur > cur_s,
        "cross": ("bull" if cur > cur_s and prev <= prev_s
                  else "bear" if cur < cur_s and prev >= prev_s else "none"),
        "params": [fast, slow, signal],
        "macd_bars": len(line),
    }


def rsi(series, n=14):
    """RSI（Wilder）。全涨返回 100，全跌返回 0，横盘返回 50。"""
    closes = [r["c"] for r in series]
    if len(closes) < n + 1:
        return None
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    ag = sum(gains[:n]) / n
    al = sum(losses[:n]) / n
    for i in range(n, len(gains)):
        ag = (ag * (n - 1) + gains[i]) / n
        al = (al * (n - 1) + losses[i]) / n
    if al == 0 and ag == 0:
        return 50.0
    if al == 0:
        return 100.0
    rs = ag / al
    return _r(100 - 100 / (1 + rs), 3)


# ---------------------------------------------------------------- 量能
def volume_stats(series, n=20):
    """当前量 vs n 根均量。用计价金额（quote_volume）比较，跨周期不变形。"""
    if len(series) < n + 1:
        return None
    vals = [r["qv"] if r["qv"] is not None else r["bv"] for r in series]
    if any(v is None for v in vals[-n - 1:]):
        return None
    avg = sum(vals[-n - 1:-1]) / n
    cur = vals[-1]
    ratio = cur / avg if avg else None
    return {
        "vol_quote": _r(cur, 4), "avg_vol_quote": _r(avg, 4),
        "ratio": _r(ratio, 3) if ratio is not None else None,
        "state": ("spike" if ratio and ratio >= 2 else
                  "heavy" if ratio and ratio >= 1.3 else
                  "light" if ratio is not None and ratio <= 0.7 else "normal"),
        "n": n,
    }


def vwap(series, n=50):
    """n 根 VWAP（典型价 × 成交量加权）。"""
    if len(series) < n:
        return None
    window = series[-n:]
    pv = 0.0
    vv = 0.0
    for r in window:
        vol = r["bv"] if r["bv"] is not None else r["qv"]
        if vol is None:
            return None
        pv += (r["h"] + r["l"] + r["c"]) / 3 * vol
        vv += vol
    return _r(pv / vv) if vv else None


def volume_profile(series, bins=20, lookback=200):
    """成交量分布：POC（成交最密集价位）+ 70% 价值区 VAH/VAL。

    不返回完整直方图——20 个裸数字对读盘没用，POC/VAH/VAL 才是能挂单的位置。
    """
    window = series[-lookback:] if len(series) > lookback else series
    if not window:
        return None
    hi = max(r["h"] for r in window)
    lo = min(r["l"] for r in window)
    if hi <= lo:
        return None
    step = (hi - lo) / bins
    prof = [0.0] * bins
    for r in window:
        vol = r["bv"] if r["bv"] is not None else r["qv"]
        if vol is None:
            continue
        idx = min(bins - 1, max(0, int(((r["h"] + r["l"] + r["c"]) / 3 - lo) / step)))
        prof[idx] += vol
    total = sum(prof)
    if total <= 0:
        return None
    poc = max(range(bins), key=lambda i: prof[i])
    # 价值区：从 POC 向两侧扩，直到累计 70%
    left = right = poc
    acc = prof[poc]
    while acc < total * 0.7 and (left > 0 or right < bins - 1):
        take_l = prof[left - 1] if left > 0 else -1.0
        take_r = prof[right + 1] if right < bins - 1 else -1.0
        if take_r >= take_l:
            right += 1
            acc += prof[right]
        else:
            left -= 1
            acc += prof[left]
    return {
        "poc_price": _r(lo + step * (poc + 0.5)),
        "poc_volume_pct": _r(prof[poc] / total * 100, 2),
        "vah": _r(lo + step * (right + 1)),
        "val": _r(lo + step * left),
        "range_low": _r(lo), "range_high": _r(hi),
        "bins": bins, "lookback_bars": len(window),
    }


# ---------------------------------------------------------------- 结构位
def swing(series, lookback=50):
    """最近 lookback 根的最高/最低（含时间戳）。"""
    window = series[-lookback:] if len(series) > lookback else series
    if not window:
        return None
    hi = max(window, key=lambda x: x["h"])
    lo = min(window, key=lambda x: x["l"])
    return {"high": _r(hi["h"]), "high_ts": hi["ts"],
            "low": _r(lo["l"]), "low_ts": lo["ts"],
            "lookback_bars": len(window)}


def swing_levels(series, left=2, right=2, lookback=200):
    """分形摆动点：左右各 left/right 根都不超过它才算摆动点。"""
    window = series[-lookback:] if len(series) > lookback else series
    highs, lows = [], []
    for i in range(left, len(window) - right):
        h, l = window[i]["h"], window[i]["l"]
        if all(h >= window[j]["h"] for j in range(i - left, i + right + 1)):
            highs.append({"price": _r(h), "ts": window[i]["ts"]})
        if all(l <= window[j]["l"] for j in range(i - left, i + right + 1)):
            lows.append({"price": _r(l), "ts": window[i]["ts"]})
    return {"highs": highs, "lows": lows}


def sr_zones(series, price, lookback=200, n=3):
    """离现价最近的 n 个阻力/支撑（来自分形摆动点）。"""
    sw = swing_levels(series, lookback=lookback)
    above = sorted([p for p in sw["highs"] if p["price"] > price],
                   key=lambda x: x["price"])[:n]
    below = sorted([p for p in sw["lows"] if p["price"] < price],
                   key=lambda x: -x["price"])[:n]
    return {"resistance": above, "support": below}


def fib_levels(series, lookback=100):
    """斐波那契回撤位：基于最近 lookback 根的摆动高低。"""
    window = series[-lookback:] if len(series) > lookback else series
    if not window:
        return None
    hi = max(r["h"] for r in window)
    lo = min(r["l"] for r in window)
    rng = hi - lo
    if rng <= 0:
        return None
    return {
        "high": _r(hi), "low": _r(lo),
        "levels": {("%.1f%%" % p): _r(hi - rng * p / 100)
                   for p in (23.6, 38.2, 50.0, 61.8, 78.6)},
        "ext": {"127.2%": _r(hi + rng * 0.272), "161.8%": _r(hi + rng * 0.618)},
        "lookback_bars": len(window),
    }


def prev_day_levels(series):
    """上一交易日的 高/低/收（按 UTC 日切）。

    周期是 1d 时就是上一根；是 1h/4h 时聚合成自然日。序列跨不满两个 UTC 日返回 None。
    """
    if not series:
        return None
    days = {}
    for r in series:
        if r["ts"] is None:
            return None
        days.setdefault(r["ts"] // 86400000, []).append(r)
    keys = sorted(days)
    if len(keys) < 2:
        return None
    prev = days[keys[-2]]
    return {
        "date_ms": keys[-2] * 86400000,
        "high": _r(max(r["h"] for r in prev)),
        "low": _r(min(r["l"] for r in prev)),
        "close": _r(prev[-1]["c"]),
    }


def gap(series, n=20):
    """跳空：最近 n 根里开盘与前收的最大偏离。"""
    if len(series) < n + 1:
        return None
    gaps = []
    for i in range(len(series) - n, len(series)):
        pc = series[i - 1]["c"]
        if pc:
            gaps.append({"ts": series[i]["ts"],
                         "gap_pct": _r((series[i]["o"] - pc) / pc * 100, 4)})
    if not gaps:
        return None
    mx = max(gaps, key=lambda x: abs(x["gap_pct"]))
    return {"max_abs_gap_pct": mx["gap_pct"], "max_gap_ts": mx["ts"],
            "recent": gaps}


# ---------------------------------------------------------------- 聚合
_TF_HOURS = {"1m": 1 / 60, "3m": 3 / 60, "5m": 5 / 60, "15m": 0.25, "30m": 0.5,
             "1h": 1, "2h": 2, "4h": 4, "6h": 6, "8h": 8, "12h": 12,
             "1d": 24, "2d": 48, "3d": 72, "1w": 168, "1M": 730}

GROUPS = ("trend", "momentum", "volatility", "volume", "levels")


def annualization_bars(timeframe):
    """一年有多少根该周期的 bar（按 365 天日历）。"""
    hours = _TF_HOURS.get(timeframe)
    if not hours:
        return None
    return int(round(365 * 24 / hours))


def _r(x, n=8):
    return None if x is None else round(x, n)


def compute(series, timeframe="1h", groups=None, lookback=200, profile_bins=20):
    """把所有指标算成一个字典。所有子项在数据不足时返回 None，绝不抛异常。"""
    if not series:
        return {"error": "no_bars_bypassed_all_filters"}
    groups = _norm_groups(groups)
    closes = [r["c"] for r in series]
    close = closes[-1]
    ann_bars = annualization_bars(timeframe)

    out = {
        "bars_used": len(series),
        "first_ts": series[0]["ts"],
        "last_ts": series[-1]["ts"],
        "close": _r(close),
        "last_bar_closed": series[-1]["closed"],
        "timeframe": timeframe,
        # 哪些指标算得出来：None 是「数据不够」不是「算出来是 0」。
        "warmup": {
            "ema20": len(series) >= 20, "ema50": len(series) >= 50,
            "ema200": len(series) >= 200, "adx14": len(series) >= 28,
            "macd": len(series) >= 35, "bollinger20": len(series) >= 20,
            "rsi14": len(series) >= 15, "atr14": len(series) >= 15,
            "vwap50": len(series) >= 50, "volume20": len(series) >= 21,
        },
        # 哪些指标的种子还没脱开。EMA 要 3n 根才收敛；只有 n 根时值等于 SMA(n)，
        # 那是定义的精确值但不是「稳定的 EMA200」。实测 XSOXL 现货日线只有 130 根，
        # EMA200 根本算不出来；而 1h 的 299 根能算出但只到 1.5n，属于临界。
        "converged": {
            "ema20": len(series) >= 60, "ema50": len(series) >= 150,
            "ema200": len(series) >= 600, "macd": len(series) >= 105,
        },
    }

    if "trend" in groups:
        ema20, ema50, ema200 = ema(closes, 20), ema(closes, 50), ema(closes, 200)
        out["trend"] = {
            "ema20": _r(ema20), "ema50": _r(ema50), "ema200": _r(ema200),
            "above_ema20": None if ema20 is None else close > ema20,
            "above_ema50": None if ema50 is None else close > ema50,
            "above_ema200": None if ema200 is None else close > ema200,
            "vs_ema200_pct": _r((close / ema200 - 1) * 100, 4) if ema200 else None,
            "ema_stack": _ema_stack(ema20, ema50, ema200),
            "adx14": adx(series, 14),
        }

    if "momentum" in groups:
        out["momentum"] = {"rsi14": rsi(series, 14), "macd": macd(series)}

    if "volatility" in groups:
        a = atr(series, 14)
        out["volatility"] = {
            "atr14": _r(a),
            "atr_pct": _r(atr_pct(series, 14), 4),
            # 3 倍杠杆产品：1 ATR 的日内波动等于 3 ATR 的净值波动，
            # 这个数直接决定仓位上限，别用固定百分比代替。
            "atr_pctile": _r(atr_percentile(series, 14, lookback), 2),
            "bollinger20": bollinger(series, 20, 2.0),
            "bandwidth_pctile": _r(bollinger_bandwidth_percentile(series, 20, 2.0, lookback), 2),
            "realized_vol": realized_vol(series, min(20, max(2, len(series) - 1)), ann_bars),
            "annualization_note": ("按 365 天日历年化。股票底层资产（XSOXL/XSOXS）"
                                   "的波动集中在美股 RTH，日历口径会低估约 2.3 倍。"),
        }

    if "volume" in groups:
        out["volume"] = {
            "vol20": volume_stats(series, 20),
            "vwap50": vwap(series, 50),
            "profile": volume_profile(series, profile_bins, lookback),
        }

    if "levels" in groups:
        out["levels"] = {
            "swing50": swing(series, 50),
            "sr_zones": sr_zones(series, close, lookback),
            "fib": fib_levels(series, 100),
            "prev_day": prev_day_levels(series),
            "gap": gap(series, 20),
        }

    out["notes"] = _notes(out, close)
    return out


def _norm_groups(groups):
    if not groups:
        return set(GROUPS)
    if isinstance(groups, str):
        groups = [groups]
    picked = set()
    for g in groups:
        g = (g or "").strip().lower()
        if g == "all":
            return set(GROUPS)
        if g in GROUPS:
            picked.add(g)
    return picked or set(GROUPS)


def _ema_stack(e20, e50, e200):
    """均线排列。只描述排列，不判多空。"""
    if e20 is None or e50 is None:
        return None
    if e200 is None:
        return "up_short" if e20 > e50 else "down_short"
    if e20 > e50 > e200:
        return "bull_stack"
    if e20 < e50 < e200:
        return "bear_stack"
    return "tangled"


def _notes(out, close):
    """把读数翻成不带方向的句子。只陈述位置与状态，不给买卖建议。"""
    notes = []
    t = out.get("trend") or {}
    if t.get("vs_ema200_pct") is not None:
        side = "上方" if t["vs_ema200_pct"] >= 0 else "下方"
        notes.append("收盘价在 EMA200 %s %.2f%%" % (side, abs(t["vs_ema200_pct"])))
    if t.get("ema_stack"):
        notes.append("均线排列：%s" % t["ema_stack"])
    adx14 = t.get("adx14")
    if adx14:
        notes.append("ADX %.1f（%s），%s 主导" %
                     (adx14["adx"], adx14["state"],
                      "DI+" if adx14["dir"] == "up" else "DI-"))
    v = out.get("volatility") or {}
    if v.get("atr_pct") is not None:
        pctile = v.get("atr_pctile")
        tail = "，历史分位 %.0f/100" % pctile if pctile is not None else ""
        notes.append("ATR14 = 价格的 %.2f%%%s" % (v["atr_pct"], tail))
    if v.get("bandwidth_pctile") is not None:
        notes.append("布林带宽分位 %.0f/100" % v["bandwidth_pctile"])
    m = out.get("momentum") or {}
    if m.get("rsi14") is not None:
        notes.append("RSI14 %.1f" % m["rsi14"])
    if m.get("macd") and m["macd"].get("cross") != "none":
        notes.append("MACD %s 交叉" % m["macd"]["cross"])
    vol = out.get("volume") or {}
    if vol.get("vol20"):
        notes.append("量能 %s（%.2f 倍 20 根均量）" %
                     (vol["vol20"]["state"], vol["vol20"]["ratio"] or 0))
    return notes
