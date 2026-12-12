# -*- coding: utf-8 -*-
"""交易所适配层：每个函数只做「取原始 JSON + 折算成统一口径」，不做业务判断。

四条实测得出的硬规则（改代码前必读，每条都有实测样本）：

1. **OKX 合约的 size 单位是"张"**，不是币。盘口 `sz`、成交量 `vol24h`、K 线 `vol` 都是张数。
   现货的 `sz`/`vol` 直接是币数。混用会让深度/滑点差 1000 倍（DOGE 的 ctVal 就是 1000）。

2. **OKX 有正向(linear)与反向(inverse)两种合约**：
   linear 的 `ctValCcy` 是币（1 张 = ctVal 个币）；inverse 的 `ctValCcy` 是 USD
   （1 张 = ctVal 美元名义，BTC-USD-SWAP = 100 USD/张），折币数还要除以价格。
   本工具所有 size 统一折成**币数**，并用 `size_unit` 字段标明原始口径。

3. **OKX 的 `volCcy` 是"币数"，`volCcyQuote` 是"计价金额"**，两者在合约与现货下都成立：
   - 现货 K 线：vol=币, volCcy=计价, volCcyQuote=计价
   - 正向 K 线：vol=张, volCcy=币, volCcyQuote=计价
   - 反向 K 线：vol=张, volCcy=币, volCcyQuote=USD
   24h 行情的 `volCcy24h` 同理是币数（contracts 市场）。
   所以**取币数成交量直接用 volCcy，不要自己乘 ctVal**（OKX 已按均价折好，更准）。

4. **币安现货与合约的 24h 行情都没有 bid/ask**，必须另拉 `ticker/bookTicker` 合并。
"""
from datetime import datetime, timezone
import math
import re
import threading
import time

from . import errors
from .symbols import to_ccxt_symbol
from .transport import request_json

BINANCE_SPOT = "https://api.binance.com"
BINANCE_FUT = "https://fapi.binance.com"
BINANCE_COINM = "https://dapi.binance.com"
BINANCE_WEB = "https://www.binance.com"
OKX = "https://www.okx.com"

MAX_PAGINATED_KLINES = 5000
MAX_PAGINATED_FUNDING = 5000
MAX_PAGINATED_OI = 2000
MAX_PAGES = 50

# 缓存时长（秒）：行情短、目录长。OKX rubik 系列限频最紧，给最长缓存。
TTL_TICKER = 2.0
TTL_BOOK = 1.0
TTL_CATALOG = 300.0
TTL_FUNDING = 5.0
TTL_RATIO = 30.0
TTL_TIERS = 3600.0
TTL_KLINE_OPEN = 2.0

FUNDING_INTERVAL_H = 8.0  # 两所永续默认 8 小时；币安可用 fundingInfo 覆盖


# ---------------------------------------------------------------- 通用小工具
def _f(x, default=None):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _i(x, default=None):
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def _ms_to_iso(ms):
    if not ms:
        return None
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(ms) / 1000.0))
    except (ValueError, OSError):
        return None


def _now_ms():
    return int(time.time() * 1000)


def _round(x, n=8):
    return None if x is None else round(x, n)


def parse_time_ms(val):
    """把 epoch ms/s 或 ISO8601 字符串解析为 UTC epoch ms。"""
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        raise errors.bad_argument("时间参数不能是布尔值: %r" % (val,))
    if isinstance(val, (int, float)):
        v = float(val)
        if not math.isfinite(v) or v < 0:
            raise errors.bad_argument("时间参数非法: %r" % (val,))
        return int(v * 1000) if v < 1e11 else int(v)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            v = float(s)
            if not math.isfinite(v) or v < 0:
                raise errors.bad_argument("时间参数非法: %r" % (val,))
            return int(v * 1000) if v < 1e11 else int(v)
        except ValueError:
            pass
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            raise errors.bad_argument(
                "无法解析时间: %r" % (val,),
                hint="支持 epoch ms（如 1700000000000）或 ISO8601（如 2026-11-01T00:00:00Z）。",
            )
    raise errors.bad_argument("不支持的时间类型: %r" % (type(val).__name__,))


def _is_coinm(inst):
    return inst["exchange"] == "binance" and inst["market_type"] == "futures" and bool(inst.get("is_inverse"))


def _okx_inst_type(inst):
    if inst["market_type"] == "spot":
        return "SPOT"
    ct = (inst.get("contract_type") or "").upper()
    if ct.endswith("FUTURES"):
        return "FUTURES"
    return "SWAP"


def _is_perpetual(inst):
    ct = (inst.get("contract_type") or "").upper()
    return ct in ("", "PERPETUAL", "TRADIFI_PERPETUAL", "SWAP", "INVERSE_SWAP")


def size_to_base(size, inst, price=None):
    """把「交易所口径的 size」折成币数。反向合约需要价格，没价格就返回 None 而不是猜。"""
    if size is None:
        return None
    if inst["market_type"] == "spot":
        return size
    ct = inst["contract_value"]
    if inst.get("is_inverse"):
        if not price:
            return None
        return size * ct / price
    return size * ct


def size_unit(inst):
    """说明该标的的 size 原始口径，避免调用方按币数误读。

    重要：**币安 U 本位合约的数量单位就是币**（没有"张"的概念），
    而币安币本位（COIN-M）与 OKX 合约才是"张"。这个差异是最容易被 ccxt 之类库抹平、然后算错的点。
    """
    if inst["market_type"] == "spot":
        return "base"
    if inst["exchange"] == "binance" and not inst.get("is_inverse"):
        return "base"
    ccy = inst.get("contract_value_ccy") or ""
    return "contracts(1=%s %s)" % (_f(inst["contract_value"]), ccy)


def okx_check(payload, action):
    """OKX 用 200 + code!=0 表示业务错误，必须显式检查，否则会把错误当数据。"""
    if not isinstance(payload, dict):
        raise errors.upstream("okx", "%s 返回结构异常" % (action,), body=str(payload)[:200])
    code = str(payload.get("code", "0"))
    if code not in ("0", ""):
        msg = payload.get("msg") or payload.get("error_message") or "unknown"
        raise errors.upstream(
            "okx",
            "%s 失败: %s (code=%s)" % (action, str(msg)[:160], code),
            hint="OKX 常见原因：周期枚举不对（合约用 1H 不是 1h）、instId 不存在、或限频 50011。",
        )
    return payload.get("data") or []


# ---------------------------------------------------------------- 标的目录
def _binance_spot_catalog():
    payload = request_json("binance", BINANCE_SPOT + "/api/v3/exchangeInfo",
                           ttl=TTL_CATALOG, timeout=40)
    out = {}
    for s in payload.get("symbols", []):
        if s.get("status") != "TRADING" or s.get("isSpotTradingAllowed") is False:
            continue
        filters = {f.get("filterType"): f for f in s.get("filters", [])}
        pf, lf = filters.get("PRICE_FILTER", {}), filters.get("LOT_SIZE", {})
        nf = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
        base, quote = s.get("baseAsset", ""), s.get("quoteAsset", "")
        sym_str = "%s/%s" % (base, quote)
        out[s["symbol"]] = {
            "exchange": "binance", "market_type": "spot",
            "symbol": sym_str, "ccxt_symbol": sym_str, "native_symbol": s["symbol"],
            "base": base, "quote": quote, "status": s.get("status"),
            "contract_type": None, "settle": None, "is_inverse": False,
            "tick_size": _f(pf.get("tickSize")), "step_size": _f(lf.get("stepSize")),
            "min_qty": _f(lf.get("minQty")), "max_qty": _f(lf.get("maxQty")),
            "min_notional": _f(nf.get("minNotional")),
            "contract_value": 1.0, "contract_value_ccy": base, "max_leverage": None,
        }
    return out


def _binance_coinm_catalog():
    payload = request_json("binance", BINANCE_COINM + "/dapi/v1/exchangeInfo",
                           ttl=TTL_CATALOG, timeout=30)
    out = {}
    for s in payload.get("symbols", []):
        status = s.get("contractStatus") or s.get("status")
        if status != "TRADING":
            continue
        filters = {f.get("filterType"): f for f in s.get("filters", [])}
        pf, lf = filters.get("PRICE_FILTER", {}), filters.get("LOT_SIZE", {})
        nf = filters.get("MIN_NOTIONAL", {})
        base, quote = s.get("baseAsset", ""), s.get("quoteAsset", "")
        margin = s.get("marginAsset", base)
        ct_val = _f(s.get("contractSize"), 100.0) or 100.0
        m_exp = re.search(r"_(\d{6})$", s["symbol"])
        sym_str = "%s/%s:%s-%s" % (base, quote, margin, m_exp.group(1)) if m_exp else "%s/%s:%s" % (base, quote, margin)
        out[s["symbol"]] = {
            "exchange": "binance", "market_type": "futures",
            "symbol": sym_str, "ccxt_symbol": sym_str, "native_symbol": s["symbol"],
            "pair": s.get("pair") or (base + quote),
            "base": base, "quote": quote, "status": status,
            "contract_type": s.get("contractType"), "settle": margin, "is_inverse": True,
            "tick_size": _f(pf.get("tickSize")), "step_size": _f(lf.get("stepSize")),
            "min_qty": _f(lf.get("minQty")), "max_qty": _f(lf.get("maxQty")),
            "min_notional": _f(nf.get("notional")),
            "contract_value": ct_val, "contract_value_ccy": quote, "max_leverage": None,
        }
    return out


def _binance_futures_catalog():
    payload = request_json("binance", BINANCE_FUT + "/fapi/v1/exchangeInfo",
                           ttl=TTL_CATALOG, timeout=30)
    out = {}
    for s in payload.get("symbols", []):
        if s.get("status") != "TRADING":
            continue
        filters = {f.get("filterType"): f for f in s.get("filters", [])}
        pf, lf = filters.get("PRICE_FILTER", {}), filters.get("LOT_SIZE", {})
        nf = filters.get("MIN_NOTIONAL", {})
        base, quote = s.get("baseAsset", ""), s.get("quoteAsset", "")
        margin = s.get("marginAsset", quote)
        m_exp = re.search(r"_(\d{6})$", s["symbol"])
        sym_str = "%s/%s:%s-%s" % (base, quote, margin, m_exp.group(1)) if m_exp else "%s/%s:%s" % (base, quote, margin)
        out[s["symbol"]] = {
            "exchange": "binance", "market_type": "futures",
            "symbol": sym_str, "ccxt_symbol": sym_str, "native_symbol": s["symbol"],
            "base": base, "quote": quote, "status": s.get("status"),
            "contract_type": s.get("contractType"), "settle": margin, "is_inverse": False,
            "tick_size": _f(pf.get("tickSize")), "step_size": _f(lf.get("stepSize")),
            "min_qty": _f(lf.get("minQty")), "max_qty": _f(lf.get("maxQty")),
            "min_notional": _f(nf.get("notional")),
            "contract_value": 1.0, "contract_value_ccy": base, "max_leverage": None,
        }
    try:
        out.update(_binance_coinm_catalog())
    except errors.ExDataError:
        pass
    return out


def _okx_catalog(market_type):
    inst_types = ["SPOT"] if market_type == "spot" else ["SWAP", "FUTURES"]
    out = {}
    for idx, inst_type in enumerate(inst_types):
        try:
            data = okx_check(
                request_json("okx", OKX + "/api/v5/public/instruments",
                             params={"instType": inst_type}, ttl=TTL_CATALOG, timeout=30),
                "取 %s 标的目录" % (inst_type,),
            )
        except errors.ExDataError:
            if idx == 0:
                raise
            continue
        for s in data:
            if s.get("state") not in ("live", "rebase"):
                continue
            row_type = (s.get("instType") or inst_type).upper()
            if row_type != inst_type:
                continue
            inst_id = s.get("instId", "")
            is_contract = row_type != "SPOT"
            ct_val = (_f(s.get("ctVal"), 1.0) or 1.0) if is_contract else 1.0
            ct_ccy = (s.get("ctValCcy") or "") if is_contract else ""
            if is_contract:
                family = s.get("instFamily") or "-".join(inst_id.split("-")[:2])
                parts = family.split("-")
                base = parts[0] if parts else ""
                quote = parts[1] if len(parts) > 1 else ""
                is_inverse = (s.get("ctType") == "inverse")
                if row_type == "FUTURES":
                    ctype = "INVERSE_FUTURES" if is_inverse else "FUTURES"
                else:
                    ctype = "INVERSE_SWAP" if is_inverse else "SWAP"
            else:
                base, quote, is_inverse, ctype = s.get("baseCcy", ""), s.get("quoteCcy", ""), False, None
            entry = {
                "exchange": "okx",
                "market_type": "futures" if is_contract else "spot",
                "symbol": inst_id, "native_symbol": inst_id,
                "base": base, "quote": quote, "status": s.get("state"),
                "contract_type": ctype,
                "settle": s.get("settleCcy") if is_contract else None,
                "is_inverse": is_inverse,
                "tick_size": _f(s.get("tickSz")), "step_size": _f(s.get("lotSz")),
                "min_qty": _f(s.get("minSz")), "max_qty": _f(s.get("maxLmtSz")),
                "min_notional": None,
                "contract_value": ct_val, "contract_value_ccy": ct_ccy,
                "max_leverage": _f(s.get("lever")) if is_contract else None,
            }
            entry["ccxt_symbol"] = to_ccxt_symbol(entry)
            out[inst_id] = entry
    return out


_CATALOG_CACHE = {}
_CATALOG_LOCK = threading.Lock()


def catalog(exchange, market_type):
    """进程内缓存，避免重复解析大目录（币安现货 exchangeInfo 有 3751 个标的）。"""
    key = (exchange, market_type)
    with _CATALOG_LOCK:
        hit = _CATALOG_CACHE.get(key)
        if hit is not None and time.monotonic() - hit[0] < 30:
            return hit[1]
    if exchange == "binance":
        data = _binance_spot_catalog() if market_type == "spot" else _binance_futures_catalog()
    else:
        data = _okx_catalog(market_type)
    with _CATALOG_LOCK:
        _CATALOG_CACHE[key] = (time.monotonic(), data)
    return data


def find_instrument(exchange, market_type, symbol):
    """在真实目录里定位标的。**绝不靠字符串猜测，绝不静默换成另一个币。**

    旧实现有个危险的兜底：解析出的 base 在目录里只有一个标的时直接返回它。
    实测后果：`ARBUSD` 被拆成 base=AR（因为 TUSD/BUSD 优先匹配），而 AR 恰好只有一个标的，
    于是"ARB"查询静默返回了 AR 的规格与行情，两者价格差 20 倍。
    现在：所有拆分候选逐一用目录验证，全部失败就报错并给出真实候选，让调用方自己选。
    """
    from . import symbols as _sym

    cat = catalog(exchange, market_type)
    raw = symbol.upper()

    # 1) 原生代码直接命中（最确定）
    if raw in cat:
        return cat[raw]

    # 2) 逐个候选拆分去目录核对（顺序：长 quote 优先，即更具体的先试）
    matches = []
    for base, quote in _sym.split_candidates(raw):
        native = base + quote if exchange == "binance" else None
        # 币安：原生码 = base+quote
        if exchange == "binance" and native in cat:
            matches.append(cat[native])
            continue
        # 两家：按 base/quote 字段核对（覆盖 OKX 的 BTC-USDT-SWAP 与带连字符写法）
        for inst in cat.values():
            if inst["base"].upper() == base and inst["quote"].upper() == quote:
                if inst not in matches:
                    matches.append(inst)

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        # 同一 base/quote 有多个合约类型（如期现与季度）时，优先永续
        perps = [m for m in matches if (m.get("contract_type") or "").upper() in
                 ("PERPETUAL", "TRADIFI_PERPETUAL", "SWAP")]
        if len(perps) == 1:
            return perps[0]
        opts = ", ".join(sorted(m["symbol"] for m in matches)[:10])
        raise errors.bad_argument(
            "%r 在 %s %s 匹配到多个标的，无法确定" % (symbol, exchange, market_type),
            hint="请写完整交易对：%s" % (opts,),
            candidates=sorted(m["symbol"] for m in matches),
        )

    # 3) 没有任何候选命中：报错 + 同 base 的真实候选（帮 agent 自我纠正，而不是替它决定）
    want_base = _sym.split_candidates(raw)
    base_guess = want_base[0][0] if want_base else raw
    same_base = sorted({v["symbol"] for v in cat.values() if v["base"].upper() == base_guess})
    if same_base:
        raise errors.not_found(
            "%s 在 %s %s 不存在（但 %s 有同 base 标的）" % (symbol, exchange, market_type, base_guess),
            hint="你是想查这些之一吗：%s" % (", ".join(same_base[:10]),),
            candidates=same_base[:10],
        )
    # 4) 币安季度/交割合约（BTCUSDT_261225）与永续共用展示符号，
    #    旧版无法单独寻址；这里支持用原生代码精确命中。
    if exchange == "binance" and re.match(r"^[A-Z0-9]+_\d{6}$", raw):
        raise errors.not_found(
            "%s 未在币安合约目录找到" % (symbol,),
            hint="交割后缀格式是 BASEQUOTE_YYMMDD，如 BTCUSDT_261225；"
                 "用 ex_list_instruments(contract_type='CURRENT_QUARTER') 查当前在架的。",
        )
    raise errors.not_found(
        "%s 未在 %s %s 找到" % (symbol, exchange, market_type),
        hint="先用 ex_list_instruments 搜索确认该标的是否已上线；"
             "注意币安与 OKX 的计价资产不同（如 USDC vs USDT）。",
    )


# ---------------------------------------------------------------- 24h 行情
def _binance_tickers_group(instruments, spot, coinm):
    if spot:
        base_url, path, book_path = BINANCE_SPOT, "/api/v3/ticker/24hr", "/api/v3/ticker/bookTicker"
    elif coinm:
        base_url, path, book_path = BINANCE_COINM, "/dapi/v1/ticker/24hr", "/dapi/v1/ticker/bookTicker"
    else:
        base_url, path, book_path = BINANCE_FUT, "/fapi/v1/ticker/24hr", "/fapi/v1/ticker/bookTicker"

    symbols = sorted({i["native_symbol"] for i in instruments})
    # 标的数一多，symbols 参数会把 URL 撑爆（实测 700+ 个直接 HTTP 414）；dapi 不支持 symbols 数组参数。
    if coinm or len(symbols) > 100:
        params = None
    else:
        params = {"symbols": "[" + ",".join('"%s"' % s for s in symbols) + "]"}
    rows = request_json("binance", base_url + path, params=params, ttl=TTL_TICKER, timeout=20)
    if isinstance(rows, dict):
        rows = [rows]
    wanted = set(symbols)
    by_native = {r.get("symbol"): r for r in rows if r.get("symbol") in wanted}

    book = {}
    try:
        brows = request_json("binance", base_url + book_path, params=params, ttl=TTL_BOOK,
                             timeout=20)
        if isinstance(brows, dict):
            brows = [brows]
        book = {r.get("symbol"): r for r in brows if r.get("symbol") in wanted}
    except errors.ExDataError:
        book = {}  # 盘口只作增强，拿不到不影响主行情

    out = {}
    for inst in instruments:
        native = inst["native_symbol"]
        r = by_native.get(native)
        if not r:
            continue
        b = book.get(native, {})
        bid_p, ask_p = _f(b.get("bidPrice")), _f(b.get("askPrice"))
        if coinm:
            base_vol = _f(r.get("baseVolume"))
            contracts_vol = _f(r.get("volume"))
            quote_vol = (contracts_vol * inst["contract_value"]) if contracts_vol is not None else None
            bid_qty = size_to_base(_f(b.get("bidQty")), inst, bid_p)
            ask_qty = size_to_base(_f(b.get("askQty")), inst, ask_p)
        else:
            base_vol = _f(r.get("volume"))
            quote_vol = _f(r.get("quoteVolume"))
            bid_qty = _f(b.get("bidQty"))
            ask_qty = _f(b.get("askQty"))
        out[native] = {
            "symbol": inst["symbol"], "native_symbol": native,
            # 币安季度/永续共用展示符号，必须带 contract_type 才能分辨
            "contract_type": inst.get("contract_type"),
            "market_type": inst["market_type"],
            "last": _f(r.get("lastPrice")),
            "bid": bid_p, "ask": ask_p,
            "bid_qty": _round(bid_qty, 10) if coinm else bid_qty,
            "ask_qty": _round(ask_qty, 10) if coinm else ask_qty,
            "open_24h": _f(r.get("openPrice")),
            "high_24h": _f(r.get("highPrice")), "low_24h": _f(r.get("lowPrice")),
            "change_pct_24h": _f(r.get("priceChangePercent")),
            "base_volume_24h": base_vol,
            "quote_volume_24h": quote_vol,
            "mark_price": None, "index_price": None,
            "funding_rate": None, "next_funding_time": None,
            "size_unit": "base" if coinm else size_unit(inst),
            "ts": _i(r.get("closeTime")),
        }
    return out


def _binance_tickers(instruments):
    groups = {}
    for inst in instruments:
        key = (inst["market_type"] == "spot", _is_coinm(inst))
        groups.setdefault(key, []).append(inst)
    out = {}
    for (spot, coinm), grp in groups.items():
        out.update(_binance_tickers_group(grp, spot, coinm))
    return out


def _okx_tickers(instruments, include_funding=True):
    by_itype = {}
    for inst in instruments:
        by_itype.setdefault(_okx_inst_type(inst), []).append(inst)
    by_id = {}
    for inst_type in by_itype:
        rows = okx_check(
            request_json("okx", OKX + "/api/v5/market/tickers", params={"instType": inst_type},
                         ttl=TTL_TICKER, timeout=20),
            "取 %s 行情" % (inst_type,),
        )
        for r in rows:
            by_id[r.get("instId")] = r
    out = {}
    for inst in instruments:
        mtype = inst["market_type"]
        r = by_id.get(inst["native_symbol"])
        if not r:
            continue
        last, open24 = _f(r.get("last")), _f(r.get("open24h"))
        ct = inst["contract_value"]
        is_contract = mtype != "spot"
        # 币数成交量：合约取 volCcy24h（OKX 已按均价折好），现货取 vol24h
        base_vol = _f(r.get("volCcy24h")) if is_contract else _f(r.get("vol24h"))
        # 买卖一档的量：交易所给的是"张"（合约）或"币"（现货），**必须折成币**
        # ——否则同一行里 base_volume_24h 是币、bid_qty 是张，agent 按一个 size_unit 读会差 ctVal 倍。
        bid_qty = size_to_base(_f(r.get("bidSz")), inst, _f(r.get("bidPx")))
        ask_qty = size_to_base(_f(r.get("askSz")), inst, _f(r.get("askPx")))
        out[inst["native_symbol"]] = {
            "symbol": inst["symbol"], "native_symbol": inst["native_symbol"],
            "contract_type": inst.get("contract_type"),
            "market_type": mtype,
            "last": last,
            "bid": _f(r.get("bidPx")), "ask": _f(r.get("askPx")),
            "bid_qty": _round(bid_qty, 10), "ask_qty": _round(ask_qty, 10),
            "open_24h": open24,
            "high_24h": _f(r.get("high24h")), "low_24h": _f(r.get("low24h")),
            "change_pct_24h": _round((last / open24 - 1) * 100, 4) if (last and open24) else None,
            "base_volume_24h": base_vol,
            # 金额成交量：现货与正向用 volCcyQuote 口径现算；反向的 vol24h×ctVal 就是 USD 名义
            "quote_volume_24h": (_f(r.get("vol24h")) * ct) if inst.get("is_inverse")
            else (base_vol * last if (base_vol is not None and last) else None),
            "mark_price": None, "index_price": None,
            "funding_rate": None, "next_funding_time": None,
            # 这里所有 size 字段都已折成币数，单位统一为 base
            "size_unit": "base",
            "ts": _i(r.get("ts")),
        }
    return out


def tickers(exchange, instruments):
    if not instruments:
        return {}
    return _binance_tickers(instruments) if exchange == "binance" else _okx_tickers(instruments)


def binance_futures_extras(instruments):
    """合约特有：mark/index 价、资金费率、下次结算。币安这两项都在 premiumIndex 一个端点里。"""
    out = {}
    linear = [i for i in instruments if not _is_coinm(i)]
    coinm = [i for i in instruments if _is_coinm(i)]
    prem_by = {}
    if linear:
        prem = request_json("binance", BINANCE_FUT + "/fapi/v1/premiumIndex", ttl=TTL_FUNDING,
                            timeout=20)
        if isinstance(prem, list):
            for r in prem:
                prem_by[r.get("symbol")] = r
    if coinm:
        prem_d = request_json("binance", BINANCE_COINM + "/dapi/v1/premiumIndex", ttl=TTL_FUNDING,
                              timeout=20)
        if isinstance(prem_d, list):
            for r in prem_d:
                prem_by[r.get("symbol")] = r
    for inst in instruments:
        p = prem_by.get(inst["native_symbol"])
        if not p:
            continue
        out[inst["native_symbol"]] = {
            "mark_price": _f(p.get("markPrice")),
            "index_price": _f(p.get("indexPrice")),
            "funding_rate": _f(p.get("lastFundingRate")),
            "next_funding_time": _i(p.get("nextFundingTime")),
        }
    return out


def okx_futures_extras(instruments):
    """OKX 的标记价格与资金费率是两个端点：markPx 全量一次拿，资金费率逐个补（失败不拖垮整批）。"""
    out = {}
    itypes = sorted({_okx_inst_type(i) for i in instruments})
    mark_by = {}
    for itype in itypes:
        marks = okx_check(
            request_json("okx", OKX + "/api/v5/public/mark-price", params={"instType": itype},
                         ttl=TTL_FUNDING, timeout=20),
            "取标记价格",
        )
        for r in marks:
            mark_by[r.get("instId")] = _f(r.get("markPx"))
    for inst in instruments:
        rec = {"mark_price": mark_by.get(inst["native_symbol"]), "index_price": None,
               "funding_rate": None, "next_funding_time": None}
        if _okx_inst_type(inst) == "SWAP":
            try:
                fr = okx_check(
                    request_json("okx", OKX + "/api/v5/public/funding-rate",
                                 params={"instId": inst["native_symbol"]}, ttl=TTL_FUNDING, timeout=15),
                    "取资金费率",
                )
                if fr:
                    rec["funding_rate"] = _f(fr[0].get("fundingRate"))
                    rec["next_funding_time"] = _i(fr[0].get("fundingTime"))
            except errors.ExDataError:
                pass
        out[inst["native_symbol"]] = rec
    return out


# ---------------------------------------------------------------- 盘口
def order_book(inst, limit):
    """返回 {bids, asks}，每档 [价格, 币数, 计价金额]。"""
    if inst["exchange"] == "binance":
        spot = inst["market_type"] == "spot"
        coinm = _is_coinm(inst)
        if spot:
            # 实测服务端在 7500 封顶（传 8000/10000 都只回 7500 档）
            limit = max(1, min(int(limit), 7500))
            url = BINANCE_SPOT + "/api/v3/depth"
        elif coinm:
            allowed = (5, 10, 20, 50, 100, 500, 1000)
            limit = min(int(limit), 1000)
            limit = max(v for v in allowed if v <= limit) if limit >= 5 else 5
            url = BINANCE_COINM + "/dapi/v1/depth"
        else:
            # 实测合约**只接受固定档位**：传 25/30/75/150/200/300/750 全部 HTTP 400
            # （{"code":-4021,"msg":"30 is not valid depth limit"}）。
            # 就近向下取到合法值，而不是把调用整条打挂。
            allowed = (1, 5, 10, 20, 50, 100, 200, 500, 1000)
            limit = min(int(limit), 1000)
            limit = max(v for v in allowed if v <= limit) if limit >= 1 else 5
            url = BINANCE_FUT + "/fapi/v1/depth"
        payload = request_json("binance", url,
                               params={"symbol": inst["native_symbol"], "limit": limit},
                               ttl=TTL_BOOK, timeout=15)
        if coinm:
            bids = [[_f(p[0]), size_to_base(_f(p[1]), inst, _f(p[0]))]
                    for p in payload.get("bids", []) if _f(p[0])]
            asks = [[_f(p[0]), size_to_base(_f(p[1]), inst, _f(p[0]))]
                    for p in payload.get("asks", []) if _f(p[0])]
        else:
            bids = [[_f(p[0]), _f(p[1])] for p in payload.get("bids", []) if _f(p[0])]
            asks = [[_f(p[0]), _f(p[1])] for p in payload.get("asks", []) if _f(p[0])]
    else:
        if limit > 400:
            raise errors.bad_argument(
                "OKX 深度 limit 上限 400", detail={"limit": limit},
                hint="OKX 服务端 sz 最大 400（传 401 报 51000 Parameter sz error）。")
        data = okx_check(
            request_json("okx", OKX + "/api/v5/market/books",
                         params={"instId": inst["native_symbol"], "sz": str(int(limit))},
                         ttl=TTL_BOOK, timeout=15),
            "取盘口",
        )
        if not data:
            raise errors.not_found("盘口为空: %s" % (inst["symbol"],))
        raw = data[0]
        # sz 是张（合约）或币（现货）；乘 ctVal / 除价格统一折成币数
        bids = [[_f(p[0]), size_to_base(_f(p[1]), inst, _f(p[0]))]
                for p in raw.get("bids", []) if _f(p[0])]
        asks = [[_f(p[0]), size_to_base(_f(p[1]), inst, _f(p[0]))]
                for p in raw.get("asks", []) if _f(p[0])]

    for side in (bids, asks):
        for level in side:
            level[1] = _round(level[1], 10)
            level.append(_round(level[0] * (level[1] or 0), 4))
    return {"bids": bids, "asks": asks, "size_unit": "base"}


# ---------------------------------------------------------------- K 线
_OKX_BAR = {"1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m",
            "1h": "1H", "2h": "2H", "4h": "4H", "6h": "6H", "12h": "12H",
            "1d": "1D", "2d": "2D", "3d": "3D", "1w": "1W", "1M": "1M"}
_BINANCE_INTERVAL = {"1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m",
                     "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
                     "1d": "1d", "3d": "3d", "1w": "1w", "1M": "1M"}


def canon_timeframe(tf):
    """把 '1H' / '1h' / '1D' 统一成小写规范写法；'1M' 特指月线（保持大写）。"""
    t = (tf or "1h").strip()
    if t == "1M" or t.lower() == "1mo":
        return "1M"
    return t.lower()


def _parse_binance_kline(r, inst, coinm, now):
    if coinm:
        base_vol = _f(r[7])
        contracts = _f(r[5])
        quote_vol = (contracts * inst["contract_value"]) if contracts is not None else None
    else:
        base_vol = _f(r[5])
        quote_vol = _f(r[7])
    taker_buy_base = _f(r[9]) if len(r) > 9 else None
    taker_buy_quote = _f(r[10]) if len(r) > 10 else None
    return {
        "ts": _i(r[0]), "datetime": _ms_to_iso(r[0]),
        "open": _f(r[1]), "high": _f(r[2]), "low": _f(r[3]), "close": _f(r[4]),
        "base_volume": base_vol, "quote_volume": quote_vol,
        "taker_buy_base_volume": taker_buy_base,
        "taker_buy_quote_volume": taker_buy_quote,
        "trades": _i(r[8]), "closed": (_i(r[6]) or 0) < now,
    }


def _parse_okx_kline(r, inst):
    # 列口径（实测 9 列）：[ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
    if inst["market_type"] == "spot":
        base_vol, quote_vol = _f(r[5]), _f(r[7])
    else:
        base_vol, quote_vol = _f(r[6]), _f(r[7])
    return {
        "ts": _i(r[0]), "datetime": _ms_to_iso(r[0]),
        "open": _f(r[1]), "high": _f(r[2]), "low": _f(r[3]), "close": _f(r[4]),
        "base_volume": _round(base_vol, 10), "quote_volume": _round(quote_vol, 4),
        "trades": None,
        # confirm 第 9 列："1"=已收线，"0"=仍在变动。
        "closed": (str(r[8]) == "1") if len(r) > 8 else None,
    }


def klines(inst, timeframe, limit=200, start_time=None, end_time=None):
    tf = canon_timeframe(timeframe)
    start_ms = parse_time_ms(start_time)
    end_ms = parse_time_ms(end_time)
    if start_ms is not None and end_ms is not None and start_ms > end_ms:
        raise errors.bad_argument("start_time 不能大于 end_time",
                                  detail={"start_time": start_time, "end_time": end_time})
    paginated = (start_ms is not None or end_ms is not None)
    limit = max(1, int(limit))

    if inst["exchange"] == "binance":
        interval = _BINANCE_INTERVAL.get(tf)
        if interval is None:
            raise errors.bad_argument(
                "不支持的周期: %s" % (timeframe,),
                hint="支持 1m/3m/5m/15m/30m/1h/2h/4h/6h/8h/12h/1d/3d/1w/1M")
        spot = inst["market_type"] == "spot"
        coinm = _is_coinm(inst)
        cap = 1000 if spot else 1500
        if not paginated and limit > cap:
            raise errors.bad_argument(
                "币安%s K 线单次上限 %d 根" % ("现货" if spot else "合约", cap),
                detail={"limit": limit}, hint="要更多历史请传 start_time / end_time 翻页。")
        if paginated and limit > MAX_PAGINATED_KLINES:
            raise errors.bad_argument(
                "K 线翻页上限 %d 根" % (MAX_PAGINATED_KLINES,),
                detail={"limit": limit})
        if spot:
            url = BINANCE_SPOT + "/api/v3/klines"
        elif coinm:
            url = BINANCE_COINM + "/dapi/v1/klines"
        else:
            url = BINANCE_FUT + "/fapi/v1/klines"

        now = _now_ms()
        if not paginated:
            rows = request_json("binance", url,
                                params={"symbol": inst["native_symbol"], "interval": interval,
                                        "limit": limit}, ttl=TTL_KLINE_OPEN, timeout=20)
            return [_parse_binance_kline(r, inst, coinm, now) for r in rows]

        by_ts = {}
        if start_ms is not None:
            cursor = start_ms
            for _ in range(MAX_PAGES):
                rem = limit - len(by_ts)
                if rem <= 0:
                    break
                page_lim = min(cap, rem)
                p = {"symbol": inst["native_symbol"], "interval": interval,
                     "startTime": cursor, "limit": page_lim}
                if end_ms is not None:
                    p["endTime"] = end_ms
                rows = request_json("binance", url, params=p, ttl=TTL_KLINE_OPEN, timeout=20)
                if not rows:
                    break
                for r in rows:
                    item = _parse_binance_kline(r, inst, coinm, now)
                    if item["ts"] is not None:
                        by_ts[item["ts"]] = item
                last_ts = _i(rows[-1][0])
                if len(rows) < page_lim or last_ts is None or last_ts < cursor:
                    break
                if end_ms is not None and last_ts >= end_ms:
                    break
                cursor = last_ts + 1
        else:
            cursor = end_ms
            for _ in range(MAX_PAGES):
                rem = limit - len(by_ts)
                if rem <= 0:
                    break
                page_lim = min(cap, rem)
                p = {"symbol": inst["native_symbol"], "interval": interval,
                     "endTime": cursor, "limit": page_lim}
                rows = request_json("binance", url, params=p, ttl=TTL_KLINE_OPEN, timeout=20)
                if not rows:
                    break
                for r in rows:
                    item = _parse_binance_kline(r, inst, coinm, now)
                    if item["ts"] is not None:
                        by_ts[item["ts"]] = item
                first_ts = _i(rows[0][0])
                if len(rows) < page_lim or first_ts is None or first_ts > cursor or first_ts <= 0:
                    break
                cursor = first_ts - 1

        out = [by_ts[k] for k in sorted(by_ts)]
        return out[:limit] if start_ms is not None else out[-limit:]

    bar = _OKX_BAR.get(tf)
    if bar is None:
        raise errors.bad_argument(
            "不支持的周期: %s" % (timeframe,),
            hint="OKX 原生周期枚举区分大小写（1H 不是 1h），本工具已归一；"
                 "支持 1m/3m/5m/15m/30m/1h/2h/4h/6h/12h/1d/2d/3d/1w/1M")
    if not paginated and limit > 300:
        raise errors.bad_argument("OKX K 线单次上限 300 根", detail={"limit": limit},
                                  hint="要更多历史请传 start_time / end_time 翻页。")
    if paginated and limit > MAX_PAGINATED_KLINES:
        raise errors.bad_argument(
            "K 线翻页上限 %d 根" % (MAX_PAGINATED_KLINES,),
            detail={"limit": limit})

    if not paginated:
        data = okx_check(
            request_json("okx", OKX + "/api/v5/market/candles",
                         params={"instId": inst["native_symbol"], "bar": bar, "limit": str(limit)},
                         ttl=TTL_KLINE_OPEN, timeout=20),
            "取 K 线",
        )
        out = [_parse_okx_kline(r, inst) for r in data]
        out.sort(key=lambda x: x["ts"] or 0)
        return out

    _tf_ms = {
        "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
        "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
        "12h": 43_200_000, "1d": 86_400_000, "2d": 172_800_000, "3d": 259_200_000,
        "1w": 604_800_000, "1M": 2_592_000_000,
    }
    by_ts = {}
    after = str(end_ms + 1) if end_ms is not None else None
    use_history = False
    jumped_to_start = False
    for _ in range(MAX_PAGES):
        if start_ms is None and len(by_ts) >= limit:
            break
        endpoint = "/api/v5/market/history-candles" if use_history else "/api/v5/market/candles"
        page_cap = 100 if use_history else 300
        p = {"instId": inst["native_symbol"], "bar": bar, "limit": str(page_cap)}
        if after is not None:
            p["after"] = after
        data = okx_check(request_json("okx", OKX + endpoint, params=p, ttl=TTL_KLINE_OPEN, timeout=20), "取 K 线")
        if not data:
            if not use_history:
                use_history = True
                continue
            break
        oldest_ts = None
        newest_ts = None
        for r in data:
            item = _parse_okx_kline(r, inst)
            ts = item["ts"]
            if ts is None:
                continue
            if oldest_ts is None or ts < oldest_ts:
                oldest_ts = ts
            if newest_ts is None or ts > newest_ts:
                newest_ts = ts
            if start_ms is not None and ts < start_ms:
                continue
            if end_ms is not None and ts > end_ms:
                continue
            by_ts[ts] = item
        if oldest_ts is None:
            break
        if start_ms is not None and oldest_ts <= start_ms:
            break
        # 远期 start_time 保护：若从当前游标反向翻页必然超过 MAX_PAGES 才到 start_ms，
        # 直接按周期跨度跳至 start_ms 附近窗口的 history-candles，避免翻页耗尽返回空列表或错位数据。
        if start_ms is not None and not jumped_to_start and oldest_ts > start_ms:
            if len(data) >= 2 and newest_ts is not None and newest_ts > oldest_ts:
                bar_span = (newest_ts - oldest_ts) / float(len(data) - 1)
            else:
                bar_span = float(_tf_ms.get(tf, 3_600_000))
            gap_bars = (oldest_ts - start_ms) / max(1.0, bar_span)
            if gap_bars > (MAX_PAGES - 2) * 100:
                target_after = int(start_ms + max(limit, 100) * bar_span) + 1
                if end_ms is not None:
                    target_after = min(target_after, end_ms + 1)
                if target_after < oldest_ts:
                    after = str(target_after)
                    use_history = True
                    jumped_to_start = True
                    continue
        if after is not None and str(oldest_ts) == after:
            break
        after = str(oldest_ts)
        if len(data) < page_cap and not use_history:
            use_history = True

    out = [by_ts[k] for k in sorted(by_ts)]
    return out[:limit] if start_ms is not None else out[-limit:]


# ---------------------------------------------------------------- 资金费率
def funding_interval_hours(inst, hint_payload=None):
    """结算间隔小时数。

    两家都不是恒定 8h，必须取真实值：
    - 币安：/fapi/v1/fundingInfo 或 /dapi/v1/fundingInfo 的 fundingIntervalHours（实测有 1h/4h/8h）
    - OKX：没有直接字段，用 fundingTime - prevFundingTime 推断
      （实测 60 个 USDT 永续里 24 个是 4h；硬编码 8h 会让年化正好差一倍）
    """
    if inst["exchange"] == "binance":
        base_url = BINANCE_COINM if _is_coinm(inst) else BINANCE_FUT
        path = "/dapi/v1/fundingInfo" if _is_coinm(inst) else "/fapi/v1/fundingInfo"
        try:
            rows = request_json("binance", base_url + path,
                                ttl=TTL_CATALOG, timeout=15)
            for r in rows:
                if r.get("symbol") == inst["native_symbol"]:
                    return _f(r.get("fundingIntervalHours"), FUNDING_INTERVAL_H) or FUNDING_INTERVAL_H
        except errors.ExDataError:
            pass
        return FUNDING_INTERVAL_H

    # OKX：优先从传入的 funding-rate 响应里推
    if isinstance(hint_payload, dict):
        cur = _i(hint_payload.get("fundingTime"))
        prev = _i(hint_payload.get("prevFundingTime"))
        if cur and prev and cur > prev:
            hours = (cur - prev) / 3_600_000.0
            if 0.5 <= hours <= 24:
                return round(hours, 4)
    # 退一步：从历史相邻两条的间隔推
    try:
        hist = okx_check(
            request_json("okx", OKX + "/api/v5/public/funding-rate-history",
                         params={"instId": inst["native_symbol"], "limit": "3"},
                         ttl=TTL_CATALOG, timeout=15),
            "推断结算间隔",
        )
        if len(hist) >= 2:
            t0, t1 = _i(hist[0].get("fundingTime")), _i(hist[1].get("fundingTime"))
            if t0 and t1 and t0 > t1:
                hours = (t0 - t1) / 3_600_000.0
                if 0.5 <= hours <= 24:
                    return round(hours, 4)
    except errors.ExDataError:
        pass
    return FUNDING_INTERVAL_H


def _require_perpetual(inst):
    if not _is_perpetual(inst):
        raise errors.unsupported(
            "交割合约没有资金费率: %s" % (inst["symbol"],),
            hint="只有永续合约（PERPETUAL / SWAP）有资金费率。",
        )


def funding_current(inst):
    _require_perpetual(inst)
    payload = None
    if inst["exchange"] == "binance":
        base_url = BINANCE_COINM if _is_coinm(inst) else BINANCE_FUT
        path = "/dapi/v1/premiumIndex" if _is_coinm(inst) else "/fapi/v1/premiumIndex"
        p = request_json("binance", base_url + path,
                         params={"symbol": inst["native_symbol"]}, ttl=TTL_FUNDING, timeout=15)
        if isinstance(p, list):
            p = p[0] if p else {}
        rate = _f(p.get("lastFundingRate"))
        next_ts = _i(p.get("nextFundingTime"))
        mark, index = _f(p.get("markPrice")), _f(p.get("indexPrice"))
    else:
        data = okx_check(
            request_json("okx", OKX + "/api/v5/public/funding-rate",
                         params={"instId": inst["native_symbol"]}, ttl=TTL_FUNDING, timeout=15),
            "取资金费率",
        )
        if not data:
            raise errors.not_found("未返回资金费率: %s" % (inst["symbol"],))
        payload = data[0]
        rate = _f(payload.get("fundingRate"))
        next_ts = _i(payload.get("fundingTime"))
        mark = index = None

    interval = funding_interval_hours(inst, payload)
    return {
        "symbol": inst["symbol"], "exchange": inst["exchange"], "funding_rate": rate,
        "funding_rate_pct": _round(rate * 100, 8) if rate is not None else None,
        "mark_price": mark, "index_price": index,
        "next_funding_time": next_ts, "next_funding_time_iso": _ms_to_iso(next_ts),
        "seconds_to_next_funding": max(0, int((next_ts - _now_ms()) / 1000)) if next_ts else None,
        "funding_interval_hours": interval,
        "annualized_pct": _round(rate * (24.0 / interval) * 365 * 100, 4) if (interval and rate is not None) else None,
    }


def funding_history(inst, limit=100, start_time=None, end_time=None):
    _require_perpetual(inst)
    start_ms = parse_time_ms(start_time)
    end_ms = parse_time_ms(end_time)
    if start_ms is not None and end_ms is not None and start_ms > end_ms:
        raise errors.bad_argument("start_time 不能大于 end_time",
                                  detail={"start_time": start_time, "end_time": end_time})
    paginated = (start_ms is not None or end_ms is not None)
    limit = max(1, int(limit))

    if inst["exchange"] == "binance":
        cap = 1000
        if not paginated and limit > cap:
            raise errors.bad_argument("币安资金费历史单次上限 %d 条" % (cap,), detail={"limit": limit},
                                      hint="要更多历史请传 start_time / end_time 翻页。")
        if paginated and limit > MAX_PAGINATED_FUNDING:
            raise errors.bad_argument("资金费历史翻页上限 %d 条" % (MAX_PAGINATED_FUNDING,), detail={"limit": limit})
        base_url = BINANCE_COINM if _is_coinm(inst) else BINANCE_FUT
        path = "/dapi/v1/fundingRate" if _is_coinm(inst) else "/fapi/v1/fundingRate"
        if not paginated:
            rows = request_json("binance", base_url + path,
                                params={"symbol": inst["native_symbol"], "limit": limit},
                                ttl=TTL_RATIO, timeout=20)
            out = [{"ts": _i(r.get("fundingTime")), "datetime": _ms_to_iso(r.get("fundingTime")),
                    "funding_rate": _f(r.get("fundingRate")),
                    "mark_price": _f(r.get("markPrice"))} for r in rows]
            out.sort(key=lambda x: x["ts"] or 0)
            return out

        by_ts = {}
        if start_ms is not None:
            cursor = start_ms
            for _ in range(MAX_PAGES):
                rem = limit - len(by_ts)
                if rem <= 0:
                    break
                page_lim = min(cap, rem)
                p = {"symbol": inst["native_symbol"], "startTime": cursor, "limit": page_lim}
                if end_ms is not None:
                    p["endTime"] = end_ms
                rows = request_json("binance", base_url + path, params=p, ttl=TTL_RATIO, timeout=20)
                if not rows:
                    break
                for r in rows:
                    ts = _i(r.get("fundingTime"))
                    if ts is not None:
                        by_ts[ts] = {"ts": ts, "datetime": _ms_to_iso(ts),
                                     "funding_rate": _f(r.get("fundingRate")),
                                     "mark_price": _f(r.get("markPrice"))}
                last_ts = _i(rows[-1].get("fundingTime"))
                if len(rows) < page_lim or last_ts is None or last_ts < cursor:
                    break
                if end_ms is not None and last_ts >= end_ms:
                    break
                cursor = last_ts + 1
        else:
            cursor = end_ms
            for _ in range(MAX_PAGES):
                rem = limit - len(by_ts)
                if rem <= 0:
                    break
                page_lim = min(cap, rem)
                p = {"symbol": inst["native_symbol"], "endTime": cursor, "limit": page_lim}
                rows = request_json("binance", base_url + path, params=p, ttl=TTL_RATIO, timeout=20)
                if not rows:
                    break
                for r in rows:
                    ts = _i(r.get("fundingTime"))
                    if ts is not None:
                        by_ts[ts] = {"ts": ts, "datetime": _ms_to_iso(ts),
                                     "funding_rate": _f(r.get("fundingRate")),
                                     "mark_price": _f(r.get("markPrice"))}
                first_ts = _i(rows[0].get("fundingTime"))
                if len(rows) < page_lim or first_ts is None or first_ts > cursor or first_ts <= 0:
                    break
                cursor = first_ts - 1
        out = [by_ts[k] for k in sorted(by_ts)]
        return out[:limit] if start_ms is not None else out[-limit:]

    cap = 300
    if not paginated and limit > cap:
        raise errors.bad_argument("OKX 资金费历史单次上限 %d 条" % (cap,), detail={"limit": limit},
                                  hint="要更多历史请传 start_time / end_time 翻页。")
    if paginated and limit > MAX_PAGINATED_FUNDING:
        raise errors.bad_argument("资金费历史翻页上限 %d 条" % (MAX_PAGINATED_FUNDING,), detail={"limit": limit})
    if not paginated:
        data = okx_check(
            request_json("okx", OKX + "/api/v5/public/funding-rate-history",
                         params={"instId": inst["native_symbol"], "limit": str(limit)},
                         ttl=TTL_RATIO, timeout=20),
            "取资金费历史",
        )
        # realizedRate 是已结算值，fundingRate 是理论值；取已结算口径
        out = [{"ts": _i(r.get("fundingTime")), "datetime": _ms_to_iso(r.get("fundingTime")),
                "funding_rate": _f(r.get("realizedRate", r.get("fundingRate"))),
                "mark_price": None} for r in data]
        out.sort(key=lambda x: x["ts"] or 0)
        return out

    by_ts = {}
    after = str(end_ms + 1) if end_ms is not None else None
    page_cap = 100
    for _ in range(MAX_PAGES):
        if start_ms is None and len(by_ts) >= limit:
            break
        p = {"instId": inst["native_symbol"], "limit": str(page_cap)}
        if after is not None:
            p["after"] = after
        data = okx_check(
            request_json("okx", OKX + "/api/v5/public/funding-rate-history",
                         params=p, ttl=TTL_RATIO, timeout=20),
            "取资金费历史",
        )
        if not data:
            break
        oldest_ts = None
        for r in data:
            ts = _i(r.get("fundingTime"))
            if ts is None:
                continue
            if oldest_ts is None or ts < oldest_ts:
                oldest_ts = ts
            if start_ms is not None and ts < start_ms:
                continue
            if end_ms is not None and ts > end_ms:
                continue
            by_ts[ts] = {"ts": ts, "datetime": _ms_to_iso(ts),
                         "funding_rate": _f(r.get("realizedRate", r.get("fundingRate"))),
                         "mark_price": None}
        if oldest_ts is None or len(data) < page_cap:
            break
        if start_ms is not None and oldest_ts <= start_ms:
            break
        if after is not None and str(oldest_ts) == after:
            break
        after = str(oldest_ts)
    out = [by_ts[k] for k in sorted(by_ts)]
    return out[:limit] if start_ms is not None else out[-limit:]


# ---------------------------------------------------------------- 持仓量
def open_interest(inst):
    if inst["exchange"] == "binance":
        coinm = _is_coinm(inst)
        base_url = BINANCE_COINM if coinm else BINANCE_FUT
        oi_path = "/dapi/v1/openInterest" if coinm else "/fapi/v1/openInterest"
        px_path = "/dapi/v1/ticker/price" if coinm else "/fapi/v1/ticker/price"
        r = request_json("binance", base_url + oi_path,
                         params={"symbol": inst["native_symbol"]}, ttl=TTL_TICKER, timeout=15)
        oi = _f(r.get("openInterest"))
        last = None
        try:
            t = request_json("binance", base_url + px_path,
                             params={"symbol": inst["native_symbol"]}, ttl=TTL_TICKER, timeout=15)
            if isinstance(t, list):
                t = t[0] if t else {}
            last = _f(t.get("price"))
        except errors.ExDataError:
            pass
        if coinm:
            oi_contracts = oi
            oi_quote = _round(oi * inst["contract_value"], 4) if oi is not None else None
            oi_base = _round(size_to_base(oi, inst, last), 8) if oi is not None else None
        else:
            oi_contracts = oi
            oi_base = oi
            oi_quote = _round(oi * last, 4) if (oi is not None and last) else None
        return {"symbol": inst["symbol"], "exchange": "binance",
                "oi_base": oi_base, "oi_contracts": oi_contracts,
                "oi_quote": oi_quote,
                "last_price": last, "ts": _i(r.get("time")) or _now_ms(), "size_unit": size_unit(inst)}

    data = okx_check(
        request_json("okx", OKX + "/api/v5/public/open-interest",
                     params={"instType": _okx_inst_type(inst), "instId": inst["native_symbol"]},
                     ttl=TTL_TICKER, timeout=15),
        "取持仓量",
    )
    if not data:
        raise errors.not_found("未返回持仓量: %s" % (inst["symbol"],))
    r = data[0]
    return {"symbol": inst["symbol"], "exchange": "okx",
            "oi_base": _f(r.get("oiCcy")), "oi_contracts": _f(r.get("oi")),
            "oi_quote": _f(r.get("oiUsd")), "last_price": None,
            "ts": _i(r.get("ts")), "size_unit": size_unit(inst)}


_OKX_PERIOD = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H", "2h": "2H", "4h": "4H",
               "6h": "6H", "12h": "12H", "1d": "1D"}
_BN_PERIOD = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "2h": "2h", "4h": "4h",
              "6h": "6h", "12h": "12h", "1d": "1d"}


def open_interest_history(inst, timeframe, limit=100, start_time=None, end_time=None):
    tf = canon_timeframe(timeframe)
    start_ms = parse_time_ms(start_time)
    end_ms = parse_time_ms(end_time)
    if start_ms is not None and end_ms is not None and start_ms > end_ms:
        raise errors.bad_argument("start_time 不能大于 end_time",
                                  detail={"start_time": start_time, "end_time": end_time})
    paginated = (start_ms is not None or end_ms is not None)
    limit = max(1, int(limit))

    if inst["exchange"] == "binance":
        period = _BN_PERIOD.get(tf)
        if period is None:
            raise errors.bad_argument("OI 历史不支持该周期: %s" % (timeframe,),
                                      hint="支持 5m/15m/30m/1h/2h/4h/6h/12h/1d")
        cap = 500
        if not paginated and limit > cap:
            raise errors.bad_argument("币安 OI 历史单次上限 500 条", detail={"limit": limit},
                                      hint="要更多历史请传 start_time / end_time 翻页。")
        if paginated and limit > MAX_PAGINATED_OI:
            raise errors.bad_argument("OI 历史翻页上限 %d 条" % (MAX_PAGINATED_OI,), detail={"limit": limit})
        coinm = _is_coinm(inst)
        base_url = BINANCE_COINM if coinm else BINANCE_FUT
        path = "/futures/data/openInterestHist"
        base_params = {"period": period}
        if coinm:
            base_params["pair"] = inst.get("pair") or (inst["base"] + inst["quote"])
            base_params["contractType"] = inst.get("contract_type") or "PERPETUAL"
        else:
            base_params["symbol"] = inst["native_symbol"]

        def _parse_oi_row(r):
            ts = _i(r.get("timestamp"))
            if coinm:
                return {"ts": ts, "datetime": _ms_to_iso(ts),
                        "oi_contracts": _f(r.get("sumOpenInterest")),
                        "oi_base": _f(r.get("sumOpenInterestValue")),
                        "oi_quote": (_f(r.get("sumOpenInterest")) * inst["contract_value"])
                        if _f(r.get("sumOpenInterest")) is not None else None}
            return {"ts": ts, "datetime": _ms_to_iso(ts),
                    "oi_base": _f(r.get("sumOpenInterest")),
                    "oi_quote": _f(r.get("sumOpenInterestValue"))}

        if not paginated:
            rows = request_json("binance", base_url + path,
                                params=dict(base_params, limit=limit), ttl=TTL_RATIO, timeout=20)
            out = [_parse_oi_row(r) for r in rows]
            out.sort(key=lambda x: x["ts"] or 0)
            return out

        by_ts = {}
        if start_ms is not None:
            cursor = start_ms
            for _ in range(MAX_PAGES):
                rem = limit - len(by_ts)
                if rem <= 0:
                    break
                page_lim = min(cap, rem)
                p = dict(base_params, startTime=cursor, limit=page_lim)
                if end_ms is not None:
                    p["endTime"] = end_ms
                rows = request_json("binance", base_url + path, params=p, ttl=TTL_RATIO, timeout=20)
                if not rows:
                    break
                for r in rows:
                    item = _parse_oi_row(r)
                    if item["ts"] is not None:
                        by_ts[item["ts"]] = item
                last_ts = _i(rows[-1].get("timestamp"))
                if len(rows) < page_lim or last_ts is None or last_ts < cursor:
                    break
                if end_ms is not None and last_ts >= end_ms:
                    break
                cursor = last_ts + 1
        else:
            cursor = end_ms
            for _ in range(MAX_PAGES):
                rem = limit - len(by_ts)
                if rem <= 0:
                    break
                page_lim = min(cap, rem)
                p = dict(base_params, endTime=cursor, limit=page_lim)
                rows = request_json("binance", base_url + path, params=p, ttl=TTL_RATIO, timeout=20)
                if not rows:
                    break
                for r in rows:
                    item = _parse_oi_row(r)
                    if item["ts"] is not None:
                        by_ts[item["ts"]] = item
                first_ts = _i(rows[0].get("timestamp"))
                if len(rows) < page_lim or first_ts is None or first_ts > cursor or first_ts <= 0:
                    break
                cursor = first_ts - 1
        out = [by_ts[k] for k in sorted(by_ts)]
        return out[:limit] if start_ms is not None else out[-limit:]

    period = _OKX_PERIOD.get(tf)
    if period is None:
        raise errors.bad_argument("OI 历史不支持该周期: %s" % (timeframe,),
                                  hint="支持 5m/15m/30m/1h/2h/4h/6h/12h/1d")
    cap = 100
    if not paginated and limit > cap:
        raise errors.bad_argument("OKX OI 历史单次上限 100 条", detail={"limit": limit},
                                  hint="要更多历史请传 start_time / end_time 翻页。")
    if paginated and limit > MAX_PAGINATED_OI:
        raise errors.bad_argument("OI 历史翻页上限 %d 条" % (MAX_PAGINATED_OI,), detail={"limit": limit})
    if not paginated:
        data = okx_check(
            request_json("okx", OKX + "/api/v5/rubik/stat/contracts/open-interest-history",
                         params={"instId": inst["native_symbol"], "period": period,
                                 "limit": str(limit)}, ttl=TTL_RATIO, timeout=20),
            "取 OI 历史",
        )
        out = [{"ts": _i(r[0]), "datetime": _ms_to_iso(r[0]),
                "oi_contracts": _f(r[1]), "oi_base": _f(r[2]), "oi_quote": _f(r[3])}
               for r in data]
        out.sort(key=lambda x: x["ts"] or 0)
        return out

    by_ts = {}
    end_cursor = end_ms
    for _ in range(MAX_PAGES):
        if start_ms is None and len(by_ts) >= limit:
            break
        p = {"instId": inst["native_symbol"], "period": period, "limit": str(cap)}
        if start_ms is not None:
            p["begin"] = str(start_ms)
        if end_cursor is not None:
            p["end"] = str(end_cursor)
        data = okx_check(
            request_json("okx", OKX + "/api/v5/rubik/stat/contracts/open-interest-history",
                         params=p, ttl=TTL_RATIO, timeout=20),
            "取 OI 历史",
        )
        if not data:
            break
        oldest_ts = None
        for r in data:
            ts = _i(r[0])
            if ts is None:
                continue
            if oldest_ts is None or ts < oldest_ts:
                oldest_ts = ts
            if start_ms is not None and ts < start_ms:
                continue
            if end_ms is not None and ts > end_ms:
                continue
            by_ts[ts] = {"ts": ts, "datetime": _ms_to_iso(ts),
                         "oi_contracts": _f(r[1]), "oi_base": _f(r[2]), "oi_quote": _f(r[3])}
        if oldest_ts is None or len(data) < cap:
            break
        if start_ms is not None and oldest_ts <= start_ms:
            break
        if end_cursor is not None and oldest_ts > end_cursor:
            break
        end_cursor = oldest_ts - 1
    out = [by_ts[k] for k in sorted(by_ts)]
    return out[:limit] if start_ms is not None else out[-limit:]


# ---------------------------------------------------------------- 多空比 / 主动买卖
def long_short(inst, timeframe, limit):
    """四类指标：全局账户比、大户账户比、大户持仓比、主动买卖比。缺失项如实置 None。"""
    tf = canon_timeframe(timeframe)
    result = {"symbol": inst["symbol"], "exchange": inst["exchange"], "timeframe": tf}

    if inst["exchange"] == "binance":
        period = _BN_PERIOD.get(tf)
        if period is None:
            raise errors.bad_argument("多空比不支持该周期: %s" % (timeframe,),
                                      hint="支持 5m/15m/30m/1h/2h/4h/6h/12h/1d")
        if limit > 500:
            raise errors.bad_argument("币安多空比单次上限 500 条", detail={"limit": limit})
        coinm = _is_coinm(inst)
        base_url = BINANCE_COINM if coinm else BINANCE_FUT
        native = inst["native_symbol"]
        pair = inst.get("pair") or (inst["base"] + inst["quote"])
        ctype = inst.get("contract_type") or "PERPETUAL"
        if coinm:
            specs = {
                "global_account_ratio": ("/futures/data/globalLongShortAccountRatio",
                                         {"pair": pair, "period": period, "limit": limit}),
                "top_account_ratio": ("/futures/data/topLongShortAccountRatio",
                                      {"pair": pair, "period": period, "limit": limit}),
                "top_position_ratio": ("/futures/data/topLongShortPositionRatio",
                                       {"pair": pair, "period": period, "limit": limit}),
                "taker_buy_sell": ("/futures/data/takerBuySellVol",
                                   {"pair": pair, "contractType": ctype, "period": period, "limit": limit}),
            }
        else:
            specs = {
                "global_account_ratio": ("/futures/data/globalLongShortAccountRatio",
                                         {"symbol": native, "period": period, "limit": limit}),
                "top_account_ratio": ("/futures/data/topLongShortAccountRatio",
                                      {"symbol": native, "period": period, "limit": limit}),
                "top_position_ratio": ("/futures/data/topLongShortPositionRatio",
                                       {"symbol": native, "period": period, "limit": limit}),
                "taker_buy_sell": ("/futures/data/takerlongshortRatio",
                                   {"symbol": native, "period": period, "limit": limit}),
            }
        for key, (path, params) in specs.items():
            try:
                rows = request_json("binance", base_url + path,
                                    params=params, ttl=TTL_RATIO, timeout=20)
            except errors.ExDataError:
                result[key] = None
                continue
            if key == "taker_buy_sell":
                if coinm:
                    series = [{"ts": _i(r.get("timestamp")),
                               "datetime": _ms_to_iso(r.get("timestamp")),
                               "buy_sell_ratio": _round(_f(r.get("takerBuyVol")) / _f(r.get("takerSellVol")), 6)
                               if (_f(r.get("takerBuyVol")) is not None and _f(r.get("takerSellVol"))) else None,
                               "buy_volume": _f(r.get("takerBuyVol")),
                               "sell_volume": _f(r.get("takerSellVol"))} for r in rows]
                else:
                    series = [{"ts": _i(r.get("timestamp")),
                               "datetime": _ms_to_iso(r.get("timestamp")),
                               "buy_sell_ratio": _f(r.get("buySellRatio")),
                               "buy_volume": _f(r.get("buyVol")),
                               "sell_volume": _f(r.get("sellVol"))} for r in rows]
            else:
                series = [{"ts": _i(r.get("timestamp")),
                           "datetime": _ms_to_iso(r.get("timestamp")),
                           "long_short_ratio": _f(r.get("longShortRatio")),
                           "long_account": _f(r.get("longAccount")),
                           "short_account": _f(r.get("shortAccount"))} for r in rows]
            series.sort(key=lambda x: x["ts"] or 0)
            result[key] = series
        return result

    period = _OKX_PERIOD.get(tf)
    if period is None:
        raise errors.bad_argument("多空比不支持该周期: %s" % (timeframe,),
                                  hint="支持 5m/15m/30m/1h/2h/4h/6h/12h/1d")
    if limit > 100:
        raise errors.bad_argument("OKX 多空比单次上限 100 条", detail={"limit": limit})
    ccy, native = inst["base"].upper(), inst["native_symbol"]
    # 注意：long-short-account-ratio（按币种）不认 limit 参数，实测总是返回 720 条，本地截断
    endpoints = {
        "contract_account_ratio": (
            "/api/v5/rubik/stat/contracts/long-short-account-ratio-contract",
            {"instId": native, "period": period, "limit": str(limit)}, "ratio"),
        "top_trader_account_ratio": (
            "/api/v5/rubik/stat/contracts/long-short-account-ratio-contract-top-trader",
            {"instId": native, "period": period, "limit": str(limit)}, "ratio"),
        "coin_wide_account_ratio": (
            "/api/v5/rubik/stat/contracts/long-short-account-ratio",
            {"ccy": ccy, "period": period}, "ratio"),
        "taker_buy_sell": (
            "/api/v5/rubik/stat/taker-volume-contract",
            {"instId": native, "period": period, "limit": str(limit)}, "taker"),
    }
    for key, (path, params, kind) in endpoints.items():
        try:
            data = okx_check(request_json("okx", OKX + path, params=params, ttl=TTL_RATIO,
                                          timeout=20), "取 %s" % (key,))
        except errors.ExDataError:
            result[key] = None  # 单项失败不拖垮整体（rubik 限频最紧）
            continue
        if kind == "ratio":
            series = [{"ts": _i(r[0]), "datetime": _ms_to_iso(r[0]),
                       "long_short_ratio": _f(r[1])} for r in data]
        else:
            series = [{"ts": _i(r[0]), "datetime": _ms_to_iso(r[0]),
                       "sell_volume": _f(r[1]), "buy_volume": _f(r[2])} for r in data]
        series.sort(key=lambda x: x["ts"] or 0)
        # 统一按 limit 本地截断（部分 rubik 端点忽略 limit）
        result[key] = series[-limit:]
    return result


# ---------------------------------------------------------------- 杠杆档位
def leverage_tiers(inst):
    """风险限额档位。两所都有公开来源，但端点性质不同：
    - OKX：官方公开 REST /public/position-tiers（99 档，imr/mmr 是比例，可直接算强平）
    - 币安：REST /fapi/v1/leverageBracket 需要签名（实测 401），
      改走网站公开 bapi；其档位以名义额分界，mmr 用于风险估算。
    """
    if inst["exchange"] == "okx":
        family = "-".join(inst["native_symbol"].split("-")[:2])
        itype = _okx_inst_type(inst)
        data = okx_check(
            request_json("okx", OKX + "/api/v5/public/position-tiers",
                         params={"instType": itype, "instFamily": family, "tdMode": "cross"},
                         ttl=TTL_TIERS, timeout=20),
            "取杠杆档位",
        )
        tiers = [{
            "tier": _i(r.get("tier")),
            "max_leverage": _f(r.get("maxLever")),
            "min_size": _f(r.get("minSz")),
            "max_size": _f(r.get("maxSz")),
            "initial_margin_rate": _f(r.get("imr")),
            "maintenance_margin_rate": _f(r.get("mmr")),
        } for r in data]
        tiers.sort(key=lambda x: x["tier"] or 0)
        return {"symbol": inst["symbol"], "exchange": "okx",
                "source": "okx /api/v5/public/position-tiers",
                "size_unit": size_unit(inst), "tiers": tiers}

    coinm = _is_coinm(inst)
    bapi_path = "/bapi/futures/v1/public/future/common/brackets"
    payload = request_json("binance", BINANCE_WEB + bapi_path,
                           json_body={"symbol": inst["native_symbol"]}, ttl=TTL_TIERS,
                           timeout=20, method="POST")
    data = (payload.get("data") or {}).get("brackets") or []
    row = next((r for r in data if r.get("symbol") == inst["native_symbol"]), None)
    if row is None:
        raise errors.not_found(
            "币安未返回 %s 的档位" % (inst["symbol"],),
            hint="该标的可能未上线或 web 接口未覆盖；可退回用 max_leverage 字段。")
    tiers = [{
        "tier": _i(r.get("bracketSeq")),
        "max_leverage": _f(r.get("maxOpenPosLeverage")),
        "min_notional": _f(r.get("bracketNotionalFloor")),
        "max_notional": _f(r.get("bracketNotionalCap")),
        "maintenance_margin_rate": _f(r.get("bracketMaintenanceMarginRate")),
        "cum_maintenance_amount": _f(r.get("cumFastMaintenanceAmount")),
    } for r in row.get("riskBrackets", [])]
    tiers.sort(key=lambda x: x["tier"] or 0)
    return {"symbol": inst["symbol"], "exchange": "binance",
            "source": "binance.com bapi brackets (公开)",
            "size_unit": "base_notional" if coinm else "quote_notional", "tiers": tiers}
