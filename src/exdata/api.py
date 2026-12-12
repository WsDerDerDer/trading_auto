# -*- coding: utf-8 -*-
"""业务聚合层：把工具参数翻译成交易所调用，并算出衍生指标（spread_bp、滑点、深度）。

所有函数**只返回可 JSON 序列化的 dict**，失败时抛 errors.ExDataError，由 MCP 层统一包成
{"ok": false, "error": {...}}。
"""
from . import errors
from . import exchanges as ex
from . import symbols as sym
from . import technicals as technicals_mod


def _round(x, n=8):
    return None if x is None else round(x, n)


def _resolve(symbol, exchange, market_type):
    """解析标的：先规范化参数，再拿真实目录核对（绝不静默换成另一个币）。"""
    e, m, raw = sym.normalize_params(symbol, exchange, market_type)
    return ex.find_instrument(e, m, raw)


# ---------------------------------------------------------------- 标的清单
def list_instruments(exchange=None, market_type=None, base=None, quote=None, search=None,
                     contract_type=None, limit=200):
    """列标的。不传 exchange 就两家都列，便于 agent 先摸底再定位。

    **目录拿不到时直接报错**，不返回 ok:true/count:0 —— 那会被 agent 读成"这个标的不存在"，
    而真相是"这次没取到目录"。
    """
    try:
        limit = max(1, min(int(limit or 200), 1000))
    except (TypeError, ValueError):
        raise errors.bad_argument("limit 必须是整数", detail={"limit": limit})
    exs = [exchange] if exchange else ["binance", "okx"]
    mts = [market_type] if market_type else ["futures", "spot"]

    rows = []
    failures = {}
    for e in exs:
        for m in mts:
            try:
                cat = ex.catalog(e, m)
            except errors.ExDataError as exc:
                failures["%s/%s" % (e, m)] = exc.to_dict()["error"]
                continue
            picked = []
            b_up = base.upper() if base else None
            q_up = quote.upper() if quote else None
            s_up = search.upper() if search else None
            ct_up = contract_type.upper() if contract_type else None
            for inst in cat.values():
                if b_up and inst["base"].upper() != b_up:
                    continue
                if q_up and inst["quote"].upper() != q_up:
                    continue
                if ct_up and (inst.get("contract_type") or "").upper() != ct_up:
                    continue
                if s_up and s_up not in inst["symbol"].upper() and s_up not in inst["native_symbol"].upper():
                    continue
                picked.append(inst)
            picked.sort(key=lambda x: (x["quote"] != "USDT", x["symbol"]))
            if len(picked) > limit:
                failures.setdefault("truncated", {})["%s/%s" % (e, m)] = len(picked) - limit
                picked = picked[:limit]
            rows.extend(picked)

    # 一个市场都没拿到 → 报错，而不是回空列表
    if not rows and failures:
        first = next(iter(failures.values()))
        if isinstance(first, dict) and "code" in first:
            raise errors.ExDataError(first["code"], "标的目录全部获取失败: %s" % (first["message"],),
                                     first.get("hint"), failures=failures)

    return {
        "ok": True,
        "count": len(rows),
        # limit 是「每个市场」的上限，最多 4 个市场
        "limit_per_market": limit,
        "truncated": failures.get("truncated"),
        "failures": {k: v for k, v in failures.items() if k != "truncated"} or None,
        "instruments": [{
            "exchange": r["exchange"],
            "market_type": r["market_type"],
            "symbol": r["symbol"],
            "native_symbol": r["native_symbol"],
            "base": r["base"],
            "quote": r["quote"],
            "contract_type": r.get("contract_type"),
            "settle": r.get("settle"),
            "status": r.get("status"),
        } for r in rows],
    }


# ---------------------------------------------------------------- 精确规格
def instrument_spec(symbols, exchange=None, market_type=None):
    """下单前必看：tick/step/最小名义/合约面值/最大杠杆。逐标的返回，单个失败不影响其他。"""
    if not symbols:
        raise errors.bad_argument("symbols 不能为空", hint='示例：["BTCUSDT"] 或 ["BTC-USDT-SWAP"]')
    out, failed, codes = [], [], []
    for raw in symbols:
        try:
            inst = _resolve(raw, exchange, market_type)
        except errors.ExDataError as exc:
            failed.append({"symbol": raw, "error": exc.to_dict()["error"]})
            codes.append(exc.code)
            continue
        rec = dict(inst)
        rec["size_unit"] = ex.size_unit(inst)
        rec["price_tick"] = inst["tick_size"]
        rec["qty_step"] = inst["step_size"]
        out.append(rec)

    # 全部失败时不要回 ok=true/count=0——那会被读成"这个标的没有数据"，
    # 而真相是"你给的标的根本不存在"。把第一个错误直接抬上来。
    if not out and failed:
        first = failed[0]["error"]
        raise errors.ExDataError(first["code"], "所有标的都未解析成功: %s" % (first["message"],),
                                 first.get("hint"), failed=failed)

    return {"ok": True, "count": len(out), "instruments": out, "failed": failed or None}


# ---------------------------------------------------------------- 行情
def tickers(symbols=None, exchange=None, market_type=None, quote=None, sort_by=None, limit=50):
    """24h 行情 + 标记价 + 资金费。

    传 symbols 走精确查询；不传则按 quote 过滤后返回榜单（默认按成交额降序）。
    """
    valid_keys = {"quote_volume_24h", "base_volume_24h", "change_pct_24h", "last", "funding_rate"}
    if not symbols:
        key = sort_by or "quote_volume_24h"
        if key not in valid_keys:
            raise errors.bad_argument("sort_by 只支持 %s" % (" / ".join(sorted(valid_keys)),))

    if symbols:
        insts = []
        failed = []
        for raw in symbols:
            try:
                insts.append(_resolve(raw, exchange, market_type))
            except errors.ExDataError as exc:
                failed.append({"symbol": raw, "error": exc.to_dict()["error"]})
        if not insts and failed:
            first = failed[0]["error"]
            raise errors.ExDataError(first["code"], "所有标的都未解析成功: %s" % (first["message"],),
                                     first.get("hint"), failed=failed)
        by_key = {}
        for i in insts:
            by_key.setdefault((i["exchange"], i["market_type"]), []).append(i)
    else:
        failed = []
        by_key = {}
        e = exchange or "binance"
        m = market_type or "futures"
        cat = ex.catalog(e, m)
        by_key[(e, m)] = [i for i in cat.values()
                          if not quote or i["quote"].upper() == quote.upper()]

    results = []
    for (e, m), group in by_key.items():
        if not group:
            continue
        fetched = ex.tickers(e, group)
        # 榜单模式（未指定 symbols）不下钻资金费：
        # OKX 的 funding-rate 只能逐个标的查，531 个标的 = 531 次请求 / 75 秒，
        # 且 TTL 缓存会被自己挤爆（531 key 触发清理）。榜单只做排序，不需要每行资金费；
        # 要看资金费请用 ex_funding 或传 symbols。
        if m == "futures" and symbols:
            extras = ex.binance_futures_extras(group) if e == "binance" else ex.okx_futures_extras(group)
            for native, rec in fetched.items():
                rec.update(extras.get(native, {}))
        results.extend(fetched.values())

    if not symbols:
        results = [r for r in results if r.get(sort_by or "quote_volume_24h") is not None]
        results.sort(key=lambda r: r[sort_by or "quote_volume_24h"], reverse=True)
        results = results[:max(1, min(int(limit or 50), 500))]

    for r in results:
        if r.get("next_funding_time"):
            r["next_funding_time_iso"] = ex._ms_to_iso(r["next_funding_time"])
        if r.get("funding_rate") is not None:
            r["funding_rate_pct"] = _round(r["funding_rate"] * 100, 8)

    return {"ok": True, "count": len(results), "tickers": results, "failed": failed or None}


# ---------------------------------------------------------------- 盘口与滑点
def orderbook(symbol, exchange=None, market_type=None, depth=20, notional=None):
    """盘口 + 微观结构：spread_bp、中间价、两侧累计深度、指定名义额的走完滑点。

    notional 不给时，用「两侧较小深度」作为探测额（一定走得完）；
    给了就按给定额探测，走不完时 **fillable=false**，绝不拿部分深度假装能成交。
    """
    depth = max(1, int(depth or 20))
    inst = _resolve(symbol, exchange, market_type)
    book = ex.order_book(inst, depth)
    bids, asks = book["bids"], book["asks"]
    if not bids or not asks:
        raise errors.not_found("盘口单边为空，无法计算 spread: %s" % (inst["symbol"],))

    best_bid, best_ask = bids[0][0], asks[0][0]
    mid = (best_bid + best_ask) / 2
    spread = best_ask - best_bid
    spread_bp = spread / mid * 1e4 if mid else None

    def side_depth(levels):
        return {
            "levels": len(levels),
            "base": _round(sum(l[1] for l in levels), 8),
            "quote": _round(sum(l[2] for l in levels), 4),
        }

    bid_depth, ask_depth = side_depth(bids), side_depth(asks)

    if notional is not None and float(notional) > 0:
        probe = float(notional)
    else:
        probe = min(bid_depth["quote"] or 0, ask_depth["quote"] or 0)
    slippage = _walk_slippage(bids, asks, mid, probe) if probe > 0 else None

    return {
        "ok": True,
        "symbol": inst["symbol"],
        "exchange": inst["exchange"],
        "market_type": inst["market_type"],
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": _round(mid, 8),
        "spread": _round(spread, 8),
        "spread_bp": _round(spread_bp, 4),
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
        # 两侧较小的一侧 = 现在能「同时」成交的最大名义额
        "max_two_way_notional": _round(min(bid_depth["quote"] or 0, ask_depth["quote"] or 0), 4),
        "slippage_probe": slippage,
        "size_unit": "base (每档 [价格, 币数, 计价金额])",
        "bids": bids,
        "asks": asks,
    }


def _walk_slippage(bids, asks, mid, notional):
    """按名义额走盘口，返回买卖两侧 VWAP 与相对 mid 的滑点(bp)。

    fillable 是真判断：只有两侧都能在这个名义额下**完全成交**才是 True。
    早期版本把它写死 True，而两侧都可能返回 None，语义自相矛盾。
    """
    def walk(levels):
        remaining = notional
        cost = 0.0
        filled = 0.0
        for price, size, quote in levels:
            take = min(remaining, quote or 0)
            if take <= 0:
                continue
            filled += take / price if price else 0
            cost += take
            remaining -= take
            if remaining <= 1e-9:
                break
        if remaining > 1e-6 or filled <= 0:
            return None
        vwap = cost / filled
        return {"filled_quote": _round(cost, 4), "filled_base": _round(filled, 10),
                "vwap": _round(vwap, 8), "slippage_bp": _round(abs(vwap - mid) / mid * 1e4, 4)}

    buy, sell = walk(asks), walk(bids)
    return {
        "probe_notional": _round(notional, 4),
        "buy": buy,
        "sell": sell,
        "fillable": buy is not None and sell is not None,
    }


# ---------------------------------------------------------------- K 线
def klines(symbol, timeframe="1h", limit=200, exchange=None, market_type=None,
           start_time=None, end_time=None):
    inst = _resolve(symbol, exchange, market_type)
    cap = ex.MAX_PAGINATED_KLINES if (start_time is not None or end_time is not None) else 1500
    rows = ex.klines(inst, timeframe, max(1, min(int(limit or 200), cap)),
                     start_time=start_time, end_time=end_time)
    return {
        "ok": True,
        "symbol": inst["symbol"],
        "exchange": inst["exchange"],
        "market_type": inst["market_type"],
        "timeframe": ex.canon_timeframe(timeframe),
        "count": len(rows),
        "size_unit": "base",
        "klines": rows,
    }


# ---------------------------------------------------------------- 技术指标
def technicals(symbols, timeframe="1h", limit=300, groups=None, exchange=None,
               market_type=None, include_unclosed=False, profile_bins=20):
    """把 K 线折成技术读数。逐标的返回，单个失败不影响其他。

    **默认丢掉未收盘 bar**：未收盘 bar 的 close 还在变，拿它算 MACD/RSI 会得到
    下一分钟就失效的信号。实测 SOXL 盘中 -13% 收盘 -29%，同一根 bar。
    需要「此刻正在发生什么」时显式传 include_unclosed=True，返回里会标注。
    """
    if not symbols:
        raise errors.bad_argument("symbols 不能为空",
                                  hint='示例：["SOXLUSDT"] 或 ["XSOXL-USDT"]')
    tf = ex.canon_timeframe(timeframe)
    try:
        limit = max(1, int(limit or 300))
    except (TypeError, ValueError):
        raise errors.bad_argument("limit 必须是整数", detail={"limit": limit})

    out, failed = [], []
    for raw in symbols:
        try:
            inst = _resolve(raw, exchange, market_type)
            rows = ex.klines(inst, tf, limit)
        except errors.ExDataError as exc:
            failed.append({"symbol": raw, "error": exc.to_dict()["error"]})
            continue

        total = len(rows)
        unclosed = [r for r in rows if r.get("closed") is False]
        if not include_unclosed:
            rows = [r for r in rows if r.get("closed") is not False]
        dropped = total - len(rows)

        if not rows:
            failed.append({"symbol": raw, "error": {
                "code": "no_data",
                "message": "过滤掉未收盘 bar 后没有剩下任何已收盘 K 线",
                "hint": "把 include_unclosed 设为 True，或提高 limit。"}})
            continue

        computed = technicals_mod.compute(
            technicals_mod.to_series(rows), timeframe=tf, groups=groups,
            lookback=min(200, len(rows)), profile_bins=profile_bins)

        out.append({
            "symbol": inst["symbol"],
            "exchange": inst["exchange"],
            "market_type": inst["market_type"],
            "bars_requested": limit,
            "bars_returned": total,
            "bars_dropped_unclosed": dropped,
            "unclosed_included": include_unclosed,
            # 引用这些读数时必须带上这个口径说明，否则「盘中值」会被当成收盘信号
            "basis": ("includes_unclosed_bar" if (include_unclosed and unclosed)
                      else "closed_bars_only"),
            **computed,
        })

    if not out and failed:
        first = failed[0]["error"]
        raise errors.ExDataError(first["code"], "所有标的都未算出技术面: %s" % (first["message"],),
                                 first.get("hint"), failed=failed)

    return {
        "ok": True,
        "count": len(out),
        "timeframe": tf,
        "size_unit": "base",
        "instruments": out,
        "failed": failed or None,
        "note": ("指标为纯计算，不含方向判断。ATR/RSI/MACD 的数值取决于 timeframe 与"
                 "是否含未收盘 bar，跨口径不可直接比较。"),
    }


# ---------------------------------------------------------------- 资金费率
def _require_futures(inst, what):
    """现货没有衍生数据。币安对现货 symbol 会**静默返回永续数据**，必须在这里挡住。"""
    if inst["market_type"] == "spot":
        raise errors.unsupported(
            "现货没有%s" % (what,),
            hint="这类数据只对合约有效，请把 market_type 设为 futures（或直接写 BTC-USDT-SWAP）。")


def funding(symbol, history_limit=0, exchange=None, market_type=None,
            start_time=None, end_time=None):
    inst = _resolve(symbol, exchange, market_type)
    _require_futures(inst, "资金费率")
    cur = ex.funding_current(inst)
    out = {"ok": True, "current": cur}
    if (history_limit and int(history_limit) > 0) or start_time is not None or end_time is not None:
        lim = int(history_limit) if (history_limit and int(history_limit) > 0) else 100
        rows = ex.funding_history(inst, lim, start_time=start_time, end_time=end_time)
        out["history"] = rows
        out["history_count"] = len(rows)
        rates = [r["funding_rate"] for r in rows if r.get("funding_rate") is not None]
        if rates:
            out["history_stats"] = {
                "mean_pct": _round(sum(rates) / len(rates) * 100, 8),
                "min_pct": _round(min(rates) * 100, 8),
                "max_pct": _round(max(rates) * 100, 8),
                "negative_ratio": _round(sum(1 for r in rates if r < 0) / len(rates), 4),
            }
    return out


# ---------------------------------------------------------------- 持仓量
def open_interest(symbol, timeframe=None, limit=0, exchange=None, market_type=None,
                  start_time=None, end_time=None):
    inst = _resolve(symbol, exchange, market_type)
    _require_futures(inst, "持仓量")
    out = {"ok": True, "current": ex.open_interest(inst)}
    has_range = start_time is not None or end_time is not None
    if timeframe and (int(limit or 0) > 0 or has_range):
        lim = int(limit) if int(limit or 0) > 0 else 100
        rows = ex.open_interest_history(inst, timeframe, lim, start_time=start_time, end_time=end_time)
        out["history"] = rows
        out["history_count"] = len(rows)
        vals = [r.get("oi_base") for r in rows if r.get("oi_base") is not None]
        if len(vals) >= 2:
            first, last = vals[0], vals[-1]
            out["history_stats"] = {
                "change": _round(last - first, 4),
                "change_pct": _round((last / first - 1) * 100, 4) if first else None,
                "min": _round(min(vals), 4), "max": _round(max(vals), 4),
            }
    elif timeframe and int(limit or 0) <= 0 and not has_range:
        out["note"] = "要历史序列请同时传 limit>0；本次只返回当前持仓量。"
    return out


# ---------------------------------------------------------------- 多空比
def long_short(symbol, timeframe="1h", limit=100, exchange=None, market_type=None):
    inst = _resolve(symbol, exchange, market_type)
    _require_futures(inst, "多空比")
    data = ex.long_short(inst, timeframe, max(1, int(limit or 100)))
    # 给每类指标补「最新值」，避免调用方自己从数组尾部取
    latest = {}
    failed = {}
    for key, series in data.items():
        if isinstance(series, list) and series:
            latest[key] = series[-1]
        elif series is None:
            failed[key] = "该端点本次未返回数据（可能限频或不支持）"
    data["latest"] = latest or None
    # 部分端点失败必须显式说出来：null 不能同时表示"没有这项数据"和"这次没拿到"
    if failed:
        data["partial"] = True
        data["failed_series"] = failed
    data["ok"] = True
    return data


# ---------------------------------------------------------------- 杠杆档位
def leverage_tiers(symbol, exchange=None, market_type=None):
    inst = _resolve(symbol, exchange, market_type)
    if inst["market_type"] == "spot":
        raise errors.unsupported(
            "现货没有杠杆档位",
            hint="杠杆档位只对合约有效，请把 market_type 设为 futures。")
    out = ex.leverage_tiers(inst)
    out["ok"] = True
    tiers = out.get("tiers") or []
    out["tier_count"] = len(tiers)
    if tiers:
        out["max_leverage"] = max((t.get("max_leverage") or 0) for t in tiers)
        out["min_maintenance_margin_rate"] = min(
            (t.get("maintenance_margin_rate") or 1) for t in tiers
            if t.get("maintenance_margin_rate") is not None) if tiers else None
    return out


# ---------------------------------------------------------------- 健康检查
def health():
    """连通性 + 延迟 + 时钟偏差。让 agent 在数据可疑时能先自证「是上游还是我读错」。"""
    import time as _t
    checks = []

    def probe(name, fn):
        t0 = _t.time()
        try:
            detail = fn()
            checks.append({"name": name, "ok": True,
                           "latency_ms": round((_t.time() - t0) * 1000, 1), "detail": detail})
        except Exception as exc:  # 健康检查本身绝不抛
            checks.append({"name": name, "ok": False,
                           "latency_ms": round((_t.time() - t0) * 1000, 1),
                           "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])})

    def bn_spot():
        p = ex.request_json("binance", ex.BINANCE_SPOT + "/api/v3/time", ttl=0, timeout=10)
        drift = _now_ms() - int(p.get("serverTime", 0))
        return {"server_time": ex._ms_to_iso(p.get("serverTime")), "clock_drift_ms": drift}

    def bn_fut():
        p = ex.request_json("binance", ex.BINANCE_FUT + "/fapi/v1/time", ttl=0, timeout=10)
        drift = _now_ms() - int(p.get("serverTime", 0))
        return {"server_time": ex._ms_to_iso(p.get("serverTime")), "clock_drift_ms": drift}

    def okx_time():
        p = ex.request_json("okx", ex.OKX + "/api/v5/public/time", ttl=0, timeout=10)
        data = ex.okx_check(p, "取服务器时间")
        server = int(data[0]["ts"]) if data else 0
        return {"server_time": ex._ms_to_iso(server), "clock_drift_ms": _now_ms() - server}

    probe("binance_spot", bn_spot)
    probe("binance_futures", bn_fut)
    probe("okx", okx_time)

    ok_count = sum(1 for c in checks if c["ok"])
    all_ok = ok_count == len(checks)
    out = {
        # ok 只在三家全通时为 True：agent 拿 ok 当门禁时，1/3 可用不该被放行
        "ok": all_ok,
        "reachable": ok_count,
        "total": len(checks),
        "partial": 0 < ok_count < len(checks),
        "checks": checks,
        "note": "clock_drift_ms 为本地时间减服务器时间；正数代表本机偏快。",
    }
    if ok_count == 0:
        out["error"] = {
            "code": "upstream_error",
            "message": "三家上游全部不可达",
            "hint": "检查本机网络/代理；当前环境实测直连可用。若在受限网络下，"
                    "可能需要先配置代理再调用。",
        }
    return out


def _now_ms():
    import time as _t
    return int(_t.time() * 1000)


# ---------------------------------------------------------------- 跨所容灾仲裁报价（P2-07C）
def arbitrated_ticker(
    symbol,
    market_type="futures",
    candidates=("binance", "okx"),
    arbiter=None,
    reference_price=None,
):
    """基于 ``ExchangeHealthArbiter`` 进行多交易所行情拉取、健康度打分、异常熔断与主备报价仲裁。"""
    import time as _t

    arb = arbiter if arbiter is not None else ex.DEFAULT_EXCHANGE_ARBITER
    norm_cands = [str(c).strip().lower() for c in (candidates or ("binance", "okx")) if str(c or "").strip()]
    if not norm_cands:
        raise errors.bad_argument("candidates 不能为空")

    quotes = {}
    raw_tickers = {}
    failures = {}
    for ex_name in norm_cands:
        if arb.is_circuit_open(ex_name):
            failures[ex_name] = {"code": "circuit_open", "message": "exchange circuit breaker open"}
            continue
        t0 = _t.monotonic()
        try:
            inst = _resolve(symbol, ex_name, market_type)
            tk_list = ex.tickers(ex_name, [inst])
            tk = tk_list[0] if tk_list else {}
            lat_ms = (_t.monotonic() - t0) * 1000.0
            px = tk.get("last") if tk.get("last") is not None else tk.get("mark_price")
            if px is None:
                raise errors.ExDataError("upstream_error", f"{ex_name} 返回空报价")
            quotes[ex_name] = {"price": str(px), "latency_ms": lat_ms}
            raw_tickers[ex_name] = tk
        except Exception as exc:  # noqa: BLE001
            lat_ms = (_t.monotonic() - t0) * 1000.0
            arb.record_error(ex_name, error=str(exc), latency_ms=lat_ms)
            failures[ex_name] = {
                "code": getattr(exc, "code", "upstream_error"),
                "message": str(exc),
            }

    if not quotes:
        raise errors.ExDataError(
            "upstream_error",
            f"全部候选交易所行情拉取失败: {list(failures.keys())}",
            failures=failures,
        )

    arb_res = arb.arbitrate_quotes(
        quotes,
        preferred_order=tuple(norm_cands),
        reference_price=reference_price,
    )
    sel_ex = arb_res["selected_exchange"]
    return {
        "ok": True,
        "symbol": symbol,
        "market_type": market_type,
        "selected_exchange": sel_ex,
        "selected_price": str(arb_res["selected_price"]),
        "reference_price": str(arb_res["reference_price"]),
        "failover_triggered": bool(arb_res["failover_triggered"]),
        "scores": {k: str(v) for k, v in arb_res["scores"].items()},
        "deviations_bps": {k: str(v) for k, v in arb_res["deviations_bps"].items()},
        "circuit_open": dict(arb_res["circuit_open"]),
        "ticker": raw_tickers[sel_ex],
        "failures": failures or None,
    }
