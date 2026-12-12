# -*- coding: utf-8 -*-
"""历史数据加载、校验、对齐与 exdata 桥接。

严格遵守本仓库数据口径不变式（见 ``docs/lessons.md``）：
1. 默认丢弃未收盘 K 线（``closed=False``），防止前视偏差与盘中假信号；
2. 跨所/多标的时间序列按毫秒时间戳 ``ts`` 对齐，避免 Binance 00:00 UTC 与
   OKX 16:00 UTC 日线切点错位造成的假价差；
3. 所有数值经 :func:`exexec.models.to_decimal` 转为 :class:`Decimal`。
"""

from __future__ import annotations

import bisect
import csv
import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from exexec.models import MarginMode, MarketPrecision, to_decimal

from .models import Bar, FundingEvent, InstrumentConfig

__all__ = [
    "bars_from_exdata",
    "funding_from_exdata",
    "instrument_from_exdata",
    "align_bars_by_ts",
    "align_bars_cross_exchange",
    "bars_from_csv",
    "bars_from_json",
    "bars_to_json",
    "fetch_backtest_dataset",
]


def bars_from_exdata(
    rows: Iterable[Mapping[str, Any]],
    *,
    symbol: str = "",
    timeframe: str = "",
    include_unclosed: bool = False,
) -> List[Bar]:
    """把 ``exdata.api.klines()`` 返回的列表转换成严格排序的 :class:`Bar` 序列。

    优先读取 ``volume``，缺失时回退 ``base_volume``（修复与 ``exdata.klines`` 的字段桥接断层）。
    """
    by_ts: Dict[int, Bar] = {}
    for row in rows:
        closed = row.get("closed", True)
        if not include_unclosed and closed is False:
            continue
        ts_raw = row.get("ts")
        if ts_raw is None:
            raise ValueError(f"K 线缺少 ts 字段: {row!r}")
        ts = int(ts_raw)
        raw_vol = row.get("volume")
        if raw_vol is None:
            raw_vol = row.get("base_volume", 0)
        vol = to_decimal(raw_vol)
        if vol is None:
            vol = Decimal("0")
        tbv_raw = row.get("taker_buy_volume")
        if tbv_raw is None or (isinstance(tbv_raw, str) and not tbv_raw.strip()):
            tbv_raw = row.get("taker_buy_base_volume")
        tbv = to_decimal(tbv_raw)
        tbqv = to_decimal(row.get("taker_buy_quote_volume"))
        bar = Bar(
            ts=ts,
            open=to_decimal(row["open"]),  # type: ignore[arg-type]
            high=to_decimal(row["high"]),  # type: ignore[arg-type]
            low=to_decimal(row["low"]),  # type: ignore[arg-type]
            close=to_decimal(row["close"]),  # type: ignore[arg-type]
            volume=vol,
            closed=bool(closed),
            symbol=str(row.get("symbol") or symbol),
            timeframe=str(row.get("timeframe") or timeframe),
            quote_volume=to_decimal(row.get("quote_volume")),
            taker_buy_volume=tbv,
            taker_buy_quote_volume=tbqv,
        )
        by_ts[ts] = bar
    return [by_ts[t] for t in sorted(by_ts.keys())]


def funding_from_exdata(
    rows: Iterable[Mapping[str, Any]],
    *,
    symbol: str = "",
    default_interval_hours: Decimal = Decimal("8"),
) -> List[FundingEvent]:
    """把 ``exdata.api.funding()['history']`` 转换成排序后的 :class:`FundingEvent` 列表。"""
    by_ts: Dict[int, FundingEvent] = {}
    for row in rows:
        ts_raw = row.get("ts")
        if ts_raw is None:
            ts_raw = row.get("funding_time")
        if ts_raw is None:
            raise ValueError(f"资金费率记录缺少 ts/funding_time: {row!r}")
        ts = int(ts_raw)
        rate = to_decimal(row.get("funding_rate"))
        if rate is None:
            continue
        interval = to_decimal(row.get("interval_hours")) or default_interval_hours
        by_ts[ts] = FundingEvent(
            ts=ts,
            symbol=str(row.get("symbol") or symbol),
            rate=rate,
            interval_hours=interval,
        )
    return [by_ts[t] for t in sorted(by_ts.keys())]


def _to_ccxt_symbol(inst: Mapping[str, Any]) -> str:
    """将 exdata 的 instrument 字典转换为 exexec 统一的 ccxt symbol。

    优先读取显式 ``ccxt_symbol``；缺失时复用 :func:`exdata.symbols.to_ccxt_symbol`，
    确保交割合约保留 ``-YYMMDD`` 后缀且反向合约正确以 ``base`` 作为结算币种。
    """
    explicit = inst.get("ccxt_symbol")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    from exdata.symbols import to_ccxt_symbol

    market_type = str(inst.get("market_type") or "spot").strip().lower()
    return to_ccxt_symbol(dict(inst), market_type=market_type)


def instrument_from_exdata(
    spec: Mapping[str, Any],
    *,
    tiers_payload: Optional[Mapping[str, Any]] = None,
    leverage: Decimal = Decimal("1"),
    margin_mode: Optional[MarginMode] = None,
    funding_interval_hours: Decimal = Decimal("8"),
    unified_symbol: Optional[str] = None,
) -> InstrumentConfig:
    """从 ``exdata.api.instrument_spec`` 输出构建 :class:`InstrumentConfig`。"""
    market_type = str(spec.get("market_type") or "spot").strip().lower()
    exchange = str(spec.get("exchange") or "okx").strip().lower()
    symbol = unified_symbol or _to_ccxt_symbol(spec)
    step_size = to_decimal(spec.get("step_size") or spec.get("qty_step")) or Decimal("0.0001")
    tick_size = to_decimal(spec.get("tick_size") or spec.get("price_tick")) or Decimal("0.01")
    min_notional = to_decimal(spec.get("min_notional"))
    min_amount = to_decimal(spec.get("min_qty") or spec.get("min_amount"))
    ct_val = to_decimal(spec.get("contract_value") or spec.get("ctVal")) or Decimal("1")

    precision = MarketPrecision(
        amount_step=step_size,
        price_tick=tick_size,
        min_notional=min_notional,
        contract_size=ct_val,
        min_amount=min_amount,
    )

    tiers: Optional[List[Dict[str, Any]]] = None
    mmr = Decimal("0.005")
    if tiers_payload and isinstance(tiers_payload.get("tiers"), list):
        tiers = list(tiers_payload["tiers"])
        if tiers:
            first_mmr = to_decimal(tiers[0].get("maintenance_margin_rate"))
            if first_mmr is not None and Decimal("0") < first_mmr < Decimal("1"):
                mmr = first_mmr

    if margin_mode is None:
        margin_mode = MarginMode.CROSS if market_type == "futures" else MarginMode.SPOT

    is_inverse_val: Optional[bool]
    if spec.get("is_inverse") is not None:
        is_inverse_val = bool(spec.get("is_inverse"))
    elif spec.get("contract_type"):
        ctype = str(spec.get("contract_type")).strip().lower()
        if "inverse" in ctype:
            is_inverse_val = True
        elif "linear" in ctype:
            is_inverse_val = False
        else:
            is_inverse_val = None
    else:
        is_inverse_val = None

    max_lev = to_decimal(spec.get("max_leverage")) if spec.get("max_leverage") is not None else None

    return InstrumentConfig(
        symbol=symbol,
        exchange=exchange,
        market_type=market_type,
        precision=precision,
        is_inverse=is_inverse_val,
        leverage=leverage,
        max_leverage=max_lev,
        margin_mode=margin_mode,
        maintenance_margin_rate=mmr,
        tiers=tiers,
        funding_interval_hours=funding_interval_hours,
        base_currency=spec.get("base"),
        quote_currency=spec.get("quote"),
        settle_currency=spec.get("settle"),
    )


def align_bars_by_ts(series_by_symbol: Mapping[str, Sequence[Bar]]) -> Dict[str, List[Bar]]:
    """按时间戳 ``ts`` 对齐多个标的的 K 线（取公共时间戳交集，正序返回）。

    用于跨所/多标的回测，防止因切点不同造成的时间对齐错位。
    """
    if not series_by_symbol:
        return {}
    maps: Dict[str, Dict[int, Bar]] = {
        sym: {b.ts: b for b in bars}
        for sym, bars in series_by_symbol.items()
    }
    common_ts: Optional[set[int]] = None
    for m in maps.values():
        keys = set(m.keys())
        common_ts = keys if common_ts is None else (common_ts & keys)
    if not common_ts:
        return {sym: [] for sym in series_by_symbol}
    ordered_ts = sorted(common_ts)
    return {sym: [maps[sym][t] for t in ordered_ts] for sym in series_by_symbol}


def align_bars_cross_exchange(
    series_by_symbol: Mapping[str, Sequence[Bar]],
    *,
    mode: str = "asof",
    max_lag_ms: Optional[int] = None,
    reference_symbol: Optional[str] = None,
) -> Dict[str, List[Bar]]:
    """跨所/多标的因果时间对齐（支持 ``asof`` / ``union`` / ``intersection``）。

    解决 Binance 日线（00:00 UTC）与 OKX 日线（16:00 UTC）等切点不同导致
    :func:`align_bars_by_ts` 交集为空的问题，同时严格保持无前视（仅回溯
    ``bar.ts <= target_ts``）：

    * ``intersection``：等价于 :func:`align_bars_by_ts`。
    * ``asof``：以 ``reference_symbol``（或全标的覆盖后的公共时间轴）为基准，
      每个时间点 ``t`` 为各标的匹配最新一根 ``bar.ts <= t`` 的已收盘 K 线；
      若 ``bar.ts < t`` 且满足 ``t - bar.ts <= max_lag_ms``（未设上限则不限制），
      以该最新收盘价前向填充生成对齐到 ``t`` 的平盘延续 K 线（``volume=0``），
      保证严格无前视且时间戳一致。
    * ``union``：取所有标的的时间戳并集；某标的在时间点 ``t`` 尚未有首根 K 线时
      跳过该时间点（该标的仅输出已有数据后的时间点），已有历史数据时若该时间点缺失
      则以前一根收盘价平盘延续填充（``volume=0``）。
    """
    norm_mode = str(mode or "asof").strip().lower()
    if norm_mode not in ("intersection", "asof", "union"):
        raise ValueError(f"不支持的对齐模式: {mode!r}，可选: intersection | asof | union")
    if not series_by_symbol:
        return {}
    if norm_mode == "intersection":
        return align_bars_by_ts(series_by_symbol)
    if max_lag_ms is not None and max_lag_ms < 0:
        raise ValueError(f"max_lag_ms 不能为负: {max_lag_ms}")

    sorted_series: Dict[str, List[Bar]] = {}
    ts_lists: Dict[str, List[int]] = {}
    for sym, bars in series_by_symbol.items():
        dedup: Dict[int, Bar] = {b.ts: b for b in bars}
        ordered = [dedup[t] for t in sorted(dedup.keys())]
        sorted_series[sym] = ordered
        ts_lists[sym] = [b.ts for b in ordered]

    if any(not v for v in sorted_series.values()):
        if norm_mode == "asof":
            return {sym: [] for sym in series_by_symbol}

    def _make_carried_bar(src: Bar, target_ts: int, sym: str) -> Bar:
        if src.ts == target_ts:
            return src
        return Bar(
            ts=target_ts,
            open=src.close,
            high=src.close,
            low=src.close,
            close=src.close,
            volume=Decimal("0"),
            closed=True,
            symbol=src.symbol or sym,
            timeframe=src.timeframe,
            quote_volume=Decimal("0") if src.quote_volume is not None else None,
            taker_buy_volume=Decimal("0") if src.taker_buy_volume is not None else None,
            taker_buy_quote_volume=Decimal("0") if src.taker_buy_quote_volume is not None else None,
        )

    if norm_mode == "union":
        all_ts = sorted({t for lst in ts_lists.values() for t in lst})
        out: Dict[str, List[Bar]] = {sym: [] for sym in series_by_symbol}
        for sym in series_by_symbol:
            s_bars = sorted_series[sym]
            s_ts = ts_lists[sym]
            if not s_bars:
                continue
            for t in all_ts:
                pos = bisect.bisect_right(s_ts, t) - 1
                if pos < 0:
                    continue
                src = s_bars[pos]
                if max_lag_ms is not None and (t - src.ts) > max_lag_ms:
                    continue
                out[sym].append(_make_carried_bar(src, t, sym))
        return out

    # norm_mode == "asof"
    if reference_symbol is not None:
        if reference_symbol not in sorted_series:
            raise KeyError(f"reference_symbol 不在 series_by_symbol 中: {reference_symbol!r}")
        candidate_ts = list(ts_lists[reference_symbol])
    else:
        candidate_ts = sorted({t for lst in ts_lists.values() for t in lst})

    out_asof: Dict[str, List[Bar]] = {sym: [] for sym in series_by_symbol}
    for t in candidate_ts:
        matched: Dict[str, Bar] = {}
        ok = True
        for sym in series_by_symbol:
            s_bars = sorted_series[sym]
            s_ts = ts_lists[sym]
            pos = bisect.bisect_right(s_ts, t) - 1
            if pos < 0:
                ok = False
                break
            src = s_bars[pos]
            if max_lag_ms is not None and (t - src.ts) > max_lag_ms:
                ok = False
                break
            matched[sym] = _make_carried_bar(src, t, sym)
        if ok:
            for sym, bar in matched.items():
                out_asof[sym].append(bar)
    return out_asof


def bars_from_csv(
    path: str | Path,
    *,
    symbol: str = "",
    timeframe: str = "",
    include_unclosed: bool = False,
) -> List[Bar]:
    """从 CSV 文件读取 K 线（支持 ``ts,open,high,low,close,volume[,closed]``）。"""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            closed_raw = r.get("closed", "true").strip().lower()
            closed = closed_raw not in ("false", "0", "no")
            vol_raw = r.get("volume")
            if vol_raw is None or vol_raw == "":
                vol_raw = r.get("base_volume", "0")
            tbv_raw = r.get("taker_buy_volume")
            if tbv_raw is None or tbv_raw.strip() == "":
                tbv_raw = r.get("taker_buy_base_volume")
            tbv_val = tbv_raw if (tbv_raw is not None and tbv_raw.strip() != "") else None
            tbqv_raw = r.get("taker_buy_quote_volume")
            tbqv_val = tbqv_raw if (tbqv_raw is not None and tbqv_raw.strip() != "") else None
            rows.append({
                "ts": int(r["ts"]),
                "open": r["open"],
                "high": r["high"],
                "low": r["low"],
                "close": r["close"],
                "volume": vol_raw,
                "quote_volume": r.get("quote_volume") or None,
                "taker_buy_volume": tbv_val,
                "taker_buy_quote_volume": tbqv_val,
                "closed": closed,
                "symbol": r.get("symbol") or symbol,
                "timeframe": r.get("timeframe") or timeframe,
            })
    return bars_from_exdata(rows, symbol=symbol, timeframe=timeframe, include_unclosed=include_unclosed)


def bars_from_json(
    path: str | Path,
    *,
    symbol: str = "",
    timeframe: str = "",
    include_unclosed: bool = False,
) -> List[Bar]:
    """从 JSON 文件读取 K 线（支持纯数组或 ``{"klines": [...]}``）。"""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload["klines"] if isinstance(payload, dict) and "klines" in payload else payload
    return bars_from_exdata(rows, symbol=symbol, timeframe=timeframe, include_unclosed=include_unclosed)


def bars_to_json(bars: Sequence[Bar], path: str | Path) -> None:
    """将 Bar 序列序列化为 JSON 以便离线复现。"""
    data = [
        {
            "ts": b.ts,
            "open": str(b.open),
            "high": str(b.high),
            "low": str(b.low),
            "close": str(b.close),
            "volume": str(b.volume),
            "quote_volume": str(b.quote_volume) if b.quote_volume is not None else None,
            "taker_buy_volume": str(b.taker_buy_volume) if b.taker_buy_volume is not None else None,
            "taker_buy_quote_volume": (
                str(b.taker_buy_quote_volume) if b.taker_buy_quote_volume is not None else None
            ),
            "closed": b.closed,
            "symbol": b.symbol,
            "timeframe": b.timeframe,
        }
        for b in bars
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def fetch_backtest_dataset(
    symbol: str,
    *,
    exchange: Optional[str] = None,
    market_type: Optional[str] = None,
    timeframe: str = "1h",
    start_time: Optional[Any] = None,
    end_time: Optional[Any] = None,
    limit: int = 1000,
    leverage: Decimal = Decimal("1"),
    include_funding: bool = True,
    include_tiers: bool = True,
) -> Tuple[InstrumentConfig, List[Bar], List[FundingEvent]]:
    """通过 ``exdata.api`` 一站式拉取回测所需的标的规格、历史 K 线与历史资金费率。"""
    from exdata import api as exdata_api

    spec_resp = exdata_api.instrument_spec([symbol], exchange=exchange, market_type=market_type)
    spec = spec_resp["instruments"][0]
    ex_name = spec["exchange"]
    mt = spec["market_type"]
    unified_sym = _to_ccxt_symbol(spec)

    k_resp = exdata_api.klines(
        symbol,
        timeframe=timeframe,
        limit=limit,
        exchange=ex_name,
        market_type=mt,
        start_time=start_time,
        end_time=end_time,
    )
    bars = bars_from_exdata(k_resp["klines"], symbol=unified_sym, timeframe=k_resp["timeframe"])

    funding_events: List[FundingEvent] = []
    interval_h = Decimal("8")
    if mt == "futures" and include_funding:
        f_resp = exdata_api.funding(
            symbol,
            history_limit=limit,
            exchange=ex_name,
            market_type=mt,
            start_time=start_time,
            end_time=end_time,
        )
        cur = f_resp.get("current") or {}
        if cur.get("funding_interval_hours") is not None:
            interval_h = to_decimal(cur["funding_interval_hours"]) or Decimal("8")
        funding_events = funding_from_exdata(
            f_resp.get("history") or [],
            symbol=unified_sym,
            default_interval_hours=interval_h,
        )

    tiers_payload = None
    if mt == "futures" and include_tiers:
        try:
            tiers_payload = exdata_api.leverage_tiers(symbol, exchange=ex_name, market_type=mt)
        except Exception:
            tiers_payload = None

    inst_cfg = instrument_from_exdata(
        spec,
        tiers_payload=tiers_payload,
        leverage=leverage,
        funding_interval_hours=interval_h,
        unified_symbol=unified_sym,
    )
    return inst_cfg, bars, funding_events
