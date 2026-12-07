# -*- coding: utf-8 -*-
"""历史数据加载、校验、对齐与 exdata 桥接。

严格遵守本仓库数据口径不变式（见 ``docs/lessons.md``）：
1. 默认丢弃未收盘 K 线（``closed=False``），防止前视偏差与盘中假信号；
2. 跨所/多标的时间序列按毫秒时间戳 ``ts`` 对齐，避免 Binance 00:00 UTC 与
   OKX 16:00 UTC 日线切点错位造成的假价差；
3. 所有数值经 :func:`exexec.models.to_decimal` 转为 :class:`Decimal`。
"""

from __future__ import annotations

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
    """把 ``exdata.api.klines()`` 返回的列表转换成严格排序的 :class:`Bar` 序列。"""
    by_ts: Dict[int, Bar] = {}
    for row in rows:
        closed = row.get("closed", True)
        if not include_unclosed and closed is False:
            continue
        ts_raw = row.get("ts")
        if ts_raw is None:
            raise ValueError(f"K 线缺少 ts 字段: {row!r}")
        ts = int(ts_raw)
        bar = Bar(
            ts=ts,
            open=to_decimal(row["open"]),  # type: ignore[arg-type]
            high=to_decimal(row["high"]),  # type: ignore[arg-type]
            low=to_decimal(row["low"]),  # type: ignore[arg-type]
            close=to_decimal(row["close"]),  # type: ignore[arg-type]
            volume=to_decimal(row.get("volume", 0)) or Decimal("0"),
            closed=bool(closed),
            symbol=str(row.get("symbol") or symbol),
            timeframe=str(row.get("timeframe") or timeframe),
            quote_volume=to_decimal(row.get("quote_volume")),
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
    """将 exdata 的 instrument 字典转换为 exexec 统一的 ccxt symbol。"""
    base = str(inst.get("base") or "").strip()
    quote = str(inst.get("quote") or "").strip()
    market_type = str(inst.get("market_type") or "spot").strip().lower()
    if market_type == "spot":
        return f"{base}/{quote}"
    settle = str(inst.get("settle") or quote).strip()
    return f"{base}/{quote}:{settle}"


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

    return InstrumentConfig(
        symbol=symbol,
        exchange=exchange,
        market_type=market_type,
        precision=precision,
        is_inverse=(spec.get("contract_type") == "inverse") if spec.get("contract_type") else None,
        leverage=leverage,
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
            rows.append({
                "ts": int(r["ts"]),
                "open": r["open"],
                "high": r["high"],
                "low": r["low"],
                "close": r["close"],
                "volume": r.get("volume", "0"),
                "quote_volume": r.get("quote_volume") or None,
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
