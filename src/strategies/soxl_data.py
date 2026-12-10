# -*- coding: utf-8 -*-
"""M1: SOXL/USDT:USDT snapshot management, adapters, windows, and causal feed."""

from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from exbacktest.data import (
    bars_from_exdata as _raw_bars_from_exdata,
    funding_from_exdata,
    instrument_from_exdata,
)
from exbacktest.models import Bar, FundingEvent, InstrumentConfig
from exdata import api as exdata_api
from exdata import errors as exdata_errors
from exdata import exchanges as exdata_exchanges
from exdata import technicals as exdata_technicals
from exdata.transport import request_json
from exexec.models import MarginMode

SYMBOL = "SOXL/USDT:USDT"
NATIVE_SYMBOL = "SOXLUSDT"
EXCHANGE = "binance"
MARKET_TYPE = "futures"

TIMEFRAMES: Tuple[str, ...] = ("30m", "1h", "4h")
TF_MS: Dict[str, int] = {
    # 15m 只在 TwelveData 多年 bundle 里存在（2020-02-10 起），不进入默认 TIMEFRAMES，
    # 需要时显式按 "15m" 取用；加入映射仅为让 CausalMarketFeed / EvalWindow 能索引它。
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}
DAY_MS = 86_400_000

DATA_START_ISO = "2026-06-01T00:00:00Z"
DEFAULT_SNAPSHOT_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "soxl_usdt_fut_snapshot.json"
)


@dataclass(frozen=True)
class InstrumentSpec:
    """Generalized perpetual futures instrument specification (v4.0 multi-asset)."""

    symbol: str = SYMBOL
    native_symbol: str = NATIVE_SYMBOL
    exchange: str = EXCHANGE
    market_type: str = MARKET_TYPE
    base_currency: str = "SOXL"
    quote_currency: str = "USDT"
    settle_currency: str = "USDT"
    amount_step: Decimal = Decimal("0.01")
    price_tick: Decimal = Decimal("0.01")
    min_notional: Decimal = Decimal("5")
    min_amount: Decimal = Decimal("0.01")
    contract_size: Decimal = Decimal("1")
    maintenance_margin_rate: Decimal = Decimal("0.025")
    funding_interval_hours: Decimal = Decimal("8")
    trading_days_per_year: int = 252
    is_24x7: bool = False

    def to_instrument_config(self, *, leverage: float = 5.0) -> InstrumentConfig:
        from exexec.models import MarketPrecision

        return InstrumentConfig(
            symbol=self.symbol,
            exchange=self.exchange,
            market_type=self.market_type,
            precision=MarketPrecision(
                amount_step=self.amount_step,
                price_tick=self.price_tick,
                min_notional=self.min_notional,
                contract_size=self.contract_size,
                min_amount=self.min_amount,
            ),
            is_inverse=False,
            leverage=Decimal(str(leverage)),
            margin_mode=MarginMode.CROSS,
            maintenance_margin_rate=self.maintenance_margin_rate,
            funding_interval_hours=self.funding_interval_hours,
            base_currency=self.base_currency,
            quote_currency=self.quote_currency,
            settle_currency=self.settle_currency,
        )

    @classmethod
    def from_asset_profile(cls, profile: Any) -> "InstrumentSpec":
        sym = str(getattr(profile, "symbol", SYMBOL) or SYMBOL)
        base = sym.split("/", 1)[0].strip().upper() if "/" in sym else sym.upper()
        quote = "USDT"
        settle = "USDT"
        if "/" in sym:
            rhs = sym.split("/", 1)[1]
            if ":" in rhs:
                quote, settle = rhs.split(":", 1)
            else:
                quote = rhs
                settle = rhs
        native = f"{base}{quote.upper()}"
        pf = getattr(profile, "precision_fallback", None) or {}
        return cls(
            symbol=sym,
            native_symbol=native,
            exchange=str(getattr(profile, "exchange", EXCHANGE) or EXCHANGE),
            market_type=MARKET_TYPE,
            base_currency=base,
            quote_currency=quote.upper(),
            settle_currency=settle.upper(),
            amount_step=Decimal(str(pf.get("amount_step", "0.01"))),
            price_tick=Decimal(str(pf.get("price_tick", "0.01"))),
            min_notional=Decimal(str(pf.get("min_notional", "5"))),
            min_amount=Decimal(str(pf.get("min_amount", pf.get("amount_step", "0.01")))),
            contract_size=Decimal(str(pf.get("contract_size", "1"))),
            maintenance_margin_rate=Decimal(str(getattr(profile, "mmr", None) or "0.025")),
            funding_interval_hours=Decimal("8"),
            trading_days_per_year=int(getattr(profile, "trading_days_per_year", 252) or 252),
            is_24x7=bool(getattr(profile, "is_24x7", False)),
        )


SOXL_INSTRUMENT_SPEC = InstrumentSpec()


def make_instrument_spec(
    symbol: str = SYMBOL,
    *,
    asset_profile: Optional[Any] = None,
    **overrides: Any,
) -> InstrumentSpec:
    """Construct an ``InstrumentSpec`` from an ``AssetProfile`` or symbol defaults."""
    if asset_profile is not None:
        base_spec = InstrumentSpec.from_asset_profile(asset_profile)
    elif symbol == SYMBOL:
        base_spec = SOXL_INSTRUMENT_SPEC
    else:
        base = symbol.split("/", 1)[0].strip().upper() if "/" in symbol else symbol.upper()
        quote = "USDT"
        settle = "USDT"
        if "/" in symbol:
            rhs = symbol.split("/", 1)[1]
            if ":" in rhs:
                quote, settle = rhs.split(":", 1)
            else:
                quote = rhs
                settle = rhs
        base_spec = InstrumentSpec(
            symbol=symbol,
            native_symbol=f"{base}{quote.upper()}",
            base_currency=base,
            quote_currency=quote.upper(),
            settle_currency=settle.upper(),
        )
    if not overrides:
        return base_spec
    from dataclasses import replace
    return replace(base_spec, **overrides)


def parse_utc_ms(val: Any) -> int:
    """Parse ISO8601 UTC string or epoch ms into UTC epoch milliseconds."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return int(val)
    ms = exdata_exchanges.parse_time_ms(val)
    if ms is None:
        raise ValueError(f"Cannot parse UTC timestamp: {val!r}")
    return int(ms)


def ms_to_iso(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


# ---------------------------------------------------------------------------
# Evaluation Windows (SPEC §1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalWindow:
    """Exact UTC evaluation window with price warmup bounds."""

    name: str
    label: str
    eval_start_ts: int
    eval_end_decision_ts: int
    warmup_start_ts: int

    def filter_bars(
        self, bars: Sequence[Bar], timeframe: str
    ) -> Tuple[List[Bar], List[Bar]]:
        """Return (window_bars_with_warmup, eval_only_bars) for `timeframe`.

        All timeframes enforce:
          - closed bars only
          - warmup_start_ts <= bar.ts
          - bar.ts + TF_MS[timeframe] <= eval_end_decision_ts
        """
        tf_ms = TF_MS[timeframe]
        window_bars = [
            b
            for b in bars
            if b.closed
            and self.warmup_start_ts <= b.ts
            and b.ts + tf_ms <= self.eval_end_decision_ts
        ]
        eval_bars = [b for b in window_bars if b.ts >= self.eval_start_ts]
        return window_bars, eval_bars

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "eval_start_ts": self.eval_start_ts,
            "eval_start_iso": ms_to_iso(self.eval_start_ts),
            "eval_end_decision_ts": self.eval_end_decision_ts,
            "eval_end_decision_iso": ms_to_iso(self.eval_end_decision_ts),
            "warmup_start_ts": self.warmup_start_ts,
            "warmup_start_iso": ms_to_iso(self.warmup_start_ts),
        }


W1 = EvalWindow(
    name="W1",
    label="Classic two-way range",
    eval_start_ts=parse_utc_ms("2026-08-29T00:00:00Z"),
    eval_end_decision_ts=parse_utc_ms("2026-09-18T04:00:00Z"),
    warmup_start_ts=parse_utc_ms("2026-08-29T00:00:00Z") - 30 * DAY_MS,
)
W2 = EvalWindow(
    name="W2",
    label="Range-to-crash (-39%)",
    eval_start_ts=parse_utc_ms("2026-09-28T00:00:00Z"),
    eval_end_decision_ts=parse_utc_ms("2026-10-18T04:00:00Z"),
    warmup_start_ts=parse_utc_ms("2026-09-28T00:00:00Z") - 30 * DAY_MS,
)
W3 = EvalWindow(
    name="W3",
    label="High-vol wide range",
    eval_start_ts=parse_utc_ms("2026-11-07T00:00:00Z"),
    eval_end_decision_ts=parse_utc_ms("2026-11-22T04:00:00Z"),
    warmup_start_ts=parse_utc_ms("2026-11-07T00:00:00Z") - 30 * DAY_MS,
)
W4 = EvalWindow(
    name="W4",
    label="5-month full stress test",
    eval_start_ts=parse_utc_ms("2026-07-05T00:00:00Z"),
    eval_end_decision_ts=parse_utc_ms("2026-12-06T04:00:00Z"),
    warmup_start_ts=parse_utc_ms(DATA_START_ISO),
)
W_LS_DEFAULT = EvalWindow(
    name="W_LS",
    label="Full L/S + OI covered 30-day window",
    eval_start_ts=parse_utc_ms("2026-11-07T00:00:00Z"),
    eval_end_decision_ts=parse_utc_ms("2026-12-06T20:00:00Z"),
    warmup_start_ts=parse_utc_ms("2026-11-07T00:00:00Z") - 30 * DAY_MS,
)


def make_w_ls(snapshot_or_meta: Any) -> EvalWindow:
    """Dynamically bind W_LS to snapshot derivatives coverage metadata."""
    if isinstance(snapshot_or_meta, SOXLSnapshot):
        meta = snapshot_or_meta.metadata
    elif isinstance(snapshot_or_meta, Mapping):
        meta = snapshot_or_meta.get("metadata", snapshot_or_meta)
    else:
        return W_LS_DEFAULT

    deriv_start = meta.get("derivatives_coverage_start_ts")
    ls_start = meta.get("ls_start_ts")
    end_ts = meta.get("latest_common_closed_decision_ts")
    starts = [int(x) for x in (deriv_start, ls_start) if x is not None]
    if not starts or end_ts is None:
        return W_LS_DEFAULT
    eval_start = max(starts)
    return EvalWindow(
        name="W_LS",
        label="Full L/S + OI covered 30-day window",
        eval_start_ts=eval_start,
        eval_end_decision_ts=int(end_ts),
        warmup_start_ts=eval_start - 30 * DAY_MS,
    )


def get_eval_windows(
    snapshot: Optional["SOXLSnapshot"] = None,
) -> Dict[str, EvalWindow]:
    w_ls = make_w_ls(snapshot) if snapshot is not None else W_LS_DEFAULT
    return {
        "W1": W1,
        "W2": W2,
        "W3": W3,
        "W4": W4,
        "W_LS": w_ls,
    }


def compute_bh_return_pct(eval_bars: Sequence[Bar]) -> Optional[Decimal]:
    """Buy & Hold return (%) from first bar open to last bar close."""
    if not eval_bars:
        return None
    first_open = eval_bars[0].open
    if first_open <= Decimal("0"):
        return None
    return (eval_bars[-1].close - first_open) / first_open * Decimal("100")


# ---------------------------------------------------------------------------
# Data Adapters (exdata <-> exbacktest Bar / Technicals)
# ---------------------------------------------------------------------------

def normalize_exdata_kline_rows(
    rows: Iterable[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Inject ``volume`` from ``base_volume`` while preserving ``quote_volume``."""
    out: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if item.get("volume") is None:
            bv = item.get("base_volume")
            item["volume"] = 0 if bv is None else bv
        out.append(item)
    return out


def bars_from_exdata_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    symbol: str = SYMBOL,
    timeframe: str = "",
    include_unclosed: bool = False,
) -> List[Bar]:
    """Convert exdata klines into sorted ``Bar`` list with non-zero base volume."""
    normalized = normalize_exdata_kline_rows(rows)
    return _raw_bars_from_exdata(
        normalized,
        symbol=symbol,
        timeframe=timeframe,
        include_unclosed=include_unclosed,
    )


def bars_to_exdata_series(bars: Sequence[Bar]) -> List[Dict[str, Any]]:
    """Map ``Bar`` sequence to ``exdata.technicals.to_series()`` format."""
    rows = [
        {
            "ts": b.ts,
            "open": float(b.open),
            "high": float(b.high),
            "low": float(b.low),
            "close": float(b.close),
            "base_volume": float(b.volume),
            "quote_volume": (
                float(b.quote_volume)
                if b.quote_volume is not None
                else float(b.volume * b.close)
            ),
            "closed": b.closed,
        }
        for b in bars
    ]
    return exdata_technicals.to_series(rows)


def build_funding_events(
    funding_rows: Iterable[Mapping[str, Any]],
    *,
    symbol: str = SYMBOL,
    interval_hours: Decimal = Decimal("8"),
) -> List[FundingEvent]:
    """Build sorted ``FundingEvent`` list for ``BacktestEngine``."""
    return funding_from_exdata(
        funding_rows,
        symbol=symbol,
        default_interval_hours=interval_hours,
    )


def build_instrument_config(
    snapshot_or_spec: Any,
    *,
    leverage: Decimal = Decimal("5"),
    margin_mode: MarginMode = MarginMode.CROSS,
) -> InstrumentConfig:
    """Construct ``InstrumentConfig`` preserving Binance SOXLUSDT precision & tiers."""
    if isinstance(snapshot_or_spec, SOXLSnapshot):
        spec = snapshot_or_spec.instrument_spec
        tiers_payload = snapshot_or_spec.leverage_tiers
        fi = snapshot_or_spec.funding_info or {}
        interval_h = Decimal(str(fi.get("funding_interval_hours") or "8"))
    elif isinstance(snapshot_or_spec, Mapping) and "instrument_spec" in snapshot_or_spec:
        spec = snapshot_or_spec["instrument_spec"]
        tiers_payload = snapshot_or_spec.get("leverage_tiers")
        fi = snapshot_or_spec.get("funding_info") or {}
        interval_h = Decimal(str(fi.get("funding_interval_hours") or "8"))
    else:
        spec = snapshot_or_spec
        tiers_payload = None
        interval_h = Decimal("8")

    return instrument_from_exdata(
        spec,
        tiers_payload=tiers_payload,
        leverage=leverage,
        margin_mode=margin_mode,
        funding_interval_hours=interval_h,
        unified_symbol=SYMBOL,
    )


# ---------------------------------------------------------------------------
# Binance Fetch & Snapshot Serialization
# ---------------------------------------------------------------------------

def _fetch_klines_chunked(
    tf: str, start_ms: int, end_ms: int
) -> List[Dict[str, Any]]:
    tf_ms = TF_MS[tf]
    chunk_span = 4500 * tf_ms
    by_ts: Dict[int, Dict[str, Any]] = {}
    cursor = start_ms
    while cursor <= end_ms:
        chunk_end = min(end_ms, cursor + chunk_span - 1)
        resp = exdata_api.klines(
            SYMBOL,
            timeframe=tf,
            limit=5000,
            exchange=EXCHANGE,
            market_type=MARKET_TYPE,
            start_time=cursor,
            end_time=chunk_end,
        )
        for row in resp.get("klines", []):
            if row.get("closed") is True and row.get("ts") is not None:
                ts = int(row["ts"])
                if ts + tf_ms <= end_ms or row.get("closed") is True:
                    by_ts[ts] = row
        cursor = chunk_end + 1
    return [by_ts[t] for t in sorted(by_ts)]


def _fetch_funding_chunked(start_ms: int, end_ms: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    first = exdata_api.funding(
        SYMBOL,
        history_limit=5000,
        exchange=EXCHANGE,
        market_type=MARKET_TYPE,
        start_time=start_ms,
        end_time=end_ms,
    )
    info = first.get("current") or {}
    by_ts: Dict[int, Dict[str, Any]] = {}
    for row in first.get("history") or []:
        if row.get("ts") is not None:
            by_ts[int(row["ts"])] = row

    # In case history ever exceeds 5000 items, paginate forward from last_ts + 1
    rows = [by_ts[t] for t in sorted(by_ts)]
    while len(first.get("history") or []) >= 5000 and rows:
        next_start = int(rows[-1]["ts"]) + 1
        if next_start > end_ms:
            break
        nxt = exdata_api.funding(
            SYMBOL,
            history_limit=5000,
            exchange=EXCHANGE,
            market_type=MARKET_TYPE,
            start_time=next_start,
            end_time=end_ms,
        )
        hist = nxt.get("history") or []
        if not hist:
            break
        added = 0
        for row in hist:
            ts = row.get("ts")
            if ts is not None and int(ts) not in by_ts:
                by_ts[int(ts)] = row
                added += 1
        if added == 0:
            break
        rows = [by_ts[t] for t in sorted(by_ts)]
    return info, rows


_DERIVATIVES_ENDPOINTS: Dict[str, str] = {
    "open_interest": "/futures/data/openInterestHist",
    "global_account_ratio": "/futures/data/globalLongShortAccountRatio",
    "top_account_ratio": "/futures/data/topLongShortAccountRatio",
    "top_position_ratio": "/futures/data/topLongShortPositionRatio",
    "taker_buy_sell": "/futures/data/takerlongshortRatio",
}


def _parse_derivatives_row(series_name: str, row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    ts_raw = row.get("timestamp")
    if ts_raw is None:
        return None
    ts = int(ts_raw)
    dt_iso = ms_to_iso(ts)
    if series_name == "open_interest":
        return {
            "ts": ts,
            "datetime": dt_iso,
            "oi_base": exdata_exchanges._f(row.get("sumOpenInterest")),
            "oi_quote": exdata_exchanges._f(row.get("sumOpenInterestValue")),
        }
    if series_name == "taker_buy_sell":
        return {
            "ts": ts,
            "datetime": dt_iso,
            "buy_sell_ratio": exdata_exchanges._f(row.get("buySellRatio")),
            "buy_volume": exdata_exchanges._f(row.get("buyVol")),
            "sell_volume": exdata_exchanges._f(row.get("sellVol")),
        }
    return {
        "ts": ts,
        "datetime": dt_iso,
        "long_short_ratio": exdata_exchanges._f(row.get("longShortRatio")),
        "long_account": exdata_exchanges._f(row.get("longAccount")),
        "short_account": exdata_exchanges._f(row.get("shortAccount")),
    }


def _is_http_400_error(exc: Exception) -> bool:
    if isinstance(exc, exdata_errors.ExDataError):
        detail = getattr(exc, "detail", {}) or {}
        if detail.get("status") == 400:
            return True
        if "HTTP 400" in str(exc):
            return True
    return False


def _fetch_derivatives_series(
    series_name: str, tf: str, start_ms: int, end_ms: int
) -> List[Dict[str, Any]]:
    """Paginate Binance /futures/data/* in <= 450*period_ms chunks within 30d window."""
    path = _DERIVATIVES_ENDPOINTS[series_name]
    url = exdata_exchanges.BINANCE_FUT + path
    period_ms = TF_MS[tf]
    chunk_span = 450 * period_ms
    # Start near 30d boundary (29.9d) so Nov 7 00:00Z is captured if still retained;
    # gracefully step forward if edge chunk returns HTTP 400.
    ret_floor = end_ms - int(29.9 * DAY_MS)
    c_start = max(start_ms, ret_floor)
    # Align c_start up to period boundary only if stepping past 400 fails;
    # first try exact c_start so 00:00Z points are never missed.
    by_ts: Dict[int, Dict[str, Any]] = {}

    while c_start <= end_ms:
        c_end = min(end_ms, c_start + chunk_span - 1)
        params = {
            "symbol": NATIVE_SYMBOL,
            "period": tf,
            "startTime": c_start,
            "endTime": c_end,
            "limit": 500,
        }
        try:
            rows = request_json("binance", url, params=params, ttl=0.0, timeout=20)
        except exdata_errors.ExDataError as exc:
            if _is_http_400_error(exc):
                # Edge chunk hit Binance 30d retention cutoff -> advance forward cleanly
                step = max(period_ms, 3_600_000)
                c_start = min(c_end + 1, c_start + step)
                if c_start > end_ms:
                    break
                continue
            raise

        if isinstance(rows, list):
            for r in rows:
                parsed = _parse_derivatives_row(series_name, r)
                if parsed is not None:
                    by_ts[parsed["ts"]] = parsed
        c_start = c_end + 1

    return [by_ts[t] for t in sorted(by_ts)]


def fetch_soxl_snapshot_payload(now_ms: Optional[int] = None) -> Dict[str, Any]:
    """Fetch complete SOXL/USDT:USDT dataset from Binance Futures."""
    now = int(now_ms) if now_ms is not None else exdata_exchanges._now_ms()
    start_ms = parse_utc_ms(DATA_START_ISO)

    spec_resp = exdata_api.instrument_spec(
        [SYMBOL], exchange=EXCHANGE, market_type=MARKET_TYPE
    )
    inst_spec = spec_resp["instruments"][0]
    tiers_resp = exdata_api.leverage_tiers(
        SYMBOL, exchange=EXCHANGE, market_type=MARKET_TYPE
    )

    klines: Dict[str, List[Dict[str, Any]]] = {}
    for tf in ("4h", "1h", "30m"):
        klines[tf] = _fetch_klines_chunked(tf, start_ms, now)

    funding_info, funding_history = _fetch_funding_chunked(start_ms, now)

    open_interest: Dict[str, List[Dict[str, Any]]] = {}
    long_short: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for tf in ("30m", "1h", "4h"):
        open_interest[tf] = _fetch_derivatives_series("open_interest", tf, start_ms, now)
        long_short[tf] = {}
        for s_name in (
            "global_account_ratio",
            "top_account_ratio",
            "top_position_ratio",
            "taker_buy_sell",
        ):
            long_short[tf][s_name] = _fetch_derivatives_series(s_name, tf, start_ms, now)

    # Compute exact coverage metadata
    latest_common_closed_decision_ts = min(
        int(klines[tf][-1]["ts"]) + TF_MS[tf]
        for tf in TIMEFRAMES
        if klines.get(tf)
    )

    oi_starts = [
        int(open_interest[tf][0]["ts"])
        for tf in TIMEFRAMES
        if open_interest.get(tf)
    ]
    derivatives_coverage_start_ts = max(oi_starts) if oi_starts else None

    ls_starts: List[int] = []
    for tf in TIMEFRAMES:
        for s_name in (
            "global_account_ratio",
            "top_account_ratio",
            "top_position_ratio",
            "taker_buy_sell",
        ):
            series = long_short.get(tf, {}).get(s_name) or []
            if series:
                ls_starts.append(int(series[0]["ts"]))
    ls_start_ts = max(ls_starts) if ls_starts else None

    # Build window metadata (using dynamic W_LS from snapshot coverage)
    w_ls_meta = make_w_ls(
        {
            "derivatives_coverage_start_ts": derivatives_coverage_start_ts,
            "ls_start_ts": ls_start_ts,
            "latest_common_closed_decision_ts": latest_common_closed_decision_ts,
        }
    )
    windows_meta = {
        w.name: w.to_dict() for w in (W1, W2, W3, W4, w_ls_meta)
    }

    klines_coverage = {
        tf: {
            "count": len(rows),
            "first_ts": rows[0]["ts"] if rows else None,
            "first_iso": ms_to_iso(rows[0]["ts"]) if rows else None,
            "last_ts": rows[-1]["ts"] if rows else None,
            "last_iso": ms_to_iso(rows[-1]["ts"]) if rows else None,
            "last_decision_ts": (rows[-1]["ts"] + TF_MS[tf]) if rows else None,
            "last_decision_iso": ms_to_iso(rows[-1]["ts"] + TF_MS[tf]) if rows else None,
        }
        for tf, rows in klines.items()
    }

    derivatives_coverage = {
        "open_interest": {
            tf: {
                "count": len(rows),
                "first_ts": rows[0]["ts"] if rows else None,
                "first_iso": ms_to_iso(rows[0]["ts"]) if rows else None,
                "last_ts": rows[-1]["ts"] if rows else None,
                "last_iso": ms_to_iso(rows[-1]["ts"]) if rows else None,
            }
            for tf, rows in open_interest.items()
        },
        "long_short": {
            tf: {
                s_name: {
                    "count": len(rows),
                    "first_ts": rows[0]["ts"] if rows else None,
                    "first_iso": ms_to_iso(rows[0]["ts"]) if rows else None,
                    "last_ts": rows[-1]["ts"] if rows else None,
                    "last_iso": ms_to_iso(rows[-1]["ts"]) if rows else None,
                }
                for s_name, rows in tf_dict.items()
            }
            for tf, tf_dict in long_short.items()
        },
    }

    metadata = {
        "snapshot_ts": now,
        "snapshot_iso": ms_to_iso(now),
        "symbol": SYMBOL,
        "native_symbol": NATIVE_SYMBOL,
        "exchange": EXCHANGE,
        "market_type": MARKET_TYPE,
        "data_start_iso": DATA_START_ISO,
        "derivatives_coverage_start_ts": derivatives_coverage_start_ts,
        "derivatives_coverage_start_iso": ms_to_iso(derivatives_coverage_start_ts),
        "ls_start_ts": ls_start_ts,
        "ls_start_iso": ms_to_iso(ls_start_ts),
        "latest_common_closed_decision_ts": latest_common_closed_decision_ts,
        "latest_common_closed_decision_iso": ms_to_iso(latest_common_closed_decision_ts),
        "klines_coverage": klines_coverage,
        "funding_coverage": {
            "count": len(funding_history),
            "first_ts": funding_history[0]["ts"] if funding_history else None,
            "first_iso": ms_to_iso(funding_history[0]["ts"]) if funding_history else None,
            "last_ts": funding_history[-1]["ts"] if funding_history else None,
            "last_iso": ms_to_iso(funding_history[-1]["ts"]) if funding_history else None,
        },
        "derivatives_coverage": derivatives_coverage,
        "windows": windows_meta,
        "api_retention_notes": {
            "klines": (
                "Binance /fapi/v1/klines allows 1500/call and exdata caps paginated calls at "
                "5000 bars; fetched via chunked <=4500-bar windows from 2026-06-01T00:00:00Z, "
                "filtered closed=True."
            ),
            "funding": (
                "Binance /fapi/v1/fundingRate retains full history since listing; "
                "8h settlement interval (00:00Z/08:00Z/16:00Z)."
            ),
            "futures_data": (
                "Binance /futures/data/* (openInterestHist, globalLongShortAccountRatio, "
                "topLongShortAccountRatio, topLongShortPositionRatio, takerlongshortRatio) "
                "retains strictly ~30 days and caps each response at 500 points (returning latest "
                "500 if window > 500). Paginated forward in <=450*period_ms chunks. "
                "OI and ratio series are point-in-time snapshots (available_ts = ts); "
                "taker_buy_sell is an interval aggregate (available_ts = ts + period_ms)."
            ),
        },
    }

    return {
        "metadata": metadata,
        "instrument_spec": inst_spec,
        "leverage_tiers": tiers_resp,
        "funding_info": funding_info,
        "klines": klines,
        "funding": funding_history,
        "open_interest": open_interest,
        "long_short": long_short,
    }


def save_soxl_snapshot(
    payload: Mapping[str, Any], path: str | Path = DEFAULT_SNAPSHOT_PATH
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def fetch_and_save_soxl_snapshot(
    path: str | Path = DEFAULT_SNAPSHOT_PATH,
    *,
    refresh: bool = False,
) -> Path:
    """Fetch and write snapshot JSON unless valid file already exists and refresh=False."""
    out_path = Path(path)
    if not refresh and is_valid_snapshot_file(out_path):
        return out_path
    payload = fetch_soxl_snapshot_payload()
    return save_soxl_snapshot(payload, out_path)


def is_valid_snapshot_file(path: str | Path) -> bool:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False
    required = ("metadata", "instrument_spec", "leverage_tiers", "klines", "funding", "open_interest", "long_short")
    if not isinstance(data, dict) or any(k not in data for k in required):
        return False
    klines = data.get("klines") or {}
    return all(isinstance(klines.get(tf), list) and len(klines[tf]) > 0 for tf in TIMEFRAMES)


@dataclass
class SOXLSnapshot:
    """Loaded in-memory SOXL/USDT:USDT dataset."""

    metadata: Dict[str, Any]
    instrument_spec: Dict[str, Any]
    leverage_tiers: Dict[str, Any]
    funding_info: Dict[str, Any]
    klines_raw: Dict[str, List[Dict[str, Any]]]
    bars_by_tf: Dict[str, List[Bar]]
    funding_raw: List[Dict[str, Any]]
    funding_events: List[FundingEvent]
    open_interest: Dict[str, List[Dict[str, Any]]]
    long_short: Dict[str, Dict[str, List[Dict[str, Any]]]]

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "SOXLSnapshot":
        klines_raw = {
            tf: list(payload["klines"][tf]) for tf in TIMEFRAMES
        }
        bars_by_tf = {
            tf: bars_from_exdata_rows(klines_raw[tf], symbol=SYMBOL, timeframe=tf)
            for tf in TIMEFRAMES
        }
        funding_raw = sorted(
            [dict(r) for r in (payload.get("funding") or []) if r.get("ts") is not None],
            key=lambda r: int(r["ts"]),
        )
        fi = dict(payload.get("funding_info") or {})
        interval_h = Decimal(str(fi.get("funding_interval_hours") or "8"))
        funding_events = build_funding_events(
            funding_raw, symbol=SYMBOL, interval_hours=interval_h
        )
        open_interest = {
            tf: sorted(
                [dict(r) for r in (payload.get("open_interest", {}).get(tf) or [])],
                key=lambda r: int(r["ts"]),
            )
            for tf in TIMEFRAMES
        }
        long_short: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        raw_ls = payload.get("long_short") or {}
        for tf in TIMEFRAMES:
            tf_dict = raw_ls.get(tf) or {}
            long_short[tf] = {
                s_name: sorted(
                    [dict(r) for r in (tf_dict.get(s_name) or [])],
                    key=lambda r: int(r["ts"]),
                )
                for s_name in (
                    "global_account_ratio",
                    "top_account_ratio",
                    "top_position_ratio",
                    "taker_buy_sell",
                )
            }
        return cls(
            metadata=dict(payload["metadata"]),
            instrument_spec=dict(payload["instrument_spec"]),
            leverage_tiers=dict(payload["leverage_tiers"]),
            funding_info=fi,
            klines_raw=klines_raw,
            bars_by_tf=bars_by_tf,
            funding_raw=funding_raw,
            funding_events=funding_events,
            open_interest=open_interest,
            long_short=long_short,
        )


def load_soxl_snapshot(
    path: str | Path = DEFAULT_SNAPSHOT_PATH,
    *,
    refresh: bool = False,
) -> SOXLSnapshot:
    """Load cached snapshot JSON (or fetch when missing / refresh=True)."""
    target = Path(path)
    if refresh or not target.exists():
        fetch_and_save_soxl_snapshot(target, refresh=True)
    with open(target, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return SOXLSnapshot.from_payload(payload)


# ---------------------------------------------------------------------------
# Fast Causal Technicals & CausalMarketFeed
# ---------------------------------------------------------------------------


class _CausalTFIndex:
    """Precomputed strictly-causal left-to-right technical state for one timeframe.

    Every entry at index ``i`` depends exclusively on bars ``0..i`` (and fractal
    pivots at ``j`` are only exposed once ``j <= i - 2``), guaranteeing zero
    lookahead and exact parity with ``exdata.technicals.compute(series[:i+1])``.
    """

    def __init__(self, bars: List[Bar], timeframe: str) -> None:
        self.bars = bars
        self.timeframe = timeframe
        self.tf_ms = TF_MS[timeframe]
        self.close_ts = [b.ts + self.tf_ms for b in bars]
        self.series = bars_to_exdata_series(bars)
        self.ann_bars = exdata_technicals.annualization_bars(timeframe)

        n = len(self.series)
        self.n = n
        self.ts_arr = [r["ts"] for r in self.series]
        self.o_arr = [r["o"] for r in self.series]
        self.h_arr = [r["h"] for r in self.series]
        self.l_arr = [r["l"] for r in self.series]
        self.c_arr = [r["c"] for r in self.series]
        self.bv_arr = [r["bv"] for r in self.series]
        self.qv_arr = [r["qv"] for r in self.series]
        self.tp_arr = [(r["h"] + r["l"] + r["c"]) / 3.0 for r in self.series]
        self.closed_arr = [r["closed"] for r in self.series]

        # Incremental EMAs (20, 50, 200)
        self.ema20 = self._build_ema(20)
        self.ema50 = self._build_ema(50)
        self.ema200 = self._build_ema(200)

        # Incremental MACD (12, 26, 9) raw tuples: (cur, prev, cur_s, prev_s, macd_bars)
        self.macd_raw = self._build_macd_raw(12, 26, 9)

        # Incremental RSI (14) raw floats
        self.rsi14_raw = self._build_rsi_raw(14)

        # Incremental ATR (14) + ATR% + ADX (14) raw tuples: (adx, dip, dim)
        self.atr14, self.atr_pct, self.adx14_raw = self._build_atr_adx_raw(14)

        # Incremental Bollinger (20, 2.0) raw tuples: (mid, sd, bw)
        self.bb_mid_sd, self.bb_width = self._build_bollinger_raw(20, 2.0)

        # Incremental realized log-returns
        self.log_rets: List[Optional[float]] = [None] * n
        for i in range(1, n):
            pc = self.c_arr[i - 1]
            cc = self.c_arr[i]
            if pc and pc > 0 and cc > 0:
                self.log_rets[i] = math.log(cc / pc)

        # Incremental volume stats (n=20) & VWAP (n=50)
        self.vol_vals = [
            self.qv_arr[i] if self.qv_arr[i] is not None else self.bv_arr[i]
            for i in range(n)
        ]
        self.vp_vols = [
            self.bv_arr[i] if self.bv_arr[i] is not None else self.qv_arr[i]
            for i in range(n)
        ]
        self.vwap50_raw = self._build_vwap_raw(50)

        # Precomputed fractals (left=2, right=2) indexed by pivot bar i
        # Pivot at i is causally confirmed iff i <= idx - 3 (i.e., i + 2 <= idx - 1)
        self.high_fractals: List[Tuple[int, float, int]] = []
        self.low_fractals: List[Tuple[int, float, int]] = []
        r_fn = exdata_technicals._r
        for i in range(2, n - 2):
            hi = self.h_arr[i]
            lo = self.l_arr[i]
            if (
                hi >= self.h_arr[i - 2]
                and hi >= self.h_arr[i - 1]
                and hi >= self.h_arr[i + 1]
                and hi >= self.h_arr[i + 2]
            ):
                self.high_fractals.append((i, r_fn(hi), self.ts_arr[i]))
            if (
                lo <= self.l_arr[i - 2]
                and lo <= self.l_arr[i - 1]
                and lo <= self.l_arr[i + 1]
                and lo <= self.l_arr[i + 2]
            ):
                self.low_fractals.append((i, r_fn(lo), self.ts_arr[i]))
        self.high_frac_idx = [x[0] for x in self.high_fractals]
        self.low_frac_idx = [x[0] for x in self.low_fractals]

        # Precomputed causal prev_day_levels at each index i
        self.prev_day: List[Optional[Dict[str, Any]]] = self._build_prev_day()

        # Precomputed causal gap values (o[i] - c[i-1]) / c[i-1] * 100
        self.gap_items: List[Optional[Dict[str, Any]]] = [None] * n
        for i in range(1, n):
            pc = self.c_arr[i - 1]
            if pc:
                self.gap_items[i] = {
                    "ts": self.ts_arr[i],
                    "gap_pct": r_fn((self.o_arr[i] - pc) / pc * 100.0, 4),
                }

        # Precompute O(N log 200) causal percentiles & O(N) vol20 averages without upfront rounding
        self.atr_pctile_raw, self.bw_pctile_raw = self._build_pctiles_raw(lookback=200)
        self.vol20_avg_raw = self._build_vol20_avg_raw()

    def _build_ema(self, period: int) -> List[Optional[float]]:
        out: List[Optional[float]] = [None] * self.n
        if self.n < period:
            return out
        k = 2.0 / (period + 1)
        e = sum(self.c_arr[:period]) / period
        out[period - 1] = e
        for i in range(period, self.n):
            e = self.c_arr[i] * k + e * (1.0 - k)
            out[i] = e
        return out

    def _build_macd_raw(
        self, fast: int, slow: int, signal: int
    ) -> List[Optional[Tuple[float, float, float, float, int]]]:
        out: List[Optional[Tuple[float, float, float, float, int]]] = [None] * self.n
        if self.n < slow + signal:
            return out
        ef = self._build_ema(fast)
        es = self._build_ema(slow)
        line: List[float] = []
        line_idx: List[int] = []
        for i in range(self.n):
            if ef[i] is not None and es[i] is not None:
                line.append(ef[i] - es[i])  # type: ignore[operator]
                line_idx.append(i)
        if len(line) < signal:
            return out
        k = 2.0 / (signal + 1)
        sig = sum(line[:signal]) / signal
        sigs: List[Optional[float]] = [None] * len(line)
        sigs[signal - 1] = sig
        for j in range(signal, len(line)):
            sig = line[j] * k + sig * (1.0 - k)
            sigs[j] = sig
        for j in range(signal, len(line)):
            bar_i = line_idx[j]
            if bar_i + 1 < slow + signal:
                continue
            cur_s = sigs[j]
            prev_s = sigs[j - 1]
            if cur_s is None or prev_s is None:
                continue
            out[bar_i] = (line[j], line[j - 1], cur_s, prev_s, j + 1)
        return out

    def _build_rsi_raw(self, period: int) -> List[Optional[float]]:
        out: List[Optional[float]] = [None] * self.n
        if self.n < period + 1:
            return out
        gains: List[float] = []
        losses: List[float] = []
        for i in range(1, self.n):
            d = self.c_arr[i] - self.c_arr[i - 1]
            gains.append(max(d, 0.0))
            losses.append(max(-d, 0.0))
        ag = sum(gains[:period]) / period
        al = sum(losses[:period]) / period

        def _calc_rsi(g: float, l: float) -> float:
            if l == 0.0 and g == 0.0:
                return 50.0
            if l == 0.0:
                return 100.0
            return 100.0 - 100.0 / (1.0 + g / l)

        out[period] = _calc_rsi(ag, al)
        for j in range(period, len(gains)):
            ag = (ag * (period - 1) + gains[j]) / period
            al = (al * (period - 1) + losses[j]) / period
            out[j + 1] = _calc_rsi(ag, al)
        return out

    def _build_atr_adx_raw(
        self, period: int
    ) -> Tuple[
        List[Optional[float]],
        List[Optional[float]],
        List[Optional[Tuple[float, float, float]]],
    ]:
        atr_out: List[Optional[float]] = [None] * self.n
        atr_pct_out: List[Optional[float]] = [None] * self.n
        adx_out: List[Optional[Tuple[float, float, float]]] = [None] * self.n
        if self.n < period + 1:
            return atr_out, atr_pct_out, adx_out

        trs: List[float] = []
        dps: List[float] = []
        dms: List[float] = []
        for i in range(1, self.n):
            h, l = self.h_arr[i], self.l_arr[i]
            pc = self.c_arr[i - 1]
            ph, pl = self.h_arr[i - 1], self.l_arr[i - 1]
            trs.append(max(h - l, abs(h - pc), abs(l - pc)))
            up, down = h - ph, pl - l
            dps.append(up if (up > down and up > 0.0) else 0.0)
            dms.append(down if (down > up and down > 0.0) else 0.0)

        tr_a = sum(trs[:period]) / period
        dp_a = sum(dps[:period]) / period
        dm_a = sum(dms[:period]) / period
        tr_s = [tr_a]
        dp_s = [dp_a]
        dm_s = [dm_a]
        for j in range(period, len(trs)):
            tr_a = (tr_a * (period - 1) + trs[j]) / period
            dp_a = (dp_a * (period - 1) + dps[j]) / period
            dm_a = (dm_a * (period - 1) + dms[j]) / period
            tr_s.append(tr_a)
            dp_s.append(dp_a)
            dm_s.append(dm_a)

        for k, a_val in enumerate(tr_s):
            bar_i = k + period
            atr_out[bar_i] = a_val
            c = self.c_arr[bar_i]
            if c:
                atr_pct_out[bar_i] = a_val / c * 100.0

        if self.n < period * 2:
            return atr_out, atr_pct_out, adx_out

        dxs: List[float] = []
        dips: List[float] = []
        dims: List[float] = []
        for k in range(len(tr_s)):
            tv = tr_s[k]
            if not tv:
                dips.append(0.0)
                dims.append(0.0)
                dxs.append(0.0)
            else:
                dip = 100.0 * dp_s[k] / tv
                dim = 100.0 * dm_s[k] / tv
                dips.append(dip)
                dims.append(dim)
                dxs.append(100.0 * abs(dip - dim) / (dip + dim) if (dip + dim) else 0.0)

        adx_val = sum(dxs[:period]) / period
        bar0 = period + period - 1
        adx_out[bar0] = (adx_val, dips[period - 1], dims[period - 1])
        for m in range(period, len(dxs)):
            adx_val = (adx_val * (period - 1) + dxs[m]) / period
            bar_i = period + m
            adx_out[bar_i] = (adx_val, dips[m], dims[m])
        return atr_out, atr_pct_out, adx_out

    def _build_bollinger_raw(
        self, period: int, k: float
    ) -> Tuple[List[Optional[Tuple[float, float]]], List[Optional[float]]]:
        ms_out: List[Optional[Tuple[float, float]]] = [None] * self.n
        bw_out: List[Optional[float]] = [None] * self.n
        if self.n < period:
            return ms_out, bw_out
        c_arr = self.c_arr
        for i in range(period - 1, self.n):
            win = c_arr[i + 1 - period : i + 1]
            mid = sum(win) / period
            var = 0.0
            for x in win:
                d = x - mid
                var += d * d
            sd = math.sqrt(var / period)
            ms_out[i] = (mid, sd)
            if mid:
                bw_out[i] = (2.0 * k * sd) / mid * 100.0
        return ms_out, bw_out

    def _build_vwap_raw(self, period: int) -> List[Optional[float]]:
        out: List[Optional[float]] = [None] * self.n
        if self.n < period:
            return out
        vols = self.vp_vols
        pv_pref = [0.0] * (self.n + 1)
        vv_pref = [0.0] * (self.n + 1)
        none_pref = [0] * (self.n + 1)
        for i in range(self.n):
            v = vols[i]
            if v is None:
                pv_pref[i + 1] = pv_pref[i]
                vv_pref[i + 1] = vv_pref[i]
                none_pref[i + 1] = none_pref[i] + 1
            else:
                pv_pref[i + 1] = pv_pref[i] + self.tp_arr[i] * v
                vv_pref[i + 1] = vv_pref[i] + v
                none_pref[i + 1] = none_pref[i]
        for i in range(period - 1, self.n):
            j0 = i + 1 - period
            if none_pref[i + 1] == none_pref[j0]:
                vv = vv_pref[i + 1] - vv_pref[j0]
                if vv:
                    out[i] = (pv_pref[i + 1] - pv_pref[j0]) / vv
        return out

    def _build_prev_day(self) -> List[Optional[Dict[str, Any]]]:
        out: List[Optional[Dict[str, Any]]] = [None] * self.n
        if self.n == 0:
            return out
        r_fn = exdata_technicals._r
        cur_day: Optional[int] = None
        prev_day_summary: Optional[Dict[str, Any]] = None
        day_hi = -1.0
        day_lo = float("inf")
        day_close = 0.0
        for i in range(self.n):
            ts = self.ts_arr[i]
            if ts is None:
                return [None] * self.n
            d = ts // 86_400_000
            if cur_day is None:
                cur_day = d
                day_hi = self.h_arr[i]
                day_lo = self.l_arr[i]
                day_close = self.c_arr[i]
            elif d != cur_day:
                prev_day_summary = {
                    "date_ms": cur_day * 86_400_000,
                    "high": r_fn(day_hi),
                    "low": r_fn(day_lo),
                    "close": r_fn(day_close),
                }
                cur_day = d
                day_hi = self.h_arr[i]
                day_lo = self.l_arr[i]
                day_close = self.c_arr[i]
            else:
                if self.h_arr[i] > day_hi:
                    day_hi = self.h_arr[i]
                if self.l_arr[i] < day_lo:
                    day_lo = self.l_arr[i]
                day_close = self.c_arr[i]
            out[i] = prev_day_summary
        return out

    def _build_pctiles_raw(
        self, lookback: int = 200
    ) -> Tuple[List[Optional[float]], List[Optional[float]]]:
        from collections import deque

        atr_out: List[Optional[float]] = [None] * self.n
        bw_out: List[Optional[float]] = [None] * self.n
        atr_q: deque[float] = deque()
        atr_sorted: List[float] = []
        bw_q: deque[float] = deque()
        bw_sorted: List[float] = []
        for i in range(self.n):
            a_pct = self.atr_pct[i]
            if a_pct is not None:
                atr_q.append(a_pct)
                insort(atr_sorted, a_pct)
                if len(atr_q) > lookback:
                    old = atr_q.popleft()
                    atr_sorted.pop(bisect_left(atr_sorted, old))
                if len(atr_q) >= 2:
                    atr_out[i] = bisect_right(atr_sorted, a_pct) / len(atr_sorted) * 100.0
            bw = self.bb_width[i]
            if i >= 19 and bw is not None:
                bw_q.append(bw)
                insort(bw_sorted, bw)
                if len(bw_q) > lookback:
                    old_bw = bw_q.popleft()
                    bw_sorted.pop(bisect_left(bw_sorted, old_bw))
                if i >= 20 and bw_sorted:
                    bw_out[i] = bisect_right(bw_sorted, bw) / len(bw_sorted) * 100.0
        return atr_out, bw_out

    def _build_vol20_avg_raw(self) -> List[Optional[float]]:
        out: List[Optional[float]] = [None] * self.n
        if self.n < 21:
            return out
        vals = self.vol_vals
        # Prefix sum + None counter for O(N) 20-bar trailing mean
        v_pref = [0.0] * (self.n + 1)
        none_pref = [0] * (self.n + 1)
        for i in range(self.n):
            v = vals[i]
            if v is None:
                v_pref[i + 1] = v_pref[i]
                none_pref[i + 1] = none_pref[i] + 1
            else:
                v_pref[i + 1] = v_pref[i] + v
                none_pref[i + 1] = none_pref[i]
        for i in range(20, self.n):
            if vals[i] is not None and none_pref[i] == none_pref[i - 20]:
                out[i] = (v_pref[i] - v_pref[i - 20]) / 20.0
        return out

    def compute_at_idx(
        self,
        idx: int,
        groups: Optional[Sequence[str]] = None,
        lookback: int = 200,
        profile_bins: int = 20,
    ) -> Dict[str, Any]:
        """Compute technical dict for causal prefix ``bars[:idx]`` in O(1)/O(lookback)."""
        if idx <= 0:
            return {"error": "no_bars_bypassed_all_filters"}
        i = idx - 1
        norm_groups = exdata_technicals._norm_groups(groups)
        close = self.c_arr[i]
        r_fn = exdata_technicals._r

        out: Dict[str, Any] = {
            "bars_used": idx,
            "first_ts": self.ts_arr[0],
            "last_ts": self.ts_arr[i],
            "close": r_fn(close),
            "last_bar_closed": self.closed_arr[i],
            "timeframe": self.timeframe,
            "warmup": {
                "ema20": idx >= 20,
                "ema50": idx >= 50,
                "ema200": idx >= 200,
                "adx14": idx >= 28,
                "macd": idx >= 35,
                "bollinger20": idx >= 20,
                "rsi14": idx >= 15,
                "atr14": idx >= 15,
                "vwap50": idx >= 50,
                "volume20": idx >= 21,
            },
            "converged": {
                "ema20": idx >= 60,
                "ema50": idx >= 150,
                "ema200": idx >= 600,
                "macd": idx >= 105,
            },
        }

        if "trend" in norm_groups:
            e20 = self.ema20[i]
            e50 = self.ema50[i]
            e200 = self.ema200[i]
            adx_raw = self.adx14_raw[i]
            adx14 = None
            if adx_raw is not None:
                av, dip, dim = adx_raw
                adx14 = {
                    "adx": r_fn(av, 3),
                    "di_plus": r_fn(dip, 3),
                    "di_minus": r_fn(dim, 3),
                    "state": "trending" if av >= 25 else ("weak" if av >= 20 else "range"),
                    "dir": "up" if dip > dim else "down",
                    "n": 14,
                }
            out["trend"] = {
                "ema20": r_fn(e20),
                "ema50": r_fn(e50),
                "ema200": r_fn(e200),
                "above_ema20": None if e20 is None else close > e20,
                "above_ema50": None if e50 is None else close > e50,
                "above_ema200": None if e200 is None else close > e200,
                "vs_ema200_pct": r_fn((close / e200 - 1.0) * 100.0, 4) if e200 else None,
                "ema_stack": exdata_technicals._ema_stack(e20, e50, e200),
                "adx14": adx14,
            }

        if "momentum" in norm_groups:
            rsi_raw = self.rsi14_raw[i]
            mr = self.macd_raw[i]
            macd_dict = None
            if mr is not None:
                cur, prev, cur_s, prev_s, mb = mr
                cross = (
                    "bull"
                    if cur > cur_s and prev <= prev_s
                    else ("bear" if cur < cur_s and prev >= prev_s else "none")
                )
                macd_dict = {
                    "macd": r_fn(cur),
                    "signal": r_fn(cur_s),
                    "hist": r_fn(cur - cur_s),
                    "above_signal": cur > cur_s,
                    "cross": cross,
                    "params": [12, 26, 9],
                    "macd_bars": mb,
                }
            out["momentum"] = {
                "rsi14": r_fn(rsi_raw, 3),
                "macd": macd_dict,
            }

        if "volatility" in norm_groups:
            a = self.atr14[i]
            a_pct = self.atr_pct[i]
            ms = self.bb_mid_sd[i]
            bb20 = None
            if ms is not None:
                mid, sd = ms
                up = mid + 2.0 * sd
                lo = mid - 2.0 * sd
                span = up - lo
                bb20 = {
                    "mid": r_fn(mid),
                    "upper": r_fn(up),
                    "lower": r_fn(lo),
                    "pct_b": r_fn((close - lo) / span, 4) if span else None,
                    "bandwidth_pct": r_fn(span / mid * 100.0, 4) if mid else None,
                    "n": 20,
                    "k": 2.0,
                }
            rv = None
            rv_lb = min(20, max(2, idx - 1))
            if idx >= rv_lb + 1:
                rets = [r for r in self.log_rets[idx - rv_lb : idx] if r is not None]
                if len(rets) >= 2:
                    mean_r = sum(rets) / len(rets)
                    var_r = 0.0
                    for x in rets:
                        d = x - mean_r
                        var_r += d * d
                    sd_r = math.sqrt(var_r / len(rets))
                    rv = {"stdev_pct": r_fn(sd_r * 100.0, 4), "lookback_bars": rv_lb}
                    if self.ann_bars:
                        rv["annualized_pct"] = r_fn(
                            sd_r * math.sqrt(self.ann_bars) * 100.0, 4
                        )
                        rv["annualization_bars"] = self.ann_bars
            out["volatility"] = {
                "atr14": r_fn(a),
                "atr_pct": r_fn(a_pct, 4),
                "atr_pctile": r_fn(self.atr_pctile_raw[i], 2),
                "bollinger20": bb20,
                "bandwidth_pctile": r_fn(self.bw_pctile_raw[i], 2),
                "realized_vol": rv,
                "annualization_note": (
                    "按 365 天日历年化。股票底层资产（XSOXL/XSOXS）"
                    "的波动集中在美股 RTH，日历口径会低估约 2.3 倍。"
                ),
            }

        if "volume" in norm_groups:
            vol20 = None
            avg_v = self.vol20_avg_raw[i]
            if avg_v is not None:
                cur_v = self.vol_vals[i]
                ratio = (cur_v / avg_v) if avg_v else None  # type: ignore[operator]
                vol20 = {
                    "vol_quote": r_fn(cur_v, 4),
                    "avg_vol_quote": r_fn(avg_v, 4),
                    "ratio": r_fn(ratio, 3) if ratio is not None else None,
                    "state": (
                        "spike"
                        if ratio and ratio >= 2
                        else (
                            "heavy"
                            if ratio and ratio >= 1.3
                            else (
                                "light"
                                if ratio is not None and ratio <= 0.7
                                else "normal"
                            )
                        )
                    ),
                    "n": 20,
                }

            # Volume profile on flat lists (last lookback bars)
            vp = None
            vp_start = max(0, idx - lookback)
            vp_hi = max(self.h_arr[vp_start:idx])
            vp_lo = min(self.l_arr[vp_start:idx])
            if vp_hi > vp_lo:
                step = (vp_hi - vp_lo) / profile_bins
                prof = [0.0] * profile_bins
                tp_arr = self.tp_arr
                vp_vols = self.vp_vols
                max_bin = profile_bins - 1
                for j in range(vp_start, idx):
                    vol = vp_vols[j]
                    if vol is None:
                        continue
                    b_idx = int((tp_arr[j] - vp_lo) / step)
                    if b_idx < 0:
                        b_idx = 0
                    elif b_idx > max_bin:
                        b_idx = max_bin
                    prof[b_idx] += vol
                total_v = sum(prof)
                if total_v > 0:
                    poc = prof.index(max(prof))
                    left = right = poc
                    acc = prof[poc]
                    target = total_v * 0.7
                    while acc < target and (left > 0 or right < max_bin):
                        take_l = prof[left - 1] if left > 0 else -1.0
                        take_r = prof[right + 1] if right < max_bin else -1.0
                        if take_r >= take_l:
                            right += 1
                            acc += prof[right]
                        else:
                            left -= 1
                            acc += prof[left]
                    vp = {
                        "poc_price": r_fn(vp_lo + step * (poc + 0.5)),
                        "poc_volume_pct": r_fn(prof[poc] / total_v * 100.0, 2),
                        "vah": r_fn(vp_lo + step * (right + 1)),
                        "val": r_fn(vp_lo + step * left),
                        "range_low": r_fn(vp_lo),
                        "range_high": r_fn(vp_hi),
                        "bins": profile_bins,
                        "lookback_bars": idx - vp_start,
                    }

            out["volume"] = {
                "vol20": vol20,
                "vwap50": r_fn(self.vwap50_raw[i]),
                "profile": vp,
            }

        if "levels" in norm_groups:
            # swing50
            sw_start = max(0, idx - 50)
            h_sub = self.h_arr[sw_start:idx]
            l_sub = self.l_arr[sw_start:idx]
            hi_val = max(h_sub)
            lo_val = min(l_sub)
            hi_idx = sw_start + h_sub.index(hi_val)
            lo_idx = sw_start + l_sub.index(lo_val)
            swing50 = {
                "high": r_fn(hi_val),
                "high_ts": self.ts_arr[hi_idx],
                "low": r_fn(lo_val),
                "low_ts": self.ts_arr[lo_idx],
                "lookback_bars": idx - sw_start,
            }

            # sr_zones (fractals in [max(0, idx - lookback) + 2 .. idx - 3])
            win_start = max(0, idx - lookback)
            min_frac_i = win_start + 2
            max_frac_i = idx - 3
            if max_frac_i >= min_frac_i:
                h_l = bisect_right(self.high_frac_idx, min_frac_i - 1)
                h_r = bisect_right(self.high_frac_idx, max_frac_i)
                l_l = bisect_right(self.low_frac_idx, min_frac_i - 1)
                l_r = bisect_right(self.low_frac_idx, max_frac_i)
                above = sorted(
                    [
                        {"price": p, "ts": ts}
                        for _, p, ts in self.high_fractals[h_l:h_r]
                        if p > close
                    ],
                    key=lambda x: x["price"],
                )[:3]
                below = sorted(
                    [
                        {"price": p, "ts": ts}
                        for _, p, ts in self.low_fractals[l_l:l_r]
                        if p < close
                    ],
                    key=lambda x: -x["price"],
                )[:3]
                sr_zones = {"resistance": above, "support": below}
            else:
                sr_zones = {"resistance": [], "support": []}

            # fib_levels (lookback=100)
            fb_start = max(0, idx - 100)
            fb_hi = max(self.h_arr[fb_start:idx])
            fb_lo = min(self.l_arr[fb_start:idx])
            rng = fb_hi - fb_lo
            fib = None
            if rng > 0:
                fib = {
                    "high": r_fn(fb_hi),
                    "low": r_fn(fb_lo),
                    "levels": {
                        "23.6%": r_fn(fb_hi - rng * 0.236),
                        "38.2%": r_fn(fb_hi - rng * 0.382),
                        "50.0%": r_fn(fb_hi - rng * 0.500),
                        "61.8%": r_fn(fb_hi - rng * 0.618),
                        "78.6%": r_fn(fb_hi - rng * 0.786),
                    },
                    "ext": {
                        "127.2%": r_fn(fb_hi + rng * 0.272),
                        "161.8%": r_fn(fb_hi + rng * 0.618),
                    },
                    "lookback_bars": idx - fb_start,
                }

            # gap (n=20)
            gap_val = None
            if idx >= 21:
                gaps = [
                    g for g in self.gap_items[idx - 20 : idx] if g is not None
                ]
                if gaps:
                    mx = max(gaps, key=lambda x: abs(x["gap_pct"]))
                    gap_val = {
                        "max_abs_gap_pct": mx["gap_pct"],
                        "max_gap_ts": mx["ts"],
                        "recent": gaps,
                    }

            out["levels"] = {
                "swing50": swing50,
                "sr_zones": sr_zones,
                "fib": fib,
                "prev_day": self.prev_day[i],
                "gap": gap_val,
            }

        out["notes"] = exdata_technicals._notes(out, close)
        return out


def _sample_stats(values: Sequence[float], min_samples: int = 12) -> Dict[str, Optional[float]]:
    if not values:
        return {
            "latest": None,
            "mean": None,
            "min": None,
            "max": None,
            "zscore": None,
            "pctile": None,
            "count": 0.0,
        }
    latest = float(values[-1])
    n = len(values)
    mean = sum(values) / n
    if n < min_samples:
        return {
            "latest": latest,
            "mean": mean,
            "min": min(values),
            "max": max(values),
            "zscore": None,
            "pctile": None,
            "count": float(n),
        }
    var = sum((v - mean) ** 2 for v in values) / n
    sd = math.sqrt(var)
    zscore = (latest - mean) / sd if sd > 1e-12 else 0.0
    pctile = sum(1 for v in values if v <= latest) / n * 100.0
    return {
        "latest": latest,
        "mean": mean,
        "min": min(values),
        "max": max(values),
        "zscore": zscore,
        "pctile": pctile,
        "count": float(n),
    }


class CausalSnapshot:
    """Point-in-time market view at ``decision_ts`` with zero lookahead."""

    def __init__(self, feed: "CausalMarketFeed", decision_ts: int) -> None:
        self._feed = feed
        self.decision_ts = int(decision_ts)

    def bars(self, tf: str, limit: Optional[int] = None) -> List[Bar]:
        return self._feed._visible_bars(tf, self.decision_ts, limit=limit)

    def latest_bar(self, tf: str) -> Optional[Bar]:
        return self._feed._latest_bar(tf, self.decision_ts)

    def reference_bars(
        self, symbol: str, tf: str, limit: Optional[int] = None
    ) -> List[Bar]:
        return self._feed._visible_reference_bars(symbol, tf, self.decision_ts, limit=limit)

    def reference_latest_bar(self, symbol: str, tf: str) -> Optional[Bar]:
        return self._feed._latest_reference_bar(symbol, tf, self.decision_ts)

    def technicals(
        self, tf: str, *, groups: Optional[Sequence[str]] = None
    ) -> Optional[Dict[str, Any]]:
        return self._feed._technicals_at(tf, self.decision_ts, groups=groups)

    def funding_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        return self._feed._visible_funding(self.decision_ts, limit=limit)

    def funding_latest(self) -> Optional[Dict[str, Any]]:
        hist = self._feed._visible_funding(self.decision_ts, limit=1)
        return hist[-1] if hist else None

    def open_interest_history(
        self, tf: str = "1h", limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        return self._feed._visible_oi(tf, self.decision_ts, limit=limit)

    def open_interest_latest(self, tf: str = "1h") -> Optional[Dict[str, Any]]:
        hist = self._feed._visible_oi(tf, self.decision_ts, limit=1)
        return hist[-1] if hist else None

    def long_short_history(
        self, series_name: str, tf: str = "1h", limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        return self._feed._visible_ls(series_name, tf, self.decision_ts, limit=limit)

    def long_short_latest(
        self, series_name: str, tf: str = "1h"
    ) -> Optional[Dict[str, Any]]:
        hist = self._feed._visible_ls(series_name, tf, self.decision_ts, limit=1)
        return hist[-1] if hist else None

    def derivatives_available(self, tf: str = "1h") -> bool:
        return (
            self.open_interest_latest(tf) is not None
            or self.long_short_latest("top_position_ratio", tf) is not None
            or self.long_short_latest("taker_buy_sell", tf) is not None
        )

    # ------------------------------------------------------------------
    # Clean Causal Derivatives Helpers (graceful None when unavailable)
    # ------------------------------------------------------------------

    def oi_quote_change_pct(
        self, tf: str = "1h", lookback_bars: int = 4
    ) -> Optional[float]:
        hist = self.open_interest_history(tf, limit=lookback_bars + 1)
        if len(hist) <= lookback_bars:
            return None
        prev_q = hist[-lookback_bars - 1].get("oi_quote")
        cur_q = hist[-1].get("oi_quote")
        if prev_q is None or cur_q is None or prev_q <= 0:
            return None
        return (float(cur_q) / float(prev_q) - 1.0) * 100.0

    def oi_quote_stats(
        self, tf: str = "1h", lookback: int = 48, min_samples: int = 12
    ) -> Optional[Dict[str, Optional[float]]]:
        return self._feed._cached_oi_quote_stats(
            tf, self.decision_ts, lookback=lookback, min_samples=min_samples
        )

    def taker_buy_sell_stats(
        self,
        tf: str = "1h",
        ma_n: int = 6,
        lookback: int = 48,
        min_samples: int = 12,
    ) -> Optional[Dict[str, Optional[float]]]:
        return self._feed._cached_taker_buy_sell_stats(
            tf, self.decision_ts, ma_n=ma_n, lookback=lookback, min_samples=min_samples
        )

    def top_position_ratio_stats(
        self, tf: str = "1h", lookback: int = 48, min_samples: int = 12
    ) -> Optional[Dict[str, Optional[float]]]:
        return self._feed._cached_ls_ratio_stats(
            "top_position_ratio", tf, self.decision_ts, lookback=lookback, min_samples=min_samples
        )

    def top_account_ratio_stats(
        self, tf: str = "1h", lookback: int = 48, min_samples: int = 12
    ) -> Optional[Dict[str, Optional[float]]]:
        return self._feed._cached_ls_ratio_stats(
            "top_account_ratio", tf, self.decision_ts, lookback=lookback, min_samples=min_samples
        )

    def global_account_ratio_stats(
        self, tf: str = "1h", lookback: int = 48, min_samples: int = 12
    ) -> Optional[Dict[str, Optional[float]]]:
        return self._feed._cached_global_account_ratio_stats(
            tf, self.decision_ts, lookback=lookback, min_samples=min_samples
        )

    def funding_stats(self, lookback: int = 24) -> Optional[Dict[str, Any]]:
        return self._feed._cached_funding_stats(self.decision_ts, lookback=lookback)


class CausalMarketFeed:
    """Strictly causal multi-timeframe & derivatives market feed.

    Causal availability rules (SPEC §2.5):
      - Klines (`30m`, `1h`, `4h`): closed bars with ``b.ts + TF_MS[tf] <= decision_ts``
      - OI & account/position L/S ratios: ``r["ts"] <= decision_ts``
      - `taker_buy_sell` interval aggregate: ``r["ts"] + TF_MS[tf] <= decision_ts``
      - `funding`: ``r["ts"] <= decision_ts``
    """

    def __init__(
        self,
        bars_by_tf: Mapping[str, Sequence[Bar]],
        *,
        funding_rows: Sequence[Mapping[str, Any]] = (),
        open_interest_by_tf: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
        long_short_by_tf: Optional[
            Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]
        ] = None,
        reference_bars_by_symbol: Optional[
            Mapping[str, Mapping[str, Sequence[Bar]]]
        ] = None,
        enable_derivatives: bool = True,
        enable_funding: bool = True,
        htf_slice_limit: int = 600,
        exec_slice_limit: int = 300,
    ) -> None:
        self.enable_derivatives = enable_derivatives
        self.enable_funding = enable_funding
        self.htf_slice_limit = int(htf_slice_limit)
        self.exec_slice_limit = int(exec_slice_limit)

        self._tf_idx: Dict[str, _CausalTFIndex] = {}

        for tf, raw_bars in bars_by_tf.items():
            closed_bars = sorted(
                [b for b in raw_bars if b.closed], key=lambda b: b.ts
            )
            self._tf_idx[tf] = _CausalTFIndex(closed_bars, tf)

        # Cross-asset reference bars (strictly causal by symbol & tf)
        self._ref_tf_idx: Dict[str, Dict[str, _CausalTFIndex]] = {}
        if reference_bars_by_symbol:
            for ref_sym, ref_tf_map in reference_bars_by_symbol.items():
                if not ref_tf_map:
                    continue
                sym_idx: Dict[str, _CausalTFIndex] = {}
                for tf, raw_bars in ref_tf_map.items():
                    closed_bars = sorted(
                        [b for b in raw_bars if b.closed], key=lambda b: b.ts
                    )
                    sym_idx[tf] = _CausalTFIndex(closed_bars, tf)
                self._ref_tf_idx[str(ref_sym)] = sym_idx

        # Funding
        if enable_funding and funding_rows:
            f_sorted = sorted(
                [dict(r) for r in funding_rows if r.get("ts") is not None],
                key=lambda r: int(r["ts"]),
            )
        else:
            f_sorted = []
        self._funding = f_sorted
        self._funding_avail_ts = [int(r["ts"]) for r in f_sorted]

        # Open Interest (snapshot at ts -> avail = ts)
        self._oi: Dict[str, List[Dict[str, Any]]] = {}
        self._oi_avail_ts: Dict[str, List[int]] = {}
        if enable_derivatives and open_interest_by_tf:
            for tf, rows in open_interest_by_tf.items():
                sorted_rows = sorted(
                    [dict(r) for r in rows if r.get("ts") is not None],
                    key=lambda r: int(r["ts"]),
                )
                self._oi[tf] = sorted_rows
                self._oi_avail_ts[tf] = [int(r["ts"]) for r in sorted_rows]

        # Long/Short 4 series
        self._ls: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        self._ls_avail_ts: Dict[str, Dict[str, List[int]]] = {}
        if enable_derivatives and long_short_by_tf:
            for tf, tf_dict in long_short_by_tf.items():
                tf_ms = TF_MS[tf]
                self._ls[tf] = {}
                self._ls_avail_ts[tf] = {}
                for s_name, rows in tf_dict.items():
                    sorted_rows = sorted(
                        [dict(r) for r in rows if r.get("ts") is not None],
                        key=lambda r: int(r["ts"]),
                    )
                    self._ls[tf][s_name] = sorted_rows
                    if s_name == "taker_buy_sell":
                        # Interval aggregate: available only after interval closes
                        self._ls_avail_ts[tf][s_name] = [
                            int(r["ts"]) + tf_ms for r in sorted_rows
                        ]
                    else:
                        # Point-in-time snapshot at ts
                        self._ls_avail_ts[tf][s_name] = [
                            int(r["ts"]) for r in sorted_rows
                        ]

        # Cache computed technicals by (tf, latest_closed_bar_ts, groups_key)
        self._tech_cache: Dict[Tuple[str, int, Optional[Tuple[str, ...]]], Dict[str, Any]] = {}
        self._deriv_cache: Dict[Tuple[Any, ...], Optional[Dict[str, Any]]] = {}

    @classmethod
    def from_snapshot(
        cls,
        snapshot: SOXLSnapshot,
        *,
        bars_by_tf: Optional[Mapping[str, Sequence[Bar]]] = None,
        reference_bars_by_symbol: Optional[
            Mapping[str, Mapping[str, Sequence[Bar]]]
        ] = None,
        enable_derivatives: bool = True,
        enable_funding: bool = True,
        htf_slice_limit: int = 600,
        exec_slice_limit: int = 300,
    ) -> "CausalMarketFeed":
        return cls(
            bars_by_tf=bars_by_tf if bars_by_tf is not None else snapshot.bars_by_tf,
            funding_rows=snapshot.funding_raw,
            open_interest_by_tf=snapshot.open_interest,
            long_short_by_tf=snapshot.long_short,
            reference_bars_by_symbol=reference_bars_by_symbol,
            enable_derivatives=enable_derivatives,
            enable_funding=enable_funding,
            htf_slice_limit=htf_slice_limit,
            exec_slice_limit=exec_slice_limit,
        )

    def snapshot_at(self, decision_ts: int) -> CausalSnapshot:
        return CausalSnapshot(self, decision_ts)

    def snapshot_for_bar(self, exec_bar: Bar, exec_tf: str) -> CausalSnapshot:
        return CausalSnapshot(self, exec_bar.ts + TF_MS[exec_tf])

    def _visible_bar_end_idx(self, tf: str, decision_ts: int) -> int:
        tf_idx = self._tf_idx.get(tf)
        if tf_idx is None:
            return 0
        return bisect_right(tf_idx.close_ts, decision_ts)

    def _visible_bars(
        self, tf: str, decision_ts: int, limit: Optional[int] = None
    ) -> List[Bar]:
        idx = self._visible_bar_end_idx(tf, decision_ts)
        if idx <= 0:
            return []
        start = max(0, idx - limit) if limit is not None else 0
        return self._tf_idx[tf].bars[start:idx]

    def _latest_bar(self, tf: str, decision_ts: int) -> Optional[Bar]:
        idx = self._visible_bar_end_idx(tf, decision_ts)
        if idx <= 0:
            return None
        return self._tf_idx[tf].bars[idx - 1]

    def _visible_reference_bar_end_idx(
        self, symbol: str, tf: str, decision_ts: int
    ) -> int:
        sym_map = self._ref_tf_idx.get(symbol)
        if not sym_map:
            return 0
        tf_idx = sym_map.get(tf)
        if tf_idx is None:
            return 0
        return bisect_right(tf_idx.close_ts, decision_ts)

    def _visible_reference_bars(
        self, symbol: str, tf: str, decision_ts: int, limit: Optional[int] = None
    ) -> List[Bar]:
        idx = self._visible_reference_bar_end_idx(symbol, tf, decision_ts)
        if idx <= 0:
            return []
        start = max(0, idx - limit) if limit is not None else 0
        return self._ref_tf_idx[symbol][tf].bars[start:idx]

    def _latest_reference_bar(
        self, symbol: str, tf: str, decision_ts: int
    ) -> Optional[Bar]:
        idx = self._visible_reference_bar_end_idx(symbol, tf, decision_ts)
        if idx <= 0:
            return None
        return self._ref_tf_idx[symbol][tf].bars[idx - 1]

    def _technicals_at(
        self, tf: str, decision_ts: int, groups: Optional[Sequence[str]] = None
    ) -> Optional[Dict[str, Any]]:
        idx = self._visible_bar_end_idx(tf, decision_ts)
        if idx <= 0:
            return None
        tf_idx = self._tf_idx[tf]
        latest_ts = tf_idx.bars[idx - 1].ts
        groups_key = tuple(sorted(groups)) if groups else None
        cache_key = (tf, latest_ts, groups_key)
        cached = self._tech_cache.get(cache_key)
        if cached is not None:
            return cached

        computed = tf_idx.compute_at_idx(
            idx,
            groups=groups,
            lookback=min(200, idx),
            profile_bins=20,
        )
        self._tech_cache[cache_key] = computed
        return computed

    def _visible_funding(
        self, decision_ts: int, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if not self._funding_avail_ts:
            return []
        idx = bisect_right(self._funding_avail_ts, decision_ts)
        if idx <= 0:
            return []
        start = max(0, idx - limit) if limit is not None else 0
        return self._funding[start:idx]

    def _visible_oi(
        self, tf: str, decision_ts: int, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        avail = self._oi_avail_ts.get(tf)
        if not avail:
            return []
        idx = bisect_right(avail, decision_ts)
        if idx <= 0:
            return []
        start = max(0, idx - limit) if limit is not None else 0
        return self._oi[tf][start:idx]

    def _visible_ls(
        self,
        series_name: str,
        tf: str,
        decision_ts: int,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        avail = self._ls_avail_ts.get(tf, {}).get(series_name)
        if not avail:
            return []
        idx = bisect_right(avail, decision_ts)
        if idx <= 0:
            return []
        start = max(0, idx - limit) if limit is not None else 0
        return self._ls[tf][series_name][start:idx]

    def _cached_oi_quote_stats(
        self, tf: str, decision_ts: int, *, lookback: int = 48, min_samples: int = 12
    ) -> Optional[Dict[str, Optional[float]]]:
        avail = self._oi_avail_ts.get(tf)
        if not avail:
            return None
        idx = bisect_right(avail, decision_ts)
        if idx <= 0:
            return None
        key = ("oi_quote", tf, idx, lookback, min_samples)
        if key in self._deriv_cache:
            return self._deriv_cache[key]
        rows = self._oi[tf][max(0, idx - lookback) : idx]
        vals = [float(r["oi_quote"]) for r in rows if r.get("oi_quote") is not None]
        if not vals:
            self._deriv_cache[key] = None
            return None
        stats = _sample_stats(vals, min_samples=min_samples)

        def _chg(lb: int) -> Optional[float]:
            if idx <= lb:
                return None
            prev_q = self._oi[tf][idx - lb - 1].get("oi_quote")
            cur_q = self._oi[tf][idx - 1].get("oi_quote")
            if prev_q is None or cur_q is None or prev_q <= 0:
                return None
            return (float(cur_q) / float(prev_q) - 1.0) * 100.0

        stats["chg_1_pct"] = _chg(1)
        stats["chg_4_pct"] = _chg(4)
        self._deriv_cache[key] = stats
        return stats

    def _cached_taker_buy_sell_stats(
        self,
        tf: str,
        decision_ts: int,
        *,
        ma_n: int = 6,
        lookback: int = 48,
        min_samples: int = 12,
    ) -> Optional[Dict[str, Optional[float]]]:
        avail = self._ls_avail_ts.get(tf, {}).get("taker_buy_sell")
        if not avail:
            return None
        idx = bisect_right(avail, decision_ts)
        if idx <= 0:
            return None
        key = ("taker", tf, idx, ma_n, lookback, min_samples)
        if key in self._deriv_cache:
            return self._deriv_cache[key]
        rows = self._ls[tf]["taker_buy_sell"][max(0, idx - lookback) : idx]
        ratios = [
            float(r["buy_sell_ratio"])
            for r in rows
            if r.get("buy_sell_ratio") is not None
        ]
        if not ratios:
            self._deriv_cache[key] = None
            return None
        stats = _sample_stats(ratios, min_samples=min_samples)
        stats["ma"] = sum(ratios[-ma_n:]) / len(ratios[-ma_n:])
        latest_row = rows[-1]
        stats["buy_volume"] = latest_row.get("buy_volume")
        stats["sell_volume"] = latest_row.get("sell_volume")
        self._deriv_cache[key] = stats
        return stats

    def _cached_ls_ratio_stats(
        self,
        series_name: str,
        tf: str,
        decision_ts: int,
        *,
        lookback: int = 48,
        min_samples: int = 12,
    ) -> Optional[Dict[str, Optional[float]]]:
        avail = self._ls_avail_ts.get(tf, {}).get(series_name)
        if not avail:
            return None
        idx = bisect_right(avail, decision_ts)
        if idx <= 0:
            return None
        key = (series_name, tf, idx, lookback, min_samples)
        if key in self._deriv_cache:
            return self._deriv_cache[key]
        rows = self._ls[tf][series_name][max(0, idx - lookback) : idx]
        vals = [
            float(r["long_short_ratio"])
            for r in rows
            if r.get("long_short_ratio") is not None
        ]
        if not vals:
            self._deriv_cache[key] = None
            return None
        stats = _sample_stats(vals, min_samples=min_samples)
        stats["delta_1"] = (vals[-1] - vals[-2]) if len(vals) >= 2 else None
        stats["delta_4"] = (vals[-1] - vals[-5]) if len(vals) >= 5 else None
        self._deriv_cache[key] = stats
        return stats

    def _cached_global_account_ratio_stats(
        self, tf: str, decision_ts: int, *, lookback: int = 48, min_samples: int = 12
    ) -> Optional[Dict[str, Optional[float]]]:
        avail = self._ls_avail_ts.get(tf, {}).get("global_account_ratio")
        if not avail:
            return None
        idx = bisect_right(avail, decision_ts)
        if idx <= 0:
            return None
        key = ("global_account_ratio", tf, idx, lookback, min_samples)
        if key in self._deriv_cache:
            return self._deriv_cache[key]
        rows = self._ls[tf]["global_account_ratio"][max(0, idx - lookback) : idx]
        vals = [
            float(r["long_short_ratio"])
            for r in rows
            if r.get("long_short_ratio") is not None
        ]
        if not vals:
            self._deriv_cache[key] = None
            return None
        stats = _sample_stats(vals, min_samples=min_samples)
        peak = max(vals)
        stats["peak"] = peak
        stats["drawdown_from_peak_pct"] = (
            (peak - vals[-1]) / peak * 100.0 if peak > 0 else None
        )
        self._deriv_cache[key] = stats
        return stats

    def _cached_funding_stats(
        self, decision_ts: int, *, lookback: int = 24
    ) -> Optional[Dict[str, Any]]:
        if not self._funding_avail_ts:
            return None
        idx = bisect_right(self._funding_avail_ts, decision_ts)
        if idx <= 0:
            return None
        key = ("funding", idx, lookback)
        if key in self._deriv_cache:
            return self._deriv_cache[key]
        rows = self._funding[max(0, idx - lookback) : idx]
        rates = [
            float(r["funding_rate"])
            for r in rows
            if r.get("funding_rate") is not None
        ]
        if not rates:
            self._deriv_cache[key] = None
            return None
        latest = rates[-1]
        mean = sum(rates) / len(rates)
        recent3 = rates[-3:]
        neg_recent = any(r < -1e-6 for r in recent3)
        high_pos_recent = any(r > 0.00015 for r in recent3)
        if latest > 0.00015 or mean > 0.00015:
            bias = "bull_crowded"
        elif latest < -1e-6 or neg_recent:
            bias = "bear_crowded"
        else:
            bias = "neutral"
        res: Dict[str, Any] = {
            "latest_rate": latest,
            "mean_rate": mean,
            "min_rate": min(rates),
            "max_rate": max(rates),
            "nonzero_neg_recent": neg_recent,
            "high_pos_recent": high_pos_recent,
            "bias": bias,
            "count": len(rates),
        }
        self._deriv_cache[key] = res
        return res
