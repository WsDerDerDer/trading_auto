# -*- coding: utf-8 -*-
"""Tests for SOXL data collector (SQLite persistence, gap-fill, dual-exchange)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Tuple

import pytest

from exdata import errors as exdata_errors
from strategies.market_collector import (
    BINANCE_DERIV_RETENTION_MS,
    BINANCE_EXCHANGE,
    BINANCE_LS_SERIES,
    BINANCE_SYMBOL,
    DAY_MS,
    HOUR_MS,
    OKX_EXCHANGE,
    OKX_FUT_SYMBOL,
    OKX_LS_SERIES,
    SOXLArchiveStore,
    SOXLDataCollector,
    TF_MS,
    fetch_okx_ls_series,
    ms_to_iso,
    parse_utc_ms,
)


def _gen_klines(start_ms: int, end_ms: int, tf: str, *, include_unclosed_tail: bool = False) -> List[Dict[str, Any]]:
    step = TF_MS[tf]
    out: List[Dict[str, Any]] = []
    ts = start_ms
    px = 35.0
    while ts + step <= end_ms:
        out.append(
            {
                "ts": ts,
                "datetime": ms_to_iso(ts),
                "open": px,
                "high": px + 1.0,
                "low": px - 0.5,
                "close": px + 0.5,
                "base_volume": 1000.0,
                "quote_volume": 35500.0,
                "closed": True,
            }
        )
        px += 0.1
        ts += step
    if include_unclosed_tail:
        out.append(
            {
                "ts": ts,
                "datetime": ms_to_iso(ts),
                "open": px,
                "high": px + 0.2,
                "low": px - 0.2,
                "close": px + 0.1,
                "base_volume": 100.0,
                "quote_volume": 3500.0,
                "closed": False,
            }
        )
    return out


def _gen_oi(start_ms: int, end_ms: int, tf: str, *, scale: float = 1.0) -> List[Dict[str, Any]]:
    step = TF_MS[tf]
    out: List[Dict[str, Any]] = []
    ts = start_ms
    while ts <= end_ms:
        out.append(
            {
                "ts": ts,
                "datetime": ms_to_iso(ts),
                "oi_base": 1_000_000.0 * scale,
                "oi_quote": 36_000_000.0 * scale,
                "oi_contracts": 1_000_000.0 * scale,
            }
        )
        ts += step
    return out


def _gen_ls(start_ms: int, end_ms: int, tf: str, *, with_accounts: bool) -> List[Dict[str, Any]]:
    step = TF_MS[tf]
    out: List[Dict[str, Any]] = []
    ts = start_ms
    while ts <= end_ms:
        rec: Dict[str, Any] = {
            "ts": ts,
            "datetime": ms_to_iso(ts),
            "long_short_ratio": 3.2,
        }
        if with_accounts:
            rec["long_account"] = 0.76
            rec["short_account"] = 0.24
        out.append(rec)
        ts += step
    return out


def _gen_taker(start_ms: int, end_ms: int, tf: str) -> List[Dict[str, Any]]:
    step = TF_MS[tf]
    out: List[Dict[str, Any]] = []
    ts = start_ms
    while ts <= end_ms:
        out.append(
            {
                "ts": ts,
                "datetime": ms_to_iso(ts),
                "buy_sell_ratio": 1.15,
                "buy_volume": 11500.0,
                "sell_volume": 10000.0,
            }
        )
        ts += step
    return out


def _gen_funding(start_ms: int, end_ms: int) -> List[Dict[str, Any]]:
    step = 8 * HOUR_MS
    out: List[Dict[str, Any]] = []
    ts = ((start_ms + step - 1) // step) * step
    while ts <= end_ms:
        out.append(
            {
                "ts": ts,
                "datetime": ms_to_iso(ts),
                "funding_rate": -0.0002,
                "mark_price": 36.5,
            }
        )
        ts += step
    return out


def test_store_ignores_unclosed_klines_and_upserts_idempotently() -> None:
    t0 = parse_utc_ms("2026-12-01T00:00:00Z")
    rows = _gen_klines(t0, t0 + 3 * HOUR_MS, "1h", include_unclosed_tail=True)
    assert len(rows) == 4  # 3 closed + 1 unclosed

    with SOXLArchiveStore(":memory:") as store:
        inserted = store.upsert_klines(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            timeframe="1h",
            rows=rows,
            collected_ts=t0 + 4 * HOUR_MS,
        )
        assert inserted == 3
        saved = store.query_klines(timeframe="1h")
        assert len(saved) == 3
        assert all(r["closed"] == 1 for r in saved)

        # Re-upsert same bars -> still 3 rows
        store.upsert_klines(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            timeframe="1h",
            rows=rows,
            collected_ts=t0 + 5 * HOUR_MS,
        )
        assert len(store.query_klines(timeframe="1h")) == 3


def test_downtime_gap_autofill_catches_up_after_multi_day_outage() -> None:
    t_init = parse_utc_ms("2026-12-01T00:00:00Z")
    t_day2 = t_init + 2 * DAY_MS
    t_day7 = t_init + 7 * DAY_MS

    bn_deriv_calls: List[Tuple[str, str, int, int]] = []

    def _bn_klines(tf: str, s: int, e: int) -> List[Dict[str, Any]]:
        return _gen_klines(s, e, tf)

    def _funding(ex: str, sym: str, s: int, e: int) -> Tuple[float, List[Dict[str, Any]]]:
        return 8.0, _gen_funding(s, e)

    def _bn_deriv(series_name: str, tf: str, s: int, e: int, now_ms: int | None = None) -> List[Dict[str, Any]]:
        bn_deriv_calls.append((series_name, tf, s, e))
        if series_name == "open_interest":
            return _gen_oi(s, e, tf, scale=1.0)
        if series_name == "taker_buy_sell":
            return _gen_taker(s, e, tf)
        return _gen_ls(s, e, tf, with_accounts=True)

    def _okx_oi(tf: str, s: int, e: int) -> List[Dict[str, Any]]:
        return _gen_oi(s, e, tf, scale=0.5)

    def _okx_ls(series_name: str, tf: str, s: int, e: int) -> List[Dict[str, Any]]:
        if series_name == "taker_buy_sell":
            return _gen_taker(s, e, tf)
        return _gen_ls(s, e, tf, with_accounts=False)

    with SOXLArchiveStore(":memory:") as store:
        collector = SOXLDataCollector(
            store,
            timeframes=("1h", "4h"),
            initial_start_iso="2026-12-01T00:00:00Z",
            include_market_snapshots=False,
            fetch_bn_klines_fn=_bn_klines,
            fetch_funding_fn=_funding,
            fetch_bn_deriv_fn=_bn_deriv,
            fetch_okx_oi_fn=_okx_oi,
            fetch_okx_ls_fn=_okx_ls,
        )

        # Cycle 1 at day 2
        res1 = collector.collect_once(now_ms=t_day2)
        assert res1["status"] == "ok"
        assert len(store.query_klines(timeframe="1h")) == 48

        # Simulate 5-day downtime; restart at day 7
        bn_deriv_calls.clear()
        res2 = collector.collect_once(now_ms=t_day7)
        assert res2["status"] == "ok"

        # Klines should now cover full 7 days (168 bars) with 0 internal gaps
        klines_1h = store.query_klines(timeframe="1h")
        assert len(klines_1h) == 168
        assert store.find_internal_gaps([r["ts"] for r in klines_1h], TF_MS["1h"]) == []

        # Both Binance & OKX OI/LS/Taker/Funding should also cover full 7 days
        for ex_name, sym in ((BINANCE_EXCHANGE, BINANCE_SYMBOL), (OKX_EXCHANGE, OKX_FUT_SYMBOL)):
            oi_1h = store.query_open_interest(exchange=ex_name, symbol=sym, timeframe="1h")
            assert len(oi_1h) == 169  # inclusive [t_init, t_day7]
            assert store.find_internal_gaps([r["ts"] for r in oi_1h], TF_MS["1h"]) == []
            assert len(store.query_funding_rates(exchange=ex_name, symbol=sym)) > 15
            assert len(store.query_taker_buy_sell(exchange=ex_name, symbol=sym, timeframe="1h")) == 169

        for s_name in BINANCE_LS_SERIES:
            assert len(store.query_long_short_ratios(exchange=BINANCE_EXCHANGE, symbol=BINANCE_SYMBOL, series=s_name, timeframe="1h")) == 169
        for s_name in OKX_LS_SERIES:
            assert len(store.query_long_short_ratios(exchange=OKX_EXCHANGE, symbol=OKX_FUT_SYMBOL, series=s_name, timeframe="1h")) == 169

        # Tail-fill started from last_ts - step_ms (day 2 - 1h), NOT day 0
        oi_1h_calls = [c for c in bn_deriv_calls if c[0] == "open_interest" and c[1] == "1h"]
        assert oi_1h_calls[0][2] == t_day2 - TF_MS["1h"]


def test_downtime_exceeding_retention_clamps_gracefully() -> None:
    t_init = parse_utc_ms("2026-10-01T00:00:00Z")
    t_day1 = t_init + DAY_MS
    t_day45 = t_init + 45 * DAY_MS

    seen_bn_starts: List[int] = []

    def _bn_deriv(series_name: str, tf: str, s: int, e: int, now_ms: int | None = None) -> List[Dict[str, Any]]:
        if series_name == "open_interest" and tf == "4h":
            seen_bn_starts.append(s)
        return _gen_oi(s, e, tf) if series_name == "open_interest" else (
            _gen_taker(s, e, tf) if series_name == "taker_buy_sell" else _gen_ls(s, e, tf, with_accounts=True)
        )

    with SOXLArchiveStore(":memory:") as store:
        collector = SOXLDataCollector(
            store,
            timeframes=("4h",),
            initial_start_iso="2026-10-01T00:00:00Z",
            repair_internal_gaps=False,
            include_market_snapshots=False,
            fetch_bn_klines_fn=lambda tf, s, e: _gen_klines(s, e, tf),
            fetch_funding_fn=lambda ex, sym, s, e: (8.0, _gen_funding(s, e)),
            fetch_bn_deriv_fn=_bn_deriv,
            fetch_okx_oi_fn=lambda tf, s, e: _gen_oi(s, e, tf),
            fetch_okx_ls_fn=lambda sn, tf, s, e: _gen_taker(s, e, tf) if sn == "taker_buy_sell" else _gen_ls(s, e, tf, with_accounts=False),
        )
        collector.collect_once(now_ms=t_day1)
        seen_bn_starts.clear()
        collector.collect_once(now_ms=t_day45)

        assert seen_bn_starts[0] == t_day45 - BINANCE_DERIV_RETENTION_MS


def test_internal_hole_detection_and_repair() -> None:
    t0 = parse_utc_ms("2026-12-01T00:00:00Z")
    t_end = t0 + 10 * HOUR_MS

    # Pre-populate klines with a 3-hour hole in the middle [t0+3h, t0+5h]
    all_bars = _gen_klines(t0, t_end, "1h")
    bars_with_hole = [b for b in all_bars if not (t0 + 3 * HOUR_MS <= b["ts"] <= t0 + 5 * HOUR_MS)]

    gap_fetch_ranges: List[Tuple[int, int]] = []

    def _fetch_klines(tf: str, s: int, e: int) -> List[Dict[str, Any]]:
        gap_fetch_ranges.append((s, e))
        return [b for b in all_bars if s <= b["ts"] <= e]

    with SOXLArchiveStore(":memory:") as store:
        store.upsert_klines(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            timeframe="1h",
            rows=bars_with_hole,
            collected_ts=t_end,
        )
        assert len(store.query_klines(timeframe="1h")) == 7

        collector = SOXLDataCollector(
            store,
            timeframes=("1h",),
            initial_start_iso="2026-12-01T00:00:00Z",
            repair_internal_gaps=True,
            include_market_snapshots=False,
            fetch_bn_klines_fn=_fetch_klines,
            fetch_funding_fn=lambda ex, sym, s, e: (8.0, []),
            fetch_bn_deriv_fn=lambda *a, **kw: [],
            fetch_okx_oi_fn=lambda *a, **kw: [],
            fetch_okx_ls_fn=lambda *a, **kw: [],
        )
        res = collector.collect_once(now_ms=t_end)
        assert res["gaps_filled"] == 3
        assert len(store.query_klines(timeframe="1h")) == 10
        cov = store.get_coverage_summary()
        assert cov["klines"][0]["internal_gap_count"] == 0
        # Verify exact gap range was requested
        assert (t0 + 3 * HOUR_MS, t0 + 5 * HOUR_MS) in gap_fetch_ranges


def test_okx_rubik_pagination_and_taker_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    t0 = parse_utc_ms("2026-12-01T00:00:00Z")
    t_end = t0 + 149 * HOUR_MS

    # Build 150 hourly rows newest-first to simulate OKX 100-row pagination
    all_raw = [
        [str(t_end - i * HOUR_MS), "100.0", "125.0"]
        for i in range(150)
    ]

    calls: List[Dict[str, Any]] = []

    def _fake_request_json(exchange: str, url: str, params: Dict[str, Any] | None = None, **kw: Any) -> Dict[str, Any]:
        assert exchange == "okx"
        p = dict(params or {})
        calls.append(p)
        end_cur = int(p["end"]) if "end" in p else t_end
        filtered = [r for r in all_raw if int(r[0]) <= end_cur]
        return {"code": "0", "data": filtered[:100]}

    monkeypatch.setattr("strategies.market_collector.request_json", _fake_request_json)

    rows = fetch_okx_ls_series("taker_buy_sell", "1h", t0, t_end)
    assert len(calls) == 2
    assert len(rows) == 150
    assert rows[0]["ts"] == t0
    assert rows[-1]["ts"] == t_end
    # OKX taker r[1]=sell_volume, r[2]=buy_volume -> ratio = 125/100 = 1.25
    assert rows[0]["sell_volume"] == 100.0
    assert rows[0]["buy_volume"] == 125.0
    assert rows[0]["buy_sell_ratio"] == pytest.approx(1.25)


def test_partial_failure_resilience_and_daemon_stop() -> None:
    t0 = parse_utc_ms("2026-12-06T00:00:00Z")

    def _okx_oi_fail(tf: str, s: int, e: int) -> List[Dict[str, Any]]:
        raise exdata_errors.upstream_error("simulated OKX 503")

    with SOXLArchiveStore(":memory:") as store:
        from strategies.market_collector import SOXL_ASSET

        collector = SOXLDataCollector(
            store,
            assets=(SOXL_ASSET,),
            timeframes=("1h",),
            initial_start_iso="2026-12-06T00:00:00Z",
            include_market_snapshots=False,
            fetch_bn_klines_fn=lambda tf, s, e: _gen_klines(s, e, tf),
            fetch_funding_fn=lambda ex, sym, s, e: (8.0, _gen_funding(s, e)),
            fetch_bn_deriv_fn=lambda sn, tf, s, e, now_ms=None: _gen_oi(s, e, tf) if sn == "open_interest" else [],
            fetch_okx_oi_fn=_okx_oi_fail,
            fetch_okx_ls_fn=lambda *a, **kw: [],
            now_ms_fn=lambda: t0 + 4 * HOUR_MS,
        )
        res = collector.collect_once(now_ms=t0 + 4 * HOUR_MS)
        assert res["status"] == "partial"
        assert res["ok"] is True
        assert res["error_count"] == 1
        assert len(store.query_klines(timeframe="1h")) == 4

        stop_ev = threading.Event()
        cycles = collector.run_daemon(
            interval_seconds=10,
            align_to_interval=False,
            max_cycles=2,
            stop_event=stop_ev,
        )
        assert len(cycles) == 2


def test_import_snapshot_file(tmp_path: Path) -> None:
    t0 = parse_utc_ms("2026-12-01T00:00:00Z")
    snap = {
        "metadata": {"snapshot_ts": t0 + 4 * HOUR_MS},
        "klines": {"1h": _gen_klines(t0, t0 + 3 * HOUR_MS, "1h")},
        "funding_info": {"funding_interval_hours": 8},
        "funding_history": _gen_funding(t0, t0 + 8 * HOUR_MS),
        "open_interest": {"1h": _gen_oi(t0, t0 + 2 * HOUR_MS, "1h")},
        "long_short": {
            "1h": {
                "global_account_ratio": _gen_ls(t0, t0 + 2 * HOUR_MS, "1h", with_accounts=True),
                "taker_buy_sell": _gen_taker(t0, t0 + 2 * HOUR_MS, "1h"),
            }
        },
    }
    snap_file = tmp_path / "snap.json"
    snap_file.write_text(json.dumps(snap), encoding="utf-8")

    with SOXLArchiveStore(":memory:") as store:
        count = store.import_snapshot_file(snap_file)
        assert count > 0
        assert len(store.query_klines(timeframe="1h")) == 3
        assert len(store.query_open_interest(exchange=BINANCE_EXCHANGE, timeframe="1h")) == 3
        assert len(store.query_long_short_ratios(exchange=BINANCE_EXCHANGE, series="global_account_ratio", timeframe="1h")) == 3
        assert len(store.query_taker_buy_sell(exchange=BINANCE_EXCHANGE, timeframe="1h")) == 3


def test_transient_gap_repair_failure_retries_next_cycle() -> None:
    t0 = parse_utc_ms("2026-12-01T00:00:00Z")
    t_end = t0 + 8 * HOUR_MS
    all_bars = _gen_klines(t0, t_end, "1h")
    bars_with_hole = [b for b in all_bars if b["ts"] != t0 + 3 * HOUR_MS]

    fail_gap = True

    def _fetch_klines(tf: str, s: int, e: int) -> List[Dict[str, Any]]:
        if fail_gap and s == t0 + 3 * HOUR_MS and e == t0 + 3 * HOUR_MS:
            raise exdata_errors.upstream_error("transient 502")
        return [b for b in all_bars if s <= b["ts"] <= e]

    with SOXLArchiveStore(":memory:") as store:
        store.upsert_klines(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            timeframe="1h",
            rows=bars_with_hole,
            collected_ts=t_end,
        )
        collector = SOXLDataCollector(
            store,
            timeframes=("1h",),
            initial_start_iso="2026-12-01T00:00:00Z",
            repair_internal_gaps=True,
            include_market_snapshots=False,
            fetch_bn_klines_fn=_fetch_klines,
            fetch_funding_fn=lambda ex, sym, s, e: (8.0, []),
            fetch_bn_deriv_fn=lambda *a, **kw: [],
            fetch_okx_oi_fn=lambda *a, **kw: [],
            fetch_okx_ls_fn=lambda *a, **kw: [],
        )
        res1 = collector.collect_once(now_ms=t_end)
        assert res1["status"] == "partial"
        assert len(store.query_klines(timeframe="1h")) == 7

        # Network recovers on next cycle -> gap must be retried and repaired
        fail_gap = False
        res2 = collector.collect_once(now_ms=t_end)
        assert res2["status"] == "ok"
        assert res2["gaps_filled"] == 1
        assert len(store.query_klines(timeframe="1h")) == 8


def test_market_snapshots_exception_does_not_abort_run() -> None:
    t0 = parse_utc_ms("2026-12-06T00:00:00Z")

    def _snap_boom() -> List[Dict[str, Any]]:
        raise RuntimeError("snapshot boom")

    with SOXLArchiveStore(":memory:") as store:
        from strategies.market_collector import SOXL_ASSET

        collector = SOXLDataCollector(
            store,
            assets=(SOXL_ASSET,),
            timeframes=("1h",),
            initial_start_iso="2026-12-06T00:00:00Z",
            include_market_snapshots=True,
            fetch_bn_klines_fn=lambda tf, s, e: _gen_klines(s, e, tf),
            fetch_funding_fn=lambda ex, sym, s, e: (8.0, _gen_funding(s, e)),
            fetch_bn_deriv_fn=lambda *a, **kw: [],
            fetch_okx_oi_fn=lambda *a, **kw: [],
            fetch_okx_ls_fn=lambda *a, **kw: [],
            fetch_snapshots_fn=_snap_boom,
            now_ms_fn=lambda: t0 + 4 * HOUR_MS,
        )
        res = collector.collect_once(now_ms=t0 + 4 * HOUR_MS)
        assert res["status"] == "partial"
        assert res["ok"] is True
        assert res["streams"]["market_snapshots"]["ok"] is False
        cov = store.get_coverage_summary()
        assert cov["recent_runs"][0]["status"] == "partial"


def test_funding_gap_repair_with_jitter_tolerance() -> None:
    t0 = parse_utc_ms("2026-12-01T00:00:00Z")
    t_end = t0 + 32 * HOUR_MS
    all_funding = _gen_funding(t0, t_end)
    # Add 50ms jitter to row 1 (should NOT trigger gap), and delete row 2 (16h gap -> SHOULD repair)
    jittered = dict(all_funding[1])
    jittered["ts"] = jittered["ts"] + 50
    partial_funding = [all_funding[0], jittered, all_funding[3], all_funding[4]]

    with SOXLArchiveStore(":memory:") as store:
        store.upsert_funding_rates(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            rows=partial_funding,
            funding_interval_hours=8.0,
            collected_ts=t_end,
        )
        collector = SOXLDataCollector(
            store,
            timeframes=("1h",),
            initial_start_iso="2026-12-01T00:00:00Z",
            repair_internal_gaps=True,
            include_market_snapshots=False,
            fetch_bn_klines_fn=lambda *a, **kw: [],
            fetch_funding_fn=lambda ex, sym, s, e: (
                8.0,
                [r for r in all_funding if s <= r["ts"] <= e] if ex == BINANCE_EXCHANGE else [],
            ),
            fetch_bn_deriv_fn=lambda *a, **kw: [],
            fetch_okx_oi_fn=lambda *a, **kw: [],
            fetch_okx_ls_fn=lambda *a, **kw: [],
        )
        res = collector.collect_once(now_ms=t_end)
        assert res["gaps_filled"] == 1
        saved = store.query_funding_rates(exchange=BINANCE_EXCHANGE, symbol=BINANCE_SYMBOL)
        assert len(saved) == 5
        cov = store.get_coverage_summary()
        bn_cov = [r for r in cov["funding_rates"] if r["exchange"] == BINANCE_EXCHANGE][0]
        assert bn_cov["internal_gap_count"] == 0


def test_okx_ls_historical_400_past_retention_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_400(*_a: Any, **_kw: Any) -> Any:
        raise exdata_errors.ExDataError("upstream_error", "HTTP 400", detail={"status": 400})

    monkeypatch.setattr("strategies.market_collector.request_json", _fake_400)
    old_end = parse_utc_ms("2026-10-01T00:00:00Z")
    old_start = old_end - 2 * HOUR_MS
    # Past retention (>7d ago): gracefully returns []
    assert fetch_okx_ls_series("coin_wide_account_ratio", "1h", old_start, old_end) == []


def test_daemon_interrupts_promptly_on_long_interval() -> None:
    import time as _time

    t0 = parse_utc_ms("2026-12-06T00:00:00Z")
    with SOXLArchiveStore(":memory:") as store:
        from strategies.market_collector import SOXL_ASSET

        collector = SOXLDataCollector(
            store,
            assets=(SOXL_ASSET,),
            timeframes=("1h",),
            initial_start_iso="2026-12-06T00:00:00Z",
            include_market_snapshots=False,
            fetch_bn_klines_fn=lambda *a, **kw: [],
            fetch_funding_fn=lambda *a, **kw: (8.0, []),
            fetch_bn_deriv_fn=lambda *a, **kw: [],
            fetch_okx_oi_fn=lambda *a, **kw: [],
            fetch_okx_ls_fn=lambda *a, **kw: [],
            now_ms_fn=lambda: t0 + HOUR_MS,
        )
        stop_ev = threading.Event()
        threading.Timer(0.2, stop_ev.set).start()
        t_start = _time.time()
        cycles = collector.run_daemon(
            interval_seconds=1800,
            align_to_interval=False,
            stop_event=stop_ev,
        )
        elapsed = _time.time() - t_start
        assert len(cycles) == 1
        assert elapsed < 2.0


def test_default_timeframes_includes_5m() -> None:
    from strategies.market_collector import DEFAULT_TIMEFRAMES

    assert DEFAULT_TIMEFRAMES == ("5m", "30m", "1h", "4h")


def test_exbot_run_loop_runs_data_collector_and_handles_errors() -> None:
    import asyncio
    from exbot.cli import _default_policy
    from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
    from exbot.store import IntentStore

    calls: List[int] = []
    notified: List[Tuple[str, str, Dict[str, Any]]] = []

    class _FakeNotifier:
        async def notify(self, event_type: str, title: str, details: Dict[str, Any]) -> None:
            notified.append((event_type, title, dict(details)))

    class _FakeCollector:
        def collect_once(self) -> Dict[str, Any]:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("transient collector error")
            return {
                "status": "ok",
                "rows_upserted": 42,
                "gaps_filled": 0,
                "succeeded_streams": 89,
                "attempted_streams": 89,
                "error_count": 0,
            }

    async def _run() -> None:
        store = IntentStore(":memory:")
        try:
            runner = ExecutionRunner(
                policy=_default_policy(),
                store=store,
                backend=DryRunBackend(),
                config=RunnerConfig(confirm_live=False),
                notifier=_FakeNotifier(),
            )
            stop_ev = asyncio.Event()

            async def _stop_soon() -> None:
                await asyncio.sleep(1.2)
                stop_ev.set()

            stopper = asyncio.create_task(_stop_soon())
            summaries = await runner.run_loop(
                poll_interval_sec=0.05,
                stop_event=stop_ev,
                data_collector=_FakeCollector(),
                collect_interval_sec=1.0,
            )
            await stopper
            assert len(summaries) >= 1
            assert len(calls) >= 2
            assert any(ev[0] == "error" for ev in notified)
            assert any(
                ev[0] == "data_collection" and ev[2].get("rows_upserted") == 42
                for ev in notified
            )
        finally:
            store.close()

    asyncio.run(_run())


def test_daily_beijing_schedule_calculation() -> None:
    from datetime import datetime, timezone
    from exbot.runner import _parse_daily_hhmm, _seconds_until_next_daily_time

    assert _parse_daily_hhmm("06:30") == (6, 30)
    # 06:00 BJT = 22:00 UTC -> 30 minutes (1800s) until 06:30 BJT
    now_before = datetime(2026, 12, 6, 22, 0, 0, tzinfo=timezone.utc)
    assert abs(_seconds_until_next_daily_time(6, 30, tz_offset_hours=8, now_utc=now_before) - 1800.0) < 1e-6
    # 12:00 BJT = 04:00 UTC -> 18.5 hours (66600s) until next day 06:30 BJT
    now_after = datetime(2026, 12, 7, 4, 0, 0, tzinfo=timezone.utc)
    assert abs(_seconds_until_next_daily_time(6, 30, tz_offset_hours=8, now_utc=now_after) - 66600.0) < 1e-6


def test_multi_asset_soxl_and_qqq_collection() -> None:
    from strategies.market_collector import DEFAULT_ASSETS, QQQ_ASSET, SOXL_ASSET

    assert DEFAULT_ASSETS == (SOXL_ASSET, QQQ_ASSET)
    t0 = parse_utc_ms("2026-12-06T00:00:00Z")
    t_end = t0 + 3 * HOUR_MS
    seen_klines: List[str] = []
    seen_bn_deriv: List[str] = []
    seen_okx_oi: List[str] = []
    seen_okx_ccy: List[Optional[str]] = []

    def _bn_klines(tf: str, s: int, e: int, *, symbol: str = BINANCE_SYMBOL) -> List[Dict[str, Any]]:
        seen_klines.append(symbol)
        return _gen_klines(s, e, tf)

    def _bn_deriv(series_name: str, tf: str, s: int, e: int, *, now_ms: Optional[int] = None, symbol: str = "SOXLUSDT") -> List[Dict[str, Any]]:
        seen_bn_deriv.append(symbol)
        return []

    def _okx_oi(tf: str, s: int, e: int, *, symbol: str = OKX_FUT_SYMBOL) -> List[Dict[str, Any]]:
        seen_okx_oi.append(symbol)
        return []

    def _okx_ls(series_name: str, tf: str, s: int, e: int, *, symbol: str = OKX_FUT_SYMBOL, ccy: Optional[str] = None) -> List[Dict[str, Any]]:
        seen_okx_ccy.append(ccy)
        return []

    with SOXLArchiveStore(":memory:") as store:
        collector = SOXLDataCollector(
            store,
            timeframes=("1h",),
            initial_start_iso="2026-12-06T00:00:00Z",
            include_market_snapshots=False,
            fetch_bn_klines_fn=_bn_klines,
            fetch_funding_fn=lambda ex, sym, s, e: (8.0, _gen_funding(s, e)),
            fetch_bn_deriv_fn=_bn_deriv,
            fetch_okx_oi_fn=_okx_oi,
            fetch_okx_ls_fn=_okx_ls,
            now_ms_fn=lambda: t_end,
        )
        res = collector.collect_once(now_ms=t_end)
        assert res["status"] == "ok"
        assert "SOXL/USDT:USDT" in seen_klines
        assert "QQQ/USDT:USDT" in seen_klines
        assert "SOXLUSDT" in seen_bn_deriv
        assert "QQQUSDT" in seen_bn_deriv
        assert "SOXL-USDT-SWAP" in seen_okx_oi
        assert "QQQ-USDT-SWAP" in seen_okx_oi
        assert "SOXL" in seen_okx_ccy
        assert "QQQ" in seen_okx_ccy
        assert len(store.query_klines(symbol="SOXL/USDT:USDT", timeframe="1h")) == 3
        assert len(store.query_klines(symbol="QQQ/USDT:USDT", timeframe="1h")) == 3


def test_telegram_menu_data_status_and_manual_collect() -> None:
    import asyncio
    from exbot.cli import _default_policy
    from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
    from exbot.store import IntentStore
    from exbot.telegram import TelegramBotController, TelegramConfig, TelegramNotifier

    sent: List[Tuple[str, str]] = []

    def _send_fn(chat_id: str, text: str) -> None:
        sent.append((chat_id, text))

    def _edit_fn(_cid: str, _mid: int, _txt: str, _mk: Any) -> None:
        return None

    def _answer_cb_fn(_cqid: str, _txt: Optional[str], _alert: bool) -> None:
        return None

    t0 = parse_utc_ms("2026-12-06T00:00:00Z")

    async def _run() -> None:
        with SOXLArchiveStore(":memory:") as archive:
            archive.upsert_klines(
                exchange=BINANCE_EXCHANGE,
                symbol=BINANCE_SYMBOL,
                timeframe="1h",
                rows=_gen_klines(t0, t0 + 2 * HOUR_MS, "1h"),
                collected_ts=t0 + 2 * HOUR_MS,
            )
            calls: List[int] = []

            class _FakeCollector:
                store = archive

                def collect_once(self) -> Dict[str, Any]:
                    calls.append(1)
                    return {
                        "status": "ok",
                        "rows_upserted": 12,
                        "gaps_filled": 0,
                        "succeeded_streams": 89,
                        "attempted_streams": 89,
                        "error_count": 0,
                    }

            cfg = TelegramConfig(
                bot_token="123:abc",
                chat_id="1001",
                allowed_user_ids=(42,),
            )
            notifier = TelegramNotifier(
                cfg,
                send_fn=_send_fn,
                edit_fn=_edit_fn,
                answer_cb_fn=_answer_cb_fn,
            )
            ctrl = TelegramBotController(cfg, notifier=notifier)
            intent_store = IntentStore(":memory:")
            try:
                runner = ExecutionRunner(
                    policy=_default_policy(),
                    store=intent_store,
                    backend=DryRunBackend(),
                    config=RunnerConfig(confirm_live=False),
                    notifier=notifier,
                )
                runner._data_collector = _FakeCollector()

                _menu_text, menu_markup = ctrl.build_main_menu(runner)
                cbs = [
                    btn["callback_data"]
                    for row in menu_markup["inline_keyboard"]
                    for btn in row
                ]
                assert "menu:data_status" in cbs
                assert "action:collect_now" in cbs

                status_reply = await ctrl.handle_command(runner, "1001", "/datastatus")
                assert status_reply is not None
                assert "数据集合状态" in status_reply
                assert "K线" in status_reply

                cb_reply = await ctrl.handle_callback(
                    runner,
                    "1001",
                    1,
                    "action:collect_now",
                    callback_query_id="cq1",
                    user_id=42,
                )
                assert cb_reply is not None
                assert "手动数据归集" in cb_reply
                await asyncio.gather(*list(runner._manual_collect_tasks))
                assert len(calls) == 1
                assert any("数据归集" in txt for _cid, txt in sent)
            finally:
                intent_store.close()

    asyncio.run(_run())


def test_cold_compression_lossless_roundtrip_all_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "archive.sqlite"
    t0 = parse_utc_ms("2026-10-01T00:00:00Z")
    t_now = t0 + 30 * DAY_MS

    with SOXLArchiveStore(db_path) as store:
        store.upsert_klines(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            timeframe="1h",
            rows=_gen_klines(t0, t_now, "1h"),
            collected_ts=t_now,
        )
        store.upsert_funding_rates(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            rows=_gen_funding(t0, t_now),
            funding_interval_hours=8.0,
            collected_ts=t_now,
        )
        store.upsert_open_interest(
            exchange=OKX_EXCHANGE,
            symbol=OKX_FUT_SYMBOL,
            timeframe="4h",
            rows=_gen_oi(t0, t_now, "4h"),
            collected_ts=t_now,
        )
        store.upsert_long_short_ratios(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            timeframe="4h",
            series="global_account_ratio",
            rows=_gen_ls(t0, t_now, "4h", with_accounts=True),
            collected_ts=t_now,
        )
        store.upsert_taker_buy_sell(
            exchange=OKX_EXCHANGE,
            symbol=OKX_FUT_SYMBOL,
            timeframe="4h",
            rows=_gen_taker(t0, t_now, "4h"),
            collected_ts=t_now,
        )
        store.upsert_market_snapshots(
            [
                {
                    "exchange": BINANCE_EXCHANGE,
                    "market_type": "futures",
                    "symbol": BINANCE_SYMBOL,
                    "ts": t0 + HOUR_MS,
                    "last": 35.1,
                    "bid": 35.0,
                    "ask": 35.2,
                },
                {
                    "exchange": BINANCE_EXCHANGE,
                    "market_type": "futures",
                    "symbol": BINANCE_SYMBOL,
                    "ts": t_now - HOUR_MS,
                    "last": 38.1,
                    "bid": 38.0,
                    "ask": 38.2,
                },
            ]
        )

        before_klines = store.query_klines(timeframe="1h")
        before_funding = store.query_funding_rates(exchange=BINANCE_EXCHANGE, symbol=BINANCE_SYMBOL)
        before_oi = store.query_open_interest(exchange=OKX_EXCHANGE, symbol=OKX_FUT_SYMBOL, timeframe="4h")
        before_ls = store.query_long_short_ratios(
            exchange=BINANCE_EXCHANGE, symbol=BINANCE_SYMBOL, timeframe="4h", series="global_account_ratio"
        )
        before_taker = store.query_taker_buy_sell(exchange=OKX_EXCHANGE, symbol=OKX_FUT_SYMBOL, timeframe="4h")
        before_snaps = store.query_market_snapshots(exchange=BINANCE_EXCHANGE, market_type="futures", symbol=BINANCE_SYMBOL)
        before_cov = store.get_coverage_summary()

        comp = store.compress_cold_data(hot_days=14, now_ms=t_now, codec="zlib", vacuum=True)
        assert comp["chunks_written"] > 0
        assert comp["rows_archived"] == comp["hot_rows_deleted"]
        assert comp["storage"]["cold_rows"] == comp["rows_archived"]
        assert comp["storage"]["hot_rows"] > 0
        assert comp["storage"]["compression_ratio"] > 1.0
        assert comp["vacuumed"] is True

        # Streaming iterators and query_* must match original data bit-for-bit
        assert list(store.iter_klines(timeframe="1h")) == before_klines
        assert store.query_funding_rates(exchange=BINANCE_EXCHANGE, symbol=BINANCE_SYMBOL) == before_funding
        assert store.query_open_interest(exchange=OKX_EXCHANGE, symbol=OKX_FUT_SYMBOL, timeframe="4h") == before_oi
        assert (
            store.query_long_short_ratios(
                exchange=BINANCE_EXCHANGE, symbol=BINANCE_SYMBOL, timeframe="4h", series="global_account_ratio"
            )
            == before_ls
        )
        assert store.query_taker_buy_sell(exchange=OKX_EXCHANGE, symbol=OKX_FUT_SYMBOL, timeframe="4h") == before_taker
        assert store.query_market_snapshots(exchange=BINANCE_EXCHANGE, market_type="futures", symbol=BINANCE_SYMBOL) == before_snaps

        after_cov = store.get_coverage_summary()
        assert after_cov["klines"] == before_cov["klines"]
        assert after_cov["funding_rates"] == before_cov["funding_rates"]
        assert after_cov["open_interest"] == before_cov["open_interest"]
        assert after_cov["long_short_ratios"] == before_cov["long_short_ratios"]
        assert after_cov["taker_buy_sell"] == before_cov["taker_buy_sell"]
        assert after_cov["market_snapshots"] == before_cov["market_snapshots"]

        # Restore back to hot tables and verify cold chunks are removed when delete_chunks=True
        restored = store.decompress_cold_data(delete_chunks=True, vacuum=True)
        assert restored["rows_restored"] == comp["rows_archived"]
        assert restored["storage"]["cold_rows"] == 0
        assert restored["storage"]["cold_chunks"] == 0
        assert store.query_klines(timeframe="1h") == before_klines


def test_cold_chunk_merge_overlap_and_sha256_integrity() -> None:
    t0 = parse_utc_ms("2026-10-01T00:00:00Z")
    t_now = t0 + 20 * DAY_MS
    bars = _gen_klines(t0, t0 + 5 * DAY_MS, "1h")
    # Leave a hole in the middle [10..15]
    bars_with_hole = bars[:10] + bars[15:]

    with SOXLArchiveStore(":memory:") as store:
        store.upsert_klines(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            timeframe="1h",
            rows=bars_with_hole,
            collected_ts=t0 + 5 * DAY_MS,
        )
        store.compress_cold_data(hot_days=10, now_ms=t_now, codec="lzma")
        assert store.get_max_ts("klines", exchange=BINANCE_EXCHANGE, symbol=BINANCE_SYMBOL, timeframe="1h") == bars[-1]["ts"]

        # Gap detection must still see the hole inside the cold chunk
        ts_all = store.get_timestamps("klines", exchange=BINANCE_EXCHANGE, symbol=BINANCE_SYMBOL, timeframe="1h")
        gaps = store.find_internal_gaps(ts_all, TF_MS["1h"])
        assert len(gaps) == 1

        # Re-insert missing hole rows into hot table, verify merged query is seamless, then re-compress
        store.upsert_klines(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            timeframe="1h",
            rows=bars[10:15],
            collected_ts=t_now,
        )
        merged_q = store.query_klines(timeframe="1h")
        assert [r["ts"] for r in merged_q] == [b["ts"] for b in bars]
        assert [r["close"] for r in merged_q] == [b["close"] for b in bars]
        store.compress_cold_data(hot_days=10, now_ms=t_now, codec="lzma")
        recomp_q = store.query_klines(timeframe="1h")
        assert [r["ts"] for r in recomp_q] == [b["ts"] for b in bars]
        assert [r["close"] for r in recomp_q] == [b["close"] for b in bars]
        assert store.get_storage_stats()["hot_rows"] == 0

        # Tamper with cold chunk SHA256 -> must fail loudly
        store._conn.execute("UPDATE cold_archive_chunks SET sha256 = 'deadbeef' WHERE id = 1")
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            store.query_klines(timeframe="1h")


def test_collector_auto_compress_and_cli_compress(tmp_path: Path) -> None:
    from scripts.collect_market_data import main as cli_main

    db_path = tmp_path / "cli_archive.sqlite"
    t0 = parse_utc_ms("2026-10-01T00:00:00Z")
    t_now = t0 + 25 * DAY_MS

    with SOXLArchiveStore(db_path) as store:
        collector = SOXLDataCollector(
            store,
            timeframes=("4h",),
            initial_start_iso="2026-10-01T00:00:00Z",
            include_market_snapshots=False,
            auto_compress_hot_days=14,
            fetch_bn_klines_fn=lambda tf, s, e: _gen_klines(s, e, tf),
            fetch_funding_fn=lambda ex, sym, s, e: (8.0, _gen_funding(s, e)),
            fetch_bn_deriv_fn=lambda sn, tf, s, e, now_ms=None: (
                _gen_oi(s, e, tf) if sn == "open_interest" else (
                    _gen_taker(s, e, tf) if sn == "taker_buy_sell" else _gen_ls(s, e, tf, with_accounts=True)
                )
            ),
            fetch_okx_oi_fn=lambda tf, s, e: _gen_oi(s, e, tf),
            fetch_okx_ls_fn=lambda sn, tf, s, e: _gen_taker(s, e, tf) if sn == "taker_buy_sell" else _gen_ls(s, e, tf, with_accounts=False),
        )
        res = collector.collect_once(now_ms=t_now)
        assert res["status"] == "ok"
        assert "compression" in res
        assert res["compression"]["rows_archived"] > 0

    assert cli_main(["--db", str(db_path), "--compress", "--hot-days", "7", "--vacuum", "--json"]) == 0
    assert cli_main(["--db", str(db_path), "--status", "--json"]) == 0
    assert cli_main(["--db", str(db_path), "--decompress", "--delete-chunks", "--json"]) == 0


def test_multiseries_hot_cold_dedup_and_overlap_coverage() -> None:
    t0 = parse_utc_ms("2026-10-01T00:00:00Z")
    t_now = t0 + 30 * DAY_MS

    with SOXLArchiveStore(":memory:") as store:
        store.upsert_funding_rates(
            exchange=BINANCE_EXCHANGE,
            symbol="S",
            rows=[{"ts": t0, "funding_rate": 0.001}],
            funding_interval_hours=8.0,
            collected_ts=t0,
        )
        store.upsert_funding_rates(
            exchange=OKX_EXCHANGE,
            symbol="S",
            rows=[{"ts": t0, "funding_rate": 0.002}],
            funding_interval_hours=8.0,
            collected_ts=t0,
        )
        store.compress_cold_data(hot_days=10, now_ms=t_now)

        # Insert hot rows in reverse key order (okx before binance) at the same ts
        store.upsert_funding_rates(
            exchange=OKX_EXCHANGE,
            symbol="S",
            rows=[{"ts": t0, "funding_rate": 0.022}],
            funding_interval_hours=8.0,
            collected_ts=t_now,
        )
        store.upsert_funding_rates(
            exchange=BINANCE_EXCHANGE,
            symbol="S",
            rows=[{"ts": t0, "funding_rate": 0.011}],
            funding_interval_hours=8.0,
            collected_ts=t_now,
        )

        rows = store.query_funding_rates()
        assert [(r["exchange"], r["funding_rate"]) for r in rows] == [
            (BINANCE_EXCHANGE, 0.011),
            (OKX_EXCHANGE, 0.022),
        ]

        # Decompress without deleting chunks -> coverage count must not double-count
        store.decompress_cold_data(delete_chunks=False)
        cov = store.get_coverage_summary()
        assert [(r["exchange"], r["count"]) for r in cov["funding_rates"]] == [
            (BINANCE_EXCHANGE, 1),
            (OKX_EXCHANGE, 1),
        ]


def test_export_snapshot_file_roundtrip(tmp_path: Path) -> None:
    """MarketArchiveStore.export_snapshot_file exports valid SOXLSnapshot JSON with zero API calls."""
    from strategies.soxl_data import SOXLSnapshot, is_valid_snapshot_file

    db_path = tmp_path / "archive.sqlite"
    snap_path = tmp_path / "soxl_usdt_fut_snapshot.json"
    snap_path.write_text(
        json.dumps(
            {
                "metadata": {"symbol": BINANCE_SYMBOL, "exchange": BINANCE_EXCHANGE},
                "instrument_spec": {"symbol": BINANCE_SYMBOL, "tick_size": "0.01"},
                "leverage_tiers": {"tiers": []},
                "funding_info": {"funding_interval_hours": 8},
                "klines": {"30m": [], "1h": [], "4h": []},
                "funding": [],
                "open_interest": {},
                "long_short": {},
            }
        ),
        encoding="utf-8",
    )

    base_ts = 1796601600000
    with SOXLArchiveStore(db_path) as store:
        for tf, step_ms in (("30m", 1_800_000), ("1h", 3_600_000), ("4h", 14_400_000)):
            store.upsert_klines(
                exchange=BINANCE_EXCHANGE,
                symbol=BINANCE_SYMBOL,
                timeframe=tf,
                rows=[
                    {
                        "ts": base_ts + i * step_ms,
                        "open": 34.0 + i,
                        "high": 35.0 + i,
                        "low": 33.5 + i,
                        "close": 34.5 + i,
                        "base_volume": 100.0,
                        "quote_volume": 3450.0,
                        "closed": True,
                    }
                    for i in range(2)
                ],
                collected_ts=base_ts,
            )
        store.upsert_funding_rates(
            exchange=BINANCE_EXCHANGE,
            symbol=BINANCE_SYMBOL,
            rows=[{"ts": base_ts, "funding_rate": 0.0001, "mark_price": 34.5}],
            funding_interval_hours=8.0,
            collected_ts=base_ts,
        )
        out = store.export_snapshot_file(snap_path)
        assert out == snap_path

    assert is_valid_snapshot_file(snap_path)
    payload = json.loads(snap_path.read_text(encoding="utf-8"))
    assert payload["instrument_spec"] == {"symbol": BINANCE_SYMBOL, "tick_size": "0.01"}
    assert payload["metadata"]["exported_from_archive"] is True
    snap = SOXLSnapshot.from_payload(payload)
    assert len(snap.bars_by_tf["30m"]) == 2
    assert len(snap.bars_by_tf["1h"]) == 2
    assert len(snap.bars_by_tf["4h"]) == 2
    assert len(snap.funding_events) == 1
