# -*- coding: utf-8 -*-
"""Offline deterministic verification & causality tests for SOXL/USDT:USDT research.

Milestone M4:
  - Phase 1: M1 (`strategies.soxl_data`) volume preservation, exact calendar & B&H parity,
    strict zero-lookahead causality invariance, incremental technical parity against
    `exdata.technicals.compute()`, pre-Nov-7 / `enable_derivatives=False` fallback,
    and W4 30m traversal performance bound.
  - Phase 2: M2/M3 (`strategies.soxl_common`, `strategies.soxl_paradigms`) dynamic 1x-3x
    sizing & stop geometry, crowding brake, flat-before-reverse, `pessimistic_sl_first`
    collision ordering, NEXT_OPEN + PESSIMISTIC stress compatibility, end-to-end
    strategy causality invariance, and W_LS / W4 acceptance invariants.
"""

from __future__ import annotations

import copy
from decimal import Decimal
import time
from typing import Any, Dict, List, Optional, Tuple

import pytest

from exbacktest.engine import BacktestContext, BacktestEngine
from exbacktest.models import (
    BacktestConfig,
    Bar,
    FeeSchedule,
    FillConfig,
    IntraBarPath,
    MarketFillTiming,
)
from exdata import technicals as exdata_technicals
from exexec.models import ZERO, MarginMode, MarketPrecision, Side
from strategies.soxl_common import (
    RangeStrategy,
    RiskBudget,
    SOXLBaseStrategy,
    TradeAuditRecord,
    _EntryPlan,
    build_soxl_instrument_and_config,
    compute_dynamic_sizing,
    run_window_backtest,
    validate_stop_geometry,
)
from strategies.soxl_data import (
    DAY_MS,
    DEFAULT_SNAPSHOT_PATH,
    EXCHANGE,
    MARKET_TYPE,
    NATIVE_SYMBOL,
    SYMBOL,
    TF_MS,
    TIMEFRAMES,
    W1,
    W2,
    W3,
    W4,
    W_LS_DEFAULT,
    CausalMarketFeed,
    CausalSnapshot,
    EvalWindow,
    SOXLSnapshot,
    bars_from_exdata_rows,
    bars_to_exdata_series,
    build_funding_events,
    build_instrument_config,
    compute_bh_return_pct,
    get_eval_windows,
    make_w_ls,
    normalize_exdata_kline_rows,
    parse_utc_ms,
)


@pytest.fixture(scope="module")
def snapshot() -> SOXLSnapshot:
    assert DEFAULT_SNAPSHOT_PATH.exists(), f"Missing frozen snapshot: {DEFAULT_SNAPSHOT_PATH}"
    import json

    with open(DEFAULT_SNAPSHOT_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return SOXLSnapshot.from_payload(payload)


@pytest.fixture(scope="module")
def causal_feed(snapshot: SOXLSnapshot) -> CausalMarketFeed:
    return CausalMarketFeed.from_snapshot(snapshot)


# ---------------------------------------------------------------------------
# 1. Volume Preservation & Instrument Adapter
# ---------------------------------------------------------------------------


def test_snapshot_volume_preservation_across_all_timeframes(snapshot: SOXLSnapshot) -> None:
    """Every loaded bar on 30m/1h/4h preserves base_volume (> 0) and quote_volume."""
    for tf in TIMEFRAMES:
        bars = snapshot.bars_by_tf[tf]
        assert len(bars) > 0
        assert all(b.closed for b in bars)
        assert all(b.volume > Decimal("0") for b in bars), f"Zero volume bar found in {tf}"
        assert all(
            b.quote_volume is not None and b.quote_volume > Decimal("0") for b in bars
        ), f"Missing/zero quote_volume in {tf}"

        series = bars_to_exdata_series(bars[:50])
        assert len(series) == 50
        for b, s in zip(bars[:50], series):
            assert s["ts"] == b.ts
            assert s["bv"] == pytest.approx(float(b.volume))
            assert s["qv"] == pytest.approx(float(b.quote_volume))
            assert s["bv"] > 0.0
            assert s["qv"] > 0.0


def test_normalize_and_bars_from_exdata_injects_base_volume() -> None:
    """Raw exdata klines omit `volume`; adapter injects `base_volume` and preserves `quote_volume`."""
    raw = [
        {
            "ts": 1_780_272_000_000,
            "open": 100.0,
            "high": 105.0,
            "low": 98.0,
            "close": 102.0,
            "base_volume": 1234.56,
            "quote_volume": 125_925.12,
            "closed": True,
        },
        {
            "ts": 1_780_275_600_000,
            "open": 102.0,
            "high": 106.0,
            "low": 101.0,
            "close": 104.0,
            "base_volume": 500.0,
            "quote_volume": 52_000.0,
            "closed": False,
        },
    ]
    norm = normalize_exdata_kline_rows(raw)
    assert norm[0]["volume"] == 1234.56
    assert norm[0]["quote_volume"] == 125_925.12

    closed_bars = bars_from_exdata_rows(raw, symbol=SYMBOL, timeframe="1h", include_unclosed=False)
    assert len(closed_bars) == 1
    assert closed_bars[0].volume == Decimal("1234.56")
    assert closed_bars[0].quote_volume == Decimal("125925.12")

    series = bars_to_exdata_series(closed_bars)
    assert series[0]["bv"] == pytest.approx(1234.56)
    assert series[0]["qv"] == pytest.approx(125_925.12)


def test_instrument_config_preserves_soxl_spec_and_tiers(snapshot: SOXLSnapshot) -> None:
    cfg = build_instrument_config(snapshot, leverage=Decimal("5"), margin_mode=MarginMode.CROSS)
    assert cfg.symbol == SYMBOL
    assert cfg.precision.price_tick == Decimal("0.01")
    assert cfg.precision.amount_step == Decimal("0.01")
    assert cfg.precision.min_amount == Decimal("0.01")
    assert cfg.precision.min_notional == Decimal("5")
    assert cfg.precision.contract_size == Decimal("1")
    assert cfg.leverage == Decimal("5")
    assert cfg.margin_mode == MarginMode.CROSS
    assert cfg.funding_interval_hours == Decimal("8")
    assert cfg.tiers is not None and len(cfg.tiers) >= 3
    assert cfg.mmr_for_notional(Decimal("10000")) == Decimal("0.01")


# ---------------------------------------------------------------------------
# 2. Exact Calendar & Buy-and-Hold Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("win_name", "expected_4h_bars", "expected_bh_pct"),
    [
        ("W1", 121, 3.36),
        ("W2", 121, -38.77),
        ("W3", 91, -29.02),
        ("W4", 925, -80.75),
        ("W_LS", 179, -12.58),
    ],
)
def test_exact_calendar_and_bh_parity_across_timeframes(
    snapshot: SOXLSnapshot,
    win_name: str,
    expected_4h_bars: int,
    expected_bh_pct: float,
) -> None:
    """All windows (W1..W4, W_LS) match exact calendar bounds, bar counts, and B&H across 4h/1h/30m."""
    windows = get_eval_windows(snapshot)
    win = windows[win_name]
    duration_ms = win.eval_end_decision_ts - win.eval_start_ts
    assert duration_ms == expected_4h_bars * TF_MS["4h"]

    bh_by_tf: Dict[str, float] = {}
    for tf in ("4h", "1h", "30m"):
        tf_ms = TF_MS[tf]
        win_bars, eval_bars = win.filter_bars(snapshot.bars_by_tf[tf], tf)
        expected_count = duration_ms // tf_ms
        assert len(eval_bars) == expected_count, (
            f"{win_name} {tf}: expected {expected_count} eval bars, got {len(eval_bars)}"
        )
        assert eval_bars[0].ts == win.eval_start_ts
        assert eval_bars[-1].ts + tf_ms == win.eval_end_decision_ts

        # Verify >= 30 days price warmup strictly prior to eval_start_ts
        warmup_only = [b for b in win_bars if b.ts < win.eval_start_ts]
        assert len(warmup_only) >= (30 * DAY_MS) // tf_ms
        assert warmup_only[0].ts >= win.warmup_start_ts
        assert warmup_only[-1].ts < win.eval_start_ts

        bh = compute_bh_return_pct(eval_bars)
        assert bh is not None
        bh_f = float(bh)
        bh_by_tf[tf] = bh_f
        assert bh_f == pytest.approx(expected_bh_pct, abs=0.05), (
            f"{win_name} {tf} B&H={bh_f:.4f}% != expected {expected_bh_pct:.2f}%"
        )

    # First open and last close align within tick precision across all 3 timeframes
    assert bh_by_tf["1h"] == pytest.approx(bh_by_tf["4h"], abs=0.01)
    assert bh_by_tf["30m"] == pytest.approx(bh_by_tf["4h"], abs=0.01)


def test_make_w_ls_binds_dynamically_to_snapshot_metadata() -> None:
    custom_start = parse_utc_ms("2026-11-10T00:00:00Z")
    custom_ls_start = parse_utc_ms("2026-11-11T04:00:00Z")
    custom_end = parse_utc_ms("2026-12-10T20:00:00Z")
    w_ls = make_w_ls(
        {
            "metadata": {
                "derivatives_coverage_start_ts": custom_start,
                "ls_start_ts": custom_ls_start,
                "latest_common_closed_decision_ts": custom_end,
            }
        }
    )
    assert w_ls.name == "W_LS"
    assert w_ls.eval_start_ts == custom_ls_start
    assert w_ls.eval_end_decision_ts == custom_end
    assert w_ls.warmup_start_ts == custom_ls_start - 30 * DAY_MS

    # Missing fields fall back to W_LS_DEFAULT
    assert make_w_ls({}) == W_LS_DEFAULT


# ---------------------------------------------------------------------------
# 3. Strict Zero-Lookahead Causality Invariance
# ---------------------------------------------------------------------------


def _extract_snapshot_view(snap) -> Dict[str, Any]:
    return {
        "bars": {tf: [(b.ts, b.open, b.high, b.low, b.close, b.volume) for b in snap.bars(tf, limit=5)] for tf in TIMEFRAMES},
        "tech": {tf: snap.technicals(tf) for tf in TIMEFRAMES},
        "funding_latest": snap.funding_latest(),
        "funding_stats": snap.funding_stats(),
        "oi_latest": {tf: snap.open_interest_latest(tf) for tf in TIMEFRAMES},
        "oi_stats": {tf: snap.oi_quote_stats(tf) for tf in TIMEFRAMES},
        "oi_chg": {tf: snap.oi_quote_change_pct(tf) for tf in TIMEFRAMES},
        "taker_latest": {tf: snap.long_short_latest("taker_buy_sell", tf) for tf in TIMEFRAMES},
        "taker_stats": {tf: snap.taker_buy_sell_stats(tf) for tf in TIMEFRAMES},
        "top_pos_stats": {tf: snap.top_position_ratio_stats(tf) for tf in TIMEFRAMES},
        "top_acc_stats": {tf: snap.top_account_ratio_stats(tf) for tf in TIMEFRAMES},
        "global_acc_stats": {tf: snap.global_account_ratio_stats(tf) for tf in TIMEFRAMES},
    }


def _mutate_future_bar(bar: Bar, factor: Decimal = Decimal("10")) -> Bar:
    return Bar(
        symbol=bar.symbol,
        timeframe=bar.timeframe,
        ts=bar.ts,
        open=bar.open * factor + Decimal("500"),
        high=bar.high * factor + Decimal("900"),
        low=bar.low * Decimal("0.1"),
        close=bar.close * factor + Decimal("700"),
        volume=bar.volume * Decimal("99"),
        quote_volume=(bar.quote_volume or Decimal("1")) * Decimal("999"),
        closed=bar.closed,
    )


def test_zero_lookahead_future_mutation_invariance(snapshot: SOXLSnapshot) -> None:
    """Mutating any data whose available_ts > decision_ts yields bit-for-bit identical snapshots."""
    # Mid-W_LS decision_ts at 16:30Z (so 4h 16:00Z bar [16:00, 20:00) is STILL OPEN!)
    decision_ts = parse_utc_ms("2026-11-25T16:30:00Z")

    base_feed = CausalMarketFeed.from_snapshot(snapshot)
    base_view = _extract_snapshot_view(base_feed.snapshot_at(decision_ts))

    # Sanity check: 4h 12:00Z is visible, 4h 16:00Z is NOT visible; 1h 15:00Z is visible, 16:00Z is NOT;
    # 30m 16:00Z is visible, 16:30Z is NOT.
    assert base_feed.snapshot_at(decision_ts).latest_bar("4h").ts == parse_utc_ms("2026-11-25T12:00:00Z")
    assert base_feed.snapshot_at(decision_ts).latest_bar("1h").ts == parse_utc_ms("2026-11-25T15:00:00Z")
    assert base_feed.snapshot_at(decision_ts).latest_bar("30m").ts == parse_utc_ms("2026-11-25T16:00:00Z")

    # Mutate all future bars (b.ts + TF_MS[tf] > decision_ts) and also inject an unclosed past bar
    mutated_bars: Dict[str, List[Bar]] = {}
    for tf in TIMEFRAMES:
        tf_ms = TF_MS[tf]
        out: List[Bar] = []
        for b in snapshot.bars_by_tf[tf]:
            if b.ts + tf_ms > decision_ts:
                out.append(_mutate_future_bar(b))
            else:
                out.append(b)
        # Inject an unclosed bar with ts + tf_ms <= decision_ts (must be ignored by closed-only filter)
        out.append(
            Bar(
                symbol=SYMBOL,
                timeframe=tf,
                ts=decision_ts - tf_ms,
                open=Decimal("9999"),
                high=Decimal("9999"),
                low=Decimal("1"),
                close=Decimal("9999"),
                volume=Decimal("999999"),
                quote_volume=Decimal("99999999"),
                closed=False,
            )
        )
        mutated_bars[tf] = out

    # Mutate future funding (r.ts > decision_ts)
    mutated_funding = copy.deepcopy(snapshot.funding_raw)
    for r in mutated_funding:
        if int(r["ts"]) > decision_ts:
            r["funding_rate"] = 0.9999

    # Mutate future OI (r.ts > decision_ts)
    mutated_oi = copy.deepcopy(snapshot.open_interest)
    for tf in TIMEFRAMES:
        for r in mutated_oi[tf]:
            if int(r["ts"]) > decision_ts:
                r["oi_base"] = 999_999_999.0
                r["oi_quote"] = 999_999_999_999.0

    # Mutate future L/S:
    # - ratio snapshots: r.ts > decision_ts
    # - taker_buy_sell interval aggregate: r.ts + TF_MS[tf] > decision_ts
    mutated_ls = copy.deepcopy(snapshot.long_short)
    for tf in TIMEFRAMES:
        tf_ms = TF_MS[tf]
        for s_name in ("global_account_ratio", "top_account_ratio", "top_position_ratio"):
            for r in mutated_ls[tf][s_name]:
                if int(r["ts"]) > decision_ts:
                    r["long_short_ratio"] = 88.88
                    r["long_account"] = 0.99
                    r["short_account"] = 0.01
        for r in mutated_ls[tf]["taker_buy_sell"]:
            if int(r["ts"]) + tf_ms > decision_ts:
                r["buy_sell_ratio"] = 77.77
                r["buy_volume"] = 1e12
                r["sell_volume"] = 1.0

    mut_feed = CausalMarketFeed(
        bars_by_tf=mutated_bars,
        funding_rows=mutated_funding,
        open_interest_by_tf=mutated_oi,
        long_short_by_tf=mutated_ls,
    )
    mut_view = _extract_snapshot_view(mut_feed.snapshot_at(decision_ts))

    assert mut_view == base_view


def test_taker_buy_sell_vs_snapshot_exact_boundary_causality() -> None:
    """Explicitly test r.ts == decision_ts boundary for interval-aggregate taker vs point-in-time OI/ratio."""
    decision_ts = parse_utc_ms("2026-11-20T16:00:00Z")
    tf = "1h"
    tf_ms = TF_MS[tf]

    bars_1h = [
        Bar(
            symbol=SYMBOL,
            timeframe=tf,
            ts=decision_ts - tf_ms,
            open=Decimal("50"),
            high=Decimal("52"),
            low=Decimal("49"),
            close=Decimal("51"),
            volume=Decimal("100"),
            quote_volume=Decimal("5100"),
            closed=True,
        ),
        # This bar opens AT decision_ts, closes at decision_ts + 1h -> NOT visible at decision_ts
        Bar(
            symbol=SYMBOL,
            timeframe=tf,
            ts=decision_ts,
            open=Decimal("51"),
            high=Decimal("99"),
            low=Decimal("10"),
            close=Decimal("90"),
            volume=Decimal("9999"),
            quote_volume=Decimal("999999"),
            closed=True,
        ),
    ]

    oi_rows = [
        {"ts": decision_ts - tf_ms, "oi_base": 100.0, "oi_quote": 5000.0},
        # Point-in-time snapshot AT decision_ts -> MUST be visible
        {"ts": decision_ts, "oi_base": 120.0, "oi_quote": 6120.0},
        # Future snapshot 1ms after -> MUST be excluded
        {"ts": decision_ts + 1, "oi_base": 999.0, "oi_quote": 99999.0},
    ]

    ratio_rows = [
        {"ts": decision_ts - tf_ms, "long_short_ratio": 2.0, "long_account": 0.67, "short_account": 0.33},
        # Point-in-time snapshot AT decision_ts -> MUST be visible
        {"ts": decision_ts, "long_short_ratio": 3.5, "long_account": 0.78, "short_account": 0.22},
        # Future snapshot -> MUST be excluded
        {"ts": decision_ts + 1, "long_short_ratio": 99.0, "long_account": 0.99, "short_account": 0.01},
    ]

    taker_rows = [
        # Interval [decision_ts - tf_ms, decision_ts) -> closes AT decision_ts -> MUST be visible
        {"ts": decision_ts - tf_ms, "buy_sell_ratio": 1.25, "buy_volume": 500.0, "sell_volume": 400.0},
        # Boundary: r.ts == decision_ts < r.ts + tf_ms -> interval still open -> MUST be excluded!
        {"ts": decision_ts, "buy_sell_ratio": 99.9, "buy_volume": 99999.0, "sell_volume": 1.0},
    ]

    funding_rows = [
        {"ts": decision_ts, "funding_rate": -0.0005},
        {"ts": decision_ts + 1, "funding_rate": 0.5},
    ]

    feed = CausalMarketFeed(
        bars_by_tf={"1h": bars_1h},
        funding_rows=funding_rows,
        open_interest_by_tf={"1h": oi_rows},
        long_short_by_tf={
            "1h": {
                "global_account_ratio": ratio_rows,
                "top_account_ratio": ratio_rows,
                "top_position_ratio": ratio_rows,
                "taker_buy_sell": taker_rows,
            }
        },
    )

    snap = feed.snapshot_at(decision_ts)
    assert snap.latest_bar("1h").ts == decision_ts - tf_ms
    assert snap.open_interest_latest("1h")["oi_quote"] == pytest.approx(6120.0)
    assert snap.long_short_latest("top_position_ratio", "1h")["long_short_ratio"] == pytest.approx(3.5)
    assert snap.long_short_latest("global_account_ratio", "1h")["long_short_ratio"] == pytest.approx(3.5)
    assert snap.funding_latest()["funding_rate"] == pytest.approx(-0.0005)

    # Critical interval boundary check: r.ts == decision_ts MUST be excluded for taker_buy_sell
    taker_latest = snap.long_short_latest("taker_buy_sell", "1h")
    assert taker_latest is not None
    assert taker_latest["ts"] == decision_ts - tf_ms
    assert taker_latest["buy_sell_ratio"] == pytest.approx(1.25)
    assert snap.taker_buy_sell_stats("1h")["latest"] == pytest.approx(1.25)

    # 1h later, the interval [decision_ts, decision_ts + tf_ms) closes and becomes visible
    snap_next = feed.snapshot_at(decision_ts + tf_ms)
    assert snap_next.long_short_latest("taker_buy_sell", "1h")["ts"] == decision_ts
    assert snap_next.long_short_latest("taker_buy_sell", "1h")["buy_sell_ratio"] == pytest.approx(99.9)


def test_fractal_sr_requires_right_2_closed_bars_zero_pivot_lookahead() -> None:
    """A high/low spike at bar i is NOT exposed in sr_zones until i+2 closed bars have completed."""
    tf = "1h"
    tf_ms = TF_MS[tf]
    t0 = parse_utc_ms("2026-11-01T00:00:00Z")
    # 10 bars: steady around 50, spike high at index 5 (price 80), then bars 6, 7 lower.
    closes = [50.0, 50.0, 50.0, 50.0, 50.0, 51.0, 50.0, 50.0, 50.0]
    highs = [51.0, 51.0, 51.0, 51.0, 51.0, 80.0, 51.0, 51.0, 51.0]
    lows = [49.0, 49.0, 49.0, 49.0, 49.0, 49.0, 49.0, 49.0, 49.0]
    bars = [
        Bar(
            symbol=SYMBOL,
            timeframe=tf,
            ts=t0 + i * tf_ms,
            open=Decimal(str(closes[i])),
            high=Decimal(str(highs[i])),
            low=Decimal(str(lows[i])),
            close=Decimal(str(closes[i])),
            volume=Decimal("100"),
            quote_volume=Decimal("5000"),
            closed=True,
        )
        for i in range(len(closes))
    ]
    feed = CausalMarketFeed(bars_by_tf={tf: bars})

    # At bar 6 close (only 1 bar after spike at bar 5): spike 80.0 MUST NOT be a confirmed resistance!
    res_at_6 = feed.snapshot_at(t0 + 7 * tf_ms).technicals(tf)["levels"]["sr_zones"]["resistance"]
    assert all(z["price"] != pytest.approx(80.0) for z in res_at_6)

    # At bar 7 close (2 bars after spike at bar 5): spike 80.0 is now causally confirmed!
    res_at_7 = feed.snapshot_at(t0 + 8 * tf_ms).technicals(tf)["levels"]["sr_zones"]["resistance"]
    assert any(z["price"] == pytest.approx(80.0) for z in res_at_7)


# ---------------------------------------------------------------------------
# 4. Incremental Technical Parity vs exdata.technicals.compute()
# ---------------------------------------------------------------------------


def _assert_nested_close(got: Any, exp: Any, path: str = "") -> None:
    if isinstance(exp, dict):
        assert isinstance(got, dict), f"Type mismatch at {path}: {type(got)} vs dict"
        assert set(got.keys()) == set(exp.keys()), f"Key mismatch at {path}: {set(got.keys()) ^ set(exp.keys())}"
        for k in exp:
            # `notes` formats rounded numbers into text; verify all structured numbers directly
            if k == "notes":
                continue
            _assert_nested_close(got[k], exp[k], f"{path}.{k}")
    elif isinstance(exp, list):
        assert isinstance(got, list) and len(got) == len(exp), f"List mismatch at {path}"
        for idx, (g_item, e_item) in enumerate(zip(got, exp)):
            _assert_nested_close(g_item, e_item, f"{path}[{idx}]")
    elif isinstance(exp, bool) or exp is None:
        assert got is exp, f"Mismatch at {path}: {got!r} != {exp!r}"
    elif isinstance(exp, float):
        assert got == pytest.approx(exp, rel=1e-9, abs=1e-7), f"Float mismatch at {path}: {got} != {exp}"
    else:
        assert got == exp, f"Value mismatch at {path}: {got!r} != {exp!r}"


@pytest.mark.parametrize(
    ("tf", "iso_ts"),
    [
        ("4h", "2026-06-05T00:00:00Z"),   # early warmup (~24 bars)
        ("4h", "2026-07-10T12:00:00Z"),   # ~237 bars (> 200 lookback)
        ("4h", "2026-11-25T16:00:00Z"),   # deep series (~1066 bars)
        ("1h", "2026-06-03T00:00:00Z"),   # 48 bars
        ("1h", "2026-09-05T12:00:00Z"),   # > 2000 bars
        ("1h", "2026-12-01T00:00:00Z"),   # > 4000 bars
        ("30m", "2026-07-05T00:00:00Z"),  # W4 start (~1632 bars)
        ("30m", "2026-11-20T16:30:00Z"),  # mid W_LS (~8289 bars)
    ],
)
def test_incremental_technical_parity_with_exdata_compute(
    snapshot: SOXLSnapshot,
    causal_feed: CausalMarketFeed,
    tf: str,
    iso_ts: str,
) -> None:
    """CausalMarketFeed incremental technicals match exdata.technicals.compute() on causal prefixes."""
    decision_ts = parse_utc_ms(iso_ts)
    snap = causal_feed.snapshot_at(decision_ts)
    got = snap.technicals(tf)
    assert got is not None

    tf_ms = TF_MS[tf]
    causal_bars = [
        b for b in snapshot.bars_by_tf[tf] if b.closed and b.ts + tf_ms <= decision_ts
    ]
    series = bars_to_exdata_series(causal_bars)
    expected = exdata_technicals.compute(
        series, timeframe=tf, lookback=min(200, len(series)), profile_bins=20
    )

    _assert_nested_close(got, expected, path=f"{tf}@{iso_ts}")


# ---------------------------------------------------------------------------
# 5. Pre-Nov-7 Missing Derivatives Fallback & enable_derivatives=False
# ---------------------------------------------------------------------------


def test_pre_nov7_missing_derivatives_graceful_fallback(causal_feed: CausalMarketFeed) -> None:
    """Before 2026-11-07, L/S & OI return None gracefully while price & funding remain intact."""
    for iso in ("2026-07-05T00:00:00Z", "2026-10-10T12:00:00Z", "2026-11-06T20:00:00Z"):
        ts = parse_utc_ms(iso)
        snap = causal_feed.snapshot_at(ts)

        # Price & technicals intact
        assert snap.latest_bar("4h") is not None
        assert snap.technicals("4h") is not None
        assert snap.technicals("1h") is not None
        assert snap.technicals("30m") is not None

        # Funding intact
        assert snap.funding_latest() is not None
        assert snap.funding_stats() is not None

        # Derivatives unavailable / None without raising
        assert snap.derivatives_available("1h") is False
        assert snap.derivatives_available("4h") is False
        assert snap.open_interest_latest("1h") is None
        assert snap.open_interest_history("1h") == []
        assert snap.oi_quote_stats("1h") is None
        assert snap.oi_quote_change_pct("1h") is None
        assert snap.taker_buy_sell_stats("1h") is None
        assert snap.top_position_ratio_stats("1h") is None
        assert snap.top_account_ratio_stats("1h") is None
        assert snap.global_account_ratio_stats("1h") is None


def test_derivatives_warmup_min_samples_at_nov7_boundary(causal_feed: CausalMarketFeed) -> None:
    """At initial Nov 7 samples (< 12), latest/mean exist while zscore/pctile stay None (no lookahead)."""
    ts_early = parse_utc_ms("2026-11-07T03:00:00Z")  # ~4 1h samples
    snap = causal_feed.snapshot_at(ts_early)
    oi_stats = snap.oi_quote_stats("1h", min_samples=12)
    assert oi_stats is not None
    assert oi_stats["count"] < 12
    assert oi_stats["latest"] is not None
    assert oi_stats["mean"] is not None
    assert oi_stats["zscore"] is None
    assert oi_stats["pctile"] is None

    top_stats = snap.top_position_ratio_stats("1h", min_samples=12)
    assert top_stats is not None
    assert top_stats["zscore"] is None
    assert top_stats["pctile"] is None


def test_enable_derivatives_false_disables_ls_and_oi_keeps_price_and_funding(
    snapshot: SOXLSnapshot,
) -> None:
    """With enable_derivatives=False during W_LS, L/S+OI are disabled while price & funding stay active."""
    feed_no_deriv = CausalMarketFeed.from_snapshot(snapshot, enable_derivatives=False)
    ts = parse_utc_ms("2026-11-25T16:00:00Z")
    snap = feed_no_deriv.snapshot_at(ts)

    assert snap.latest_bar("4h") is not None
    assert snap.technicals("1h") is not None
    assert snap.funding_latest() is not None
    assert snap.funding_stats() is not None

    assert snap.derivatives_available("30m") is False
    assert snap.derivatives_available("1h") is False
    assert snap.derivatives_available("4h") is False
    assert snap.oi_quote_stats("1h") is None
    assert snap.taker_buy_sell_stats("1h") is None
    assert snap.top_position_ratio_stats("1h") is None
    assert snap.top_account_ratio_stats("1h") is None
    assert snap.global_account_ratio_stats("1h") is None

    # enable_funding=False also disables funding cleanly
    feed_no_funding = CausalMarketFeed.from_snapshot(
        snapshot, enable_derivatives=False, enable_funding=False
    )
    snap_nf = feed_no_funding.snapshot_at(ts)
    assert snap_nf.funding_latest() is None
    assert snap_nf.funding_stats() is None
    assert snap_nf.technicals("4h") is not None


# ---------------------------------------------------------------------------
# 6. Performance Bound (W4 30m Traversal)
# ---------------------------------------------------------------------------


def test_w4_30m_causal_feed_traversal_performance_bound(snapshot: SOXLSnapshot) -> None:
    """Constructing CausalMarketFeed and traversing all W4 30m bars stays well under 5.0s."""
    _, eval_30m = W4.filter_bars(snapshot.bars_by_tf["30m"], "30m")
    assert len(eval_30m) == 7400

    t0 = time.perf_counter()
    feed = CausalMarketFeed.from_snapshot(snapshot)
    for bar in eval_30m:
        snap = feed.snapshot_for_bar(bar, "30m")
        t30 = snap.technicals("30m")
        t1h = snap.technicals("1h")
        t4h = snap.technicals("4h")
        _ = snap.funding_stats()
        _ = snap.oi_quote_stats("1h")
        _ = snap.taker_buy_sell_stats("1h")
        _ = snap.top_position_ratio_stats("1h")
        assert t30 is not None and t1h is not None and t4h is not None
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, f"W4 30m CausalMarketFeed traversal took {elapsed:.3f}s (>= 5.0s)"


# ---------------------------------------------------------------------------
# 7. Dynamic 1x-3x Sizing, Stop Geometry & Crowding Brake (soxl_common.py)
# ---------------------------------------------------------------------------


def test_validate_stop_geometry_rejects_invalid_and_accepts_valid() -> None:
    # Non-positive prices rejected
    ok, dist, err = validate_stop_geometry(Side.BUY, Decimal("0"), Decimal("90"))
    assert not ok and dist is None and err == "non_positive_price"
    ok, dist, err = validate_stop_geometry(Side.SELL, Decimal("100"), Decimal("0"))
    assert not ok and dist is None and err == "non_positive_price"

    # BUY: hard_sl must be strictly below ref_entry
    ok, _, err = validate_stop_geometry(Side.BUY, Decimal("100"), Decimal("100"))
    assert not ok and err == "invalid_long_stop_geometry"
    ok, _, err = validate_stop_geometry(Side.BUY, Decimal("100"), Decimal("105"))
    assert not ok and err == "invalid_long_stop_geometry"
    ok, dist, err = validate_stop_geometry(Side.BUY, Decimal("100"), Decimal("92"))
    assert ok and dist == Decimal("0.08") and err == ""

    # SELL: hard_sl must be strictly above ref_entry
    ok, _, err = validate_stop_geometry(Side.SELL, Decimal("100"), Decimal("100"))
    assert not ok and err == "invalid_short_stop_geometry"
    ok, _, err = validate_stop_geometry(Side.SELL, Decimal("100"), Decimal("95"))
    assert not ok and err == "invalid_short_stop_geometry"
    ok, dist, err = validate_stop_geometry(Side.SELL, Decimal("100"), Decimal("109"))
    assert ok and dist == Decimal("0.09") and err == ""


def test_compute_dynamic_sizing_bounds_step_down_and_crowding_brake() -> None:
    prec = MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
        min_amount=Decimal("0.01"),
    )
    eq = Decimal("10000")
    ref = Decimal("40.00")

    # 1. Stop > 14% must be skipped (never silently under-sized < 1.0x)
    too_wide = compute_dynamic_sizing(
        side=Side.BUY,
        ref_entry=ref,
        hard_sl=Decimal("34.00"),  # 15% > 14%
        equity=eq,
        precision=prec,
        conviction_score=3.0,
    )
    assert too_wide.accepted is False
    assert too_wide.reject_reason == "stop_too_wide"
    assert too_wide.qty == ZERO

    # 2. Tier 1 baseline (1.0x) with floor buffer keeping actual >= 1.00x after quantization
    t1 = compute_dynamic_sizing(
        side=Side.BUY,
        ref_entry=Decimal("43.21"),
        hard_sl=Decimal("38.00"),  # ~12.06% -> Tier 1 only
        equity=eq,
        precision=prec,
        conviction_score=1.1,
    )
    assert t1.accepted is True
    assert Decimal("1.00") <= t1.actual_entry_leverage <= Decimal("3.00")
    assert t1.target_leverage == Decimal("1.00")

    # 3. Tier 3 conviction stepped down when stop_dist > 8.5% and <= 10.0%
    step_t2 = compute_dynamic_sizing(
        side=Side.BUY,
        ref_entry=ref,
        hard_sl=Decimal("36.30"),  # 9.25% -> > 8.5%, <= 10%
        equity=eq,
        precision=prec,
        conviction_score=2.9,
    )
    assert step_t2.accepted is True
    assert step_t2.target_leverage <= Decimal("2.00")
    assert Decimal("1.00") <= step_t2.actual_entry_leverage <= Decimal("2.00")

    # 4. Tier 3 conviction stepped down to 1.0x when stop_dist > 10% and <= 14%
    step_t1 = compute_dynamic_sizing(
        side=Side.SELL,
        ref_entry=ref,
        hard_sl=Decimal("44.80"),  # 12%
        equity=eq,
        precision=prec,
        conviction_score=3.0,
    )
    assert step_t1.accepted is True
    assert step_t1.target_leverage == Decimal("1.00")
    assert Decimal("1.00") <= step_t1.actual_entry_leverage <= Decimal("1.05")

    # 5. Full Tier 3 high conviction within <= 8.5% stop
    t3 = compute_dynamic_sizing(
        side=Side.BUY,
        ref_entry=ref,
        hard_sl=Decimal("37.00"),  # 7.5% <= 8.5%
        equity=eq,
        precision=prec,
        conviction_score=2.9,
    )
    assert t3.accepted is True
    assert t3.target_leverage == RiskBudget().tier3_leverage
    assert Decimal("2.50") <= t3.actual_entry_leverage <= Decimal("3.00")

    # 6. Target leverage capped at 3.00x even if caller requests 5.0x
    capped = compute_dynamic_sizing(
        side=Side.BUY,
        ref_entry=ref,
        hard_sl=Decimal("38.00"),
        equity=eq,
        precision=prec,
        target_leverage=Decimal("5.00"),
    )
    assert capped.accepted is True
    assert capped.actual_entry_leverage <= Decimal("3.00")

    # 7. Crowding brake: global_account_ratio > 5.0 caps BUY at <= 1.75x, does NOT cap SELL
    brake_buy = compute_dynamic_sizing(
        side=Side.BUY,
        ref_entry=ref,
        hard_sl=Decimal("37.00"),
        equity=eq,
        precision=prec,
        conviction_score=3.0,
        global_account_ratio=5.8,
    )
    assert brake_buy.accepted is True
    assert brake_buy.brake_applied is True
    assert "crowding_brake_cap" in brake_buy.conviction_reasons
    assert brake_buy.target_leverage <= Decimal("1.75")
    assert brake_buy.actual_entry_leverage <= Decimal("1.75")

    no_brake_sell = compute_dynamic_sizing(
        side=Side.SELL,
        ref_entry=ref,
        hard_sl=Decimal("43.00"),
        equity=eq,
        precision=prec,
        conviction_score=3.0,
        global_account_ratio=5.8,
    )
    assert no_brake_sell.accepted is True
    assert no_brake_sell.brake_applied is False
    assert no_brake_sell.target_leverage == RiskBudget().tier3_leverage

    # Opposite crowding: global_account_ratio = 0.15 (short crowding 1/0.15 = 6.67 > 5.0) caps SELL
    brake_sell = compute_dynamic_sizing(
        side=Side.SELL,
        ref_entry=ref,
        hard_sl=Decimal("43.00"),
        equity=eq,
        precision=prec,
        conviction_score=3.0,
        global_account_ratio=0.15,
    )
    assert brake_sell.accepted is True
    assert brake_sell.brake_applied is True
    assert brake_sell.target_leverage <= Decimal("1.75")


# ---------------------------------------------------------------------------
# 8. Flat-Before-Reverse & pessimistic_sl_first Collision Ordering
# ---------------------------------------------------------------------------


def _make_synthetic_feed(bars: List[Bar], tf: str = "1h") -> CausalMarketFeed:
    return CausalMarketFeed(bars_by_tf={tf: bars})


class _CollisionTestStrategy(SOXLBaseStrategy):
    exec_timeframe = "1h"

    def __init__(self, feed: CausalMarketFeed, *, test_side: Side, **kwargs: Any) -> None:
        super().__init__(feed, **kwargs)
        self.test_side = test_side
        self._entered = False

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        if self._entered:
            return None
        self._entered = True
        if self.test_side is Side.BUY:
            hard_sl = Decimal("95.00")
            tp1 = Decimal("105.00")
            tp2 = Decimal("110.00")
        else:
            hard_sl = Decimal("105.00")
            tp1 = Decimal("95.00")
            tp2 = Decimal("90.00")
        sizing = compute_dynamic_sizing(
            side=self.test_side,
            ref_entry=bar.close,
            hard_sl=hard_sl,
            equity=ctx.equity(),
            precision=self._precision(ctx),
            target_leverage=Decimal("2.00"),
        )
        return _EntryPlan(
            side=self.test_side,
            hard_sl=hard_sl,
            tp1_price=tp1,
            tp2_price=tp2,
            tp1_frac=Decimal("0.5"),
            sizing=sizing,
            equity_before=ctx.equity(),
        )


@pytest.mark.parametrize("test_side", [Side.BUY, Side.SELL])
def test_pessimistic_sl_first_evaluates_sl_before_tp_on_colliding_bar(
    test_side: Side,
) -> None:
    """When a single bar touches both hard_sl and tp2, pessimistic_sl_first MUST trigger SL first."""
    t0 = parse_utc_ms("2026-11-15T00:00:00Z")
    tf_ms = TF_MS["1h"]
    bars = [
        Bar(
            symbol=SYMBOL,
            timeframe="1h",
            ts=t0,
            open=Decimal("100"),
            high=Decimal("101"),
            low=Decimal("99"),
            close=Decimal("100"),
            volume=Decimal("1000"),
            quote_volume=Decimal("100000"),
            closed=True,
        ),
        # Colliding bar: hits BOTH SL (95/105) AND TP2 (110/90)
        Bar(
            symbol=SYMBOL,
            timeframe="1h",
            ts=t0 + tf_ms,
            open=Decimal("100"),
            high=Decimal("115"),
            low=Decimal("85"),
            close=Decimal("108") if test_side is Side.BUY else Decimal("92"),
            volume=Decimal("2000"),
            quote_volume=Decimal("200000"),
            closed=True,
        ),
        Bar(
            symbol=SYMBOL,
            timeframe="1h",
            ts=t0 + 2 * tf_ms,
            open=Decimal("100"),
            high=Decimal("101"),
            low=Decimal("99"),
            close=Decimal("100"),
            volume=Decimal("1000"),
            quote_volume=Decimal("100000"),
            closed=True,
        ),
    ]
    feed = _make_synthetic_feed(bars, tf="1h")
    inst, cfg = build_soxl_instrument_and_config(
        fill_config=FillConfig(intra_bar_path=IntraBarPath.PESSIMISTIC)
    )
    strat = _CollisionTestStrategy(
        feed,
        test_side=test_side,
        eval_start_ts=t0,
        eval_end_decision_ts=t0 + 3 * tf_ms,
        pessimistic_sl_first=True,
    )
    res = BacktestEngine({SYMBOL: inst}, cfg).run(strat, {SYMBOL: bars})
    assert res.metrics.liquidation_count == 0
    assert len(strat.audit_log) == 1
    rec = strat.audit_log[0]
    assert rec.sl_hit is True
    assert rec.tp_hit is False
    assert rec.exit_reason == "hard_sl"


class _Reverse3xStrategy(SOXLBaseStrategy):
    exec_timeframe = "1h"

    def __init__(self, feed: CausalMarketFeed, **kwargs: Any) -> None:
        super().__init__(feed, **kwargs)
        self._step = 0

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        if self._step != 0:
            return None
        self._step = 1
        hard_sl = bar.close * Decimal("0.93")
        sizing = compute_dynamic_sizing(
            side=Side.BUY,
            ref_entry=bar.close,
            hard_sl=hard_sl,
            equity=ctx.equity(),
            precision=self._precision(ctx),
            target_leverage=Decimal("2.85"),
        )
        return _EntryPlan(
            side=Side.BUY,
            hard_sl=hard_sl,
            tp1_price=None,
            tp2_price=bar.close * Decimal("1.30"),
            tp1_frac=ZERO,
            sizing=sizing,
            equity_before=ctx.equity(),
        )

    def manage_position(
        self,
        ctx: BacktestContext,
        bar: Bar,
        snap: CausalSnapshot,
        side: Side,
        qty: Decimal,
    ) -> Optional[Tuple[str, str, Optional[_EntryPlan]]]:
        if side is Side.BUY and self._step == 1:
            self._step = 2
            short_sl = bar.close * Decimal("1.07")
            sizing = compute_dynamic_sizing(
                side=Side.SELL,
                ref_entry=bar.close,
                hard_sl=short_sl,
                equity=ctx.equity(),
                precision=self._precision(ctx),
                target_leverage=Decimal("2.85"),
            )
            rev_plan = _EntryPlan(
                side=Side.SELL,
                hard_sl=short_sl,
                tp1_price=None,
                tp2_price=bar.close * Decimal("0.70"),
                tp1_frac=ZERO,
                sizing=sizing,
                equity_before=ctx.equity(),
            )
            return ("reverse", "test_3x_flip", rev_plan)
        return None


@pytest.mark.parametrize(
    "timing",
    [MarketFillTiming.CURRENT_CLOSE, MarketFillTiming.NEXT_OPEN],
)
def test_flat_before_reverse_3x_long_to_short_no_margin_rejection(
    timing: MarketFillTiming,
) -> None:
    """Flat-before-reverse closes 3x Long cleanly before opening 3x Short (CURRENT_CLOSE & NEXT_OPEN)."""
    t0 = parse_utc_ms("2026-11-15T00:00:00Z")
    tf_ms = TF_MS["1h"]
    bars = [
        Bar(
            symbol=SYMBOL,
            timeframe="1h",
            ts=t0 + i * tf_ms,
            open=Decimal("100"),
            high=Decimal("101"),
            low=Decimal("99"),
            close=Decimal("100"),
            volume=Decimal("1000"),
            quote_volume=Decimal("100000"),
            closed=True,
        )
        for i in range(6)
    ]
    feed = _make_synthetic_feed(bars, tf="1h")
    inst, cfg = build_soxl_instrument_and_config(
        fill_config=FillConfig(market_fill_timing=timing),
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
    )
    strat = _Reverse3xStrategy(
        feed,
        eval_start_ts=t0,
        eval_end_decision_ts=t0 + 6 * tf_ms,
        pessimistic_sl_first=(timing is MarketFillTiming.NEXT_OPEN),
    )
    res = BacktestEngine({SYMBOL: inst}, cfg).run(strat, {SYMBOL: bars})
    assert res.metrics.liquidation_count == 0
    assert [r.side for r in strat.audit_log] == ["long", "short"]
    for rec in strat.audit_log:
        assert Decimal("2.50") <= rec.actual_entry_leverage <= Decimal("3.00")
        assert rec.exit_ts is not None
    # Net filled position qty == 0 (no dangling exposure)
    net_qty = sum((f.amount if f.side is Side.BUY else -f.amount) for f in res.fills)
    assert net_qty == ZERO


# ---------------------------------------------------------------------------
# 9. All Paradigms End-to-End Across W_LS & W4 (Cached Snapshot)
# ---------------------------------------------------------------------------


def _assert_strategy_invariants(
    res,
    strat,
    win: EvalWindow,
    *,
    is_dynamic_paradigm: bool = True,
) -> None:
    assert res.metrics.liquidation_count == 0
    assert len(res.equity_curve) > 0
    assert min(pt.equity for pt in res.equity_curve) > ZERO
    assert len(res.round_trips) >= 1

    # Zero dangling open positions at window end
    net_qty = sum((f.amount if f.side is Side.BUY else -f.amount) for f in res.fills)
    assert net_qty == ZERO, f"Dangling position remaining: net_qty={net_qty}"
    assert getattr(strat, "_active_audit", None) is None

    audit_log: List[TradeAuditRecord] = strat.audit_log
    assert len(audit_log) >= 1
    for rec in audit_log:
        assert rec.entry_ts >= win.eval_start_ts
        assert rec.exit_ts is not None and rec.exit_ts >= rec.entry_ts
        assert rec.entry_price > ZERO
        assert rec.hard_sl > ZERO
        if rec.side == "long":
            assert rec.hard_sl < rec.entry_price
        else:
            assert rec.hard_sl > rec.entry_price
        if is_dynamic_paradigm:
            assert Decimal("1.00") <= rec.actual_entry_leverage <= Decimal("3.00"), (
                f"Leverage out of [1.0, 3.0]: {rec.actual_entry_leverage}"
            )


def test_all_paradigms_w_ls_end_to_end_invariants(snapshot: SOXLSnapshot) -> None:
    """All 4 strategies run cleanly on W_LS with funding, valid SL/leverage, and two-way coverage."""
    from strategies.soxl_paradigms import STRATEGY_REGISTRY

    win = get_eval_windows(snapshot)["W_LS"]
    sides_seen = set()
    for name, spec in STRATEGY_REGISTRY.items():
        factory = spec["factory"]
        tf = spec["exec_timeframe"]
        extra = {"force_close_at_end": True} if name == "Baseline_Range_4h" else {}
        res, strat = run_window_backtest(
            snapshot,
            win,
            factory,
            exec_timeframe=tf,
            include_funding=True,
            enable_derivatives=True,
            strategy_kwargs=extra,
        )
        _assert_strategy_invariants(
            res, strat, win, is_dynamic_paradigm=(name != "Baseline_Range_4h")
        )
        for rec in strat.audit_log:
            sides_seen.add(rec.side)

    assert sides_seen == {"long", "short"}


def test_new_paradigms_w4_two_way_and_top_strategy_acceptance(
    snapshot: SOXLSnapshot,
) -> None:
    """All 3 new paradigms trade two-way on W4; Dual_Mode_Regime_Router clears acceptance bar on W4 & W_LS."""
    from strategies.soxl_paradigms import (
        Dual_Mode_Regime_Router,
        MTF_SR_Flow_Reversal,
        Regime_Breakout_OI_Trend,
    )

    windows = get_eval_windows(snapshot)
    w4 = windows["W4"]
    w_ls = windows["W_LS"]

    # Baseline on W4 and W_LS
    base_w4_res, base_w4_strat = run_window_backtest(
        snapshot,
        w4,
        RangeStrategy,
        exec_timeframe="4h",
        include_funding=True,
        strategy_kwargs={"force_close_at_end": True},
    )
    _assert_strategy_invariants(base_w4_res, base_w4_strat, w4, is_dynamic_paradigm=False)

    base_wls_res, base_wls_strat = run_window_backtest(
        snapshot,
        w_ls,
        RangeStrategy,
        exec_timeframe="4h",
        include_funding=True,
        strategy_kwargs={"force_close_at_end": True},
    )
    _assert_strategy_invariants(base_wls_res, base_wls_strat, w_ls, is_dynamic_paradigm=False)

    # All 3 new paradigms on W4 must trade two-way and satisfy all risk invariants
    w4_results = {}
    for cls, tf in (
        (MTF_SR_Flow_Reversal, "1h"),
        (Regime_Breakout_OI_Trend, "1h"),
        (Dual_Mode_Regime_Router, "30m"),
    ):
        res, strat = run_window_backtest(
            snapshot, w4, cls, exec_timeframe=tf, include_funding=True, enable_derivatives=True
        )
        _assert_strategy_invariants(res, strat, w4, is_dynamic_paradigm=True)
        sides = {rec.side for rec in strat.audit_log}
        assert sides == {"long", "short"}, f"{cls.__name__} did not trade two-way on W4: {sides}"
        w4_results[cls.__name__] = (res, strat)

    # Top strategy (Dual_Mode_Regime_Router) on W_LS
    top_wls_res, top_wls_strat = run_window_backtest(
        snapshot,
        w_ls,
        Dual_Mode_Regime_Router,
        exec_timeframe="30m",
        include_funding=True,
        enable_derivatives=True,
    )
    _assert_strategy_invariants(top_wls_res, top_wls_strat, w_ls, is_dynamic_paradigm=True)

    top_w4_res, top_w4_strat = w4_results["Dual_Mode_Regime_Router"]

    # Verify dynamic scaling actually exercises > 1.5x conviction on high-confluence setups
    assert any(rec.actual_entry_leverage > Decimal("1.50") for rec in top_w4_strat.audit_log)

    # Acceptance criteria (SPEC §1 & §6): positive net return, PF > 1.2, beats B&H & baseline on W4 and W_LS
    assert top_w4_res.metrics.total_return_pct > ZERO
    assert top_w4_res.metrics.profit_factor is not None
    assert top_w4_res.metrics.profit_factor > Decimal("1.2")
    assert top_w4_res.metrics.total_return_pct > base_w4_res.metrics.total_return_pct
    assert top_w4_res.metrics.total_return_pct > Decimal("-80.75")

    assert top_wls_res.metrics.total_return_pct > ZERO
    assert top_wls_res.metrics.profit_factor is not None
    assert top_wls_res.metrics.profit_factor > Decimal("1.2")
    assert top_wls_res.metrics.total_return_pct > base_wls_res.metrics.total_return_pct
    assert top_wls_res.metrics.total_return_pct > Decimal("-12.58")


def test_next_open_pessimistic_stress_runs_cleanly_without_order_rejection(
    snapshot: SOXLSnapshot,
) -> None:
    """Dual_Mode_Regime_Router & Regime_Breakout_OI_Trend survive NEXT_OPEN + PESSIMISTIC + slippage."""
    from strategies.soxl_paradigms import (
        Dual_Mode_Regime_Router,
        Regime_Breakout_OI_Trend,
    )

    w_ls = get_eval_windows(snapshot)["W_LS"]
    stress_fill = FillConfig(
        market_fill_timing=MarketFillTiming.NEXT_OPEN,
        intra_bar_path=IntraBarPath.PESSIMISTIC,
        spread_bp=Decimal("2"),
        taker_slippage_bp=Decimal("3"),
    )
    for cls, tf in (
        (Regime_Breakout_OI_Trend, "1h"),
        (Dual_Mode_Regime_Router, "30m"),
    ):
        res, strat = run_window_backtest(
            snapshot,
            w_ls,
            cls,
            exec_timeframe=tf,
            fill_config=stress_fill,
            include_funding=True,
            enable_derivatives=True,
            pessimistic_sl_first=True,
        )
        _assert_strategy_invariants(res, strat, w_ls, is_dynamic_paradigm=True)


def test_w_ls_ablation_without_derivatives_runs_gracefully(snapshot: SOXLSnapshot) -> None:
    """Running Dual_Mode_Regime_Router on W_LS with enable_derivatives=False completes cleanly."""
    from strategies.soxl_paradigms import Dual_Mode_Regime_Router

    w_ls = get_eval_windows(snapshot)["W_LS"]
    res, strat = run_window_backtest(
        snapshot,
        w_ls,
        Dual_Mode_Regime_Router,
        exec_timeframe="30m",
        include_funding=True,
        enable_derivatives=False,
    )
    _assert_strategy_invariants(res, strat, w_ls, is_dynamic_paradigm=True)


def test_end_to_end_strategy_causality_invariance_on_future_mutation(
    snapshot: SOXLSnapshot,
) -> None:
    """Mutating future bars/OI/L-S/taker/funding after cutoff_ts leaves strategy equity & trades identical."""
    from strategies.soxl_paradigms import Dual_Mode_Regime_Router

    w_ls = get_eval_windows(snapshot)["W_LS"]
    cutoff_ts = parse_utc_ms("2026-11-24T12:00:00Z")
    tf_exec = "30m"
    tf_ms_exec = TF_MS[tf_exec]

    win_bars, _ = w_ls.filter_bars(snapshot.bars_by_tf[tf_exec], tf_exec)
    inst, cfg = build_soxl_instrument_and_config(snapshot)

    # 1. Clean baseline run
    clean_feed = CausalMarketFeed.from_snapshot(snapshot)
    clean_strat = Dual_Mode_Regime_Router(
        clean_feed,
        eval_start_ts=w_ls.eval_start_ts,
        eval_end_decision_ts=w_ls.eval_end_decision_ts,
    )
    clean_res = BacktestEngine(
        {SYMBOL: inst}, cfg, funding_events={SYMBOL: snapshot.funding_events}
    ).run(clean_strat, {SYMBOL: win_bars})

    # 2. Mutated future run (everything with available_ts > cutoff_ts mutated)
    mutated_bars_by_tf: Dict[str, List[Bar]] = {}
    for tf in TIMEFRAMES:
        tf_ms = TF_MS[tf]
        mutated_bars_by_tf[tf] = [
            _mutate_future_bar(b) if (b.ts + tf_ms > cutoff_ts) else b
            for b in snapshot.bars_by_tf[tf]
        ]

    mutated_funding = copy.deepcopy(snapshot.funding_raw)
    for r in mutated_funding:
        if int(r["ts"]) > cutoff_ts:
            r["funding_rate"] = 0.777

    mutated_oi = copy.deepcopy(snapshot.open_interest)
    for tf in TIMEFRAMES:
        for r in mutated_oi[tf]:
            if int(r["ts"]) > cutoff_ts:
                r["oi_base"] = 1e9
                r["oi_quote"] = 1e11

    mutated_ls = copy.deepcopy(snapshot.long_short)
    for tf in TIMEFRAMES:
        tf_ms = TF_MS[tf]
        for s_name in ("global_account_ratio", "top_account_ratio", "top_position_ratio"):
            for r in mutated_ls[tf][s_name]:
                if int(r["ts"]) > cutoff_ts:
                    r["long_short_ratio"] = 50.0
        for r in mutated_ls[tf]["taker_buy_sell"]:
            if int(r["ts"]) + tf_ms > cutoff_ts:
                r["buy_sell_ratio"] = 50.0

    mut_win_bars, _ = w_ls.filter_bars(mutated_bars_by_tf[tf_exec], tf_exec)
    mut_feed = CausalMarketFeed(
        bars_by_tf=mutated_bars_by_tf,
        funding_rows=mutated_funding,
        open_interest_by_tf=mutated_oi,
        long_short_by_tf=mutated_ls,
    )
    mut_strat = Dual_Mode_Regime_Router(
        mut_feed,
        eval_start_ts=w_ls.eval_start_ts,
        eval_end_decision_ts=w_ls.eval_end_decision_ts,
    )
    mut_res = BacktestEngine(
        {SYMBOL: inst}, cfg, funding_events={SYMBOL: build_funding_events(mutated_funding)}
    ).run(mut_strat, {SYMBOL: mut_win_bars})

    # Every equity point for bars closed on or before cutoff_ts must match bit-for-bit
    clean_prefix_eq = [
        (p.ts, p.equity, p.cash, p.realized_pnl, p.unrealized_pnl, p.fees_paid)
        for p in clean_res.equity_curve
        if p.ts + tf_ms_exec <= cutoff_ts
    ]
    mut_prefix_eq = [
        (p.ts, p.equity, p.cash, p.realized_pnl, p.unrealized_pnl, p.fees_paid)
        for p in mut_res.equity_curve
        if p.ts + tf_ms_exec <= cutoff_ts
    ]
    assert len(clean_prefix_eq) > 100
    assert mut_prefix_eq == clean_prefix_eq

    # Every trade closed on or before cutoff_ts must match bit-for-bit
    clean_prefix_trades = [
        r.to_dict()
        for r in clean_strat.audit_log
        if r.exit_ts is not None and r.exit_ts + tf_ms_exec <= cutoff_ts
    ]
    mut_prefix_trades = [
        r.to_dict()
        for r in mut_strat.audit_log
        if r.exit_ts is not None and r.exit_ts + tf_ms_exec <= cutoff_ts
    ]
    assert len(clean_prefix_trades) >= 1
    assert mut_prefix_trades == clean_prefix_trades


@pytest.mark.parametrize(
    "timing",
    [MarketFillTiming.CURRENT_CLOSE, MarketFillTiming.NEXT_OPEN],
)
def test_reverse_preserves_crowding_brake_cap(timing: MarketFillTiming) -> None:
    """Reversing under retail crowding (global_account_ratio > 5.0) MUST preserve the <= 1.75x brake."""
    t0 = parse_utc_ms("2026-11-15T00:00:00Z")
    tf_ms = TF_MS["1h"]
    bars = [
        Bar(
            symbol=SYMBOL,
            timeframe="1h",
            ts=t0 + i * tf_ms,
            open=Decimal("100"),
            high=Decimal("101"),
            low=Decimal("99"),
            close=Decimal("100"),
            volume=Decimal("1000"),
            quote_volume=Decimal("100000"),
            closed=True,
        )
        for i in range(6)
    ]
    ls_rows = [
        {
            "ts": t0 + i * tf_ms,
            "long_short_ratio": 6.5,
            "long_account": 0.867,
            "short_account": 0.133,
        }
        for i in range(6)
    ]
    feed = CausalMarketFeed(
        bars_by_tf={"1h": bars},
        long_short_by_tf={"1h": {"global_account_ratio": ls_rows}},
    )

    class _ReverseCrowdingStrategy(SOXLBaseStrategy):
        exec_timeframe = "1h"

        def __init__(self, f: CausalMarketFeed, **kwargs: Any) -> None:
            super().__init__(f, **kwargs)
            self._step = 0

        def generate_entry(
            self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
        ) -> Optional[_EntryPlan]:
            if self._step != 0:
                return None
            self._step = 1
            sl = bar.close * Decimal("1.05")
            sz = compute_dynamic_sizing(
                side=Side.SELL,
                ref_entry=bar.close,
                hard_sl=sl,
                equity=ctx.equity(),
                precision=self._precision(ctx),
                conviction_score=3.0,
                global_account_ratio=6.5,
            )
            return _EntryPlan(
                side=Side.SELL,
                hard_sl=sl,
                tp1_price=None,
                tp2_price=bar.close * Decimal("0.80"),
                tp1_frac=ZERO,
                sizing=sz,
                equity_before=ctx.equity(),
            )

        def manage_position(
            self,
            ctx: BacktestContext,
            bar: Bar,
            snap: CausalSnapshot,
            side: Side,
            qty: Decimal,
        ) -> Optional[Tuple[str, str, Optional[_EntryPlan]]]:
            if side is Side.SELL and self._step == 1:
                self._step = 2
                sl = bar.close * Decimal("0.95")
                sz = compute_dynamic_sizing(
                    side=Side.BUY,
                    ref_entry=bar.close,
                    hard_sl=sl,
                    equity=ctx.equity(),
                    precision=self._precision(ctx),
                    conviction_score=3.0,
                    global_account_ratio=6.5,
                )
                assert sz.brake_applied is True
                assert sz.target_leverage <= Decimal("1.75")
                rev_plan = _EntryPlan(
                    side=Side.BUY,
                    hard_sl=sl,
                    tp1_price=None,
                    tp2_price=bar.close * Decimal("1.20"),
                    tp1_frac=ZERO,
                    sizing=sz,
                    equity_before=ctx.equity(),
                )
                return ("reverse", "flip_to_crowded_long", rev_plan)
            return None

    inst, cfg = build_soxl_instrument_and_config(
        fill_config=FillConfig(market_fill_timing=timing),
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
    )
    strat = _ReverseCrowdingStrategy(
        feed,
        eval_start_ts=t0,
        eval_end_decision_ts=t0 + 6 * tf_ms,
        pessimistic_sl_first=(timing is MarketFillTiming.NEXT_OPEN),
    )
    res = BacktestEngine({SYMBOL: inst}, cfg).run(strat, {SYMBOL: bars})
    assert res.metrics.liquidation_count == 0
    long_trades = [r for r in strat.audit_log if r.side == "long"]
    assert len(long_trades) == 1
    lt = long_trades[0]
    assert lt.leverage_at_entry <= Decimal("1.75"), f"Brake bypassed: {lt.leverage_at_entry}"
    assert lt.actual_entry_leverage <= Decimal("1.75"), f"Brake bypassed: {lt.actual_entry_leverage}"
    assert lt.brake_applied is True


def test_soxl_sr_zone_clustering_broken_filter_and_rejection() -> None:
    from strategies.soxl_paradigms import (
        collect_sr_zones,
        confirm_sr_rejection,
        select_best_sr_zone,
    )

    t4 = {
        "levels": {
            "sr_zones": {"support": [{"price": 25.00}], "resistance": [{"price": 32.00}]},
            "prev_day": {"low": 25.10, "high": 31.80},
            "swing50": {"low": 24.95, "high": 32.10},
        },
        "volume": {"profile": {"poc_price": 28.50, "vah": 31.90, "val": 25.05}},
    }
    t1 = {
        "levels": {
            "sr_zones": {"support": [{"price": 27.00}], "resistance": [{"price": 30.00}]},
            "prev_day": {"low": 26.90, "high": 30.10},
            "swing50": {"low": 26.80, "high": 30.20},
        },
        "volume": {"profile": {"poc_price": 28.60, "vah": 30.05, "val": 27.05}},
    }

    sup_zones, res_zones, poc, vah, val = collect_sr_zones(t4, t1, cluster_tol=0.25)
    assert poc == pytest.approx(28.50)
    assert vah == pytest.approx(31.90)
    assert val == pytest.approx(25.05)

    # Clustered 4h support near 25.00 should have high HTF score (>= 6.0)
    htf_sup = [z for z in sup_zones if z.is_htf and abs(z.price - 25.02) < 0.2]
    assert len(htf_sup) == 1
    assert htf_sup[0].score >= 6.0

    # Broken support filter: 2 prior closes decisively below 27.00 skip 27.00 zone
    broken_bars = [
        Bar(
            symbol=SYMBOL,
            timeframe="30m",
            ts=1_780_000_000_000 + i * 1_800_000,
            open=Decimal("26.50"),
            high=Decimal("26.60"),
            low=Decimal("26.00"),
            close=Decimal("26.10"),
            volume=Decimal("100"),
        )
        for i in range(2)
    ]
    best_sup = select_best_sr_zone(
        sup_zones,
        27.10,
        direction="below",
        max_dist=3.0,
        min_score=1.0,
        recent_bars=broken_bars,
        atr=0.50,
        filter_broken=True,
    )
    assert best_sup is not None
    assert best_sup.price < 26.0  # 27.00 was filtered as broken; falls back to 25.02 cluster

    # Wick rejection confirmation at support 25.00
    prev_b = Bar(
        symbol=SYMBOL,
        timeframe="30m",
        ts=1_780_000_000_000,
        open=Decimal("25.40"),
        high=Decimal("25.50"),
        low=Decimal("24.90"),
        close=Decimal("25.10"),
        volume=Decimal("100"),
    )
    hammer = Bar(
        symbol=SYMBOL,
        timeframe="30m",
        ts=1_780_001_800_000,
        open=Decimal("25.15"),
        high=Decimal("25.60"),
        low=Decimal("24.80"),
        close=Decimal("25.55"),
        volume=Decimal("150"),
    )
    confirmed, strong_wick = confirm_sr_rejection(hammer, prev_b, 25.00, Side.BUY, atr=0.50)
    assert confirmed is True
    assert strong_wick is True


def test_dual_mode_router_macro_regime_and_guard_execution(snapshot: SOXLSnapshot) -> None:
    """Agent macro_regime & ExecutionGuard reduce crash/chop drawdown and preserve invariants."""
    from exbot.guards import ExecutionGuard
    from strategies.soxl_paradigms import Dual_Mode_Regime_Router

    wins = get_eval_windows(snapshot)

    # 1. W2 crash (-38.77%): risk_off_systemic blocks Longs and improves return & drawdown
    res_base_w2, _ = run_window_backtest(
        snapshot, wins["W2"], Dual_Mode_Regime_Router, exec_timeframe="30m", include_funding=True
    )
    res_sys_w2, st_sys_w2 = run_window_backtest(
        snapshot,
        wins["W2"],
        Dual_Mode_Regime_Router,
        exec_timeframe="30m",
        include_funding=True,
        strategy_kwargs={"macro_regime": "risk_off_systemic"},
    )
    assert all(r.side == "short" for r in st_sys_w2.audit_log)
    assert all(r.leverage_at_entry <= Decimal("1.75") for r in st_sys_w2.audit_log)
    assert res_sys_w2.metrics.total_return_pct > ZERO
    assert res_sys_w2.metrics.max_drawdown_pct < res_base_w2.metrics.max_drawdown_pct

    # 2. W1 range: ExecutionGuard turns W1 positive and cuts drawdown
    res_w1_guard, st_w1_guard = run_window_backtest(
        snapshot,
        wins["W1"],
        Dual_Mode_Regime_Router,
        exec_timeframe="30m",
        include_funding=True,
        strategy_kwargs={"execution_guard": ExecutionGuard()},
    )
    _assert_strategy_invariants(res_w1_guard, st_w1_guard, wins["W1"], is_dynamic_paradigm=True)
    assert res_w1_guard.metrics.total_return_pct > ZERO

    # 3. W4 chop_defensive cap + ExecutionGuard improves return & cuts drawdown vs unguarded baseline
    res_w4_base, _ = run_window_backtest(
        snapshot, wins["W4"], Dual_Mode_Regime_Router, exec_timeframe="30m", include_funding=True
    )
    res_w4_guard, st_w4_guard = run_window_backtest(
        snapshot,
        wins["W4"],
        Dual_Mode_Regime_Router,
        exec_timeframe="30m",
        include_funding=True,
        strategy_kwargs={"execution_guard": ExecutionGuard()},
    )
    _assert_strategy_invariants(res_w4_guard, st_w4_guard, wins["W4"], is_dynamic_paradigm=True)
    assert res_w4_guard.metrics.total_return_pct > ZERO
    assert res_w4_guard.metrics.max_drawdown_pct <= res_w4_base.metrics.max_drawdown_pct + Decimal("0.1")
    assert any("us_open_leverage_cap" in r.conviction_reasons for r in st_w4_guard.audit_log)


def test_dual_mode_router_session_block_chop_stand_aside_and_atr_floor() -> None:
    """Verify weekend & us_after (16:00-20:00 ET) block, chop_defensive stand-aside,
    and max(atr_30, 0.35 * atr_4h) floor."""
    from exbot.guards import et_to_utc_ms
    from strategies.soxl_paradigms import Dual_Mode_Regime_Router, _is_blocked_session

    # 1. Session blocks: weekend UTC & weekday us_after (16:00-20:00 ET),
    # allow Monday Asian/overnight open (Sunday >= 20:00 ET = Monday >= 09:00 BJ winter)
    sat_ms = et_to_utc_ms(2026, 12, 5, 12, 0)
    mon_pre_asia_ms = et_to_utc_ms(2026, 12, 6, 19, 30)  # Monday 08:30 BJ (winter)
    mon_asia_ms = et_to_utc_ms(2026, 12, 6, 20, 0)       # Monday 09:00 BJ (winter)
    us_after_ms = et_to_utc_ms(2026, 12, 7, 17, 30)
    regular_ms = et_to_utc_ms(2026, 12, 7, 10, 30)
    assert _is_blocked_session(sat_ms) is True
    assert _is_blocked_session(mon_pre_asia_ms) is True
    assert _is_blocked_session(mon_asia_ms) is False
    assert _is_blocked_session(us_after_ms) is True
    assert _is_blocked_session(regular_ms) is False

    # 2. chop_defensive stands aside (returns None) instead of falling through to trend mode
    class _FakeSnap:
        def __init__(self, *, bw_pct4: float, adx4: float, atr_30: float, atr_4h: float) -> None:
            self._bw_pct4 = bw_pct4
            self._adx4 = adx4
            self._atr_30 = atr_30
            self._atr_4h = atr_4h

        def bars(self, tf: str, limit: int = 10) -> List[Bar]:
            if tf == "30m":
                return [
                    Bar(ts=regular_ms - 1_800_000, open=Decimal("30"), high=Decimal("30.5"), low=Decimal("29.5"), close=Decimal("30.2"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="30m", closed=True),
                    Bar(ts=regular_ms, open=Decimal("30.0"), high=Decimal("30.6"), low=Decimal("29.8"), close=Decimal("30.5"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="30m", closed=True),
                ]
            return [
                Bar(ts=regular_ms - 14_400_000, open=Decimal("30"), high=Decimal("31"), low=Decimal("29"), close=Decimal("30"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="4h", closed=True),
            ]

        def technicals(self, tf: str, groups: Optional[List[str]] = None) -> Dict[str, Any]:
            if tf == "30m":
                return {"volatility": {"atr14": self._atr_30}, "momentum": {"rsi14": 55.0}}
            if tf == "1h":
                return {
                    "trend": {"ema20": 30.2, "ema50": 29.8},
                    "momentum": {"rsi14": 55.0, "macd": {"hist": 0.2}},
                    "volume": {"vwap50": 30.0},
                    "levels": {},
                }
            return {
                "last_ts": regular_ms,
                "trend": {"ema20": 31.5, "ema50": 29.0, "adx14": {"adx": self._adx4, "di_plus": 25.0, "di_minus": 15.0}},
                "volatility": {"atr14": self._atr_4h, "bandwidth_pctile": self._bw_pct4},
                "momentum": {"rsi14": 52.0, "macd": {"hist": 0.3}},
                "levels": {},
                "volume": {},
            }

        def global_account_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def funding_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def oi_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def top_account_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def top_position_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def oi_quote_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def taker_buy_sell_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _FakeCtx:
        def equity(self) -> Decimal:
            return Decimal("1000")

        class _Inst:
            precision = MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )

        instrument = _Inst()
        broker = type("_B", (), {"_inst": staticmethod(lambda _s: _FakeCtx.instrument)})()

    strat = Dual_Mode_Regime_Router.__new__(Dual_Mode_Regime_Router)
    strat.symbol = "SOXL/USDT:USDT"
    strat.cooldown_bars = 6
    strat.atr_sl_mult = Decimal("2.85")
    strat.enable_range_fade = False
    strat.macro_regime = None
    strat.risk_budget = RiskBudget()
    strat._peak_price = None
    strat._trough_price = None
    strat._prev_rsi_30m = 44.0
    strat._regime_state = "range"
    strat._cached_htf_key = None
    strat._cached_sr_tuple = None
    strat._last_exit_bar_ts = None
    strat._inst_precision = None

    bar_reg = Bar(ts=regular_ms, open=Decimal("30.0"), high=Decimal("30.6"), low=Decimal("29.8"), close=Decimal("30.5"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="30m", closed=True)
    # chop_defensive: bw_pct4=85 >= 80 and adx4=20 < 23 -> must return None
    res_chop = strat.generate_entry(_FakeCtx(), bar_reg, _FakeSnap(bw_pct4=85.0, adx4=20.0, atr_30=0.4, atr_4h=2.0))
    assert res_chop is None
    assert strat._regime_state == "chop_defensive"

    # 3. Trend mode with narrow atr_30=0.2 vs atr_4h=2.0 -> floor 0.35 * 2.0 = 0.70 used for hard_sl
    strat_trend = Dual_Mode_Regime_Router.__new__(Dual_Mode_Regime_Router)
    strat_trend.__dict__.update(strat.__dict__)
    plan = strat_trend.generate_entry(_FakeCtx(), bar_reg, _FakeSnap(bw_pct4=50.0, adx4=28.0, atr_30=0.2, atr_4h=2.0))
    assert plan is not None
    # sl = 30.5 - 2.85 * 0.70 = 28.505 -> quantized 28.51 (NOT 30.5 - 2.85 * 0.2 = 29.93)
    assert plan.hard_sl <= Decimal("28.55")


def test_regime_breakout_clean_o1_stop_width_gate_and_short_rsi_floor() -> None:
    """Verify CleanO1 guards on Regime_Breakout_OI_Trend:
    1. Volatility-Spike Stop-Width Gate: reject when 2.1 * atr_1h / close > 0.085 (Long & Short).
    2. Short oversold floor raised from rsi4 > 31.0 to rsi4 > 35.0.
    """
    from exbot.guards import et_to_utc_ms
    from strategies.soxl_paradigms import Regime_Breakout_OI_Trend

    regular_ms = et_to_utc_ms(2026, 12, 7, 10, 30)

    class _BreakoutFakeSnap:
        def __init__(self, *, direction: str, atr_1h: float, rsi4: float) -> None:
            self._direction = direction
            self._atr_1h = atr_1h
            self._rsi4 = rsi4

        def bars(self, tf: str, limit: int = 25) -> List[Bar]:
            # 20 prior bars in [29.0, 29.8], then current breakout/breakdown bar
            prior = [
                Bar(
                    ts=regular_ms - (21 - i) * 3_600_000,
                    open=Decimal("29.40"),
                    high=Decimal("29.80"),
                    low=Decimal("29.00"),
                    close=Decimal("29.50"),
                    volume=Decimal("100"),
                    symbol="SOXL/USDT:USDT",
                    timeframe="1h",
                    closed=True,
                )
                for i in range(20)
            ]
            if self._direction == "long":
                cur = Bar(
                    ts=regular_ms,
                    open=Decimal("29.60"),
                    high=Decimal("30.20"),
                    low=Decimal("29.50"),
                    close=Decimal("30.00"),
                    volume=Decimal("200"),
                    symbol="SOXL/USDT:USDT",
                    timeframe="1h",
                    closed=True,
                )
            else:
                cur = Bar(
                    ts=regular_ms,
                    open=Decimal("29.30"),
                    high=Decimal("29.40"),
                    low=Decimal("28.70"),
                    close=Decimal("28.80"),
                    volume=Decimal("200"),
                    symbol="SOXL/USDT:USDT",
                    timeframe="1h",
                    closed=True,
                )
            return prior + [cur]

        def technicals(self, tf: str, groups: Optional[List[str]] = None) -> Dict[str, Any]:
            if tf == "1h":
                if self._direction == "long":
                    return {
                        "volatility": {"atr14": self._atr_1h},
                        "volume": {"vol20": {"ratio": 1.40}},
                        "trend": {
                            "ema20": 29.6,
                            "ema50": 29.1,
                            "adx14": {"adx": 24.0, "di_plus": 28.0, "di_minus": 14.0},
                        },
                        "momentum": {"rsi14": 55.0},
                    }
                return {
                    "volatility": {"atr14": self._atr_1h},
                    "volume": {"vol20": {"ratio": 1.40}},
                    "trend": {
                        "ema20": 29.1,
                        "ema50": 29.6,
                        "adx14": {"adx": 24.0, "di_plus": 14.0, "di_minus": 28.0},
                    },
                    "momentum": {"rsi14": 42.0},
                }
            if self._direction == "long":
                return {
                    "trend": {"ema20": 29.8, "ema50": 29.0, "adx14": {"adx": 25.0, "di_plus": 26.0, "di_minus": 15.0}},
                    "momentum": {"rsi14": self._rsi4, "macd": {"hist": 0.2}},
                }
            return {
                "trend": {"ema20": 29.0, "ema50": 29.8, "adx14": {"adx": 25.0, "di_plus": 15.0, "di_minus": 26.0}},
                "momentum": {"rsi14": self._rsi4, "macd": {"hist": -0.2}},
            }

        def taker_buy_sell_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def global_account_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def funding_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def top_position_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def oi_quote_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _FakeCtx:
        def equity(self) -> Decimal:
            return Decimal("20")

        class _Inst:
            precision = MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )

        instrument = _Inst()
        broker = type("_B", (), {"_inst": staticmethod(lambda _s: _FakeCtx.instrument)})()

    strat = Regime_Breakout_OI_Trend.__new__(Regime_Breakout_OI_Trend)
    strat.symbol = "SOXL/USDT:USDT"
    strat.channel_bars = 20
    strat.cooldown_bars = 4
    strat.risk_budget = RiskBudget()
    strat._peak_price = None
    strat._trough_price = None
    strat._last_exit_bar_ts = None
    strat._inst_precision = None

    # 1. Long stop-width gate: close=30.0 -> 2.1*1.23/30.0 = 0.0861 > 0.085 (reject); 2.1*1.20/30.0 = 0.084 (accept)
    snap_long_wide = _BreakoutFakeSnap(direction="long", atr_1h=1.23, rsi4=50.0)
    bar_long = snap_long_wide.bars("1h")[-1]
    assert strat.generate_entry(_FakeCtx(), bar_long, snap_long_wide) is None

    snap_long_ok = _BreakoutFakeSnap(direction="long", atr_1h=1.20, rsi4=50.0)
    plan_long = strat.generate_entry(_FakeCtx(), bar_long, snap_long_ok)
    assert plan_long is not None and plan_long.side is Side.BUY

    # 2. Short stop-width gate: close=28.8 -> 2.1*1.18/28.8 = 0.0860 > 0.085 (reject)
    snap_short_wide = _BreakoutFakeSnap(direction="short", atr_1h=1.18, rsi4=40.0)
    bar_short = snap_short_wide.bars("1h")[-1]
    assert strat.generate_entry(_FakeCtx(), bar_short, snap_short_wide) is None

    # 3. Short oversold floor: rsi4=33.0 and boundary rsi4=35.0 rejected; rsi4=36.0 accepted
    assert strat.generate_entry(_FakeCtx(), bar_short, _BreakoutFakeSnap(direction="short", atr_1h=0.80, rsi4=33.0)) is None
    assert strat.generate_entry(_FakeCtx(), bar_short, _BreakoutFakeSnap(direction="short", atr_1h=0.80, rsi4=35.0)) is None
    plan_short = strat.generate_entry(_FakeCtx(), bar_short, _BreakoutFakeSnap(direction="short", atr_1h=0.80, rsi4=36.0))
    assert plan_short is not None and plan_short.side is Side.SELL


def test_smooth_leverage_scaling_monotonic_and_bounded() -> None:
    from strategies.soxl_common import compute_dynamic_sizing

    prec = MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )
    budget = RiskBudget(smooth_leverage=True)
    levs = []
    for score in (1.0, 1.4, 1.8, 2.2, 2.8):
        d = compute_dynamic_sizing(
            side=Side.BUY,
            ref_entry=Decimal("30.00"),
            hard_sl=Decimal("28.00"),  # 6.67% <= 8.5%
            equity=Decimal("10000"),
            precision=prec,
            conviction_score=score,
            budget=budget,
        )
        assert d.accepted
        assert Decimal("1.00") <= d.actual_entry_leverage <= Decimal("3.00")
        levs.append(d.target_leverage)
    assert levs == sorted(levs)
    assert levs[0] == Decimal("1.00")
    assert levs[-1] == Decimal("3.00")
    assert Decimal("1.00") < levs[2] < Decimal("3.00")


def test_regime_breakout_smooth_leverage_and_new_factors() -> None:
    """Verify Regime_Breakout_OI_Trend defaults (smooth_leverage, sl=1.8, tp2=6.0)
    and new causal factors (atr_pctile_1h, 1h ema_stack, 4h adx_strong).
    """
    from exbot.guards import et_to_utc_ms
    from strategies.soxl_paradigms import Regime_Breakout_OI_Trend

    regular_ms = et_to_utc_ms(2026, 12, 7, 10, 30)

    class _FactorSnap:
        def __init__(self, *, atr_pctile: float, ema_stack: str, adx4: float) -> None:
            self._atr_pctile = atr_pctile
            self._ema_stack = ema_stack
            self._adx4 = adx4

        def bars(self, tf: str, limit: int = 25) -> List[Bar]:
            prior = [
                Bar(
                    ts=regular_ms - (21 - i) * 3_600_000,
                    open=Decimal("29.40"),
                    high=Decimal("29.80"),
                    low=Decimal("29.00"),
                    close=Decimal("29.50"),
                    volume=Decimal("100"),
                    symbol="SOXL/USDT:USDT",
                    timeframe="1h",
                    closed=True,
                )
                for i in range(20)
            ]
            cur = Bar(
                ts=regular_ms,
                open=Decimal("29.30"),
                high=Decimal("29.40"),
                low=Decimal("28.70"),
                close=Decimal("28.80"),
                volume=Decimal("200"),
                symbol="SOXL/USDT:USDT",
                timeframe="1h",
                closed=True,
            )
            return prior + [cur]

        def technicals(self, tf: str, groups: Optional[List[str]] = None) -> Dict[str, Any]:
            if tf == "1h":
                return {
                    "volatility": {"atr14": 0.60, "atr_pctile": self._atr_pctile},
                    "volume": {"vol20": {"ratio": 1.20}},
                    "trend": {
                        "ema20": 29.1,
                        "ema50": 29.6,
                        "ema_stack": self._ema_stack,
                        "adx14": {"adx": 24.0, "di_plus": 14.0, "di_minus": 28.0},
                    },
                    "momentum": {"rsi14": 42.0},
                }
            return {
                "trend": {
                    "ema20": 29.8,
                    "ema50": 29.0,
                    "adx14": {"adx": self._adx4, "di_plus": 15.0, "di_minus": 26.0},
                },
                "momentum": {"rsi14": 42.0, "macd": {"hist": -0.2}},
            }

        def taker_buy_sell_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def global_account_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def funding_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def top_position_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def oi_quote_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _FakeCtx:
        def equity(self) -> Decimal:
            return Decimal("1000")

        class _Inst:
            precision = MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )

        instrument = _Inst()
        broker = type("_B", (), {"_inst": staticmethod(lambda _s: _FakeCtx.instrument)})()

    from strategies.soxl_common import SMALL_CAP_AGGRESSIVE_BUDGET

    strat = Regime_Breakout_OI_Trend(None)  # type: ignore[arg-type]
    assert strat.risk_budget == SMALL_CAP_AGGRESSIVE_BUDGET
    assert strat.risk_budget.smooth_leverage is False
    assert strat.sl_atr_mult == Decimal("1.80")
    assert strat.tp2_atr_mult == Decimal("6.00")

    snap_strong = _FactorSnap(atr_pctile=30.0, ema_stack="bear_stack", adx4=28.0)
    bar = snap_strong.bars("1h")[-1]
    plan_strong = strat.generate_entry(_FakeCtx(), bar, snap_strong)  # type: ignore[arg-type]
    assert plan_strong is not None
    assert "low_atr_pctile" in plan_strong.sizing.conviction_reasons
    assert "1h_bear_stack" in plan_strong.sizing.conviction_reasons
    assert "4h_adx_strong" in plan_strong.sizing.conviction_reasons
    # sl = 28.80 + 1.80 * 0.60 = 29.88
    assert plan_strong.hard_sl == Decimal("29.88")

    snap_weak = _FactorSnap(atr_pctile=85.0, ema_stack="tangled", adx4=20.0)
    plan_weak = strat.generate_entry(_FakeCtx(), bar, snap_weak)  # type: ignore[arg-type]
    assert plan_weak is not None
    assert "high_atr_pctile_brake" in plan_weak.sizing.conviction_reasons
    assert plan_strong.sizing.conviction_score > plan_weak.sizing.conviction_score
    assert plan_strong.sizing.actual_entry_leverage > plan_weak.sizing.actual_entry_leverage


def test_dual_mode_router_enhanced_factors_and_opt_params() -> None:
    """Verify Dual_Mode_Regime_Router enhanced factors & optimized SL/cooldown params."""
    from exbot.guards import et_to_utc_ms
    from strategies.soxl_paradigms import Dual_Mode_Regime_Router

    regular_ms = et_to_utc_ms(2026, 12, 7, 10, 30)

    class _DMFakeSnap:
        def __init__(self, *, atr_pctile: float, adx4: float) -> None:
            self._atr_pctile = atr_pctile
            self._adx4 = adx4

        def bars(self, tf: str, limit: int = 34) -> List[Bar]:
            if tf == "30m":
                return [
                    Bar(ts=regular_ms - 1_800_000, open=Decimal("30.0"), high=Decimal("30.5"), low=Decimal("29.5"), close=Decimal("30.2"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="30m", closed=True),
                    Bar(ts=regular_ms, open=Decimal("30.0"), high=Decimal("30.6"), low=Decimal("29.4"), close=Decimal("30.5"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="30m", closed=True),
                ]
            return [
                Bar(ts=regular_ms - 14_400_000, open=Decimal("30"), high=Decimal("31"), low=Decimal("29"), close=Decimal("30"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="4h", closed=True),
            ]

        def technicals(self, tf: str, groups: Optional[List[str]] = None) -> Dict[str, Any]:
            if tf == "30m":
                return {"volatility": {"atr14": 0.40}, "momentum": {"rsi14": 55.0}}
            if tf == "1h":
                return {
                    "last_ts": regular_ms,
                    "trend": {"ema20": 30.2, "ema50": 29.8},
                    "momentum": {"rsi14": 55.0, "macd": {"hist": 0.2}},
                    "volatility": {"atr_pctile": self._atr_pctile},
                    "volume": {"vwap50": 30.0},
                    "levels": {},
                }
            return {
                "last_ts": regular_ms,
                "trend": {"ema20": 31.5, "ema50": 29.0, "adx14": {"adx": self._adx4, "di_plus": 25.0, "di_minus": 15.0}},
                "volatility": {"atr14": 1.20, "bandwidth_pctile": 50.0},
                "momentum": {"rsi14": 52.0, "macd": {"hist": 0.3}},
                "levels": {},
                "volume": {},
            }

        def global_account_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def funding_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def top_position_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def taker_buy_sell_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def oi_quote_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _FakeCtx:
        def equity(self) -> Decimal:
            return Decimal("1000")

        class _Inst:
            precision = MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )

        instrument = _Inst()
        broker = type("_B", (), {"_inst": staticmethod(lambda _s: _FakeCtx.instrument)})()

    strat = Dual_Mode_Regime_Router(
        None,  # type: ignore[arg-type]
        cooldown_bars=12,
        atr_sl_mult=Decimal("2.00"),
        enable_enhanced_factors=True,
    )
    strat._prev_rsi_30m = 44.0
    bar = _DMFakeSnap(atr_pctile=35.0, adx4=28.0).bars("30m")[-1]
    plan_hi = strat.generate_entry(_FakeCtx(), bar, _DMFakeSnap(atr_pctile=35.0, adx4=28.0))  # type: ignore[arg-type]
    plan_lo = strat.generate_entry(_FakeCtx(), bar, _DMFakeSnap(atr_pctile=85.0, adx4=24.0))  # type: ignore[arg-type]
    assert plan_hi is not None and plan_lo is not None
    assert "low_atr_pctile" in plan_hi.sizing.conviction_reasons
    assert "4h_adx_strong" in plan_hi.sizing.conviction_reasons
    assert "high_atr_pctile_brake" in plan_lo.sizing.conviction_reasons
    assert plan_hi.sizing.conviction_score > plan_lo.sizing.conviction_score
    # eff_atr_30 = max(0.40, 0.35 * 1.20) = 0.42 -> sl = 30.50 - 2.00 * 0.42 = 29.66
    assert plan_hi.hard_sl == Decimal("29.66")


def test_dual_mode_router_range_mode_enhanced_factors() -> None:
    """Verify enable_enhanced_factors also applies in Dual_Mode_Regime_Router Range Mode."""
    from exbot.guards import et_to_utc_ms
    from strategies.soxl_paradigms import Dual_Mode_Regime_Router

    regular_ms = et_to_utc_ms(2026, 12, 7, 10, 30)

    class _RangeFakeSnap:
        def __init__(self, *, atr_pctile: float) -> None:
            self._atr_pctile = atr_pctile

        def bars(self, tf: str, limit: int = 34) -> List[Bar]:
            if tf == "30m":
                return [
                    Bar(ts=regular_ms - 1_800_000, open=Decimal("30.3"), high=Decimal("30.4"), low=Decimal("29.8"), close=Decimal("30.0"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="30m", closed=True),
                    Bar(ts=regular_ms, open=Decimal("29.9"), high=Decimal("30.4"), low=Decimal("29.7"), close=Decimal("30.3"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="30m", closed=True),
                ]
            return [
                Bar(ts=regular_ms - 14_400_000, open=Decimal("30.0"), high=Decimal("30.8"), low=Decimal("29.9"), close=Decimal("30.2"), volume=Decimal("100"), symbol="SOXL/USDT:USDT", timeframe="4h", closed=True),
            ]

        def technicals(self, tf: str, groups: Optional[List[str]] = None) -> Dict[str, Any]:
            if tf == "30m":
                return {"volatility": {"atr14": 0.40}, "momentum": {"rsi14": 34.0}}
            if tf == "1h":
                return {
                    "last_ts": regular_ms,
                    "trend": {"ema20": 30.2, "ema50": 30.1},
                    "momentum": {"rsi14": 40.0, "macd": {"hist": 0.1}},
                    "volatility": {"atr_pctile": self._atr_pctile},
                    "volume": {"vwap50": 30.2},
                    "levels": {"vp": {"poc": 30.8, "vah": 31.5, "val": 30.0}},
                }
            return {
                "last_ts": regular_ms,
                "trend": {"ema20": 30.2, "ema50": 30.1, "adx14": {"adx": 18.0, "di_plus": 16.0, "di_minus": 15.0}},
                "volatility": {"atr14": 1.00, "bandwidth_pctile": 40.0},
                "momentum": {"rsi14": 38.0, "macd": {"hist": 0.1}},
                "levels": {
                    "sr_zones": {"support": [{"price": 30.0}], "resistance": [{"price": 31.5}]},
                    "vp": {"poc": 30.8, "vah": 31.5, "val": 30.0},
                },
                "volume": {},
            }

        def global_account_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def funding_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def top_position_ratio_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def taker_buy_sell_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

        def oi_quote_stats(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _FakeCtx:
        def equity(self) -> Decimal:
            return Decimal("1000")

        class _Inst:
            precision = MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )

        instrument = _Inst()
        broker = type("_B", (), {"_inst": staticmethod(lambda _s: _FakeCtx.instrument)})()

    strat = Dual_Mode_Regime_Router(
        None,  # type: ignore[arg-type]
        enable_range_fade=True,
        enable_enhanced_factors=True,
        atr_sl_mult=Decimal("2.00"),
    )
    bar = _RangeFakeSnap(atr_pctile=35.0).bars("30m")[-1]
    plan_hi = strat.generate_entry(_FakeCtx(), bar, _RangeFakeSnap(atr_pctile=35.0))  # type: ignore[arg-type]
    plan_lo = strat.generate_entry(_FakeCtx(), bar, _RangeFakeSnap(atr_pctile=85.0))  # type: ignore[arg-type]
    assert plan_hi is not None and plan_lo is not None
    assert "low_atr_pctile" in plan_hi.sizing.conviction_reasons
    assert "high_atr_pctile_brake" in plan_lo.sizing.conviction_reasons
    assert plan_hi.sizing.conviction_score > plan_lo.sizing.conviction_score


def test_audited_rbot_symmetric_long_and_dmrr_trend_bo30_tp1_frac(snapshot: SOXLSnapshot) -> None:
    """Verify audited RBOT symmetric long & DMRR trend_bo30 + tp1_frac=0.30 upgrades."""
    from exbacktest.models import FillConfig, IntraBarPath, MarketFillTiming
    from strategies.soxl_paradigms import Dual_Mode_Regime_Router, Regime_Breakout_OI_Trend

    assert Regime_Breakout_OI_Trend.sl_atr_mult == Decimal("1.80")
    assert Dual_Mode_Regime_Router.atr_sl_mult == Decimal("2.20")
    assert Dual_Mode_Regime_Router.tp1_frac_trend == Decimal("0.30")
    assert Dual_Mode_Regime_Router.enable_trend_bo is True
    assert Dual_Mode_Regime_Router.bo_channel_bars == 32

    wins = get_eval_windows(snapshot)
    live_fill = FillConfig(
        intra_bar_path=IntraBarPath.PESSIMISTIC,
        market_fill_timing=MarketFillTiming.CURRENT_CLOSE,
        spread_bp=Decimal("2"),
        taker_slippage_bp=Decimal("3"),
    )

    res_rbot, st_rbot = run_window_backtest(
        snapshot,
        wins["W4"],
        Regime_Breakout_OI_Trend,
        exec_timeframe="1h",
        include_funding=True,
        fill_config=live_fill,
        strategy_kwargs={"exchange_stop_loss": True},
    )
    _assert_strategy_invariants(res_rbot, st_rbot, wins["W4"], is_dynamic_paradigm=True)
    assert res_rbot.metrics.total_return_pct > Decimal("450")
    assert len(st_rbot.audit_log) >= 25

    res_dmrr, st_dmrr = run_window_backtest(
        snapshot,
        wins["W4"],
        Dual_Mode_Regime_Router,
        exec_timeframe="30m",
        include_funding=True,
        fill_config=live_fill,
        strategy_kwargs={"exchange_stop_loss": True},
    )
    _assert_strategy_invariants(res_dmrr, st_dmrr, wins["W4"], is_dynamic_paradigm=True)
    assert res_dmrr.metrics.total_return_pct > Decimal("500")
    assert len(st_dmrr.audit_log) >= 50
    bo_trades = [r for r in st_dmrr.audit_log if any("trend_bo30" in x for x in r.conviction_reasons)]
    assert len(bo_trades) >= 10
    pnls_sorted = sorted((r.net_pnl for r in st_dmrr.audit_log), reverse=True)
    assert sum(pnls_sorted[3:], ZERO) > ZERO


def test_track_c_snapback_v2_registration_backtest_and_scanner_meta(snapshot: SOXLSnapshot) -> None:
    """Verify TrackC_SnapbackRev_30m V2 registration, live-equivalent W4 invariants,
    and StrategyScanner trail_act/trail_dist pass-through."""
    from exbacktest.models import FillConfig, IntraBarPath, MarketFillTiming
    from exbot.guards import ExecutionGuard
    from exbot.strategy_scanner import StrategyScannerConfig, _STRATEGY_TIMEFRAMES
    from strategies.soxl_paradigms import STRATEGY_REGISTRY, TrackC_SnapbackRev_30m

    assert "TrackC_SnapbackRev_30m" in STRATEGY_REGISTRY
    assert _STRATEGY_TIMEFRAMES["TrackC_SnapbackRev_30m"] == ("30m", "1h", "4h")
    cfg = StrategyScannerConfig(strategy_name="TrackC_SnapbackRev_30m", symbol="SOXL/USDT:USDT")
    assert cfg.strategy_name == "TrackC_SnapbackRev_30m"

    wins = get_eval_windows(snapshot)
    live_fill = FillConfig(
        intra_bar_path=IntraBarPath.PESSIMISTIC,
        market_fill_timing=MarketFillTiming.CURRENT_CLOSE,
        spread_bp=Decimal("2"),
        taker_slippage_bp=Decimal("3"),
    )
    res, st = run_window_backtest(
        snapshot,
        wins["W4"],
        TrackC_SnapbackRev_30m,
        exec_timeframe="30m",
        include_funding=True,
        enable_derivatives=False,
        fill_config=live_fill,
        strategy_kwargs={"execution_guard": ExecutionGuard(), "exchange_stop_loss": True},
    )
    _assert_strategy_invariants(res, st, wins["W4"], is_dynamic_paradigm=True)
    assert res.metrics.liquidation_count == 0
    assert res.metrics.total_return_pct > Decimal("500")
    assert res.metrics.max_drawdown_pct < Decimal("35")
    assert len(st.audit_log) >= 90
