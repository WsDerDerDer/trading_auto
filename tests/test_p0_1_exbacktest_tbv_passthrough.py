# -*- coding: utf-8 -*-
"""P0-1: exbacktest TBV / TBQV 全链路无损透传与策略端到端验收测试。"""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from exbacktest.data import (
    align_bars_cross_exchange,
    bars_from_csv,
    bars_from_exdata,
    bars_from_json,
    bars_to_json,
)
from exbacktest.engine import BacktestContext, BacktestEngine, BacktestStrategy, _clean_bars_map
from exbacktest.models import BacktestConfig, Bar, InstrumentConfig
from exexec.models import MarginMode
from strategies.btc_perp_strategies import BTCFlowDPerpCarryStrategy
from strategies.eth_perp_strategies import TrackDEthOfiFundStrategy
from strategies.soxl_data import CausalMarketFeed

_FOUR_H_MS = 4 * 3_600_000
_EIGHT_H_MS = 8 * 3_600_000
_BASE_TS = 1_735_689_600_000  # 2025-01-01T00:00:00Z


def _make_futures_inst(symbol: str) -> InstrumentConfig:
    return InstrumentConfig(
        symbol=symbol,
        exchange="binance",
        market_type="futures",
        leverage=Decimal("3"),
        margin_mode=MarginMode.CROSS,
    )


def _make_exdata_rows(
    n: int,
    *,
    symbol: str,
    start_price: Decimal,
    step_price: Decimal,
    tbv_ratio: Optional[Decimal] = Decimal("0.65"),
    tbqv_ratio: Optional[Decimal] = None,
    quote_mult: Decimal = Decimal("1"),
    use_base_key: bool = True,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        c = start_price + step_price * Decimal(i)
        o = c - step_price * Decimal("0.5")
        h = c * Decimal("1.005")
        l = o * Decimal("0.995")
        vol = Decimal("100.123456789012345678")
        qv = (vol * c * quote_mult).quantize(Decimal("0.000000000000000001"))
        row: Dict[str, Any] = {
            "ts": _BASE_TS + i * _FOUR_H_MS,
            "open": str(o),
            "high": str(h),
            "low": str(l),
            "close": str(c),
            "base_volume": str(vol),
            "quote_volume": str(qv),
            "closed": True,
            "symbol": symbol,
            "timeframe": "4h",
        }
        if tbv_ratio is not None:
            tbv = (vol * tbv_ratio).quantize(Decimal("0.000000000000000001"))
            row["taker_buy_base_volume" if use_base_key else "taker_buy_volume"] = str(tbv)
            eff_tbqv_ratio = tbqv_ratio if tbqv_ratio is not None else tbv_ratio
            tbqv = (qv * eff_tbqv_ratio).quantize(Decimal("0.000000000000000001"))
            row["taker_buy_quote_volume"] = str(tbqv)
        rows.append(row)
    return rows


def _make_funding_rows(n: int, *, end_ts: int, rate: float = -0.00015) -> List[Dict[str, Any]]:
    start_ts = end_ts - (n - 1) * _EIGHT_H_MS
    return [
        {"ts": start_ts + i * _EIGHT_H_MS, "funding_rate": rate}
        for i in range(n)
    ]


class TestBarModelTBVAndTBQV:
    def test_backward_compatible_defaults_are_none(self) -> None:
        bar = Bar(
            ts=_BASE_TS,
            open=Decimal("100"),
            high=Decimal("105"),
            low=Decimal("99"),
            close=Decimal("102"),
            volume=Decimal("50"),
        )
        assert bar.quote_volume is None
        assert bar.taker_buy_volume is None
        assert bar.taker_buy_quote_volume is None

    def test_high_precision_decimal_preserved_without_float_loss(self) -> None:
        tbv_str = "12345.678901234567890123456789"
        tbqv_str = "987654321.1234567890123456789"
        bar = Bar(
            ts=_BASE_TS,
            open="100",  # type: ignore[arg-type]
            high="105",  # type: ignore[arg-type]
            low="99",  # type: ignore[arg-type]
            close="102",  # type: ignore[arg-type]
            volume="20000",  # type: ignore[arg-type]
            taker_buy_volume=tbv_str,  # type: ignore[arg-type]
            taker_buy_quote_volume=tbqv_str,  # type: ignore[arg-type]
        )
        assert isinstance(bar.taker_buy_volume, Decimal)
        assert isinstance(bar.taker_buy_quote_volume, Decimal)
        assert bar.taker_buy_volume == Decimal(tbv_str)
        assert bar.taker_buy_quote_volume == Decimal(tbqv_str)
        # Verify float would have lost precision on these literals
        assert Decimal(str(float(tbv_str))) != bar.taker_buy_volume
        assert Decimal(str(float(tbqv_str))) != bar.taker_buy_quote_volume

    def test_zero_and_negative_validation(self) -> None:
        bar_zero = Bar(
            ts=_BASE_TS,
            open=Decimal("100"),
            high=Decimal("100"),
            low=Decimal("100"),
            close=Decimal("100"),
            volume=Decimal("0"),
            taker_buy_volume=Decimal("0"),
            taker_buy_quote_volume=Decimal("0"),
        )
        assert bar_zero.taker_buy_volume == Decimal("0")
        assert bar_zero.taker_buy_quote_volume == Decimal("0")

        with pytest.raises(ValueError, match="taker_buy_volume"):
            Bar(
                ts=_BASE_TS,
                open=Decimal("100"),
                high=Decimal("100"),
                low=Decimal("100"),
                close=Decimal("100"),
                volume=Decimal("10"),
                taker_buy_volume=Decimal("-0.0001"),
            )

        with pytest.raises(ValueError, match="taker_buy_quote_volume"):
            Bar(
                ts=_BASE_TS,
                open=Decimal("100"),
                high=Decimal("100"),
                low=Decimal("100"),
                close=Decimal("100"),
                volume=Decimal("10"),
                taker_buy_quote_volume=Decimal("-1"),
            )


class TestBarsFromExdataAndSerialization:
    def test_bars_from_exdata_passthrough_and_fallback(self) -> None:
        tbv_prec = "42.123456789012345678"
        tbqv_prec = "4212345.67890123456789"
        rows = [
            # exdata native keys: taker_buy_base_volume + taker_buy_quote_volume
            {
                "ts": _BASE_TS,
                "open": "100",
                "high": "105",
                "low": "99",
                "close": "102",
                "base_volume": "100",
                "quote_volume": "10200",
                "taker_buy_base_volume": tbv_prec,
                "taker_buy_quote_volume": tbqv_prec,
                "closed": True,
            },
            # explicit taker_buy_volume takes precedence over taker_buy_base_volume (including 0)
            {
                "ts": _BASE_TS + _FOUR_H_MS,
                "open": "102",
                "high": "106",
                "low": "101",
                "close": "104",
                "volume": "80",
                "taker_buy_volume": "0",
                "taker_buy_base_volume": "55",
                "taker_buy_quote_volume": "0",
                "closed": True,
            },
            # missing TBV/TBQV stays backward-compatible None
            {
                "ts": _BASE_TS + 2 * _FOUR_H_MS,
                "open": "104",
                "high": "108",
                "low": "103",
                "close": "107",
                "volume": "90",
                "closed": True,
            },
            # unclosed bar must still be dropped
            {
                "ts": _BASE_TS + 3 * _FOUR_H_MS,
                "open": "107",
                "high": "110",
                "low": "106",
                "close": "109",
                "volume": "10",
                "taker_buy_base_volume": "5",
                "taker_buy_quote_volume": "545",
                "closed": False,
            },
        ]
        bars = bars_from_exdata(rows, symbol="BTC/USDT:USDT", timeframe="4h")
        assert len(bars) == 3

        assert bars[0].taker_buy_volume == Decimal(tbv_prec)
        assert bars[0].taker_buy_quote_volume == Decimal(tbqv_prec)
        assert bars[1].taker_buy_volume == Decimal("0")
        assert bars[1].taker_buy_quote_volume == Decimal("0")
        assert bars[2].taker_buy_volume is None
        assert bars[2].taker_buy_quote_volume is None

    def test_json_round_trip_lossless(self, tmp_path: Path) -> None:
        tbv_prec = Decimal("123.456789012345678901")
        tbqv_prec = Decimal("7654321.098765432109876543")
        orig = [
            Bar(
                ts=_BASE_TS,
                open=Decimal("60000.1"),
                high=Decimal("60500.2"),
                low=Decimal("59800.3"),
                close=Decimal("60200.4"),
                volume=Decimal("250.5"),
                symbol="BTC/USDT:USDT",
                timeframe="4h",
                quote_volume=Decimal("15080200.2"),
                taker_buy_volume=tbv_prec,
                taker_buy_quote_volume=tbqv_prec,
            ),
            Bar(
                ts=_BASE_TS + _FOUR_H_MS,
                open=Decimal("60200.4"),
                high=Decimal("60200.4"),
                low=Decimal("60200.4"),
                close=Decimal("60200.4"),
                volume=Decimal("0"),
                symbol="BTC/USDT:USDT",
                timeframe="4h",
                quote_volume=Decimal("0"),
                taker_buy_volume=Decimal("0"),
                taker_buy_quote_volume=Decimal("0"),
            ),
            Bar(
                ts=_BASE_TS + 2 * _FOUR_H_MS,
                open=Decimal("60200.4"),
                high=Decimal("60300"),
                low=Decimal("60100"),
                close=Decimal("60250"),
                volume=Decimal("10"),
                symbol="BTC/USDT:USDT",
                timeframe="4h",
                quote_volume=None,
                taker_buy_volume=None,
                taker_buy_quote_volume=None,
            ),
        ]
        out_path = tmp_path / "bars.json"
        bars_to_json(orig, out_path)

        raw = json.loads(out_path.read_text(encoding="utf-8"))
        assert raw[0]["taker_buy_volume"] == str(tbv_prec)
        assert raw[0]["taker_buy_quote_volume"] == str(tbqv_prec)
        assert raw[1]["taker_buy_volume"] == "0"
        assert raw[1]["taker_buy_quote_volume"] == "0"
        assert raw[2]["taker_buy_volume"] is None
        assert raw[2]["taker_buy_quote_volume"] is None

        loaded = bars_from_json(out_path)
        assert loaded == orig

    def test_csv_reads_both_tbv_column_aliases_and_missing_columns(self, tmp_path: Path) -> None:
        tbv_prec = "77.123456789012345678"
        tbqv_prec = "231370.370367037037034"

        # 1. CSV with exdata-style taker_buy_base_volume + taker_buy_quote_volume
        csv_base = tmp_path / "exdata_cols.csv"
        with open(csv_base, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "ts", "open", "high", "low", "close", "base_volume",
                    "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume", "closed",
                ],
            )
            writer.writeheader()
            writer.writerow({
                "ts": _BASE_TS,
                "open": "3000",
                "high": "3050",
                "low": "2990",
                "close": "3010",
                "base_volume": "150",
                "quote_volume": "451500",
                "taker_buy_base_volume": tbv_prec,
                "taker_buy_quote_volume": tbqv_prec,
                "closed": "true",
            })
            writer.writerow({
                "ts": _BASE_TS + _FOUR_H_MS,
                "open": "3010",
                "high": "3020",
                "low": "3000",
                "close": "3015",
                "base_volume": "0",
                "quote_volume": "0",
                "taker_buy_base_volume": "0",
                "taker_buy_quote_volume": "0",
                "closed": "true",
            })
            writer.writerow({
                "ts": _BASE_TS + 2 * _FOUR_H_MS,
                "open": "3015",
                "high": "3025",
                "low": "3005",
                "close": "3020",
                "base_volume": "50",
                "quote_volume": "",
                "taker_buy_base_volume": "",
                "taker_buy_quote_volume": "",
                "closed": "true",
            })

        bars_base = bars_from_csv(csv_base, symbol="ETH/USDT:USDT", timeframe="4h")
        assert len(bars_base) == 3
        assert bars_base[0].taker_buy_volume == Decimal(tbv_prec)
        assert bars_base[0].taker_buy_quote_volume == Decimal(tbqv_prec)
        assert bars_base[1].taker_buy_volume == Decimal("0")
        assert bars_base[1].taker_buy_quote_volume == Decimal("0")
        assert bars_base[2].taker_buy_volume is None
        assert bars_base[2].taker_buy_quote_volume is None

        # 2. CSV with taker_buy_volume column name
        csv_std = tmp_path / "std_cols.csv"
        with open(csv_std, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "ts", "open", "high", "low", "close", "volume",
                    "taker_buy_volume", "taker_buy_quote_volume",
                ],
            )
            writer.writeheader()
            writer.writerow({
                "ts": _BASE_TS,
                "open": "3000",
                "high": "3050",
                "low": "2990",
                "close": "3010",
                "volume": "150",
                "taker_buy_volume": tbv_prec,
                "taker_buy_quote_volume": tbqv_prec,
            })
        bars_std = bars_from_csv(csv_std, symbol="ETH/USDT:USDT", timeframe="4h")
        assert bars_std[0].taker_buy_volume == Decimal(tbv_prec)
        assert bars_std[0].taker_buy_quote_volume == Decimal(tbqv_prec)

        # 3. Legacy CSV without any TBV/TBQV columns
        csv_legacy = tmp_path / "legacy.csv"
        with open(csv_legacy, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["ts", "open", "high", "low", "close", "volume"])
            writer.writeheader()
            writer.writerow({
                "ts": _BASE_TS,
                "open": "100",
                "high": "101",
                "low": "99",
                "close": "100.5",
                "volume": "12",
            })
        bars_legacy = bars_from_csv(csv_legacy)
        assert len(bars_legacy) == 1
        assert bars_legacy[0].taker_buy_volume is None
        assert bars_legacy[0].taker_buy_quote_volume is None


class TestCarriedBarAndCleanBarsMap:
    def test_align_bars_cross_exchange_carried_bar_zeros_tbv_and_tbqv(self) -> None:
        t0 = _BASE_TS
        t1 = _BASE_TS + _FOUR_H_MS
        t2 = _BASE_TS + 2 * _FOUR_H_MS

        sym_ref = [
            Bar(ts=t0, open=Decimal("100"), high=Decimal("102"), low=Decimal("99"), close=Decimal("101"), volume=Decimal("10")),
            Bar(ts=t1, open=Decimal("101"), high=Decimal("103"), low=Decimal("100"), close=Decimal("102"), volume=Decimal("12")),
            Bar(ts=t2, open=Decimal("102"), high=Decimal("104"), low=Decimal("101"), close=Decimal("103"), volume=Decimal("15")),
        ]
        sym_with_tbv = [
            Bar(
                ts=t0,
                open=Decimal("50"),
                high=Decimal("52"),
                low=Decimal("49"),
                close=Decimal("51"),
                volume=Decimal("20"),
                quote_volume=Decimal("1020"),
                taker_buy_volume=Decimal("12.345"),
                taker_buy_quote_volume=Decimal("629.595"),
            ),
            # t1 missing -> carried forward from t0
            Bar(
                ts=t2,
                open=Decimal("51"),
                high=Decimal("53"),
                low=Decimal("50"),
                close=Decimal("52"),
                volume=Decimal("30"),
                quote_volume=Decimal("1560"),
                taker_buy_volume=Decimal("18.5"),
                taker_buy_quote_volume=Decimal("962"),
            ),
        ]
        sym_without_tbv = [
            Bar(
                ts=t0,
                open=Decimal("10"),
                high=Decimal("11"),
                low=Decimal("9"),
                close=Decimal("10.5"),
                volume=Decimal("5"),
            ),
        ]

        aligned_asof = align_bars_cross_exchange(
            {"REF": sym_ref, "WITH_TBV": sym_with_tbv, "NO_TBV": sym_without_tbv},
            mode="asof",
            reference_symbol="REF",
        )
        assert len(aligned_asof["WITH_TBV"]) == 3
        # Exact match t0 preserves original values
        assert aligned_asof["WITH_TBV"][0].taker_buy_volume == Decimal("12.345")
        assert aligned_asof["WITH_TBV"][0].taker_buy_quote_volume == Decimal("629.595")
        # Carried bar at t1 has flat close, volume=0, and zeroed TBV/TBQV (no lookahead)
        carried = aligned_asof["WITH_TBV"][1]
        assert carried.ts == t1
        assert carried.open == carried.high == carried.low == carried.close == Decimal("51")
        assert carried.volume == Decimal("0")
        assert carried.quote_volume == Decimal("0")
        assert carried.taker_buy_volume == Decimal("0")
        assert carried.taker_buy_quote_volume == Decimal("0")
        # Exact match t2 preserves original values
        assert aligned_asof["WITH_TBV"][2].taker_buy_volume == Decimal("18.5")
        assert aligned_asof["WITH_TBV"][2].taker_buy_quote_volume == Decimal("962")
        # Carried bar from source without TBV/TBQV keeps None
        assert aligned_asof["NO_TBV"][1].taker_buy_volume is None
        assert aligned_asof["NO_TBV"][1].taker_buy_quote_volume is None

        # Also verify union mode
        aligned_union = align_bars_cross_exchange(
            {"REF": sym_ref, "WITH_TBV": sym_with_tbv},
            mode="union",
        )
        assert aligned_union["WITH_TBV"][1].taker_buy_volume == Decimal("0")
        assert aligned_union["WITH_TBV"][1].taker_buy_quote_volume == Decimal("0")

    def test_clean_bars_map_preserves_tbv_tbqv_and_filters_unclosed(self) -> None:
        sym = "BTC/USDT:USDT"
        inst = _make_futures_inst(sym)
        tbv = Decimal("55.123456789012345678")
        tbqv = Decimal("3307407.40734074074068")
        bars = [
            Bar(
                ts=_BASE_TS + _FOUR_H_MS,
                open=Decimal("60100"),
                high=Decimal("60200"),
                low=Decimal("60000"),
                close=Decimal("60150"),
                volume=Decimal("100"),
                closed=True,
                timeframe="4h",
                quote_volume=Decimal("6015000"),
                taker_buy_volume=None,
                taker_buy_quote_volume=None,
            ),
            Bar(
                ts=_BASE_TS,
                open=Decimal("60000"),
                high=Decimal("60100"),
                low=Decimal("59900"),
                close=Decimal("60050"),
                volume=Decimal("100"),
                closed=True,
                timeframe="4h",
                quote_volume=Decimal("6005000"),
                taker_buy_volume=tbv,
                taker_buy_quote_volume=tbqv,
            ),
            Bar(
                ts=_BASE_TS + 2 * _FOUR_H_MS,
                open=Decimal("60150"),
                high=Decimal("60300"),
                low=Decimal("60100"),
                close=Decimal("60250"),
                volume=Decimal("50"),
                closed=False,
                timeframe="4h",
                taker_buy_volume=Decimal("30"),
                taker_buy_quote_volume=Decimal("1807500"),
            ),
        ]
        cleaned = _clean_bars_map({sym: inst}, {sym: bars})[sym]
        assert len(cleaned) == 2
        assert cleaned[0].ts == _BASE_TS
        assert cleaned[0].symbol == sym
        assert cleaned[0].taker_buy_volume == tbv
        assert cleaned[0].taker_buy_quote_volume == tbqv
        assert cleaned[1].ts == _BASE_TS + _FOUR_H_MS
        assert cleaned[1].taker_buy_volume is None
        assert cleaned[1].taker_buy_quote_volume is None


class _StrategyEngineBridge(BacktestStrategy):
    """将 BTC_FLOW_D / TRACK_D_ETH_OFI_FUND 接入标准 BacktestEngine 的轻量桥接器。"""

    def __init__(
        self,
        inner: Any,
        *,
        symbol: str,
        funding_rows: List[Dict[str, Any]],
    ) -> None:
        self.strategy_id = inner.canonical_id
        self.inner = inner
        self.symbol = symbol
        self.funding_rows = funding_rows
        self.observed_tbv_count = 0
        self.observed_tbqv_count = 0
        self.degraded_count = 0
        self.non_degraded_states: List[Dict[str, Any]] = []
        self.entry_plans: List[Any] = []

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
        if bar.taker_buy_volume is not None:
            self.observed_tbv_count += 1
        if bar.taker_buy_quote_volume is not None:
            self.observed_tbqv_count += 1

        hist = ctx.history(self.symbol)
        feed = CausalMarketFeed(
            bars_by_tf={"4h": hist},
            enable_derivatives=False,
            enable_funding=True,
            funding_rows=self.funding_rows,
        )
        self.inner.feed = feed
        snap = feed.snapshot_for_bar(bar, "4h")

        # Only evaluate once warmup history is sufficient
        if len(hist) >= 100:
            st = self.inner._compute_state(snap)
            if self.inner.last_data_degraded:
                self.degraded_count += 1
            elif st is not None:
                self.non_degraded_states.append(st)
                plan = self.inner.generate_entry(ctx, bar, snap)
                if plan is not None and not self.entry_plans:
                    self.entry_plans.append(plan)
                    ctx.buy_market(self.symbol, Decimal("0.01"))


class TestEndToEndStrategiesThroughBacktestEngine:
    def test_btc_flow_d_end_to_end_via_backtest_engine(self) -> None:
        sym = "BTC/USDT:USDT"
        n = 115
        rows = _make_exdata_rows(
            n,
            symbol=sym,
            start_price=Decimal("60000"),
            step_price=Decimal("25"),
            tbv_ratio=Decimal("0.68"),
            use_base_key=True,
        )
        bars = bars_from_exdata(rows, symbol=sym, timeframe="4h")
        funding_rows = _make_funding_rows(40, end_ts=bars[-1].ts, rate=-0.00015)

        inner = BTCFlowDPerpCarryStrategy(symbol=sym)
        bridge = _StrategyEngineBridge(inner, symbol=sym, funding_rows=funding_rows)
        engine = BacktestEngine(
            instruments={sym: _make_futures_inst(sym)},
            config=BacktestConfig(initial_cash=Decimal("10000")),
        )
        res = engine.run(bridge, {sym: bars})

        assert bridge.observed_tbv_count == n
        assert bridge.observed_tbqv_count == n
        assert bridge.degraded_count == 0
        assert len(bridge.non_degraded_states) > 0
        assert len(bridge.entry_plans) == 1
        assert len(res.fills) >= 1

        # Control: missing TBV must fail-closed cleanly
        rows_no_tbv = _make_exdata_rows(
            n,
            symbol=sym,
            start_price=Decimal("60000"),
            step_price=Decimal("25"),
            tbv_ratio=None,
        )
        bars_no_tbv = bars_from_exdata(rows_no_tbv, symbol=sym, timeframe="4h")
        bridge_deg = _StrategyEngineBridge(
            BTCFlowDPerpCarryStrategy(symbol=sym),
            symbol=sym,
            funding_rows=funding_rows,
        )
        res_deg = engine.run(bridge_deg, {sym: bars_no_tbv})
        assert bridge_deg.observed_tbv_count == 0
        assert bridge_deg.degraded_count > 0
        assert len(bridge_deg.non_degraded_states) == 0
        assert len(bridge_deg.entry_plans) == 0
        assert len(res_deg.fills) == 0

    def test_track_d_eth_ofi_fund_end_to_end_via_backtest_engine(self) -> None:
        sym = "ETH/USDT:USDT"
        n = 215
        # Build varying TBV/TBQV ratios so z_ofi has non-zero variance and triggers entry on strong final buying
        rows = _make_exdata_rows(
            n,
            symbol=sym,
            start_price=Decimal("2500"),
            step_price=Decimal("4"),
            tbv_ratio=Decimal("0.50"),
            tbqv_ratio=Decimal("0.50"),
            quote_mult=Decimal("1.02"),
            use_base_key=True,
        )
        # Inject mild oscillation in earlier bars and strong taker buy pressure in final 25 bars
        for i, row in enumerate(rows):
            vol = Decimal(row["base_volume"])
            qv = Decimal(row["quote_volume"])
            if i >= n - 25:
                ratio = Decimal("0.72")
            else:
                ratio = Decimal("0.52") if (i % 2 == 0) else Decimal("0.48")
            row["taker_buy_base_volume"] = str((vol * ratio).quantize(Decimal("0.000000000000000001")))
            row["taker_buy_quote_volume"] = str((qv * ratio).quantize(Decimal("0.000000000000000001")))

        bars = bars_from_exdata(rows, symbol=sym, timeframe="4h")
        funding_rows = _make_funding_rows(80, end_ts=bars[-1].ts, rate=-0.00012)

        inner = TrackDEthOfiFundStrategy(symbol=sym)
        bridge = _StrategyEngineBridge(inner, symbol=sym, funding_rows=funding_rows)
        engine = BacktestEngine(
            instruments={sym: _make_futures_inst(sym)},
            config=BacktestConfig(initial_cash=Decimal("10000")),
        )
        res = engine.run(bridge, {sym: bars})

        assert bridge.observed_tbv_count == n
        assert bridge.observed_tbqv_count == n
        assert bridge.degraded_count == 0
        assert len(bridge.non_degraded_states) > 0
        assert len(bridge.entry_plans) == 1
        assert len(res.fills) >= 1

        # Verify native taker_buy_quote_volume actually flows through BacktestEngine into TrackD OFI
        # (flip native TBQV to heavy selling 0.25 while keeping TBV at 0.72 -> z_ofi must turn negative)
        rows_native_skew = [dict(r) for r in rows]
        for i, row in enumerate(rows_native_skew):
            if i >= n - 25:
                qv = Decimal(row["quote_volume"])
                row["taker_buy_quote_volume"] = str((qv * Decimal("0.25")).quantize(Decimal("0.000000000000000001")))
        bars_native_skew = bars_from_exdata(rows_native_skew, symbol=sym, timeframe="4h")
        bridge_skew = _StrategyEngineBridge(
            TrackDEthOfiFundStrategy(symbol=sym),
            symbol=sym,
            funding_rows=funding_rows,
        )
        engine.run(bridge_skew, {sym: bars_native_skew})
        assert bridge_skew.non_degraded_states[-1]["z_ofi"] < 0.0
        assert bridge.non_degraded_states[-1]["z_ofi"] > 0.0

        # Control: missing TBV must fail-closed cleanly
        rows_no_tbv = _make_exdata_rows(
            n,
            symbol=sym,
            start_price=Decimal("2500"),
            step_price=Decimal("4"),
            tbv_ratio=None,
        )
        bars_no_tbv = bars_from_exdata(rows_no_tbv, symbol=sym, timeframe="4h")
        bridge_deg = _StrategyEngineBridge(
            TrackDEthOfiFundStrategy(symbol=sym),
            symbol=sym,
            funding_rows=funding_rows,
        )
        res_deg = engine.run(bridge_deg, {sym: bars_no_tbv})
        assert bridge_deg.observed_tbv_count == 0
        assert bridge_deg.degraded_count > 0
        assert len(bridge_deg.non_degraded_states) == 0
        assert len(bridge_deg.entry_plans) == 0
        assert len(res_deg.fills) == 0
