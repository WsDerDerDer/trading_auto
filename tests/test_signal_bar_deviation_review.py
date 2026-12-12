# -*- coding: utf-8 -*-
"""Unit & integration tests for live-vs-signal K-line deviation attribution.

Covers:
1. Direction-normalized slippage (buy/sell sign conventions) & exact Decimal precision.
2. Anti-lookahead guarantee (strictly bar_close_ts_ms <= fill_ts_ms, never future bars),
   including both pluggable bar_lookup callbacks and offline local JSON cache files.
3. Graceful degradation when no K-line data is available or lookup raises.
4. ReviewAlert triggering for P95 adverse slippage (>25 bps WARN / >60 bps CRITICAL)
   and P95 execution latency (>300s / 5m SLA WARN, >600s CRITICAL), plus Markdown rendering.
5. AI review evidence bundle & guardrails evidence_refs() allowing real dev:<fill_id>
   and hard-dropping fabricated dev:fake proposals.
"""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from exbot.ai_review import build_evidence_bundle, evidence_refs, normalize_proposals
from exbot.review import (
    CANONICAL_FILL_ROLES,
    ReviewConfig,
    compute_signal_bar_slippage_bps,
    generate_review_report,
)
from exbot.telemetry_store import TelemetryStore

TF_4H_MS = 14_400_000
BASE_OPEN_MS = 1_700_000_000_000 - (1_700_000_000_000 % TF_4H_MS)  # exact 4h boundary


def test_direction_normalized_slippage_sign_and_decimal_precision() -> None:
    """Buy/sell direction sign conventions and exact Decimal precision (no float drift)."""
    # Buy above ref_close -> positive (adverse cost)
    buy_adverse = compute_signal_bar_slippage_bps("buy", Decimal("2000.00"), Decimal("2005.00"))
    assert buy_adverse == Decimal("25")

    # Buy below ref_close -> negative (favorable price improvement)
    buy_favorable = compute_signal_bar_slippage_bps("buy", Decimal("2000.00"), Decimal("1995.00"))
    assert buy_favorable == Decimal("-25")

    # Sell below ref_close -> positive (adverse cost)
    sell_adverse = compute_signal_bar_slippage_bps("sell", Decimal("2000.00"), Decimal("1994.00"))
    assert sell_adverse == Decimal("30")

    # Sell above ref_close -> negative (favorable price improvement)
    sell_favorable = compute_signal_bar_slippage_bps("sell", Decimal("2000.00"), Decimal("2006.00"))
    assert sell_favorable == Decimal("-30")

    # Exact Decimal precision check on non-dyadic decimals (0.3 - 0.1 == 0.2 in Decimal)
    precise = compute_signal_bar_slippage_bps("buy", "100.00000000", "100.12345678")
    assert isinstance(precise, Decimal)
    assert precise == Decimal("12.34567800")

    # Invalid inputs degrade to None
    assert compute_signal_bar_slippage_bps("buy", "0", "100") is None
    assert compute_signal_bar_slippage_bps("unknown", "100", "101") is None


def test_anti_lookahead_and_local_cache_lookup(tmp_path: Path) -> None:
    """Strictly match the most recent closed bar (bar_close_ts_ms <= fill_ts_ms), never future bars."""
    tdb = tmp_path / "telemetry.db"

    bar0_open = BASE_OPEN_MS
    bar0_close = bar0_open + TF_4H_MS  # closes at T0 + 4h
    bar1_open = bar0_close
    bar1_close = bar1_open + TF_4H_MS  # closes at T0 + 8h (future for fill_1)

    fill_early_ts = bar0_close - 60_000  # 1m BEFORE bar0 closes -> no closed bar exists!
    fill_valid_ts = bar0_close + 45_000  # 45s AFTER bar0 closes -> must match bar0, NOT bar1!

    with TelemetryStore(tdb) as store:
        store.record_trade_fill(
            ts_ms=fill_early_ts,
            account_id="acc_la",
            dry_run=False,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            strategy_id="RBOT",
            intent_id="i-early",
            order_id="o-early",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="1",
            fill_price="2000",
        )
        store.record_trade_fill(
            ts_ms=fill_valid_ts,
            account_id="acc_la",
            dry_run=False,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            strategy_id="RBOT",
            intent_id="i-valid",
            order_id="o-valid",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="1",
            fill_price="2004",  # +20 bps vs bar0 close=2000 (NOT bar1 close=2500)
        )

    # Case A: lookup returns list including both past and future bars
    bars = [
        {"ts": bar0_open, "close": "2000", "closed": True},
        {"ts": bar1_open, "close": "2500", "closed": True},
    ]

    def _list_lookup(symbol: str, fill_ts_ms: int, timeframe_ms: int) -> List[Dict[str, Any]]:
        return bars if "ETH" in symbol else []

    report = generate_review_report(
        ReviewConfig(
            window="2d",
            account_scope="acc_la",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=bar1_close + 60_000,
            signal_bar_timeframe_ms=TF_4H_MS,
            signal_bar_lookup=_list_lookup,
        ),
        record_run=False,
    )
    dev = report.sections["execution"]["signal_bar_deviation"]
    assert dev["total_fills"] == 2
    assert dev["matched_fills"] == 1
    assert dev["unmatched_fills"] == 1
    assert dev["coverage_pct"] == 50.0
    assert dev["avg_slippage_bps"] == 20.0
    assert dev["avg_latency_sec"] == 45.0
    assert len(dev["top_worst_deviations"]) == 1
    assert dev["top_worst_deviations"][0]["order_id"] == "o-valid"
    assert dev["top_worst_deviations"][0]["ref_close"] == "2000"
    assert dev["top_worst_deviations"][0]["bar_close_ts_ms"] == bar0_close
    assert dev["top_worst_deviations"][0]["latency_ms"] == 45_000

    # Case B: buggy lookup returning a future bar MUST be rejected by anti-lookahead guard
    def _future_only_lookup(symbol: str, fill_ts_ms: int, timeframe_ms: int) -> Dict[str, Any]:
        return {"bar_close_ts_ms": fill_ts_ms + 1_000, "close": "9999"}

    report_future = generate_review_report(
        ReviewConfig(
            window="2d",
            account_scope="acc_la",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=bar1_close + 60_000,
            signal_bar_timeframe_ms=TF_4H_MS,
            signal_bar_lookup=_future_only_lookup,
        ),
        record_run=False,
    )
    assert report_future.sections["execution"]["signal_bar_deviation"]["matched_fills"] == 0

    # Case C: offline local JSON cache file (matching snapshot schema)
    cache_dir = tmp_path / "kline_cache"
    cache_dir.mkdir()
    (cache_dir / "eth_snapshot.json").write_text(
        json.dumps(
            {
                "metadata": {"symbol": "ETH/USDT:USDT"},
                "klines": {
                    "4h": [
                        {"ts": bar0_open, "close": 2000.0, "closed": True},
                        {"ts": bar1_open, "close": 2500.0, "closed": True},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    report_cache = generate_review_report(
        ReviewConfig(
            window="2d",
            account_scope="acc_la",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=bar1_close + 60_000,
            signal_bar_timeframe_ms=TF_4H_MS,
            signal_bar_cache_dir=cache_dir,
        ),
        record_run=False,
    )
    dev_cache = report_cache.sections["execution"]["signal_bar_deviation"]
    assert dev_cache["matched_fills"] == 1
    assert dev_cache["top_worst_deviations"][0]["source"] == "local_cache"
    assert dev_cache["top_worst_deviations"][0]["ref_close"] == "2000"


def test_graceful_degradation_when_no_kline_data_or_lookup_error(tmp_path: Path) -> None:
    """Missing K-line data or failing lookup degrades cleanly to matched_fills=0 with zero errors."""
    tdb = tmp_path / "telemetry.db"
    fill_ts = BASE_OPEN_MS + TF_4H_MS + 10_000

    with TelemetryStore(tdb) as store:
        store.record_trade_fill(
            ts_ms=fill_ts,
            account_id="acc_empty",
            dry_run=False,
            exchange="binance",
            symbol="SOL/USDT:USDT",
            strategy_id="RBOT",
            intent_id="i-1",
            order_id="o-1",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="2",
            fill_price="150",
            ref_price=None,
        )

    # No lookup, no cache dir, no signal_evaluations, no ref_price
    report = generate_review_report(
        ReviewConfig(
            window="2d",
            account_scope="acc_empty",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=fill_ts + 60_000,
        ),
        record_run=False,
    )
    dev = report.sections["execution"]["signal_bar_deviation"]
    assert dev["total_fills"] == 1
    assert dev["matched_fills"] == 0
    assert dev["coverage_pct"] == 0.0
    assert dev["avg_slippage_bps"] is None
    assert dev["p95_slippage_bps"] is None
    assert dev["avg_latency_sec"] is None
    assert dev["p95_latency_sec"] is None
    assert dev["top_worst_deviations"] == []
    assert dev["status"] == "NO_DATA"
    for role in CANONICAL_FILL_ROLES:
        assert role in dev["by_role"]
    assert "2.5 实盘-信号 K 线偏差归因" in report.markdown
    assert not any(a.metric.startswith("signal_bar_") for a in report.alerts)

    # Failing callback must also degrade cleanly without raising
    def _boom_lookup(symbol: str, fill_ts_ms: int, timeframe_ms: int) -> Optional[Dict[str, Any]]:
        raise RuntimeError("offline cache corrupted")

    report_err = generate_review_report(
        ReviewConfig(
            window="2d",
            account_scope="acc_empty",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=fill_ts + 60_000,
            signal_bar_lookup=_boom_lookup,
        ),
        record_run=False,
    )
    assert report_err.sections["execution"]["signal_bar_deviation"]["matched_fills"] == 0


def test_threshold_alerts_for_slippage_and_5m_sla_latency(tmp_path: Path) -> None:
    """Slippage >25/>60 bps and latency >300s (5m SLA) trigger WARN/CRITICAL ReviewAlerts."""
    bar_close = BASE_OPEN_MS + TF_4H_MS

    # Scenario 1: WARN slippage (35 bps) + WARN latency (360s > 300s SLA)
    tdb_warn = tmp_path / "telemetry_warn.db"
    with TelemetryStore(tdb_warn) as store:
        store.record_trade_fill(
            ts_ms=bar_close + 360_000,  # 360s latency (> 300s SLA -> WARN)
            account_id="acc_warn",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            strategy_id="RBOT",
            intent_id="i-w1",
            order_id="o-w1",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="0.1",
            fill_price="10035",  # +35 bps vs 10000 -> WARN (>25, <=60)
        )

    def _lookup_10k(symbol: str, fill_ts_ms: int, timeframe_ms: int) -> Dict[str, Any]:
        return {"bar_close_ts_ms": bar_close, "close": "10000"}

    rep_warn = generate_review_report(
        ReviewConfig(
            window="2d",
            account_scope="acc_warn",
            dry_run=False,
            telemetry_db=tdb_warn,
            state_db=None,
            audit_db=None,
            now_ms=bar_close + 400_000,
            signal_bar_lookup=_lookup_10k,
        ),
        record_run=False,
    )
    warn_alerts = {(a.level, a.metric) for a in rep_warn.alerts}
    assert ("WARN", "signal_bar_slippage_p95_bps") in warn_alerts
    assert ("WARN", "signal_bar_latency_p95_sec") in warn_alerts
    assert rep_warn.sections["execution"]["signal_bar_deviation"]["status"] == "WARN"
    assert "2.5 实盘-信号 K 线偏差归因" in rep_warn.markdown
    assert "dev:1" in rep_warn.markdown

    # Scenario 2: CRITICAL slippage (75 bps > 60) + CRITICAL latency (650s > 600s)
    tdb_crit = tmp_path / "telemetry_crit.db"
    with TelemetryStore(tdb_crit) as store:
        store.record_trade_fill(
            ts_ms=bar_close + 650_000,
            account_id="acc_crit",
            dry_run=False,
            exchange="binance",
            symbol="BTC/USDT:USDT",
            strategy_id="RBOT",
            intent_id="i-c1",
            order_id="o-c1",
            fill_role="SL",
            side="sell",
            direction="long",
            qty="0.1",
            fill_price="9925",  # sell below 10000 -> +75 bps adverse -> CRITICAL
        )

    rep_crit = generate_review_report(
        ReviewConfig(
            window="2d",
            account_scope="acc_crit",
            dry_run=False,
            telemetry_db=tdb_crit,
            state_db=None,
            audit_db=None,
            now_ms=bar_close + 700_000,
            signal_bar_lookup=_lookup_10k,
        ),
        record_run=False,
    )
    crit_alerts = {(a.level, a.metric) for a in rep_crit.alerts}
    assert ("CRITICAL", "signal_bar_slippage_p95_bps") in crit_alerts
    assert ("CRITICAL", "signal_bar_latency_p95_sec") in crit_alerts
    assert rep_crit.sections["execution"]["signal_bar_deviation"]["status"] == "CRITICAL"


def test_ai_review_evidence_and_guardrails_allow_real_dev_ref_and_block_fake(tmp_path: Path) -> None:
    """AI evidence bundle includes dev:<fill_id>; guardrails allow real IDs and drop dev:fake."""
    tdb = tmp_path / "telemetry_ai.db"
    bar_close = BASE_OPEN_MS + TF_4H_MS

    with TelemetryStore(tdb) as store:
        store.record_trade_fill(
            ts_ms=bar_close + 120_000,
            account_id="acc_ai",
            dry_run=False,
            exchange="binance",
            symbol="ETH/USDT:USDT",
            strategy_id="BBSS",
            intent_id="i-ai-1",
            order_id="o-ai-1",
            fill_role="ENTRY",
            side="buy",
            direction="long",
            qty="1.5",
            fill_price="2010",  # +50 bps vs 2000
        )

    report = generate_review_report(
        ReviewConfig(
            window="2d",
            account_scope="acc_ai",
            dry_run=False,
            telemetry_db=tdb,
            state_db=None,
            audit_db=None,
            now_ms=bar_close + 180_000,
            signal_bar_lookup=lambda sym, ts, tf: {"bar_close_ts_ms": bar_close, "close": "2000"},
        ),
        record_run=False,
    )

    bundle = build_evidence_bundle(report, telemetry_db=tdb)
    assert bundle["facts"]["signal_bar_deviation"]["matched_fills"] == 1
    assert bundle["coverage"]["signal_bar_deviation_matched_count"] == 1
    dev_items = bundle["signal_bar_deviation_items"]
    assert len(dev_items) == 1
    real_dev_id = dev_items[0]["evidence_id"]
    assert real_dev_id.startswith("dev:")

    allowed = evidence_refs(bundle)
    assert real_dev_id in allowed
    assert "dev:fake" not in allowed

    valid_proposal = {
        "title": "优化 4h 收盘后挂单追价节拍",
        "kind": "rule",
        "purpose": "execution_repair",
        "location": "maker_executor",
        "change": "检查 4h 收盘后首笔挂单偏离基准价超过 25bp 时的挂单档位",
        "reason": f"样本 {real_dev_id} 显示入场滑点达 50bp 且延迟 120s",
        "risk": "可能略微降低成交率，需保留 Post-Only 约束",
        "validation": "在模拟盘对比 14 天入场 P95 滑点与成交率",
        "rollback": "若成交率下降超 10% 则回退",
        "evidence_refs": [real_dev_id],
        "executable": True,  # must be forced to False
        "status": "approved",  # must be forced to draft
    }
    fake_proposal = {
        **valid_proposal,
        "title": "伪造偏差证据提案",
        "evidence_refs": ["dev:fake"],
    }

    normalized = normalize_proposals(
        [fake_proposal, valid_proposal],
        allowed_refs=allowed,
        allowed_config_keys={},
    )
    assert len(normalized) == 1
    assert normalized[0]["evidence_refs"] == [real_dev_id]
    assert normalized[0]["executable"] is False
    assert normalized[0]["status"] == "draft"
    assert normalized[0]["requires_human_review"] is True
