# -*- coding: utf-8 -*-
"""Batch 3D (P2-07 + SQLite virtual_ledger_backend switch) comprehensive unit & drill tests."""

from __future__ import annotations

import json
import logging
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence
from unittest.mock import patch

import pytest
from defusedxml import DefusedXmlException

from exbot.audit_monitor import (
    SelfAuditJournal,
    SelfAuditConfig,
    SelfAuditMonitor,
    StrategyGovernanceStatus,
)
from exbot.live import build_routing_v32_components
from exbot.reconciler import repair_account_state
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.risk import AccountRiskPolicy
from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
from exbot.store import IntentRecord, IntentStore
from exbot.supervisor import AccountContext, MultiAccountSupervisor
from exbot.virtual_ledger import PersistentVirtualLedger
from exbot.ws_state import L2OrderBookCache
from exdata import api as exdata_api
from exdata import exchanges as exdata_ex
from exdata import news as exdata_news
from exdata.exchanges import ExchangeHealthArbiter
from exexec.exchanges.base import Secrets
from exexec.exchanges.binance import BinanceAdapter
from exexec.exchanges.common import (
    DEFAULT_BINANCE_LEVERAGE_TIERS,
    LeverageBracketTier,
    compute_account_margin_governance,
    compute_tiered_maint_margin,
)
from exexec.models import MarginInfo, MarginMode, OrderResult, OrderStatus, Position, Side


# --------------------------------------------------------------------------- #
# P2-07A: 盘中分层 MMR 治理器 + Binance fetch_leverage_brackets + Supervisor 联动
# --------------------------------------------------------------------------- #


def test_p2_07a_compute_tiered_maint_margin_and_account_governance_pure_decimal() -> None:
    btc_tiers = DEFAULT_BINANCE_LEVERAGE_TIERS["BTC/USDT:USDT"]
    # Tier 1: <= 50,000 -> 0.4%, cum=0
    mm1 = compute_tiered_maint_margin(Decimal("40000"), btc_tiers)
    assert isinstance(mm1, Decimal)
    assert mm1 == Decimal("160.000")

    # Tier 2: 50,000 < 200,000 <= 250,000 -> 0.5% * 200,000 - 50 = 950
    mm2 = compute_tiered_maint_margin(Decimal("200000"), btc_tiers)
    assert isinstance(mm2, Decimal)
    assert mm2 == Decimal("950.000")

    # Tier 3: 250,000 < 600,000 <= 1,000,000 -> 1.0% * 600,000 - 1300 = 4700
    mm3 = compute_tiered_maint_margin(Decimal("600000"), btc_tiers)
    assert mm3 == Decimal("4700.00")

    # Zero notional -> 0
    assert compute_tiered_maint_margin(Decimal("0"), btc_tiers) == Decimal("0")

    # Cross-account governance with 1 long BTC (200k notional) + 1 short ETH (50k notional)
    positions = [
        Position(
            symbol="BTC/USDT:USDT",
            side="long",
            contracts=Decimal("2"),
            contract_size=Decimal("1"),
            entry_price=Decimal("100000"),
            mark_price=Decimal("100000"),
        ),
        Position(
            symbol="ETH/USDT:USDT",
            side="short",
            contracts=Decimal("20"),
            contract_size=Decimal("1"),
            entry_price=Decimal("2500"),
            mark_price=Decimal("2500"),
        ),
    ]
    # BTC MM = 200,000 * 0.005 - 50 = 950
    # ETH MM = 50,000 * 0.0065 - 15 = 310
    # Total tiered MM = 1260
    # Equity = 10,000 -> Eq/MM = 10000 / 1260 ≈ 7.9365 (< 10x!)
    # Net crypto beta notional = +200,000 - 50,000 = +150,000 -> beta/equity = 15
    gov = compute_account_margin_governance(
        equity=Decimal("10000"),
        positions=positions,
        tiers_by_symbol=DEFAULT_BINANCE_LEVERAGE_TIERS,
    )
    assert isinstance(gov.total_tiered_mm, Decimal)
    assert gov.total_tiered_mm == Decimal("1260.0000")
    assert gov.total_notional == Decimal("250000")
    assert gov.net_crypto_beta_notional == Decimal("150000")
    assert gov.net_crypto_beta_to_equity == Decimal("15")
    assert gov.eq_to_mm_ratio is not None
    assert gov.eq_to_mm_ratio < Decimal("10")
    assert gov.margin_ratio_pct is not None
    assert gov.margin_ratio_pct < Decimal("1000")

    # Exact liquidation price check:
    # Buffer = 10000 - 1260 = 8740
    # BTC long liq: 100000 - 8740 / (2 * (1 - 0.005)) = 100000 - 8740 / 1.99
    btc_liq = gov.liquidation_prices["BTC/USDT:USDT:long"]
    expected_btc_liq = Decimal("100000") - Decimal("8740") / (Decimal("2") * Decimal("0.995"))
    assert abs(btc_liq - expected_btc_liq) < Decimal("0.0001")
    # ETH short liq: 2500 + 8740 / (20 * (1 + 0.0065))
    eth_liq = gov.liquidation_prices["ETH/USDT:USDT:short"]
    expected_eth_liq = Decimal("2500") + Decimal("8740") / (Decimal("20") * Decimal("1.0065"))
    assert abs(eth_liq - expected_eth_liq) < Decimal("0.0001")
    assert gov.min_liq_distance_pct is not None
    assert isinstance(gov.min_liq_distance_pct, Decimal)


@pytest.mark.asyncio
async def test_p2_07a_binance_fetch_leverage_brackets_auth_cache_and_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = SimpleNamespace(
        name="binance",
        default_symbol="BTC/USDT:USDT",
        margin_mode="cross",
        leverage=5,
        default_type="future",
    )

    # 1) Authenticated endpoint success + caching
    class _FakeCcxtAuth:
        def __init__(self) -> None:
            self.calls = 0
            self.markets = {"BTC/USDT:USDT": {"id": "BTCUSDT", "symbol": "BTC/USDT:USDT", "contract": True}}
            self.markets_by_id = {"BTCUSDT": [self.markets["BTC/USDT:USDT"]]}
            self.last_response_headers = {}

        async def fapiPrivateGetLeverageBracket(self, params: Dict[str, Any]) -> Any:
            self.calls += 1
            return [
                {
                    "symbol": "BTCUSDT",
                    "brackets": [
                        {
                            "bracket": 1,
                            "initialLeverage": 125,
                            "notionalCap": "50000",
                            "notionalFloor": "0",
                            "maintMarginRatio": "0.004",
                            "cum": "0",
                        },
                        {
                            "bracket": 2,
                            "initialLeverage": 100,
                            "notionalCap": "250000",
                            "notionalFloor": "50000",
                            "maintMarginRatio": "0.005",
                            "cum": "50",
                        },
                    ],
                }
            ]

    fake_ex = _FakeCcxtAuth()
    with patch.object(BinanceAdapter, "_new_client", return_value=(fake_ex, False)):
        adapter = BinanceAdapter(cfg, Secrets(api_key="test-k", secret="test-s"))
        res1 = await adapter.fetch_leverage_brackets("BTC/USDT:USDT")
        res2 = await adapter.fetch_leverage_brackets("BTC/USDT:USDT")
        assert fake_ex.calls == 1  # served from cache on second call
        tiers = res1["BTC/USDT:USDT"]
        assert len(tiers) == 2
        assert isinstance(tiers[0], LeverageBracketTier)
        assert tiers[1].notional_cap == Decimal("250000")
        assert tiers[1].maint_margin_ratio == Decimal("0.005")
        assert tiers[1].cum_maint_amount == Decimal("50")
        assert res2["BTC/USDT:USDT"] == tiers

    # 2) Missing API credentials -> degrades to fallback tiered table with explicit WARNING
    class _FakeCcxtNoKey:
        markets: Dict[str, Any] = {}
        markets_by_id: Dict[str, Any] = {}
        last_response_headers: Dict[str, Any] = {}

    with caplog.at_level(logging.WARNING):
        with patch.object(BinanceAdapter, "_new_client", return_value=(_FakeCcxtNoKey(), False)):
            adapter_no_key = BinanceAdapter(cfg, Secrets(api_key="", secret=""))
            fb_res = await adapter_no_key.fetch_leverage_brackets("BTC/USDT:USDT")
            assert "BTC/USDT:USDT" in fb_res
            assert len(fb_res["BTC/USDT:USDT"]) >= 3
            assert all(isinstance(t.maint_margin_ratio, Decimal) for t in fb_res["BTC/USDT:USDT"])
            assert any("降级使用保守分层维持保证金表" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_p2_07a_supervisor_tiered_mmr_triggers_l2_and_deleverage(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "sup_mmr.sqlite")
    audit_journal = SelfAuditJournal(sqlite_path=tmp_path / "audit.db", jsonl_path=tmp_path / "audit.jsonl")
    mon = SelfAuditMonitor(
        account_id="acc_mmr",
        config=SelfAuditConfig(
            margin_ratio_warn_pct=1200.0,
            margin_ratio_protect_pct=1000.0,
        ),
        journal=audit_journal,
    )

    class _MmrBackend:
        def __init__(self) -> None:
            self.closed_calls: List[Any] = []

        async def fetch_margin_info(self, symbol: str) -> MarginInfo:
            # Exchange reports equity=4000 (very tight relative to 200k BTC position whose tiered MM=950 -> Eq/MM=4.21 < 5)
            return MarginInfo(
                symbol=symbol,
                margin_mode=MarginMode.CROSS,
                margin_ratio=Decimal("421.05"),
                equity=Decimal("4000"),
                liquidation_price=Decimal("98000"),
            )

        async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
            return [
                Position(
                    symbol="BTC/USDT:USDT",
                    side="long",
                    contracts=Decimal("2"),
                    contract_size=Decimal("1"),
                    entry_price=Decimal("100000"),
                    mark_price=Decimal("100000"),
                    liquidation_price=Decimal("98000"),
                )
            ]

        async def fetch_leverage_brackets(self, symbol: Optional[str] = None) -> Dict[str, Any]:
            return {"BTC/USDT:USDT": DEFAULT_BINANCE_LEVERAGE_TIERS["BTC/USDT:USDT"]}

        async def close_position_market(
            self,
            symbol: str,
            side: Side,
            amount: Decimal,
            *,
            position_side: Optional[str] = None,
            client_id: Optional[str] = None,
        ) -> OrderResult:
            self.closed_calls.append((symbol, side, amount, position_side, client_id))
            return OrderResult(
                id="dlv-ord-1",
                client_id=client_id,
                symbol=symbol,
                side=side,
                price=Decimal("100000"),
                amount=amount,
                filled=amount,
                remaining=Decimal("0"),
                status=OrderStatus.CLOSED,
            )

    backend = _MmrBackend()
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("5000"),
        max_daily_loss_quote=Decimal("2000"),
        max_single_risk_pct=Decimal("0.30"),
        max_daily_loss_pct=Decimal("0.10"),
        max_open_positions=4,
        max_leverage=Decimal("10"),
    )
    runner = ExecutionRunner(
        policy=policy,
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=True, shadow_mode=False),
        account_id="acc_mmr",
    )
    # Seed one active intent so active_count > 0
    intent = TradeIntent(
        intent_id="mmr-active-1",
        exchange="binance",
        market_type="futures",
        symbol="BTC/USDT:USDT",
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("100000"),
        stop_loss=Decimal("95000"),
        take_profits=(),
        risk_budget_quote=Decimal("1000"),
        max_notional_quote=Decimal("250000"),
    )
    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="2",
            effective_leverage="5",
            filled_qty="2",
            closed_qty="0",
            avg_entry_price="100000",
            created_ts_ms=1_700_000_000_000,
            updated_ts_ms=1_700_000_000_000,
            account_id="acc_mmr",
            strategy_id="RBOT",
        )
    )
    ctx = AccountContext(
        account_id="acc_mmr",
        exchange="binance",
        environment="live",
        runner=runner,
        risk_guard=runner.risk_guard,
        symbols=("BTC/USDT:USDT",),
        audit_monitor=mon,
    )
    sup = MultiAccountSupervisor(
        contexts={"acc_mmr": ctx},
        audit_monitors={"acc_mmr": mon},
        auto_deleverage_on_margin_l2=True,
    )

    try:
        await sup._sample_account_margin_audit(ctx, mon, ts_ms=1_700_000_100_000)
        gov = sup.get_account_margin_governance("acc_mmr")
        assert gov is not None
        assert gov.total_tiered_mm == Decimal("950.000")
        assert gov.eq_to_mm_ratio is not None and gov.eq_to_mm_ratio < Decimal("5")
        assert gov.net_crypto_beta_to_equity == Decimal("50")
        # L2 draining triggered & auto-deleverage executed 50% (1.0 BTC)
        assert ctx.audit_draining is True
        assert len(backend.closed_calls) == 1
        assert backend.closed_calls[0][0] == "BTC/USDT:USDT"
        assert backend.closed_calls[0][1] == Side.SELL
        assert backend.closed_calls[0][2] == Decimal("1.000")
        # Verify audit event persisted
        events = store.list_events(account_id="acc_mmr")
        assert any(e["event_type"] == "tiered_mmr_l2_protect" for e in events)
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# P2-07B: 分策略 QUARANTINE 隔离状态机
# --------------------------------------------------------------------------- #


def test_p2_07b_strategy_quarantine_slippage_and_rolling_30_edge_and_release(
    tmp_path: Path,
) -> None:
    journal = SelfAuditJournal(sqlite_path=tmp_path / "q_audit.db", jsonl_path=tmp_path / "q_audit.jsonl")
    cfg = SelfAuditConfig(
        quarantine_scale=Decimal("0.25"),
        quarantine_slippage_threshold_bp=Decimal("25.0"),
        quarantine_slippage_consec_count=3,
        quarantine_rolling_trade_window=30,
        quarantine_rolling_pf_floor=Decimal("0.80"),
        quarantine_rolling_net_pnl_floor=Decimal("0"),
    )
    mon = SelfAuditMonitor(account_id="acc_q", config=cfg, journal=journal)

    # Initially scale is 1.0 for all strategies
    assert mon.get_strategy_quarantine_scale("RBOT") == Decimal("1")
    assert mon.get_strategy_quarantine_scale("BBSS") == Decimal("1")
    assert mon.is_strategy_quarantined("RBOT") is False

    # 1) Consecutive Implementation Shortfall breaches on RBOT (3 fills >= 25bp)
    for i in range(3):
        res = mon.record_execution_fill(
            ts_ms=1_700_000_000_000 + i * 1000,
            strategy_id="RBOT",
            ref_price=100.0,
            fill_price=100.30,  # +30bp adverse for buy
            side="buy",
            chase_filled=True,
            intent_id=f"rbot-slip-{i}",
        )
        if i < 2:
            assert mon.is_strategy_quarantined("RBOT") is False
        else:
            assert mon.is_strategy_quarantined("RBOT") is True
            assert any(
                ev.rule_id == "STRAT_QUARANTINE_SLIPPAGE"
                and ev.action_taken == StrategyGovernanceStatus.QUARANTINE.value
                for ev in res.emitted_events
            )

    assert mon.get_strategy_quarantine_scale("RBOT") == Decimal("0.25")
    # Unrelated strategy BBSS is unaffected & account is NOT globally draining
    assert mon.get_strategy_quarantine_scale("BBSS") == Decimal("1")
    assert mon.draining_active is False

    # Release RBOT quarantine -> scale returns to 1
    assert mon.release_strategy_quarantine("RBOT", operator="ops", note="slippage_fixed") is True
    assert mon.is_strategy_quarantined("RBOT") is False
    assert mon.get_strategy_quarantine_scale("RBOT") == Decimal("1")

    # 2) Rolling 30-trade PF / net PnL breach on BBSS
    # 10 wins of +10, 20 losses of -10 => gross_profit=100, gross_loss=200 => PF=0.50 < 0.80, net=-100 < 0
    for i in range(30):
        pnl = 10.0 if i < 10 else -10.0
        res = mon.record_closed_trade(
            ts_ms=1_700_000_100_000 + i * 1000,
            strategy_id="BBSS",
            realized_pnl=pnl,
            account_equity=10_000.0,
            intent_id=f"bbss-tr-{i}",
        )
        if i < 29:
            assert mon.is_strategy_quarantined("BBSS") is False
        else:
            assert mon.is_strategy_quarantined("BBSS") is True
            assert any(
                ev.rule_id == "STRAT_QUARANTINE_ROLLING_EDGE"
                and ev.action_taken == StrategyGovernanceStatus.QUARANTINE.value
                for ev in res.emitted_events
            )

    assert mon.get_strategy_quarantine_scale("BBSS") == Decimal("0.25")

    # 3) Persistence across restart (load_state)
    mon_reloaded = SelfAuditMonitor(account_id="acc_q", config=cfg, journal=journal)
    mon_reloaded.load_state()
    assert mon_reloaded.is_strategy_quarantined("BBSS") is True
    assert mon_reloaded.get_strategy_quarantine_scale("BBSS") == Decimal("0.25")
    assert "BBSS" in mon_reloaded.status_snapshot()["quarantined_strategies"]


# --------------------------------------------------------------------------- #
# P2-07C: 多所健康度仲裁 + L2 盘口校验与滑点估算 + defusedxml 防 XXE & 本地缓存
# --------------------------------------------------------------------------- #


def test_p2_07c_exchange_health_arbiter_scoring_failover_and_api_arbitration() -> None:
    arb = ExchangeHealthArbiter(
        latency_baseline_ms=Decimal("100"),
        max_deviation_bps=Decimal("100"),
        consecutive_errors_trip=2,
        cooldown_sec=60.0,
    )

    # Normal healthy state: binance faster -> binance selected
    arb.record_success("binance", latency_ms=40.0, quote_price=Decimal("100000"), reference_price=Decimal("100000"), now_sec=100.0)
    arb.record_success("okx", latency_ms=250.0, quote_price=Decimal("100010"), reference_price=Decimal("100000"), now_sec=100.0)
    assert arb.score("binance", now_sec=100.0) > arb.score("okx", now_sec=100.0)
    assert arb.select_exchange(("binance", "okx"), now_sec=100.0) == "binance"

    # Trip binance via consecutive errors -> failover to okx
    arb.record_error("binance", error="503", now_sec=101.0)
    arb.record_error("binance", error="503", now_sec=102.0)
    assert arb.is_circuit_open("binance", now_sec=103.0) is True
    assert arb.score("binance", now_sec=103.0) == Decimal("0")
    assert arb.select_exchange(("binance", "okx"), now_sec=103.0) == "okx"

    # Quote deviation arbitration: 3 exchanges where binance quotes wildly off (+300 bps) -> binance trips & okx wins
    arb2 = ExchangeHealthArbiter(max_deviation_bps=Decimal("100"), cooldown_sec=60.0)
    res = arb2.arbitrate_quotes(
        {
            "binance": {"price": Decimal("103000"), "latency_ms": 50.0},
            "okx": {"price": Decimal("100000"), "latency_ms": 60.0},
            "bybit": {"price": Decimal("99990"), "latency_ms": 70.0},
        },
        preferred_order=("binance", "okx", "bybit"),
        now_sec=200.0,
    )
    assert res["failover_triggered"] is True
    assert res["selected_exchange"] == "okx"
    assert res["circuit_open"]["binance"] is True
    assert res["selected_price"] == Decimal("100000")

    # Test exdata.api.arbitrated_ticker failover when primary raises error
    arb3 = ExchangeHealthArbiter(consecutive_errors_trip=1, cooldown_sec=60.0)
    with patch.object(
        exdata_api,
        "_resolve",
        side_effect=lambda sym, ex_name, mt: {"exchange": ex_name, "symbol": sym, "native_symbol": sym},
    ), patch.object(
        exdata_ex,
        "tickers",
        side_effect=lambda ex_name, insts: (
            (_ for _ in ()).throw(RuntimeError("binance timeout"))
            if ex_name == "binance"
            else [{"last": 99500.5, "symbol": insts[0]["symbol"]}]
        ),
    ):
        api_res = exdata_api.arbitrated_ticker("BTCUSDT", candidates=("binance", "okx"), arbiter=arb3)
        assert api_res["ok"] is True
        assert api_res["selected_exchange"] == "okx"
        assert api_res["failover_triggered"] is True
        assert Decimal(api_res["selected_price"]) == Decimal("99500.5")
        assert arb3.is_circuit_open("binance") is True


def test_p2_07c_l2_orderbook_binance_seq_okx_crc32_and_decimal_slippage() -> None:
    # 1) Binance lastUpdateId continuity verification + pure Decimal slippage
    bn_book = L2OrderBookCache(symbol="BTC/USDT:USDT", depth=10, exchange="binance")
    assert bn_book.apply_snapshot(
        bids=[("100.0", "2.0"), ("99.5", "3.0"), ("99.0", "5.0")],
        asks=[("100.5", "1.0"), ("101.0", "2.0"), ("102.0", "5.0")],
        last_update_id=100,
    ) is True
    assert bn_book.needs_resync() is False

    # Stale event (u <= 100) ignored safely
    assert bn_book.apply_binance_diff(
        bids=[("100.0", "99.0")],
        asks=[],
        first_update_id=95,
        final_update_id=100,
    ) is True
    assert bn_book.last_update_id() == 100

    # Contiguous diff (U=101, u=102, pu=100) updates ask level 100.5 -> qty 2.0
    assert bn_book.apply_binance_diff(
        bids=[],
        asks=[("100.5", "2.0")],
        first_update_id=101,
        final_update_id=102,
        prev_final_update_id=100,
    ) is True
    assert bn_book.last_update_id() == 102

    # Gapped diff (U=105, u=106, pu=104 != 102) -> rejected & needs_resync=True
    assert bn_book.apply_binance_diff(
        bids=[("100.0", "0")],
        asks=[],
        first_update_id=105,
        final_update_id=106,
        prev_final_update_id=104,
    ) is False
    assert bn_book.needs_resync() is True
    # Book not corrupted by gapped diff
    bids, asks = bn_book.get_top_n(3)
    assert bids[0] == (Decimal("100.0"), Decimal("2.0"))
    assert asks[0] == (Decimal("100.5"), Decimal("2.0"))

    # Pure Decimal slippage estimation:
    # Buy 4.0: 2.0 @ 100.5 (=201) + 2.0 @ 101.0 (=202) => total 403 / 4 = 100.75
    buy_slip = bn_book.estimate_slippage("buy", Decimal("4.0"))
    assert isinstance(buy_slip["vwap_price"], Decimal)
    assert isinstance(buy_slip["slippage_bps"], Decimal)
    assert buy_slip["fully_filled"] is True
    assert buy_slip["vwap_price"] == Decimal("100.75")
    expected_bps = ((Decimal("100.75") - Decimal("100.5")) / Decimal("100.5")) * Decimal("10000")
    assert buy_slip["slippage_bps"] == expected_bps

    # Sell 5.0: 2.0 @ 100.0 (=200) + 3.0 @ 99.5 (=298.5) => total 498.5 / 5 = 99.7
    sell_slip = bn_book.estimate_slippage("sell", Decimal("5.0"))
    assert sell_slip["vwap_price"] == Decimal("99.7")
    assert sell_slip["slippage_bps"] == ((Decimal("100.0") - Decimal("99.7")) / Decimal("100.0")) * Decimal("10000")

    # 2) OKX CRC32 verification & rollback on corruption
    okx_book = L2OrderBookCache(symbol="ETH/USDT:USDT", depth=25, exchange="okx")
    snap_bids = [("3000.0", "4"), ("2999.5", "6")]
    snap_asks = [("3000.5", "3"), ("3001.0", "5")]
    snap_crc = L2OrderBookCache.compute_okx_crc32(snap_bids, snap_asks)
    assert okx_book.apply_okx_update(snap_bids, snap_asks, checksum=snap_crc, is_snapshot=True) is True
    assert okx_book.needs_resync() is False

    # Valid incremental update: add bid 3000.2 qty 2
    next_bids = [("3000.2", "2"), ("3000.0", "4"), ("2999.5", "6")]
    upd_crc = L2OrderBookCache.compute_okx_crc32(next_bids, snap_asks)
    assert okx_book.apply_okx_update([("3000.2", "2")], [], checksum=upd_crc, is_snapshot=False) is True
    assert okx_book.get_top_n(1)[0][0] == (Decimal("3000.2"), Decimal("2"))

    # Bad CRC32 -> rejected, rolled back, needs_resync=True
    assert okx_book.apply_okx_update([("3000.2", "0")], [], checksum=upd_crc ^ 0x1234, is_snapshot=False) is False
    assert okx_book.needs_resync() is True
    # Rolled back cleanly: 3000.2 still intact
    assert okx_book.get_top_n(1)[0][0] == (Decimal("3000.2"), Decimal("2"))


def test_p2_07c_news_defusedxml_blocks_xxe_and_uses_ttl_cache() -> None:
    exdata_news.clear_cache()
    assert exdata_news.ET.__name__ == "defusedxml.ElementTree"

    xxe_payload = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE rss [
  <!ENTITY xxe SYSTEM "file:///etc/passwd">
]>
<rss version="2.0"><channel><item><title>&xxe;</title><link>https://example.com</link></item></channel></rss>
"""
    # Strict parser raises DefusedXmlException
    with pytest.raises(DefusedXmlException):
        exdata_news.parse_xml_strict(xxe_payload)

    # _parse_rss safely blocks XXE and returns []
    before_blocked = exdata_news.cache_stats()["security_blocked_xml_count"]
    items = exdata_news._parse_rss(xxe_payload)
    assert items == []
    assert exdata_news.cache_stats()["security_blocked_xml_count"] == before_blocked + 1

    # Valid RSS + TTL local cache avoids duplicate fetch
    valid_rss = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<rss version='2.0'><channel>"
        "<item><title>Fed Holds Rates</title><link>https://example.com/1</link></item>"
        "</channel></rss>"
    )
    fetch_calls = 0

    def _fake_get(url: str, timeout: int = 15, max_bytes: int = exdata_news.MAX_RESPONSE_BYTES) -> str:
        nonlocal fetch_calls
        fetch_calls += 1
        return valid_rss

    with patch.object(exdata_news, "_get", side_effect=_fake_get):
        body1 = exdata_news._get_cached("https://example.com/rss", ttl=120)
        body2 = exdata_news._get_cached("https://example.com/rss", ttl=120)
        assert body1 == body2 == valid_rss
        assert fetch_calls == 1
        parsed = exdata_news._parse_rss(body2)
        assert len(parsed) == 1
        assert parsed[0]["title"] == "Fed Holds Rates"
        assert exdata_news.cache_stats()["active_entries"] >= 1


# --------------------------------------------------------------------------- #
# Part 4: SQLite virtual_ledger_backend 灰度开关与 live.py / reconciler.py 完整演练
# --------------------------------------------------------------------------- #


class _LedgerDrillBackend(DryRunBackend):
    def __init__(self, positions: Sequence[Position]) -> None:
        super().__init__()
        self._positions = list(positions)
        self.closed_positions: List[Any] = []

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        if symbol is None:
            return list(self._positions)
        return [p for p in self._positions if p.symbol == symbol]

    async def fetch_open_orders(self, symbol: Optional[str] = None) -> List[OrderResult]:
        return []

    async def cancel_all_orders(self, symbol: str) -> int:
        return 0

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        amount: Decimal,
        *,
        position_side: Optional[str] = None,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        self.closed_positions.append((symbol, side, amount, position_side, client_id))
        return OrderResult(
            id=f"flat-{symbol}",
            client_id=client_id,
            symbol=symbol,
            side=side,
            price=Decimal("100000"),
            amount=amount,
            filled=amount,
            remaining=Decimal("0"),
            status=OrderStatus.CLOSED,
        )


@pytest.mark.asyncio
async def test_virtual_ledger_backend_sqlite_migration_restart_reconcile_and_rollback(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "exbot_state.sqlite"
    vl_path = tmp_path / "virtual_ledger.json"
    snap_path = tmp_path / "regime_snap.json"
    store = IntentStore(db_path)

    base_cfg: Dict[str, Any] = {
        "routing_v32": {
            "enabled": True,
            "enabled_accounts": ["acc_drill"],
            "snapshot_path": str(snap_path),
            "virtual_ledger_path": str(vl_path),
            "routing_policy": {"strategy_ids": ["RBOT", "BBSS"]},
        }
    }

    try:
        # Seed another account in SQLite to ensure account isolation during replace/delete
        store.replace_virtual_positions_for_account(
            "acc_other",
            [
                {
                    "strategy_id": "RBOT",
                    "symbol": "ETH/USDT:USDT",
                    "side": "long",
                    "qty": "1.5",
                    "avg_entry_price": "3000",
                    "updated_at_ms": 1_700_000_000_000,
                }
            ],
        )

        # Step 0: Default backend is "json" (zero mutation) -> vl.store is None
        _rb0, vl_default, _lc0 = build_routing_v32_components(
            base_cfg,
            account_id="acc_drill",
            symbol="BTC/USDT:USDT",
            store=store,
        )
        assert vl_default is not None
        assert vl_default.store is None

        # Create legacy JSON ledger with an open RBOT position
        vl_default.record_fill(
            "RBOT",
            signed_qty=Decimal("0.40"),
            price=Decimal("90000"),
            symbol="BTC/USDT:USDT",
            intent_id="legacy-rbot-1",
            ts_ms=1_700_000_001_000,
        )
        vl_default.save()
        assert vl_path.exists()
        assert store.list_virtual_positions(account_id="acc_drill") == []

        # Step 1: Flip virtual_ledger_backend="sqlite" -> auto-imports legacy JSON into SQLite
        sqlite_cfg = {
            "routing_v32": {
                **base_cfg["routing_v32"],
                "virtual_ledger_backend": "sqlite",
            }
        }
        _rb1, vl_sql1, _lc1 = build_routing_v32_components(
            sqlite_cfg,
            account_id="acc_drill",
            symbol="BTC/USDT:USDT",
            store=store,
        )
        assert vl_sql1 is not None
        assert vl_sql1.store is store
        assert vl_sql1.export_json_snapshot is True
        assert vl_sql1.get_position("RBOT", symbol="BTC/USDT:USDT").qty == Decimal("0.40")
        db_rows = store.list_virtual_positions(account_id="acc_drill")
        assert any(r["strategy_id"] == "RBOT" and Decimal(r["qty"]) == Decimal("0.40") for r in db_rows)

        # Record a new fill -> updates both SQLite and read-only JSON snapshot
        vl_sql1.record_fill(
            "RBOT",
            signed_qty=Decimal("0.10"),
            price=Decimal("92000"),
            symbol="BTC/USDT:USDT",
            intent_id="sql-rbot-2",
            ts_ms=1_700_000_002_000,
        )
        vl_sql1.save()
        db_rows2 = store.list_virtual_positions(account_id="acc_drill")
        assert any(r["strategy_id"] == "RBOT" and Decimal(r["qty"]) == Decimal("0.50") for r in db_rows2)

        # Step 2: Simulate stale/tampered JSON on disk -> restart reads authoritative SQLite (0.50, NOT 99.0)
        tampered = json.loads(vl_path.read_text(encoding="utf-8"))
        tampered["positions"]["RBOT"]["qty"] = "99.0"
        vl_path.write_text(json.dumps(tampered), encoding="utf-8")

        _rb2, vl_sql_restart, _lc2 = build_routing_v32_components(
            sqlite_cfg,
            account_id="acc_drill",
            symbol="BTC/USDT:USDT",
            store=store,
        )
        assert vl_sql_restart is not None
        assert vl_sql_restart.get_position("RBOT", symbol="BTC/USDT:USDT").qty == Decimal("0.50")

        # Step 3: reconcile --repair adopt -> atomically clears old SQLite rows & writes new exchange truth to BOTH SQLite and JSON
        ex_truth_pos = [
            Position(
                symbol="BTC/USDT:USDT",
                side="short",
                contracts=Decimal("0.85"),
                contract_size=Decimal("1"),
                entry_price=Decimal("95000"),
                mark_price=Decimal("94800"),
            )
        ]
        res_adopt = await repair_account_state(
            store=store,
            backend=_LedgerDrillBackend(ex_truth_pos),
            mode="adopt",
            dry_run=False,
            account_id="acc_drill",
            virtual_ledger_path=vl_path,
            virtual_ledger_backend="sqlite",
            state_db_path=db_path,
            now_ms=1_700_000_003_000,
        )
        assert res_adopt.executed is True
        assert not res_adopt.has_errors

        adopt_db_rows = store.list_virtual_positions(account_id="acc_drill")
        assert len(adopt_db_rows) == 1
        assert adopt_db_rows[0]["strategy_id"] == "RECONCILE_ADOPT"
        assert Decimal(adopt_db_rows[0]["qty"]) == Decimal("-0.85")
        # JSON snapshot is also in sync with adopted truth (no split-brain)
        vl_check_json = PersistentVirtualLedger(
            state_path=vl_path,
            symbol="BTC/USDT:USDT",
            account_id="acc_drill",
            strategy_ids=(),
            auto_load=True,
        )
        assert vl_check_json.get_position("RECONCILE_ADOPT", symbol="BTC/USDT:USDT").qty == Decimal("-0.85")
        # Other account untouched
        assert len(store.list_virtual_positions(account_id="acc_other")) == 1

        # Step 4: reconcile --repair flatten -> atomically empties SQLite virtual_positions & JSON snapshot
        flat_backend = _LedgerDrillBackend(ex_truth_pos)
        res_flat = await repair_account_state(
            store=store,
            backend=flat_backend,
            mode="flatten",
            dry_run=False,
            account_id="acc_drill",
            virtual_ledger_path=vl_path,
            virtual_ledger_backend="sqlite",
            state_db_path=db_path,
            now_ms=1_700_000_004_000,
        )
        assert res_flat.executed is True
        assert not res_flat.has_errors
        assert len(flat_backend.closed_positions) == 1
        assert store.list_virtual_positions(account_id="acc_drill") == []
        flat_json_raw = json.loads(vl_path.read_text(encoding="utf-8"))
        assert flat_json_raw["positions"] == {}
        # Other account still untouched
        assert len(store.list_virtual_positions(account_id="acc_other")) == 1

        # Step 5: Rollback to virtual_ledger_backend="json" -> reads cleanly from JSON with store=None
        _rb_rb, vl_rollback, _lc_rb = build_routing_v32_components(
            base_cfg,
            account_id="acc_drill",
            symbol="BTC/USDT:USDT",
            store=store,
        )
        assert vl_rollback is not None
        assert vl_rollback.store is None
        assert all(not p.is_open for p in vl_rollback.positions.values())
    finally:
        store.close()
