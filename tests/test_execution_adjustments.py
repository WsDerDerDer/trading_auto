# -*- coding: utf-8 -*-
"""Stop-Market 仿真撮合与执行护栏（Macro ±2h + US Open 1.0x + 原生止损）验证测试。"""

from __future__ import annotations

from decimal import Decimal

import pytest

from exbacktest.broker import SimulatedBroker
from exbacktest.engine import BacktestEngine
from exbacktest.models import (
    BacktestConfig,
    Bar,
    FeeSchedule,
    FillConfig,
    InstrumentConfig,
    IntraBarPath,
    MarketFillTiming,
)
from exbot.guards import ExecutionGuard, ExecutionGuardConfig, et_to_utc_ms
from exexec.models import MarginMode, MarketPrecision, Side
from strategies.soxl_common import build_soxl_instrument_and_config
from strategies.soxl_data import (
    DEFAULT_SNAPSHOT_PATH,
    SYMBOL,
    CausalMarketFeed,
    get_eval_windows,
    load_soxl_snapshot,
)
from strategies.soxl_paradigms import Dual_Mode_Regime_Router


def _make_inst_and_broker(
    *,
    path: IntraBarPath = IntraBarPath.PESSIMISTIC,
) -> tuple[InstrumentConfig, SimulatedBroker]:
    inst = InstrumentConfig(
        symbol="SOXL/USDT:USDT",
        exchange="binance",
        market_type="futures",
        precision=MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            min_amount=Decimal("0.01"),
            contract_size=Decimal("1"),
        ),
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
    )
    cfg = BacktestConfig(
        initial_cash=Decimal("1000"),
        quote_currency="USDT",
        fee_schedule=FeeSchedule(
            maker_rate=Decimal("0.0002"),
            taker_rate=Decimal("0.0005"),
        ),
        fill_config=FillConfig(
            intra_bar_path=path,
            market_fill_timing=MarketFillTiming.CURRENT_CLOSE,
        ),
    )
    return inst, SimulatedBroker({inst.symbol: inst}, cfg)


def test_broker_stop_market_gap_open_and_pessimistic_sl_before_tp() -> None:
    inst, broker = _make_inst_and_broker(path=IntraBarPath.PESSIMISTIC)
    sym = inst.symbol
    b0 = Bar(
        ts=1_000_000,
        open=Decimal("30.00"),
        high=Decimal("30.50"),
        low=Decimal("29.50"),
        close=Decimal("30.00"),
        volume=Decimal("1000"),
        symbol=sym,
    )
    broker.step_bar(b0)
    broker.submit_market_order(sym, Side.BUY, Decimal("10"))
    broker.submit_stop_market_order(sym, Side.SELL, Decimal("10"), Decimal("28.00"), reduce_only=True)
    # Place TP limit above; on a bar that hits both 28.00 and 32.00, PESSIMISTIC hits SL first
    from exexec.models import OrderRequest

    broker.submit_order(
        OrderRequest(
            symbol=sym,
            side=Side.SELL,
            qty=Decimal("10"),
            price=Decimal("32.00"),
            post_only=False,
            reduce_only=True,
            margin=True,
        )
    )
    b1 = Bar(
        ts=2_000_000,
        open=Decimal("29.80"),
        high=Decimal("32.50"),
        low=Decimal("27.50"),
        close=Decimal("32.00"),
        volume=Decimal("1000"),
        symbol=sym,
    )
    fills = broker.step_bar(b1)
    assert len(fills) == 1
    assert fills[0].price == Decimal("28.00")
    pos = broker.get_position(sym)
    assert pos is None or pos.contracts == Decimal("0")


def test_broker_stop_market_gap_open_slippage() -> None:
    inst, broker = _make_inst_and_broker()
    sym = inst.symbol
    b0 = Bar(
        ts=1_000_000,
        open=Decimal("30.00"),
        high=Decimal("30.50"),
        low=Decimal("29.50"),
        close=Decimal("30.00"),
        volume=Decimal("1000"),
        symbol=sym,
    )
    broker.step_bar(b0)
    broker.submit_market_order(sym, Side.BUY, Decimal("10"))
    broker.submit_stop_market_order(sym, Side.SELL, Decimal("10"), Decimal("28.00"), reduce_only=True)

    # Gap down open at 26.50 (< 28.00 stop) -> Stop-Market fills at 26.50, not 28.00
    b_gap = Bar(
        ts=2_000_000,
        open=Decimal("26.50"),
        high=Decimal("27.00"),
        low=Decimal("26.00"),
        close=Decimal("26.80"),
        volume=Decimal("1000"),
        symbol=sym,
    )
    fills = broker.step_bar(b_gap)
    assert len(fills) == 1
    assert fills[0].price == Decimal("26.50")


def test_dmrr_with_execution_guard_and_exchange_stop_loss_w_ls() -> None:
    if not DEFAULT_SNAPSHOT_PATH.exists():
        pytest.skip("SOXL snapshot not present")
    snapshot = load_soxl_snapshot(DEFAULT_SNAPSHOT_PATH)
    feed = CausalMarketFeed.from_snapshot(snapshot)
    w_ls = get_eval_windows(snapshot)["W_LS"]

    inst, cfg = build_soxl_instrument_and_config(
        snapshot,
        initial_cash=Decimal("10000"),
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
    )
    window_bars, _ = w_ls.filter_bars(snapshot.bars_by_tf["30m"], "30m")
    engine = BacktestEngine(
        {SYMBOL: inst},
        cfg,
        funding_events={SYMBOL: snapshot.funding_events},
    )
    guard = ExecutionGuard(
        ExecutionGuardConfig(
            macro_blackout_enabled=True,
            us_open_cap_enabled=True,
            us_open_max_leverage=Decimal("1.00"),
        )
    )
    strat = Dual_Mode_Regime_Router(
        feed,
        symbol=SYMBOL,
        eval_start_ts=w_ls.eval_start_ts,
        eval_end_decision_ts=w_ls.eval_end_decision_ts,
        execution_guard=guard,
        exchange_stop_loss=True,
    )
    res = engine.run(strat, {SYMBOL: window_bars})
    assert len(res.round_trips) > 0
    assert len(strat.audit_log) > 0
    assert float(res.metrics.total_return_pct) > 0.0
