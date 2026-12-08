# -*- coding: utf-8 -*-
"""Unit tests for UnifiedMarginLedger: E_drain formula, MMR liquidation, and 8h funding."""

from __future__ import annotations

import pytest

from execution.margin_ledger import UnifiedMarginLedger
from routing.types import FundingProfile, StrategyLifecycle


def test_e_drain_exact_formula_profit_and_loss() -> None:
    """E_drain = sum(|q|*P/L + max(0, -U)) must reserve IM + loss buffer accurately."""
    ledger = UnifiedMarginLedger(
        initial_cash=10_000.0,
        account_leverage=5.0,
        taker_fee_rate=0.0,
    )
    # RBOT opens long 100 units @ 50.0 (notional 5000, L=5)
    ledger.execute_trade("RBOT", 100.0, 50.0, leverage=5.0)
    # DMRR opens short 50 units @ 50.0 (notional 2500, L=5)
    ledger.execute_trade("DMRR", -50.0, 50.0, leverage=5.0)

    ledger.set_lifecycle("RBOT", StrategyLifecycle.DRAINING)
    ledger.set_lifecycle("DMRR", StrategyLifecycle.DRAINING)
    ledger.set_lifecycle("BBSS", StrategyLifecycle.ACTIVE)

    # Mark moves to 45.0:
    # RBOT: U = 100 * (45 - 50) = -500 (loss!), IM = 100 * 45 / 5 = 900 -> 900 + 500 = 1400
    # DMRR: U = -50 * (45 - 50) = +250 (profit -> loss_buf=0), IM = 50 * 45 / 5 = 450 -> 450 + 0 = 450
    # Total E_drain = 1850
    mark = 45.0
    e_drain = ledger.compute_e_drain(mark)
    assert e_drain == pytest.approx(1850.0, abs=1e-9)

    # Total equity = 10000 - 500 + 250 = 9750; E_avail = 9750 - 1850 = 7900
    assert ledger.total_equity(mark) == pytest.approx(9750.0, abs=1e-9)
    assert ledger.available_equity_for_active(mark) == pytest.approx(7900.0, abs=1e-9)


def test_mmr_account_level_liquidation_and_fee() -> None:
    """When E_t <= MM_t (MMR=0.025), all positions liquidate and liq_fee_rate=0.005 is charged."""
    ledger = UnifiedMarginLedger(
        initial_cash=1_000.0,
        account_leverage=5.0,
        mmr=0.025,
        liq_fee_rate=0.005,
        taker_fee_rate=0.0,
    )
    # Open long 100 units @ 40.0 (notional = 4000, 4x leverage)
    ledger.execute_trade("RBOT", 100.0, 40.0, leverage=5.0)

    # At mark = 32.0: U = -800, E = 200, MM = 100 * 32 * 0.025 = 80 -> safe
    assert ledger.check_and_liquidate(ts_ms=1000, mark_price=32.0) is False
    assert ledger.liquidation_count == 0

    # At mark = 30.5: U = -950, E = 50, MM = 100 * 30.5 * 0.025 = 76.25 -> E <= MM -> LIQUIDATE!
    assert ledger.check_and_liquidate(ts_ms=2000, mark_price=30.5) is True
    assert ledger.liquidation_count == 1
    assert not ledger.get_position("RBOT").is_open
    # Realized equity before liq_fee = 50.0; liq_fee = 3050 * 0.005 = 15.25 -> cash = 34.75
    assert ledger.cash == pytest.approx(34.75, abs=1e-9)
    assert ledger.liquidations[0].liquidation_fee == pytest.approx(15.25, abs=1e-9)


def test_8h_funding_direction_standard_and_extreme_neg_bear() -> None:
    """Verify funding direction: positive rate -> longs pay / shorts receive; negative -> longs receive / shorts pay."""
    # 1. STANDARD profile
    led_std = UnifiedMarginLedger(
        initial_cash=10_000.0,
        taker_fee_rate=0.0,
        funding_profile=FundingProfile.STANDARD,
    )
    led_std.execute_trade("RBOT", 100.0, 100.0)  # +10,000 long notional
    # Non-bear (+0.01% = +0.0001): long PAYS 1.0 USDT
    pay_non_bear = led_std.settle_funding(0, 100.0, is_bear=False)
    assert pay_non_bear == pytest.approx(-1.0, abs=1e-9)
    # Bear (-0.01% = -0.0001): long RECEIVES 1.0 USDT
    pay_bear = led_std.settle_funding(0, 100.0, is_bear=True)
    assert pay_bear == pytest.approx(1.0, abs=1e-9)

    # 2. EXTREME_NEG_BEAR profile on short BBSS
    led_ext = UnifiedMarginLedger(
        initial_cash=10_000.0,
        taker_fee_rate=0.0,
        funding_profile=FundingProfile.EXTREME_NEG_BEAR,
    )
    led_ext.execute_trade("BBSS", -100.0, 100.0)  # -10,000 short notional
    # Bear (-0.05% = -0.0005): short PAYS 5.0 USDT
    pay_short_bear = led_ext.settle_funding(0, 100.0, is_bear=True)
    assert pay_short_bear == pytest.approx(-5.0, abs=1e-9)
    assert led_ext.cash == pytest.approx(9995.0, abs=1e-9)
    # Non-bear (+0.01% = +0.0001): short RECEIVES 1.0 USDT
    pay_short_non_bear = led_ext.settle_funding(0, 100.0, is_bear=False)
    assert pay_short_non_bear == pytest.approx(1.0, abs=1e-9)


def test_flip_trade_splits_close_and_open_fees() -> None:
    """P2-2: Flipping from +100 to -50 (dq=-150) must split fee 2/3 to closed leg and 1/3 to new leg."""
    ledger = UnifiedMarginLedger(
        initial_cash=10_000.0,
        taker_fee_rate=0.001,  # 10bp for clean arithmetic
    )
    # Open long 100 @ 100.0 -> notional 10,000 -> open fee = 10.0
    ledger.execute_trade("RBOT", 100.0, 100.0, ts=1000)
    # Flip with dq = -150 @ 110.0 -> notional 16,500 -> total fee = 16.5
    # close_mag = 100 -> close_fee = 16.5 * (100/150) = 11.0; open_fee = 5.5
    # realized PnL = 100 * (110 - 100) = +1000.0
    # closed round trip net_pnl = 1000.0 - (10.0 + 11.0) = 979.0
    ledger.execute_trade("RBOT", -150.0, 110.0, ts=2000)

    assert len(ledger.round_trips) == 1
    assert ledger.round_trips[0].net_pnl == pytest.approx(979.0, abs=1e-9)
    pos = ledger.get_position("RBOT")
    assert pos.qty == pytest.approx(-50.0, abs=1e-9)
    assert pos.fees_accum == pytest.approx(5.5, abs=1e-9)
