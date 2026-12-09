# -*- coding: utf-8 -*-
"""Unit tests for v3.2 DynamicLeverageController & small-cap TP collapse."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import math
from typing import List

import pytest

from exexec.models import MarketPrecision, Side
from routing.dynamic_leverage import (
    DrawdownBrakeTier,
    DynamicLeverageConfig,
    DynamicLeverageController,
    resolve_small_cap_tp_legs,
)
from strategies.macro_regime_gate import DailyBar


def _ts_utc(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _make_daily_bars(n: int = 40, start: date = date(2025, 1, 1), daily_step: float = 0.02) -> List[DailyBar]:
    bars: List[DailyBar] = []
    px = 30.0
    for i in range(n):
        d = start + timedelta(days=i)
        mult = (1.0 + daily_step) if (i % 2 == 0) else (1.0 - daily_step * 0.9)
        px = max(1.0, px * mult)
        bars.append(
            DailyBar(
                bar_date=d,
                open=px * 0.99,
                high=px * 1.02,
                low=px * 0.98,
                close=px,
                volume=1_000_000.0,
            )
        )
    return bars


def _soxl_precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
        min_amount=Decimal("0.01"),
    )


def test_frozen_prior_defaults_and_survival_cap() -> None:
    cfg = DynamicLeverageConfig()
    assert cfg.enable_vol_targeting is False
    assert cfg.vol_lookback_days == 20
    assert cfg.target_annual_vol == 0.90
    assert cfg.vol_mult_min == 0.50
    assert cfg.vol_mult_max == 1.00
    assert cfg.dd_caution_enter_pct == 28.0
    assert cfg.dd_caution_exit_pct == 22.0
    assert cfg.dd_caution_mult == 0.75
    assert cfg.dd_defensive_enter_pct == 35.0
    assert cfg.dd_defensive_exit_pct == 29.0
    assert cfg.dd_defensive_mult == 0.50
    assert cfg.dd_soft_halt_enter_pct == 42.0
    assert cfg.dd_soft_halt_exit_pct == 36.0
    assert cfg.dd_soft_halt_mult == 0.25
    assert cfg.max_strategy_leverage == 3.00
    assert cfg.max_gross_leverage == 3.00
    assert cfg.min_effective_leverage == 0.0
    assert cfg.single_day_shock_pct == 0.25
    assert cfg.mmr == 0.025
    assert cfg.liq_fee_rate == 0.005
    assert cfg.survival_equity_buffer == 0.15
    assert cfg.max_alloc_stop_risk_pct == 0.12
    assert cfg.small_cap_min_notional == 10.00
    assert cfg.tp_split_min_leg_buffer == 1.20
    # (1 - 0.15) / (0.25 + 0.025 + 0.005) = 0.85 / 0.28 = 3.0357...
    assert math.isclose(cfg.survival_leverage_cap(), 0.85 / 0.28, rel_tol=1e-6)


def test_strict_causality_zero_lookahead_vol() -> None:
    bars_a = _make_daily_bars(40, daily_step=0.05)
    bars_b = list(bars_a)
    # Perturb future bars after day 25 wildly
    for i in range(26, 40):
        b = bars_b[i]
        bars_b[i] = DailyBar(
            bar_date=b.bar_date,
            open=b.open,
            high=b.high * 5.0,
            low=b.low * 0.2,
            close=b.close * (3.0 if i % 2 == 0 else 0.3),
            volume=b.volume,
        )

    as_of = _ts_utc(2025, 1, 26, 12)  # day index 24 (Jan 25) is closed; Jan 26 is NOT closed yet
    c_a = DynamicLeverageController(bars_a, initial_peak_equity=1000.0)
    c_b = DynamicLeverageController(bars_b, initial_peak_equity=1000.0)

    d_a = c_a.evaluate(as_of, total_equity=1000.0)
    d_b = c_b.evaluate(as_of, total_equity=1000.0)

    assert d_a.realized_annual_vol is not None
    assert d_a.realized_annual_vol == d_b.realized_annual_vol
    assert d_a.vol_multiplier == d_b.vol_multiplier


def test_vol_multiplier_clamping() -> None:
    # Default enable_vol_targeting=False -> vol_multiplier stays 1.0 even under extreme vol,
    # while realized_annual_vol observation is still computed.
    hi_vol_bars = _make_daily_bars(30, daily_step=0.20)
    c_hi_default = DynamicLeverageController(hi_vol_bars, initial_peak_equity=1000.0)
    d_hi_default = c_hi_default.evaluate(_ts_utc(2025, 2, 5), total_equity=1000.0)
    assert d_hi_default.realized_annual_vol is not None
    assert d_hi_default.vol_multiplier == 1.0

    # Opt-in enable_vol_targeting=True -> low vol clamped at 1.00, extreme high vol clamped at 0.50
    vt_cfg = DynamicLeverageConfig(enable_vol_targeting=True)
    low_vol_bars = _make_daily_bars(30, daily_step=0.002)
    c_low = DynamicLeverageController(low_vol_bars, config=vt_cfg, initial_peak_equity=1000.0)
    d_low = c_low.evaluate(_ts_utc(2025, 2, 5), total_equity=1000.0)
    assert d_low.vol_multiplier == 1.0

    c_hi = DynamicLeverageController(hi_vol_bars, config=vt_cfg, initial_peak_equity=1000.0)
    d_hi = c_hi.evaluate(_ts_utc(2025, 2, 5), total_equity=1000.0)
    assert d_hi.vol_multiplier == 0.50


def test_drawdown_hysteresis_tiers_and_recovery() -> None:
    bars = _make_daily_bars(30, daily_step=0.005)
    ctrl = DynamicLeverageController(bars, initial_peak_equity=1000.0)
    ts = _ts_utc(2025, 2, 5)

    # Normal
    d0 = ctrl.evaluate(ts, total_equity=1000.0)
    assert d0.dd_tier == DrawdownBrakeTier.NORMAL
    assert d0.dd_multiplier == 1.0

    # Enter CAUTION at 28% DD (720)
    d1 = ctrl.evaluate(ts, total_equity=720.0)
    assert d1.dd_tier == DrawdownBrakeTier.CAUTION
    assert d1.dd_multiplier == 0.75

    # Hysteresis: 24% DD (760) stays CAUTION (must recover <= 22%)
    d2 = ctrl.evaluate(ts, total_equity=760.0)
    assert d2.dd_tier == DrawdownBrakeTier.CAUTION

    # Recover to NORMAL at 22% DD (780)
    d3 = ctrl.evaluate(ts, total_equity=780.0)
    assert d3.dd_tier == DrawdownBrakeTier.NORMAL

    # Jump to DEFENSIVE at 35% DD (650)
    d4 = ctrl.evaluate(ts, total_equity=650.0)
    assert d4.dd_tier == DrawdownBrakeTier.DEFENSIVE
    assert d4.dd_multiplier == 0.50

    # Stay DEFENSIVE at 30% DD (700) (must recover <= 29%)
    d5 = ctrl.evaluate(ts, total_equity=700.0)
    assert d5.dd_tier == DrawdownBrakeTier.DEFENSIVE

    # Jump to SOFT_HALT tier at 42% DD (580) -> OPT_Base 0.25x non-zero recovery floor
    d6 = ctrl.evaluate(ts, total_equity=580.0)
    assert d6.dd_tier == DrawdownBrakeTier.SOFT_HALT
    assert d6.soft_halt is False
    assert d6.dd_multiplier == 0.25
    assert math.isclose(d6.leverage_multiplier, 0.25, rel_tol=1e-6)

    # Backward compatibility: explicit dd_soft_halt_mult=0.0 still engages hard soft_halt
    ctrl_zero = DynamicLeverageController(
        bars,
        config=DynamicLeverageConfig(dd_soft_halt_mult=0.0),
        initial_peak_equity=1000.0,
    )
    dz = ctrl_zero.evaluate(ts, total_equity=580.0)
    assert dz.dd_tier == DrawdownBrakeTier.SOFT_HALT
    assert dz.soft_halt is True
    assert dz.leverage_multiplier == 0.0

    # Stay SOFT_HALT at 38% DD (620) with 0.25x recovery floor (non-deadlock)
    d7 = ctrl.evaluate(ts, total_equity=620.0)
    assert d7.dd_tier == DrawdownBrakeTier.SOFT_HALT
    assert d7.soft_halt is False
    assert d7.dd_multiplier == 0.25

    # Exit SOFT_HALT at 36% DD (640) -> DEFENSIVE
    d8 = ctrl.evaluate(ts, total_equity=640.0)
    assert d8.dd_tier == DrawdownBrakeTier.DEFENSIVE
    assert d8.soft_halt is False


def test_cap_entry_sizing_caps_and_small_cap_tp_collapse() -> None:
    bars = _make_daily_bars(30, daily_step=0.005)
    ctrl = DynamicLeverageController(bars, initial_peak_equity=1000.0)
    prec = _soxl_precision()
    dec = ctrl.evaluate(_ts_utc(2025, 2, 5), total_equity=1000.0, gross_notional_open=0.0)

    # 1. Strategy cap 2.00x and stop-risk cap (10% stop -> max 1.20x)
    plan_stop_cap = ctrl.cap_entry_sizing(
        decision=dec,
        side=Side.BUY,
        entry_price=Decimal("40.00"),
        hard_sl=Decimal("36.00"),  # 10% stop -> 0.12 / 0.10 = 1.20x
        allocated_equity=Decimal("500.00"),
        requested_leverage=Decimal("2.85"),
        precision=prec,
        tp1_price=Decimal("44.00"),
        tp2_price=Decimal("48.00"),
        tp1_frac=Decimal("0.5"),
    )
    assert plan_stop_cap.accepted is True
    assert plan_stop_cap.effective_leverage <= 1.2001
    assert plan_stop_cap.collapse_tp_to_single_leg is False

    # 2. Micro notional (~11 USDT) -> accepted >= 10 USDT, but TP split (5.5 USDT < 5 * 1.2 = 6.0) collapses!
    plan_collapse = ctrl.cap_entry_sizing(
        decision=dec,
        side=Side.BUY,
        entry_price=Decimal("11.00"),
        hard_sl=Decimal("10.50"),
        allocated_equity=Decimal("11.50"),
        requested_leverage=Decimal("1.00"),
        precision=prec,
        tp1_price=Decimal("12.00"),
        tp2_price=Decimal("13.00"),
        tp1_frac=Decimal("0.5"),
    )
    assert plan_collapse.accepted is True
    assert plan_collapse.collapse_tp_to_single_leg is True
    assert plan_collapse.tp1_price is None
    assert plan_collapse.tp2_price == Decimal("13.00")
    assert plan_collapse.tp1_frac == Decimal("0")

    # 3. Direct helper check for resolve_small_cap_tp_legs
    collapsed, tp1, tp2, frac = resolve_small_cap_tp_legs(
        qty=Decimal("1.00"),
        entry_price=Decimal("10.00"),
        side=Side.BUY,
        tp1_price=Decimal("11.00"),
        tp2_price=Decimal("12.00"),
        tp1_frac=Decimal("0.5"),
        precision=prec,
    )
    assert collapsed is True
    assert tp1 is None and tp2 == Decimal("12.00") and frac == Decimal("0")


def test_state_dict_persistence_round_trip() -> None:
    bars = _make_daily_bars(30, daily_step=0.005)
    c1 = DynamicLeverageController(bars, initial_peak_equity=2000.0)
    c1.evaluate(_ts_utc(2025, 2, 5), total_equity=1300.0)  # 35% DD -> DEFENSIVE
    state = c1.to_state_dict()

    c2 = DynamicLeverageController(bars)
    c2.load_state_dict(state)
    assert c2.peak_equity == 2000.0
    assert c2.dd_tier == DrawdownBrakeTier.DEFENSIVE
