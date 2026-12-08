# -*- coding: utf-8 -*-
"""exbot TradeIntent 与 RiskGuard 离线单元测试。"""

from __future__ import annotations

from decimal import Decimal

import pytest

from exbot import (
    AccountRiskPolicy,
    ExecutionMode,
    RiskCheckContext,
    RiskGuard,
    TradeDirection,
    TradeIntent,
)
from exexec.models import MarginMode, MarketPrecision


def _btc_precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.0001"),
        price_tick=Decimal("0.1"),
        min_notional=Decimal("10"),
        min_amount=Decimal("0.0001"),
    )


def _sample_long_raw() -> dict:
    return {
        "intent_id": "btc-rebound-001",
        "exchange": "okx",
        "symbol": "BTC/USDT",
        "market_type": "spot",
        "direction": "long",
        "execution_mode": "bracket",
        "entry_price": "90000",
        "stop_loss": "88000",
        "take_profits": [
            {"price": "93000", "ratio": "0.5"},
            {"price": "96000", "ratio": "0.5"},
        ],
        "risk_budget_quote": "100",
        "max_notional_quote": "5000",
        "thesis": "4h EMA20 回踩企稳，风险回报比 2:1",
        "macro_regime": "risk_on",
        "dry_run": True,
    }


def test_intent_from_dict_and_roundtrip() -> None:
    intent = TradeIntent.from_dict(_sample_long_raw())
    assert intent.market_type == MarginMode.SPOT
    assert intent.direction == TradeDirection.LONG
    assert intent.execution_mode == ExecutionMode.BRACKET
    assert intent.dry_run is True

    roundtrip = TradeIntent.from_dict(intent.to_dict())
    assert roundtrip == intent


def test_intent_rejects_float_and_bad_geometry() -> None:
    bad_float = _sample_long_raw()
    bad_float["stop_loss"] = 88000.5
    with pytest.raises(TypeError, match="float"):
        TradeIntent.from_dict(bad_float)

    bad_sl = _sample_long_raw()
    bad_sl["stop_loss"] = "90500"
    with pytest.raises(ValueError, match="必须低于入场价"):
        TradeIntent.from_dict(bad_sl)

    bad_spot_short = _sample_long_raw()
    bad_spot_short["direction"] = "short"
    with pytest.raises(ValueError, match="现货市场不支持做空"):
        TradeIntent.from_dict(bad_spot_short)

    bad_tp_sum = _sample_long_raw()
    bad_tp_sum["take_profits"] = [
        {"price": "92000", "ratio": "0.6"},
        {"price": "95000", "ratio": "0.5"},
    ]
    with pytest.raises(ValueError, match="分批止盈比例之和"):
        TradeIntent.from_dict(bad_tp_sum)


def test_risk_guard_sizes_position_by_risk_budget_and_caps_notional() -> None:
    intent = TradeIntent.from_dict(_sample_long_raw())
    # stop_distance = 90000 - 88000 = 2000; risk_budget = 100 -> 0.05 BTC (notional 4500 <= 5000)
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("200"),
        max_daily_loss_quote=Decimal("500"),
        max_open_positions=3,
    )
    guard = RiskGuard(policy)
    ctx = RiskCheckContext(
        daily_realized_pnl=Decimal("0"),
        open_positions_count=1,
        market_precision=_btc_precision(),
        reference_price=Decimal("90050"),
    )
    res = guard.validate(intent, ctx)
    assert res.approved is True
    assert res.suggested_qty == Decimal("0.0500")
    assert res.estimated_notional == Decimal("4500.0000")
    assert res.estimated_max_loss == Decimal("100.0000")

    # 若名义额上限收紧到 2700，则仓位应被 cap 到 0.03 BTC
    tight_raw = _sample_long_raw()
    tight_raw["max_notional_quote"] = "2700"
    res_capped = guard.validate(TradeIntent.from_dict(tight_raw), ctx)
    assert res_capped.approved is True
    assert res_capped.suggested_qty == Decimal("0.0300")


def test_risk_guard_blocks_circuit_breakers_and_live_gate() -> None:
    raw = _sample_long_raw()
    raw["dry_run"] = False
    live_intent = TradeIntent.from_dict(raw)

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("200"),
        max_daily_loss_quote=Decimal("300"),
        max_open_positions=2,
        allow_live=False,
    )
    guard = RiskGuard(policy)
    ctx = RiskCheckContext(
        daily_realized_pnl=Decimal("-300"),
        open_positions_count=2,
        market_precision=_btc_precision(),
        reference_price=Decimal("90000"),
    )
    res = guard.validate(live_intent, ctx)
    assert res.approved is False
    assert res.suggested_qty == Decimal("0")
    assert len(res.reasons) == 3
    assert any("allow_live" in r for r in res.reasons)
    assert any("日内亏损熔断" in r for r in res.reasons)
    assert any("最大同时持仓数" in r for r in res.reasons)


def test_risk_guard_effective_leverage_scaling_and_us_open_cap() -> None:
    from exbot import ExecutionGuard, ExecutionGuardConfig, et_to_utc_ms

    raw = {
        "intent_id": "btc-lev-scale-001",
        "exchange": "binance",
        "symbol": "BTC/USDT:USDT",
        "market_type": "cross",
        "direction": "long",
        "execution_mode": "bracket",
        "entry_price": "50000",
        "stop_loss": "49000",
        "take_profits": [{"price": "52000", "ratio": "1"}],
        "risk_budget_quote": "200",
        "max_notional_quote": "10000",
        "leverage": "3",
        "dry_run": True,
    }
    intent = TradeIntent.from_dict(raw)
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1000"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
    )
    guard = RiskGuard(policy, execution_guard=ExecutionGuard(ExecutionGuardConfig()))
    prec = _btc_precision()

    # 1. Outside US open (12:00 ET): 3x leverage * 1000 margin = 3000 max notional -> 0.06 BTC
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    res_mid = guard.validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=prec,
            reference_price=Decimal("50000"),
            ts_ms=ts_mid,
            available_margin_quote=Decimal("1000"),
        ),
    )
    assert res_mid.approved is True
    assert res_mid.us_open_capped is False
    assert res_mid.effective_leverage == Decimal("3")
    assert res_mid.suggested_qty == Decimal("0.0600")

    # 2. During US open (09:30 ET): capped to 1.00x * 1000 margin = 1000 max notional -> 0.02 BTC
    ts_open = et_to_utc_ms(2026, 7, 20, 9, 30)
    res_open = guard.validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=prec,
            reference_price=Decimal("50000"),
            ts_ms=ts_open,
            available_margin_quote=Decimal("1000"),
        ),
    )
    assert res_open.approved is True
    assert res_open.us_open_capped is True
    assert res_open.effective_leverage == Decimal("1.00")
    assert res_open.suggested_qty == Decimal("0.0200")

    # 3. Zero available margin -> rejected
    res_zero = guard.validate(
        intent,
        RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=prec,
            reference_price=Decimal("50000"),
            ts_ms=ts_mid,
            available_margin_quote=Decimal("0"),
        ),
    )
    assert res_zero.approved is False
    assert res_zero.suggested_qty == Decimal("0")


def test_risk_guard_enforces_macro_regime_leverage_caps() -> None:
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("200"),
        max_daily_loss_quote=Decimal("500"),
        max_open_positions=2,
        max_leverage=Decimal("3"),
    )
    guard = RiskGuard(policy)
    prec = MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )

    def _ctx() -> RiskCheckContext:
        return RiskCheckContext(
            daily_realized_pnl=Decimal("0"),
            open_positions_count=0,
            market_precision=prec,
            reference_price=Decimal("30.00"),
            available_margin_quote=Decimal("20.00"),
        )

    # 1. risk_off_systemic caps LONG to 1.00x (20 USDT * 1.00 = 20 USDT max notional)
    long_sys = TradeIntent(
        intent_id="mr-long-sys",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("28.00"),
        risk_budget_quote=Decimal("10"),
        max_notional_quote=Decimal("60"),
        leverage=Decimal("3"),
        macro_regime="risk_off_systemic",
    )
    r1 = guard.validate(long_sys, _ctx())
    assert r1.approved is True
    assert r1.macro_regime_capped is True
    assert r1.effective_leverage == Decimal("1.00")
    assert r1.estimated_notional <= Decimal("20.00")

    # 2. liquidity_squeeze caps SHORT to 1.75x (20 USDT * 1.75 = 35 USDT max notional)
    short_liq = TradeIntent(
        intent_id="mr-short-liq",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.SHORT,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("32.00"),
        risk_budget_quote=Decimal("10"),
        max_notional_quote=Decimal("60"),
        leverage=Decimal("3"),
        macro_regime="liquidity_squeeze",
    )
    r2 = guard.validate(short_liq, _ctx())
    assert r2.approved is True
    assert r2.macro_regime_capped is True
    assert r2.effective_leverage == Decimal("1.75")
    assert r2.estimated_notional <= Decimal("35.00")

    # 3. risk_on caps SHORT to 1.25x, leaves LONG uncapped (3x)
    short_on = TradeIntent(
        intent_id="mr-short-on",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.SHORT,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("32.00"),
        risk_budget_quote=Decimal("10"),
        max_notional_quote=Decimal("60"),
        leverage=Decimal("3"),
        macro_regime="risk_on",
    )
    r3 = guard.validate(short_on, _ctx())
    assert r3.approved is True
    assert r3.macro_regime_capped is True
    assert r3.effective_leverage == Decimal("1.25")

    long_on = TradeIntent(
        intent_id="mr-long-on",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("28.00"),
        risk_budget_quote=Decimal("10"),
        max_notional_quote=Decimal("60"),
        leverage=Decimal("3"),
        macro_regime="risk_on",
    )
    r4 = guard.validate(long_on, _ctx())
    assert r4.approved is True
    assert r4.macro_regime_capped is False
    assert r4.effective_leverage == Decimal("3")


def test_intent_invalidation_and_max_hold_roundtrip_and_validation() -> None:
    raw = _sample_long_raw()
    raw["max_hold_ms"] = 3_600_000
    raw["invalidation_price_low"] = "87000"
    raw["invalidation_price_high"] = "98000"
    raw["invalidation_max_atr"] = "2500"

    intent = TradeIntent.from_dict(raw)
    assert intent.max_hold_ms == 3_600_000
    assert intent.invalidation_price_low == Decimal("87000")
    assert intent.invalidation_price_high == Decimal("98000")
    assert intent.invalidation_max_atr == Decimal("2500")
    assert TradeIntent.from_dict(intent.to_dict()) == intent

    for field_name in ("invalidation_price_low", "invalidation_price_high", "invalidation_max_atr"):
        bad_f = dict(raw)
        bad_f[field_name] = 100.5
        with pytest.raises(TypeError, match="float"):
            TradeIntent.from_dict(bad_f)

        bad_neg = dict(raw)
        bad_neg[field_name] = "0"
        with pytest.raises(ValueError, match="必须 > 0"):
            TradeIntent.from_dict(bad_neg)

    bad_bounds = dict(raw)
    bad_bounds["invalidation_price_low"] = "98000"
    bad_bounds["invalidation_price_high"] = "97000"
    with pytest.raises(ValueError, match="必须低于"):
        TradeIntent.from_dict(bad_bounds)

    bad_hold_bool = dict(raw)
    bad_hold_bool["max_hold_ms"] = True
    with pytest.raises(TypeError, match="max_hold_ms"):
        TradeIntent.from_dict(bad_hold_bool)

    bad_hold_zero = dict(raw)
    bad_hold_zero["max_hold_ms"] = 0
    with pytest.raises(ValueError, match="max_hold_ms 必须 > 0"):
        TradeIntent.from_dict(bad_hold_zero)

    with pytest.raises(TypeError, match="max_hold_ms"):
        TradeIntent(
            intent_id="hold-bool-direct",
            exchange="binance",
            symbol="BTC/USDT:USDT",
            market_type=MarginMode.CROSS,
            direction=TradeDirection.LONG,
            execution_mode=ExecutionMode.BRACKET,
            entry_price=Decimal("90000"),
            stop_loss=Decimal("88000"),
            risk_budget_quote=Decimal("100"),
            max_notional_quote=Decimal("1000"),
            max_hold_ms=True,  # type: ignore[arg-type]
        )


def test_cli_load_policy_parses_max_single_risk_pct(tmp_path) -> None:
    from exbot.cli import _load_policy

    p = tmp_path / "policy_live.yaml"
    p.write_text(
        'max_single_risk_quote: "500.00"\n'
        'max_single_risk_pct: "0.15"\n'
        'max_daily_loss_quote: "30.00"\n'
        'max_open_positions: 1\n'
        'max_leverage: "2.3"\n'
        'allow_live: true\n'
        'kill_switch: false\n',
        encoding="utf-8",
    )
    policy = _load_policy(str(p))
    assert policy.max_single_risk_quote == Decimal("500.00")
    assert policy.max_single_risk_pct == Decimal("0.15")
    assert policy.max_leverage == Decimal("2.3")
    assert policy.effective_single_risk_quote(Decimal("100")) == Decimal("15.00")
    assert policy.effective_single_risk_quote(Decimal("500")) == Decimal("75.00")


def test_us_open_leverage_cap_enforces_equity_quote_cap_when_quota_below_balance() -> None:
    # 2026-11-16 14:35:00 UTC = 09:35:00 EST (US market open -> 1.0x leverage cap)
    us_open_ms = 1_794_839_700_000
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("20"),
        max_daily_loss_quote=Decimal("50"),
        max_open_positions=2,
        max_leverage=Decimal("2.5"),
        allow_live=False,
    )
    from exbot.guards import ExecutionGuard
    guard = RiskGuard(policy, execution_guard=ExecutionGuard())
    intent = TradeIntent(
        intent_id="us-open-quota-cap",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("20.00"),
        stop_loss=Decimal("18.00"),
        risk_budget_quote=Decimal("15"),
        max_notional_quote=Decimal("230"),  # pre-cap 2.3x on 100U quota
        leverage=Decimal("2.3"),
        dry_run=True,
    )
    from exbot.risk import RiskCheckContext
    ctx = RiskCheckContext(
        reference_price=Decimal("20.00"),
        market_precision=MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            min_amount=Decimal("0.01"),
        ),
        open_positions_count=0,
        daily_realized_pnl=Decimal("0"),
        available_margin_quote=Decimal("500"),  # account balance > 100U strategy quota
        equity_quote=Decimal("100"),
        ts_ms=us_open_ms,
    )
    res = guard.validate(intent, ctx)
    assert res.approved is True
    assert res.us_open_capped is True
    assert res.effective_leverage == Decimal("1.0")
    assert res.estimated_notional is not None
    assert res.estimated_notional <= Decimal("100")
