# -*- coding: utf-8 -*-
"""Wave 3 Track 3 (SC + Guards + Portfolio + AssetProfile) P2 hardening regression tests.

Covers:
  1. AUD-SC-P2-01: StrategyScanner._resolve_equity fail-closed when balance_fn <= 0
  2. AUD-SC-P2-02: StrategyScanner._build_intent_from_plan fail-closed when max_notional <= 0
  3. AUD-SC-P2-03: StrategyScanner SOFT_HALT alert deduplication & throttling when dd_soft_halt_mult > 0
  4. AUD-SC-P2-04: guards.py 2026-12 PPI/PCE dates + one-shot WARNING when events_exhausted()
  5. AUD-SC-P2-05: PortfolioRiskAllocator cross-weight feasibility check + idempotent record_sleeve_daily_pnl
  6. AUD-SC-P2-06: AssetProfile.__post_init__ validation for mmr, liq_fee_rate, us_open_max_leverage
"""

from __future__ import annotations

import asyncio
import logging
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from exbacktest.models import Bar
from exbot.asset_profile import AssetProfile
from exbot.guards import (
    DEFAULT_MACRO_EVENTS_2026,
    ExecutionGuard,
    ExecutionGuardConfig,
    MacroEvent,
    et_to_utc_ms,
)
from exbot.intent import ExecutionMode, TradeIntent
from exbot.risk import AccountRiskPolicy
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exexec.models import Balance, MarketPrecision, Side
from routing.portfolio_allocator import PortfolioRiskAllocator, PortfolioRiskAllocatorConfig


def _make_precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.001"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.001"),
    )


def _make_ohlcv_rows(tf: str, count: int, end_closed_ms: int) -> List[List[Any]]:
    tf_ms_map = {"30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000}
    step = tf_ms_map[tf]
    last_open = (end_closed_ms // step) * step - step
    start = last_open - (count - 1) * step
    rows: List[List[Any]] = []
    for i in range(count):
        ts = start + i * step
        px = 100.0 + 0.05 * i
        rows.append([ts, px, px + 1.0, px - 1.0, px + 0.2, 1000.0, 500.0])
    return rows


# --------------------------------------------------------------------------- #
# 1. AUD-SC-P2-01: balance_fn <= 0 fail-closed (no backend.fetch_balance fallback)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("live_flag", [False, True])
@pytest.mark.parametrize("bad_val", [Decimal("0"), Decimal("-25.5"), 0, -1])
def test_aud_sc_p2_01_balance_fn_non_positive_fail_closed(live_flag: bool, bad_val: Any) -> None:
    fetch_called = False

    async def _fetch_balance(ccy: str) -> Dict[str, Balance]:
        nonlocal fetch_called
        fetch_called = True
        return {ccy: Balance(currency=ccy, free=Decimal("9999"), total=Decimal("9999"))}

    runner = SimpleNamespace(backend=SimpleNamespace(fetch_balance=_fetch_balance))
    cfg = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="BTC/USDT:USDT",
        live=live_flag,
        kline_limit=60,
        equity_fallback=Decimal("500"),
    )
    scanner = StrategyScanner(cfg, balance_fn=lambda _ccy: bad_val)
    eq = asyncio.run(scanner._resolve_equity(runner))
    assert eq == Decimal("0")
    assert fetch_called is False


def test_aud_sc_p2_01_async_balance_fn_zero_fail_closed() -> None:
    fetch_called = False

    async def _fetch_balance(ccy: str) -> Dict[str, Balance]:
        nonlocal fetch_called
        fetch_called = True
        return {ccy: Balance(currency=ccy, free=Decimal("5000"), total=Decimal("5000"))}

    async def _async_bal(_ccy: str) -> Decimal:
        return Decimal("0")

    runner = SimpleNamespace(backend=SimpleNamespace(fetch_balance=_fetch_balance))
    cfg = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="BTC/USDT:USDT",
        live=True,
        kline_limit=60,
    )
    scanner = StrategyScanner(cfg, balance_fn=_async_bal)
    eq = asyncio.run(scanner._resolve_equity(runner))
    assert eq == Decimal("0")
    assert fetch_called is False


def test_aud_sc_p2_01_balance_fn_none_still_falls_back_to_backend() -> None:
    fetch_called = False

    async def _fetch_balance(ccy: str) -> Dict[str, Balance]:
        nonlocal fetch_called
        fetch_called = True
        return {ccy: Balance(currency=ccy, free=Decimal("1234"), total=Decimal("1234"))}

    runner = SimpleNamespace(backend=SimpleNamespace(fetch_balance=_fetch_balance))
    cfg = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="BTC/USDT:USDT",
        live=False,
        kline_limit=60,
    )
    scanner_returns_none = StrategyScanner(cfg, balance_fn=lambda _ccy: None)
    eq1 = asyncio.run(scanner_returns_none._resolve_equity(runner))
    assert fetch_called is True
    assert eq1 == Decimal("1234")

    fetch_called = False
    scanner_no_fn = StrategyScanner(cfg, balance_fn=None)
    eq2 = asyncio.run(scanner_no_fn._resolve_equity(runner))
    assert fetch_called is True
    assert eq2 == Decimal("1234")


# --------------------------------------------------------------------------- #
# 2. AUD-SC-P2-02: _build_intent_from_plan fail-closed when max_notional <= 0
# --------------------------------------------------------------------------- #


def test_aud_sc_p2_02_max_notional_non_positive_returns_none() -> None:
    cfg = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="BTC/USDT:USDT",
        kline_limit=60,
        execution_mode=ExecutionMode.BRACKET,
    )
    scanner = StrategyScanner(cfg)
    policy = AccountRiskPolicy(max_leverage=Decimal("3"), max_single_risk_quote=Decimal("20"), max_daily_loss_quote=Decimal("100"), max_open_positions=5)
    runner = SimpleNamespace(policy=policy)
    prec = _make_precision()
    bar = Bar(
        ts=1_760_000_000_000,
        open=Decimal("100"),
        high=Decimal("101"),
        low=Decimal("99"),
        close=Decimal("100"),
        volume=Decimal("1000"),
        symbol="BTC/USDT:USDT",
        timeframe="30m",
        closed=True,
    )
    plan = SimpleNamespace(
        side=Side.BUY,
        hard_sl=Decimal("95"),
        tp1_price=Decimal("105"),
        tp2_price=Decimal("110"),
        tp1_frac=Decimal("0.5"),
        sizing=SimpleNamespace(target_leverage=Decimal("2"), conviction_score=1.0, conviction_reasons=()),
        meta={},
    )

    # Zero equity -> max_notional == 0 -> must return None (NOT 30.00 USDT)
    intent_zero = scanner._build_intent_from_plan(
        intent_id="test-zero",
        plan=plan,
        entry_bar=bar,
        precision=prec,
        equity=Decimal("0"),
        runner=runner,
        now_ms=1_760_000_000_000,
    )
    assert intent_zero is None

    # Tiny notional_override that quantizes to 0.00 -> must return None
    intent_tiny = scanner._build_intent_from_plan(
        intent_id="test-tiny",
        plan=plan,
        entry_bar=bar,
        precision=prec,
        equity=Decimal("100"),
        runner=runner,
        now_ms=1_760_000_000_000,
        notional_override=Decimal("0.001"),
    )
    assert intent_tiny is None

    # Positive equity -> valid intent built normally
    intent_ok = scanner._build_intent_from_plan(
        intent_id="test-ok",
        plan=plan,
        entry_bar=bar,
        precision=prec,
        equity=Decimal("100"),
        runner=runner,
        now_ms=1_760_000_000_000,
    )
    assert isinstance(intent_ok, TradeIntent)
    assert intent_ok.max_notional_quote == Decimal("200.00")


# --------------------------------------------------------------------------- #
# 3. AUD-SC-P2-03: SOFT_HALT alert deduplication & throttling (dd_soft_halt_mult > 0)
# --------------------------------------------------------------------------- #


def test_aud_sc_p2_03_soft_halt_notify_dedup_and_reset() -> None:
    notifications: List[Dict[str, Any]] = []

    def _notify(event_type: str, title: str, details: Dict[str, Any]) -> None:
        if event_type == "soft_halt":
            notifications.append({"event_type": event_type, "title": title, "details": dict(details)})

    class _DummyStrat:
        def __init__(self, _feed: Any, **_kw: Any) -> None:
            pass

        def generate_entry(self, _ctx: Any, _bar: Any, _snap: Any) -> Any:
            return SimpleNamespace(
                side=Side.BUY,
                hard_sl=Decimal("95"),
                tp1_price=Decimal("106"),
                tp2_price=Decimal("112"),
                tp1_frac=Decimal("0.5"),
                sizing=SimpleNamespace(
                    target_leverage=Decimal("2.0"),
                    conviction_score=0.8,
                    conviction_reasons=("test",),
                ),
                meta={},
            )

    state = {"dd_tier": "SOFT_HALT", "soft_halt": False, "mult": 0.25}

    class _FakeLevController:
        def evaluate(self, _ts_ms: int, **_kw: Any) -> Any:
            return SimpleNamespace(
                dd_tier=SimpleNamespace(value=state["dd_tier"]),
                soft_halt=state["soft_halt"],
                drawdown_pct=28.0,
                leverage_multiplier=state["mult"],
                reason="test_dd",
            )

        def cap_entry_sizing(self, **_kw: Any) -> Any:
            return SimpleNamespace(
                accepted=False,
                reject_reason="sized_out_for_test",
                effective_leverage=0.25,
                notional=Decimal("10"),
                collapse_tp_to_single_leg=True,
            )

    cfg = StrategyScannerConfig(
        strategy_name="Dual_Mode_Regime_Router",
        symbol="BTC/USDT:USDT",
        kline_limit=60,
        scan_interval_sec=0.01,
        strategy_id="strat_sh",
    )
    base_ms = 1_760_000_000_000
    step_ms = 1_800_000  # 30m
    cur_now = {"ms": base_ms}

    scanner = StrategyScanner(
        cfg,
        ohlcv_fn=lambda sym, tf, lim: _make_ohlcv_rows(tf, min(lim, 80), cur_now["ms"]),
        balance_fn=lambda _ccy: Decimal("1000"),
        leverage_controller=_FakeLevController(),
        notify_fn=_notify,
    )
    scanner._factory = _DummyStrat
    scanner._soft_halt_notify_cooldown_ms = 6 * 3_600_000  # 6h

    policy = AccountRiskPolicy(max_leverage=Decimal("3"), max_single_risk_quote=Decimal("20"), max_daily_loss_quote=Decimal("100"), max_open_positions=5)
    runner = SimpleNamespace(
        config=SimpleNamespace(shadow_mode=True),
        policy=policy,
        store=SimpleNamespace(
            has_active_intent=lambda *_a, **_kw: False,
            get_intent=lambda *_a, **_kw: None,
            list_intents=lambda *_a, **_kw: [],
            list_non_terminal_intents=lambda *_a, **_kw: [],
            active_count=lambda *_a, **_kw: 0,
            daily_realized_pnl=lambda *_a, **_kw: Decimal("0"),
            total_realized_pnl=lambda *_a, **_kw: Decimal("0"),
        ),
        backend=SimpleNamespace(),
        precision_by_symbol={"BTC/USDT:USDT": _make_precision()},
        _last_mark_prices={},
    )

    async def _run_bar(offset_bars: int) -> None:
        cur_now["ms"] = base_ms + offset_bars * step_ms
        await scanner.scan_and_submit(runner, now_ms=cur_now["ms"])

    # Bar 0: first entry into SOFT_HALT (dd_soft_halt_mult=0.25, soft_halt=False) -> alerts once
    asyncio.run(_run_bar(0))
    assert len(notifications) == 1
    assert notifications[-1]["event_type"] == "soft_halt"

    # Bars 1 & 2 (30m & 60m later): still SOFT_HALT with same 0.25x -> MUST NOT spam
    asyncio.run(_run_bar(1))
    asyncio.run(_run_bar(2))
    assert len(notifications) == 1

    # Bar 3: worsens (mult drops 0.25 -> 0.10) -> alerts again
    state["mult"] = 0.10
    asyncio.run(_run_bar(3))
    assert len(notifications) == 2

    # Bar 4: same 0.10x within cooldown -> suppressed
    asyncio.run(_run_bar(4))
    assert len(notifications) == 2

    # Bar 16 (+6h after bar 3): cooldown expired -> alerts again
    asyncio.run(_run_bar(16))
    assert len(notifications) == 3

    # Bar 17: recovers to NORMAL -> resets state, no alert
    state["dd_tier"] = "NORMAL"
    state["mult"] = 1.0
    asyncio.run(_run_bar(17))
    assert len(notifications) == 3

    # Bar 18: re-enters SOFT_HALT -> alerts immediately
    state["dd_tier"] = "SOFT_HALT"
    state["mult"] = 0.25
    asyncio.run(_run_bar(18))
    assert len(notifications) == 4


# --------------------------------------------------------------------------- #
# 4. AUD-SC-P2-04: 2026-12 PPI/PCE dates + one-shot WARNING on events_exhausted
# --------------------------------------------------------------------------- #


def test_aud_sc_p2_04_dec_2026_ppi_and_pce_present_and_enforced() -> None:
    dec_ppi_ts = et_to_utc_ms(2026, 12, 15, 8, 30)
    dec_pce_ts = et_to_utc_ms(2026, 12, 23, 8, 30)

    ev_pairs = {(ev.name, ev.ts_ms) for ev in DEFAULT_MACRO_EVENTS_2026}
    assert ("PPI", dec_ppi_ts) in ev_pairs
    assert ("PCE", dec_pce_ts) in ev_pairs

    guard = ExecutionGuard()
    res_ppi = guard.evaluate(dec_ppi_ts)
    assert res_ppi.allow_entry is False
    assert res_ppi.macro_event == "PPI"

    res_pce = guard.evaluate(dec_pce_ts)
    assert res_pce.allow_entry is False
    assert res_pce.macro_event == "PCE"


def test_aud_sc_p2_04_events_exhausted_logs_single_warning(caplog: pytest.LogCaptureFixture) -> None:
    guard = ExecutionGuard(
        config=ExecutionGuardConfig(use_default_events=False),
        events=[MacroEvent("CPI", et_to_utc_ms(2026, 12, 10, 8, 30))],
    )
    future_ts = et_to_utc_ms(2028, 1, 1, 12, 0)
    assert guard.events_exhausted(future_ts) is True

    with caplog.at_level(logging.WARNING, logger="exbot.guards"):
        guard.evaluate(future_ts)
        guard.evaluate(future_ts + 3_600_000)
        guard.find_active_macro_event(future_ts + 7_200_000)

    warn_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING and "耗尽" in r.message]
    assert len(warn_msgs) == 1

    # Refreshing dynamic events with a newer event resets the warning flag
    caplog.clear()
    guard.set_dynamic_events([MacroEvent("CPI", et_to_utc_ms(2029, 1, 15, 8, 30))], fetched_ts_ms=future_ts)
    with caplog.at_level(logging.WARNING, logger="exbot.guards"):
        guard.evaluate(future_ts)
        assert len(caplog.records) == 0

        # Once past the new dynamic event, warns once again
        past_new = et_to_utc_ms(2030, 1, 1, 12, 0)
        guard.evaluate(past_new)
        guard.evaluate(past_new + 3_600_000)
    warn_msgs2 = [r.message for r in caplog.records if r.levelno == logging.WARNING and "耗尽" in r.message]
    assert len(warn_msgs2) == 1


# --------------------------------------------------------------------------- #
# 5. AUD-SC-P2-05: PortfolioRiskAllocator cross-weight feasibility + idempotent PnL
# --------------------------------------------------------------------------- #


def test_aud_sc_p2_05_cross_weight_feasibility_validation() -> None:
    # sum(min) > 1.0 -> infeasible
    with pytest.raises(ValueError, match="Infeasible weight bounds"):
        PortfolioRiskAllocatorConfig(
            btc_weight_min=0.60,
            btc_weight_max=0.80,
            eth_weight_min=0.50,
            eth_weight_max=0.70,
        )

    # sum(max) < 1.0 -> infeasible
    with pytest.raises(ValueError, match="Infeasible weight bounds"):
        PortfolioRiskAllocatorConfig(
            btc_weight_min=0.10,
            btc_weight_max=0.30,
            eth_weight_min=0.20,
            eth_weight_max=0.50,
        )

    # min > max -> invalid
    with pytest.raises(ValueError):
        PortfolioRiskAllocatorConfig(btc_weight_min=0.60, btc_weight_max=0.40)

    # Non-finite weight bound -> invalid
    with pytest.raises(ValueError):
        PortfolioRiskAllocatorConfig(btc_weight_min=float("nan"))

    # Exact feasible boundary (sum(min) == sum(max) == 1.0) -> valid
    cfg_ok = PortfolioRiskAllocatorConfig(
        btc_weight_min=0.40,
        btc_weight_max=0.40,
        eth_weight_min=0.60,
        eth_weight_max=0.60,
    )
    assert cfg_ok.btc_weight_min + cfg_ok.eth_weight_min == pytest.approx(1.0)


def test_aud_sc_p2_05_record_sleeve_daily_pnl_idempotent_overwrite(tmp_path: Path) -> None:
    state_file = tmp_path / "alloc_state.json"
    cfg = PortfolioRiskAllocatorConfig(enabled=True, state_path=str(state_file))
    alloc = PortfolioRiskAllocator(cfg, auto_load=False)

    # First call for 2025-05-01
    r1_btc, r1_eth = alloc.record_sleeve_daily_pnl(
        "2025-05-01",
        realized_pnl_by_symbol={"BTC/USDT:USDT": 100.0, "ETH/USDT:USDT": -50.0},
        unrealized_pnl_by_symbol={"BTC/USDT:USDT": 50.0, "ETH/USDT:USDT": 20.0},
        prev_sleeve_equity_by_symbol={"BTC/USDT:USDT": 5000.0, "ETH/USDT:USDT": 5000.0},
        total_equity=10000.0,
        persist=True,
    )
    assert r1_btc == pytest.approx(0.03)
    assert r1_eth == pytest.approx(-0.006)
    assert alloc._live_recorded_count == 1

    # Duplicate call for same date with identical inputs -> identical return & count unchanged
    r1_dup_btc, r1_dup_eth = alloc.record_sleeve_daily_pnl(
        "2025-05-01",
        realized_pnl_by_symbol={"BTC/USDT:USDT": 100.0, "ETH/USDT:USDT": -50.0},
        unrealized_pnl_by_symbol={"BTC/USDT:USDT": 50.0, "ETH/USDT:USDT": 20.0},
        prev_sleeve_equity_by_symbol={"BTC/USDT:USDT": 5000.0, "ETH/USDT:USDT": 5000.0},
        total_equity=10000.0,
        persist=True,
    )
    assert r1_dup_btc == pytest.approx(0.03)
    assert r1_dup_eth == pytest.approx(-0.006)
    assert alloc._live_recorded_count == 1

    # Reload from disk and overwrite 2025-05-01 with revised PnL -> clean overwrite using t-1 baseline
    alloc_reloaded = PortfolioRiskAllocator(cfg, auto_load=True)
    r1_rev_btc, r1_rev_eth = alloc_reloaded.record_sleeve_daily_pnl(
        "2025-05-01",
        realized_pnl_by_symbol={"BTC/USDT:USDT": 120.0, "ETH/USDT:USDT": -20.0},
        unrealized_pnl_by_symbol={"BTC/USDT:USDT": 80.0, "ETH/USDT:USDT": 40.0},
        prev_sleeve_equity_by_symbol={"BTC/USDT:USDT": 5000.0, "ETH/USDT:USDT": 5000.0},
        total_equity=10000.0,
        persist=False,
    )
    assert r1_rev_btc == pytest.approx((120.0 + 80.0) / 5000.0)
    assert r1_rev_eth == pytest.approx((-20.0 + 40.0) / 5000.0)
    assert alloc_reloaded._live_recorded_count == 1

    # Next day 2025-05-02 uses revised 2025-05-01 unrealized (80 / 40) as baseline
    r2_btc, r2_eth = alloc_reloaded.record_sleeve_daily_pnl(
        "2025-05-02",
        realized_pnl_by_symbol={"BTC/USDT:USDT": 0.0, "ETH/USDT:USDT": 0.0},
        unrealized_pnl_by_symbol={"BTC/USDT:USDT": 100.0, "ETH/USDT:USDT": 10.0},
        prev_sleeve_equity_by_symbol={"BTC/USDT:USDT": 5000.0, "ETH/USDT:USDT": 5000.0},
        persist=False,
    )
    assert r2_btc == pytest.approx((100.0 - 80.0) / 5000.0)
    assert r2_eth == pytest.approx((10.0 - 40.0) / 5000.0)
    assert alloc_reloaded._live_recorded_count == 2


# --------------------------------------------------------------------------- #
# 6. AUD-SC-P2-06: AssetProfile.__post_init__ validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad_mmr", [-0.001, 1.0, 1.5, float("nan"), float("inf")])
def test_aud_sc_p2_06_asset_profile_invalid_mmr_raises(bad_mmr: float) -> None:
    with pytest.raises(ValueError, match="mmr"):
        AssetProfile(symbol="BTC/USDT:USDT", mmr=bad_mmr)


@pytest.mark.parametrize("bad_liq", [-0.01, 1.0, 2.0, float("nan"), float("-inf")])
def test_aud_sc_p2_06_asset_profile_invalid_liq_fee_rate_raises(bad_liq: float) -> None:
    with pytest.raises(ValueError, match="liq_fee_rate"):
        AssetProfile(symbol="BTC/USDT:USDT", liq_fee_rate=bad_liq)


@pytest.mark.parametrize(
    "bad_lev",
    [Decimal("0"), Decimal("-1.0"), Decimal("100.01"), Decimal("NaN"), Decimal("Infinity"), 0, -2.0, 150],
)
def test_aud_sc_p2_06_asset_profile_invalid_us_open_max_leverage_raises(bad_lev: Any) -> None:
    with pytest.raises(ValueError, match="us_open_max_leverage"):
        AssetProfile(symbol="BTC/USDT:USDT", us_open_max_leverage=bad_lev)


def test_aud_sc_p2_06_asset_profile_valid_boundaries() -> None:
    p_zero_fees = AssetProfile(
        symbol="BTC/USDT:USDT",
        mmr=0.0,
        liq_fee_rate=0.0,
        us_open_max_leverage=Decimal("100"),
    )
    assert p_zero_fees.mmr == 0.0
    assert p_zero_fees.liq_fee_rate == 0.0
    assert p_zero_fees.us_open_max_leverage == Decimal("100")

    p_none_lev = AssetProfile(
        symbol="ETH/USDT:USDT",
        mmr=0.005,
        liq_fee_rate=0.005,
        us_open_max_leverage=None,  # type: ignore[arg-type]
    )
    assert p_none_lev.us_open_max_leverage is None
