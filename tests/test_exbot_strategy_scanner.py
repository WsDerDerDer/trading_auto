# -*- coding: utf-8 -*-
"""Tests for StrategyScanner integration with ExecutionRunner, Telegram, and CLI."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import pytest

from exbacktest.models import Bar
from exbot import (
    AccountRiskPolicy,
    DryRunBackend,
    ExecutionRunner,
    IntentStore,
    RunnerConfig,
    StrategyScanner,
    StrategyScannerConfig,
    TelegramBotController,
    TelegramConfig,
    TelegramNotifier,
    bars_from_ohlcv_rows,
)
from exbot.cli import main as exbot_cli_main
from exexec.models import MarginMode, MarketPrecision, Side
from strategies.soxl_common import SizingDecision, _EntryPlan
from strategies.soxl_data import TF_MS


def _policy_20u(*, allow_live: bool = False, kill_switch: bool = False) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("1.00"),
        max_daily_loss_quote=Decimal("2.00"),
        max_open_positions=1,
        max_leverage=Decimal("1.5"),
        allow_live=allow_live,
        kill_switch=kill_switch,
    )


def _make_ohlcv(
    *,
    tf: str,
    count: int,
    end_closed_ms: int,
    base_price: float = 30.0,
    include_unclosed: bool = False,
) -> List[List[Any]]:
    tf_ms = TF_MS[tf]
    start_ts = end_closed_ms - count * tf_ms
    rows: List[List[Any]] = []
    px = base_price
    for i in range(count):
        ts = start_ts + i * tf_ms
        o = round(px, 2)
        c = round(px + 0.15 * ((i % 3) - 1), 2)
        h = round(max(o, c) + 0.30, 2)
        l = round(min(o, c) - 0.30, 2)
        rows.append([ts, o, h, l, c, 1000.0 + i * 10.0])
        px = c
    if include_unclosed:
        rows.append([end_closed_ms, px, px + 1.0, px - 1.0, px + 0.5, 500.0])
    return rows


def test_bars_from_ohlcv_rows_filters_unclosed_and_dedups() -> None:
    tf_ms = TF_MS["30m"]
    now_ms = 1_700_000_000_000
    # Align end_closed_ms
    b1_ts = now_ms - 2 * tf_ms
    b2_ts = now_ms - tf_ms
    unclosed_ts = now_ms - tf_ms // 2  # unclosed_ts + tf_ms > now_ms

    rows = [
        [b2_ts, 31.0, 32.0, 30.5, 31.5, 100.0],
        [b1_ts, 30.0, 31.0, 29.5, 30.5, 80.0],
        [b1_ts, 30.0, 31.2, 29.5, 30.8, 90.0],  # duplicate ts
        [unclosed_ts, 31.5, 33.0, 31.0, 32.5, 50.0],  # unclosed
    ]
    bars = bars_from_ohlcv_rows(rows, symbol="SOXL/USDT:USDT", timeframe="30m", now_ms=now_ms, clock_buffer_ms=0)
    assert [b.ts for b in bars] == [b1_ts, b2_ts]
    assert bars[0].close == Decimal("30.8")
    assert all(b.closed for b in bars)


def test_scanner_config_rejects_unknown_strategy() -> None:
    from strategies.soxl_paradigms import STRATEGY_REGISTRY

    assert set(STRATEGY_REGISTRY.keys()) == {
        "Regime_Breakout_OI_Trend",
        "Dual_Mode_Regime_Router",
        "Bear_BounceShort_30m",
        "BMOM_B2_Session_ORB_1h",
        "BBSS_C1_4hEMA50_Gate",
    }
    for bad in (
        "NonExistentStrategy",
        "Baseline_Range_4h",
        "MTF_SR_Flow_Reversal",
        "Dual30mV3",
        "Dual30mV3_BO",
    ):
        with pytest.raises(ValueError, match="未知策略"):
            StrategyScannerConfig(strategy_name=bad)


@pytest.mark.asyncio
async def test_scanner_end_to_end_real_feed_and_signal_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_ms = 1_796_611_200_000  # arbitrary aligned epoch ms
    fetch_calls: List[str] = []

    async def ohlcv_fn(symbol: str, tf: str, limit: int) -> List[List[Any]]:
        fetch_calls.append(tf)
        return _make_ohlcv(tf=tf, count=min(limit, 80), end_closed_ms=now_ms, include_unclosed=True)

    async def balance_fn(ccy: str) -> Decimal:
        assert ccy == "USDT"
        return Decimal("20.00")

    sent_events: List[tuple[str, str, Mapping[str, Any]]] = []

    class _FakeNotifier:
        async def notify(self, event_type: str, title: str, details: Mapping[str, Any]) -> None:
            sent_events.append((event_type, title, details))

    store = IntentStore(tmp_path / "scanner.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(
        policy=_policy_20u(allow_live=False),
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=False),
        notifier=_FakeNotifier(),
    )

    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Dual_Mode_Regime_Router",
            symbol="SOXL/USDT:USDT",
            market_type=MarginMode.ISOLATED,
            live=False,
            scan_interval_sec=60.0,
            clock_buffer_ms=0,
        ),
        ohlcv_fn=ohlcv_fn,
        balance_fn=balance_fn,
    )

    # Patch strategy factory output on generate_entry to force a deterministic valid plan
    # after running real CausalMarketFeed + technicals warmup.
    orig_factory = scanner._factory

    def _wrapped_factory(feed: Any, **kwargs: Any) -> Any:
        strat = orig_factory(feed, **kwargs)

        def _fake_generate_entry(ctx: Any, bar: Bar, snap: Any) -> _EntryPlan:
            # Verify real CausalSnapshot technicals are populated
            t30 = snap.technicals("30m", groups=["volatility", "momentum"])
            assert t30 is not None and t30["volatility"]["atr14"] is not None
            entry = bar.close
            sl = (entry - Decimal("1.50")).quantize(Decimal("0.01"))
            tp1 = (entry + Decimal("2.00")).quantize(Decimal("0.01"))
            tp2 = (entry + Decimal("4.00")).quantize(Decimal("0.01"))
            sizing = SizingDecision(
                accepted=True,
                reject_reason="",
                side=Side.BUY,
                ref_entry=entry,
                hard_sl=sl,
                stop_dist_pct=Decimal("0.05"),
                requested_leverage=Decimal("2.85"),
                target_leverage=Decimal("2.85"),  # Should be capped to policy 1.5x
                actual_entry_leverage=Decimal("1.5"),
                qty=Decimal("0.60"),
                notional=Decimal("18.00"),
                conviction_score=2.6,
                conviction_reasons=("test_breakout",),
            )
            return _EntryPlan(
                side=Side.BUY,
                hard_sl=sl,
                tp1_price=tp1,
                tp2_price=tp2,
                tp1_frac=Decimal("0.5"),
                sizing=sizing,
                equity_before=ctx.equity(),
            )

        monkeypatch.setattr(strat, "generate_entry", _fake_generate_entry)
        return strat

    monkeypatch.setattr(scanner, "_factory", _wrapped_factory)

    res = await scanner.scan_and_submit(runner, now_ms=now_ms)
    assert res.status == "submitted"
    assert res.direction == "long"
    assert res.intent_id is not None
    assert set(fetch_calls) == {"30m", "1h", "4h"}

    rec = store.get_intent(res.intent_id)
    assert rec is not None
    assert Decimal(rec.effective_leverage) <= Decimal("1.5")
    assert rec.intent.risk_budget_quote == Decimal("1.00")
    assert rec.dry_run is True

    ev_types = [e[0] for e in sent_events]
    assert "entry_filled" in ev_types

    # 1. Throttled on immediate next call
    res_throttled = await scanner.scan_and_submit(runner, now_ms=now_ms + 5_000)
    assert res_throttled.status == "throttled"

    # 2. Max positions reached after throttle expires (since 1 active intent exists)
    res_max = await scanner.scan_and_submit(runner, now_ms=now_ms + 65_000)
    assert res_max.status == "max_positions"

    # 3. Close active intent via force_exit_intent (P0-03 forbids cancel_intent on ACTIVE), then re-scan on same bar -> already_evaluated
    await runner.force_exit_intent(res.intent_id, reason="test_close", emergency=True)
    res_dup = await scanner.scan_and_submit(runner, now_ms=now_ms + 130_000)
    assert res_dup.status == "already_evaluated"

    # 4. New scanner instance on same store & same bar -> already_submitted
    scanner2 = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Dual_Mode_Regime_Router",
            symbol="SOXL/USDT:USDT",
            scan_interval_sec=60.0,
        ),
        ohlcv_fn=ohlcv_fn,
        balance_fn=balance_fn,
    )
    res_restart = await scanner2.scan_and_submit(runner, now_ms=now_ms + 130_000)
    assert res_restart.status == "already_submitted"

    store.close()


@pytest.mark.asyncio
async def test_run_loop_stays_alive_with_scanner_and_telegram_controls(tmp_path: Path) -> None:
    now_ms = 1_796_611_200_000

    end_ms_ref = [now_ms]

    async def ohlcv_fn(symbol: str, tf: str, limit: int) -> List[List[Any]]:
        return _make_ohlcv(tf=tf, count=80, end_closed_ms=end_ms_ref[0])

    store = IntentStore(tmp_path / "loop.sqlite")
    backend = DryRunBackend()
    runner = ExecutionRunner(
        policy=_policy_20u(),
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=False),
    )
    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            symbol="SOXL/USDT:USDT",
            scan_interval_sec=1.0,
        ),
        ohlcv_fn=ohlcv_fn,
    )

    # Run 2 iterations with no active intents: run_loop should complete cleanly
    summaries = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=2,
        now_ms_fn=lambda: now_ms,
        strategy_scanner=scanner,
    )
    assert len(summaries) == 2
    assert runner.strategy_scanner is scanner

    # Telegram /autoscan and action:toggle_scan
    sent: List[str] = []

    async def _send_fn(_cid: str, txt: str) -> None:
        sent.append(txt)

    tg_cfg = TelegramConfig(bot_token="123:abc", chat_id="1001", allowed_user_ids={1001})
    notifier = TelegramNotifier(tg_cfg, send_fn=_send_fn)
    ctrl = TelegramBotController(tg_cfg, notifier=notifier)

    menu_text, menu_markup = ctrl.build_main_menu(runner)
    assert "自动策略: 🟢 ON" in menu_text
    flat_cbs = [b["callback_data"] for row in menu_markup["inline_keyboard"] for b in row]
    assert "action:toggle_scan" in flat_cbs

    out_off = await ctrl.handle_command(runner, "1001", "/autoscan off", user_id=1001)
    assert out_off is not None and "OFF" in out_off
    assert scanner.enabled is False

    out_cb = await ctrl.handle_callback(runner, "1001", None, "action:toggle_scan", user_id=1001)
    assert out_cb is not None and "🟢 ON" in out_cb
    assert scanner.enabled is True

    store.close()


def test_cli_watch_strategy_flags_and_live_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        'max_single_risk_quote: "1.00"\n'
        'max_daily_loss_quote: "2.00"\n'
        "max_open_positions: 1\n"
        'max_leverage: "1.5"\n'
        "allow_live: true\n"
        "kill_switch: false\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "cli_watch.sqlite"

    # Live without --confirm-live must still fail
    rc_bad = exbot_cli_main(
        [
            "watch",
            "--state-db",
            str(db_path),
            "--policy",
            str(policy_path),
            "--symbol",
            "SOXL/USDT:USDT",
            "--strategy",
            "Dual_Mode_Regime_Router",
            "--live",
        ]
    )
    assert rc_bad == 1

    # Dry-run watch with --strategy=none and --max-iterations=1
    rc_ok = exbot_cli_main(
        [
            "watch",
            "--state-db",
            str(db_path),
            "--policy",
            str(policy_path),
            "--symbol",
            "SOXL/USDT:USDT",
            "--strategy",
            "none",
            "--interval",
            "0.01",
            "--max-iterations",
            "1",
            "--no-telegram",
            "--json",
        ]
    )
    assert rc_ok == 0
    captured = capsys.readouterr()
    assert '"command": "watch"' in captured.out


@pytest.mark.asyncio
async def test_scanner_unpatched_dual_mode_router_and_maker_clamping(tmp_path: Path) -> None:
    """Ensure Dual_Mode_Regime_Router runs unpatched (no ctx.broker AttributeError)
    and clamps maker-safe entry prices + forwards macro_regime."""
    now_ms = 1_796_436_000_000 + TF_MS["30m"]  # weekday aligned

    # Construct 120 bars per tf where Dual_Mode_Regime_Router runs full technicals + SR logic
    async def ohlcv_fn(symbol: str, tf: str, limit: int) -> List[List[Any]]:
        return _make_ohlcv(tf=tf, count=120, end_closed_ms=now_ms, base_price=35.0)

    store = IntentStore(tmp_path / "unpatched.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    backend.set_price("SOXL/USDT:USDT", Decimal("34.50"))
    runner = ExecutionRunner(
        policy=_policy_20u(allow_live=False),
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=False),
    )

    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Dual_Mode_Regime_Router",
            symbol="SOXL/USDT:USDT",
            scan_interval_sec=60.0,
            macro_regime="liquidity_squeeze",
        ),
        ohlcv_fn=ohlcv_fn,
    )
    res = await scanner.scan_and_submit(runner, now_ms=now_ms)
    # Must NOT raise AttributeError on ctx.broker._inst; should cleanly return no_signal or submitted
    assert res.status in ("no_signal", "submitted", "rejected")

    # Verify maker-safe price clamping for LONG & SHORT
    prec = MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )
    from exbot.intent import TradeDirection

    backend.simulated_prices["SOXL/USDT:USDT"] = Decimal("34.50")
    clamped_long = await scanner._resolve_maker_entry_price(
        runner,
        direction=TradeDirection.LONG,
        signal_close=Decimal("35.00"),
        precision=prec,
    )
    assert clamped_long == Decimal("34.49")

    clamped_short = await scanner._resolve_maker_entry_price(
        runner,
        direction=TradeDirection.SHORT,
        signal_close=Decimal("34.00"),
        precision=prec,
    )
    assert clamped_short == Decimal("34.51")

    store.close()


@pytest.mark.asyncio
async def test_run_loop_deduplicates_identical_scanner_error_alerts(
    tmp_path: Path,
) -> None:
    from exbot.telegram import TelegramConfig, TelegramNotifier

    sent: List[tuple[str, str]] = []
    notifier = TelegramNotifier(
        TelegramConfig(bot_token="123:ABC", chat_id="1001"),
        send_fn=lambda cid, txt: sent.append((cid, txt)),
    )
    store = IntentStore(tmp_path / "dedup_err.sqlite")
    backend = DryRunBackend()
    runner = ExecutionRunner(
        policy=_policy_20u(allow_live=False),
        store=store,
        backend=backend,
        notifier=notifier,
    )

    class _AlwaysFailScanner:
        config = StrategyScannerConfig(strategy_name="Dual_Mode_Regime_Router")

        async def scan_and_submit(self, *_args: Any, **_kwargs: Any) -> ScanResult:
            raise RuntimeError("boom_same_error")

    times = iter([1_000, 16_000, 31_000, 305_000])
    await runner.run_loop(
        poll_interval_sec=0.001,
        max_iterations=4,
        now_ms_fn=lambda: next(times),
        strategy_scanner=_AlwaysFailScanner(),
        issue_alert_cooldown_ms=300_000,
    )
    error_msgs = [msg for _, msg in sent if "boom_same_error" in msg]
    # 第 1 次立即告警，第 2/3 次在冷却期内被抑制，第 4 次超过 300s 再次告警
    assert len(error_msgs) == 2
    store.close()


def test_scanner_config_kline_limit_and_small_equity_single_tp(tmp_path: Path) -> None:
    """kline_limit >= 400 and equity < 50 or sub-min_notional leg disables tp1 split."""
    cfg = StrategyScannerConfig(strategy_name="Regime_Breakout_OI_Trend")
    assert cfg.kline_limit >= 400

    store = IntentStore(tmp_path / "tp_adapt.sqlite")
    backend = DryRunBackend()
    runner_20u = ExecutionRunner(
        policy=_policy_20u(allow_live=False),
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=False),
    )
    scanner = StrategyScanner(cfg)
    prec = MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )
    bar = Bar(
        ts=1_796_436_000_000,
        open=Decimal("30.00"),
        high=Decimal("30.50"),
        low=Decimal("29.80"),
        close=Decimal("30.00"),
        volume=Decimal("1000"),
        symbol="SOXL/USDT:USDT",
        timeframe="1h",
        closed=True,
    )
    plan = _EntryPlan(
        side=Side.BUY,
        hard_sl=Decimal("28.00"),
        tp1_price=Decimal("32.00"),
        tp2_price=Decimal("35.00"),
        tp1_frac=Decimal("0.5"),
        sizing=SizingDecision(
            accepted=True,
            reject_reason="",
            side=Side.BUY,
            ref_entry=Decimal("30.00"),
            hard_sl=Decimal("28.00"),
            stop_dist_pct=Decimal("0.0667"),
            requested_leverage=Decimal("1.5"),
            target_leverage=Decimal("1.5"),
            actual_entry_leverage=Decimal("1.5"),
            qty=Decimal("0.50"),
            notional=Decimal("15.00"),
            conviction_score=1.5,
            conviction_reasons=("test",),
        ),
        equity_before=Decimal("20"),
    )

    # 1) equity=20 < 50 -> single TP at tp2 with ratio=1
    intent_20 = scanner._build_intent_from_plan(
        intent_id="test-20u",
        plan=plan,
        entry_bar=bar,
        precision=prec,
        equity=Decimal("20"),
        runner=runner_20u,
        now_ms=bar.ts,
    )
    assert intent_20 is not None
    assert len(intent_20.take_profits) == 1
    assert intent_20.take_profits[0].price == Decimal("35.00")
    assert intent_20.take_profits[0].ratio == Decimal("1")

    # 2) equity=100 with small risk budget (est_notional ~15 -> split leg 7.5 >= 5, wait: 1.00 / 0.0667 = 15, 0.5*15=7.5 >= 5;
    #    with tp1_frac=0.25 -> 0.25*15=3.75 < 5 -> single TP; with tp1_frac=0.5 -> 2 TPs)
    intent_100_split = scanner._build_intent_from_plan(
        intent_id="test-100u-split",
        plan=plan,
        entry_bar=bar,
        precision=prec,
        equity=Decimal("100"),
        runner=runner_20u,
        now_ms=bar.ts,
    )
    assert intent_100_split is not None
    assert len(intent_100_split.take_profits) == 2

    plan_small_leg = _EntryPlan(
        side=Side.BUY,
        hard_sl=Decimal("28.00"),
        tp1_price=Decimal("32.00"),
        tp2_price=Decimal("35.00"),
        tp1_frac=Decimal("0.25"),
        sizing=plan.sizing,
        equity_before=Decimal("100"),
    )
    intent_100_min = scanner._build_intent_from_plan(
        intent_id="test-100u-min",
        plan=plan_small_leg,
        entry_bar=bar,
        precision=prec,
        equity=Decimal("100"),
        runner=runner_20u,
        now_ms=bar.ts,
    )
    assert intent_100_min is not None
    assert len(intent_100_min.take_profits) == 1
    assert intent_100_min.take_profits[0].ratio == Decimal("1")
    store.close()


def test_cli_watch_aligns_atr_timeframe_with_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        'max_single_risk_quote: "1.00"\n'
        'max_daily_loss_quote: "2.00"\n'
        "max_open_positions: 1\n"
        'max_leverage: "1.5"\n'
        "allow_live: true\n"
        "kill_switch: false\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "cli_atr_align.sqlite"
    seen_tf: List[str] = []

    import exbot.cli as cli_mod

    class _FakeBackend:
        async def load_markets(self) -> None:
            return None

        async def market_precision(self, _sym: str) -> MarketPrecision:
            return MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )

        async def fetch_ohlcv(self, *_a: Any, **_kw: Any) -> List[List[Any]]:
            return []

        async def close(self) -> None:
            return None

    monkeypatch.setattr(cli_mod, "build_live_binance_backend", lambda *_a, **_kw: _FakeBackend())
    monkeypatch.setattr(cli_mod, "make_live_price_fn", lambda _b: (lambda _s: Decimal("30")))

    def _capture_atr_fn(_b: Any, *, timeframe: str = "4h") -> Any:
        seen_tf.append(timeframe)
        return lambda _s: Decimal("1")

    monkeypatch.setattr(cli_mod, "make_live_atr_fn", _capture_atr_fn)

    rc = exbot_cli_main(
        [
            "watch",
            "--state-db",
            str(db_path),
            "--policy",
            str(policy_path),
            "--symbol",
            "SOXL/USDT:USDT",
            "--strategy",
            "Regime_Breakout_OI_Trend",
            "--live",
            "--confirm-live",
            "--interval",
            "0.01",
            "--max-iterations",
            "1",
            "--no-telegram",
            "--no-collect",
            "--json",
        ]
    )
    assert rc == 0
    assert seen_tf == ["1h"]


def test_small_equity_disables_split_when_quantized_leg_below_min_notional(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from exbacktest.models import Bar
    from exexec.models import Side
    from exbot.risk import AccountRiskPolicy

    store = IntentStore(tmp_path / "quant_leg.sqlite")
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("1.00"),
        max_daily_loss_quote=Decimal("2.00"),
        max_open_positions=1,
        max_leverage=Decimal("1.5"),
        allow_live=False,
    )
    runner = ExecutionRunner(
        policy=policy,
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False),
    )
    scanner = StrategyScanner(StrategyScannerConfig(strategy_name="Dual_Mode_Regime_Router"))
    # est_notional = 1.00 / (3.33 / 35.00) ≈ 10.51 -> est_notional * 0.5 = 5.25 >= 5,
    # but with amount_step=0.1, est_qty = 0.3, leg1_qty = floor(0.15, 0.1) = 0.1 -> 3.50 < 5.
    prec = MarketPrecision(
        amount_step=Decimal("0.1"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.1"),
    )
    bar = Bar(
        ts=1_796_436_000_000,
        open=Decimal("34.50"),
        high=Decimal("35.20"),
        low=Decimal("34.40"),
        close=Decimal("35.00"),
        volume=Decimal("1000"),
        symbol="SOXL/USDT:USDT",
        timeframe="30m",
        closed=True,
    )
    plan = SimpleNamespace(
        side=Side.BUY,
        hard_sl=Decimal("31.67"),
        tp1_price=Decimal("39.66"),
        tp2_price=Decimal("46.99"),
        tp1_frac=Decimal("0.5"),
        sizing=SimpleNamespace(
            target_leverage=Decimal("1.5"),
            conviction_score=1.5,
            conviction_reasons=("test",),
        ),
    )
    intent = scanner._build_intent_from_plan(
        intent_id="test-quant-leg",
        plan=plan,
        entry_bar=bar,
        precision=prec,
        equity=Decimal("60"),
        runner=runner,
        now_ms=bar.ts,
    )
    assert intent is not None
    assert len(intent.take_profits) == 1
    assert intent.take_profits[0].price == Decimal("46.99")
    assert intent.take_profits[0].ratio == Decimal("1")
    store.close()


@pytest.mark.asyncio
async def test_signal_snapshot_populated_and_refreshable_for_breakout_strategy(
    tmp_path: Path,
) -> None:
    from datetime import datetime, timezone

    # 2026-12-03 14:00:00 UTC (Thursday 09:00 ET, regular session)
    now_ms = int(datetime(2026, 12, 3, 14, 5, tzinfo=timezone.utc).timestamp() * 1000)

    end_ms_ref = [now_ms]

    async def ohlcv_fn(symbol: str, tf: str, limit: int) -> List[List[Any]]:
        return _make_ohlcv(tf=tf, count=220, end_closed_ms=end_ms_ref[0], base_price=36.0)

    store = IntentStore(tmp_path / "sig_snap.sqlite")
    runner = ExecutionRunner(
        policy=_policy_20u(allow_live=False),
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False),
    )
    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            symbol="SOXL/USDT:USDT",
            scan_interval_sec=60.0,
        ),
        ohlcv_fn=ohlcv_fn,
    )
    assert scanner.signal_snapshot is None

    res = await scanner.scan_and_submit(runner, now_ms=now_ms)
    assert res.status in ("no_signal", "submitted", "rejected")
    snap = scanner.signal_snapshot
    assert snap is not None
    assert snap["strategy_name"] == "Regime_Breakout_OI_Trend"
    assert snap["blocked_session"] is False
    assert len(snap["long_conditions"]) == 7
    assert len(snap["short_conditions"]) == 7
    assert any(
        c["label"] == "止损宽度门控" and c["target"] == "2.1*ATR_1h/close <= 8.5%"
        for c in snap["long_conditions"]
    )
    assert any(
        c["label"] == "止损宽度门控" and c["target"] == "2.1*ATR_1h/close <= 8.5%"
        for c in snap["short_conditions"]
    )
    assert any(
        c["label"] == "非多头反抽&未超卖" and "4hRSI>35" in c["target"]
        for c in snap["short_conditions"]
    )
    assert snap["metrics"]["channel"]["bars"] == 8
    assert "8h通道" in snap["summary_line"]

    summary = scanner.status_summary()
    assert summary["signal_summary"] == snap["summary_line"]
    assert summary["signal_snapshot"] is snap

    # refresh_signal_snapshot updates snapshot without mutating _last_eval_bar_ts
    prev_eval_ts = scanner.last_eval_bar_ts
    end_ms_ref[0] = now_ms + 3_600_000
    refreshed = await scanner.refresh_signal_snapshot(runner, now_ms=end_ms_ref[0])
    assert refreshed is not None
    assert refreshed["bar_ts"] > prev_eval_ts
    assert scanner.last_eval_bar_ts == prev_eval_ts
    store.close()


def test_breakout_signal_snapshot_clean_o1_checklist_gates() -> None:
    from exbot.guards import et_to_utc_ms

    ts_ms = et_to_utc_ms(2026, 12, 7, 10, 30)
    bar = Bar(
        ts=ts_ms,
        open=Decimal("29.80"),
        high=Decimal("30.20"),
        low=Decimal("29.60"),
        close=Decimal("30.00"),
        volume=Decimal("200"),
        symbol="SOXL/USDT:USDT",
        timeframe="1h",
        closed=True,
    )

    class _FakeSnap:
        def __init__(self, *, atr_1h: float, rsi4: float) -> None:
            self._atr_1h = atr_1h
            self._rsi4 = rsi4

        def bars(self, tf: str, limit: int = 22) -> List[Bar]:
            return [bar] * 21

        def technicals(self, tf: str, groups: Optional[List[str]] = None) -> Dict[str, Any]:
            if tf == "1h":
                return {
                    "volatility": {"atr14": self._atr_1h},
                    "trend": {"ema20": 29.5, "ema50": 29.0, "adx14": {"adx": 22.0, "di_plus": 25.0, "di_minus": 15.0}},
                    "momentum": {"rsi14": 50.0},
                    "volume": {"vol20": {"ratio": 1.2}},
                }
            return {
                "trend": {"ema20": 29.0, "ema50": 29.8, "adx14": {"adx": 22.0, "di_plus": 15.0, "di_minus": 25.0}},
                "momentum": {"rsi14": self._rsi4, "macd": {"hist": -0.2}},
                "volatility": {"atr14": 1.5},
            }

    scanner = StrategyScanner(StrategyScannerConfig(strategy_name="Regime_Breakout_OI_Trend"))

    # Wide stop-width (2.1 * 1.25 / 30.0 = 8.75% > 8.5%) and rsi4=33.0 <= 35.0
    snap_fail = scanner._compute_signal_snapshot(bar, _FakeSnap(atr_1h=1.25, rsi4=33.0))
    long_sw_fail = next(c for c in snap_fail["long_conditions"] if c["label"] == "止损宽度门控")
    short_sw_fail = next(c for c in snap_fail["short_conditions"] if c["label"] == "止损宽度门控")
    short_rsi_fail = next(c for c in snap_fail["short_conditions"] if c["label"] == "非多头反抽&未超卖")
    assert long_sw_fail["met"] is False
    assert short_sw_fail["met"] is False
    assert long_sw_fail["current"] == "8.75%"
    assert short_rsi_fail["met"] is False

    # Passing stop-width (2.1 * 1.00 / 30.0 = 7.00% <= 8.5%) and rsi4=36.0 > 35.0
    snap_ok = scanner._compute_signal_snapshot(bar, _FakeSnap(atr_1h=1.00, rsi4=36.0))
    long_sw_ok = next(c for c in snap_ok["long_conditions"] if c["label"] == "止损宽度门控")
    short_sw_ok = next(c for c in snap_ok["short_conditions"] if c["label"] == "止损宽度门控")
    short_rsi_ok = next(c for c in snap_ok["short_conditions"] if c["label"] == "非多头反抽&未超卖")
    assert long_sw_ok["met"] is True
    assert short_sw_ok["met"] is True
    assert long_sw_ok["current"] == "7.00%"
    assert short_rsi_ok["met"] is True


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_plan_a_strategy_registration_floor_atr_and_macro_plumbing(
    tmp_path: Path,
) -> None:
    from exbot.live import make_live_atr_fn
    from exbot.strategy_scanner import _STRATEGY_SLUGS, _STRATEGY_TIMEFRAMES
    from strategies.soxl_paradigms import (
        STRATEGY_REGISTRY,
        Dual_Mode_Regime_Router,
        Regime_Breakout_OI_Trend,
        _macro_constraints,
    )

    assert set(STRATEGY_REGISTRY.keys()) == {
        "Regime_Breakout_OI_Trend",
        "Dual_Mode_Regime_Router",
        "Bear_BounceShort_30m",
        "BMOM_B2_Session_ORB_1h",
        "BBSS_C1_4hEMA50_Gate",
    }
    assert STRATEGY_REGISTRY["Regime_Breakout_OI_Trend"]["factory"] is Regime_Breakout_OI_Trend
    assert STRATEGY_REGISTRY["Dual_Mode_Regime_Router"]["factory"] is Dual_Mode_Regime_Router
    assert _STRATEGY_SLUGS["Regime_Breakout_OI_Trend"] == "rbot"
    assert _STRATEGY_SLUGS["Dual_Mode_Regime_Router"] == "dmrr"
    assert _STRATEGY_TIMEFRAMES["Regime_Breakout_OI_Trend"] == ("1h", "4h")
    assert _STRATEGY_TIMEFRAMES["Dual_Mode_Regime_Router"] == ("30m", "1h", "4h")

    # Verify macro_regime constraints are shared & accepted by Regime_Breakout_OI_Trend
    assert _macro_constraints("liquidity_squeeze") == (False, True, Decimal("1.00"), Decimal("1.75"))
    assert _macro_constraints("rate_shock") == (True, True, Decimal("1.00"), None)
    assert _macro_constraints("risk_on") == (True, True, None, Decimal("1.00"))
    assert _macro_constraints(None) == (True, True, None, None)

    import inspect
    assert "macro_regime" in inspect.signature(Regime_Breakout_OI_Trend.__init__).parameters
    assert "macro_regime" in inspect.signature(Dual_Mode_Regime_Router.__init__).parameters

    # Test make_live_atr_fn with 1h floor: atr_30m small, atr_1h larger -> 0.65 * atr_1h wins
    class _FakeAtrBackend:
        async def fetch_ohlcv(self, symbol: str, *, timeframe: str = "4h", limit: int = 60) -> List[List[Any]]:
            rng = 0.20 if timeframe == "30m" else 2.00
            rows = []
            for i in range(21):
                rows.append([1_700_000_000_000 + i * 1_800_000, 30.0, 30.0 + rng, 30.0, 30.0 + rng * 0.5, 100.0])
            return rows

    atr_fn = make_live_atr_fn(_FakeAtrBackend(), timeframe="30m", period=14, floor_timeframe="1h", floor_mult=Decimal("0.65"))
    eff_atr_dec = await atr_fn("SOXL/USDT:USDT")
    assert eff_atr_dec > Decimal("1.00")


def test_cli_watch_ceil_leverage_for_active_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import exbot.cli as cli_mod

    # Test cli.py math.ceil(policy.max_leverage) -> 1.5 becomes 2, not 1
    policy_path = tmp_path / "policy_15.yaml"
    policy_path.write_text(
        'max_single_risk_quote: "1.00"\n'
        'max_daily_loss_quote: "2.00"\n'
        "max_open_positions: 1\n"
        'max_leverage: "1.5"\n'
        "allow_live: true\n"
        "kill_switch: false\n",
        encoding="utf-8",
    )
    seen_levs: List[int] = []

    class _FakeWatchBackend:
        async def load_markets(self) -> None:
            return None

        async def market_precision(self, _sym: str) -> MarketPrecision:
            return MarketPrecision(amount_step=Decimal("0.01"), price_tick=Decimal("0.01"), min_notional=Decimal("5"), min_amount=Decimal("0.01"))

        async def fetch_ohlcv(self, *_a: Any, **_kw: Any) -> List[List[Any]]:
            return []

        async def close(self) -> None:
            return None

    def _cap_backend(*_a: Any, **kw: Any) -> _FakeWatchBackend:
        seen_levs.append(int(kw["leverage"]))
        return _FakeWatchBackend()

    monkeypatch.setattr(cli_mod, "build_live_binance_backend", _cap_backend)
    monkeypatch.setattr(cli_mod, "make_live_price_fn", lambda _b: (lambda _s: Decimal("30")))
    monkeypatch.setattr(cli_mod, "make_live_atr_fn", lambda *_a, **_kw: (lambda _s: Decimal("1")))

    rc = exbot_cli_main(
        [
            "watch",
            "--state-db",
            str(tmp_path / "ceil_lev.sqlite"),
            "--policy",
            str(policy_path),
            "--symbol",
            "SOXL/USDT:USDT",
            "--strategy",
            "Dual_Mode_Regime_Router",
            "--live",
            "--confirm-live",
            "--interval",
            "0.01",
            "--max-iterations",
            "1",
            "--no-telegram",
            "--no-collect",
            "--json",
        ]
    )
    assert rc == 0
    assert seen_levs == [2]


@pytest.mark.asyncio
async def test_active_strategies_activation_plumbing_and_rsi_target_sync(
    tmp_path: Path,
) -> None:
    from exbot.guards import et_to_utc_ms

    ts_ms = et_to_utc_ms(2026, 12, 7, 10, 30)
    bar = Bar(
        ts=ts_ms,
        open=Decimal("29.80"),
        high=Decimal("30.30"),
        low=Decimal("29.70"),
        close=Decimal("30.10"),
        volume=Decimal("200"),
        symbol="SOXL/USDT:USDT",
        timeframe="1h",
        closed=True,
    )

    store = IntentStore(tmp_path / "act_plumb.sqlite")
    runner = ExecutionRunner(
        policy=_policy_20u(allow_live=False),
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False),
    )
    prec = MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )
    plan = _EntryPlan(
        side=Side.BUY,
        hard_sl=Decimal("28.00"),
        tp1_price=Decimal("32.00"),
        tp2_price=Decimal("35.00"),
        tp1_frac=Decimal("0.5"),
        sizing=SizingDecision(
            accepted=True,
            reject_reason="",
            side=Side.BUY,
            ref_entry=Decimal("30.10"),
            hard_sl=Decimal("28.00"),
            stop_dist_pct=Decimal("0.0698"),
            requested_leverage=Decimal("1.5"),
            target_leverage=Decimal("1.5"),
            actual_entry_leverage=Decimal("1.5"),
            qty=Decimal("0.50"),
            notional=Decimal("15.05"),
            conviction_score=1.5,
            conviction_reasons=("channel_breakout",),
        ),
        equity_before=Decimal("20"),
    )
    for strat_name, expected_act in (
        ("Dual_Mode_Regime_Router", Decimal("1.5")),
        ("Regime_Breakout_OI_Trend", Decimal("1.2")),
    ):
        sc = StrategyScanner(StrategyScannerConfig(strategy_name=strat_name))
        intent = sc._build_intent_from_plan(
            intent_id=f"act-{strat_name}",
            plan=plan,
            entry_bar=bar,
            precision=prec,
            equity=Decimal("20"),
            runner=runner,
            now_ms=ts_ms,
        )
        assert intent is not None
        assert intent.trailing_activation_atr_mult == expected_act

    # Explicit config override must win
    sc_override = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Regime_Breakout_OI_Trend",
            trailing_activation_atr_mult=Decimal("2.0"),
        )
    )
    intent_ovr = sc_override._build_intent_from_plan(
        intent_id="act-ovr",
        plan=plan,
        entry_bar=bar,
        precision=prec,
        equity=Decimal("20"),
        runner=runner,
        now_ms=ts_ms,
    )
    assert intent_ovr is not None
    assert intent_ovr.trailing_activation_atr_mult == Decimal("2.0")
    store.close()


def test_cli_watch_dual_mode_router_uses_4h_035_atr_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import exbot.cli as cli_mod

    policy_path = tmp_path / "policy_dmrr.yaml"
    policy_path.write_text(
        'max_single_risk_quote: "1.00"\n'
        'max_daily_loss_quote: "2.00"\n'
        "max_open_positions: 1\n"
        'max_leverage: "1.5"\n'
        "allow_live: true\n"
        "kill_switch: false\n",
        encoding="utf-8",
    )
    seen_atr_kw: List[Dict[str, Any]] = []

    class _FakeWatchBackend:
        async def load_markets(self) -> None:
            return None

        async def market_precision(self, _sym: str) -> MarketPrecision:
            return MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )

        async def fetch_ohlcv(self, *_a: Any, **_kw: Any) -> List[List[Any]]:
            return []

        async def close(self) -> None:
            return None

    monkeypatch.setattr(cli_mod, "build_live_binance_backend", lambda *_a, **_kw: _FakeWatchBackend())
    monkeypatch.setattr(cli_mod, "make_live_price_fn", lambda _b: (lambda _s: Decimal("30")))

    def _cap_atr(_b: Any, **kw: Any) -> Any:
        seen_atr_kw.append(dict(kw))
        return lambda _s: Decimal("1")

    monkeypatch.setattr(cli_mod, "make_live_atr_fn", _cap_atr)

    rc = exbot_cli_main(
        [
            "watch",
            "--state-db",
            str(tmp_path / "dmrr_floor.sqlite"),
            "--policy",
            str(policy_path),
            "--symbol",
            "SOXL/USDT:USDT",
            "--strategy",
            "Dual_Mode_Regime_Router",
            "--live",
            "--confirm-live",
            "--interval",
            "0.01",
            "--max-iterations",
            "1",
            "--no-telegram",
            "--no-collect",
            "--json",
        ]
    )
    assert rc == 0
    assert seen_atr_kw == [
        {"timeframe": "30m", "floor_timeframe": "4h", "floor_mult": Decimal("0.35")}
    ]


@pytest.mark.asyncio
async def test_scanner_enforces_cooldown_bars_from_store_closed_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
    from exbot.store import IntentRecord

    now_ms = 1_796_611_200_000
    tf_ms = TF_MS["30m"]
    latest_bar_ts = now_ms - tf_ms

    end_ms_ref = [now_ms]

    async def ohlcv_fn(symbol: str, tf: str, limit: int) -> List[List[Any]]:
        return _make_ohlcv(tf=tf, count=80, end_closed_ms=end_ms_ref[0])

    store = IntentStore(tmp_path / "cooldown.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(
        policy=_policy_20u(allow_live=False),
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=False),
    )

    # Seed a CLOSED intent for SOXL/USDT:USDT 2 bars ago (< cooldown_bars=6)
    closed_intent = TradeIntent(
        intent_id="prev-closed-1",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("28.00"),
        risk_budget_quote=Decimal("1.00"),
        max_notional_quote=Decimal("30.00"),
        leverage=Decimal("1.5"),
        dry_run=True,
    )
    store.upsert_intent(
        IntentRecord(
            intent_id="prev-closed-1",
            status=IntentStatus.CLOSED,
            intent=closed_intent,
            dry_run=True,
            suggested_qty="0.50",
            effective_leverage="1.5",
            created_ts_ms=latest_bar_ts - 4 * tf_ms,
            updated_ts_ms=latest_bar_ts - 2 * tf_ms,
        )
    )

    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Dual_Mode_Regime_Router",
            symbol="SOXL/USDT:USDT",
            scan_interval_sec=1.0,
        ),
        ohlcv_fn=ohlcv_fn,
    )

    # Patch _eval_router so that if cooldown did NOT block generate_entry, it would return a valid plan
    orig_factory = scanner._factory

    def _wrapped_factory(feed: Any, **kwargs: Any) -> Any:
        strat = orig_factory(feed, **kwargs)

        def _force_eval_router(ctx: Any, bar: Bar, _snap: Any) -> _EntryPlan:
            entry = bar.close
            sl = (entry - Decimal("1.50")).quantize(Decimal("0.01"))
            return _EntryPlan(
                side=Side.BUY,
                hard_sl=sl,
                tp1_price=(entry + Decimal("1.50")).quantize(Decimal("0.01")),
                tp2_price=(entry + Decimal("3.00")).quantize(Decimal("0.01")),
                tp1_frac=Decimal("0.5"),
                sizing=SizingDecision(
                    accepted=True,
                    reject_reason="",
                    side=Side.BUY,
                    ref_entry=entry,
                    hard_sl=sl,
                    stop_dist_pct=Decimal("0.05"),
                    requested_leverage=Decimal("1.5"),
                    target_leverage=Decimal("1.5"),
                    actual_entry_leverage=Decimal("1.5"),
                    qty=Decimal("0.50"),
                    notional=Decimal("15.00"),
                    conviction_score=2.0,
                    conviction_reasons=("dual_mode_router",),
                ),
                equity_before=ctx.equity(),
            )

        monkeypatch.setattr(strat, "_eval_router", _force_eval_router)
        return strat

    monkeypatch.setattr(scanner, "_factory", _wrapped_factory)

    # Within cooldown (2 bars < 6 bars) -> generate_entry must return None -> no_signal
    res_cool = await scanner.scan_and_submit(runner, now_ms=now_ms)
    assert res_cool.status == "no_signal"

    # At 6 bars (< cooldown_bars=9) -> still blocked
    mid_now_ms = now_ms + 4 * tf_ms
    end_ms_ref[0] = mid_now_ms
    res_mid = await scanner.scan_and_submit(runner, now_ms=mid_now_ms)
    assert res_mid.status == "no_signal"

    # Advance time past cooldown (9 bars >= 9 bars) -> submitted
    later_now_ms = now_ms + 7 * tf_ms + 2_000
    end_ms_ref[0] = now_ms + 7 * tf_ms
    res_ok = await scanner.scan_and_submit(runner, now_ms=later_now_ms)
    assert res_ok.status == "submitted"
    store.close()


@pytest.mark.asyncio
async def test_scanner_cooldown_ignores_other_symbols_and_non_closed_intents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from exbot.intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
    from exbot.store import IntentRecord

    now_ms = 1_796_611_200_000
    tf_ms = TF_MS["30m"]
    latest_bar_ts = now_ms - tf_ms

    async def ohlcv_fn(symbol: str, tf: str, limit: int) -> List[List[Any]]:
        return _make_ohlcv(tf=tf, count=80, end_closed_ms=now_ms)

    store = IntentStore(tmp_path / "cooldown_filter.sqlite")
    runner = ExecutionRunner(
        policy=_policy_20u(allow_live=False),
        store=store,
        backend=DryRunBackend(fill_entries_immediately=True),
        config=RunnerConfig(confirm_live=False),
    )

    # 1) CLOSED intent for a DIFFERENT symbol 1 bar ago -> must NOT block SOXL
    other_sym_intent = TradeIntent(
        intent_id="other-sym-closed",
        exchange="binance",
        symbol="BTC/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("90000.00"),
        stop_loss=Decimal("88000.00"),
        risk_budget_quote=Decimal("1.00"),
        max_notional_quote=Decimal("30.00"),
        leverage=Decimal("1.5"),
        dry_run=True,
    )
    store.upsert_intent(
        IntentRecord(
            intent_id="other-sym-closed",
            status=IntentStatus.CLOSED,
            intent=other_sym_intent,
            dry_run=True,
            suggested_qty="0.001",
            effective_leverage="1.5",
            created_ts_ms=latest_bar_ts - 2 * tf_ms,
            updated_ts_ms=latest_bar_ts - tf_ms,
        )
    )

    # 2) REJECTED / EXPIRED intents for SOXL 1 bar ago -> must NOT block SOXL
    for idx, st in enumerate((IntentStatus.REJECTED, IntentStatus.EXPIRED)):
        soxl_intent = TradeIntent(
            intent_id=f"soxl-nonclosed-{idx}",
            exchange="binance",
            symbol="SOXL/USDT:USDT",
            market_type=MarginMode.CROSS,
            direction=TradeDirection.LONG,
            execution_mode=ExecutionMode.BRACKET,
            entry_price=Decimal("30.00"),
            stop_loss=Decimal("28.00"),
            risk_budget_quote=Decimal("1.00"),
            max_notional_quote=Decimal("30.00"),
            leverage=Decimal("1.5"),
            dry_run=True,
        )
        store.upsert_intent(
            IntentRecord(
                intent_id=f"soxl-nonclosed-{idx}",
                status=st,
                intent=soxl_intent,
                dry_run=True,
                suggested_qty="0.50",
                effective_leverage="1.5",
                created_ts_ms=latest_bar_ts - 2 * tf_ms,
                updated_ts_ms=latest_bar_ts - tf_ms,
            )
        )

    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Dual_Mode_Regime_Router",
            symbol="SOXL/USDT:USDT",
            scan_interval_sec=1.0,
        ),
        ohlcv_fn=ohlcv_fn,
    )
    assert scanner._resolve_last_exit_ts(runner) is None

    orig_factory = scanner._factory

    def _wrapped_factory(feed: Any, **kwargs: Any) -> Any:
        strat = orig_factory(feed, **kwargs)

        def _force_eval_router(ctx: Any, bar: Bar, _snap: Any) -> _EntryPlan:
            entry = bar.close
            sl = (entry - Decimal("1.50")).quantize(Decimal("0.01"))
            return _EntryPlan(
                side=Side.BUY,
                hard_sl=sl,
                tp1_price=(entry + Decimal("1.50")).quantize(Decimal("0.01")),
                tp2_price=(entry + Decimal("3.00")).quantize(Decimal("0.01")),
                tp1_frac=Decimal("0.5"),
                sizing=SizingDecision(
                    accepted=True,
                    reject_reason="",
                    side=Side.BUY,
                    ref_entry=entry,
                    hard_sl=sl,
                    stop_dist_pct=Decimal("0.05"),
                    requested_leverage=Decimal("1.5"),
                    target_leverage=Decimal("1.5"),
                    actual_entry_leverage=Decimal("1.5"),
                    qty=Decimal("0.50"),
                    notional=Decimal("15.00"),
                    conviction_score=2.0,
                    conviction_reasons=("dual_mode_router",),
                ),
                equity_before=ctx.equity(),
            )

        monkeypatch.setattr(strat, "_eval_router", _force_eval_router)
        return strat

    monkeypatch.setattr(scanner, "_factory", _wrapped_factory)
    res = await scanner.scan_and_submit(runner, now_ms=now_ms)
    assert res.status == "submitted"
    store.close()


@pytest.mark.asyncio
async def test_run_live_daemon_dual_mode_router_uses_4h_035_atr_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import exbot.live as live_mod

    seen_atr_kw: List[Dict[str, Any]] = []

    class _FakeLiveBackend:
        async def load_markets(self) -> None:
            return None

        async def market_precision(self, _sym: str) -> MarketPrecision:
            return MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )

        async def list_open_orders(self, _sym: str) -> List[Any]:
            return []

        async def fetch_positions(self, _sym: str) -> List[Any]:
            return []

        async def fetch_ohlcv(self, *_a: Any, **_kw: Any) -> List[List[Any]]:
            return []

        async def close(self) -> None:
            return None

    monkeypatch.setattr(live_mod, "make_live_price_fn", lambda _b: (lambda _s: Decimal("30")))

    def _cap_atr(_b: Any, **kw: Any) -> Any:
        seen_atr_kw.append(dict(kw))
        return lambda _s: Decimal("1")

    monkeypatch.setattr(live_mod, "make_live_atr_fn", _cap_atr)

    scanner = StrategyScanner(StrategyScannerConfig(strategy_name="Dual_Mode_Regime_Router"))
    summaries = await live_mod.run_live_daemon(
        policy=_policy_20u(allow_live=True),
        state_db=tmp_path / "live_daemon_dmrr.sqlite",
        symbol="SOXL/USDT:USDT",
        confirm_live=True,
        poll_interval_sec=0.01,
        max_iterations=1,
        atr_timeframe="30m",
        enable_telegram=False,
        backend_override=_FakeLiveBackend(),  # type: ignore[arg-type]
        strategy_scanner=scanner,
    )
    assert len(summaries) == 1
    assert seen_atr_kw == [
        {"timeframe": "30m", "floor_timeframe": "4h", "floor_mult": Decimal("0.35")}
    ]


@pytest.mark.asyncio
async def test_scanner_forwards_dmrr_optimized_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_ms = 1_796_611_200_000

    async def ohlcv_fn(symbol: str, tf: str, limit: int) -> List[List[Any]]:
        return _make_ohlcv(tf=tf, count=80, end_closed_ms=now_ms)

    store = IntentStore(tmp_path / "dmrr_opt_fwd.sqlite")
    runner = ExecutionRunner(
        policy=_policy_20u(allow_live=False),
        store=store,
        backend=DryRunBackend(fill_entries_immediately=True),
        config=RunnerConfig(confirm_live=False),
    )

    scanner = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Dual_Mode_Regime_Router",
            symbol="SOXL/USDT:USDT",
            cooldown_bars=12,
            atr_sl_mult=Decimal("2.00"),
            enable_enhanced_factors=True,
            smooth_leverage=True,
        ),
        ohlcv_fn=ohlcv_fn,
    )

    import functools

    captured: Dict[str, Any] = {}
    orig_factory = scanner._factory

    @functools.wraps(orig_factory)
    def _spy_factory(feed: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        strat = orig_factory(feed, **kwargs)
        captured["instance"] = strat
        return strat

    monkeypatch.setattr(scanner, "_factory", _spy_factory)
    await scanner.scan_and_submit(runner, now_ms=now_ms)
    store.close()

    assert captured["cooldown_bars"] == 12
    assert captured["atr_sl_mult"] == Decimal("2.00")
    assert captured["enable_enhanced_factors"] is True
    assert captured["risk_budget"].smooth_leverage is True
    inst = captured["instance"]
    assert inst.cooldown_bars == 12
    assert inst.atr_sl_mult == Decimal("2.00")
    assert inst.enable_enhanced_factors is True
    assert inst.risk_budget.smooth_leverage is True


def test_dmrr_defaults_and_signal_snapshot_checklist() -> None:
    from strategies.soxl_data import CausalMarketFeed
    from strategies.soxl_paradigms import Dual_Mode_Regime_Router

    now_ms = 1_796_611_200_000
    bars_by_tf = {
        tf: bars_from_ohlcv_rows(
            _make_ohlcv(tf=tf, count=100, end_closed_ms=now_ms),
            symbol="SOXL/USDT:USDT",
            timeframe=tf,
            now_ms=now_ms,
        )
        for tf in ("30m", "1h", "4h")
    }
    feed = CausalMarketFeed(bars_by_tf=bars_by_tf, enable_derivatives=False, enable_funding=False)
    strat = Dual_Mode_Regime_Router(feed)
    assert strat.cooldown_bars == 9
    assert strat.enable_bo30_long is False

    scanner = StrategyScanner(
        StrategyScannerConfig(strategy_name="Dual_Mode_Regime_Router", symbol="SOXL/USDT:USDT")
    )
    latest_bar = bars_by_tf["30m"][-1]
    snap = feed.snapshot_for_bar(latest_bar, "30m")
    sig = scanner._compute_signal_snapshot(latest_bar, snap)
    assert len(sig["long_conditions"]) == 6
    assert len(sig["short_conditions"]) == 6
    assert sig["long_score"][1] == 6
    assert sig["short_score"][1] == 6
    assert "regime" in sig["metrics"]


def test_bear_bounce_short_registry_snapshot_and_sub_1x_notional_cap(tmp_path: Path) -> None:
    from exbot.intent import ExecutionMode
    from exbot.risk import AccountRiskPolicy
    from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
    from exbot.store import IntentStore
    from exbot.strategy_scanner import (
        _STRATEGY_SLUGS,
        _STRATEGY_TIMEFRAMES,
        _STRATEGY_TRAIL_ACTIVATION_ATR_MULT,
    )
    from strategies.soxl_common import SizingDecision, _EntryPlan
    from strategies.soxl_data import CausalMarketFeed
    from strategies.soxl_paradigms import STRATEGY_REGISTRY, Bear_BounceShort_30m

    assert "Bear_BounceShort_30m" in STRATEGY_REGISTRY
    assert STRATEGY_REGISTRY["Bear_BounceShort_30m"]["factory"] is Bear_BounceShort_30m
    assert _STRATEGY_SLUGS["Bear_BounceShort_30m"] == "bbss"
    assert _STRATEGY_TIMEFRAMES["Bear_BounceShort_30m"] == ("30m", "1h", "4h")
    assert _STRATEGY_TRAIL_ACTIVATION_ATR_MULT["Bear_BounceShort_30m"] == Decimal("2.6")

    now_ms = 1_796_611_200_000
    bars_by_tf = {
        tf: bars_from_ohlcv_rows(
            _make_ohlcv(tf=tf, count=100, end_closed_ms=now_ms),
            symbol="SOXL/USDT:USDT",
            timeframe=tf,
            now_ms=now_ms,
        )
        for tf in ("30m", "1h", "4h")
    }
    feed = CausalMarketFeed(bars_by_tf=bars_by_tf, enable_derivatives=False, enable_funding=False)
    strat = Bear_BounceShort_30m(feed)

    # Verify true 0.50x de-leveraging floor on high-volatility stop_dist_pct (10%) & Pillar 2 0.60x scaling
    lev_p1_hi_vol = strat._calc_target_leverage(2.4, 0.10, risk_scale=1.0)
    lev_p2_scaled = strat._calc_target_leverage(2.3, 0.06, risk_scale=0.6)
    assert lev_p1_hi_vol == Decimal("0.50")
    assert lev_p2_scaled == Decimal("0.50")

    # Verify /signal snapshot checklist
    scanner = StrategyScanner(
        StrategyScannerConfig(strategy_name="Bear_BounceShort_30m", symbol="SOXL/USDT:USDT")
    )
    latest_bar = bars_by_tf["30m"][-1]
    snap = feed.snapshot_for_bar(latest_bar, "30m")
    sig = scanner._compute_signal_snapshot(latest_bar, snap)
    assert sig["long_score"] == (0, 0)
    assert sig["short_score"][1] == 5

    # Verify _build_intent_from_plan preserves <1.0x notional scaling while keeping intent.leverage >= 1
    store = IntentStore(tmp_path / "bbss.sqlite")
    try:
        runner = ExecutionRunner(
            policy=AccountRiskPolicy(
                max_single_risk_quote=Decimal("10"),
                max_daily_loss_quote=Decimal("20"),
                max_open_positions=2,
                max_leverage=Decimal("2.3"),
                allow_live=False,
            ),
            store=store,
            backend=DryRunBackend(fill_entries_immediately=True),
            config=RunnerConfig(confirm_live=False),
        )
        prec = MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            min_amount=Decimal("0.01"),
        )
        plan = _EntryPlan(
            side=Side.SELL,
            hard_sl=Decimal("21.60"),
            tp1_price=Decimal("18.60"),
            tp2_price=Decimal("16.00"),
            tp1_frac=Decimal("0.50"),
            sizing=SizingDecision(
                accepted=True,
                reject_reason="",
                side=Side.SELL,
                ref_entry=Decimal("20.00"),
                hard_sl=Decimal("21.60"),
                stop_dist_pct=Decimal("0.08"),
                requested_leverage=Decimal("0.60"),
                target_leverage=Decimal("0.60"),
                actual_entry_leverage=Decimal("0.60"),
                qty=Decimal("1.50"),
                notional=Decimal("30.00"),
                conviction_score=1.75,
                conviction_reasons=("htf_supply_bounce_short",),
            ),
            equity_before=Decimal("50"),
            meta={"trail_act_atr_mult": "2.6", "trail_dist_atr_mult": "2.4"},
        )
        intent = scanner._build_intent_from_plan(
            intent_id="bbss-test-1",
            plan=plan,
            entry_bar=Bar(
                ts=latest_bar.ts,
                open=Decimal("20.00"),
                high=Decimal("20.20"),
                low=Decimal("19.90"),
                close=Decimal("20.00"),
                volume=Decimal("1000"),
                symbol="SOXL/USDT:USDT",
                timeframe="30m",
                closed=True,
                quote_volume=Decimal("20000"),
            ),
            precision=prec,
            equity=Decimal("50"),
            runner=runner,
            now_ms=now_ms,
        )
        assert intent is not None
        assert intent.leverage == Decimal("1")
        assert intent.max_notional_quote == Decimal("30.00")
        assert intent.trailing_activation_atr_mult == Decimal("2.6")
        assert intent.trailing_atr_mult == Decimal("2.4")
        assert len(intent.take_profits) == 2
        assert intent.take_profits[0].ratio == Decimal("0.50")
    finally:
        store.close()
