# -*- coding: utf-8 -*-
"""exbot 实盘入口、reconcile_all 盲区修复与 Telegram Bot 通信/暂停继续测试。"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from exbot import (
    AccountRiskPolicy,
    AdapterBackend,
    DryRunBackend,
    ExecutionMode,
    ExecutionRunner,
    IntentRecord,
    IntentStatus,
    IntentStore,
    RunnerConfig,
    TakeProfitTarget,
    TelegramBotController,
    TelegramConfig,
    TelegramNotifier,
    TradeDirection,
    TradeIntent,
    build_live_binance_backend,
    load_binance_secrets,
    load_telegram_config,
    make_live_atr_fn,
    make_live_price_fn,
    run_live_daemon,
)
from exbot.cli import main as cli_main
from exbot.guards import et_to_utc_ms
from exexec.models import MarginMode, MarketPrecision, OrderResult, OrderStatus, Position, Side, Ticker


def _policy(*, allow_live: bool = True) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
        allow_live=allow_live,
        kill_switch=False,
    )


def _soxl_intent(*, intent_id: str = "tg-test-001", dry_run: bool = True) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        symbol="SOXL/USDT:USDT",
        exchange="binance",
        market_type=MarginMode.ISOLATED,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("27.00"),
        take_profits=(
            TakeProfitTarget(price=Decimal("33.00"), ratio=Decimal("0.5")),
            TakeProfitTarget(price=Decimal("36.00"), ratio=Decimal("0.5")),
        ),
        risk_budget_quote=Decimal("100"),
        max_notional_quote=Decimal("1000"),
        leverage=Decimal("3"),
        dry_run=dry_run,
    )


def _soxl_precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )


# ---------------------------------------------------------------------------
# 1(b): reconcile_all ENTERING entry_order_id=None / filled_qty=="0" 盲区修复
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconcile_all_entering_without_fill_does_not_mask_orphan_position(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "orphan_entering.sqlite")
    intent = _soxl_intent(intent_id="ent-blind-001", dry_run=False)
    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ENTERING,
            intent=intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="1.00",
            entry_order_id=None,
            stop_order_id=None,
            tp_order_ids=[],
            filled_qty="0",
            created_ts_ms=1_700_000_000_000,
            updated_ts_ms=1_700_000_000_000,
        )
    )

    mock_adapter = MagicMock()
    mock_adapter.fetch_positions = AsyncMock(
        return_value=[
            Position(
                symbol="SOXL/USDT:USDT",
                side="long",
                contracts=Decimal("5.00"),
                entry_price=Decimal("29.50"),
            )
        ]
    )
    mock_adapter.fetch_open_orders = AsyncMock(return_value=[])

    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )
    summary = await runner.reconcile_all()
    assert summary.has_issues is True
    assert len(summary.orphan_positions) == 1
    assert summary.orphan_positions[0]["symbol"] == "SOXL/USDT:USDT"
    assert summary.orphan_positions[0]["contracts"] == "5.00"
    store.close()


@pytest.mark.asyncio
async def test_reconcile_all_active_record_still_accounts_for_exchange_position(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "active_pos.sqlite")
    intent = _soxl_intent(intent_id="act-pos-001", dry_run=False)
    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="1.00",
            entry_order_id="e-1",
            stop_order_id="sl-1",
            tp_order_ids=[],
            filled_qty="10.00",
            avg_entry_price="30.00",
            created_ts_ms=1_700_000_000_000,
            updated_ts_ms=1_700_000_000_000,
        )
    )

    mock_adapter = MagicMock()
    mock_adapter.fetch_order = AsyncMock(
        side_effect=lambda oid, sym: OrderResult(
            id=oid,
            client_id=None,
            status=OrderStatus.CLOSED if oid == "e-1" else OrderStatus.OPEN,
            side=Side.BUY if oid == "e-1" else Side.SELL,
            price=Decimal("30.00") if oid == "e-1" else Decimal("27.00"),
            amount=Decimal("10.00"),
            filled=Decimal("10.00") if oid == "e-1" else Decimal("0"),
            remaining=Decimal("0") if oid == "e-1" else Decimal("10.00"),
            avg_price=Decimal("30.00") if oid == "e-1" else None,
        )
    )
    mock_adapter.fetch_positions = AsyncMock(
        return_value=[Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("10.00"))]
    )
    mock_adapter.fetch_open_orders = AsyncMock(return_value=[])

    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )
    summary = await runner.reconcile_all()
    assert summary.orphan_positions == ()
    assert summary.has_issues is False
    store.close()


# ---------------------------------------------------------------------------
# 1(a): 受控实盘入口 (.env -> BinanceAdapter -> AdapterBackend) & price_fn/atr_fn
# ---------------------------------------------------------------------------


def test_load_binance_secrets_and_build_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BINANCE_API_KEY", raising=False)
    monkeypatch.delenv("BINANCE_API_SECRET", raising=False)

    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="BINANCE_API_KEY"):
        load_binance_secrets(env_path=empty_env)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "BINANCE_API_KEY=test-key-123\nBINANCE_API_SECRET=test-secret-456\n",
        encoding="utf-8",
    )
    secrets = load_binance_secrets(env_path=env_file)
    assert "test-key-123" not in repr(secrets)
    assert "test-secret-456" not in repr(secrets)
    assert "***" in repr(secrets)

    pytest.importorskip("ccxt")
    backend = build_live_binance_backend(
        "SOXL/USDT:USDT",
        leverage=2,
        secrets=secrets,
    )
    assert isinstance(backend, AdapterBackend)
    assert backend._adapter._is_contract is True
    assert backend._adapter._ex.options.get("defaultType") == "future"


@pytest.mark.asyncio
async def test_live_price_fn_and_atr_fn() -> None:
    mock_adapter = MagicMock()
    mock_adapter.fetch_ticker = AsyncMock(
        return_value=Ticker(
            symbol="SOXL/USDT:USDT",
            last=Decimal("31.25"),
            bid=Decimal("31.20"),
            ask=Decimal("31.30"),
            timestamp=1_700_000_000_000,
        )
    )
    # 30 bars with constant range [29, 31] -> TR = 2.0 -> ATR = 2.0
    ohlcv = [
        [1_700_000_000_000 + i * 3600_000, 30.0, 31.0, 29.0, 30.0, 100.0]
        for i in range(30)
    ]
    mock_adapter.fetch_ohlcv = AsyncMock(return_value=ohlcv)

    backend = AdapterBackend(mock_adapter)
    price_fn = make_live_price_fn(backend)
    atr_fn = make_live_atr_fn(backend, timeframe="4h", period=14)

    px = await price_fn("SOXL/USDT:USDT")
    atr_val = await atr_fn("SOXL/USDT:USDT")
    assert px == Decimal("31.25")
    assert atr_val == Decimal("2.0")


@pytest.mark.asyncio
async def test_run_live_daemon_gate_and_execution(tmp_path: Path) -> None:
    db_path = tmp_path / "daemon.sqlite"
    with pytest.raises(PermissionError, match="confirm_live"):
        await run_live_daemon(
            policy=_policy(allow_live=True),
            state_db=db_path,
            symbol="SOXL/USDT:USDT",
            confirm_live=False,
            enable_telegram=False,
        )

    mock_adapter = MagicMock()
    mock_adapter.load_markets = AsyncMock()
    mock_adapter.market_precision = AsyncMock(return_value=_soxl_precision())
    mock_adapter.fetch_positions = AsyncMock(return_value=[])
    mock_adapter.fetch_open_orders = AsyncMock(return_value=[])
    mock_adapter.fetch_ticker = AsyncMock(
        return_value=Ticker(
            symbol="SOXL/USDT:USDT",
            last=Decimal("30.00"),
            bid=Decimal("29.99"),
            ask=Decimal("30.01"),
            timestamp=1_700_000_000_000,
        )
    )
    mock_adapter.fetch_ohlcv = AsyncMock(
        return_value=[
            [1_700_000_000_000 + i * 3600_000, 30.0, 31.0, 29.0, 30.0, 100.0]
            for i in range(30)
        ]
    )
    mock_adapter.close = AsyncMock()

    summaries = await run_live_daemon(
        policy=_policy(allow_live=True),
        state_db=db_path,
        symbol="SOXL/USDT:USDT",
        confirm_live=True,
        poll_interval_sec=0.05,
        max_iterations=1,
        enable_telegram=False,
        backend_override=AdapterBackend(mock_adapter),
    )
    assert len(summaries) == 1
    assert summaries[0].has_issues is False
    mock_adapter.load_markets.assert_awaited_once()
    mock_adapter.close.assert_awaited_once()


def test_cli_live_run_and_watch_with_mocked_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    intent_path = tmp_path / "live_intent.yaml"
    policy_path = tmp_path / "live_policy.yaml"
    db_path = tmp_path / "cli_live.sqlite"

    intent_path.write_text(
        yaml.safe_dump(_soxl_intent(intent_id="cli-live-001", dry_run=False).to_dict()),
        encoding="utf-8",
    )
    policy_path.write_text(
        yaml.safe_dump(
            {
                "max_single_risk_quote": "500",
                "max_daily_loss_quote": "1500",
                "max_open_positions": 3,
                "max_leverage": "3",
                "allow_live": True,
                "kill_switch": False,
            }
        ),
        encoding="utf-8",
    )

    mock_adapter = MagicMock()
    mock_adapter.load_markets = AsyncMock()
    mock_adapter.prepare_margin = AsyncMock()
    from exexec.models import Balance

    mock_adapter.market_precision = AsyncMock(return_value=_soxl_precision())
    mock_adapter.fetch_balance = AsyncMock(
        return_value={
            "USDT": Balance(
                currency="USDT",
                free=Decimal("10000"),
                used=Decimal("0"),
                total=Decimal("10000"),
            )
        }
    )
    mock_adapter.fetch_ticker = AsyncMock(
        return_value=Ticker(
            symbol="SOXL/USDT:USDT",
            last=Decimal("30.00"),
            bid=Decimal("29.99"),
            ask=Decimal("30.01"),
            timestamp=1_700_000_000_000,
        )
    )
    mock_adapter.fetch_ohlcv = AsyncMock(
        return_value=[
            [1_700_000_000_000 + i * 3600_000, 30.0, 31.0, 29.0, 30.0, 100.0]
            for i in range(30)
        ]
    )
    tp_seq = 0

    def _create_order(req: Any) -> OrderResult:
        nonlocal tp_seq
        if getattr(req, "reduce_only", False):
            tp_seq += 1
            return OrderResult(
                id=f"live-tp-{tp_seq}",
                client_id=None,
                status=OrderStatus.OPEN,
                side=req.side,
                price=req.price,
                amount=req.qty,
                filled=Decimal("0"),
                remaining=req.qty,
            )
        return OrderResult(
            id="live-ent-1",
            client_id=None,
            status=OrderStatus.CLOSED,
            side=Side.BUY,
            price=Decimal("30.00"),
            amount=Decimal("33.33"),
            filled=Decimal("33.33"),
            remaining=Decimal("0"),
            avg_price=Decimal("30.00"),
        )

    mock_adapter.create_order = AsyncMock(side_effect=_create_order)
    mock_adapter.create_stop_limit_order = AsyncMock(
        return_value=OrderResult(
            id="live-sl-1",
            client_id=None,
            status=OrderStatus.OPEN,
            side=Side.SELL,
            price=Decimal("26.94"),
            amount=Decimal("33.33"),
            filled=Decimal("0"),
            remaining=Decimal("33.33"),
            stop_price=Decimal("27.00"),
        )
    )
    mock_adapter.fetch_order = AsyncMock(
        side_effect=lambda oid, sym: OrderResult(
            id=oid,
            client_id=None,
            status=OrderStatus.CLOSED if oid == "live-ent-1" else OrderStatus.OPEN,
            side=Side.BUY if oid == "live-ent-1" else Side.SELL,
            price=Decimal("30.00"),
            amount=Decimal("33.33"),
            filled=Decimal("33.33") if oid == "live-ent-1" else Decimal("0"),
            remaining=Decimal("0") if oid == "live-ent-1" else Decimal("33.33"),
            avg_price=Decimal("30.00") if oid == "live-ent-1" else None,
        )
    )
    mock_adapter.fetch_positions = AsyncMock(
        return_value=[Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("33.33"))]
    )
    mock_adapter.fetch_open_orders = AsyncMock(return_value=[])
    mock_adapter.close = AsyncMock()

    monkeypatch.setattr(
        "exbot.cli.build_live_binance_backend",
        lambda *a, **kw: AdapterBackend(mock_adapter),
    )

    ts_mid = str(et_to_utc_ms(2026, 7, 20, 12, 0))
    rc_run = cli_main(
        [
            "run",
            "--intent",
            str(intent_path),
            "--policy",
            str(policy_path),
            "--state-db",
            str(db_path),
            "--ts-ms",
            ts_mid,
            "--live",
            "--confirm-live",
            "--no-telegram",
            "--json",
        ]
    )
    assert rc_run == 0
    out_run = capsys.readouterr().out
    assert '"status": "active"' in out_run

    rc_watch = cli_main(
        [
            "watch",
            "--policy",
            str(policy_path),
            "--state-db",
            str(db_path),
            "--interval",
            "0.05",
            "--max-iterations",
            "1",
            "--ts-ms",
            ts_mid,
            "--live",
            "--confirm-live",
            "--no-telegram",
            "--json",
        ]
    )
    assert rc_watch == 0
    out_watch = capsys.readouterr().out
    assert '"live": true' in out_watch


# ---------------------------------------------------------------------------
# 2: Telegram Bot 通知（错误/信号/出入场/止盈止损）与手动 /pause /resume
# ---------------------------------------------------------------------------


def test_load_telegram_config_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.delenv("TELEGRAM_ALLOWED_CHAT_IDS", raising=False)

    empty_env = tmp_path / ".env.no_tg"
    empty_env.write_text("BINANCE_API_KEY=abc\n", encoding="utf-8")
    assert load_telegram_config(env_path=empty_env) is None

    tg_env = tmp_path / ".env.tg"
    tg_env.write_text(
        "TELEGRAM_BOT_TOKEN=123456:SECRET_TOKEN\n"
        "TELEGRAM_CHAT_ID=998877\n"
        "TELEGRAM_ALLOWED_CHAT_IDS=112233\n",
        encoding="utf-8",
    )
    cfg = load_telegram_config(env_path=tg_env)
    assert cfg is not None
    assert "SECRET_TOKEN" not in repr(cfg)
    assert cfg.is_authorized("998877") is True
    assert cfg.is_authorized(112233) is True
    assert cfg.is_authorized("000000") is False


@pytest.mark.asyncio
async def test_telegram_notifier_receives_signals_entries_sl_tp_exits_and_errors(
    tmp_path: Path,
) -> None:
    sent: List[tuple[str, str]] = []
    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001")
    notifier = TelegramNotifier(cfg, send_fn=lambda cid, txt: sent.append((cid, txt)))

    store = IntentStore(tmp_path / "tg_notify.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    backend.set_price("SOXL/USDT:USDT", Decimal("30.00"))
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=backend,
        notifier=notifier,
    )

    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    intent = replace(
        _soxl_intent(intent_id="tg-flow-001", dry_run=True),
        trailing_atr_mult=Decimal("2.0"),
    )
    await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert any("入场成交" in msg and "27.00" in msg and "33.00" in msg for _, msg in sent)

    await runner.update_trailing_stop(
        "tg-flow-001",
        reference_price=Decimal("34.00"),
        atr=Decimal("1.00"),
        precision=_soxl_precision(),
        ts_ms=ts_mid + 60_000,
    )
    assert any("止损已更新" in msg and "新止损价" in msg for _, msg in sent)

    await runner.force_exit_intent(
        "tg-flow-001",
        reason="manual_test_exit",
        precision=_soxl_precision(),
        ts_ms=ts_mid + 120_000,
    )
    assert any("平仓结案" in msg and "manual_test_exit" in msg for _, msg in sent)

    # Error notification when submit fails / notifier redacts token on send failure
    bad_notifier = TelegramNotifier(
        cfg,
        send_fn=lambda _cid, _txt: (_ for _ in ()).throw(
            RuntimeError("https://api.telegram.org/bot123:ABC/sendMessage failed")
        ),
    )
    ok = await bad_notifier.send_text("hello")
    assert ok is False
    assert bad_notifier.last_error is not None
    assert "123:ABC" not in bad_notifier.last_error
    assert "***" in bad_notifier.last_error
    store.close()


@pytest.mark.asyncio
async def test_telegram_controller_pause_resume_and_status(tmp_path: Path) -> None:
    sent: List[tuple[str, str]] = []
    sent_markups: List[tuple[str, str, Optional[Dict[str, Any]]]] = []
    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001", allowed_user_ids={1001})

    updates_queue: List[List[Dict[str, Any]]] = [
        [
            {"update_id": 1, "message": {"chat": {"id": 9999}, "from": {"id": 9999}, "text": "/pause"}},  # unauthorized
            {"update_id": 2, "message": {"chat": {"id": 1001}, "from": {"id": 1001}, "text": "/pause"}},
        ],
        [
            {"update_id": 3, "message": {"chat": {"id": 1001}, "from": {"id": 1001}, "text": "/status"}},
        ],
        [
            {"update_id": 4, "message": {"chat": {"id": 1001}, "from": {"id": 1001}, "text": "/resume"}},
        ],
    ]

    def _poll(_offset: Optional[int], _timeout: int) -> List[Dict[str, Any]]:
        return updates_queue.pop(0) if updates_queue else []

    ctrl = TelegramBotController(
        cfg,
        send_markup_fn=lambda cid, txt, rm: (
            sent.append((cid, txt)),
            sent_markups.append((cid, txt, dict(rm) if rm else None)),
        ),
        poll_fn=_poll,
    )
    store = IntentStore(tmp_path / "tg_ctrl.sqlite")
    backend = DryRunBackend()
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=backend,
        notifier=ctrl.notifier,
    )

    # Batch 1: unauthorized /pause ignored, authorized /pause pauses runner
    await ctrl.poll_once(runner)
    assert runner.paused is True
    assert len(sent) == 1
    assert "暂停" in sent[0][1]

    # While paused, submit_intent is rejected with runner_paused
    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    rejected = await runner.submit_intent(
        _soxl_intent(intent_id="paused-rej-001", dry_run=True),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rejected.status == IntentStatus.REJECTED
    assert rejected.reject_reason == "runner_paused"

    # run_loop skips reconcile_all while paused
    summaries_paused = await runner.run_loop(
        poll_interval_sec=0.01,
        max_iterations=1,
    )
    assert len(summaries_paused) == 1
    assert summaries_paused[0].checked_intents == 0

    # Batch 2: /status reports PAUSED
    await ctrl.poll_once(runner)
    assert any("PAUSED" in msg for _, msg in sent)

    # Batch 3: /resume requires 60s nonce inline confirmation (P0-10)
    await ctrl.poll_once(runner)
    assert runner.paused is True
    rc_cb = sent_markups[-1][2]["inline_keyboard"][0][0]["callback_data"]
    assert rc_cb.startswith("rc:")
    updates_queue.append(
        [
            {
                "update_id": 5,
                "callback_query": {
                    "id": "cb-resume-ok",
                    "from": {"id": 1001},
                    "message": {"message_id": 20, "chat": {"id": 1001}},
                    "data": rc_cb,
                },
            }
        ]
    )
    await ctrl.poll_once(runner)
    assert runner.paused is False
    assert any("恢复" in msg for _, msg in sent)

    # Now submit_intent succeeds
    accepted = await runner.submit_intent(
        _soxl_intent(intent_id="resumed-ok-001", dry_run=True),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert accepted.status == IntentStatus.ACTIVE
    store.close()


@pytest.mark.asyncio
async def test_async_fill_breakeven_expire_notifications_and_tg_get_updates_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json as json_mod
    import requests as requests_mod

    # 1. Verify _sync_get_updates serializes allowed_updates as a JSON array string
    captured_params: Dict[str, Any] = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> Dict[str, Any]:
            return {"ok": True, "result": []}

    def _fake_get(url: str, *, params: Dict[str, Any], timeout: float) -> _FakeResp:
        captured_params.update(params)
        return _FakeResp()

    monkeypatch.setattr(requests_mod, "get", _fake_get)
    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001")
    ctrl = TelegramBotController(cfg)
    updates = ctrl._sync_get_updates(offset=42, timeout_sec=10)
    assert updates == []
    assert isinstance(captured_params["allowed_updates"], str)
    assert json_mod.loads(captured_params["allowed_updates"]) == [
        "message",
        "callback_query",
    ]

    # 2. Verify async entry fill + TP1 breakeven + expire notifications
    sent: List[tuple[str, str]] = []
    notifier = TelegramNotifier(cfg, send_fn=lambda cid, txt: sent.append((cid, txt)))
    store = IntentStore(tmp_path / "async_notify.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    backend.set_price("SOXL/USDT:USDT", Decimal("30.00"))
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=backend,
        notifier=notifier,
    )

    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    intent = _soxl_intent(intent_id="async-fill-001", dry_run=True)
    rec = await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    assert rec.status == IntentStatus.ENTERING
    assert any("策略信号触发" in msg for _, msg in sent)

    # Simulate entry fill and reconcile -> should notify entry_filled with SL/TP
    backend.simulate_fill(rec.entry_order_id, Decimal("30.00"))
    rec2 = await runner.reconcile_intent(
        "async-fill-001",
        precision=_soxl_precision(),
        ts_ms=ts_mid + 10_000,
    )
    assert rec2.status == IntentStatus.ACTIVE
    assert any("入场成交" in msg and "止损价" in msg for _, msg in sent)

    # Simulate TP1 fill and reconcile -> should notify stop_loss_updated (breakeven)
    backend.simulate_fill(rec2.tp_order_ids[0], Decimal("33.00"))
    await runner.reconcile_intent(
        "async-fill-001",
        precision=_soxl_precision(),
        ts_ms=ts_mid + 20_000,
    )
    assert any("止损已更新" in msg and "保本" in msg for _, msg in sent)

    # Simulate expiration of another ENTERING intent -> should notify signal_expired
    exp_intent = replace(
        _soxl_intent(intent_id="async-exp-001", dry_run=True),
        expires_at_ms=ts_mid + 30_000,
    )
    await runner.submit_intent(
        exp_intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    await runner._expire_stale_entering_intents(ts_mid + 40_000)
    assert any("入场挂单超时" in msg and "async-exp-001" in msg for _, msg in sent)

    # 3. Verify make_live_atr_fn requires period + 2 bars so unclosed bar is never used
    mock_adapter = MagicMock()
    mock_adapter.fetch_ohlcv = AsyncMock(
        return_value=[[1_700_000_000_000 + i * 3600_000, 30.0, 31.0, 29.0, 30.0, 100.0] for i in range(15)]
    )
    atr_fn = make_live_atr_fn(AdapterBackend(mock_adapter), timeframe="4h", period=14)
    with pytest.raises(RuntimeError, match="已收盘 K 线不足"):
        await atr_fn("SOXL/USDT:USDT")

    store.close()


# ---------------------------------------------------------------------------
# 3: Telegram Menu (setMyCommands), 交互式内联键盘与回调动作测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_telegram_sync_menu_and_message_not_modified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests as requests_mod

    calls: List[tuple[str, Dict[str, Any]]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: Dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise requests_mod.HTTPError(f"HTTP {self.status_code}")

        def json(self) -> Dict[str, Any]:
            return self._payload

    def _fake_post(url: str, *, json: Dict[str, Any], timeout: float) -> _FakeResp:
        method = url.rsplit("/", 1)[-1]
        calls.append((method, json))
        if method == "editMessageText":
            return _FakeResp(
                400,
                {"ok": False, "description": "Bad Request: message is not modified"},
            )
        return _FakeResp(200, {"ok": True, "result": True})

    monkeypatch.setattr(requests_mod, "post", _fake_post)
    cfg = TelegramConfig(bot_token="123:SECRET", chat_id="1001")
    ctrl = TelegramBotController(cfg)

    ok = await ctrl.sync_menu()
    assert ok is True
    assert [m for m, _ in calls] == ["setMyCommands", "setChatMenuButton"]
    cmds = calls[0][1]["commands"]
    assert any(c["command"] == "menu" for c in cmds)
    assert any(c["command"] == "positions" for c in cmds)
    assert calls[1][1]["menu_button"] == {"type": "commands"}

    # "message is not modified" should be treated as benign True
    edit_ok = await ctrl.notifier.edit_message_text("1001", 99, "same text")
    assert edit_ok is True


@pytest.mark.asyncio
async def test_telegram_interactive_menu_callbacks_and_two_step_actions(
    tmp_path: Path,
) -> None:
    sent_markups: List[tuple[str, str, Optional[Dict[str, Any]]]] = []
    edited_markups: List[tuple[str, int, str, Optional[Dict[str, Any]]]] = []
    answered_cbs: List[tuple[str, Optional[str], bool]] = []

    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001", allowed_user_ids={1001})
    long_id = "intent-very-long-identifier-" + ("x" * 60)

    updates_queue: List[List[Dict[str, Any]]] = []

    ctrl = TelegramBotController(
        cfg,
        send_markup_fn=lambda cid, txt, rm: sent_markups.append(
            (cid, txt, dict(rm) if rm else None)
        ),
        edit_fn=lambda cid, mid, txt, rm: edited_markups.append(
            (cid, mid, txt, dict(rm) if rm else None)
        ),
        answer_cb_fn=lambda cbid, txt, alert: answered_cbs.append((cbid, txt, alert)),
        poll_fn=lambda _off, _to: updates_queue.pop(0) if updates_queue else [],
    )

    store = IntentStore(tmp_path / "tg_menu.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    backend.set_price("SOXL/USDT:USDT", Decimal("30.00"))
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=backend,
        notifier=ctrl.notifier,
    )

    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    await runner.submit_intent(
        _soxl_intent(intent_id=long_id, dry_run=True),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    # Notification should include inline keyboard with contextual intent detail button
    assert any(rm is not None and "inline_keyboard" in rm for _, _, rm in sent_markups)
    notif_rm = sent_markups[-1][2]
    assert notif_rm is not None
    assert notif_rm["inline_keyboard"][0][0]["callback_data"].startswith("iv:#")

    # 1. /menu command renders main menu with inline buttons
    updates_queue.append(
        [{"update_id": 10, "message": {"chat": {"id": 1001}, "text": "/menu"}}]
    )
    assert await ctrl.poll_once(runner) == 1
    assert any("主控菜单" in txt and rm is not None for _, txt, rm in sent_markups)

    # 2. Unauthorized callback_query is rejected and does not mutate runner
    updates_queue.append(
        [
            {
                "update_id": 11,
                "callback_query": {
                    "id": "cb-unauth",
                    "from": {"id": 9999},
                    "message": {"message_id": 50, "chat": {"id": 9999}},
                    "data": "action:pause",
                },
            }
        ]
    )
    await ctrl.poll_once(runner)
    assert runner.paused is False
    assert ("cb-unauth", "未授权会话", True) in answered_cbs

    # 3. Authorized menu navigation: positions -> intent detail -> two-step cancel
    updates_queue.append(
        [
            {
                "update_id": 12,
                "callback_query": {
                    "id": "cb-pos",
                    "message": {"message_id": 51, "chat": {"id": 1001}},
                    "data": "menu:positions",
                },
            }
        ]
    )
    await ctrl.poll_once(runner)
    pos_edit = edited_markups[-1]
    assert "在途/活跃意图列表" in pos_edit[2]
    # Extract encoded callback_data for long_id (must be <= 64 bytes!)
    iv_cb = pos_edit[3]["inline_keyboard"][0][0]["callback_data"]
    assert len(iv_cb.encode("utf-8")) <= 64
    assert iv_cb.startswith("iv:#")

    # Click intent detail
    updates_queue.append(
        [
            {
                "update_id": 13,
                "callback_query": {
                    "id": "cb-iv",
                    "message": {"message_id": 51, "chat": {"id": 1001}},
                    "data": iv_cb,
                },
            }
        ]
    )
    await ctrl.poll_once(runner)
    detail_edit = edited_markups[-1]
    assert long_id in detail_edit[2]
    ica_cb = detail_edit[3]["inline_keyboard"][0][0]["callback_data"]
    assert ica_cb.startswith("ica:#")

    # Step 1: ask cancel (should NOT cancel yet)
    updates_queue.append(
        [
            {
                "update_id": 14,
                "callback_query": {
                    "id": "cb-ica",
                    "from": {"id": 1001},
                    "message": {"message_id": 51, "chat": {"id": 1001}},
                    "data": ica_cb,
                },
            }
        ]
    )
    await ctrl.poll_once(runner)
    assert store.get_intent(long_id).status == IntentStatus.ENTERING
    icd_cb = edited_markups[-1][3]["inline_keyboard"][0][0]["callback_data"]

    # Step 2: confirm cancel
    updates_queue.append(
        [
            {
                "update_id": 15,
                "callback_query": {
                    "id": "cb-icd",
                    "from": {"id": 1001},
                    "message": {"message_id": 51, "chat": {"id": 1001}},
                    "data": icd_cb,
                },
            }
        ]
    )
    await ctrl.poll_once(runner)
    assert store.get_intent(long_id).status == IntentStatus.CLOSED

    # 4. /pnl, /reconcile, and two-step panic
    await runner.submit_intent(
        _soxl_intent(intent_id="tg-panic-001", dry_run=True),
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        ts_ms=ts_mid,
    )
    updates_queue.append(
        [
            {"update_id": 16, "message": {"chat": {"id": 1001}, "text": "/pnl"}},
            {"update_id": 17, "message": {"chat": {"id": 1001}, "text": "/reconcile"}},
            {
                "update_id": 18,
                "callback_query": {
                    "id": "cb-panic",
                    "from": {"id": 1001},
                    "message": {"message_id": 52, "chat": {"id": 1001}},
                    "data": "action:panic_exec",
                },
            },
        ]
    )
    assert await ctrl.poll_once(runner) == 3
    assert any("盈亏与风控概览" in txt for _, txt, _ in sent_markups)
    assert any("对账巡检完成" in txt for _, txt, _ in sent_markups)
    assert runner.paused is True
    assert store.get_intent("tg-panic-001").status == IntentStatus.CLOSED
    store.close()


def test_cli_tg_menu_subcommand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr("exbot.cli.load_telegram_config", lambda: None)
    assert cli_main(["tg-menu", "--json"]) == 1
    capsys.readouterr()

    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001")
    monkeypatch.setattr("exbot.cli.load_telegram_config", lambda: cfg)
    monkeypatch.setattr(
        "exbot.cli.TelegramBotController.sync_menu",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        "exbot.cli.TelegramNotifier.send_text",
        AsyncMock(return_value=True),
    )
    db_path = tmp_path / "tg_cli.sqlite"
    rc = cli_main(["tg-menu", "--state-db", str(db_path), "--send-menu", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"menu_synced": true' in out
    assert '"menu_sent": true' in out


@pytest.mark.asyncio
async def test_telegram_positions_pagination_and_active_force_exit_flow(
    tmp_path: Path,
) -> None:
    sent_markups: List[tuple[str, str, Optional[Dict[str, Any]]]] = []
    edited_markups: List[tuple[str, int, str, Optional[Dict[str, Any]]]] = []
    answered_cbs: List[tuple[str, Optional[str], bool]] = []
    updates_queue: List[List[Dict[str, Any]]] = []

    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001", allowed_user_ids={1001})
    ctrl = TelegramBotController(
        cfg,
        send_markup_fn=lambda cid, txt, rm: sent_markups.append(
            (cid, txt, dict(rm) if rm else None)
        ),
        edit_fn=lambda cid, mid, txt, rm: edited_markups.append(
            (cid, mid, txt, dict(rm) if rm else None)
        ),
        answer_cb_fn=lambda cbid, txt, alert: answered_cbs.append((cbid, txt, alert)),
        poll_fn=lambda _off, _to: updates_queue.pop(0) if updates_queue else [],
    )

    store = IntentStore(tmp_path / "tg_page_exit.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    backend.set_price("SOXL/USDT:USDT", Decimal("30.00"))
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(
            max_single_risk_quote=Decimal("500"),
            max_daily_loss_quote=Decimal("1500"),
            max_open_positions=10,
            max_leverage=Decimal("3"),
            allow_live=False,
            kill_switch=False,
        ),
        store=store,
        backend=backend,
        notifier=ctrl.notifier,
    )

    ts_mid = et_to_utc_ms(2026, 7, 20, 12, 0)
    for i in range(8):
        await runner.submit_intent(
            _soxl_intent(intent_id=f"page-int-{i:02d}", dry_run=True),
            precision=_soxl_precision(),
            reference_price=Decimal("30.00"),
            ts_ms=ts_mid + i * 1000,
        )

    # 1. /positions shows page 1/2 (6 items) + next page button
    updates_queue.append(
        [{"update_id": 1, "message": {"chat": {"id": 1001}, "text": "/positions"}}]
    )
    await ctrl.poll_once(runner)
    page1_txt, page1_rm = sent_markups[-1][1], sent_markups[-1][2]
    assert "第 1/2 页，共 8 笔" in page1_txt
    assert page1_rm is not None
    flat_cbs = [btn["callback_data"] for row in page1_rm["inline_keyboard"] for btn in row]
    assert "menu:positions:1" in flat_cbs

    # 2. Navigate to page 2/2 -> shows remaining 2 items + prev page button
    updates_queue.append(
        [
            {
                "update_id": 2,
                "callback_query": {
                    "id": "cb-p2",
                    "message": {"message_id": 88, "chat": {"id": 1001}},
                    "data": "menu:positions:1",
                },
            }
        ]
    )
    await ctrl.poll_once(runner)
    page2_txt, page2_rm = edited_markups[-1][2], edited_markups[-1][3]
    assert "第 2/2 页，共 8 笔" in page2_txt
    assert page2_rm is not None
    flat_cbs2 = [btn["callback_data"] for row in page2_rm["inline_keyboard"] for btn in row]
    assert "menu:positions:0" in flat_cbs2

    # 3. /exit <id> requires two-step confirmation; unknown id is safely reported
    updates_queue.append(
        [
            {"update_id": 3, "message": {"chat": {"id": 1001}, "from": {"id": 1001}, "text": "/exit missing-id"}},
            {"update_id": 4, "message": {"chat": {"id": 1001}, "from": {"id": 1001}, "text": "/exit page-int-00"}},
        ]
    )
    await ctrl.poll_once(runner)
    assert "未找到意图: missing-id" in sent_markups[-2][1]
    assert "确认限价平仓意图 page-int-00" in sent_markups[-1][1]
    assert store.get_intent("page-int-00").status == IntentStatus.ACTIVE
    ied_cb = sent_markups[-1][2]["inline_keyboard"][0][0]["callback_data"]
    assert ied_cb == "ied:page-int-00"

    # 4. Confirm force exit via ied:page-int-00 -> closes ACTIVE intent
    updates_queue.append(
        [
            {
                "update_id": 5,
                "callback_query": {
                    "id": "cb-ied",
                    "from": {"id": 1001},
                    "message": {"message_id": 89, "chat": {"id": 1001}},
                    "data": ied_cb,
                },
            }
        ]
    )
    await ctrl.poll_once(runner)
    assert store.get_intent("page-int-00").status == IntentStatus.CLOSED
    assert "已限价平仓意图: page-int-00" in edited_markups[-1][2]

    # 5. Panic on remaining ACTIVE intents triggers force_exit_intent on all of them
    updates_queue.append(
        [
            {
                "update_id": 6,
                "callback_query": {
                    "id": "cb-panic-active",
                    "from": {"id": 1001},
                    "message": {"message_id": 90, "chat": {"id": 1001}},
                    "data": "action:panic_exec",
                },
            }
        ]
    )
    await ctrl.poll_once(runner)
    assert runner.paused is True
    assert "市价强平: 7 笔" in edited_markups[-1][2]
    assert store.list_non_terminal_intents() == []
    store.close()


@pytest.mark.asyncio
async def test_telegram_drain_stale_updates_skips_backlog_on_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: List[tuple[Optional[int], int]] = []

    def _fake_sync_get(
        self: TelegramBotController,
        offset: Optional[int],
        timeout_sec: int,
    ) -> List[Dict[str, Any]]:
        calls.append((offset, timeout_sec))
        if offset == -1:
            return [{"update_id": 777, "message": {"chat": {"id": 1001}, "text": "/status"}}]
        return []

    monkeypatch.setattr(TelegramBotController, "_sync_get_updates", _fake_sync_get)
    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001")
    ctrl = TelegramBotController(cfg)
    new_offset = await ctrl.drain_stale_updates()
    assert new_offset == 778
    assert ctrl._offset == 778
    assert calls == [(-1, 0), (778, 0)]


@pytest.mark.asyncio
async def test_telegram_menu_and_signal_command_show_current_vs_target_conditions(
    tmp_path: Path,
) -> None:
    sent_markups: List[tuple[str, str, Optional[Dict[str, Any]]]] = []
    edited_markups: List[tuple[str, int, str, Optional[Dict[str, Any]]]] = []

    class _FakeScanner:
        def __init__(self) -> None:
            self.enabled = True
            self.refreshed = 0
            self.snap = {
                "strategy_name": "Regime_Breakout_OI_Trend",
                "symbol": "SOXL/USDT:USDT",
                "exec_timeframe": "1h",
                "bar_ts": 1_796_600_000_000,
                "bar_time_utc": "2026-12-07 03:00 UTC",
                "bar_time_bj": "12-07 11:00 BJ",
                "close": 36.87,
                "open": 37.10,
                "blocked_session": True,
                "session_label": "周末休市过滤 (流动性稀疏)",
                "summary_line": "$36.87 | 20h通道[35.80, 39.20] | 多 1/6 · 空 3/6 | ⏸️时段过滤",
                "metrics": {
                    "channel": {"lo": 35.80, "hi": 39.20, "bars": 20},
                    "1h": {"ema20": 37.10, "ema50": 37.80, "adx14": 21.3, "rsi14": 39.5, "vol_ratio": 0.85},
                    "4h": {"ema20": 38.20, "ema50": 40.10, "rsi14": 35.2, "macd_hist": -0.142},
                },
                "long_conditions": [
                    {"label": "允许交易时段", "met": False, "current": "周末休市过滤", "target": "非周末/非盘后"},
                    {"label": "突破20h上轨并收阳", "met": False, "current": "$36.87 (阴/平)", "target": "> $39.20"},
                ],
                "short_conditions": [
                    {"label": "允许交易时段", "met": False, "current": "周末休市过滤", "target": "非周末/非盘后"},
                    {"label": "1h空头排列", "met": True, "current": "E20=37.10/E50=37.80", "target": "E20 < E50"},
                ],
                "long_score": (0, 2),
                "short_score": (1, 2),
                "notes": [],
            }

        def status_summary(self) -> Dict[str, Any]:
            return {
                "enabled": self.enabled,
                "strategy_name": "Regime_Breakout_OI_Trend",
                "symbol": "SOXL/USDT:USDT",
                "exec_timeframe": "1h",
                "last_status": "no_signal",
                "last_scan_iso": "2026-12-07 03:50:34 UTC",
                "signal_summary": self.snap["summary_line"],
                "signal_snapshot": self.snap,
            }

        async def refresh_signal_snapshot(self, runner: Any) -> Dict[str, Any]:
            self.refreshed += 1
            self.snap["close"] = 36.95
            return self.snap

    ctrl = TelegramBotController(
        TelegramConfig(bot_token="123:ABC", chat_id="1001"),
        send_markup_fn=lambda cid, txt, rm: sent_markups.append(
            (cid, txt, dict(rm) if rm else None)
        ),
        edit_fn=lambda cid, mid, txt, rm: edited_markups.append(
            (cid, mid, txt, dict(rm) if rm else None)
        ),
        answer_cb_fn=lambda cbid, txt, alert: None,
    )
    store = IntentStore(tmp_path / "tg_signal.sqlite")
    runner = ExecutionRunner(
        policy=AccountRiskPolicy(
            max_single_risk_quote=Decimal("1.00"),
            max_daily_loss_quote=Decimal("2.00"),
            max_open_positions=1,
            max_leverage=Decimal("1.5"),
            allow_live=False,
        ),
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False),
    )
    scanner = _FakeScanner()
    runner._strategy_scanner = scanner

    # /menu includes signal summary & "📡 信号状态" button
    await ctrl.handle_command(runner, "1001", "/menu")
    menu_txt, menu_mk = sent_markups[-1][1], sent_markups[-1][2]
    assert "信号进度: $36.87 | 20h通道[35.80, 39.20]" in menu_txt
    flat_cbs = [btn["callback_data"] for row in menu_mk["inline_keyboard"] for btn in row]
    assert "menu:signal" in flat_cbs

    # /signal shows detailed current vs target conditions
    await ctrl.handle_command(runner, "1001", "/signal")
    sig_txt, sig_mk = sent_markups[-1][1], sent_markups[-1][2]
    assert "📡 策略信号与市场状态 (SOXL/USDT:USDT)" in sig_txt
    assert "📈 目标多头条件 (0/2)" in sig_txt
    assert "📉 目标空头条件 (1/2)" in sig_txt
    assert "突破20h上轨并收阳" in sig_txt
    assert "目标: > $39.20" in sig_txt

    # action:refresh_signal triggers live refresh and updates message
    await ctrl.handle_callback(runner, "1001", 99, "action:refresh_signal", callback_query_id="cb-ref")
    assert scanner.refreshed == 1
    assert "$36.95" in edited_markups[-1][2]
    store.close()


@pytest.mark.asyncio
async def test_telegram_live_positions_unrealized_and_target_pnl(tmp_path: Path) -> None:
    sent_markups: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []
    edited_markups: List[Tuple[str, int, str, Optional[Dict[str, Any]]]] = []

    class _MockNotifier:
        async def send_text(
            self,
            text: str,
            chat_id: Optional[str] = None,
            reply_markup: Optional[Dict[str, Any]] = None,
        ) -> Optional[int]:
            sent_markups.append((str(chat_id or ""), text, reply_markup))
            return len(sent_markups)

        async def edit_message_text(
            self,
            chat_id: str | int,
            message_id: int,
            text: str,
            reply_markup: Optional[Dict[str, Any]] = None,
        ) -> bool:
            edited_markups.append((str(chat_id), message_id, text, reply_markup))
            return True

        async def answer_callback_query(
            self,
            callback_query_id: str,
            text: Optional[str] = None,
            show_alert: bool = False,
        ) -> None:
            return None

    store = IntentStore(tmp_path / "livepos.sqlite")
    backend = DryRunBackend()
    backend.simulated_prices["SOXL/USDT:USDT"] = Decimal("36.50")
    backend.simulated_positions = [
        Position(
            symbol="SOXL/USDT:USDT",
            side="long",
            contracts=Decimal("2.0"),
            contract_size=Decimal("1"),
            notional=Decimal("73.00"),
            entry_price=Decimal("35.00"),
            mark_price=Decimal("36.50"),
            liquidation_price=Decimal("24.00"),
            unrealized_pnl=Decimal("3.00"),
            leverage=Decimal("3"),
            margin_mode=MarginMode.ISOLATED,
        )
    ]

    intent = TradeIntent(
        intent_id="livepos-001",
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        market_type=MarginMode.ISOLATED,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("35.00"),
        stop_loss=Decimal("33.50"),
        take_profits=(
            TakeProfitTarget(price=Decimal("38.00"), ratio=Decimal("0.5")),
            TakeProfitTarget(price=Decimal("40.00"), ratio=Decimal("0.5")),
        ),
        risk_budget_quote=Decimal("5"),
        max_notional_quote=Decimal("100"),
        leverage=Decimal("3"),
        dry_run=True,
    )
    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ACTIVE,
            intent=intent,
            dry_run=True,
            suggested_qty="2.0",
            effective_leverage="3",
            filled_qty="2.0",
            avg_entry_price="35.00",
            realized_pnl="0.50",
        )
    )

    runner = ExecutionRunner(
        policy=AccountRiskPolicy(
            max_single_risk_quote=Decimal("10.00"),
            max_daily_loss_quote=Decimal("20.00"),
            max_open_positions=3,
            max_leverage=Decimal("5"),
            allow_live=False,
        ),
        store=store,
        backend=backend,
        config=RunnerConfig(confirm_live=False),
    )
    ctrl = TelegramBotController(
        TelegramConfig(bot_token="123:ABC", chat_id="1001"),
        notifier=_MockNotifier(),  # type: ignore[arg-type]
    )

    # 1. Main menu has live_positions button
    await ctrl.handle_command(runner, "1001", "/menu")
    menu_mk = sent_markups[-1][2]
    assert menu_mk is not None
    flat_cbs = [btn["callback_data"] for row in menu_mk["inline_keyboard"] for btn in row]
    assert "menu:live_positions" in flat_cbs

    # 2. /livepos shows live position, unrealized PnL, ROE, SL/TP target PnL & R:R
    await ctrl.handle_command(runner, "1001", "/livepos")
    lp_txt, lp_mk = sent_markups[-1][1], sent_markups[-1][2]
    assert "📈 实时持仓与目标损益" in lp_txt
    assert "SOXL/USDT:USDT · LONG" in lp_txt
    assert "实时浮动损益: 🟢 +3.00 USDT" in lp_txt
    assert "ROE" in lp_txt
    assert "强平参考价: $24.00" in lp_txt
    assert "止损目标 SL: $33.50" in lp_txt
    assert "🔴 -3.00 USDT" in lp_txt
    assert "止盈 TP1 (50%): $38.00" in lp_txt
    assert "止盈 TP2 (50%): $40.00" in lp_txt
    assert "全部TP合计目标: 🟢 +8.00 USDT | 盈亏比: 2.67R" in lp_txt
    assert lp_mk is not None
    lp_cbs = [btn["callback_data"] for row in lp_mk["inline_keyboard"] for btn in row]
    assert "iv:livepos-001" in lp_cbs

    # 3. Intent detail (iv:) also includes live price, unrealized PnL, and target PnL
    await ctrl.handle_callback(runner, "1001", 88, "iv:livepos-001", callback_query_id="cb-iv")
    iv_txt = edited_markups[-1][2]
    assert "当前标记/最新价: $36.50" in iv_txt
    assert "实时浮动损益: 🟢 +3.00 USDT" in iv_txt
    assert "目标损益测算:" in iv_txt
    assert "全部TP合计目标: 🟢 +8.00 USDT" in iv_txt

    # 4. /pnl includes unrealized PnL alongside realized PnL
    await ctrl.handle_command(runner, "1001", "/pnl")
    pnl_txt = sent_markups[-1][1]
    assert "当前未实现(浮动)盈亏: 🟢 +3.00 USDT" in pnl_txt
    assert "累计已实现盈亏: 🟢 +0.50" in pnl_txt

    # 5. Orphan position is flagged when no local intent matches
    backend.simulated_positions.append(
        Position(
            symbol="QQQ/USDT:USDT",
            side="short",
            contracts=Decimal("1.0"),
            entry_price=Decimal("500.00"),
            mark_price=Decimal("495.00"),
            unrealized_pnl=Decimal("5.00"),
            leverage=Decimal("2"),
        )
    )
    await ctrl.handle_callback(runner, "1001", 89, "menu:live_positions", callback_query_id="cb-lp")
    lp2_txt = edited_markups[-1][2]
    assert "QQQ/USDT:USDT · SHORT" in lp2_txt
    assert "孤儿持仓" in lp2_txt

    # 6. Flat state without positions renders cleanly
    backend.simulated_positions = []
    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.CLOSED,
            intent=intent,
            dry_run=True,
            suggested_qty="2.0",
            effective_leverage="3",
            filled_qty="2.0",
            avg_entry_price="35.00",
            realized_pnl="3.50",
        )
    )
    await ctrl.handle_command(runner, "1001", "/pos")
    flat_txt = sent_markups[-1][1]
    assert "当前无实时持仓。" in flat_txt
    assert "累计已实现 🟢 +3.50 USDT" in flat_txt
    store.close()


def test_format_signal_snapshot_dmrr_metrics() -> None:
    snap = {
        "strategy_name": "Dual_Mode_Regime_Router",
        "symbol": "SOXL/USDT:USDT",
        "exec_timeframe": "30m",
        "bar_time_bj": "2026-12-08 14:00 BJ",
        "bar_time_utc": "2026-12-08 06:00 UTC",
        "close": 38.5,
        "blocked_session": False,
        "session_label": "正常交易时段",
        "metrics": {
            "30m": {"ema20": 38.1, "ema50": 37.5, "rsi14": 54.2, "atr14": 0.45, "vol_ratio": 1.25},
            "1h": {"ema20": 37.9, "ema50": 37.2, "macd_hist": 0.123},
            "4h": {"ema20": 37.4, "ema50": 36.8, "adx14": 27.5, "rsi14": 56.1, "macd_hist": 0.234, "atr14": 1.1, "bw_pct": 42.0},
        },
        "long_conditions": [{"label": "4h 趋势态", "met": True, "current": "ADX=27.5", "target": ">=24"}],
        "short_conditions": [],
        "long_score": (1, 1),
        "short_score": (0, 0),
        "notes": ["4h 状态: 趋势态 (均线距=0.55ATR)"],
    }
    txt = TelegramBotController._format_signal_snapshot(snap)
    assert "Dual_Mode_Regime_Router @ 30m" in txt
    assert "EMA20=38.10 / EMA50=37.50" in txt
    assert "ATR=0.450" in txt
    assert "量比=1.25x" in txt
    assert "bbz=-" not in txt
    assert "前24低=-" not in txt
    assert "MACD=0.123" in txt
    assert "ADX=-" not in txt
    assert "ADX=27.5" in txt
    assert "带宽=42%" in txt
