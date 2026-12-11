# -*- coding: utf-8 -*-
"""Shadow/Paper Telegram Visibility 完整单元测试。"""

from __future__ import annotations

import asyncio
import json
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple
from unittest.mock import patch

import pytest

from exbot import cli as exbot_cli
from exbot import telegram as exbot_tg
from exbot.account_context import AccountContext
from exbot.paper_backend import PaperBackend, PaperConfig
from exbot.risk import AccountRiskPolicy, RiskGuard
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentStore
from exbot.supervisor import MultiAccountSupervisor
from exbot.telegram import (
    DEFAULT_BOT_COMMANDS,
    PaperTaggedNotifier,
    TelegramBotController,
    TelegramConfig,
    TelegramNotifier,
    load_telegram_config,
)


def _make_tg_config(
    *,
    bot_token: str = "123456:TEST_TOKEN",
    chat_id: str = "10001",
    allowed_user_ids: Optional[set[int]] = None,
) -> TelegramConfig:
    return TelegramConfig(
        bot_token=bot_token,
        chat_id=chat_id,
        allowed_chat_ids=(chat_id,),
        allowed_user_ids=allowed_user_ids or set(),
    )


def _write_paper_state_file(
    directory: Path,
    account_id: str,
    *,
    exchange: str = "binance",
    hedge_mode: bool = True,
    initial_equity: str = "10000",
    wallet_balance: str = "10350.50",
    realized_pnl: str = "360.50",
    total_fees: str = "8.25",
    total_funding: str = "-1.75",
    peak_equity: str = "10500",
    max_drawdown_pct: str = "1.42",
    positions: Optional[List[Dict[str, Any]]] = None,
    orders: Optional[List[Dict[str, Any]]] = None,
    trades: Optional[List[Dict[str, Any]]] = None,
    updated_ts_ms: Optional[int] = None,
) -> Path:
    fp = directory / f"paper_exchange_{account_id}.json"
    payload = {
        "schema_version": 1,
        "account_id": account_id,
        "exchange": exchange,
        "hedge_mode": hedge_mode,
        "quote_currency": "USDT",
        "initial_equity": initial_equity,
        "wallet_balance": wallet_balance,
        "realized_pnl": realized_pnl,
        "total_fees": total_fees,
        "total_funding": total_funding,
        "peak_equity": peak_equity,
        "max_drawdown_pct": max_drawdown_pct,
        "positions": positions
        if positions is not None
        else [
            {
                "symbol": "BTC/USDT:USDT",
                "qty": "0.05",
                "entry_price": "95000",
                "side": "long",
                "mark_price": "96000",
                "unrealized_pnl": "50.00",
            }
        ],
        "orders": orders
        if orders is not None
        else [
            {"order_id": "ord-1", "symbol": "BTC/USDT:USDT", "status": "open"},
            {"order_id": "ord-2", "symbol": "ETH/USDT:USDT", "status": "closed"},
        ],
        "trades": trades
        if trades is not None
        else [
            {"trade_id": "t-1", "symbol": "BTC/USDT:USDT", "realized_pnl": "360.50"},
        ],
        "funding_payments": [],
        "updated_ts_ms": updated_ts_ms if updated_ts_ms is not None else int(time.time() * 1000) - 30_000,
    }
    fp.write_text(json.dumps(payload), encoding="utf-8")
    return fp


def _make_dummy_runner(tmp_path: Path, backend: Any = None, account_id: str = "acct_paper") -> ExecutionRunner:
    store = IntentStore(tmp_path / f"{account_id}_state.sqlite")
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=5,
        max_leverage=Decimal("3"),
        allow_live=False,
        kill_switch=False,
    )
    be = backend if backend is not None else DryRunBackend()
    return ExecutionRunner(
        policy=policy,
        store=store,
        backend=be,
        config=RunnerConfig(),
        account_id=account_id,
    )


# --------------------------------------------------------------------------- #
# Part 1: PaperTaggedNotifier & _build_telegram_wiring & CLI flags
# --------------------------------------------------------------------------- #


class _RecordingNotifier:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, str, Dict[str, Any], Optional[float]]] = []
        self.last_error: Optional[str] = "prev_err"
        self.config = _make_tg_config()
        self.closed = False

    async def notify(
        self,
        event_type: str,
        title: str,
        details: Mapping[str, Any],
        *,
        now_sec: Optional[float] = None,
    ) -> None:
        self.calls.append((event_type, title, dict(details), now_sec))

    def close(self) -> None:
        self.closed = True


def test_paper_tagged_notifier_exported_in_all() -> None:
    assert "PaperTaggedNotifier" in exbot_tg.__all__


def test_paper_tagged_notifier_prefixes_title_and_forwards_now_sec() -> None:
    inner = _RecordingNotifier()
    tagged = PaperTaggedNotifier(inner)

    asyncio.run(tagged.notify("entry_filled", "入场成交", {"symbol": "BTC/USDT"}, now_sec=123.5))

    assert len(inner.calls) == 1
    ev, title, details, now_sec = inner.calls[0]
    assert ev == "entry_filled"
    assert title == "[PAPER] 入场成交"
    assert details == {"symbol": "BTC/USDT"}
    assert now_sec == 123.5


def test_paper_tagged_notifier_avoids_double_prefix() -> None:
    inner = _RecordingNotifier()
    tagged = PaperTaggedNotifier(inner, tag="[PAPER]")

    asyncio.run(tagged.notify("paper_digest", "[PAPER] 模拟盘定时播报", {}))

    assert inner.calls[0][1] == "[PAPER] 模拟盘定时播报"


def test_paper_tagged_notifier_custom_tag_and_empty_title() -> None:
    inner = _RecordingNotifier()
    tagged = PaperTaggedNotifier(inner, tag="[SHADOW]")

    asyncio.run(tagged.notify("info", "", {}))
    assert inner.calls[0][1] == "[SHADOW]"


def test_paper_tagged_notifier_proxies_attributes_and_missing_raises() -> None:
    inner = _RecordingNotifier()
    tagged = PaperTaggedNotifier(inner)

    assert tagged.last_error == "prev_err"
    assert tagged.config is inner.config
    tagged.close()
    assert inner.closed is True

    with pytest.raises(AttributeError):
        _ = tagged.nonexistent_attribute_xyz


def test_paper_tagged_notifier_guards_internal_attr_recursion() -> None:
    obj = PaperTaggedNotifier.__new__(PaperTaggedNotifier)
    with pytest.raises(AttributeError):
        _ = obj._inner
    with pytest.raises(AttributeError):
        _ = obj._tag


def test_build_telegram_wiring_no_telegram_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111:AAA")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    notifier, ctrl = exbot_cli._build_telegram_wiring(True)
    assert notifier is None
    assert ctrl is None


def test_build_telegram_wiring_notify_only_returns_paper_tagged_and_no_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(exbot_cli, "load_telegram_config", load_telegram_config)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111:AAA")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    notifier, ctrl = exbot_cli._build_telegram_wiring(False, notify_only=True)
    assert isinstance(notifier, PaperTaggedNotifier)
    assert ctrl is None
    notifier.close()


def test_build_telegram_wiring_default_returns_controller_with_paper_params(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(exbot_cli, "load_telegram_config", load_telegram_config)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111:AAA")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    notifier, ctrl = exbot_cli._build_telegram_wiring(
        False,
        paper_state_dir=tmp_path,
        paper_health_url="http://127.0.0.1:9109/healthz",
    )
    assert isinstance(notifier, TelegramNotifier)
    assert isinstance(ctrl, TelegramBotController)
    assert ctrl.paper_state_dir == tmp_path
    assert ctrl.paper_health_url == "http://127.0.0.1:9109/healthz"
    ctrl.close()


def test_build_telegram_wiring_env_path_loads_dedicated_bot_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(exbot_cli, "load_telegram_config", load_telegram_config)
    # Even when default env vars are present, explicit env_path takes precedence
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111:MAIN_BOT")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "10001")
    shadow_env = tmp_path / "tg_shadow.env"
    shadow_env.write_text(
        "TELEGRAM_BOT_TOKEN=222:SHADOW_BOT\nTELEGRAM_CHAT_ID=20002\n",
        encoding="utf-8",
    )
    cfg = load_telegram_config(shadow_env)
    assert cfg is not None
    assert cfg.bot_token == "222:SHADOW_BOT"
    assert cfg.chat_id == "20002"

    notifier, ctrl = exbot_cli._build_telegram_wiring(False, notify_only=True, env_path=shadow_env)
    assert isinstance(notifier, PaperTaggedNotifier)
    assert notifier.config.bot_token == "222:SHADOW_BOT"
    assert notifier.config.chat_id == "20002"
    assert ctrl is None
    notifier.close()


def test_cli_multi_watch_flags_and_notify_only_overrides_no_telegram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accounts_yaml = tmp_path / "accounts.yaml"
    accounts_yaml.write_text(
        """
accounts:
  btc_shadow:
    exchange: binance
    environment: sandbox
    shadow_execution: paper
    paper_initial_equity: 10000
""",
        encoding="utf-8",
    )
    strategies_yaml = tmp_path / "strategies.yaml"
    strategies_yaml.write_text("strategies: []\n", encoding="utf-8")
    shadow_env = tmp_path / "tg_shadow.env"
    shadow_env.write_text(
        "TELEGRAM_BOT_TOKEN=333:DEDICATED\nTELEGRAM_CHAT_ID=30003\n",
        encoding="utf-8",
    )

    captured_wiring: Dict[str, Any] = {}
    captured_daemon: Dict[str, Any] = {}

    def _fake_wiring(no_telegram: bool, **kwargs: Any) -> Tuple[Any, Any]:
        captured_wiring["no_telegram"] = no_telegram
        captured_wiring.update(kwargs)
        return None, None

    async def _fake_daemon(**kwargs: Any) -> Dict[str, Any]:
        captured_daemon.update(kwargs)
        return {}

    parser = exbot_cli.build_parser()
    args = parser.parse_args(
        [
            "multi-watch",
            "--accounts-config",
            str(accounts_yaml),
            "--strategies-config",
            str(strategies_yaml),
            "--no-telegram",
            "--tg-notify-only",
            "--tg-env-file",
            str(shadow_env),
            "--paper-state-dir",
            str(tmp_path),
            "--paper-health-url",
            "http://127.0.0.1:9109/healthz",
            "--paper-digest-hours",
            "4.0",
            "--no-telemetry",
            "--max-iterations",
            "1",
        ]
    )

    with (
        patch.object(exbot_cli, "_build_telegram_wiring", side_effect=_fake_wiring),
        patch.object(exbot_cli, "_load_multi_account_entrypoints", return_value=(_fake_daemon, None)),
    ):
        rc = exbot_cli._cmd_multi_watch(args)

    assert rc == exbot_cli.EXIT_OK
    assert captured_wiring["no_telegram"] is False
    assert captured_wiring["notify_only"] is True
    assert captured_wiring["env_path"] == str(shadow_env)
    assert captured_wiring["paper_state_dir"] == str(tmp_path)
    assert captured_wiring["paper_health_url"] == "http://127.0.0.1:9109/healthz"
    assert captured_daemon["paper_digest_interval_sec"] == pytest.approx(14400.0)


def test_cli_multi_watch_negative_paper_digest_hours_rejected(tmp_path: Path) -> None:
    accounts_yaml = tmp_path / "accounts.yaml"
    accounts_yaml.write_text(
        """
accounts:
  btc_shadow:
    exchange: binance
    environment: sandbox
""",
        encoding="utf-8",
    )
    strategies_yaml = tmp_path / "strategies.yaml"
    strategies_yaml.write_text("strategies: []\n", encoding="utf-8")

    parser = exbot_cli.build_parser()
    args = parser.parse_args(
        [
            "multi-watch",
            "--accounts-config",
            str(accounts_yaml),
            "--strategies-config",
            str(strategies_yaml),
            "--paper-digest-hours",
            "-1.0",
        ]
    )
    with patch.object(exbot_cli, "_load_multi_account_entrypoints", return_value=(lambda **kw: {}, None)):
        with pytest.raises(ValueError, match="paper-digest-hours"):
            exbot_cli._cmd_multi_watch(args)


# --------------------------------------------------------------------------- #
# Part 2: Cross-Process Read-Only /paper Command & Inline Menu
# --------------------------------------------------------------------------- #


def _make_controller_with_capture(
    *,
    paper_state_dir: Optional[Path] = None,
    paper_health_url: Optional[str] = None,
    health_fetch_fn: Optional[Any] = None,
    allowed_user_ids: Optional[set[int]] = None,
    supervisor: Optional[Any] = None,
) -> Tuple[TelegramBotController, List[Tuple[str, str, Optional[Mapping[str, Any]]]], List[Tuple[str, Optional[str], bool]]]:
    sent: List[Tuple[str, str, Optional[Mapping[str, Any]]]] = []
    cb_answers: List[Tuple[str, Optional[str], bool]] = []

    def _send_markup(chat_id: str, text: str, markup: Optional[Mapping[str, Any]]) -> None:
        sent.append((chat_id, text, markup))

    def _edit(chat_id: str, msg_id: int, text: str, markup: Optional[Mapping[str, Any]]) -> None:
        sent.append((chat_id, text, markup))

    def _answer_cb(cb_id: str, text: Optional[str], show_alert: bool) -> None:
        cb_answers.append((cb_id, text, show_alert))

    cfg = _make_tg_config(allowed_user_ids=allowed_user_ids)
    ctrl = TelegramBotController(
        cfg,
        supervisor=supervisor,
        send_markup_fn=_send_markup,
        edit_fn=_edit,
        answer_cb_fn=_answer_cb,
        paper_state_dir=paper_state_dir,
        paper_health_url=paper_health_url,
        health_fetch_fn=health_fetch_fn,
    )
    return ctrl, sent, cb_answers


def test_default_bot_commands_and_help_include_paper() -> None:
    cmd_names = [item["command"] for item in DEFAULT_BOT_COMMANDS]
    assert "paper" in cmd_names
    help_text, _ = TelegramBotController._build_help_view()
    assert "/paper" in help_text


def test_status_menu_keyboard_has_paper_button(tmp_path: Path) -> None:
    ctrl, _, _ = _make_controller_with_capture(paper_state_dir=tmp_path)
    runner = _make_dummy_runner(tmp_path)
    _, markup = ctrl._build_status_view(runner)
    callbacks = [btn["callback_data"] for row in markup["inline_keyboard"] for btn in row]
    assert "menu:paper" in callbacks


def test_paper_command_rejects_unauthorized_chat_and_user(tmp_path: Path) -> None:
    _write_paper_state_file(tmp_path, "btc_eth_shadow")
    ctrl, sent, cb_answers = _make_controller_with_capture(
        paper_state_dir=tmp_path,
        allowed_user_ids={42},
    )
    runner = _make_dummy_runner(tmp_path)

    # Unauthorized chat_id
    res1 = asyncio.run(ctrl.handle_command(runner, chat_id="99999", text="/paper", user_id=42))
    assert res1 is None
    assert sent == []

    # Unauthorized user_id
    res2 = asyncio.run(ctrl.handle_command(runner, chat_id="10001", text="/paper", user_id=99))
    assert res2 is None
    assert sent == []

    # Unauthorized callback
    res3 = asyncio.run(
        ctrl.handle_callback(
            runner,
            chat_id="99999",
            message_id=1,
            data="menu:paper",
            callback_query_id="cb-unauth",
            user_id=42,
        )
    )
    assert res3 is None
    assert cb_answers and cb_answers[0][2] is True


def test_paper_command_cross_process_disk_discovery_and_rendering(tmp_path: Path) -> None:
    _write_paper_state_file(tmp_path, "btc_eth_shadow")
    ctrl, sent, _ = _make_controller_with_capture(paper_state_dir=tmp_path)
    runner = _make_dummy_runner(tmp_path)

    reply = asyncio.run(ctrl.handle_command(runner, chat_id="10001", text="/paper"))
    assert reply is not None
    assert "btc_eth_shadow" in reply
    assert "binance" in reply
    assert "Hedge" in reply
    assert "10,000.00 → 10,350.50 USDT" in reply
    assert "+3.50%" in reply
    assert "1.42%" in reply
    assert "+360.50" in reply
    assert "8.2500" in reply
    assert "-1.7500" in reply
    assert "BTC/USDT:USDT" in reply
    assert "LONG" in reply
    assert "entry=95000" in reply
    assert "mark=96000" in reply
    assert "挂单数: 1" in reply
    assert "累计成交: 1 笔" in reply

    assert len(sent) == 1
    markup = sent[0][2]
    assert markup is not None
    callbacks = [btn["callback_data"] for row in markup["inline_keyboard"] for btn in row]
    assert "menu:paper" in callbacks
    assert "menu:status" in callbacks


def test_paper_command_account_filter_and_callback(tmp_path: Path) -> None:
    _write_paper_state_file(tmp_path, "acct_alpha")
    _write_paper_state_file(tmp_path, "acct_beta", wallet_balance="20500", initial_equity="20000")
    ctrl, sent, cb_answers = _make_controller_with_capture(paper_state_dir=tmp_path)
    runner = _make_dummy_runner(tmp_path)

    reply = asyncio.run(ctrl.handle_command(runner, chat_id="10001", text="/paper acct_beta"))
    assert reply is not None
    assert "acct_beta" in reply
    assert "acct_alpha" not in reply

    # Non-existent filter lists available accounts
    reply_missing = asyncio.run(ctrl.handle_command(runner, chat_id="10001", text="/paper nope"))
    assert reply_missing is not None
    assert "未找到账号" in reply_missing
    assert "acct_alpha" in reply_missing

    # Callback menu:paper refreshes all
    cb_reply = asyncio.run(
        ctrl.handle_callback(
            runner,
            chat_id="10001",
            message_id=77,
            data="menu:paper",
            callback_query_id="cb-1",
        )
    )
    assert cb_reply is not None
    assert "acct_alpha" in cb_reply
    assert "acct_beta" in cb_reply
    assert cb_answers[-1][1] == "模拟盘状态已刷新"


def test_paper_command_in_process_deduped_against_disk(tmp_path: Path) -> None:
    # Write disk file with wallet_balance=10000
    _write_paper_state_file(tmp_path, "joint_paper", wallet_balance="10000")
    # Create in-process PaperBackend with same account_id and distinct equity=12345
    paper_be = PaperBackend(
        SimpleNamespace(),
        account_id="joint_paper",
        config=PaperConfig(
            initial_equity=Decimal("12345"),
            state_path=tmp_path / "inproc_only.json",
        ),
    )
    runner = _make_dummy_runner(tmp_path, backend=paper_be, account_id="joint_paper")
    ctrl, _, _ = _make_controller_with_capture(paper_state_dir=tmp_path)

    reply = asyncio.run(ctrl.handle_command(runner, chat_id="10001", text="/paper"))
    assert reply is not None
    assert reply.count("🔹 joint_paper") == 1
    assert "12,345.00" in reply


def test_paper_command_health_url_online_and_offline(tmp_path: Path) -> None:
    _write_paper_state_file(tmp_path, "btc_eth_shadow")
    runner = _make_dummy_runner(tmp_path)

    # Online health check with paper_equity
    ctrl_on, _, _ = _make_controller_with_capture(
        paper_state_dir=tmp_path,
        paper_health_url="http://127.0.0.1:9109/healthz",
        health_fetch_fn=lambda url, timeout: {"status": "ok", "paper_equity": "10420.88"},
    )
    reply_on = asyncio.run(ctrl_on.handle_command(runner, chat_id="10001", text="/paper"))
    assert reply_on is not None
    assert "🟢 在线" in reply_on
    assert "10420.88" in reply_on

    # Offline health check (raises connection error)
    def _boom(url: str, timeout: float) -> Dict[str, Any]:
        raise ConnectionError("connection refused")

    ctrl_off, _, _ = _make_controller_with_capture(
        paper_state_dir=tmp_path,
        paper_health_url="http://127.0.0.1:9109/healthz",
        health_fetch_fn=_boom,
    )
    reply_off = asyncio.run(ctrl_off.handle_command(runner, chat_id="10001", text="/paper"))
    assert reply_off is not None
    assert "🔴 离线" in reply_off


def test_paper_command_handles_corrupt_json_gracefully(tmp_path: Path) -> None:
    _write_paper_state_file(tmp_path, "good_paper")
    bad_fp = tmp_path / "paper_exchange_corrupt.json"
    bad_fp.write_text("{not valid json!!!", encoding="utf-8")

    ctrl, _, _ = _make_controller_with_capture(paper_state_dir=tmp_path)
    runner = _make_dummy_runner(tmp_path)

    reply = asyncio.run(ctrl.handle_command(runner, chat_id="10001", text="/paper"))
    assert reply is not None
    assert "good_paper" in reply
    assert "paper_exchange_corrupt.json" in reply


def test_paper_command_empty_dir_returns_friendly_message(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_state"
    empty_dir.mkdir()
    ctrl, _, _ = _make_controller_with_capture(paper_state_dir=empty_dir)
    runner = _make_dummy_runner(tmp_path)

    reply = asyncio.run(ctrl.handle_command(runner, chat_id="10001", text="/paper"))
    assert reply is not None
    assert str(empty_dir) in reply
    assert "shadow_execution: paper" in reply


# --------------------------------------------------------------------------- #
# Part 3: MultiAccountSupervisor Periodic Paper Digest
# --------------------------------------------------------------------------- #


def _make_paper_supervisor(
    tmp_path: Path,
    *,
    notify_fn: Any,
    paper_digest_interval_sec: float = 3600.0,
    use_paper_backend: bool = True,
) -> MultiAccountSupervisor:
    if use_paper_backend:
        backend: Any = PaperBackend(
            SimpleNamespace(),
            account_id="shadow_acct",
            config=PaperConfig(
                initial_equity=Decimal("10000"),
                state_path=tmp_path / "paper_exchange_shadow_acct.json",
                ),
        )
    else:
        backend = DryRunBackend()
    runner = _make_dummy_runner(tmp_path, backend=backend, account_id="shadow_acct")
    ctx = AccountContext(
        account_id="shadow_acct",
        exchange="binance",
        environment="sandbox",
        runner=runner,
    )
    return MultiAccountSupervisor(
        contexts={"shadow_acct": ctx},
        notify_fn=notify_fn,
        paper_digest_interval_sec=paper_digest_interval_sec,
    )


def test_supervisor_paper_digest_fires_and_throttles(tmp_path: Path) -> None:
    events: List[Tuple[str, str, Dict[str, Any]]] = []

    async def _capture(ev: str, title: str, details: Mapping[str, Any]) -> None:
        events.append((ev, title, dict(details)))

    sup = _make_paper_supervisor(tmp_path, notify_fn=_capture, paper_digest_interval_sec=3600.0)

    # First call fires immediately
    sent1 = asyncio.run(sup._maybe_emit_paper_digest(now_sec=1000.0))
    assert sent1 is True
    assert len(events) == 1
    ev, title, details = events[0]
    assert ev == "paper_digest"
    assert title == "模拟盘定时播报"
    assert details["account_id"] == "shadow_acct"
    assert details["equity"] == "10000"
    assert "return_pct" in details
    assert "max_drawdown_pct" in details
    assert "realized_pnl" in details
    assert "unrealized_pnl" in details
    assert details["open_positions_count"] == 0
    assert details["open_orders_count"] == 0

    # Within interval -> throttled
    sent2 = asyncio.run(sup._maybe_emit_paper_digest(now_sec=2500.0))
    assert sent2 is False
    assert len(events) == 1

    # Past interval -> fires again
    sent3 = asyncio.run(sup._maybe_emit_paper_digest(now_sec=4600.0))
    assert sent3 is True
    assert len(events) == 2


def test_supervisor_paper_digest_disabled_when_zero_or_no_paper_backend(tmp_path: Path) -> None:
    events: List[Any] = []

    async def _capture(ev: str, title: str, details: Mapping[str, Any]) -> None:
        events.append((ev, title, dict(details)))

    sup_zero = _make_paper_supervisor(tmp_path, notify_fn=_capture, paper_digest_interval_sec=0.0)
    assert asyncio.run(sup_zero._maybe_emit_paper_digest(now_sec=1000.0)) is False
    assert events == []

    sup_dry = _make_paper_supervisor(
        tmp_path,
        notify_fn=_capture,
        paper_digest_interval_sec=60.0,
        use_paper_backend=False,
    )
    assert asyncio.run(sup_dry._maybe_emit_paper_digest(now_sec=1000.0)) is False
    assert events == []


def test_supervisor_paper_digest_exception_isolated_in_step_account(tmp_path: Path) -> None:
    async def _failing_notify(ev: str, title: str, details: Mapping[str, Any]) -> None:
        raise RuntimeError("telegram network down")

    sup = _make_paper_supervisor(tmp_path, notify_fn=_failing_notify, paper_digest_interval_sec=60.0)
    # step_account must succeed even though notify_fn raises
    summary = asyncio.run(sup.step_account("shadow_acct", now_ms=1_700_000_000_000))
    assert summary is not None
    assert sup._last_paper_digest_ts == pytest.approx(1_700_000_000.0)


def test_supervisor_paper_digest_with_paper_tagged_notifier(tmp_path: Path) -> None:
    inner = _RecordingNotifier()
    tagged = PaperTaggedNotifier(inner, tag="[PAPER]")
    sup = _make_paper_supervisor(tmp_path, notify_fn=tagged.notify, paper_digest_interval_sec=60.0)

    sent = asyncio.run(sup._maybe_emit_paper_digest(now_sec=1000.0))
    assert sent is True
    assert len(inner.calls) == 1
    assert inner.calls[0][0] == "paper_digest"
    assert inner.calls[0][1] == "[PAPER] 模拟盘定时播报"


def test_controller_defaults_paper_dir_and_health_url_from_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("EXBOT_PAPER_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("EXBOT_PAPER_HEALTH_URL", "http://127.0.0.1:9199/healthz")
    ctrl = TelegramBotController(_make_tg_config())
    try:
        assert ctrl.paper_state_dir == tmp_path
        assert ctrl.paper_health_url == "http://127.0.0.1:9199/healthz"
    finally:
        ctrl.close()


# --------------------------------------------------------------------------- #
# Adversarial Review Regression Tests (5 Findings)
# --------------------------------------------------------------------------- #


def test_tg_env_file_missing_never_leaks_live_env_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(exbot_cli, "load_telegram_config", load_telegram_config)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999:LIVE_SECRET_TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "88888")

    missing_env = tmp_path / "does_not_exist.env"
    assert load_telegram_config(missing_env) is None
    assert load_telegram_config(missing_env, strict=True) is None

    notifier, ctrl = exbot_cli._build_telegram_wiring(
        False,
        notify_only=True,
        env_path=missing_env,
    )
    assert notifier is None
    assert ctrl is None


def test_tg_env_file_partial_strict_never_leaks_live_env_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(exbot_cli, "load_telegram_config", load_telegram_config)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999:LIVE_SECRET_TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "88888")

    partial_env = tmp_path / "partial_shadow.env"
    partial_env.write_text("TELEGRAM_CHAT_ID=77777\n", encoding="utf-8")

    # strict=True (used by --tg-env-file) must NOT pull TELEGRAM_BOT_TOKEN from os.environ
    assert load_telegram_config(partial_env, strict=True) is None
    notifier, ctrl = exbot_cli._build_telegram_wiring(
        False,
        notify_only=True,
        env_path=partial_env,
    )
    assert notifier is None
    assert ctrl is None


def test_paper_view_long_account_id_callback_falls_back_within_64_bytes(tmp_path: Path) -> None:
    long_aid = "paper_account_" + "x" * 70
    _write_paper_state_file(tmp_path, long_aid)
    ctrl, sent, _ = _make_controller_with_capture(paper_state_dir=tmp_path)
    runner = _make_dummy_runner(tmp_path)

    reply = asyncio.run(ctrl.handle_command(runner, chat_id="10001", text=f"/paper {long_aid}"))
    assert reply is not None
    assert long_aid in reply
    markup = sent[0][2]
    assert markup is not None
    for row in markup["inline_keyboard"]:
        for btn in row:
            assert len(btn["callback_data"].encode("utf-8")) <= 64
    refresh_cb = markup["inline_keyboard"][0][0]["callback_data"]
    assert refresh_cb == "menu:paper"


def test_supervisor_paper_digest_malformed_counts_never_crash_step_account(tmp_path: Path) -> None:
    events: List[Tuple[str, str, Dict[str, Any]]] = []

    async def _capture(ev: str, title: str, details: Mapping[str, Any]) -> None:
        events.append((ev, title, dict(details)))

    sup = _make_paper_supervisor(tmp_path, notify_fn=_capture, paper_digest_interval_sec=60.0)
    backend = sup.get_context("shadow_acct").runner.backend

    def _malformed_summary() -> Dict[str, Any]:
        return {
            "account_id": "shadow_acct",
            "equity": "10000",
            "return_pct": "0",
            "max_drawdown_pct": "0",
            "realized_pnl": "0",
            "unrealized_pnl": "0",
            "open_positions_count": "not_a_number",
            "open_orders_count": {"bad": 1},
        }

    backend.status_summary = _malformed_summary  # type: ignore[method-assign]
    summary = asyncio.run(sup.step_account("shadow_acct", now_ms=1_700_000_000_000))
    assert summary is not None
    assert len(events) == 1
    assert events[0][2]["open_positions_count"] == 0
    assert events[0][2]["open_orders_count"] == 0


@pytest.mark.parametrize("bad_hours", ["nan", "inf", "-inf"])
def test_cli_multi_watch_non_finite_paper_digest_hours_rejected(
    tmp_path: Path,
    bad_hours: str,
) -> None:
    accounts_yaml = tmp_path / "accounts.yaml"
    accounts_yaml.write_text(
        """
accounts:
  btc_shadow:
    exchange: binance
    environment: sandbox
""",
        encoding="utf-8",
    )
    strategies_yaml = tmp_path / "strategies.yaml"
    strategies_yaml.write_text("strategies: []\n", encoding="utf-8")

    parser = exbot_cli.build_parser()
    args = parser.parse_args(
        [
            "multi-watch",
            "--accounts-config",
            str(accounts_yaml),
            "--strategies-config",
            str(strategies_yaml),
            f"--paper-digest-hours={bad_hours}",
        ]
    )
    with patch.object(exbot_cli, "_load_multi_account_entrypoints", return_value=(lambda **kw: {}, None)):
        with pytest.raises(ValueError, match="paper-digest-hours"):
            exbot_cli._cmd_multi_watch(args)


def test_probe_paper_health_rejects_non_http_scheme_and_disables_redirects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def _should_not_be_called(url: str, timeout: float) -> Dict[str, Any]:
        nonlocal called
        called = True
        return {"status": "ok"}

    ctrl_file, _, _ = _make_controller_with_capture(
        paper_state_dir=tmp_path,
        paper_health_url="file:///etc/passwd",
        health_fetch_fn=_should_not_be_called,
    )
    res_file = asyncio.run(ctrl_file._probe_paper_health())
    assert res_file is not None
    assert res_file["online"] is False
    assert "unsupported scheme" in str(res_file["error"])
    assert called is False

    # Verify real http probe passes allow_redirects=False
    captured_get_kwargs: Dict[str, Any] = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> Dict[str, Any]:
            return {"status": "ok", "paper_equity": "10100"}

    def _fake_get(url: str, **kwargs: Any) -> _FakeResp:
        captured_get_kwargs["url"] = url
        captured_get_kwargs.update(kwargs)
        return _FakeResp()

    monkeypatch.setattr(exbot_tg, "_ORIG_REQUESTS_GET", _fake_get)
    ctrl_http, _, _ = _make_controller_with_capture(
        paper_state_dir=tmp_path,
        paper_health_url="http://127.0.0.1:9109/healthz",
    )
    res_http = asyncio.run(ctrl_http._probe_paper_health())
    assert res_http is not None
    assert res_http["online"] is True
    assert captured_get_kwargs["allow_redirects"] is False
    assert captured_get_kwargs["timeout"] == 2.0
