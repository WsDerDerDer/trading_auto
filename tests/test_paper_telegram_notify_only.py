# -*- coding: utf-8 -*-
"""纸面/影子实例的 Telegram 仅通知模式测试。

背景：纸面实例与实盘共用同一 bot token 时，两个进程同时 ``getUpdates`` 会导致
409 冲突并互相抢消息，实盘 ``/pause`` 等指令失效。因此纸面实例走
``--tg-notify-only``：只构造 notifier、不构造 controller，消息加 ``[PAPER]`` 前缀。
"""

from __future__ import annotations

import asyncio
import argparse
from typing import Any, Dict, List, Mapping, Optional

import pytest

from exbot.cli import _build_telegram_wiring
from exbot.telegram import PaperTaggedNotifier


class _RecordingNotifier:
    """记录通知调用并模拟 close，用于验证包装器的透传行为。"""

    def __init__(self) -> None:
        self.events: List[Dict[str, Any]] = []
        self.closed = False
        self.last_error: Optional[str] = None

    async def notify(
        self,
        event_type: str,
        title: str,
        details: Mapping[str, Any],
        *,
        now_sec: Optional[float] = None,
    ) -> None:
        self.events.append(
            {
                "event_type": event_type,
                "title": title,
                "details": dict(details),
                "now_sec": now_sec,
            }
        )

    def close(self) -> None:
        self.closed = True


def test_paper_tagged_notifier_prefixes_title() -> None:
    inner = _RecordingNotifier()
    wrapped = PaperTaggedNotifier(inner)
    asyncio.run(wrapped.notify("entry_filled", "开仓成交", {"qty": "1.72"}))
    assert inner.events[0]["title"] == "[PAPER] 开仓成交"
    assert inner.events[0]["event_type"] == "entry_filled"
    assert inner.events[0]["details"] == {"qty": "1.72"}


def test_paper_tagged_notifier_does_not_double_prefix() -> None:
    inner = _RecordingNotifier()
    wrapped = PaperTaggedNotifier(inner)
    asyncio.run(wrapped.notify("x", "[PAPER] 已有前缀", {}))
    assert inner.events[0]["title"] == "[PAPER] 已有前缀"


def test_paper_tagged_notifier_custom_tag() -> None:
    inner = _RecordingNotifier()
    wrapped = PaperTaggedNotifier(inner, tag="[SHADOW]")
    asyncio.run(wrapped.notify("x", "标题", {}))
    assert inner.events[0]["title"] == "[SHADOW] 标题"


def test_paper_tagged_notifier_proxies_attributes() -> None:
    """close / last_error 必须透传到内层，否则优雅停机时通知器不会被关闭。"""
    inner = _RecordingNotifier()
    wrapped = PaperTaggedNotifier(inner)
    wrapped.close()
    assert inner.closed is True
    assert wrapped.last_error is None


def test_paper_tagged_notifier_passes_now_sec() -> None:
    inner = _RecordingNotifier()
    wrapped = PaperTaggedNotifier(inner)
    asyncio.run(wrapped.notify("x", "标题", {}, now_sec=123.5))
    assert inner.events[0]["now_sec"] == 123.5


def test_missing_inner_attribute_raises_attribute_error() -> None:
    inner = _RecordingNotifier()
    wrapped = PaperTaggedNotifier(inner)
    with pytest.raises(AttributeError):
        _ = wrapped.not_a_real_attribute


def test_build_wiring_notify_only_returns_no_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    """notify_only=True：返回带前缀通知器 + controller 为 None（不轮询 → 无 409）。"""
    import exbot.cli as cli_mod

    monkeypatch.setattr(cli_mod, "load_telegram_config", lambda *a, **k: object())
    monkeypatch.setattr(cli_mod, "TelegramNotifier", lambda cfg, **k: _RecordingNotifier())

    notifier, controller = _build_telegram_wiring(False, notify_only=True)
    assert controller is None
    assert isinstance(notifier, PaperTaggedNotifier)


def test_build_wiring_default_still_returns_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认路径（实盘）行为不变：仍返回 notifier + controller。"""
    import exbot.cli as cli_mod

    class _FakeController:
        def __init__(self, cfg: Any, *, notifier: Any = None) -> None:
            self.notifier = notifier

    monkeypatch.setattr(cli_mod, "load_telegram_config", lambda *a, **k: object())
    monkeypatch.setattr(cli_mod, "TelegramNotifier", lambda cfg, **k: _RecordingNotifier())
    monkeypatch.setattr(cli_mod, "TelegramBotController", _FakeController)

    notifier, controller = _build_telegram_wiring(False)
    assert isinstance(notifier, _RecordingNotifier)
    assert isinstance(controller, _FakeController)


def test_build_wiring_no_telegram_disables_both(monkeypatch: pytest.MonkeyPatch) -> None:
    import exbot.cli as cli_mod

    monkeypatch.setattr(cli_mod, "load_telegram_config", lambda *a, **k: object())
    notifier, controller = _build_telegram_wiring(True, notify_only=True)
    assert notifier is None and controller is None


def test_multi_watch_notify_only_overrides_no_telegram(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """--tg-notify-only 不能让 --no-telegram 把通知一起关掉（两者同时出现时以通知为准）。"""
    import exbot.cli as cli_mod

    captured: Dict[str, Any] = {}

    def _fake_wiring(no_telegram: bool, **kwargs: Any):
        captured["no_telegram"] = no_telegram
        captured["kwargs"] = kwargs
        return _RecordingNotifier(), None

    monkeypatch.setattr(cli_mod, "_build_telegram_wiring", _fake_wiring)
    monkeypatch.setattr(cli_mod, "configure_logging", lambda **k: None)

    accounts_path = tmp_path / "accounts.yaml"
    accounts_path.write_text("accounts: {}\n", encoding="utf-8")
    strategies_path = tmp_path / "strategies.yaml"
    strategies_path.write_text("strategies: []\n", encoding="utf-8")

    import exexec.accounts as acc_mod

    class _FakeRegistry:
        @classmethod
        def from_yaml(cls, _path: Any) -> "_FakeRegistry":
            return cls()

        def list_ids(self) -> List[str]:
            return ["acc"]

        def get(self, _account_id: str) -> Any:
            return None

    monkeypatch.setattr(acc_mod, "AccountRegistry", _FakeRegistry)
    monkeypatch.setattr(
        cli_mod,
        "_load_multi_account_entrypoints",
        lambda: (lambda **kw: "done", None),
    )

    args = argparse.Namespace(
        accounts_config=str(accounts_path),
        strategies_config=str(strategies_path),
        interval=15,
        max_iterations=None,
        account=None,
        live=False,
        confirm_live=False,
        ws_enabled=False,
        no_telegram=True,
        tg_enable=False,
        tg_notify_only=True,
        telemetry_db=None,
        no_telemetry=True,
        state_db="x.sqlite",
        log_file=None,
        json=True,
    )

    cli_mod._cmd_multi_watch(args)

    assert captured["no_telegram"] is False
    assert captured["kwargs"].get("notify_only") is True
