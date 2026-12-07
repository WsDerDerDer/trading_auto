# -*- coding: utf-8 -*-
"""pytest 全局安全夹具：禁止测试期间读取真实 .env Telegram 凭据并向实盘群/机器人发消息。"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _disable_real_telegram_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认屏蔽 CLI 从 .env 加载 Telegram 配置，避免单测向真实 Telegram 发送消息。"""
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.delenv("TELEGRAM_ALLOWED_CHAT_IDS", raising=False)
    monkeypatch.setattr("exbot.cli.load_telegram_config", lambda *args, **kwargs: None)
