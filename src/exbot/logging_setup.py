# -*- coding: utf-8 -*-
"""exbot 结构化 JSON 日志初始化、单主轮转与全局密钥脱敏（P1-09 / P1-03）。

特性：
* 单行 JSON 日志格式，包含 ``ts``, ``level``, ``logger``, ``account_id``,
  ``strategy_id``, ``intent_id``, ``symbol``, ``msg`` 字段；
* 支持 stdout + ``WatchedFileHandler`` 双输出（与 ``logrotate`` 单主轮转配合，
  避免 ``RotatingFileHandler`` + ``copytruncate`` 双主冲突）；
* 全局 ``SecretMaskingFilter`` 自动脱敏 Binance/OKX API Key、Secret、
  Passphrase、Signature、Authorization Bearer、AI Key（``EXBOT_AI_API_KEY`` / ``sk-...``）、
  ``TELEGRAM_BOT_TOKEN`` 及异常栈文本。
"""

from __future__ import annotations

import json
import logging
import re
import sys
import traceback
from datetime import datetime, timezone
from logging.handlers import WatchedFileHandler
from pathlib import Path
from typing import Any, Dict, Optional, TextIO

__all__ = [
    "SecretMaskingFilter",
    "JsonLogFormatter",
    "mask_secrets",
    "configure_logging",
]

_SECRET_PATTERNS = (
    # Binance / OKX headers
    (re.compile(r"(?i)(X-MBX-APIKEY\s*[:=]\s*['\"]?)([^'\"\s,;}{]+)"), r"\1***"),
    (re.compile(r"(?i)(OK-ACCESS-(?:KEY|SIGN|PASSPHRASE)\s*[:=]\s*['\"]?)([^'\"\s,;}{]+)"), r"\1***"),
    # HTTP Authorization Bearer tokens
    (re.compile(r"(?i)(Authorization\s*:\s*Bearer\s+)(\S+)"), r"\1***"),
    # Explicit env / config secret keys (AI API key, Telegram bot token)
    (re.compile(r"(?i)((?:EXBOT_AI_API_KEY|TELEGRAM_BOT_TOKEN)\s*[:=]\s*['\"]?)([^'\"\s,;}{]+)"), r"\1***"),
    # OpenAI / provider style sk-... tokens
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "sk-***"),
    # Query string signatures & keys
    (re.compile(r"(?i)((?:signature|api_?key|api_?secret|passphrase|secret)\s*=\s*)([^&\s'\",;}{]+)"), r"\1***"),
    # JSON / dict style apiKey / secret / passphrase
    (re.compile(r"(?i)(['\"]?(?:apiKey|api_key|secret|apiSecret|api_secret|passphrase|password)['\"]?\s*[:=]\s*['\"]?)([^'\"\s,;}{]+)"), r"\1***"),
    # Telegram Bot URL token: bot123456:ABC-DEF...
    (re.compile(r"(bot\d+:)([A-Za-z0-9_-]{10,})"), r"\1***"),
)


def mask_secrets(text: str) -> str:
    """对日志文本中的 API Key / Secret / Signature / Bearer / AI Key / Telegram Token 做脱敏替换。"""
    if not text:
        return text
    masked = text
    for pattern, repl in _SECRET_PATTERNS:
        masked = pattern.sub(repl, masked)
    return masked


class SecretMaskingFilter(logging.Filter):
    """全局日志脱敏过滤器：在格式化前后确保敏感凭据（含异常栈）不落盘也不输出到终端。"""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = mask_secrets(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: mask_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    mask_secrets(a) if isinstance(a, str) else a
                    for a in record.args
                )
        if record.exc_text:
            record.exc_text = mask_secrets(str(record.exc_text))
        elif record.exc_info:
            exc_info = sys.exc_info() if record.exc_info is True else record.exc_info
            if isinstance(exc_info, tuple) and len(exc_info) == 3 and exc_info[0] is not None:
                formatted_exc = "".join(traceback.format_exception(*exc_info)).rstrip("\n")
                record.exc_text = mask_secrets(formatted_exc)
        if isinstance(record.stack_info, str) and record.stack_info:
            record.stack_info = mask_secrets(record.stack_info)
        return True


class JsonLogFormatter(logging.Formatter):
    """结构化单行 JSON 日志格式化器。"""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds")
        msg = mask_secrets(record.getMessage())
        payload: Dict[str, Any] = {
            "ts": ts,
            "level": record.levelname,
            "logger": record.name,
            "account_id": getattr(record, "account_id", None),
            "strategy_id": getattr(record, "strategy_id", None),
            "intent_id": getattr(record, "intent_id", None),
            "symbol": getattr(record, "symbol", None),
            "msg": msg,
        }
        if record.exc_text:
            payload["exc"] = mask_secrets(record.exc_text)
        elif record.exc_info:
            payload["exc"] = mask_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(
    *,
    level: int = logging.INFO,
    log_file: Optional[str | Path] = None,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
    json_format: bool = True,
    stream: Optional[TextIO] = None,
    logger_name: Optional[str] = None,
) -> logging.Logger:
    """初始化结构化 JSON 日志、可选 ``WatchedFileHandler`` 文件处理器与全局脱敏过滤器。

    ``max_bytes`` 与 ``backup_count`` 保留用于调用方签名向后兼容，实际轮转统一由 ``logrotate`` 主导。
    """
    _ = (max_bytes, backup_count)
    target_logger = logging.getLogger(logger_name)
    target_logger.setLevel(level)

    scrubber = SecretMaskingFilter()
    formatter: logging.Formatter = (
        JsonLogFormatter()
        if json_format
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )

    # 清除同名旧 handler 避免重复输出
    for h in list(target_logger.handlers):
        if getattr(h, "_exbot_managed", False):
            target_logger.removeHandler(h)
            try:
                h.close()
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f"[logging_setup] failed to close previous handler: {exc}\n")

    stream_handler = logging.StreamHandler(stream or sys.stderr)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(scrubber)
    setattr(stream_handler, "_exbot_managed", True)
    target_logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = WatchedFileHandler(
            str(log_path),
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(scrubber)
        setattr(file_handler, "_exbot_managed", True)
        target_logger.addHandler(file_handler)

    return target_logger
