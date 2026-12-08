# -*- coding: utf-8 -*-
"""exbot 结构化 JSON 日志初始化、轮转与全局密钥脱敏（P1-09）。

特性：
* 单行 JSON 日志格式，包含 ``ts``, ``level``, ``logger``, ``account_id``,
  ``strategy_id``, ``intent_id``, ``symbol``, ``msg`` 字段；
* 支持 stdout + ``RotatingFileHandler`` 双输出；
* 全局 ``SecretMaskingFilter`` 自动脱敏 Binance/OKX API Key、Secret、
  Passphrase、Signature 及 Telegram Bot Token。
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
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
    # Query string signatures & keys
    (re.compile(r"(?i)((?:signature|api_?key|api_?secret|passphrase|secret)\s*=\s*)([^&\s'\",;}{]+)"), r"\1***"),
    # JSON / dict style apiKey / secret / passphrase
    (re.compile(r"(?i)(['\"]?(?:apiKey|api_key|secret|apiSecret|api_secret|passphrase|password)['\"]?\s*[:=]\s*['\"]?)([^'\"\s,;}{]+)"), r"\1***"),
    # Telegram Bot URL token: bot123456:ABC-DEF...
    (re.compile(r"(bot\d+:)([A-Za-z0-9_-]{10,})"), r"\1***"),
)


def mask_secrets(text: str) -> str:
    """对日志文本中的 API Key / Secret / Signature / Telegram Token 做脱敏替换。"""
    if not text:
        return text
    masked = text
    for pattern, repl in _SECRET_PATTERNS:
        masked = pattern.sub(repl, masked)
    return masked


class SecretMaskingFilter(logging.Filter):
    """全局日志脱敏过滤器：在格式化前后确保敏感凭据不落盘也不输出到终端。"""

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
        if record.exc_info:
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
    """初始化结构化 JSON 日志、可选轮转文件处理器与全局脱敏过滤器。"""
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
            except Exception:  # noqa: BLE001
                pass

    stream_handler = logging.StreamHandler(stream or sys.stderr)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(scrubber)
    setattr(stream_handler, "_exbot_managed", True)
    target_logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            str(log_path),
            maxBytes=max(1024, int(max_bytes)),
            backupCount=max(1, int(backup_count)),
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(scrubber)
        setattr(file_handler, "_exbot_managed", True)
        target_logger.addHandler(file_handler)

    return target_logger
