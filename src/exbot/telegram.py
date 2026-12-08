# -*- coding: utf-8 -*-
"""exbot Telegram Bot 通知与交互式菜单/指令控制。

环境变量（从 ``.env`` 或进程环境读取，绝不打印或写入日志）：
* ``TELEGRAM_BOT_TOKEN`` —— BotFather 颁发的 Bot Token；
* ``TELEGRAM_CHAT_ID`` —— 默认推送与授权会话 ID；
* ``TELEGRAM_ALLOWED_CHAT_IDS`` —— 可选，逗号分隔的额外授权会话 ID。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import requests

_ORIG_REQUESTS_GET = requests.get
_ORIG_REQUESTS_POST = requests.post
from dotenv import dotenv_values

__all__ = [
    "DEFAULT_BOT_COMMANDS",
    "TelegramConfig",
    "ExecutionNotifier",
    "TelegramNotifier",
    "TelegramBotController",
    "build_notification_reply_markup",
    "format_notification_message",
    "load_telegram_config",
]

logger = logging.getLogger(__name__)

DEFAULT_BOT_COMMANDS: Tuple[Dict[str, str], ...] = (
    {"command": "menu", "description": "打开主控菜单与快捷按钮"},
    {"command": "livepos", "description": "查看实时持仓、浮动损益与目标损益"},
    {"command": "status", "description": "查看运行状态与止盈止损点位"},
    {"command": "positions", "description": "查看并管理在途/持仓意图"},
    {"command": "pnl", "description": "查看已实现与浮动盈亏及风控配额"},
    {"command": "reconcile", "description": "立即执行一次对账巡检"},
    {"command": "pause", "description": "手动暂停监控与新单提交"},
    {"command": "resume", "description": "手动恢复运行与轮询对账"},
    {"command": "autoscan", "description": "开关或查看自动策略扫盘"},
    {"command": "signal", "description": "查看当前信号状态与目标触发条件"},
    {"command": "datastatus", "description": "查看 SOXL/QQQ 数据归档状态"},
    {"command": "collect", "description": "立即手动执行一次数据归集"},
    {"command": "help", "description": "显示控制指令说明"},
)


def _redact_token(text: str, token: str) -> str:
    out = text
    if token:
        out = out.replace(token, "***")
    try:
        from .logging_setup import mask_secrets

        out = mask_secrets(out)
    except Exception:  # noqa: BLE001
        pass
    return out


def _read_env_map(env_path: Optional[Path] = None) -> Dict[str, str]:
    path = env_path if env_path is not None else Path(".env")
    merged: Dict[str, str] = {}
    if path.exists():
        raw = dotenv_values(path)
        for k, v in raw.items():
            if v is not None:
                merged[str(k)] = str(v)
    for k in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "TELEGRAM_ALLOWED_CHAT_IDS",
        "TELEGRAM_ALLOWED_USER_IDS",
    ):
        val = os.environ.get(k)
        if val is not None and val != "":
            merged[k] = val
    return merged


@dataclass(frozen=True)
class TelegramConfig:
    """Telegram Bot 连接与授权配置（repr 掩码 token）。"""

    bot_token: str
    chat_id: str
    allowed_chat_ids: Tuple[str, ...] = ()
    allowed_user_ids: Any = field(default_factory=frozenset)
    poll_timeout_sec: int = 15
    request_timeout_sec: float = 10.0
    allowed_updates: Tuple[str, ...] = ("message", "edited_message", "callback_query")
    auto_sync_menu: bool = True

    def __post_init__(self) -> None:
        if not self.bot_token.strip():
            raise ValueError("TELEGRAM_BOT_TOKEN 不能为空")
        if not self.chat_id.strip():
            raise ValueError("TELEGRAM_CHAT_ID 不能为空")
        if not self.allowed_chat_ids:
            object.__setattr__(self, "allowed_chat_ids", (str(self.chat_id).strip(),))
        raw_uids = self.allowed_user_ids
        if raw_uids:
            normalized_uids = frozenset(int(u) for u in raw_uids)
        else:
            normalized_uids = frozenset()
        object.__setattr__(self, "allowed_user_ids", normalized_uids)

    def __repr__(self) -> str:
        return (
            f"TelegramConfig(bot_token='***', chat_id={self.chat_id!r}, "
            f"allowed_chat_ids={self.allowed_chat_ids!r}, "
            f"allowed_user_ids={sorted(self.allowed_user_ids)!r})"
        )

    __str__ = __repr__

    def is_user_authorized(self, user_id: Optional[str | int]) -> bool:
        if not self.allowed_user_ids:
            return True
        if user_id is None:
            return False
        try:
            return int(user_id) in self.allowed_user_ids
        except (TypeError, ValueError):
            return False

    def is_authorized(
        self,
        chat_id: str | int,
        user_id: Optional[str | int] = None,
        *,
        require_user: bool = False,
    ) -> bool:
        cid = str(chat_id).strip()
        if cid not in self.allowed_chat_ids:
            return False
        if self.allowed_user_ids and (require_user or user_id is not None):
            return self.is_user_authorized(user_id)
        return True


def load_telegram_config(env_path: Optional[Path] = None) -> Optional[TelegramConfig]:
    """从环境或 ``.env`` 加载 Telegram 配置；未配置时返回 ``None``。"""
    env = _read_env_map(env_path)
    token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = env.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return None
    raw_allowed = env.get("TELEGRAM_ALLOWED_CHAT_IDS", "").strip()
    allowed: List[str] = [chat_id]
    if raw_allowed:
        for item in raw_allowed.split(","):
            s = item.strip()
            if s and s not in allowed:
                allowed.append(s)
    raw_users = env.get("TELEGRAM_ALLOWED_USER_IDS", "").strip()
    allowed_users = set()
    if raw_users:
        for item in raw_users.split(","):
            s = item.strip()
            if s:
                allowed_users.add(int(s))
    return TelegramConfig(
        bot_token=token,
        chat_id=chat_id,
        allowed_chat_ids=tuple(allowed),
        allowed_user_ids=allowed_users,
    )


class ExecutionNotifier(Protocol):
    """执行事件通知器协议。"""

    async def notify(self, event_type: str, title: str, details: Mapping[str, Any]) -> None: ...


def _format_tp_targets(raw: Any) -> str:
    if not raw:
        return "-"
    if isinstance(raw, (list, tuple)):
        parts: List[str] = []
        for item in raw:
            if isinstance(item, Mapping):
                px = item.get("price", "?")
                ratio = item.get("ratio", "?")
                parts.append(f"{px}({ratio})")
            else:
                parts.append(str(item))
        return ", ".join(parts) if parts else "-"
    return str(raw)


def _safe_decimal(raw: Any) -> Decimal:
    try:
        return Decimal(str(raw if raw not in (None, "") else "0"))
    except (InvalidOperation, ValueError, TypeError):
        return Decimal("0")


def _encode_intent_callback(prefix: str, intent_id: str) -> str:
    raw = f"{prefix}:{intent_id}"
    if len(raw.encode("utf-8")) <= 64:
        return raw
    short_key = hashlib.sha1(intent_id.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}:#{short_key}"


def _format_pnl_value(raw: Any) -> str:
    try:
        dec = Decimal(str(raw))
    except (InvalidOperation, ValueError, TypeError):
        return str(raw)
    if abs(dec) >= Decimal("0.01") or dec == Decimal("0"):
        txt = f"{dec.quantize(Decimal('0.01'))}"
    else:
        txt = f"{dec.quantize(Decimal('0.0001'))}"
    if dec > 0:
        return f"🟢 +{txt}"
    if dec < 0:
        return f"🔴 {txt}"
    return f"⚪ {txt}"


def _signed_pnl(
    direction: str,
    entry_px: Decimal,
    target_px: Decimal,
    qty: Decimal,
    contract_size: Decimal = Decimal("1"),
) -> Decimal:
    sign = Decimal("-1") if str(direction).strip().lower() == "short" else Decimal("1")
    return (target_px - entry_px) * qty * contract_size * sign


def _fmt_pct(val: Optional[Decimal]) -> str:
    if val is None:
        return "-"
    q = val.quantize(Decimal("0.01"))
    return f"+{q}%" if q > 0 else f"{q}%"


def _fmt_price(val: Optional[Decimal]) -> str:
    if val is None or val <= Decimal("0"):
        return "-"
    if val >= Decimal("1"):
        return f"${val.quantize(Decimal('0.01'))}"
    return f"${val.normalize()}"


def _compute_intent_target_pnl(
    rec: Any,
    *,
    qty: Optional[Decimal] = None,
    entry_px: Optional[Decimal] = None,
    cur_px: Optional[Decimal] = None,
    contract_size: Decimal = Decimal("1"),
) -> Dict[str, Any]:
    filled_qty = _safe_decimal(getattr(rec, "filled_qty", 0))
    suggested_qty = _safe_decimal(getattr(rec, "suggested_qty", 0))
    eff_qty = qty if (qty is not None and qty > Decimal("0")) else (
        filled_qty if filled_qty > Decimal("0") else suggested_qty
    )
    is_planned = filled_qty <= Decimal("0") and (qty is None or qty <= Decimal("0"))
    eff_entry = (
        entry_px
        if (entry_px is not None and entry_px > Decimal("0"))
        else _safe_decimal(getattr(rec, "avg_entry_price", None) or getattr(rec.intent, "entry_price", None))
    )
    direction = str(getattr(rec.intent, "direction", "long"))
    sl_px = _safe_decimal(getattr(rec.intent, "stop_loss", None))
    sl_pnl: Optional[Decimal] = None
    sl_dist_pct: Optional[Decimal] = None
    if eff_entry > Decimal("0") and eff_qty > Decimal("0") and sl_px > Decimal("0"):
        sl_pnl = _signed_pnl(direction, eff_entry, sl_px, eff_qty, contract_size)
    if cur_px is not None and cur_px > Decimal("0") and sl_px > Decimal("0"):
        sl_dist_pct = ((sl_px - cur_px) / cur_px) * Decimal("100")

    tp_items: List[Dict[str, Any]] = []
    total_tp_pnl = Decimal("0")
    has_tp_pnl = False
    for idx, tp in enumerate(getattr(rec.intent, "take_profits", ()) or (), 1):
        tp_px = _safe_decimal(getattr(tp, "price", None))
        tp_ratio = _safe_decimal(getattr(tp, "ratio", None))
        tp_qty = eff_qty * tp_ratio
        tp_pnl: Optional[Decimal] = None
        tp_dist_pct: Optional[Decimal] = None
        if eff_entry > Decimal("0") and tp_qty > Decimal("0") and tp_px > Decimal("0"):
            tp_pnl = _signed_pnl(direction, eff_entry, tp_px, tp_qty, contract_size)
            total_tp_pnl += tp_pnl
            has_tp_pnl = True
        if cur_px is not None and cur_px > Decimal("0") and tp_px > Decimal("0"):
            tp_dist_pct = ((tp_px - cur_px) / cur_px) * Decimal("100")
        tp_items.append(
            {
                "index": idx,
                "price": tp_px,
                "ratio": tp_ratio,
                "qty": tp_qty,
                "pnl": tp_pnl,
                "dist_pct": tp_dist_pct,
            }
        )

    rr_ratio: Optional[Decimal] = None
    if has_tp_pnl and sl_pnl is not None and sl_pnl < Decimal("0"):
        rr_ratio = (total_tp_pnl / abs(sl_pnl)).quantize(Decimal("0.01"))

    unrealized_pnl: Optional[Decimal] = None
    if (
        not is_planned
        and cur_px is not None
        and cur_px > Decimal("0")
        and eff_entry > Decimal("0")
        and eff_qty > Decimal("0")
    ):
        unrealized_pnl = _signed_pnl(direction, eff_entry, cur_px, eff_qty, contract_size)

    return {
        "is_planned": is_planned,
        "qty": eff_qty,
        "entry_price": eff_entry,
        "sl_price": sl_px,
        "sl_pnl": sl_pnl,
        "sl_dist_pct": sl_dist_pct,
        "tp_items": tp_items,
        "total_tp_pnl": total_tp_pnl if has_tp_pnl else None,
        "rr_ratio": rr_ratio,
        "unrealized_pnl": unrealized_pnl,
    }


def format_notification_message(event_type: str, title: str, details: Mapping[str, Any]) -> str:
    """将执行事件格式化为易读的纯文本 Telegram 消息（避免 HTML/Markdown 转义脆弱性）。"""
    icon_map = {
        "signal_approved": "📡",
        "signal_rejected": "🚫",
        "signal_expired": "⌛",
        "entry_placed": "📥",
        "entry_filled": "✅",
        "stop_loss_updated": "🛡️",
        "intent_closed": "🏁",
        "intent_canceled": "❎",
        "error": "🚨",
        "reconcile_issues": "⚠️",
        "runner_paused": "⏸️",
        "runner_resumed": "▶️",
        "data_collection": "📦",
    }
    icon = icon_map.get(event_type, "ℹ️")
    lines = [f"{icon} [{event_type}] {title}"]

    summary_parts: List[str] = []
    if details.get("symbol"):
        summary_parts.append(str(details["symbol"]))
    if details.get("direction"):
        d_str = str(details["direction"]).upper()
        if "LONG" in d_str:
            summary_parts.append("LONG 📈")
        elif "SHORT" in d_str:
            summary_parts.append("SHORT 📉")
        else:
            summary_parts.append(d_str)
    if "dry_run" in details and details["dry_run"] is not None:
        summary_parts.append("🧪 DRY-RUN" if details["dry_run"] else "🔴 LIVE")
    if summary_parts:
        lines.append("📌 " + " · ".join(summary_parts))

    ordered_keys = (
        "intent_id",
        "symbol",
        "direction",
        "execution_mode",
        "dry_run",
        "status",
        "reference_price",
        "entry_price",
        "avg_entry_price",
        "suggested_qty",
        "filled_qty",
        "effective_leverage",
        "stop_loss",
        "new_stop_loss",
        "take_profits",
        "stop_order_id",
        "tp_order_ids",
        "realized_pnl",
        "reason",
        "error",
    )
    seen = set()
    for key in ordered_keys:
        if key in details and details[key] is not None:
            seen.add(key)
            if key == "take_profits":
                val: Any = _format_tp_targets(details[key])
            elif key == "realized_pnl":
                val = _format_pnl_value(details[key])
            else:
                val = details[key]
            lines.append(f"- {key}: {val}")
    for key, val in details.items():
        if key not in seen and val is not None:
            lines.append(f"- {key}: {val}")
    return "\n".join(lines)


def build_notification_reply_markup(
    event_type: str,
    details: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """为执行事件构造上下文快捷操作内联键盘。"""
    raw_intent_id = details.get("intent_id")
    intent_id = str(raw_intent_id).strip() if raw_intent_id else ""
    if event_type in ("signal_approved", "entry_placed", "entry_filled", "stop_loss_updated"):
        rows: List[List[Dict[str, str]]] = []
        if intent_id:
            rows.append(
                [
                    {
                        "text": "🔎 查看该意图",
                        "callback_data": _encode_intent_callback("iv", intent_id),
                    }
                ]
            )
        rows.extend(
            [
                [
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                    {"text": "📦 在途意图", "callback_data": "menu:positions"},
                ],
                [
                    {"text": "⏸️ 暂停运行", "callback_data": "action:pause"},
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ],
            ]
        )
        return {"inline_keyboard": rows}
    if event_type in ("reconcile_issues", "error"):
        return {
            "inline_keyboard": [
                [
                    {"text": "🔍 立即对账", "callback_data": "menu:reconcile"},
                    {"text": "⏸️ 暂停运行", "callback_data": "action:pause"},
                ],
                [
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ],
            ]
        }
    if event_type == "runner_paused":
        return {
            "inline_keyboard": [
                [
                    {"text": "▶️ 恢复运行", "callback_data": "action:resume"},
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                ],
                [{"text": "📱 主菜单", "callback_data": "menu:home"}],
            ]
        }
    if event_type in ("runner_resumed", "intent_closed", "intent_canceled", "signal_expired", "signal_rejected"):
        return {
            "inline_keyboard": [
                [
                    {"text": "💰 盈亏统计", "callback_data": "menu:pnl"},
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ]
            ]
        }
    return None


class TelegramNotifier:
    """异步 Telegram Bot 消息推送器（异常隔离，token 自动脱敏）。"""

    def __init__(
        self,
        config: TelegramConfig,
        *,
        send_fn: Optional[Callable[[str, str], Any]] = None,
        send_markup_fn: Optional[Callable[[str, str, Optional[Mapping[str, Any]]], Any]] = None,
        edit_fn: Optional[Callable[[str, int, str, Optional[Mapping[str, Any]]], Any]] = None,
        answer_cb_fn: Optional[Callable[[str, Optional[str], bool], Any]] = None,
    ) -> None:
        self.config = config
        self._send_fn = send_fn
        self._send_markup_fn = send_markup_fn
        self._edit_fn = edit_fn
        self._answer_cb_fn = answer_cb_fn
        self.last_error: Optional[str] = None
        self._session: requests.Session = requests.Session()

    def close(self) -> None:
        """关闭底层复用的 HTTP 连接池。"""
        try:
            self._session.close()
        except Exception:  # noqa: BLE001
            pass

    def _post_api(self, method: str, payload: Mapping[str, Any]) -> Any:
        url = f"https://api.telegram.org/bot{self.config.bot_token}/{method}"
        post_fn = requests.post if requests.post is not _ORIG_REQUESTS_POST else self._session.post
        resp = post_fn(
            url,
            json=dict(payload),
            timeout=self.config.request_timeout_sec,
        )
        if resp.status_code >= 400:
            desc = ""
            try:
                err_json = resp.json()
                if isinstance(err_json, dict):
                    desc = str(err_json.get("description", ""))
            except Exception:  # noqa: BLE001
                desc = ""
            if method == "editMessageText" and "message is not modified" in desc.lower():
                return {"ok": True, "result": True}
            resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and not data.get("ok"):
            desc = str(data.get("description", data))
            if method == "editMessageText" and "message is not modified" in desc.lower():
                return data
            raise RuntimeError(f"Telegram {method} 返回 ok=false: {desc}")
        return data

    def _sync_send(
        self,
        chat_id: str,
        text: str,
        reply_markup: Optional[Mapping[str, Any]] = None,
    ) -> None:
        payload: Dict[str, Any] = {"chat_id": chat_id, "text": text}
        if reply_markup is not None:
            payload["reply_markup"] = dict(reply_markup)
        self._post_api("sendMessage", payload)

    def _sync_edit(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        reply_markup: Optional[Mapping[str, Any]] = None,
    ) -> None:
        payload: Dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": int(message_id),
            "text": text,
        }
        if reply_markup is not None:
            payload["reply_markup"] = dict(reply_markup)
        self._post_api("editMessageText", payload)

    def _sync_answer_callback(
        self,
        callback_query_id: str,
        text: Optional[str] = None,
        show_alert: bool = False,
    ) -> None:
        payload: Dict[str, Any] = {
            "callback_query_id": callback_query_id,
            "show_alert": bool(show_alert),
        }
        if text:
            payload["text"] = text[:200]
        self._post_api("answerCallbackQuery", payload)

    async def send_text(
        self,
        text: str,
        *,
        chat_id: Optional[str] = None,
        reply_markup: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        target = str(chat_id or self.config.chat_id)
        try:
            if self._send_markup_fn is not None:
                res = self._send_markup_fn(target, text, reply_markup)
                if asyncio.iscoroutine(res):
                    await res
            elif self._send_fn is not None:
                res = self._send_fn(target, text)
                if asyncio.iscoroutine(res):
                    await res
            else:
                await asyncio.to_thread(self._sync_send, target, text, reply_markup)
            self.last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = _redact_token(str(exc), self.config.bot_token)
            logger.warning("Telegram 发送失败: %s", self.last_error)
            return False

    async def edit_message_text(
        self,
        chat_id: str | int,
        message_id: int,
        text: str,
        *,
        reply_markup: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        target = str(chat_id)
        try:
            if self._edit_fn is not None:
                res = self._edit_fn(target, int(message_id), text, reply_markup)
                if asyncio.iscoroutine(res):
                    await res
            elif self._send_markup_fn is not None:
                res = self._send_markup_fn(target, text, reply_markup)
                if asyncio.iscoroutine(res):
                    await res
            elif self._send_fn is not None:
                res = self._send_fn(target, text)
                if asyncio.iscoroutine(res):
                    await res
            else:
                await asyncio.to_thread(
                    self._sync_edit,
                    target,
                    int(message_id),
                    text,
                    reply_markup,
                )
            self.last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = _redact_token(str(exc), self.config.bot_token)
            logger.warning("Telegram 编辑消息失败: %s", self.last_error)
            return False

    async def answer_callback_query(
        self,
        callback_query_id: str,
        *,
        text: Optional[str] = None,
        show_alert: bool = False,
    ) -> bool:
        try:
            if self._answer_cb_fn is not None:
                res = self._answer_cb_fn(callback_query_id, text, show_alert)
                if asyncio.iscoroutine(res):
                    await res
            elif self._send_fn is None and self._send_markup_fn is None and self._edit_fn is None:
                await asyncio.to_thread(
                    self._sync_answer_callback,
                    callback_query_id,
                    text,
                    show_alert,
                )
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = _redact_token(str(exc), self.config.bot_token)
            logger.warning("Telegram answerCallbackQuery 失败: %s", self.last_error)
            return False

    async def notify(self, event_type: str, title: str, details: Mapping[str, Any]) -> None:
        text = format_notification_message(event_type, title, details)
        reply_markup = build_notification_reply_markup(event_type, details)
        await self.send_text(text, reply_markup=reply_markup)


class TelegramBotController:
    """Telegram Bot 交互式菜单、内联键盘与指令轮询控制器。"""

    def __init__(
        self,
        config: TelegramConfig,
        *,
        notifier: Optional[TelegramNotifier] = None,
        supervisor: Optional[Any] = None,
        runners_by_account: Optional[Mapping[str, Any]] = None,
        send_fn: Optional[Callable[[str, str], Any]] = None,
        send_markup_fn: Optional[Callable[[str, str, Optional[Mapping[str, Any]]], Any]] = None,
        edit_fn: Optional[Callable[[str, int, str, Optional[Mapping[str, Any]]], Any]] = None,
        answer_cb_fn: Optional[Callable[[str, Optional[str], bool], Any]] = None,
        poll_fn: Optional[Callable[[Optional[int], int], Any]] = None,
        menu_sync_fn: Optional[Callable[[Sequence[Mapping[str, str]]], Any]] = None,
    ) -> None:
        self.config = config
        self.supervisor: Optional[Any] = supervisor
        self.runners_by_account: Optional[Dict[str, Any]] = (
            dict(runners_by_account) if runners_by_account is not None else None
        )
        self.notifier = notifier or TelegramNotifier(
            config,
            send_fn=send_fn,
            send_markup_fn=send_markup_fn,
            edit_fn=edit_fn,
            answer_cb_fn=answer_cb_fn,
        )
        self._poll_fn = poll_fn
        self._menu_sync_fn = menu_sync_fn
        self._offset: Optional[int] = None
        self.last_error: Optional[str] = None
        self._max_intent_tokens: int = 2_000
        self._intent_id_by_token: "OrderedDict[str, str]" = OrderedDict()
        self._poll_session: requests.Session = requests.Session()

    def close(self) -> None:
        """停机关闭长轮询与通知连接池（P1-05）。"""
        try:
            self._poll_session.close()
        except Exception:  # noqa: BLE001
            pass
        close_fn = getattr(self.notifier, "close", None)
        if callable(close_fn):
            close_fn()

    def _remember_intent_token(self, short_key: str, intent_id: str) -> None:
        if short_key in self._intent_id_by_token:
            self._intent_id_by_token.move_to_end(short_key)
        self._intent_id_by_token[short_key] = intent_id
        while len(self._intent_id_by_token) > self._max_intent_tokens:
            self._intent_id_by_token.popitem(last=False)

    def _encode_intent_cb(self, prefix: str, intent_id: str) -> str:
        encoded = _encode_intent_callback(prefix, intent_id)
        if encoded.startswith(f"{prefix}:#"):
            short_key = encoded.split(":#", 1)[1]
            self._remember_intent_token(short_key, intent_id)
        return encoded

    def _resolve_intent_cb(self, raw_id: str, runner: Any = None) -> str:
        if raw_id.startswith("#"):
            key = raw_id[1:]
            if key in self._intent_id_by_token:
                self._intent_id_by_token.move_to_end(key)
                return self._intent_id_by_token[key]
            store = getattr(runner, "store", None)
            if store is not None:
                for rec in store.list_intents():
                    h = hashlib.sha1(rec.intent_id.encode("utf-8")).hexdigest()[:12]
                    if h == key:
                        self._remember_intent_token(key, rec.intent_id)
                        return rec.intent_id
        return raw_id

    def _sync_register_menu(self, commands: Sequence[Mapping[str, str]]) -> None:
        self.notifier._post_api(
            "setMyCommands",
            {"commands": [dict(c) for c in commands]},
        )
        self.notifier._post_api(
            "setChatMenuButton",
            {"menu_button": {"type": "commands"}},
        )

    async def sync_menu(
        self,
        commands: Optional[Sequence[Mapping[str, str]]] = None,
    ) -> bool:
        """向 Telegram 注册 Bot 命令菜单（setMyCommands + setChatMenuButton）。"""
        cmd_list = list(commands or DEFAULT_BOT_COMMANDS)
        try:
            if self._menu_sync_fn is not None:
                res = self._menu_sync_fn(cmd_list)
                if asyncio.iscoroutine(res):
                    await res
            else:
                await asyncio.to_thread(self._sync_register_menu, cmd_list)
            self.last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = _redact_token(str(exc), self.config.bot_token)
            logger.warning("Telegram 同步菜单失败: %s", self.last_error)
            return False

    def _sync_get_updates(self, offset: Optional[int], timeout_sec: int) -> List[Dict[str, Any]]:
        url = f"https://api.telegram.org/bot{self.config.bot_token}/getUpdates"
        params: Dict[str, Any] = {
            "timeout": timeout_sec,
            "allowed_updates": json.dumps(list(self.config.allowed_updates)),
        }
        if offset is not None:
            params["offset"] = offset
        get_fn = requests.get if requests.get is not _ORIG_REQUESTS_GET else self._poll_session.get
        resp = get_fn(
            url,
            params=params,
            timeout=float(timeout_sec) + self.config.request_timeout_sec,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or not payload.get("ok"):
            return []
        result = payload.get("result")
        return list(result) if isinstance(result, list) else []

    async def _fetch_updates(self) -> List[Dict[str, Any]]:
        if self._poll_fn is not None:
            res = self._poll_fn(self._offset, self.config.poll_timeout_sec)
            if asyncio.iscoroutine(res):
                res = await res
            return list(res or [])
        return await asyncio.to_thread(
            self._sync_get_updates,
            self._offset,
            self.config.poll_timeout_sec,
        )

    @staticmethod
    def _runner_paused(runner: Any) -> bool:
        return bool(getattr(runner, "paused", False))

    @staticmethod
    def _safe_list_non_terminal(runner: Any) -> List[Any]:
        store = getattr(runner, "store", None)
        if store is None:
            return []
        return list(store.list_non_terminal_intents())

    @staticmethod
    def _safe_list_all(runner: Any) -> List[Any]:
        store = getattr(runner, "store", None)
        if store is None:
            return []
        return list(store.list_intents())

    # ------------------------------------------------------------------
    # P2-07: 多账号聚合控制面（兼容 supervisor 鸭子类型与 runners_by_account）
    # ------------------------------------------------------------------

    @staticmethod
    def _is_supervisor(obj: Any) -> bool:
        return (
            obj is not None
            and callable(getattr(obj, "list_account_ids", None))
            and (
                callable(getattr(obj, "get_context", None))
                or callable(getattr(obj, "get_status_snapshot", None))
            )
        )

    def _resolve_supervisor(self, runner: Any) -> Optional[Any]:
        if self._is_supervisor(runner):
            return runner
        if self._is_supervisor(self.supervisor):
            return self.supervisor
        return None

    def _resolve_scanners(self, runner: Any) -> List[Tuple[Any, Any]]:
        """解析单账号或多账号模式下的 `(scanner, target_runner)` 列表。"""
        sup = self._resolve_supervisor(runner)
        if sup is not None and callable(getattr(sup, "list_scanners", None)):
            out: List[Tuple[Any, Any]] = []
            for sc in sup.list_scanners() or ():
                if not hasattr(sc, "status_summary"):
                    continue
                acc_id = str(getattr(getattr(sc, "config", None), "account_id", "") or "")
                _, target_runner = self._get_account_ctx_and_runner(sup, acc_id) if acc_id else (None, None)
                out.append((sc, target_runner or runner))
            if out:
                return out
        scanner = getattr(runner, "strategy_scanner", None)
        if scanner is not None and hasattr(scanner, "status_summary"):
            return [(scanner, runner)]
        return []

    def _resolve_runners_map(self, runner: Any) -> Optional[Dict[str, Any]]:
        if isinstance(runner, Mapping):
            return dict(runner)
        if self.runners_by_account is not None:
            return dict(self.runners_by_account)
        return None

    def _is_multi_account(self, runner: Any) -> bool:
        return self._resolve_supervisor(runner) is not None or self._resolve_runners_map(runner) is not None

    def _list_account_ids(self, runner: Any) -> List[str]:
        sup = self._resolve_supervisor(runner)
        if sup is not None:
            return [str(aid) for aid in sup.list_account_ids()]
        rmap = self._resolve_runners_map(runner)
        if rmap is not None:
            return sorted(str(k) for k in rmap.keys())
        return []

    def _get_account_ctx_and_runner(
        self, runner: Any, account_id: str
    ) -> Tuple[Optional[Any], Optional[Any]]:
        sup = self._resolve_supervisor(runner)
        if sup is not None:
            get_ctx = getattr(sup, "get_context", None)
            if callable(get_ctx):
                try:
                    ctx = get_ctx(account_id)
                except Exception:  # noqa: BLE001
                    return None, None
                if ctx is None:
                    return None, None
                acct_runner = getattr(ctx, "runner", ctx)
                return ctx, acct_runner
            return None, None
        rmap = self._resolve_runners_map(runner)
        if rmap is not None:
            entry = rmap.get(account_id)
            if entry is None:
                return None, None
            return entry, getattr(entry, "runner", entry)
        return None, None

    @staticmethod
    def _detect_env_tag(
        ctx: Any,
        acct_runner: Any,
        snap_item: Optional[Mapping[str, Any]] = None,
    ) -> str:
        def _from_env_str(raw: Any) -> Optional[str]:
            if raw is None:
                return None
            val = str(raw).strip().lower()
            if val == "live":
                return "[LIVE]"
            if val in ("sandbox", "testnet", "demo", "dry_run", "dry-run", "paper"):
                return "[SANDBOX]"
            return None

        if isinstance(snap_item, Mapping):
            tag = _from_env_str(snap_item.get("environment"))
            if tag:
                return tag
            if snap_item.get("sandbox") is not None:
                return "[SANDBOX]" if bool(snap_item.get("sandbox")) else "[LIVE]"
            if snap_item.get("live") is not None:
                return "[LIVE]" if bool(snap_item.get("live")) else "[SANDBOX]"

        for obj in (
            getattr(ctx, "profile", None),
            ctx,
            getattr(acct_runner, "profile", None),
            acct_runner,
        ):
            if obj is None:
                continue
            tag = _from_env_str(getattr(obj, "environment", None))
            if tag:
                return tag
            sbx = getattr(obj, "sandbox", None)
            if isinstance(sbx, bool):
                return "[SANDBOX]" if sbx else "[LIVE]"
            live_flag = getattr(obj, "live", None)
            if isinstance(live_flag, bool):
                return "[LIVE]" if live_flag else "[SANDBOX]"

        cfg = getattr(acct_runner, "config", None)
        pol = getattr(acct_runner, "policy", None)
        backend = getattr(acct_runner, "backend", None)
        adapter = getattr(backend, "_adapter", None) or getattr(backend, "adapter", None)
        if adapter is not None and isinstance(getattr(adapter, "sandbox", None), bool):
            return "[SANDBOX]" if adapter.sandbox else "[LIVE]"
        if bool(getattr(cfg, "confirm_live", False)) and bool(getattr(pol, "allow_live", False)):
            return "[LIVE]"
        return "[SANDBOX]"

    @staticmethod
    def _detect_exchange(
        ctx: Any,
        acct_runner: Any,
        snap_item: Optional[Mapping[str, Any]] = None,
    ) -> str:
        if isinstance(snap_item, Mapping) and snap_item.get("exchange"):
            return str(snap_item["exchange"])
        for obj in (getattr(ctx, "profile", None), ctx, acct_runner):
            if obj is not None and getattr(obj, "exchange", None):
                return str(getattr(obj, "exchange"))
        return ""

    def _account_non_terminal_intents(
        self,
        runner: Any,
        account_id: str,
        ctx: Any,
        acct_runner: Any,
    ) -> List[Any]:
        store = getattr(acct_runner, "store", None) or getattr(ctx, "store", None)
        if store is None:
            return []
        try:
            recs = list(store.list_non_terminal_intents(account_id=account_id))
        except TypeError:
            all_recs = list(store.list_non_terminal_intents())
            recs = [r for r in all_recs if getattr(r, "account_id", None) == account_id]
            if not recs and all_recs:
                # 独立 store 且记录为默认 account_id="default" 时允许回退展示，共享 store 严禁串号
                all_ids = self._list_account_ids(runner)
                shared = False
                for other_id in all_ids:
                    if other_id == account_id:
                        continue
                    o_ctx, o_runner = self._get_account_ctx_and_runner(runner, other_id)
                    o_store = getattr(o_runner, "store", None) or getattr(o_ctx, "store", None)
                    if o_store is store:
                        shared = True
                        break
                if not shared:
                    recs = all_recs
            return recs

        if not recs:
            # 同样处理单账号独享 store 但意图以默认 account_id='default' 落库的情况
            all_ids = self._list_account_ids(runner)
            shared = False
            for other_id in all_ids:
                if other_id == account_id:
                    continue
                o_ctx, o_runner = self._get_account_ctx_and_runner(runner, other_id)
                o_store = getattr(o_runner, "store", None) or getattr(o_ctx, "store", None)
                if o_store is store:
                    shared = True
                    break
            if not shared:
                recs = list(store.list_non_terminal_intents())
        return recs

    async def _fetch_supervisor_snapshot(self, sup: Any) -> Dict[str, Any]:
        snap_fn = getattr(sup, "get_status_snapshot", None)
        if not callable(snap_fn):
            return {}
        try:
            raw = snap_fn()
            if asyncio.iscoroutine(raw):
                raw = await raw
        except Exception as exc:  # noqa: BLE001
            logger.warning("获取 supervisor 状态快照失败: %s", _redact_token(str(exc), self.config.bot_token))
            return {}
        if not isinstance(raw, Mapping):
            return {}
        accounts_block = raw.get("accounts")
        if isinstance(accounts_block, Mapping):
            return {str(k): v for k, v in accounts_block.items() if isinstance(v, Mapping)}
        return {str(k): v for k, v in raw.items() if isinstance(v, Mapping)}

    @staticmethod
    async def _call_account_action(
        sup: Any,
        method_name: str,
        account_id: str,
        *,
        reason: str = "telegram",
    ) -> Any:
        fn = getattr(sup, method_name, None)
        if not callable(fn):
            return None
        try:
            res = fn(account_id, reason=reason)
        except TypeError:
            res = fn(account_id)
        if asyncio.iscoroutine(res):
            res = await res
        return res

    async def _build_multi_status_view_async(
        self,
        runner: Any,
        account_filter: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        all_ids = self._list_account_ids(runner)
        if account_filter:
            if account_filter not in all_ids:
                return (
                    f"⚠️ 未找到账号: {account_filter}（已注册: {', '.join(all_ids) or '无'}）",
                    {"inline_keyboard": [[{"text": "📊 全部账号状态", "callback_data": "menu:status"}]]},
                )
            target_ids = [account_filter]
        else:
            target_ids = all_ids

        sup = self._resolve_supervisor(runner)
        snapshot = await self._fetch_supervisor_snapshot(sup) if sup is not None else {}

        if not target_ids:
            return (
                "📊 exbot 多账号状态概览: 当前未注册任何账号。",
                {"inline_keyboard": [[{"text": "🔄 刷新状态", "callback_data": "menu:status"}]]},
            )

        title = (
            f"📊 exbot 账号状态: {account_filter}"
            if account_filter
            else f"📊 exbot 多账号状态概览 ({len(target_ids)} 个账号):"
        )
        lines = [title]
        for aid in target_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            snap_item = snapshot.get(aid) if isinstance(snapshot.get(aid), Mapping) else None
            env_tag = self._detect_env_tag(ctx, acct_runner, snap_item)
            exchange = self._detect_exchange(ctx, acct_runner, snap_item)
            ex_txt = f" ({exchange})" if exchange else ""
            if isinstance(snap_item, Mapping) and "paused" in snap_item:
                paused = bool(snap_item["paused"])
            else:
                paused = bool(getattr(ctx, "paused", False)) or self._runner_paused(acct_runner)
            state_badge = "⏸️ PAUSED" if paused else "🟢 RUNNING"
            recs = self._account_non_terminal_intents(runner, aid, ctx, acct_runner)
            if isinstance(snap_item, Mapping) and not recs:
                snap_intents = snap_item.get(
                    "active_intents", snap_item.get("non_terminal_intents")
                )
                if snap_intents is None:
                    snap_intents = snap_item.get("active_positions", 0)
                active_cnt = int(snap_intents or 0)
            else:
                active_cnt = len(recs)
            pos_suffix = ""
            if isinstance(snap_item, Mapping) and snap_item.get("active_positions") is not None:
                pos_suffix = f" | 持仓: {int(snap_item['active_positions'])}"
            lines.append(
                f"\n🔹 {aid} {env_tag}{ex_txt} | {state_badge} | 在途意图: {active_cnt}{pos_suffix}"
            )
            for rec in recs[:5]:
                tps = ", ".join(f"{tp.price}({tp.ratio})" for tp in rec.intent.take_profits) or "-"
                entry_px = rec.avg_entry_price or rec.intent.entry_price or "-"
                lines.append(
                    f"  • {rec.intent_id} | {rec.intent.symbol} {rec.intent.direction} "
                    f"| status={rec.status} | qty={rec.filled_qty}/{rec.suggested_qty} "
                    f"| entry={entry_px} | SL={rec.intent.stop_loss} | TP=[{tps}]"
                )
        cb_refresh = f"menu:status:{account_filter}" if account_filter else "menu:status"
        rows: List[List[Dict[str, str]]] = [
            [
                {"text": "🔄 刷新状态", "callback_data": cb_refresh},
                {"text": "📈 实时仓位/余额", "callback_data": "menu:live_positions"},
            ],
            [
                {"text": "📦 在途意图", "callback_data": "menu:positions"},
                {"text": "📡 信号状态", "callback_data": "menu:signal"},
            ],
            [
                {"text": "⏸️ 全部暂停", "callback_data": "action:pause"},
                {"text": "▶️ 全部恢复", "callback_data": "action:resume"},
            ],
            [
                {"text": "📱 主菜单", "callback_data": "menu:home"},
            ],
        ]
        return "\n".join(lines), {"inline_keyboard": rows}

    def _build_multi_positions_view(
        self,
        runner: Any,
        account_filter: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        all_ids = self._list_account_ids(runner)
        if account_filter:
            if account_filter not in all_ids:
                return (
                    f"⚠️ 未找到账号: {account_filter}（已注册: {', '.join(all_ids) or '无'}）",
                    {"inline_keyboard": [[{"text": "📦 全部账号意图", "callback_data": "menu:positions"}]]},
                )
            target_ids = [account_filter]
        else:
            target_ids = all_ids

        grouped: List[Tuple[str, str, List[Any]]] = []
        total_count = 0
        for aid in target_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            env_tag = self._detect_env_tag(ctx, acct_runner)
            recs = self._account_non_terminal_intents(runner, aid, ctx, acct_runner)
            grouped.append((aid, env_tag, recs))
            total_count += len(recs)

        header = (
            f"📦 账号 {account_filter} 在途/活跃意图 ({total_count} 笔):"
            if account_filter
            else f"📦 多账号在途/活跃意图 (共 {total_count} 笔):"
        )
        lines = [header]
        for aid, env_tag, recs in grouped:
            lines.append(f"\n🔹 {aid} {env_tag} ({len(recs)} 笔):")
            if not recs:
                lines.append("  • 暂无在途意图")
                continue
            for rec in recs[:10]:
                lines.append(
                    f"  • {env_tag} {rec.intent_id} | {rec.intent.symbol} {rec.intent.direction} "
                    f"| {rec.status} | qty={rec.filled_qty}/{rec.suggested_qty} | SL={rec.intent.stop_loss}"
                )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🔄 刷新列表", "callback_data": "menu:positions"},
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                ]
            ]
        }
        return "\n".join(lines), markup

    async def _pause_accounts_async(
        self,
        runner: Any,
        account_id: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        all_ids = self._list_account_ids(runner)
        is_all = not account_id or account_id.lower() == "all"
        if not is_all and account_id not in all_ids:
            return (
                f"⚠️ 未找到账号: {account_id}（已注册: {', '.join(all_ids) or '无'}）",
                {"inline_keyboard": [[{"text": "📊 状态概览", "callback_data": "menu:status"}]]},
            )
        target_ids = all_ids if is_all else [account_id]  # type: ignore[list-item]
        sup = self._resolve_supervisor(runner)
        paused_labels: List[str] = []
        errors: List[str] = []
        for aid in target_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            env_tag = self._detect_env_tag(ctx, acct_runner)
            try:
                if sup is not None and callable(getattr(sup, "pause_account", None)):
                    await self._call_account_action(sup, "pause_account", aid, reason="telegram")
                elif acct_runner is not None:
                    pause_locked_fn = getattr(acct_runner, "pause_locked", None)
                    if callable(pause_locked_fn):
                        await pause_locked_fn(reason="telegram")
                    elif callable(getattr(acct_runner, "pause", None)):
                        acct_runner.pause(reason="telegram")
                paused_labels.append(f"{aid} {env_tag}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{aid}: {_redact_token(str(exc), self.config.bot_token)}")

        if len(target_ids) == 1 and not is_all:
            aid = target_ids[0]
            label = paused_labels[0] if paused_labels else aid
            reply = f"⏸️ 已手动暂停账号 {label}（停止轮询对账与新单提交）。发送 /resume {aid} 恢复。"
            resume_cb = f"action:resume:{aid}" if len(f"action:resume:{aid}".encode("utf-8")) <= 64 else "action:resume"
        else:
            reply = f"⏸️ 已手动暂停全部账号 ({len(paused_labels)}): {', '.join(paused_labels) or '无'}。发送 /resume 恢复。"
            resume_cb = "action:resume"
        if errors:
            reply += "\n⚠️ 部分异常: " + "; ".join(errors[:3])
        markup = {
            "inline_keyboard": [
                [
                    {"text": "▶️ 恢复运行", "callback_data": resume_cb},
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                ]
            ]
        }
        return reply, markup

    async def _resume_accounts_async(
        self,
        runner: Any,
        account_id: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        all_ids = self._list_account_ids(runner)
        is_all = not account_id or account_id.lower() == "all"
        if not is_all and account_id not in all_ids:
            return (
                f"⚠️ 未找到账号: {account_id}（已注册: {', '.join(all_ids) or '无'}）",
                {"inline_keyboard": [[{"text": "📊 状态概览", "callback_data": "menu:status"}]]},
            )
        target_ids = all_ids if is_all else [account_id]  # type: ignore[list-item]
        sup = self._resolve_supervisor(runner)
        resumed_labels: List[str] = []
        errors: List[str] = []
        for aid in target_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            env_tag = self._detect_env_tag(ctx, acct_runner)
            try:
                if sup is not None and callable(getattr(sup, "resume_account", None)):
                    await self._call_account_action(sup, "resume_account", aid, reason="telegram")
                elif acct_runner is not None and callable(getattr(acct_runner, "resume", None)):
                    acct_runner.resume(reason="telegram")
                resumed_labels.append(f"{aid} {env_tag}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{aid}: {_redact_token(str(exc), self.config.bot_token)}")

        if len(target_ids) == 1 and not is_all:
            aid = target_ids[0]
            label = resumed_labels[0] if resumed_labels else aid
            reply = f"▶️ 已手动恢复账号 {label} 运行。"
        else:
            reply = f"▶️ 已手动恢复全部账号 ({len(resumed_labels)}): {', '.join(resumed_labels) or '无'}。"
        if errors:
            reply += "\n⚠️ 部分异常: " + "; ".join(errors[:3])
        markup = {
            "inline_keyboard": [
                [
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                    {"text": "📦 在途意图", "callback_data": "menu:positions"},
                ]
            ]
        }
        return reply, markup

    def _build_multi_panic_confirm_view(
        self,
        runner: Any,
        target: str,
    ) -> Tuple[str, Dict[str, Any]]:
        all_ids = self._list_account_ids(runner)
        norm_target = (target or "all").strip()
        is_all = norm_target.lower() == "all"
        if not is_all and norm_target not in all_ids:
            return (
                f"⚠️ 未找到账号: {norm_target}（已注册: {', '.join(all_ids) or '无'}）",
                {"inline_keyboard": [[{"text": "📊 状态概览", "callback_data": "menu:status"}]]},
            )
        target_ids = all_ids if is_all else [norm_target]
        total_intents = 0
        labels: List[str] = []
        for aid in target_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            env_tag = self._detect_env_tag(ctx, acct_runner)
            recs = self._account_non_terminal_intents(runner, aid, ctx, acct_runner)
            total_intents += len(recs)
            labels.append(f"{aid} {env_tag}")
        if is_all:
            scope_desc = f"全部账号 ({', '.join(labels) or '无'})"
            cb_data = "action:panic_exec:all"
        else:
            scope_desc = f"账号 {labels[0]}"
            raw_cb = f"action:panic_exec:{norm_target}"
            cb_data = raw_cb if len(raw_cb.encode("utf-8")) <= 64 else self._encode_intent_cb("px", norm_target)
        reply = (
            f"⚠️ 确认对 {scope_desc} 执行紧急暂停并清理共 {total_intents} 笔在途意图吗？\n"
            "此操作将立即暂停目标账号、撤销挂单并市价平掉已有持仓。"
        )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🛑 确认执行紧急清理", "callback_data": cb_data},
                    {"text": "↩️ 取消", "callback_data": "menu:status"},
                ]
            ]
        }
        return reply, markup

    async def _execute_multi_panic_async(
        self,
        runner: Any,
        target: str,
    ) -> Tuple[str, Dict[str, Any]]:
        all_ids = self._list_account_ids(runner)
        norm_target = (target or "all").strip()
        is_all = norm_target.lower() == "all"
        if not is_all and norm_target not in all_ids:
            return (
                f"⚠️ 未找到账号: {norm_target}（已注册: {', '.join(all_ids) or '无'}）",
                {"inline_keyboard": [[{"text": "📊 状态概览", "callback_data": "menu:status"}]]},
            )
        target_ids = all_ids if is_all else [norm_target]
        sup = self._resolve_supervisor(runner)
        lines = [
            f"🛑 已执行多账号紧急暂停与清理 (范围: {'ALL' if is_all else norm_target}):"
        ]
        errors: List[str] = []
        for aid in target_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            env_tag = self._detect_env_tag(ctx, acct_runner)
            try:
                if sup is not None and callable(getattr(sup, "panic_account", None)):
                    res = await self._call_account_action(
                        sup, "panic_account", aid, reason="telegram_panic"
                    )
                    if isinstance(res, Mapping):
                        canceled_val = res.get("canceled")
                        exited_val = res.get("exited")
                        res_errors: List[str] = []
                        raw_top_errs = res.get("errors")
                        if isinstance(raw_top_errs, (list, tuple)):
                            for e in raw_top_errs:
                                if isinstance(e, Mapping):
                                    iid = e.get("intent_id") or ""
                                    emsg = e.get("error") or str(e)
                                    res_errors.append(f"{iid}: {emsg}" if iid else str(emsg))
                                elif e:
                                    res_errors.append(str(e))
                        raw_results = res.get("results")
                        handled_fallback = 0
                        if isinstance(raw_results, Mapping):
                            sub = raw_results.get(aid)
                            if isinstance(sub, Mapping):
                                if canceled_val is None and sub.get("canceled") is not None:
                                    canceled_val = sub.get("canceled")
                                if exited_val is None and sub.get("exited") is not None:
                                    exited_val = sub.get("exited")
                                if isinstance(sub.get("handled_intents"), (list, tuple)):
                                    handled_fallback = len(sub["handled_intents"])
                                if not res_errors and isinstance(sub.get("errors"), (list, tuple)):
                                    for e in sub["errors"]:
                                        if isinstance(e, Mapping):
                                            iid = e.get("intent_id") or ""
                                            emsg = e.get("error") or str(e)
                                            res_errors.append(f"{iid}: {emsg}" if iid else str(emsg))
                                        elif e:
                                            res_errors.append(str(e))
                        canceled_num = int(canceled_val or 0)
                        exited_num = int(exited_val or 0)
                        if canceled_val is None and exited_val is None and handled_fallback > 0:
                            detail = f"已处理={handled_fallback} | 撤单={canceled_num} | 强平={exited_num}"
                        else:
                            detail = f"撤单={canceled_num} | 强平={exited_num}"
                        if res_errors:
                            redacted_errs = [
                                _redact_token(str(e), self.config.bot_token) for e in res_errors
                            ]
                            for re_msg in redacted_errs:
                                errors.append(f"{aid}: {re_msg}")
                            detail += f" | ⚠️ 异常({len(redacted_errs)}): " + "; ".join(redacted_errs[:3])
                    elif res:
                        detail = _redact_token(str(res), self.config.bot_token)
                    else:
                        detail = "PAUSED & CLEANED"
                    lines.append(f"- {aid} {env_tag}: {detail}")
                elif acct_runner is not None:
                    sub_txt, _ = await self._execute_panic(acct_runner)
                    summary_line = " | ".join(sub_txt.splitlines()[1:3])
                    lines.append(f"- {aid} {env_tag}: {summary_line}")
                else:
                    lines.append(f"- {aid} {env_tag}: ⚠️ 无可用执行上下文")
            except Exception as exc:  # noqa: BLE001
                err_msg = _redact_token(str(exc), self.config.bot_token)
                errors.append(f"{aid}: {err_msg}")
                lines.append(f"- {aid} {env_tag}: 🚨 异常 ({err_msg})")
        if errors:
            lines.append(f"- 异常汇总 ({len(errors)}): " + "; ".join(errors[:3]))
        resume_cb = (
            f"action:resume:{norm_target}"
            if (not is_all and len(f"action:resume:{norm_target}".encode("utf-8")) <= 64)
            else "action:resume"
        )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "▶️ 恢复运行", "callback_data": resume_cb},
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                ]
            ]
        }
        return "\n".join(lines), markup

    @classmethod
    def _calc_pnl_stats(cls, runner: Any) -> Dict[str, Any]:
        records = cls._safe_list_all(runner)
        total_pnl = Decimal("0")
        closed_cnt = 0
        win_cnt = 0
        loss_cnt = 0
        active_cnt = 0
        for rec in records:
            status_val = str(getattr(rec, "status", ""))
            if status_val in ("pending", "validated", "entering", "active", "paused", "closing"):
                active_cnt += 1
            try:
                pnl = Decimal(str(getattr(rec, "realized_pnl", "0") or "0"))
            except (InvalidOperation, ValueError):
                pnl = Decimal("0")
            total_pnl += pnl
            if status_val == "closed":
                closed_cnt += 1
                if pnl > 0:
                    win_cnt += 1
                elif pnl < 0:
                    loss_cnt += 1
        return {
            "total_intents": len(records),
            "active_intents": active_cnt,
            "closed_intents": closed_cnt,
            "win_intents": win_cnt,
            "loss_intents": loss_cnt,
            "total_realized_pnl": total_pnl,
        }

    def build_main_menu(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        paused = self._runner_paused(runner)
        stats = self._calc_pnl_stats(runner)
        state_badge = "⏸️ PAUSED (已暂停)" if paused else "🟢 RUNNING (运行中)"
        toggle_btn = (
            {"text": "▶️ 恢复运行", "callback_data": "action:resume"}
            if paused
            else {"text": "⏸️ 暂停运行", "callback_data": "action:pause"}
        )
        text = (
            "🎛️ exbot 主控菜单\n"
            f"- 运行状态: {state_badge}\n"
            f"- 在途/活跃意图: {stats['active_intents']}\n"
            f"- 累计已实现盈亏: {_format_pnl_value(stats['total_realized_pnl'])}\n"
        )
        scanners = self._resolve_scanners(runner)
        for scanner, _ in scanners:
            s_info = scanner.status_summary()
            s_badge = "🟢 ON" if s_info.get("enabled") else "⏸️ OFF"
            acc_id = str(getattr(getattr(scanner, "config", None), "account_id", "") or "")
            acc_prefix = f"[{acc_id}] " if len(scanners) > 1 and acc_id else ""
            text += (
                f"- {acc_prefix}自动策略: {s_badge} ({s_info.get('strategy_name')} @ {s_info.get('exec_timeframe')})\n"
            )
            if s_info.get("last_status"):
                text += f"  最近扫盘: {s_info.get('last_status')} ({s_info.get('last_scan_iso') or '-'})\n"
            if s_info.get("signal_summary"):
                text += f"  信号进度: {s_info.get('signal_summary')}\n"
        text += "请选择下方操作按钮或直接发送 `/` 指令："
        rows: List[List[Dict[str, str]]] = [
            [
                {"text": "📈 实时仓位/余额", "callback_data": "menu:live_positions"},
                {"text": "📊 状态概览", "callback_data": "menu:status"},
            ],
            [
                {"text": "📦 在途意图", "callback_data": "menu:positions"},
                {"text": "💰 盈亏统计", "callback_data": "menu:pnl"},
            ],
            [
                {"text": "🔍 立即对账", "callback_data": "menu:reconcile"},
                {"text": "🗄️ 数据集状态", "callback_data": "menu:data_status"},
            ],
            [
                {"text": "🔄 手动收集", "callback_data": "action:collect_now"},
                toggle_btn,
            ],
            [
                {"text": "❓ 指令帮助", "callback_data": "menu:help"},
            ],
        ]
        if scanners:
            s_enabled = any(bool(sc.status_summary().get("enabled")) for sc, _ in scanners)
            rows.append(
                [
                    {"text": "📡 信号状态", "callback_data": "menu:signal"},
                    {
                        "text": "⏸️ 关闭自动策略" if s_enabled else "🤖 开启自动策略",
                        "callback_data": "action:toggle_scan",
                    },
                ]
            )
        rows.append([{"text": "🛑 紧急全撤/强平", "callback_data": "menu:panic_confirm"}])
        markup = {"inline_keyboard": rows}
        return text, markup

    @classmethod
    def _format_status(cls, runner: Any) -> str:
        paused = cls._runner_paused(runner)
        records = cls._safe_list_non_terminal(runner)
        lines = [
            f"📊 exbot 状态: {'PAUSED (已暂停)' if paused else 'RUNNING (运行中)'}",
            f"- 活跃/在途意图数: {len(records)}",
        ]
        scanner = getattr(runner, "strategy_scanner", None)
        if scanner is not None and hasattr(scanner, "status_summary"):
            s_info = scanner.status_summary()
            s_badge = "ON" if s_info.get("enabled") else "OFF"
            lines.append(
                f"- 自动策略扫盘: {s_badge} | {s_info.get('strategy_name')} @ {s_info.get('exec_timeframe')}"
                f" | 最近={s_info.get('last_status') or '-'}"
            )
        for rec in records[:10]:
            tps = ", ".join(f"{tp.price}({tp.ratio})" for tp in rec.intent.take_profits) or "-"
            entry_px = rec.avg_entry_price or rec.intent.entry_price or "-"
            lines.append(
                f"  • {rec.intent_id} | {rec.intent.symbol} {rec.intent.direction} "
                f"| status={rec.status} | qty={rec.filled_qty}/{rec.suggested_qty} "
                f"| entry={entry_px} | SL={rec.intent.stop_loss} | TP=[{tps}]"
            )
        return "\n".join(lines)

    def _build_status_view(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        paused = self._runner_paused(runner)
        toggle_btn = (
            {"text": "▶️ 恢复运行", "callback_data": "action:resume"}
            if paused
            else {"text": "⏸️ 暂停运行", "callback_data": "action:pause"}
        )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🔄 刷新状态", "callback_data": "menu:status"},
                    {"text": "📦 意图管理", "callback_data": "menu:positions"},
                ],
                [
                    toggle_btn,
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ],
            ]
        }
        return self._format_status(runner), markup

    @staticmethod
    def _format_signal_snapshot(snap: Mapping[str, Any], *, s_info: Optional[Mapping[str, Any]] = None) -> str:
        strategy_name = snap.get("strategy_name") or "-"
        symbol = snap.get("symbol") or "-"
        tf = snap.get("exec_timeframe") or "-"
        bar_bj = snap.get("bar_time_bj") or "-"
        bar_utc = snap.get("bar_time_utc") or "-"
        close_px = snap.get("close")
        close_txt = f"${float(close_px):.2f}" if close_px is not None else "-"
        sess_badge = "⏸️" if snap.get("blocked_session") else "🟢"
        sess_label = snap.get("session_label") or "-"

        lines = [
            f"📡 策略信号与市场状态 ({symbol})",
            f"- 策略: {strategy_name} @ {tf}",
            f"- 最新收盘K线: {bar_bj} ({bar_utc})",
            f"- 收盘价: {close_txt} | 时段: {sess_badge} {sess_label}",
        ]
        if s_info is not None:
            s_badge = "ON" if s_info.get("enabled") else "OFF"
            lines.append(
                f"- 自动扫盘: {s_badge} | 最近={s_info.get('last_status') or '-'}"
            )

        metrics = snap.get("metrics") or {}
        ch = metrics.get("channel") or {}
        m30 = metrics.get("30m") or {}
        m1 = metrics.get("1h") or {}
        m4 = metrics.get("4h") or {}
        if ch.get("lo") is not None and ch.get("hi") is not None:
            lines.append(
                f"- {ch.get('bars', 20)}h 通道: [{float(ch['lo']):.2f}, {float(ch['hi']):.2f}]"
            )
        if m30:
            p30: List[str] = []
            e20_30 = m30.get("ema20")
            e50_30 = m30.get("ema50")
            rsi30 = m30.get("rsi14")
            atr30 = m30.get("atr14")
            vr30 = m30.get("vol_ratio")
            bbz30 = m30.get("bbz")
            kcz30 = m30.get("kcz")
            lo24 = m30.get("prev_lo24")
            if e20_30 is not None and e50_30 is not None:
                p30.append(f"EMA20={e20_30:.2f} / EMA50={e50_30:.2f}")
            elif e20_30 is not None:
                p30.append(f"EMA20={e20_30:.2f}")
            if rsi30 is not None:
                p30.append(f"RSI={rsi30:.1f}")
            if atr30 is not None:
                p30.append(f"ATR={atr30:.3f}")
            if vr30 is not None:
                p30.append(f"量比={vr30:.2f}x")
            if bbz30 is not None:
                p30.append(f"bbz={bbz30:.2f}")
            if kcz30 is not None:
                p30.append(f"kcz={kcz30:.2f}")
            if lo24 is not None:
                p30.append(f"前24低=${lo24:.2f}")
            if p30:
                lines.append("- 30m 指标: " + " | ".join(p30))
        if m1:
            e20 = m1.get("ema20")
            e50 = m1.get("ema50")
            adx = m1.get("adx14")
            rsi = m1.get("rsi14")
            vr = m1.get("vol_ratio")
            macd1 = m1.get("macd_hist")
            p1: List[str] = [
                f"EMA20={f'{e20:.2f}' if e20 is not None else '-'} / "
                f"EMA50={f'{e50:.2f}' if e50 is not None else '-'}"
            ]
            if adx is not None:
                p1.append(f"ADX={adx:.1f}")
            if rsi is not None:
                p1.append(f"RSI={rsi:.1f}")
            if vr is not None:
                p1.append(f"量比={vr:.2f}x")
            if macd1 is not None:
                p1.append(f"MACD={macd1:.3f}")
            lines.append("- 1h 指标: " + " | ".join(p1))
        if m4:
            e20_4 = m4.get("ema20")
            e50_4 = m4.get("ema50")
            adx4 = m4.get("adx14")
            rsi4 = m4.get("rsi14")
            macd4 = m4.get("macd_hist")
            bw4 = m4.get("bw_pct")
            p4: List[str] = [
                f"EMA20={f'{e20_4:.2f}' if e20_4 is not None else '-'} / "
                f"EMA50={f'{e50_4:.2f}' if e50_4 is not None else '-'}"
            ]
            if adx4 is not None:
                p4.append(f"ADX={adx4:.1f}")
            p4.append(f"RSI={f'{rsi4:.1f}' if rsi4 is not None else '-'}")
            p4.append(f"MACD={f'{macd4:.3f}' if macd4 is not None else '-'}")
            if bw4 is not None:
                p4.append(f"带宽={bw4:.0f}%")
            lines.append("- 4h 指标: " + " | ".join(p4))

        long_conds = snap.get("long_conditions") or []
        short_conds = snap.get("short_conditions") or []
        if long_conds:
            l_met, l_tot = snap.get("long_score") or (
                sum(1 for c in long_conds if c.get("met")),
                len(long_conds),
            )
            lines.append(f"\n📈 目标多头条件 ({l_met}/{l_tot}):")
            for c in long_conds:
                icon = "✅" if c.get("met") else "❌"
                lines.append(f"  {icon} {c['label']}: {c['current']} (目标: {c['target']})")

        if short_conds:
            s_met, s_tot = snap.get("short_score") or (
                sum(1 for c in short_conds if c.get("met")),
                len(short_conds),
            )
            lines.append(f"\n📉 目标空头条件 ({s_met}/{s_tot}):")
            for c in short_conds:
                icon = "✅" if c.get("met") else "❌"
                lines.append(f"  {icon} {c['label']}: {c['current']} (目标: {c['target']})")

        for note in snap.get("notes") or []:
            lines.append(f"- {note}")

        return "\n".join(lines)

    async def _build_signal_view_async(
        self,
        runner: Any,
        *,
        force_refresh: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        scanners = self._resolve_scanners(runner)
        if not scanners:
            reply = "ℹ️ 当前未挂载自动策略扫盘器（请以 --strategy 参数启动 exbot watch 或配置 strategies.yaml）。"
            markup = {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]}
            return reply, markup

        blocks: List[str] = []
        any_enabled = False
        is_multi_scanner = len(scanners) > 1
        for scanner, target_runner in scanners:
            s_info = scanner.status_summary()
            if s_info.get("enabled"):
                any_enabled = True
            snap = s_info.get("signal_snapshot")
            refresh_err: Optional[str] = None
            if (force_refresh or snap is None) and hasattr(scanner, "refresh_signal_snapshot"):
                try:
                    snap = await scanner.refresh_signal_snapshot(target_runner)
                    s_info = scanner.status_summary()
                except Exception as exc:  # noqa: BLE001
                    refresh_err = str(exc)

            acc_id = str(getattr(getattr(scanner, "config", None), "account_id", "") or "")
            strat_id = str(getattr(getattr(scanner, "config", None), "strategy_id", "") or "")
            prefix = f"【{acc_id} / {strat_id}】\n" if is_multi_scanner and (acc_id or strat_id) else ""
            if snap is None:
                block = (
                    f"{prefix}📡 策略信号状态 ({s_info.get('strategy_name')} @ {s_info.get('exec_timeframe')})\n"
                    "- 暂无已缓存的市场信号快照，请点击「实时刷新」拉取最新已收盘 K 线。"
                )
                if refresh_err:
                    block += f"\n- 刷新失败: {refresh_err}"
            else:
                block = prefix + self._format_signal_snapshot(snap, s_info=s_info)
                if refresh_err:
                    block += f"\n⚠️ 本次实时刷新失败，显示上次缓存: {refresh_err}"
            blocks.append(block)

        reply = "\n\n".join(blocks)
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🔄 实时刷新", "callback_data": "action:refresh_signal"},
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                ],
                [
                    {
                        "text": "⏸️ 关闭自动策略" if any_enabled else "🤖 开启自动策略",
                        "callback_data": "action:toggle_scan",
                    },
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ],
            ]
        }
        return reply, markup

    def _build_positions_view(
        self,
        runner: Any,
        *,
        page: int = 0,
        page_size: int = 6,
    ) -> Tuple[str, Dict[str, Any]]:
        records = self._safe_list_non_terminal(runner)
        if not records:
            text = "📦 当前没有在途或活跃意图。"
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "🔄 刷新", "callback_data": "menu:positions"},
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ]
                ]
            }
            return text, markup

        size = max(1, int(page_size))
        total_pages = max(1, (len(records) + size - 1) // size)
        cur_page = max(0, min(int(page), total_pages - 1))
        start = cur_page * size
        end = start + size
        page_records = records[start:end]

        header = (
            f"📦 在途/活跃意图列表 (第 {cur_page + 1}/{total_pages} 页，共 {len(records)} 笔):"
            if total_pages > 1
            else f"📦 在途/活跃意图列表 ({len(records)} 笔):"
        )
        lines = [header]
        rows: List[List[Dict[str, str]]] = []
        for rec in page_records:
            mode_tag = "DRY" if rec.dry_run else "LIVE"
            lines.append(
                f"• [{mode_tag}] {rec.intent_id} | {rec.intent.symbol} {rec.intent.direction} "
                f"| {rec.status} | qty={rec.filled_qty}/{rec.suggested_qty} | SL={rec.intent.stop_loss}"
            )
            rows.append(
                [
                    {
                        "text": f"🔎 {rec.intent_id[:18]} ({rec.status})",
                        "callback_data": self._encode_intent_cb("iv", rec.intent_id),
                    }
                ]
            )
        if total_pages > 1:
            nav_row: List[Dict[str, str]] = []
            if cur_page > 0:
                nav_row.append(
                    {"text": "⬅️ 上一页", "callback_data": f"menu:positions:{cur_page - 1}"}
                )
            if cur_page + 1 < total_pages:
                nav_row.append(
                    {"text": "➡️ 下一页", "callback_data": f"menu:positions:{cur_page + 1}"}
                )
            if nav_row:
                rows.append(nav_row)
        rows.append(
            [
                {"text": "📈 实时仓位", "callback_data": "menu:live_positions"},
                {"text": "🔄 刷新列表", "callback_data": f"menu:positions:{cur_page}"},
                {"text": "📱 主菜单", "callback_data": "menu:home"},
            ]
        )
        return "\n".join(lines), {"inline_keyboard": rows}

    @staticmethod
    def _position_matches_intent(pos: Any, rec: Any) -> bool:
        if str(getattr(pos, "symbol", "")) != str(getattr(rec.intent, "symbol", "")):
            return False
        pos_side = str(getattr(pos, "side", "")).strip().lower()
        intent_dir = str(getattr(rec.intent, "direction", "")).strip().lower()
        if pos_side == "net":
            return True
        return pos_side == intent_dir

    async def _fetch_live_positions_and_prices(
        self,
        runner: Any,
        extra_symbols: Sequence[str] = (),
    ) -> Tuple[List[Any], Dict[str, Decimal], Optional[str]]:
        backend = getattr(runner, "backend", None)
        positions: List[Any] = []
        prices: Dict[str, Decimal] = {}
        fetch_error: Optional[str] = None
        if backend is None:
            return positions, prices, fetch_error

        fetch_pos_fn = getattr(backend, "fetch_positions", None)
        if callable(fetch_pos_fn):
            try:
                raw_positions = await fetch_pos_fn()
                for pos in raw_positions or ():
                    if _safe_decimal(getattr(pos, "contracts", 0)) > Decimal("0"):
                        positions.append(pos)
                        sym = str(getattr(pos, "symbol", "") or "")
                        mp = _safe_decimal(getattr(pos, "mark_price", 0))
                        if sym and mp > Decimal("0"):
                            prices[sym] = mp
            except Exception as exc:  # noqa: BLE001
                fetch_error = _redact_token(str(exc), self.config.bot_token)

        needed_symbols = list(dict.fromkeys(
            [str(getattr(p, "symbol", "")) for p in positions if getattr(p, "symbol", None)]
            + [s for s in extra_symbols if s]
        ))
        fetch_ticker_fn = getattr(backend, "fetch_ticker", None)
        if callable(fetch_ticker_fn):
            for sym in needed_symbols:
                if sym in prices and prices[sym] > Decimal("0"):
                    continue
                try:
                    t = await fetch_ticker_fn(sym)
                    px = _safe_decimal(getattr(t, "last", None) or getattr(t, "bid", None) or getattr(t, "ask", None))
                    if px > Decimal("0"):
                        prices[sym] = px
                except Exception:  # noqa: BLE001
                    continue
        return positions, prices, fetch_error

    @staticmethod
    def _append_target_pnl_lines(lines: List[str], tgt: Mapping[str, Any], *, prefix: str = "") -> None:
        sl_px = tgt.get("sl_price") or Decimal("0")
        sl_pnl = tgt.get("sl_pnl")
        sl_dist = tgt.get("sl_dist_pct")
        if sl_px > Decimal("0"):
            sl_pnl_txt = f"{_format_pnl_value(sl_pnl)} USDT" if sl_pnl is not None else "-"
            sl_dist_txt = f" (距现价 {_fmt_pct(sl_dist)})" if sl_dist is not None else ""
            lines.append(f"{prefix}- 止损目标 SL: {_fmt_price(sl_px)}{sl_dist_txt} → 预计损益: {sl_pnl_txt}")
        tp_items = tgt.get("tp_items") or []
        for item in tp_items:
            tp_px = item.get("price") or Decimal("0")
            tp_ratio = item.get("ratio") or Decimal("0")
            tp_pnl = item.get("pnl")
            tp_dist = item.get("dist_pct")
            ratio_pct = (tp_ratio * Decimal("100")).quantize(Decimal("0"))
            tp_pnl_txt = f"{_format_pnl_value(tp_pnl)} USDT" if tp_pnl is not None else "-"
            tp_dist_txt = f" (距现价 {_fmt_pct(tp_dist)})" if tp_dist is not None else ""
            lines.append(
                f"{prefix}- 止盈 TP{item['index']} ({ratio_pct}%): {_fmt_price(tp_px)}{tp_dist_txt} → 预计: {tp_pnl_txt}"
            )
        total_tp_pnl = tgt.get("total_tp_pnl")
        rr_ratio = tgt.get("rr_ratio")
        if total_tp_pnl is not None:
            rr_txt = f" | 盈亏比: {rr_ratio}R" if rr_ratio is not None else ""
            lines.append(f"{prefix}- 全部TP合计目标: {_format_pnl_value(total_tp_pnl)} USDT{rr_txt}")

    async def _build_multi_live_positions_view_async(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        target_ids = self._list_account_ids(runner)
        if not target_ids:
            return (
                "📈 多账号实时仓位与余额: 当前未注册任何账号。",
                {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]},
            )

        lines = ["📈 多账号实时余额与持仓"]
        rows: List[List[Dict[str, str]]] = []
        total_equity_all = Decimal("0")
        has_equity_all = False

        for aid in target_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            backend = getattr(acct_runner, "backend", None)
            recs = self._account_non_terminal_intents(runner, aid, ctx, acct_runner)
            bal_txt = "未知"
            if backend is not None and callable(getattr(backend, "fetch_balance", None)):
                try:
                    bals = await backend.fetch_balance("USDT")
                    b_usdt = bals.get("USDT") if isinstance(bals, Mapping) else None
                    if b_usdt is not None:
                        tot = _safe_decimal(getattr(b_usdt, "total", 0))
                        free = _safe_decimal(getattr(b_usdt, "free", 0))
                        total_equity_all += tot
                        has_equity_all = True
                        bal_txt = f"{tot.quantize(Decimal('0.01'))} USDT (可用 {free.quantize(Decimal('0.01'))})"
                except Exception as exc:  # noqa: BLE001
                    bal_txt = f"拉取失败: {_redact_token(str(exc), self.config.bot_token)}"

            lines.append(f"\n🔹 {aid} | 余额: {bal_txt}")
            extra_syms = [str(r.intent.symbol) for r in recs]
            positions, prices, fetch_err = await self._fetch_live_positions_and_prices(
                acct_runner,
                extra_symbols=extra_syms,
            )
            if fetch_err:
                lines.append(f"  ⚠️ 持仓拉取失败: {fetch_err}")
            elif not positions:
                lines.append("  • 交易所当前无持仓")
            for pos in positions:
                sym = str(getattr(pos, "symbol", ""))
                side = str(getattr(pos, "side", "net")).upper()
                qty = _safe_decimal(getattr(pos, "contracts", 0))
                entry_px = _safe_decimal(getattr(pos, "entry_price", 0))
                mark_px = _safe_decimal(getattr(pos, "mark_price", 0)) or prices.get(sym, Decimal("0"))
                lev = _safe_decimal(getattr(pos, "leverage", 0))
                raw_upnl = getattr(pos, "unrealized_pnl", None)
                upnl_txt = f"{_format_pnl_value(_safe_decimal(raw_upnl))} USDT" if raw_upnl is not None else "-"
                lev_txt = f" {lev.normalize()}x" if lev > Decimal("0") else ""
                lines.append(
                    f"  • {sym} {side}{lev_txt} | 数量={qty} | 开仓={_fmt_price(entry_px)} | 标记={_fmt_price(mark_px)} | 浮盈={upnl_txt}"
                )
            for rec in recs[:3]:
                if str(rec.status) in ("active", "closing", "entering"):
                    lines.append(
                        f"  ↳ 意图 {rec.intent_id}: {rec.status} | SL={_fmt_price(_safe_decimal(rec.intent.stop_loss))}"
                    )
                    if str(rec.status) in ("active", "closing"):
                        rows.append([{"text": f"🛑 强平 {aid}: {rec.intent_id}", "callback_data": self._intent_cb("px:", rec.intent_id)}])

        if has_equity_all:
            lines.append(f"\n💰 全部账号合计权益: {total_equity_all.quantize(Decimal('0.01'))} USDT")

        rows.append(
            [
                {"text": "🔄 刷新仓位/余额", "callback_data": "menu:live_positions"},
                {"text": "📊 状态概览", "callback_data": "menu:status"},
            ]
        )
        rows.append([{"text": "📱 主菜单", "callback_data": "menu:home"}])
        return "\n".join(lines), {"inline_keyboard": rows}

    async def _build_live_positions_view_async(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        if self._is_multi_account(runner):
            return await self._build_multi_live_positions_view_async(runner)
        records = self._safe_list_non_terminal(runner)
        active_intents = [
            r
            for r in records
            if str(r.status) in ("active", "closing")
            or (str(r.status) == "entering" and _safe_decimal(r.filled_qty) > Decimal("0"))
        ]
        pending_intents = [
            r
            for r in records
            if str(r.status) == "entering" and _safe_decimal(r.filled_qty) <= Decimal("0")
        ]
        extra_symbols = [str(r.intent.symbol) for r in records]
        scanner = getattr(runner, "strategy_scanner", None)
        if scanner is not None and hasattr(scanner, "status_summary"):
            s_sym = scanner.status_summary().get("symbol")
            if s_sym:
                extra_symbols.append(str(s_sym))

        positions, prices, fetch_error = await self._fetch_live_positions_and_prices(
            runner,
            extra_symbols=extra_symbols,
        )

        lines = ["📈 实时持仓与目标损益"]
        if fetch_error:
            lines.append(f"⚠️ 交易所持仓拉取失败: {fetch_error}")

        matched_intent_ids: set[str] = set()
        total_unrealized = Decimal("0")
        has_unrealized = False
        rows: List[List[Dict[str, str]]] = []

        for pos in positions:
            sym = str(getattr(pos, "symbol", ""))
            side = str(getattr(pos, "side", "net")).upper()
            qty = _safe_decimal(getattr(pos, "contracts", 0))
            csize = _safe_decimal(getattr(pos, "contract_size", 1)) or Decimal("1")
            entry_px = _safe_decimal(getattr(pos, "entry_price", 0))
            mark_px = _safe_decimal(getattr(pos, "mark_price", 0)) or prices.get(sym, Decimal("0"))
            notional = _safe_decimal(getattr(pos, "notional", 0))
            if notional <= Decimal("0") and mark_px > Decimal("0"):
                notional = qty * csize * mark_px
            lev = _safe_decimal(getattr(pos, "leverage", 0))
            liq_px = _safe_decimal(getattr(pos, "liquidation_price", 0))
            mmode = getattr(pos, "margin_mode", None)
            mmode_txt = f" {mmode}" if mmode else ""

            matched_rec = None
            for r in active_intents:
                if r.intent_id not in matched_intent_ids and self._position_matches_intent(pos, r):
                    matched_rec = r
                    matched_intent_ids.add(r.intent_id)
                    break

            if entry_px <= Decimal("0") and matched_rec is not None:
                entry_px = _safe_decimal(matched_rec.avg_entry_price or matched_rec.intent.entry_price)
            if lev <= Decimal("0") and matched_rec is not None:
                lev = _safe_decimal(matched_rec.effective_leverage)

            raw_upnl = getattr(pos, "unrealized_pnl", None)
            upnl: Optional[Decimal] = None
            if raw_upnl is not None:
                upnl = _safe_decimal(raw_upnl)
            elif entry_px > Decimal("0") and mark_px > Decimal("0"):
                upnl = _signed_pnl(side.lower(), entry_px, mark_px, qty, csize)

            if upnl is not None:
                total_unrealized += upnl
                has_unrealized = True

            price_ret_pct: Optional[Decimal] = None
            if entry_px > Decimal("0") and mark_px > Decimal("0"):
                sign = Decimal("-1") if side.lower() == "short" else Decimal("1")
                price_ret_pct = ((mark_px - entry_px) / entry_px) * Decimal("100") * sign

            roe_pct: Optional[Decimal] = None
            if upnl is not None and notional > Decimal("0") and lev > Decimal("0"):
                init_margin = notional / lev
                if init_margin > Decimal("0"):
                    roe_pct = (upnl / init_margin) * Decimal("100")

            mode_tag = (
                ("DRY" if matched_rec.dry_run else "LIVE")
                if matched_rec is not None
                else "EXCHANGE"
            )
            lev_txt = f" · {lev.normalize()}x{mmode_txt}" if lev > Decimal("0") else mmode_txt
            lines.append(f"\n• [{mode_tag}] {sym} · {side}{lev_txt}")
            lines.append(
                f"  - 数量: {qty.normalize()} | 名义价值: {_fmt_price(notional) if notional > 0 else '-'}"
            )
            lines.append(
                f"  - 均价: {_fmt_price(entry_px)} → 现价: {_fmt_price(mark_px)} ({_fmt_pct(price_ret_pct)})"
            )
            if upnl is not None:
                roe_txt = f" (ROE {_fmt_pct(roe_pct)})" if roe_pct is not None else ""
                lines.append(f"  - 实时浮动损益: {_format_pnl_value(upnl)} USDT{roe_txt}")
            if liq_px > Decimal("0") and mark_px > Decimal("0"):
                liq_dist = ((liq_px - mark_px) / mark_px) * Decimal("100")
                lines.append(f"  - 强平参考价: {_fmt_price(liq_px)} (距强平 {_fmt_pct(liq_dist)})")

            if matched_rec is not None:
                realized = _safe_decimal(matched_rec.realized_pnl)
                lines.append(
                    f"  - 关联意图: {matched_rec.intent_id} ({matched_rec.status}) | 已实现: {_format_pnl_value(realized)} USDT"
                )
                tgt = _compute_intent_target_pnl(
                    matched_rec,
                    qty=qty,
                    entry_px=entry_px if entry_px > Decimal("0") else None,
                    cur_px=mark_px if mark_px > Decimal("0") else None,
                    contract_size=csize,
                )
                self._append_target_pnl_lines(lines, tgt, prefix="  ")
                if getattr(matched_rec.intent, "trailing_atr_mult", None):
                    lines.append(
                        f"  - 追踪止损: {matched_rec.intent.trailing_atr_mult}x ATR "
                        f"(激活 {matched_rec.intent.trailing_activation_atr_mult or '-'}x)"
                    )
                rows.append(
                    [
                        {
                            "text": f"🔎 详情/平仓 {sym.split('/')[0]} ({matched_rec.intent_id[:12]})",
                            "callback_data": self._encode_intent_cb("iv", matched_rec.intent_id),
                        }
                    ]
                )
            else:
                lines.append("  - 关联意图: ⚠️ 无本地关联意图（孤儿持仓，建议对账）")

        # Fallback: active local intents that didn't match an exchange position (e.g. DryRun without simulated_positions)
        for rec in active_intents:
            if rec.intent_id in matched_intent_ids:
                continue
            sym = str(rec.intent.symbol)
            cur_px = prices.get(sym, Decimal("0"))
            qty = _safe_decimal(rec.filled_qty)
            entry_px = _safe_decimal(rec.avg_entry_price or rec.intent.entry_price)
            tgt = _compute_intent_target_pnl(
                rec,
                qty=qty,
                entry_px=entry_px if entry_px > Decimal("0") else None,
                cur_px=cur_px if cur_px > Decimal("0") else None,
            )
            upnl = tgt.get("unrealized_pnl")
            if upnl is not None:
                total_unrealized += upnl
                has_unrealized = True
            mode_tag = "DRY" if rec.dry_run else "LIVE"
            lines.append(f"\n• [{mode_tag}] {sym} · {str(rec.intent.direction).upper()} · {rec.effective_leverage}x ({rec.status})")
            lines.append(f"  - 意图: {rec.intent_id} | 数量: {qty.normalize()} / {rec.suggested_qty}")
            lines.append(f"  - 均价: {_fmt_price(entry_px)} → 现价: {_fmt_price(cur_px)}")
            if upnl is not None:
                lines.append(f"  - 估算浮动损益: {_format_pnl_value(upnl)} USDT")
            lines.append(f"  - 已实现损益: {_format_pnl_value(rec.realized_pnl)} USDT")
            self._append_target_pnl_lines(lines, tgt, prefix="  ")
            rows.append(
                [
                    {
                        "text": f"🔎 详情/平仓 {sym.split('/')[0]} ({rec.intent_id[:12]})",
                        "callback_data": self._encode_intent_cb("iv", rec.intent_id),
                    }
                ]
            )

        if not positions and not active_intents:
            lines.append("当前无实时持仓。")
            if prices:
                px_parts = [f"{s}: {_fmt_price(p)}" for s, p in prices.items()]
                lines.append("- 最新行情: " + " | ".join(px_parts))

        if pending_intents:
            lines.append(f"\n⏳ 挂单等待入场 ({len(pending_intents)} 笔):")
            for rec in pending_intents[:5]:
                sym = str(rec.intent.symbol)
                cur_px = prices.get(sym, Decimal("0"))
                tgt = _compute_intent_target_pnl(rec, cur_px=cur_px if cur_px > Decimal("0") else None)
                sl_pnl_txt = _format_pnl_value(tgt["sl_pnl"]) if tgt["sl_pnl"] is not None else "-"
                tp_pnl_txt = _format_pnl_value(tgt["total_tp_pnl"]) if tgt["total_tp_pnl"] is not None else "-"
                lines.append(
                    f"  • {rec.intent_id} | {sym} {rec.intent.direction} | "
                    f"入场={_fmt_price(_safe_decimal(rec.intent.entry_price))} 现价={_fmt_price(cur_px)} | "
                    f"预计SL={sl_pnl_txt} / TP={tp_pnl_txt}"
                )

        stats = self._calc_pnl_stats(runner)
        realized_total = stats["total_realized_pnl"]
        summary_line = f"\n📊 损益汇总: 累计已实现 {_format_pnl_value(realized_total)} USDT"
        if has_unrealized:
            summary_line += f" | 当前浮动 {_format_pnl_value(total_unrealized)} USDT"
        lines.append(summary_line)

        rows.append(
            [
                {"text": "🔄 实时刷新", "callback_data": "menu:live_positions"},
                {"text": "📦 在途意图", "callback_data": "menu:positions"},
            ]
        )
        rows.append(
            [
                {"text": "💰 盈亏统计", "callback_data": "menu:pnl"},
                {"text": "📱 主菜单", "callback_data": "menu:home"},
            ]
        )
        return "\n".join(lines), {"inline_keyboard": rows}

    def _build_intent_detail_view(self, runner: Any, intent_id: str) -> Tuple[str, Dict[str, Any]]:
        store = getattr(runner, "store", None)
        rec = store.get_intent(intent_id) if store is not None else None
        if rec is None:
            return (
                f"⚠️ 未找到意图: {intent_id}",
                {"inline_keyboard": [[{"text": "↩️ 返回列表", "callback_data": "menu:positions"}]]},
            )
        tps = ", ".join(f"{tp.price}({tp.ratio})" for tp in rec.intent.take_profits) or "-"
        lines = [
            f"🔎 意图详情: {rec.intent_id}",
            f"- 标的/方向: {rec.intent.symbol} {rec.intent.direction}",
            f"- 模式/状态: {'DRY-RUN' if rec.dry_run else 'LIVE'} · {rec.status}",
            f"- 数量: {rec.filled_qty} / {rec.suggested_qty} (杠杆 {rec.effective_leverage}x)",
            f"- 入场价: {rec.avg_entry_price or rec.intent.entry_price or '-'}",
            f"- 止损/止盈: SL={rec.intent.stop_loss} | TP=[{tps}]",
            f"- 订单ID: entry={rec.entry_order_id or '-'} | sl={rec.stop_order_id or '-'}",
            f"- 已实现盈亏: {_format_pnl_value(rec.realized_pnl)}",
        ]
        rows: List[List[Dict[str, str]]] = []
        status_val = str(rec.status)
        if status_val in ("pending", "validated", "entering", "active", "paused", "closing"):
            has_position = status_val in ("active", "closing") or (
                status_val == "entering" and _safe_decimal(rec.filled_qty) > Decimal("0")
            )
            action_row: List[Dict[str, str]] = []
            # P0-03: ACTIVE/CLOSING 或已有成交持仓隐藏“撤单关闭”按钮，仅展示平仓按钮
            if not has_position:
                action_row.append(
                    {
                        "text": "❎ 撤单关闭",
                        "callback_data": self._encode_intent_cb("ica", rec.intent_id),
                    }
                )
            if has_position:
                action_row.append(
                    {
                        "text": "🏁 限价平仓",
                        "callback_data": self._encode_intent_cb("iea", rec.intent_id),
                    }
                )
            if action_row:
                rows.append(action_row)
        rows.append(
            [
                {"text": "🔄 刷新", "callback_data": self._encode_intent_cb("iv", rec.intent_id)},
                {"text": "↩️ 返回列表", "callback_data": "menu:positions"},
                {"text": "📱 主菜单", "callback_data": "menu:home"},
            ]
        )
        return "\n".join(lines), {"inline_keyboard": rows}

    async def _build_intent_detail_view_async(
        self,
        runner: Any,
        intent_id: str,
    ) -> Tuple[str, Dict[str, Any]]:
        store = getattr(runner, "store", None)
        rec = store.get_intent(intent_id) if store is not None else None
        if rec is None:
            return self._build_intent_detail_view(runner, intent_id)

        positions, prices, _ = await self._fetch_live_positions_and_prices(
            runner,
            extra_symbols=[str(rec.intent.symbol)],
        )
        cur_px = prices.get(str(rec.intent.symbol), Decimal("0"))
        matched_pos = None
        for pos in positions:
            if self._position_matches_intent(pos, rec):
                matched_pos = pos
                break
        csize = _safe_decimal(getattr(matched_pos, "contract_size", 1)) if matched_pos else Decimal("1")
        if matched_pos is not None and _safe_decimal(getattr(matched_pos, "mark_price", 0)) > Decimal("0"):
            cur_px = _safe_decimal(matched_pos.mark_price)

        tgt = _compute_intent_target_pnl(
            rec,
            qty=_safe_decimal(getattr(matched_pos, "contracts", 0)) if matched_pos is not None else None,
            entry_px=_safe_decimal(getattr(matched_pos, "entry_price", 0)) if matched_pos is not None else None,
            cur_px=cur_px if cur_px > Decimal("0") else None,
            contract_size=csize,
        )
        upnl = tgt.get("unrealized_pnl")
        if matched_pos is not None and getattr(matched_pos, "unrealized_pnl", None) is not None:
            upnl = _safe_decimal(matched_pos.unrealized_pnl)

        base_text, markup = self._build_intent_detail_view(runner, intent_id)
        extra_lines: List[str] = []
        if cur_px > Decimal("0"):
            extra_lines.append(f"- 当前标记/最新价: {_fmt_price(cur_px)}")
        if upnl is not None:
            extra_lines.append(f"- 实时浮动损益: {_format_pnl_value(upnl)} USDT")
        if tgt["is_planned"]:
            extra_lines.append("- 目标损益预览 (按计划数量):")
        else:
            extra_lines.append("- 目标损益测算:")
        self._append_target_pnl_lines(extra_lines, tgt, prefix="  ")
        return base_text + "\n" + "\n".join(extra_lines), markup

    def _build_pnl_view(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        stats = self._calc_pnl_stats(runner)
        policy = getattr(runner, "policy", None)
        lines = [
            "💰 盈亏与风控概览",
            f"- 累计已实现盈亏: {_format_pnl_value(stats['total_realized_pnl'])}",
            f"- 意图统计: 总计 {stats['total_intents']} | 在途 {stats['active_intents']} | 已平仓 {stats['closed_intents']} (胜 {stats['win_intents']} / 负 {stats['loss_intents']})",
        ]
        if policy is not None:
            lines.extend(
                [
                    "🛡️ 风控配额:",
                    f"- 单笔最大风险: {getattr(policy, 'max_single_risk_quote', '-')}",
                    f"- 单日最大亏损: {getattr(policy, 'max_daily_loss_quote', '-')}",
                    f"- 最大持仓数/杠杆: {getattr(policy, 'max_open_positions', '-')} / {getattr(policy, 'max_leverage', '-')}x",
                    f"- allow_live={getattr(policy, 'allow_live', False)} | kill_switch={getattr(policy, 'kill_switch', False)}",
                ]
            )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "📈 实时仓位", "callback_data": "menu:live_positions"},
                    {"text": "🔄 刷新", "callback_data": "menu:pnl"},
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ]
            ]
        }
        return "\n".join(lines), markup

    async def _build_pnl_view_async(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        base_text, markup = self._build_pnl_view(runner)
        records = self._safe_list_non_terminal(runner)
        active_intents = [
            r
            for r in records
            if str(r.status) in ("active", "closing")
            or (str(r.status) == "entering" and _safe_decimal(r.filled_qty) > Decimal("0"))
        ]
        positions, prices, _ = await self._fetch_live_positions_and_prices(
            runner,
            extra_symbols=[str(r.intent.symbol) for r in active_intents],
        )
        total_upnl = Decimal("0")
        has_upnl = False
        matched_ids: set[str] = set()
        for pos in positions:
            raw_upnl = getattr(pos, "unrealized_pnl", None)
            if raw_upnl is not None:
                total_upnl += _safe_decimal(raw_upnl)
                has_upnl = True
            else:
                sym = str(getattr(pos, "symbol", ""))
                mp = _safe_decimal(getattr(pos, "mark_price", 0)) or prices.get(sym, Decimal("0"))
                ep = _safe_decimal(getattr(pos, "entry_price", 0))
                qty = _safe_decimal(getattr(pos, "contracts", 0))
                csize = _safe_decimal(getattr(pos, "contract_size", 1)) or Decimal("1")
                if mp > Decimal("0") and ep > Decimal("0") and qty > Decimal("0"):
                    total_upnl += _signed_pnl(str(getattr(pos, "side", "net")), ep, mp, qty, csize)
                    has_upnl = True
            for r in active_intents:
                if r.intent_id not in matched_ids and self._position_matches_intent(pos, r):
                    matched_ids.add(r.intent_id)
                    break
        for r in active_intents:
            if r.intent_id in matched_ids:
                continue
            cur_px = prices.get(str(r.intent.symbol), Decimal("0"))
            ep = _safe_decimal(r.avg_entry_price or r.intent.entry_price)
            qty = _safe_decimal(r.filled_qty)
            if cur_px > Decimal("0") and ep > Decimal("0") and qty > Decimal("0"):
                total_upnl += _signed_pnl(str(r.intent.direction), ep, cur_px, qty)
                has_upnl = True

        if has_upnl:
            lines = base_text.splitlines()
            lines.insert(2, f"- 当前未实现(浮动)盈亏: {_format_pnl_value(total_upnl)} USDT (持仓数 {max(len(positions), len(active_intents))})")
            return "\n".join(lines), markup
        return base_text, markup

    @classmethod
    def _build_data_status_view(cls, runner: Any) -> Tuple[str, Dict[str, Any]]:
        collector = getattr(runner, "data_collector", None)
        cov: Optional[Dict[str, Any]] = None
        if collector is not None and hasattr(collector, "store") and hasattr(collector.store, "get_coverage_summary"):
            try:
                cov = collector.store.get_coverage_summary()
            except Exception as exc:  # noqa: BLE001
                return (
                    f"🚨 读取数据集状态失败: {exc}",
                    {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]},
                )
        else:
            try:
                from strategies.market_collector import DEFAULT_ARCHIVE_DB_PATH, SOXLArchiveStore

                if DEFAULT_ARCHIVE_DB_PATH.exists():
                    with SOXLArchiveStore(DEFAULT_ARCHIVE_DB_PATH) as tmp_store:
                        cov = tmp_store.get_coverage_summary()
            except Exception:
                cov = None

        if cov is None:
            return (
                "ℹ️ 当前未挂载数据归集器，且默认归档库不存在。",
                {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]},
            )

        lines = [f"🗄️ 数据集合状态\n- 库路径: {cov.get('db_path', '-')}"]
        sections = (
            ("klines", "K线"),
            ("funding_rates", "资金费"),
            ("open_interest", "OI"),
            ("long_short_ratios", "多空比"),
            ("taker_buy_sell", "主动买卖"),
            ("market_snapshots", "盘口快照"),
        )
        total_series = 0
        total_gaps = 0
        for key, label in sections:
            rows = cov.get(key) or []
            total_series += len(rows)
            sec_rows = sum(int(r.get("count") or 0) for r in rows)
            sec_gaps = sum(int(r.get("internal_gap_count") or 0) for r in rows)
            total_gaps += sec_gaps
            last_iso = max((str(r.get("last_iso") or "") for r in rows), default="-")
            gap_tag = f" ⚠️gaps={sec_gaps}" if sec_gaps > 0 else " ✅gaps=0"
            if key == "market_snapshots":
                gap_tag = ""
            lines.append(f"- {label}: {len(rows)} 序列 | {sec_rows} 行 | 最新 {last_iso}{gap_tag}")

        lines.append(f"- 汇总: {total_series} 序列 | 总内部缺口 {total_gaps}")
        storage = cov.get("storage") or {}
        if storage:
            db_mb = round(int(storage.get("db_size_bytes") or 0) / (1024 * 1024), 2)
            lines.append(
                f"- 分层存储: 热 {storage.get('hot_rows', 0)} 行 / 冷 {storage.get('cold_rows', 0)} 行 "
                f"({storage.get('cold_chunks', 0)} 块, 压缩率 {storage.get('compression_ratio', 0)}x, "
                f"省 {storage.get('savings_pct', 0)}%, 库 {db_mb}MB)"
            )
        runs = cov.get("recent_runs") or []
        if runs:
            r0 = runs[0]
            lines.append(
                f"- 最近归集: #{r0.get('id')} {r0.get('started_iso')} "
                f"status={r0.get('status')} rows={r0.get('rows_upserted')} gaps_filled={r0.get('gaps_filled')}"
            )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🔄 刷新状态", "callback_data": "menu:data_status"},
                    {"text": "📥 手动收集", "callback_data": "action:collect_now"},
                ],
                [{"text": "📱 主菜单", "callback_data": "menu:home"}],
            ]
        }
        return "\n".join(lines), markup

    @staticmethod
    def _build_help_view() -> Tuple[str, Dict[str, Any]]:
        text = (
            "🤖 exbot 控制指令与菜单说明:\n"
            "/menu - 打开交互式主控菜单\n"
            "/livepos - 查看实时持仓、浮动损益与目标损益\n"
            "/status [account_id] - 查看运行状态与止盈止损点位（多账号按账号分组）\n"
            "/positions [account_id] - 查看与管理在途/持仓意图\n"
            "/intents [account_id] - 查看在途意图列表（同 /positions）\n"
            "/pnl - 查看已实现与浮动盈亏及风控配额\n"
            "/reconcile - 立即执行一次对账巡检\n"
            "/pause [account_id] - 手动暂停监控与新单\n"
            "/resume [account_id] - 手动恢复运行\n"
            "/autoscan [on|off] - 开关或查看自动策略扫盘\n"
            "/signal - 查看当前信号状态与目标触发条件\n"
            "/datastatus - 查看 SOXL/QQQ 数据归档状态\n"
            "/collect - 立即手动执行一次数据归集\n"
            "/cancel <intent_id> - 撤销指定意图挂单\n"
            "/exit <intent_id> - 限价平仓指定活跃意图\n"
            "/panic [account_id|all] - 暂停并全撤/强平在途意图（需二次确认）\n"
            "/help - 显示帮助"
        )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "📱 打开主菜单", "callback_data": "menu:home"},
                    {"text": "📊 查看状态", "callback_data": "menu:status"},
                ]
            ]
        }
        return text, markup

    async def _run_reconcile_view(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        reconcile_fn = getattr(runner, "reconcile_all", None)
        if not callable(reconcile_fn):
            return (
                "⚠️ 当前 runner 不支持 reconcile_all。",
                {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]},
            )
        try:
            reconcile_kw: Dict[str, Any] = {}
            cached_prec = getattr(runner, "_cached_precision_by_symbol", None)
            if isinstance(cached_prec, Mapping) and cached_prec:
                reconcile_kw["precision_by_symbol"] = dict(cached_prec)
            cached_syms = getattr(runner, "_cached_symbols", None)
            if cached_syms:
                reconcile_kw["symbols"] = list(cached_syms)
            if reconcile_kw:
                try:
                    summary = await reconcile_fn(**reconcile_kw)
                except TypeError:
                    summary = await reconcile_fn()
            else:
                summary = await reconcile_fn()
            text = (
                f"🔍 对账巡检完成 ({'⚠️ 发现异常' if summary.has_issues else '✅ 正常'})\n"
                f"- 检查意图: {summary.checked_intents} | 对账更新: {summary.reconciled_intents} | 已平仓: {summary.closed_intents}\n"
                f"- 缺失止损: {len(summary.missing_stop_losses)} | 孤儿持仓: {len(summary.orphan_positions)} | 孤儿挂单: {len(summary.orphan_orders)}\n"
                f"- 错误数: {len(summary.errors)}"
            )
        except Exception as exc:  # noqa: BLE001
            text = f"🚨 对账巡检异常: {_redact_token(str(exc), self.config.bot_token)}"
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🔄 再次对账", "callback_data": "menu:reconcile"},
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                ],
                [{"text": "📱 主菜单", "callback_data": "menu:home"}],
            ]
        }
        return text, markup

    async def _execute_panic(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        @asynccontextmanager
        async def _noop_lock() -> Any:
            yield

        exclusive_fn = getattr(runner, "_exclusive", None)
        lock_cm = exclusive_fn() if callable(exclusive_fn) else _noop_lock()
        canceled = 0
        exited = 0
        errors: List[str] = []
        async with lock_cm:
            if hasattr(runner, "pause"):
                runner.pause(reason="telegram_panic")
            records = self._safe_list_non_terminal(runner)
            for rec in records:
                status_val = str(rec.status)
                try:
                    if status_val in ("active", "closing") or (
                        status_val == "entering" and _safe_decimal(rec.filled_qty) > Decimal("0")
                    ):
                        await runner.force_exit_intent(
                            rec.intent_id,
                            reason="telegram_panic",
                            emergency=True,
                        )
                        exited += 1
                    else:
                        await runner.cancel_intent(rec.intent_id)
                        canceled += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{rec.intent_id}: {exc}")
        lines = [
            "🛑 已执行紧急暂停与清理:",
            "- runner 状态: PAUSED",
            f"- 撤单关闭: {canceled} 笔 | 市价强平: {exited} 笔",
        ]
        if errors:
            lines.append(f"- 异常 ({len(errors)}): " + "; ".join(errors[:3]))
        markup = {
            "inline_keyboard": [
                [
                    {"text": "▶️ 恢复运行", "callback_data": "action:resume"},
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ]
            ]
        }
        return "\n".join(lines), markup

    async def _reply_or_edit(
        self,
        chat_id: str | int,
        message_id: Optional[int],
        text: str,
        reply_markup: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if message_id is not None:
            await self.notifier.edit_message_text(
                chat_id,
                message_id,
                text,
                reply_markup=reply_markup,
            )
        else:
            await self.notifier.send_text(
                text,
                chat_id=str(chat_id),
                reply_markup=reply_markup,
            )

    def _build_cancel_confirm_view(
        self, runner: Any, intent_id: str
    ) -> Tuple[str, Dict[str, Any]]:
        store = getattr(runner, "store", None)
        if store is not None and store.get_intent(intent_id) is None:
            return (
                f"⚠️ 未找到意图: {intent_id}",
                {
                    "inline_keyboard": [
                        [
                            {"text": "📦 在途意图", "callback_data": "menu:positions"},
                            {"text": "📱 主菜单", "callback_data": "menu:home"},
                        ]
                    ]
                },
            )
        reply = f"⚠️ 确认撤销意图 {intent_id} 的所有挂单并关闭吗？"
        markup = {
            "inline_keyboard": [
                [
                    {
                        "text": "❎ 确认撤单",
                        "callback_data": self._encode_intent_cb("icd", intent_id),
                    },
                    {
                        "text": "↩️ 取消",
                        "callback_data": self._encode_intent_cb("iv", intent_id),
                    },
                ]
            ]
        }
        return reply, markup

    def _build_exit_confirm_view(
        self, runner: Any, intent_id: str
    ) -> Tuple[str, Dict[str, Any]]:
        store = getattr(runner, "store", None)
        if store is not None and store.get_intent(intent_id) is None:
            return (
                f"⚠️ 未找到意图: {intent_id}",
                {
                    "inline_keyboard": [
                        [
                            {"text": "📦 在途意图", "callback_data": "menu:positions"},
                            {"text": "📱 主菜单", "callback_data": "menu:home"},
                        ]
                    ]
                },
            )
        reply = f"⚠️ 确认限价平仓意图 {intent_id} 并关闭吗？"
        markup = {
            "inline_keyboard": [
                [
                    {
                        "text": "🏁 确认限价平仓",
                        "callback_data": self._encode_intent_cb("ied", intent_id),
                    },
                    {
                        "text": "↩️ 取消",
                        "callback_data": self._encode_intent_cb("iv", intent_id),
                    },
                ]
            ]
        }
        return reply, markup

    async def handle_command(
        self,
        runner: Any,
        chat_id: str | int,
        text: str,
        *,
        user_id: Optional[str | int] = None,
    ) -> Optional[str]:
        if not self.config.is_authorized(chat_id, user_id=user_id):
            return None
        parts = text.strip().split()
        if not parts:
            return None
        cmd = parts[0].split("@")[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        # P1-05 / P2-07: 敏感指令同时校验 chat_id 与 from.id（当 allowed_user_ids 非空时强制要求）
        if cmd in ("/panic", "/exit", "/cancel", "/pause", "/resume"):
            if not self.config.is_authorized(chat_id, user_id=user_id, require_user=True):
                return None

        is_multi = self._is_multi_account(runner)

        if cmd in ("/start", "/menu"):
            if is_multi:
                reply, markup = await self._build_multi_status_view_async(runner)
            else:
                reply, markup = self.build_main_menu(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/pause":
            if is_multi:
                reply, markup = await self._pause_accounts_async(runner, account_id=arg or None)
                await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
                return reply
            pause_locked_fn = getattr(runner, "pause_locked", None)
            if callable(pause_locked_fn):
                await pause_locked_fn(reason="telegram")
            else:
                runner.pause(reason="telegram")
            reply = "⏸️ 已手动暂停 exbot（停止轮询对账与新单提交）。发送 /resume 恢复。"
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "▶️ 恢复运行", "callback_data": "action:resume"},
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ]
                ]
            }
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/resume":
            if is_multi:
                reply, markup = await self._resume_accounts_async(runner, account_id=arg or None)
                await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
                return reply
            runner.resume(reason="telegram")
            reply = "▶️ 已手动恢复 exbot 运行。"
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "📊 状态概览", "callback_data": "menu:status"},
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ]
                ]
            }
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/status":
            if is_multi:
                reply, markup = await self._build_multi_status_view_async(
                    runner, account_filter=arg or None
                )
            else:
                reply, markup = self._build_status_view(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd in ("/livepos", "/pos"):
            reply, markup = await self._build_live_positions_view_async(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd in ("/positions", "/intents"):
            if is_multi:
                reply, markup = self._build_multi_positions_view(
                    runner, account_filter=arg or None
                )
            else:
                reply, markup = self._build_positions_view(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/pnl":
            reply, markup = await self._build_pnl_view_async(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/reconcile":
            reply, markup = await self._run_reconcile_view(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/cancel":
            if not arg:
                reply, markup = self._build_positions_view(runner)
                reply = "请选择要撤单的意图，或发送 /cancel <intent_id>：\n" + reply
                await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
                return reply
            reply, markup = self._build_cancel_confirm_view(runner, arg)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/exit":
            if not arg:
                reply, markup = self._build_positions_view(runner)
                reply = "请选择要强平的意图，或发送 /exit <intent_id>：\n" + reply
                await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
                return reply
            reply, markup = self._build_exit_confirm_view(runner, arg)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/panic":
            if is_multi:
                reply, markup = self._build_multi_panic_confirm_view(runner, arg or "all")
                await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
                return reply
            records = self._safe_list_non_terminal(runner)
            reply = (
                f"⚠️ 确认执行紧急暂停并清理全部 {len(records)} 笔在途意图吗？\n"
                "此操作将立即暂停 runner、撤销挂单并市价平掉已有持仓。"
            )
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "🛑 确认执行紧急清理", "callback_data": "action:panic_exec"},
                        {"text": "↩️ 取消", "callback_data": "menu:home"},
                    ]
                ]
            }
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/autoscan":
            scanners = self._resolve_scanners(runner)
            if not scanners:
                reply = "ℹ️ 当前未挂载自动策略扫盘器（请以 --strategy 参数启动 exbot watch 或配置 strategies.yaml）。"
                markup = {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]}
                await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
                return reply
            low_arg = arg.lower()
            lines_scan: List[str] = []
            any_enabled = False
            for scanner, _ in scanners:
                if low_arg in ("on", "enable", "start"):
                    scanner.enable()
                elif low_arg in ("off", "disable", "stop"):
                    scanner.disable()
                s_info = scanner.status_summary()
                if s_info.get("enabled"):
                    any_enabled = True
                s_badge = "🟢 ON" if s_info.get("enabled") else "⏸️ OFF"
                acc_id = str(getattr(getattr(scanner, "config", None), "account_id", "") or "")
                prefix = f"[{acc_id}] " if len(scanners) > 1 and acc_id else ""
                lines_scan.append(
                    f"{prefix}🤖 自动策略扫盘: {s_badge}\n"
                    f"- 策略: {s_info.get('strategy_name')} ({s_info.get('exec_timeframe')})\n"
                    f"- 标的: {s_info.get('symbol')}\n"
                    f"- 最近扫盘: {s_info.get('last_status') or '-'} ({s_info.get('last_scan_iso') or '-'})"
                )
            reply = "\n\n".join(lines_scan)
            markup = {
                "inline_keyboard": [
                    [
                        {
                            "text": "⏸️ 关闭自动策略" if any_enabled else "🤖 开启自动策略",
                            "callback_data": "action:toggle_scan",
                        },
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ]
                ]
            }
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/signal":
            reply, markup = await self._build_signal_view_async(runner, force_refresh=False)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/datastatus":
            reply, markup = self._build_data_status_view(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/collect":
            trigger_fn = getattr(runner, "trigger_data_collection", None)
            if callable(trigger_fn):
                _started, reply = trigger_fn()
            else:
                reply = "ℹ️ 当前 runner 不支持手动数据归集。"
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "🗄️ 数据集状态", "callback_data": "menu:data_status"},
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ]
                ]
            }
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/help":
            reply, markup = self._build_help_view()
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        return None

    async def handle_callback(
        self,
        runner: Any,
        chat_id: str | int,
        message_id: Optional[int],
        data: str,
        *,
        callback_query_id: Optional[str] = None,
        user_id: Optional[str | int] = None,
    ) -> Optional[str]:
        is_sensitive_cb = data in (
            "action:panic_exec",
            "action:pause",
            "action:resume",
            "menu:panic_confirm",
        ) or data.startswith((
            "action:panic_exec:",
            "action:pause:",
            "action:resume:",
            "menu:panic_confirm:",
            "px:",
            "ica:",
            "icd:",
            "iea:",
            "ied:",
        ))
        if not self.config.is_authorized(chat_id, user_id=user_id):
            if callback_query_id:
                await self.notifier.answer_callback_query(
                    callback_query_id,
                    text="未授权会话",
                    show_alert=True,
                )
            return None
        if is_sensitive_cb and not self.config.is_authorized(
            chat_id,
            user_id=user_id,
            require_user=True,
        ):
            if callback_query_id:
                await self.notifier.answer_callback_query(
                    callback_query_id,
                    text="未授权用户",
                    show_alert=True,
                )
            return None

        cb_notice: Optional[str] = None
        reply: Optional[str] = None
        markup: Optional[Dict[str, Any]] = None

        is_multi = self._is_multi_account(runner)

        if data == "menu:home":
            reply, markup = self.build_main_menu(runner)
            cb_notice = "主菜单"
        elif data == "menu:status":
            if is_multi:
                reply, markup = await self._build_multi_status_view_async(runner)
            else:
                reply, markup = self._build_status_view(runner)
            cb_notice = "状态已刷新"
        elif data.startswith("menu:status:") and is_multi:
            acct_filter = data.split(":", 2)[2].strip() or None
            reply, markup = await self._build_multi_status_view_async(runner, account_filter=acct_filter)
            cb_notice = "状态已刷新"
        elif data == "menu:live_positions":
            reply, markup = await self._build_live_positions_view_async(runner)
            cb_notice = "实时仓位已刷新"
        elif data == "menu:positions":
            if is_multi:
                reply, markup = self._build_multi_positions_view(runner)
            else:
                reply, markup = self._build_positions_view(runner, page=0)
            cb_notice = "列表已刷新"
        elif data.startswith("menu:positions:"):
            try:
                page = int(data.split(":", 2)[2])
            except (ValueError, IndexError):
                page = 0
            reply, markup = self._build_positions_view(runner, page=page)
            cb_notice = f"第 {page + 1} 页"
        elif data == "menu:pnl":
            reply, markup = await self._build_pnl_view_async(runner)
            cb_notice = "盈亏统计已刷新"
        elif data == "menu:reconcile":
            reply, markup = await self._run_reconcile_view(runner)
            cb_notice = "对账完成"
        elif data == "menu:data_status":
            reply, markup = self._build_data_status_view(runner)
            cb_notice = "数据集状态已刷新"
        elif data == "menu:signal":
            reply, markup = await self._build_signal_view_async(runner, force_refresh=False)
            cb_notice = "信号状态"
        elif data == "action:refresh_signal":
            reply, markup = await self._build_signal_view_async(runner, force_refresh=True)
            cb_notice = "信号已实时刷新"
        elif data == "action:collect_now":
            trigger_fn = getattr(runner, "trigger_data_collection", None)
            if callable(trigger_fn):
                started, reply = trigger_fn()
                cb_notice = "已启动手动收集" if started else "正在收集中"
            else:
                reply = "ℹ️ 当前 runner 不支持手动数据归集。"
                cb_notice = "不支持"
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "🗄️ 数据集状态", "callback_data": "menu:data_status"},
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ]
                ]
            }
        elif data == "menu:help":
            reply, markup = self._build_help_view()
            cb_notice = "帮助"
        elif data == "menu:panic_confirm":
            if is_multi:
                reply, markup = self._build_multi_panic_confirm_view(runner, "all")
            else:
                records = self._safe_list_non_terminal(runner)
                reply = (
                    f"⚠️ 确认执行紧急暂停并清理全部 {len(records)} 笔在途意图吗？\n"
                    "此操作将立即暂停 runner、撤销挂单并市价平掉已有持仓。"
                )
                markup = {
                    "inline_keyboard": [
                        [
                            {"text": "🛑 确认执行紧急清理", "callback_data": "action:panic_exec"},
                            {"text": "↩️ 取消返回", "callback_data": "menu:home"},
                        ]
                    ]
                }
            cb_notice = "请确认"
        elif data.startswith("menu:panic_confirm:") and is_multi:
            target = data.split(":", 2)[2].strip() or "all"
            reply, markup = self._build_multi_panic_confirm_view(runner, target)
            cb_notice = "请确认"
        elif data == "action:pause":
            if is_multi:
                reply, markup = await self._pause_accounts_async(runner, account_id=None)
            else:
                pause_locked_fn = getattr(runner, "pause_locked", None)
                if callable(pause_locked_fn):
                    await pause_locked_fn(reason="telegram")
                else:
                    runner.pause(reason="telegram")
                reply, markup = self.build_main_menu(runner)
            cb_notice = "⏸️ 已暂停运行"
        elif data.startswith("action:pause:") and is_multi:
            target = data.split(":", 2)[2].strip() or None
            reply, markup = await self._pause_accounts_async(runner, account_id=target)
            cb_notice = "⏸️ 已暂停运行"
        elif data == "action:resume":
            if is_multi:
                reply, markup = await self._resume_accounts_async(runner, account_id=None)
            else:
                runner.resume(reason="telegram")
                reply, markup = self.build_main_menu(runner)
            cb_notice = "▶️ 已恢复运行"
        elif data.startswith("action:resume:") and is_multi:
            target = data.split(":", 2)[2].strip() or None
            reply, markup = await self._resume_accounts_async(runner, account_id=target)
            cb_notice = "▶️ 已恢复运行"
        elif data == "action:toggle_scan":
            scanners = self._resolve_scanners(runner)
            if scanners:
                any_on = any(getattr(sc, "enabled", False) for sc, _ in scanners)
                if any_on:
                    for sc, _ in scanners:
                        sc.disable()
                    cb_notice = "⏸️ 已关闭自动策略扫盘"
                else:
                    for sc, _ in scanners:
                        sc.enable()
                    cb_notice = "🤖 已开启自动策略扫盘"
            else:
                cb_notice = "未挂载自动策略"
            reply, markup = self.build_main_menu(runner)
        elif data == "action:panic_exec":
            if is_multi:
                reply, markup = await self._execute_multi_panic_async(runner, "all")
            else:
                reply, markup = await self._execute_panic(runner)
            cb_notice = "🛑 已执行紧急清理"
        elif data.startswith("action:panic_exec:") and is_multi:
            target = data.split(":", 2)[2].strip() or "all"
            reply, markup = await self._execute_multi_panic_async(runner, target)
            cb_notice = "🛑 已执行紧急清理"
        elif data.startswith("px:") and is_multi:
            target = self._resolve_intent_cb(data[3:], runner)
            reply, markup = await self._execute_multi_panic_async(runner, target)
            cb_notice = "🛑 已执行紧急清理"
        elif data.startswith("iv:"):
            intent_id = self._resolve_intent_cb(data[3:], runner)
            reply, markup = await self._build_intent_detail_view_async(runner, intent_id)
            cb_notice = "意图详情"
        elif data.startswith("ica:"):
            intent_id = self._resolve_intent_cb(data[4:], runner)
            reply, markup = self._build_cancel_confirm_view(runner, intent_id)
            cb_notice = "请确认撤单"
        elif data.startswith("icd:"):
            intent_id = self._resolve_intent_cb(data[4:], runner)
            try:
                rec = await runner.cancel_intent(intent_id)
                reply = f"❎ 已撤单关闭意图: {rec.intent_id} (status={rec.status})"
                cb_notice = "撤单成功"
            except Exception as exc:  # noqa: BLE001
                reply = f"🚨 撤单失败 ({intent_id}): {_redact_token(str(exc), self.config.bot_token)}"
                cb_notice = "撤单失败"
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "📦 返回列表", "callback_data": "menu:positions"},
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ]
                ]
            }
        elif data.startswith("iea:"):
            intent_id = self._resolve_intent_cb(data[4:], runner)
            reply, markup = self._build_exit_confirm_view(runner, intent_id)
            cb_notice = "请确认强平"
        elif data.startswith("ied:"):
            intent_id = self._resolve_intent_cb(data[4:], runner)
            try:
                rec = await runner.force_exit_intent(
                    intent_id,
                    reason="telegram_manual_exit",
                    emergency=False,
                )
                reply = (
                    f"🏁 已限价平仓意图: {rec.intent_id} "
                    f"(status={rec.status}, pnl={_format_pnl_value(rec.realized_pnl)})"
                )
                cb_notice = "强平完成"
            except Exception as exc:  # noqa: BLE001
                reply = f"🚨 强平失败 ({intent_id}): {_redact_token(str(exc), self.config.bot_token)}"
                cb_notice = "强平失败"
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "📦 返回列表", "callback_data": "menu:positions"},
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ]
                ]
            }
        else:
            cb_notice = "未知操作"

        if callback_query_id:
            await self.notifier.answer_callback_query(callback_query_id, text=cb_notice)
        if reply is not None:
            await self._reply_or_edit(chat_id, message_id, reply, reply_markup=markup)
        return reply

    async def poll_once(self, runner: Any) -> int:
        """拉取一批 Telegram updates 并处理授权指令与内联按钮回调，返回已处理更新数。"""
        processed = 0
        try:
            updates = await self._fetch_updates()
            self.last_error = None
        except Exception as exc:  # noqa: BLE001
            self.last_error = _redact_token(str(exc), self.config.bot_token)
            logger.warning("Telegram getUpdates 失败: %s", self.last_error)
            return 0

        for upd in updates:
            if not isinstance(upd, Mapping):
                continue
            upd_id = upd.get("update_id")
            if isinstance(upd_id, int):
                self._offset = max(self._offset or 0, upd_id + 1)

            cb = upd.get("callback_query")
            if isinstance(cb, Mapping):
                cb_id = str(cb.get("id") or "")
                cb_data = cb.get("data")
                cb_msg = cb.get("message")
                cb_chat_id = None
                cb_msg_id: Optional[int] = None
                if isinstance(cb_msg, Mapping):
                    chat = cb_msg.get("chat")
                    if isinstance(chat, Mapping) and "id" in chat:
                        cb_chat_id = chat["id"]
                    if isinstance(cb_msg.get("message_id"), int):
                        cb_msg_id = cb_msg["message_id"]
                cb_from = cb.get("from")
                cb_user_id = cb_from.get("id") if isinstance(cb_from, Mapping) else None
                if cb_chat_id is None and cb_user_id is not None:
                    cb_chat_id = cb_user_id
                if cb_chat_id is not None and isinstance(cb_data, str):
                    await self.handle_callback(
                        runner,
                        cb_chat_id,
                        cb_msg_id,
                        cb_data,
                        callback_query_id=cb_id or None,
                        user_id=cb_user_id,
                    )
                    processed += 1
                continue

            msg = upd.get("message") or upd.get("edited_message")
            if not isinstance(msg, Mapping):
                continue
            chat = msg.get("chat")
            if not isinstance(chat, Mapping) or "id" not in chat:
                continue
            msg_from = msg.get("from")
            msg_user_id = msg_from.get("id") if isinstance(msg_from, Mapping) else None
            text = msg.get("text")
            if not isinstance(text, str) or not text.strip().startswith("/"):
                continue
            res = await self.handle_command(runner, chat["id"], text, user_id=msg_user_id)
            if res is not None:
                processed += 1
        return processed

    async def drain_stale_updates(self) -> Optional[int]:
        """启动轮询前跳过历史未确认的旧消息/回调，避免重启后重放测试指令。"""
        if self._offset is not None or self._poll_fn is not None:
            return self._offset
        try:
            updates = await asyncio.to_thread(self._sync_get_updates, -1, 0)
        except Exception as exc:  # noqa: BLE001
            self.last_error = _redact_token(str(exc), self.config.bot_token)
            logger.warning("Telegram 启动清理历史 updates 失败: %s", self.last_error)
            return self._offset
        max_id: Optional[int] = None
        for upd in updates:
            if isinstance(upd, Mapping) and isinstance(upd.get("update_id"), int):
                uid = upd["update_id"]
                max_id = uid if max_id is None else max(max_id, uid)
        if max_id is not None:
            self._offset = max_id + 1
            # 确认 offset 以使 Telegram 服务端清理历史队列
            try:
                await asyncio.to_thread(self._sync_get_updates, self._offset, 0)
            except Exception:  # noqa: BLE001
                pass
        return self._offset

    async def run_polling(
        self,
        runner: Any = None,
        stop_event: Optional[asyncio.Event] = None,
    ) -> None:
        """持续轮询 Telegram 指令与回调直到 ``stop_event`` 被置位。"""
        eff_runner = runner if runner is not None else self.supervisor
        eff_stop = stop_event if stop_event is not None else asyncio.Event()
        if self.config.auto_sync_menu and self._poll_fn is None:
            await self.sync_menu()
        if self._poll_fn is None:
            await self.drain_stale_updates()
        try:
            while not eff_stop.is_set():
                await self.poll_once(eff_runner)
                if eff_stop.is_set():
                    break
                try:
                    await asyncio.wait_for(eff_stop.wait(), timeout=0.5)
                    break
                except asyncio.TimeoutError:
                    continue
        finally:
            self.close()
