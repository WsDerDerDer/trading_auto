# -*- coding: utf-8 -*-
"""exbot Telegram Bot 通知与交互式菜单/指令控制。

环境变量（从 ``.env`` 或进程环境读取，绝不打印或写入日志）：
* ``TELEGRAM_BOT_TOKEN`` —— BotFather 颁发的 Bot Token；
* ``TELEGRAM_CHAT_ID`` —— 默认推送与授权会话 ID；
* ``TELEGRAM_ALLOWED_CHAT_IDS`` —— 可选，逗号分隔的额外授权会话 ID。
"""

from __future__ import annotations

import asyncio
import inspect
import hashlib
import json
import logging
import os
import secrets
import time
import urllib.parse
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

import requests

_ORIG_REQUESTS_GET = requests.get
_ORIG_REQUESTS_POST = requests.post
from dotenv import dotenv_values

__all__ = [
    "DEFAULT_BOT_COMMANDS",
    "TelegramConfig",
    "ExecutionNotifier",
    "TelegramNotifier",
    "PaperTaggedNotifier",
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
    {"command": "paper", "description": "查看模拟盘状态与持仓"},
    {"command": "strategies", "description": "查看与独立开关多策略扫盘"},
    {"command": "positions", "description": "查看并管理在途/持仓意图"},
    {"command": "pnl", "description": "查看已实现与浮动盈亏及风控配额"},
    {"command": "reconcile", "description": "立即执行一次对账巡检"},
    {"command": "pause", "description": "手动暂停监控与新单提交"},
    {"command": "resume", "description": "手动恢复运行与轮询对账"},
    {"command": "autoscan", "description": "开关或查看自动策略扫盘"},
    {"command": "signal", "description": "查看当前信号状态与目标触发条件"},
    {"command": "datastatus", "description": "查看 SOXL/QQQ 数据归档状态"},
    {"command": "collect", "description": "立即手动执行一次数据归集"},
    {"command": "regime", "description": "查看 HMM 状态路由、动态杠杆与虚拟子账本"},
    {"command": "drain", "description": "平滑停止新开仓并让持仓进入 DRAINING (Gate G5)"},
    {"command": "auto_route", "description": "恢复 HMM 自动状态路由"},
    {"command": "help", "description": "显示控制指令说明"},
)

_TELEGRAM_MAX_MESSAGE_LEN = 4096

DEFAULT_NOTIFY_DEDUP_WINDOWS_SEC: Dict[str, float] = {
    "reconcile_issues": 600.0,
    "error": 300.0,
    "signal_rejected": 300.0,
    "signal_expired": 120.0,
    "data_collection": 300.0,
    "runner_paused": 30.0,
    "runner_resumed": 30.0,
    "signal_approved": 60.0,
    "entry_placed": 60.0,
    "entry_filled": 60.0,
    "stop_loss_updated": 60.0,
    "intent_closed": 60.0,
    "intent_canceled": 60.0,
    "paper_digest": 0.0,
}


def _truncate_telegram_text(text: str, max_len: int = 4000) -> str:
    """确保发送/编辑的消息长度不超过 Telegram 4096 字符硬限制。"""
    if len(text) <= max_len:
        return text
    suffix = "\n...(内容过长已截断，请按账号/策略筛选查看)"
    cutoff = max(100, max_len - len(suffix))
    cut = text[:cutoff]
    nl = cut.rfind("\n")
    if nl > cutoff // 2:
        cut = cut[:nl]
    return cut + suffix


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


def _read_env_map(
    env_path: Optional[Union[str, Path]] = None,
    *,
    strict: bool = False,
) -> Dict[str, str]:
    path = Path(env_path) if env_path is not None else Path(".env")
    if env_path is not None and not path.is_file():
        logger.warning("指定的 Telegram 环境文件不存在: %s", path)
        return {}
    merged: Dict[str, str] = {}
    if path.is_file():
        raw = dotenv_values(path)
        for k, v in raw.items():
            if v is not None:
                merged[str(k)] = str(v)
    if strict:
        return merged
    for k in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "TELEGRAM_ALLOWED_CHAT_IDS",
        "TELEGRAM_ALLOWED_USER_IDS",
    ):
        val = os.environ.get(k)
        if val is not None and val != "":
            if env_path is None or k not in merged or not merged[k].strip():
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
    allowed_updates: Tuple[str, ...] = ("message", "callback_query")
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

    def is_user_authorized(
        self,
        user_id: Optional[str | int],
        *,
        read_only: bool = False,
    ) -> bool:
        """P0-10: allowed_user_ids 为空时对非只读操作强制 Fail-Closed 返回 False。"""
        if not self.allowed_user_ids:
            return bool(read_only)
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
        if require_user:
            return self.is_user_authorized(user_id, read_only=False)
        if self.allowed_user_ids and user_id is not None:
            return self.is_user_authorized(user_id, read_only=True)
        return True


def load_telegram_config(
    env_path: Optional[Union[str, Path]] = None,
    *,
    strict: bool = False,
) -> Optional[TelegramConfig]:
    """从环境或 ``.env`` 加载 Telegram 配置；未配置时返回 ``None``。"""
    env = _read_env_map(env_path, strict=strict)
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


_EVENT_TITLE_CN: Dict[str, str] = {
    "signal_approved": "策略信号触发",
    "signal_rejected": "信号未通过风控",
    "signal_expired": "入场挂单超时",
    "entry_placed": "已挂入场单",
    "entry_filled": "入场成交",
    "stop_loss_updated": "止损已更新",
    "intent_closed": "平仓结案",
    "intent_canceled": "挂单已撤销",
    "error": "运行异常告警",
    "reconcile_issues": "对账发现异常",
    "runner_paused": "系统已暂停",
    "runner_resumed": "系统已恢复",
    "data_collection": "数据归集通知",
    "regime_switched": "行情状态切换",
    "regime_refreshed": "日度行情刷新",
    "soft_halt": "触发回撤软熔断",
    "v32_signal": "动态路由信号",
    "v32_signal_blocked": "路由信号拦截",
    "paper_digest": "模拟盘定时播报",
}

_FIELD_LABEL_CN: Dict[str, str] = {
    "mode": "运行模式",
    "intent_id": "意图编号",
    "execution_mode": "下单方式",
    "status": "当前状态",
    "reference_price": "参考价",
    "entry_price": "入场价",
    "avg_entry_price": "成交均价",
    "mark_price": "标记价",
    "hard_sl": "硬止损价",
    "suggested_qty": "计划数量",
    "filled_qty": "成交数量",
    "closed_qty": "已平数量",
    "remaining_qty": "剩余持仓",
    "qty": "数量",
    "effective_leverage": "实际杠杆",
    "leverage_multiplier": "杠杆倍数",
    "stop_loss": "止损价",
    "new_stop_loss": "新止损价",
    "take_profits": "止盈目标",
    "realized_pnl": "已实现盈亏",
    "prev_regime": "切换前行情",
    "new_regime": "切换后行情",
    "regime": "当前行情",
    "active_strategies": "生效策略",
    "alpha_probs": "状态概率",
    "dd_tier": "风控挡位",
    "leverage_tier": "杠杆风控挡位",
    "drawdown_pct": "当前回撤",
    "min_diag_A": "模型稳定度",
    "utc_date": "统计日期",
    "P_BEAR_CRASH": "熊市急跌概率",
    "draining_strategies": "平滑退出策略",
    "history_bars": "已加载日线",
    "min_history_bars": "最少需要日线",
    "reason": "原因说明",
    "error": "错误详情",
}

_REGIME_CN: Dict[str, str] = {
    "NORMAL": "常规行情 (NORMAL)",
    "RANGE_CHOP": "区间震荡 (RANGE_CHOP)",
    "TREND_BULL": "趋势牛市 (TREND_BULL)",
    "BEAR_CRASH": "熊市急跌 (BEAR_CRASH)",
}

_DD_TIER_CN: Dict[str, str] = {
    "NORMAL": "正常 (NORMAL)",
    "CAUTION": "谨慎降杠杆 (CAUTION)",
    "DEFENSIVE": "防御减半 (DEFENSIVE)",
    "SOFT_HALT": "深度回撤底仓保护 (SOFT_HALT)",
}

_OVERRIDE_CN: Dict[str, str] = {
    "AUTO": "自动切换 (AUTO)",
    "FORCE_DRAINING": "平滑只减不增 (FORCE_DRAINING)",
    "FORCE_OFF": "强制关闭 (FORCE_OFF)",
}

_LIFECYCLE_CN: Dict[str, str] = {
    "ACTIVE": "运行中",
    "DRAINING": "平滑退出中",
    "OFF": "待命",
}

_INTENT_STATUS_CN: Dict[str, str] = {
    "entering": "挂单中",
    "active": "持仓中",
    "closing": "平仓中",
    "closed": "已平仓",
    "rejected": "已拒绝",
    "expired": "已过期",
}

_SCAN_STATUS_CN: Dict[str, str] = {
    "no_signal": "暂无信号",
    "signal_submitted": "已触发下单",
    "waiting_bar": "等待收线",
    "regime_blocked": "路由未激活",
    "zero_allocated_equity": "路由未激活",
    "soft_halt": "软熔断待机",
    "disabled": "已关闭",
    "cooldown": "冷却中",
    "error": "扫描异常",
    "ok": "正常",
    # —— 执行/离场类 ——
    "position_exited": "信号离场完成",
    "exit_pending": "平仓执行中",
    "sl_updated": "止损已上调",
    "reverse_waiting_flat": "反向信号待清仓",
    "already_in_position": "已持仓中",
    "already_submitted": "意向已在途",
    "already_evaluated": "该bar已评估",
    # —— 风控拦截类 ——
    "max_positions": "持仓数已满",
    "leverage_capped_reject": "杠杆受限拒单",
    "daily_loss_limit": "日亏熔断锁定",
    "kill_switch": "全局熔断",
    "oneway_opposite_conflict": "单向模式冲突",
    "throttled": "扫描节流",
    # —— 数据/信号质量类 ——
    "insufficient_bars": "K线数据不足",
    "data_degraded_skip": "数据降级跳过",
    "invalid_geometry": "信号几何无效",
    "balance_error": "余额查询异常",
}

_STRATEGY_FRIENDLY_CN: Dict[str, str] = {
    "RBOT": "RBOT 趋势突破",
    "DMRR": "DMRR 双模震荡",
    "BBSS": "BBSS 熊市反弹空",
    "BMOM_B2": "BMOM_B2 牛市ORB",
    "BBSS_C1": "BBSS_C1 熊市反弹空C1",
}

# 各策略信号视图的解读指南（纯展示文案，不影响任何交易逻辑）
_SIGNAL_GUIDE_CN: Dict[str, List[str]] = {
    "BMOM_B2_Session_ORB_1h": [
        "纯多美盘 ORB 特种兵：突破美东 09:30-10:30 开盘区间高点后做多并持有。",
        "入场窗口 10:00-15:00 ET，每交易日最多 1 笔；ORB 宽度须在 0.25~2.40×ATR1h。",
        "触发条件：4h EMA20>EMA50 多头闸 + 4h RSI 44~82 + 1h 收盘≥EMA20 + 放量确认；",
        "止损锚定 OR 低点（1.35~2.15×ATR1h），12 根 1h 内未到 TP1 则时间止盈离场。",
    ],
    "BBSS_C1_4hEMA50_Gate": [
        "纯空熊市反弹特种兵（BBSS P1/P2 入场）+ v4.3 熊转牛结构门控。",
        "P1：24bar 假跌破弱阳陷阱；P2：美盘 4h 供给带超买拒收（10-18 ET）。",
        "C1 门控：连续 4h 收盘站上 EMA50 且 EMA20 上翘时，禁止新空单（持仓照常管理）。",
        "4h 密度自动缩放：币安 24x7 约 6 根/日 → EMA150/EMA60，等价 TwelveData EMA50/EMA20。",
    ],
    "Regime_Breakout_OI_Trend": [
        "趋势突破：30m 通道突破 + 30m EMA 顺势 + 1h/4h 共振 + 放量，双向交易。",
    ],
    "Dual_Mode_Regime_Router": [
        "双模路由：内部趋势/震荡模式自切换，30m 执行，双向交易。",
    ],
    "Bear_BounceShort_30m": [
        "纯空熊市反弹：P1 假跌破弱阳陷阱 / P2 美盘 4h 供给带超买拒收。",
    ],
}

# 底层订单号等技术字段在常规推送中折叠隐藏，减少手机屏干扰
_HIDDEN_NOTIFY_KEYS = frozenset({"stop_order_id", "tp_order_ids", "close_order_id", "daily_seed_path"})


def _cn_regime(val: Any) -> str:
    key = str(val or "").strip().upper()
    return _REGIME_CN.get(key, str(val) if val else "-")


def _cn_dd_tier(val: Any) -> str:
    key = str(val or "").strip().upper()
    return _DD_TIER_CN.get(key, str(val) if val else "-")


def _cn_override(val: Any) -> str:
    key = str(val or "").strip().upper()
    return _OVERRIDE_CN.get(key, str(val) if val else "-")


def _cn_lifecycle(val: Any) -> str:
    key = str(val or "").strip().upper()
    return _LIFECYCLE_CN.get(key, str(val) if val else "-")


def _cn_intent_status(val: Any) -> str:
    key = str(val or "").strip().lower()
    return _INTENT_STATUS_CN.get(key, str(val) if val else "-")


def _cn_scan_status(val: Any) -> str:
    raw = str(val or "").strip()
    if not raw:
        return "待机"
    return _SCAN_STATUS_CN.get(raw.lower(), raw)


def _cn_regime_short(val: Any) -> str:
    """取 _REGIME_CN 中文段（如 '熊市急跌'），未映射时回退原始英文 token。"""
    key = str(val or "").strip().upper()
    cn = _REGIME_CN.get(key)
    if cn and " (" in cn:
        return cn.split(" (", 1)[0]
    return key or "-"


def _scanner_regime_ctx(scanner: Any, s_info: Mapping[str, Any]) -> str:
    """v3.2/v4.x 路由上下文片段：'｜熊市急跌·权重0%'。无路由组件时返回空串。"""
    rb = getattr(scanner, "regime_bridge", None)
    if rb is None or not hasattr(rb, "status_summary"):
        return ""
    try:
        rs = rb.status_summary() or {}
        reg = str(rs.get("regime") or "").strip()
        if not reg:
            return ""
        cfg = getattr(scanner, "config", None)
        sid = str(getattr(cfg, "strategy_id", "") or s_info.get("strategy_name") or "")
        try:
            w = float(rb.weight_for_strategy(sid))
        except Exception:  # noqa: BLE001
            w = 0.0
        return f"｜{_cn_regime_short(reg)}·权重{w * 100:.0f}%"
    except Exception:  # noqa: BLE001
        return ""


def _cn_direction(val: Any) -> str:
    d_str = str(val or "").upper()
    if "LONG" in d_str or "BUY" in d_str:
        return "做多 📈"
    if "SHORT" in d_str or "SELL" in d_str:
        return "做空 📉"
    if "FLAT" in d_str:
        return "空仓"
    return d_str or "-"


def _cn_alpha_probs(raw: Any) -> str:
    if not isinstance(raw, Mapping) or not raw:
        return "-"
    parts: List[str] = []
    for k, v in sorted(raw.items()):
        label = "常规" if str(k).upper() == "NORMAL" else ("熊市急跌" if str(k).upper() == "BEAR_CRASH" else str(k))
        try:
            parts.append(f"{label} {float(v) * 100:.0f}%")
        except Exception:  # noqa: BLE001
            parts.append(f"{label} {v}")
    return " / ".join(parts)


def _cn_strategy_list(raw: Any) -> str:
    if isinstance(raw, str):
        parts = [seg.strip() for seg in raw.split(",") if seg.strip()]
        items = [_STRATEGY_FRIENDLY_CN.get(x.upper(), x) for x in parts]
        return " + ".join(items) if items else "无"
    if isinstance(raw, (list, tuple, set)):
        items = [_STRATEGY_FRIENDLY_CN.get(str(x).upper(), str(x)) for x in raw if x]
        return " + ".join(items) if items else "无"
    return str(raw) if raw else "无"


def format_notification_message(event_type: str, title: str, details: Mapping[str, Any]) -> str:
    """将执行事件格式化为面向中文交易者的清晰 Telegram 卡片消息。"""
    if str(event_type or "").startswith("self_audit_"):
        clean_audit = str(title or "").strip()
        if clean_audit:
            return clean_audit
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
        "regime_switched": "🧭",
        "regime_refreshed": "🔄",
        "soft_halt": "🛑",
        "v32_signal": "⚡",
        "v32_signal_blocked": "🛡️",
        "paper_digest": "🧪",
    }
    icon = icon_map.get(event_type, "ℹ️")
    ev_cn = _EVENT_TITLE_CN.get(event_type, event_type)
    clean_title = str(title or "").strip()
    if clean_title and clean_title != ev_cn:
        header = f"{icon} {ev_cn}｜{clean_title}"
    else:
        header = f"{icon} {ev_cn}"
    lines = [header]

    summary_parts: List[str] = []
    header_keys: set[str] = set()
    if details.get("account_id"):
        summary_parts.append(f"[{details['account_id']}]")
        header_keys.add("account_id")
    if details.get("strategy_id"):
        sid_raw = str(details["strategy_id"])
        summary_parts.append(_STRATEGY_FRIENDLY_CN.get(sid_raw.upper(), sid_raw))
        header_keys.add("strategy_id")
    if details.get("symbol"):
        summary_parts.append(str(details["symbol"]).replace("/USDT:USDT", ""))
        header_keys.add("symbol")
    if details.get("direction"):
        summary_parts.append(_cn_direction(details["direction"]))
        header_keys.add("direction")
    if "dry_run" in details and details["dry_run"] is not None:
        summary_parts.append("🧪 模拟" if details["dry_run"] else "🔴 实盘")
        header_keys.add("dry_run")
    if summary_parts:
        lines.append("📌 " + " · ".join(summary_parts))

    ordered_keys = (
        "mode",
        "prev_regime",
        "new_regime",
        "regime",
        "active_strategies",
        "alpha_probs",
        "dd_tier",
        "drawdown_pct",
        "leverage_multiplier",
        "status",
        "avg_entry_price",
        "entry_price",
        "reference_price",
        "mark_price",
        "filled_qty",
        "suggested_qty",
        "closed_qty",
        "remaining_qty",
        "qty",
        "effective_leverage",
        "stop_loss",
        "new_stop_loss",
        "hard_sl",
        "take_profits",
        "realized_pnl",
        "reason",
        "error",
        "intent_id",
    )
    seen = set(header_keys) | set(_HIDDEN_NOTIFY_KEYS)

    def _format_val(k: str, v: Any) -> Any:
        if k == "take_profits":
            return _format_tp_targets(v)
        if k == "realized_pnl":
            return _format_pnl_value(v)
        if k in ("regime", "prev_regime", "new_regime"):
            return _cn_regime(v)
        if k in ("dd_tier", "leverage_tier"):
            return _cn_dd_tier(v)
        if k == "status":
            return _cn_intent_status(v)
        if k == "alpha_probs":
            return _cn_alpha_probs(v)
        if k in ("active_strategies", "draining_strategies"):
            return _cn_strategy_list(v)
        if k == "P_BEAR_CRASH":
            try:
                return f"{float(v) * 100:.1f}%"
            except Exception:  # noqa: BLE001
                return v
        if k == "drawdown_pct":
            try:
                return f"{float(v):.2f}%"
            except Exception:  # noqa: BLE001
                return f"{v}%"
        if k in ("effective_leverage", "leverage_multiplier"):
            txt = str(v)
            return txt if txt.endswith("x") else f"{txt}x"
        if k == "mode":
            if str(v).strip() == "[SHADOW]":
                return "影子模拟 [SHADOW]"
            if str(v).strip() == "[LIVE]":
                return "实盘执行 [LIVE]"
        return v

    for key in ordered_keys:
        if key in details and details[key] is not None and key not in seen:
            seen.add(key)
            label = _FIELD_LABEL_CN.get(key, key)
            lines.append(f"• {label}：{_format_val(key, details[key])}")
    for key, val in details.items():
        if key not in seen and val is not None:
            label = _FIELD_LABEL_CN.get(key, key)
            lines.append(f"• {label}：{_format_val(key, val)}")
    return "\n".join(lines)


def build_notification_reply_markup(
    event_type: str,
    details: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """为执行事件构造面向用户的快捷操作按钮。"""
    raw_intent_id = details.get("intent_id")
    intent_id = str(raw_intent_id).strip() if raw_intent_id else ""
    if event_type in ("signal_approved", "entry_placed", "entry_filled", "stop_loss_updated"):
        rows: List[List[Dict[str, str]]] = []
        if intent_id:
            rows.append(
                [
                    {
                        "text": "🔎 查看该笔订单",
                        "callback_data": _encode_intent_callback("iv", intent_id),
                    }
                ]
            )
        rows.extend(
            [
                [
                    {"text": "📈 实时持仓", "callback_data": "menu:live_positions"},
                    {"text": "📊 账号状态", "callback_data": "menu:status"},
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
                    {"text": "📊 账号状态", "callback_data": "menu:status"},
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ],
            ]
        }
    if event_type == "runner_paused":
        return {
            "inline_keyboard": [
                [
                    {"text": "▶️ 恢复运行", "callback_data": "action:resume"},
                    {"text": "📊 账号状态", "callback_data": "menu:status"},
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
    if event_type in ("regime_switched", "regime_refreshed", "soft_halt", "v32_signal", "v32_signal_blocked"):
        return {
            "inline_keyboard": [
                [
                    {"text": "🧭 路由与杠杆", "callback_data": "menu:regime"},
                    {"text": "📊 账号状态", "callback_data": "menu:status"},
                ],
                [{"text": "📱 主菜单", "callback_data": "menu:home"}],
            ]
        }
    if str(event_type or "").startswith("self_audit_"):
        return {
            "inline_keyboard": [
                [
                    {"text": "🔎 查看自审详情", "callback_data": "menu:audit"},
                    {"text": "📊 账号状态", "callback_data": "menu:status"},
                ],
                [{"text": "📱 主菜单", "callback_data": "menu:home"}],
            ]
        }
    if event_type == "paper_digest":
        return {
            "inline_keyboard": [
                [
                    {"text": "🧪 查看模拟盘", "callback_data": "menu:paper"},
                    {"text": "📊 实盘状态", "callback_data": "menu:status"},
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
        dedup_enabled: bool = True,
        dedup_window_sec: Optional[float] = None,
        dedup_windows: Optional[Mapping[str, float]] = None,
        dedup_max_entries: int = 1000,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.config = config
        self._send_fn = send_fn
        self._send_markup_fn = send_markup_fn
        self._edit_fn = edit_fn
        self._answer_cb_fn = answer_cb_fn
        self.last_error: Optional[str] = None
        self._session: requests.Session = requests.Session()
        self.dedup_enabled: bool = bool(dedup_enabled)
        self._dedup_window_override: Optional[float] = (
            float(dedup_window_sec) if dedup_window_sec is not None else None
        )
        self._dedup_windows: Dict[str, float] = dict(DEFAULT_NOTIFY_DEDUP_WINDOWS_SEC)
        if dedup_windows:
            for k, v in dedup_windows.items():
                self._dedup_windows[str(k)] = float(v)
        self._dedup_max_entries: int = max(16, int(dedup_max_entries))
        self._clock_fn: Callable[[], float] = clock_fn or time.monotonic
        # fingerprint -> (last_sent_ts, suppressed_since_last_send)
        self._dedup_state: "OrderedDict[str, Tuple[float, int]]" = OrderedDict()
        self.suppressed_notifications: int = 0

    def reset_dedup(self) -> None:
        """清空通知去重状态缓存。"""
        self._dedup_state.clear()
        self.suppressed_notifications = 0

    def _resolve_dedup_window(self, event_type: str) -> float:
        if str(event_type or "") == "self_audit_l2_protect":
            return 0.0
        if self._dedup_window_override is not None:
            return max(0.0, self._dedup_window_override)
        return max(0.0, float(self._dedup_windows.get(event_type, 120.0)))

    @staticmethod
    def _is_global_system_alert(event_type: str, title: str, details: Mapping[str, Any]) -> bool:
        """判断是否为跨账号共享的全局系统告警（例如宏观日历刷新失败、WS 公共流降级）。"""
        if event_type not in ("reconcile_issues", "error"):
            return False
        if details.get("intent_id") or details.get("symbol"):
            return False
        if any(
            k in details
            for k in ("missing_stop_losses", "orphan_positions", "orphan_orders")
        ):
            return False
        global_hints = ("宏观事件", "WebSocket", "数据归集")
        return any(h in title for h in global_hints)

    @classmethod
    def _notification_fingerprint(
        cls,
        event_type: str,
        title: str,
        details: Mapping[str, Any],
    ) -> str:
        is_global = cls._is_global_system_alert(event_type, title, details)
        key_fields: Dict[str, Any] = {
            "event_type": str(event_type),
            "title": str(title),
        }
        if not is_global and details.get("account_id"):
            key_fields["account_id"] = str(details["account_id"])
        for field_name in (
            "strategy_id",
            "intent_id",
            "symbol",
            "direction",
            "status",
            "stop_loss",
            "new_stop_loss",
            "stop_order_id",
            "filled_qty",
            "realized_pnl",
            "reason",
            "error",
            "last_dynamic_error",
            "missing_stop_losses",
            "orphan_positions",
            "orphan_orders",
            "rows_upserted",
            "gaps_filled",
            "error_count",
        ):
            if field_name in details and details[field_name] is not None:
                val = details[field_name]
                if field_name in ("error", "last_dynamic_error", "reason"):
                    val = str(val).strip()[:160]
                elif isinstance(val, (list, tuple, dict)):
                    val = json.dumps(val, ensure_ascii=False, sort_keys=True, default=str)[:200]
                else:
                    val = str(val)
                key_fields[field_name] = val
        if "errors" in details and details["errors"]:
            errs = details["errors"]
            if isinstance(errs, (list, tuple)):
                norm_errs = [
                    (
                        str(e.get("intent_id") or ""),
                        str(e.get("stage") or ""),
                        str(e.get("error") or "")[:120],
                    )
                    if isinstance(e, Mapping)
                    else str(e)[:120]
                    for e in errs[:3]
                ]
                key_fields["errors"] = norm_errs
            else:
                key_fields["errors"] = str(errs)[:160]
        raw = json.dumps(key_fields, ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _check_and_record_dedup(
        self,
        event_type: str,
        title: str,
        details: Mapping[str, Any],
        *,
        now_sec: Optional[float] = None,
    ) -> Tuple[bool, int]:
        """返回 ``(should_send, merged_suppressed_count)``。"""
        if not self.dedup_enabled:
            return True, 0
        window = self._resolve_dedup_window(event_type)
        if window <= 0.0:
            return True, 0
        now = float(now_sec) if now_sec is not None else float(self._clock_fn())
        fp = self._notification_fingerprint(event_type, title, details)
        prev = self._dedup_state.get(fp)
        if prev is not None:
            last_ts, suppressed = prev
            if (now - last_ts) < window:
                self._dedup_state[fp] = (last_ts, suppressed + 1)
                self._dedup_state.move_to_end(fp)
                self.suppressed_notifications += 1
                return False, 0
            self._dedup_state[fp] = (now, 0)
            self._dedup_state.move_to_end(fp)
            return True, suppressed
        self._dedup_state[fp] = (now, 0)
        while len(self._dedup_state) > self._dedup_max_entries:
            self._dedup_state.popitem(last=False)
        return True, 0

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
        text = _truncate_telegram_text(text)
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
        text = _truncate_telegram_text(text)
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

    async def notify(
        self,
        event_type: str,
        title: str,
        details: Mapping[str, Any],
        *,
        now_sec: Optional[float] = None,
    ) -> None:
        should_send, merged_suppressed = self._check_and_record_dedup(
            event_type, title, details, now_sec=now_sec
        )
        if not should_send:
            return
        text = format_notification_message(event_type, title, details)
        if merged_suppressed > 0:
            text += f"\n🔁 (此前已合并 {merged_suppressed} 条重复通知)"
        reply_markup = build_notification_reply_markup(event_type, details)
        await self.send_text(text, reply_markup=reply_markup)



class PaperTaggedNotifier:
    """轻量包装器：为模拟盘通知的标题统一加上标签前缀（如 ``[PAPER]``）。"""

    def __init__(self, inner: Any, tag: str = "[PAPER]") -> None:
        self._inner = inner
        self._tag = str(tag or "[PAPER]").strip() or "[PAPER]"

    async def notify(
        self,
        event_type: str,
        title: str,
        details: Mapping[str, Any],
        *,
        now_sec: Optional[float] = None,
    ) -> None:
        raw_title = str(title or "").strip()
        if raw_title.startswith(self._tag):
            tagged_title = raw_title
        elif raw_title:
            tagged_title = f"{self._tag} {raw_title}"
        else:
            tagged_title = self._tag
        try:
            sig = inspect.signature(self._inner.notify)
            accepts_now_sec = "now_sec" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_now_sec = True
        if now_sec is not None and accepts_now_sec:
            res = self._inner.notify(
                event_type, tagged_title, details, now_sec=now_sec
            )
        else:
            res = self._inner.notify(event_type, tagged_title, details)
        if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
            await res

    def __getattr__(self, name: str) -> Any:
        if name in ("_inner", "_tag"):
            raise AttributeError(name)
        return getattr(self._inner, name)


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
        paper_state_dir: Optional[Union[str, Path]] = None,
        paper_health_url: Optional[str] = None,
        health_fetch_fn: Optional[Callable[..., Any]] = None,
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
        raw_paper_dir = (
            paper_state_dir
            if paper_state_dir is not None and str(paper_state_dir).strip()
            else (os.environ.get("EXBOT_PAPER_STATE_DIR") or "state")
        )
        self.paper_state_dir: Path = Path(raw_paper_dir)
        raw_paper_health = (
            paper_health_url
            if paper_health_url is not None
            else os.environ.get("EXBOT_PAPER_HEALTH_URL")
        )
        self.paper_health_url: Optional[str] = (
            str(raw_paper_health).strip() if raw_paper_health and str(raw_paper_health).strip() else None
        )
        self._health_fetch_fn = health_fetch_fn
        self._offset: Optional[int] = None
        self.last_error: Optional[str] = None
        self._max_intent_tokens: int = 2_000
        self._intent_id_by_token: "OrderedDict[str, str]" = OrderedDict()
        self._strategy_id_by_token: "OrderedDict[str, str]" = OrderedDict()
        self._confirm_nonces: Dict[str, Dict[str, Any]] = {}
        self._confirm_nonce_ttl_sec: float = 60.0
        self._poll_session: requests.Session = requests.Session()
        if not self.config.allowed_user_ids:
            logger.error(
                "TelegramConfig.allowed_user_ids 为空（未配置 TELEGRAM_ALLOWED_USER_IDS）："
                "控制面所有写操作与敏感指令将强制 Fail-Closed 拒绝，仅允许只读查询。"
            )

    def _issue_confirm_nonce(
        self,
        action: str,
        payload: Dict[str, Any],
        *,
        now_sec: Optional[float] = None,
    ) -> str:
        """P0-10: 签发 60s 过期的一次性 inline 二次确认 nonce。"""
        now = float(now_sec) if now_sec is not None else time.time()
        expired_keys = [
            k for k, v in self._confirm_nonces.items() if float(v.get("expires_at", 0.0)) < now
        ]
        for k in expired_keys:
            self._confirm_nonces.pop(k, None)
        nonce = secrets.token_hex(6)
        self._confirm_nonces[nonce] = {
            "action": str(action),
            "payload": dict(payload),
            "expires_at": now + self._confirm_nonce_ttl_sec,
        }
        return nonce

    def _consume_confirm_nonce(
        self,
        action: str,
        nonce: str,
        *,
        now_sec: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """P0-10: 校验并一次性消费二次确认 nonce；不存在、动作不匹配或超时返回 None。"""
        now = float(now_sec) if now_sec is not None else time.time()
        entry = self._confirm_nonces.pop(str(nonce or "").strip(), None)
        if not isinstance(entry, Mapping):
            return None
        if str(entry.get("action") or "") != str(action):
            return None
        if now > float(entry.get("expires_at", 0.0)):
            return None
        raw_payload = entry.get("payload")
        return dict(raw_payload) if isinstance(raw_payload, Mapping) else {}

    def _resolve_audit_store(self, runner: Any) -> Optional[Any]:
        store = getattr(runner, "store", None)
        if store is not None:
            return store
        sup = self._resolve_supervisor(runner)
        if sup is not None and getattr(sup, "store", None) is not None:
            return sup.store
        for aid in self._list_account_ids(runner):
            _ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            st = getattr(acct_runner, "store", None)
            if st is not None:
                return st
        return None

    def _record_operator_audit(
        self,
        runner: Any,
        *,
        user_id: Optional[str | int],
        chat_id: str | int,
        command: str,
        target: Optional[str],
        result: str,
        account_id: Optional[str] = None,
    ) -> None:
        """P0-10: 统一记录控制面写操作审计事件 telegram_operator_action。"""
        store = self._resolve_audit_store(runner)
        if store is None:
            return
        payload: Dict[str, Any] = {
            "user_id": int(user_id) if isinstance(user_id, int) else (str(user_id) if user_id is not None else None),
            "chat_id": str(chat_id),
            "command": str(command),
            "target": str(target or ""),
            "result": _redact_token(str(result or ""), self.config.bot_token)[:500],
        }
        eff_acc = str(account_id or getattr(runner, "account_id", None) or "default")
        append_fn = getattr(store, "append_audit_event", None)
        try:
            if callable(append_fn):
                append_fn("telegram_operator_action", payload, account_id=eff_acc)
            elif callable(getattr(store, "record_event", None)):
                store.record_event("__operator__", "telegram_operator_action", payload, account_id=eff_acc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("写入 telegram_operator_action 审计事件失败 (%s): %s", command, exc)

    def _build_resume_confirm_view(
        self,
        runner: Any,
        target: Optional[str],
        *,
        now_sec: Optional[float] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        norm_target = str(target or "").strip() or None
        scope_label = norm_target or ("ALL" if self._is_multi_account(runner) else "default")
        nonce = self._issue_confirm_nonce(
            "resume",
            {"target": norm_target},
            now_sec=now_sec,
        )
        reply = (
            f"⚠️ 确认恢复运行吗？\n"
            f"- 目标范围: {scope_label}\n"
            f"- 有效期: 60 秒（超时需重新发送 /resume）"
        )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "▶️ 确认恢复运行", "callback_data": f"rc:{nonce}"},
                    {"text": "↩️ 取消", "callback_data": "menu:status"},
                ]
            ]
        }
        return reply, markup

    def _build_audit_ack_confirm_view(
        self,
        runner: Any,
        *,
        account_id: Optional[str],
        operator_note: str,
        scope: Optional[str],
        now_sec: Optional[float] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        nonce = self._issue_confirm_nonce(
            "audit_ack",
            {
                "account_id": account_id,
                "operator_note": operator_note,
                "scope": scope,
            },
            now_sec=now_sec,
        )
        reply = (
            f"⚠️ 确认解除自审 L2 保护吗？\n"
            f"- 账号: {account_id or 'all'}\n"
            f"- 范围: {scope or 'account_global'}\n"
            f"- 复盘说明: {operator_note}\n"
            f"- 有效期: 60 秒（超时需重新发送 /audit_ack）"
        )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🔓 确认解除自审保护", "callback_data": f"ac:{nonce}"},
                    {"text": "↩️ 取消", "callback_data": "menu:audit"},
                ]
            ]
        }
        return reply, markup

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

    def _remember_strategy_token(self, short_key: str, strategy_id: str) -> None:
        if short_key in self._strategy_id_by_token:
            self._strategy_id_by_token.move_to_end(short_key)
        self._strategy_id_by_token[short_key] = strategy_id
        while len(self._strategy_id_by_token) > 500:
            self._strategy_id_by_token.popitem(last=False)

    def _encode_strategy_cb(self, prefix: str, strategy_id: str) -> str:
        encoded = _encode_intent_callback(prefix, strategy_id)
        if encoded.startswith(f"{prefix}:#"):
            short_key = encoded.split(":#", 1)[1]
            self._remember_strategy_token(short_key, strategy_id)
        return encoded

    def _resolve_strategy_cb(self, raw_id: str, runner: Any = None) -> str:
        if raw_id.startswith("#"):
            key = raw_id[1:]
            if key in self._strategy_id_by_token:
                self._strategy_id_by_token.move_to_end(key)
                return self._strategy_id_by_token[key]
            for sc, _ in self._resolve_scanners(runner):
                sid = str(getattr(getattr(sc, "config", None), "strategy_id", "") or "")
                if sid and hashlib.sha1(sid.encode("utf-8")).hexdigest()[:12] == key:
                    self._remember_strategy_token(key, sid)
                    return sid
        return raw_id

    def _iter_unique_stores(self, runner: Any) -> List[Any]:
        stores: List[Any] = []
        seen_ids: set[int] = set()
        if self._is_multi_account(runner):
            for aid in self._list_account_ids(runner):
                ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
                st = getattr(acct_runner, "store", None) or getattr(ctx, "store", None)
                if st is not None and id(st) not in seen_ids:
                    seen_ids.add(id(st))
                    stores.append(st)
        root_store = getattr(runner, "store", None)
        if root_store is not None and id(root_store) not in seen_ids:
            seen_ids.add(id(root_store))
            stores.append(root_store)
        return stores

    def _resolve_intent_cb(self, raw_id: str, runner: Any = None) -> str:
        if raw_id.startswith("#"):
            key = raw_id[1:]
            if key in self._intent_id_by_token:
                self._intent_id_by_token.move_to_end(key)
                return self._intent_id_by_token[key]
            for store in self._iter_unique_stores(runner):
                for rec in store.list_intents():
                    h = hashlib.sha1(rec.intent_id.encode("utf-8")).hexdigest()[:12]
                    if h == key:
                        self._remember_intent_token(key, rec.intent_id)
                        return rec.intent_id
        return raw_id

    def _resolve_intent_owner(
        self,
        runner: Any,
        intent_id: str,
    ) -> Tuple[Optional[str], Optional[Any], Optional[Any], Optional[Any]]:
        """定位 ``intent_id`` 所属的 ``(account_id, ctx, acct_runner, record)``。"""
        if not self._is_multi_account(runner):
            store = getattr(runner, "store", None)
            rec = store.get_intent(intent_id) if store is not None else None
            acc_id = getattr(rec, "account_id", None) if rec is not None else None
            return acc_id, None, runner, rec

        # 优先在所有账号上下文中按归属匹配，防止共享 store 串号
        fallback: Optional[Tuple[Optional[str], Optional[Any], Optional[Any], Any]] = None
        for aid in self._list_account_ids(runner):
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            store = getattr(acct_runner, "store", None) or getattr(ctx, "store", None)
            if store is None:
                continue
            rec = store.get_intent(intent_id)
            if rec is None:
                continue
            rec_acc = str(getattr(rec, "account_id", "") or "").strip()
            if rec_acc == aid:
                return aid, ctx, acct_runner, rec
            if fallback is None:
                fallback = (aid, ctx, acct_runner, rec)
        if fallback is not None:
            return fallback
        root_store = getattr(runner, "store", None)
        if root_store is not None:
            rec = root_store.get_intent(intent_id)
            if rec is not None:
                rec_acc = str(getattr(rec, "account_id", "") or "").strip() or None
                ctx, acct_runner = (
                    self._get_account_ctx_and_runner(runner, rec_acc) if rec_acc else (None, None)
                )
                return rec_acc, ctx, acct_runner, rec
        return None, None, None, None

    def _resolve_data_collector_runner(self, runner: Any) -> Optional[Any]:
        if getattr(runner, "data_collector", None) is not None or callable(
            getattr(runner, "trigger_data_collection", None)
        ):
            return runner
        if self._is_multi_account(runner):
            for aid in self._list_account_ids(runner):
                _, acct_runner = self._get_account_ctx_and_runner(runner, aid)
                if acct_runner is not None and (
                    getattr(acct_runner, "data_collector", None) is not None
                    or callable(getattr(acct_runner, "trigger_data_collection", None))
                ):
                    return acct_runner
        return None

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
        rmap = self._resolve_runners_map(runner)
        if rmap is not None:
            out_map: List[Tuple[Any, Any]] = []
            for aid in sorted(rmap.keys()):
                _, acct_runner = self._get_account_ctx_and_runner(runner, aid)
                sc = getattr(acct_runner, "strategy_scanner", None)
                if sc is not None and hasattr(sc, "status_summary"):
                    out_map.append((sc, acct_runner))
            if out_map:
                return out_map
        scanner = getattr(runner, "strategy_scanner", None)
        if scanner is not None and hasattr(scanner, "status_summary"):
            return [(scanner, runner)]
        return []

    def _find_scanner(self, runner: Any, strategy_id: str) -> Optional[Tuple[Any, Any]]:
        target = self._resolve_strategy_cb(strategy_id.strip(), runner)
        for sc, target_runner in self._resolve_scanners(runner):
            sid = str(getattr(getattr(sc, "config", None), "strategy_id", "") or "")
            sname = str(getattr(getattr(sc, "config", None), "strategy_name", "") or "")
            if target and (sid == target or sname == target):
                return sc, target_runner
        return None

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
        if sup is not None:
            lines.extend(self._v32_status_lines(sup))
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
                tps = ", ".join(f"{tp.price}({int(Decimal(str(tp.ratio))*100)}%)" for tp in rec.intent.take_profits) or "-"
                entry_px = rec.avg_entry_price or rec.intent.entry_price or "-"
                sym_short = str(rec.intent.symbol).replace("/USDT:USDT", "")
                rem_q = getattr(rec, "remaining_qty", None)
                qty_txt = (
                    f"{rem_q} (成交 {rec.filled_qty})"
                    if rem_q is not None and str(getattr(rec, "closed_qty", "0") or "0") not in ("0", "0.0", "0.00")
                    else f"{rec.filled_qty}/{rec.suggested_qty}"
                )
                lines.append(
                    f"  • {sym_short} {_cn_direction(rec.intent.direction)} · {_cn_intent_status(rec.status)} ({rec.intent_id})\n"
                    f"    仓位: {qty_txt}｜均价: {entry_px}｜止损: {rec.intent.stop_loss}｜止盈: {tps}"
                )
        cb_refresh = f"menu:status:{account_filter}" if account_filter else "menu:status"
        rows: List[List[Dict[str, str]]] = []
        if account_filter:
            ctx_f, runner_f = self._get_account_ctx_and_runner(runner, account_filter)
            snap_f = snapshot.get(account_filter) if isinstance(snapshot.get(account_filter), Mapping) else None
            is_f_paused = (
                bool(snap_f["paused"])
                if isinstance(snap_f, Mapping) and "paused" in snap_f
                else (bool(getattr(ctx_f, "paused", False)) or self._runner_paused(runner_f))
            )
            toggle_acc_btn = (
                {"text": f"▶️ 恢复 {account_filter}", "callback_data": f"action:resume:{account_filter}"}
                if is_f_paused
                else {"text": f"⏸️ 暂停 {account_filter}", "callback_data": f"action:pause:{account_filter}"}
            )
            rows.extend(
                [
                    [
                        {"text": "🔄 刷新状态", "callback_data": cb_refresh},
                        toggle_acc_btn,
                    ],
                    [
                        {"text": f"📦 意图({account_filter})", "callback_data": f"menu:positions_acc:{account_filter}:0"},
                        {"text": f"🔍 对账({account_filter})", "callback_data": f"menu:reconcile:{account_filter}"},
                    ],
                    [
                        {"text": f"🛑 急停 {account_filter}", "callback_data": f"menu:panic_confirm:{account_filter}"},
                        {"text": "↩️ 全部账号", "callback_data": "menu:status"},
                    ],
                    [{"text": "📱 主菜单", "callback_data": "menu:home"}],
                ]
            )
        else:
            if len(all_ids) > 1:
                acc_row: List[Dict[str, str]] = []
                for aid in all_ids[:6]:
                    cb_a = f"menu:status:{aid}"
                    if len(cb_a.encode("utf-8")) <= 64:
                        acc_row.append({"text": f"🔹 {aid}", "callback_data": cb_a})
                        if len(acc_row) == 2:
                            rows.append(acc_row)
                            acc_row = []
                if acc_row:
                    rows.append(acc_row)
            rows.extend(
                [
                    [
                        {"text": "🔄 刷新状态", "callback_data": cb_refresh},
                        {"text": "📈 实时仓位/余额", "callback_data": "menu:live_positions"},
                    ],
                    [
                        {"text": "📦 在途意图", "callback_data": "menu:positions"},
                        {"text": "🤖 策略管理", "callback_data": "menu:strategies"},
                    ],
                    [
                        {"text": "📡 信号状态", "callback_data": "menu:signal"},
                        {"text": "🔍 全部对账", "callback_data": "menu:reconcile"},
                    ],
                    [
                        {"text": "🧪 模拟盘状态", "callback_data": "menu:paper"},
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ],
                    [
                        {"text": "⏸️ 全部暂停", "callback_data": "action:pause"},
                        {"text": "▶️ 全部恢复", "callback_data": "action:resume"},
                    ],
                    [
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ],
                ]
            )
        return "\n".join(lines), {"inline_keyboard": rows}

    def _build_multi_positions_view(
        self,
        runner: Any,
        account_filter: Optional[str] = None,
        *,
        page: int = 0,
        page_size: int = 6,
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
        flat_items: List[Tuple[str, str, Any]] = []
        for aid in target_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            env_tag = self._detect_env_tag(ctx, acct_runner)
            recs = self._account_non_terminal_intents(runner, aid, ctx, acct_runner)
            grouped.append((aid, env_tag, recs))
            for rec in recs:
                flat_items.append((aid, env_tag, rec))

        total_count = len(flat_items)
        size = max(1, int(page_size))
        total_pages = max(1, (total_count + size - 1) // size)
        cur_page = max(0, min(int(page), total_pages - 1))
        page_slice = flat_items[cur_page * size : (cur_page + 1) * size]
        page_intent_ids = {rec.intent_id for _, _, rec in page_slice}

        page_suffix = f" · 第 {cur_page + 1}/{total_pages} 页" if total_pages > 1 else ""
        header = (
            f"📦 账号 {account_filter} 在途/活跃意图 ({total_count} 笔{page_suffix}):"
            if account_filter
            else f"📦 多账号在途/活跃意图 (共 {total_count} 笔{page_suffix}):"
        )
        lines = [header]
        rows: List[List[Dict[str, str]]] = []
        for aid, env_tag, recs in grouped:
            lines.append(f"\n🔹 {aid} {env_tag} ({len(recs)} 笔):")
            if not recs:
                lines.append("  • 暂无在途意图")
                continue
            shown = [r for r in recs if r.intent_id in page_intent_ids] if total_pages > 1 else recs[:10]
            if not shown and total_pages > 1:
                lines.append("  • (本页无该账号意图，请翻页查看)")
                continue
            for rec in shown:
                lines.append(
                    f"  • {env_tag} {rec.intent_id} | {rec.intent.symbol} {rec.intent.direction} "
                    f"| {rec.status} | qty={rec.filled_qty}/{rec.suggested_qty} | SL={rec.intent.stop_loss}"
                )
                rows.append(
                    [
                        {
                            "text": f"🔎 {aid}: {rec.intent_id[:16]} ({rec.status})",
                            "callback_data": self._encode_intent_cb("iv", rec.intent_id),
                        }
                    ]
                )

        if total_pages > 1:
            nav_row: List[Dict[str, str]] = []
            cb_prefix = f"menu:positions_acc:{account_filter}" if account_filter else "menu:positions"
            if cur_page > 0:
                nav_row.append({"text": "⬅️ 上一页", "callback_data": f"{cb_prefix}:{cur_page - 1}"})
            if cur_page + 1 < total_pages:
                nav_row.append({"text": "➡️ 下一页", "callback_data": f"{cb_prefix}:{cur_page + 1}"})
            if nav_row:
                rows.append(nav_row)

        refresh_cb = (
            f"menu:positions_acc:{account_filter}:{cur_page}"
            if account_filter
            else f"menu:positions:{cur_page}"
        )
        rows.append(
            [
                {"text": "📈 实时仓位", "callback_data": "menu:live_positions"},
                {"text": "🔄 刷新列表", "callback_data": refresh_cb},
                {"text": "📱 主菜单", "callback_data": "menu:home"},
            ]
        )
        return "\n".join(lines), {"inline_keyboard": rows}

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

    def _build_audit_view(
        self,
        runner: Any,
        account_filter: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """构建 /audit 量化自审与自我保护状态视图。"""
        sup = self._resolve_supervisor(runner)
        accounts_map: Dict[str, Dict[str, Any]] = {}
        if sup is not None and callable(getattr(sup, "audit_status_snapshot", None)):
            try:
                accounts_map = dict(sup.audit_status_snapshot(account_filter).get("accounts") or {})
            except KeyError:
                all_ids = self._list_account_ids(runner)
                return (
                    f"⚠️ 未找到账号: {account_filter}（已注册: {', '.join(all_ids) or '无'}）",
                    {"inline_keyboard": [[{"text": "🔎 全部自审状态", "callback_data": "menu:audit"}]]},
                )
        else:
            mon = getattr(runner, "audit_monitor", None)
            aid = str(getattr(runner, "account_id", "default") or "default")
            if mon is not None:
                snap = mon.status_snapshot()
                recent_ev = mon.journal.query_recent(limit=3, account_id=aid) if getattr(mon, "journal", None) else []
                snap["recent_events"] = recent_ev
                accounts_map[aid] = snap

        if not accounts_map:
            return (
                "🛡️ 当前未启用量化自审监控（SelfAuditMonitor）。",
                {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]},
            )

        lines: List[str] = ["🛡️ 量化自审与自我保护状态 (/audit)"]
        has_l2 = False
        l2_accounts: List[str] = []
        for aid, snap in accounts_map.items():
            lvl = str(snap.get("level", "OK"))
            draining = bool(snap.get("draining_active") or snap.get("ctx_audit_draining"))
            if draining:
                has_l2 = True
                l2_accounts.append(aid)
            badge = "🚨 L2_PROTECT" if draining else ("⚠️ L1_WARN" if lvl == "L1_WARN" else "✅ OK")
            lines.append(f"\n【{aid}】{badge}")
            if draining:
                lines.append(f"• 保护原因：{snap.get('draining_reason') or 'audit_l2_protect'}")
            cusum = snap.get("cusum_sigma", 0.0)
            c_warn = snap.get("cusum_warn_sigma", 5.5)
            c_prot = snap.get("cusum_protect_sigma", 7.5)
            dd_pct = snap.get("dd_pct")
            lev_tier = snap.get("leverage_tier") or "-"
            lines.append(
                f"• 活跃日对数 CUSUM：{cusum}σ (L1 {c_warn}σ / L2 {c_prot}σ) | 回撤：{dd_pct if dd_pct is not None else '-'}% | 杠杆档位：{lev_tier}"
            )
            ledgers = snap.get("ledgers") or {}
            for sc in ("PORTFOLIO", "RBOT", "BBSS"):
                st = ledgers.get(sc)
                if st and st.get("total_trades", 0) > 0:
                    lines.append(
                        f"• [{sc}] 近{st.get('n')}笔 胜率={st.get('win_rate_pct')}% PF={st.get('pf')} 连败={st.get('consec_losses')} (累计{st.get('total_trades')}笔)"
                    )
            avg_slip = snap.get("avg_slippage_bp")
            mr = snap.get("margin_ratio_pct")
            liq_d = snap.get("min_liq_distance_pct")
            drought = snap.get("active_drought_days") or {}
            lines.append(
                f"• 执行/保证金：均滑点={avg_slip if avg_slip is not None else '-'}bp | 保证金覆盖率={mr if mr is not None else '-'}% | 强平距离={liq_d if liq_d is not None else '-'}%"
            )
            if drought:
                d_txt = ", ".join(f"{k}:{v}d" for k, v in drought.items())
                lines.append(f"• 激活态信号静默：{d_txt}")
            recent = snap.get("recent_events") or []
            if recent:
                lines.append("• 最近审计事件：")
                for ev in recent[:3]:
                    lines.append(f"  - [{ev.get('level')}] {ev.get('rule_id')}: {ev.get('summary')}")

        if has_l2:
            sample_aid = l2_accounts[0]
            lines.append(f"\n🔐 解除 L2 保护：请复盘后手动执行 /audit_ack {sample_aid} <复盘说明>")

        markup = {
            "inline_keyboard": [
                [
                    {"text": "🔄 刷新自审状态", "callback_data": f"menu:audit:{account_filter}" if account_filter else "menu:audit"},
                    {"text": "📊 账号状态", "callback_data": "menu:status"},
                ],
                [{"text": "📱 主菜单", "callback_data": "menu:home"}],
            ]
        }
        return "\n".join(lines), markup

    async def _ack_audit_accounts_async(
        self,
        runner: Any,
        account_id: Optional[str] = None,
        operator_note: str = "telegram_ack",
        scope: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """执行 /audit_ack 双向原子解除 L2 自审保护（支持可选 scope 局部解除）。"""
        sup = self._resolve_supervisor(runner)
        note = str(operator_note or "telegram_ack").strip() or "telegram_ack"
        scope_clean = str(scope).strip() if scope else None
        if sup is not None and callable(getattr(sup, "acknowledge_audit_protection", None)):
            all_ids = self._list_account_ids(runner)
            target = (account_id or "").strip()
            if not target:
                target = all_ids[0] if len(all_ids) == 1 else "all"
            if target.lower() != "all" and target not in all_ids:
                return (
                    f"⚠️ 未找到账号: {target}（已注册: {', '.join(all_ids) or '无'}）",
                    {"inline_keyboard": [[{"text": "🔎 查看自审详情", "callback_data": "menu:audit"}]]},
                )
            try:
                res = await sup.acknowledge_audit_protection(
                    target, operator_note=note, scope=scope_clean
                )
            except TypeError:
                res = await sup.acknowledge_audit_protection(target, operator_note=note)
            lines = ["✅ 已完成人工复盘确认，L2 自我保护已解除："]
            for aid, info in (res.get("results") or {}).items():
                prev_r = info.get("prev_reason") or "无"
                paused_str = "已暂停(需 /resume)" if info.get("paused") else "运行中"
                lines.append(f"• {aid}：原保护原因={prev_r} → draining=False（{paused_str}）")
            lines.append(f"📝 复盘备注：{note}")
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "🔎 查看自审详情", "callback_data": "menu:audit"},
                        {"text": "📊 账号状态", "callback_data": "menu:status"},
                    ],
                    [{"text": "📱 主菜单", "callback_data": "menu:home"}],
                ]
            }
            return "\n".join(lines), markup

        # Single-account fallback
        mon = getattr(runner, "audit_monitor", None)
        if mon is not None and callable(getattr(mon, "acknowledge_and_reset_protection", None)):
            try:
                ev = mon.acknowledge_and_reset_protection(
                    operator_note=note, scope=scope_clean
                )
            except TypeError:
                ev = mon.acknowledge_and_reset_protection(operator_note=note)
            return (
                f"✅ 已解除单账号 L2 自我保护（备注：{note}）。\n{ev.reason_detail}",
                {"inline_keyboard": [[{"text": "🔎 查看自审详情", "callback_data": "menu:audit"}]]},
            )
        return (
            "⚠️ 当前运行实例未挂载 SelfAuditMonitor。",
            {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]},
        )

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

        still_draining: List[str] = []
        for aid in target_ids:
            ctx, _ = self._get_account_ctx_and_runner(runner, aid)
            if ctx is not None and bool(getattr(ctx, "audit_draining", False)):
                reason_txt = getattr(ctx, "audit_draining_reason", None) or "audit_l2_protect"
                still_draining.append(f"{aid}（原因：{reason_txt}）")

        if len(target_ids) == 1 and not is_all:
            aid = target_ids[0]
            label = resumed_labels[0] if resumed_labels else aid
            reply = f"▶️ 已手动恢复账号 {label} 轮询运行。"
        else:
            reply = f"▶️ 已手动恢复全部账号 ({len(resumed_labels)}): {', '.join(resumed_labels) or '无'}。"
        if still_draining:
            sample_aid = target_ids[0] if len(target_ids) == 1 else "<account_id>"
            reply += (
                "\n🚨 以下账号仍处于 L2 自我保护（仅禁开新仓，止损与对账照常运行）：\n"
                + "\n".join(f"• {item}" for item in still_draining)
                + f"\n请复盘后执行 /audit_ack {sample_aid} <复盘说明> 解除。"
            )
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
                        orphan_canceled_val = res.get("orphan_canceled")
                        orphan_flattened_val = res.get("orphan_flattened")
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
                                if orphan_canceled_val is None and sub.get("orphan_canceled") is not None:
                                    orphan_canceled_val = sub.get("orphan_canceled")
                                if orphan_flattened_val is None and sub.get("orphan_flattened") is not None:
                                    orphan_flattened_val = sub.get("orphan_flattened")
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
                        orphan_canceled_num = int(orphan_canceled_val or 0)
                        orphan_flattened_num = int(orphan_flattened_val or 0)
                        if canceled_val is None and exited_val is None and handled_fallback > 0:
                            detail = (
                                f"已处理={handled_fallback} | 撤单={canceled_num} | 强平={exited_num}"
                                f" | orphan_canceled={orphan_canceled_num} | orphan_flattened={orphan_flattened_num}"
                            )
                        else:
                            detail = (
                                f"撤单={canceled_num} | 强平={exited_num}"
                                f" | orphan_canceled={orphan_canceled_num} | orphan_flattened={orphan_flattened_num}"
                            )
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

    def _calc_multi_pnl_stats(self, runner: Any) -> Dict[str, Any]:
        total_pnl = Decimal("0")
        closed_cnt = 0
        win_cnt = 0
        loss_cnt = 0
        active_cnt = 0
        total_intents = 0
        for store in self._iter_unique_stores(runner):
            for rec in store.list_intents():
                total_intents += 1
                status_val = str(getattr(rec, "status", ""))
                if status_val in ("pending", "validated", "entering", "active", "paused", "closing"):
                    active_cnt += 1
                pnl = _safe_decimal(getattr(rec, "realized_pnl", "0"))
                total_pnl += pnl
                if status_val == "closed":
                    closed_cnt += 1
                    if pnl > 0:
                        win_cnt += 1
                    elif pnl < 0:
                        loss_cnt += 1
        return {
            "total_intents": total_intents,
            "active_intents": active_cnt,
            "closed_intents": closed_cnt,
            "win_intents": win_cnt,
            "loss_intents": loss_cnt,
            "total_realized_pnl": total_pnl,
        }

    def _multi_pause_counts(self, runner: Any) -> Tuple[int, int]:
        all_ids = self._list_account_ids(runner)
        paused_cnt = 0
        for aid in all_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            if bool(getattr(ctx, "paused", False)) or self._runner_paused(acct_runner):
                paused_cnt += 1
        return paused_cnt, len(all_ids)

    def build_main_menu(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        is_multi = self._is_multi_account(runner)
        scanners = self._resolve_scanners(runner)
        if is_multi:
            paused_cnt, total_acc = self._multi_pause_counts(runner)
            all_paused = total_acc > 0 and paused_cnt == total_acc
            if all_paused:
                state_badge = f"⏸️ PAUSED ({paused_cnt}/{total_acc} 已暂停)"
            elif paused_cnt > 0:
                state_badge = f"⚠️ 部分暂停 ({paused_cnt}/{total_acc} 已暂停)"
            else:
                state_badge = f"🟢 RUNNING ({total_acc} 个账号运行中)"
            stats = self._calc_multi_pnl_stats(runner)
            toggle_btn = (
                {"text": "▶️ 全部恢复", "callback_data": "action:resume"}
                if all_paused
                else {"text": "⏸️ 全部暂停", "callback_data": "action:pause"}
            )
            sup_m = self._resolve_supervisor(runner)
            v32_banner = self._v32_compact_banner(sup_m) if sup_m is not None else None
            lines = [
                "🎛️ exbot 多账号多策略主控菜单",
                f"• 运行状态：{state_badge}",
                f"• 在途/持仓意图：{stats['active_intents']} 笔｜累计盈亏：{_format_pnl_value(stats['total_realized_pnl'])}",
            ]
            if v32_banner:
                lines.append(v32_banner)
            if scanners:
                on_cnt = sum(1 for sc, _ in scanners if bool(sc.status_summary().get("enabled")))
                lines.append(f"\n🤖 自动策略（{on_cnt}/{len(scanners)} 开启）：")
                for scanner, _ in scanners[:6]:
                    s_info = scanner.status_summary()
                    s_badge = "🟢" if s_info.get("enabled") else "⏸️"
                    cfg_sc = getattr(scanner, "config", None)
                    sid_raw = str(getattr(cfg_sc, "strategy_id", "") or s_info.get("strategy_name") or "")
                    sid = _STRATEGY_FRIENDLY_CN.get(sid_raw.upper(), sid_raw)
                    acc_id = str(getattr(cfg_sc, "account_id", "") or "")
                    acc_txt = f"[{acc_id}] " if acc_id else ""
                    sym_short = str(s_info.get("symbol") or "").replace("/USDT:USDT", "")
                    lines.append(
                        f"  {s_badge} {acc_txt}{sid} ({sym_short} {s_info.get('exec_timeframe')}) · {_cn_scan_status(s_info.get('last_status'))}{_scanner_regime_ctx(scanner, s_info)}"
                    )
                if len(scanners) > 6:
                    lines.append(f"  … 其余 {len(scanners) - 6} 条策略请点击「🤖 策略管理」")
            lines.append("\n👇 点击下方按钮直接操作：")
            rows: List[List[Dict[str, str]]] = [
                [
                    {"text": "📈 实时仓位/余额", "callback_data": "menu:live_positions"},
                    {"text": "📊 账号状态", "callback_data": "menu:status"},
                ],
                [
                    {"text": "📦 在途订单", "callback_data": "menu:positions"},
                    {"text": "💰 盈亏统计", "callback_data": "menu:pnl"},
                ],
                [
                    {"text": "🧪 模拟盘状态", "callback_data": "menu:paper"},
                ],
            ]
            if v32_banner:
                rows.append(
                    [
                        {"text": "🧭 路由与杠杆", "callback_data": "menu:regime"},
                        {"text": "🤖 策略管理", "callback_data": "menu:strategies"},
                    ]
                )
                rows.append(
                    [
                        {"text": "📡 信号状态", "callback_data": "menu:signal"},
                        {"text": "🔍 全部对账", "callback_data": "menu:reconcile"},
                    ]
                )
                rows.append(
                    [
                        {"text": "🗄️ 数据集状态", "callback_data": "menu:data_status"},
                        toggle_btn,
                    ]
                )
            else:
                rows.append(
                    [
                        {"text": "🔍 全部对账", "callback_data": "menu:reconcile"},
                        {"text": "🗄️ 数据集状态", "callback_data": "menu:data_status"},
                    ]
                )
                if scanners:
                    rows.append(
                        [
                            {"text": "🤖 策略管理", "callback_data": "menu:strategies"},
                            {"text": "📡 信号状态", "callback_data": "menu:signal"},
                        ]
                    )
                rows.append([toggle_btn, {"text": "❓ 使用帮助", "callback_data": "menu:help"}])
            if v32_banner:
                rows.append(
                    [
                        {"text": "❓ 使用帮助", "callback_data": "menu:help"},
                        {"text": "🛑 紧急全撤/强平", "callback_data": "menu:panic_confirm"},
                    ]
                )
            else:
                rows.append([{"text": "🛑 紧急全撤/强平", "callback_data": "menu:panic_confirm"}])
            return "\n".join(lines), {"inline_keyboard": rows}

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
        rows = [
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
                {"text": "🧪 模拟盘状态", "callback_data": "menu:paper"},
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

    def _build_strategies_view(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        scanners = self._resolve_scanners(runner)
        if not scanners:
            return (
                "ℹ️ 当前未挂载自动策略扫盘器（请以 --strategy 启动或配置 strategies.yaml）。",
                {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]},
            )
        on_cnt = sum(1 for sc, _ in scanners if bool(sc.status_summary().get("enabled")))
        lines = [f"🤖 多策略管理 ({on_cnt}/{len(scanners)} 开启):"]
        rows: List[List[Dict[str, str]]] = []
        for idx, (sc, _) in enumerate(scanners, 1):
            s_info = sc.status_summary()
            enabled = bool(s_info.get("enabled"))
            s_badge = "🟢 ON" if enabled else "⏸️ OFF"
            cfg = getattr(sc, "config", None)
            sid_raw = str(getattr(cfg, "strategy_id", "") or s_info.get("strategy_name") or f"s{idx}")
            sid_disp = _STRATEGY_FRIENDLY_CN.get(sid_raw.upper(), sid_raw)
            acc_id = str(getattr(cfg, "account_id", "") or "")
            env_val = str(getattr(cfg, "environment", "") or "")
            env_tag = "[LIVE]" if env_val == "live" else ("[SANDBOX]" if env_val else "")
            head_prefix = f"{acc_id} {env_tag}".strip()
            lines.append(
                f"\n{idx}. {sid_disp} | {s_badge}"
                + (f" | {head_prefix}" if head_prefix else "")
            )
            lines.append(
                f"  • {s_info.get('strategy_name')} | {s_info.get('symbol')} @ {s_info.get('exec_timeframe')} | 最近={_cn_scan_status(s_info.get('last_status'))}{_scanner_regime_ctx(sc, s_info)}"
            )
            if s_info.get("last_scan_iso"):
                lines.append(f"  • 最近扫描：{s_info.get('last_scan_iso')}")
            if s_info.get("signal_summary"):
                lines.append(f"  • {s_info.get('signal_summary')}")
            short_lbl = sid_raw[:14]
            rows.append(
                [
                    {
                        "text": f"{'⏸️ 停用' if enabled else '▶️ 启用'} {short_lbl}",
                        "callback_data": self._encode_strategy_cb("st", sid_raw),
                    },
                    {
                        "text": f"📡 信号 {short_lbl}",
                        "callback_data": self._encode_strategy_cb("ss", sid_raw),
                    },
                ]
            )
        rows.append(
            [
                {"text": "🤖 全部开启", "callback_data": "strat:all:on"},
                {"text": "⏸️ 全部关闭", "callback_data": "strat:all:off"},
            ]
        )
        rows.append(
            [
                {"text": "🔄 刷新列表", "callback_data": "menu:strategies"},
                {"text": "📱 主菜单", "callback_data": "menu:home"},
            ]
        )
        return "\n".join(lines), {"inline_keyboard": rows}

    @staticmethod
    def _has_v32_components(target: Any) -> bool:
        if target is None:
            return False
        return any(
            getattr(target, attr, None) is not None
            for attr in ("regime_bridge", "leverage_controller", "virtual_ledger")
        )

    @classmethod
    def _v32_status_lines(cls, target: Any) -> List[str]:
        out: List[str] = []
        if not cls._has_v32_components(target):
            return out
        cfg = getattr(target, "config", None)
        if cfg is not None and hasattr(cfg, "shadow_mode"):
            mode_badge = "影子模拟 [SHADOW]" if bool(cfg.shadow_mode) else "实盘执行 [LIVE]"
            out.append(f"• 执行模式：{mode_badge}")
        rb = getattr(target, "regime_bridge", None)
        if rb is not None and hasattr(rb, "status_summary"):
            rs = rb.status_summary()
            reg_txt = _cn_regime(rs.get("regime"))
            ov_txt = _cn_override(rs.get("manual_override"))
            prob_txt = _cn_alpha_probs(rs.get("alpha_probs"))
            active_txt = _cn_strategy_list(rs.get("active_strategies"))
            err_txt = f" ⚠️异常: {rs['last_error']}" if rs.get("last_error") else ""
            out.append(f"• HMM 路由：{reg_txt}｜控制：{ov_txt}{err_txt}")
            out.append(f"  ├ 状态概率 (alpha_t)：{prob_txt}")
            out.append(f"  └ 生效策略：{active_txt}")
        lc = getattr(target, "leverage_controller", None)
        if lc is not None and hasattr(lc, "to_state_dict"):
            ls = lc.to_state_dict()
            ld = ls.get("last_decision") or {}
            mult = ld.get("leverage_multiplier", "-")
            mult_txt = f"{mult}x" if mult != "-" else "-"
            dd_pct = ld.get("drawdown_pct", "-")
            dd_txt = f"{dd_pct}%" if dd_pct != "-" else "-"
            out.append(
                f"• 动态杠杆：{_cn_dd_tier(ls.get('dd_tier'))}｜系数 {mult_txt}｜回撤 {dd_txt}"
            )
        vl = getattr(target, "virtual_ledger", None)
        if vl is not None and hasattr(vl, "summary"):
            vs = vl.summary()
            parts_v: List[str] = []
            for sid, info in sorted((vs.get("strategies") or {}).items()):
                lc_cn = _cn_lifecycle(info.get("lifecycle"))
                side_cn = _cn_direction(info.get("side"))
                qty_txt = info.get("qty")
                parts_v.append(f"{sid}: {lc_cn}({side_cn} {qty_txt})")
            if parts_v:
                out.append("• 虚拟子账本：" + " ｜ ".join(parts_v))
        return out

    @classmethod
    def _v32_compact_banner(cls, target: Any) -> Optional[str]:
        """为主控菜单生成一行紧凑的 v3.2 路由摘要。"""
        if not cls._has_v32_components(target):
            return None
        rb = getattr(target, "regime_bridge", None)
        lc = getattr(target, "leverage_controller", None)
        parts: List[str] = []
        if rb is not None and hasattr(rb, "status_summary"):
            rs = rb.status_summary()
            reg_short = "常规行情" if str(rs.get("regime") or "").upper() == "NORMAL" else (
                "熊市急跌" if str(rs.get("regime") or "").upper() == "BEAR_CRASH" else str(rs.get("regime") or "初始化中")
            )
            act = "+".join(rs.get("active_strategies") or ()) or "待机"
            ov = str(rs.get("manual_override") or "AUTO").upper()
            ov_tag = " [只减不增]" if ov == "FORCE_DRAINING" else (" [已关闭]" if ov == "FORCE_OFF" else "")
            parts.append(f"{reg_short}{ov_tag} · 生效: {act}")
        if lc is not None and hasattr(lc, "to_state_dict"):
            ls = lc.to_state_dict()
            ld = ls.get("last_decision") or {}
            mult = ld.get("leverage_multiplier")
            if mult is not None:
                parts.append(f"杠杆 {mult}x")
        return "🧭 动态路由：" + " ｜ ".join(parts) if parts else None

    def _build_regime_view(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        """构建面向中文用户的 v3.2 动态路由与杠杆控制面板。"""
        is_multi = self._is_multi_account(runner)
        target = self._resolve_supervisor(runner) if is_multi else runner
        if target is None:
            target = runner
        v32_lines = self._v32_status_lines(target)
        if not v32_lines:
            return (
                "ℹ️ 当前未启用 v3.2 动态路由，不影响当前单策略正常运行。",
                {
                    "inline_keyboard": [
                        [
                            {"text": "📊 账号状态", "callback_data": "menu:status"},
                            {"text": "📱 主菜单", "callback_data": "menu:home"},
                        ]
                    ]
                },
            )
        rb = getattr(target, "regime_bridge", None)
        ov_val = "AUTO"
        if rb is not None and hasattr(rb, "status_summary"):
            ov_val = str(rb.status_summary().get("manual_override") or "AUTO").upper()
        toggle_route_btn = (
            {"text": "▶️ 恢复自动路由", "callback_data": "action:auto_route"}
            if ov_val != "AUTO"
            else {"text": "🛑 停止开新仓 (平滑退出)", "callback_data": "action:drain"}
        )
        text = (
            "🧭 动态路由与杠杆控制面板\n\n"
            + "\n".join(v32_lines)
            + "\n\n💡 说明：「停止开新仓」严守不强平原则，已有持仓保留原止盈止损平滑离场。"
        )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🔄 刷新路由", "callback_data": "menu:regime"},
                    toggle_route_btn,
                ],
                [
                    {"text": "📈 实时仓位", "callback_data": "menu:live_positions"},
                    {"text": "📊 账号状态", "callback_data": "menu:status"},
                ],
                [{"text": "📱 主菜单", "callback_data": "menu:home"}],
            ]
        }
        return text, markup

    @classmethod
    def _format_status(cls, runner: Any) -> str:
        paused = cls._runner_paused(runner)
        records = cls._safe_list_non_terminal(runner)
        has_v32 = cls._has_v32_components(runner)
        cfg = getattr(runner, "config", None)
        mode_tag = ""
        if has_v32 and cfg is not None and hasattr(cfg, "shadow_mode"):
            mode_tag = " [SHADOW]" if bool(cfg.shadow_mode) else " [LIVE]"
        lines = [
            f"📊 exbot 状态{mode_tag}: {'PAUSED (已暂停)' if paused else 'RUNNING (运行中)'}",
            f"- 活跃/在途意图数: {len(records)}",
        ]
        if has_v32:
            lines.extend(cls._v32_status_lines(runner))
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
                    {"text": "🧪 模拟盘状态", "callback_data": "menu:paper"},
                    toggle_btn,
                ],
                [
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ],
            ]
        }
        return self._format_status(runner), markup

    @staticmethod
    def _format_paper_age(updated_ts_ms: Any, now_ms: Optional[int] = None) -> str:
        if updated_ts_ms is None:
            return "-"
        try:
            ts = int(updated_ts_ms)
        except (TypeError, ValueError):
            return "-"
        if ts <= 0:
            return "-"
        ref_ms = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        age_sec = max(0, (ref_ms - ts) // 1000)
        if age_sec < 60:
            return f"{age_sec}s前"
        if age_sec < 3600:
            return f"{age_sec // 60}m{age_sec % 60}s前"
        hours = age_sec // 3600
        mins = (age_sec % 3600) // 60
        if hours < 24:
            return f"{hours}h{mins}m前"
        days = hours // 24
        return f"{days}d{hours % 24}h前"

    @staticmethod
    def _fmt_paper_num(raw: Any, decimals: int = 2, *, signed: bool = False) -> str:
        try:
            val = Decimal(str(raw if raw not in (None, "") else "0"))
        except (InvalidOperation, ValueError, TypeError):
            return "-"
        # 显式指定舍入：f-string 的 Decimal 格式化沿用进程级 decimal context，
        # 任何测试或调用方改动 context.rounding 都会让同一数值渲染出不同结果
        # （例：3.505 在 HALF_EVEN 下是 3.50、HALF_UP 下是 3.51）。这里锁定行为。
        quantum = Decimal(1).scaleb(-decimals)
        try:
            rounded = val.quantize(quantum, rounding=ROUND_HALF_EVEN)
        except (InvalidOperation, ValueError):
            return "-"
        if signed:
            return f"{rounded:+,.{decimals}f}"
        return f"{rounded:,.{decimals}f}"

    def _collect_paper_summaries(
        self,
        runner: Any,
    ) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
        """纯只读采集模拟盘汇总：先读进程内 PaperBackend，再扫描 paper_state_dir（按 account_id 去重）。"""
        from .paper_backend import load_paper_state_summary

        summaries: List[Dict[str, Any]] = []
        errors: List[Tuple[str, str]] = []
        seen_accounts: set[str] = set()

        def _try_collect_runner(acct_runner: Any, fallback_aid: Optional[str] = None) -> None:
            if acct_runner is None:
                return
            backend = getattr(acct_runner, "backend", None)
            if not getattr(backend, "is_paper_backend", False):
                return
            summary_fn = getattr(backend, "status_summary", None)
            if not callable(summary_fn):
                return
            try:
                raw_sum = summary_fn()
            except Exception as exc:  # noqa: BLE001
                errors.append((str(fallback_aid or "in_process"), str(exc)))
                return
            if not isinstance(raw_sum, Mapping):
                return
            item = dict(raw_sum)
            aid = str(item.get("account_id") or fallback_aid or "default").strip()
            if aid in seen_accounts:
                return
            item["account_id"] = aid
            item["_source"] = "in_process"
            seen_accounts.add(aid)
            summaries.append(item)

        sup = self._resolve_supervisor(runner)
        if sup is not None and callable(getattr(sup, "list_account_ids", None)):
            for aid in sup.list_account_ids():
                ctx = sup.get_context(aid) if callable(getattr(sup, "get_context", None)) else None
                _try_collect_runner(getattr(ctx, "runner", None) if ctx is not None else None, aid)

        if self.runners_by_account:
            for aid, acct_runner in self.runners_by_account.items():
                _try_collect_runner(acct_runner, aid)

        _try_collect_runner(runner, getattr(runner, "account_id", None))

        state_dir = self.paper_state_dir
        if state_dir.is_dir():
            for fp in sorted(state_dir.glob("paper_exchange_*.json")):
                try:
                    loaded = load_paper_state_summary(fp)
                except Exception as exc:  # noqa: BLE001
                    errors.append((fp.name, str(exc)))
                    continue
                if not isinstance(loaded, Mapping) or not loaded.get("exists"):
                    continue
                stem_aid = fp.stem[len("paper_exchange_"):] if fp.stem.startswith("paper_exchange_") else fp.stem
                aid = str(loaded.get("account_id") or stem_aid or "default").strip()
                if aid in seen_accounts:
                    continue
                item = dict(loaded)
                item["account_id"] = aid
                item["_source"] = "disk"
                seen_accounts.add(aid)
                summaries.append(item)

        return summaries, errors

    async def _probe_paper_health(self) -> Optional[Dict[str, Any]]:
        """非阻塞只读探测模拟盘服务健康端点（超时 2.0s，异常全隔离）。"""
        url = self.paper_health_url
        if not url:
            return None
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme.lower() not in ("http", "https"):
            logger.warning("模拟盘健康检查 URL 协议不受支持（仅允许 http/https）: %s", parsed.scheme)
            return {"online": False, "payload": {}, "error": f"unsupported scheme: {parsed.scheme}"}
        try:
            if self._health_fetch_fn is not None:
                try:
                    sig = inspect.signature(self._health_fetch_fn)
                    positional = [
                        p
                        for p in sig.parameters.values()
                        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    ]
                    has_varargs = any(
                        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
                    )
                    if has_varargs or len(positional) >= 2:
                        res = self._health_fetch_fn(url, 2.0)
                    else:
                        res = self._health_fetch_fn(url)
                except (TypeError, ValueError):
                    res = self._health_fetch_fn(url, 2.0)
                if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                    res = await res
                if isinstance(res, Mapping):
                    return {"online": True, "payload": dict(res), "error": None}
                return {"online": bool(res), "payload": {}, "error": None}

            def _sync_get() -> Dict[str, Any]:
                resp = _ORIG_REQUESTS_GET(url, timeout=2.0, allow_redirects=False)
                resp.raise_for_status()
                try:
                    body = resp.json()
                except Exception:  # noqa: BLE001
                    body = {}
                return body if isinstance(body, dict) else {}

            payload = await asyncio.to_thread(_sync_get)
            return {"online": True, "payload": payload, "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"online": False, "payload": {}, "error": str(exc)}

    @staticmethod
    def _extract_health_paper_equity(
        health: Optional[Mapping[str, Any]],
        account_id: str,
    ) -> Optional[str]:
        if not health or not health.get("online"):
            return None
        payload = health.get("payload")
        if not isinstance(payload, Mapping):
            return None
        if payload.get("paper_equity") not in (None, ""):
            return str(payload["paper_equity"])
        accounts = payload.get("accounts")
        if isinstance(accounts, Mapping):
            entry = accounts.get(account_id)
            if isinstance(entry, Mapping) and entry.get("paper_equity") not in (None, ""):
                return str(entry["paper_equity"])
        return None

    async def _build_paper_view_async(
        self,
        runner: Any,
        account_filter: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        summaries, errors = self._collect_paper_summaries(runner)
        health = await self._probe_paper_health()

        target_filter = str(account_filter or "").strip() or None
        if target_filter:
            cand_cb = f"menu:paper:{target_filter}"
            cb_refresh = cand_cb if len(cand_cb.encode("utf-8")) <= 64 else "menu:paper"
        else:
            cb_refresh = "menu:paper" 
        markup: Dict[str, Any] = {
            "inline_keyboard": [
                [
                    {"text": "🔄 刷新模拟盘", "callback_data": cb_refresh},
                    {"text": "📊 实盘状态", "callback_data": "menu:status"},
                ],
                [
                    {"text": "📱 主菜单", "callback_data": "menu:home"},
                ],
            ]
        }

        if target_filter:
            filtered = [
                s for s in summaries
                if str(s.get("account_id") or "").strip().lower() == target_filter.lower()
            ]
            if not filtered:
                avail = ", ".join(str(s.get("account_id") or "") for s in summaries) or "无"
                lines = [
                    f"🧪 模拟盘状态：未找到账号 `{target_filter}`",
                    f"- 扫描目录: {self.paper_state_dir}",
                    f"- 当前可用模拟盘账号: {avail}",
                ]
                if errors:
                    lines.append("\n⚠️ 读取异常文件:")
                    for fname, err in errors[:5]:
                        lines.append(f"  • {fname}: {err}")
                return _truncate_telegram_text("\n".join(lines)), markup
            summaries = filtered

        if not summaries:
            lines = [
                "🧪 模拟盘状态：当前未发现运行中或已持久化的模拟盘账号",
                f"- 扫描目录: {self.paper_state_dir}",
            ]
            if health is not None:
                h_badge = "🟢 在线" if health.get("online") else "🔴 离线"
                lines.append(f"- 服务探测: {h_badge}")
            lines.append(
                "- 启用方式: 在 configs/accounts.yaml 对应账号中配置 shadow_execution: paper 并启动守护进程。"
            )
            if errors:
                lines.append("\n⚠️ 读取异常文件（已跳过）:")
                for fname, err in errors[:5]:
                    lines.append(f"  • {fname}: {err}")
            return _truncate_telegram_text("\n".join(lines)), markup

        lines = [
            f"🧪 模拟盘状态 ({len(summaries)} 个账号)"
            if not target_filter
            else f"🧪 模拟盘状态 · {target_filter}"
        ]
        if health is not None:
            h_badge = "🟢 在线" if health.get("online") else "🔴 离线"
            top_eq = self._extract_health_paper_equity(health, str(summaries[0].get("account_id") or ""))
            eq_hint = f" (paper_equity={top_eq})" if top_eq is not None and len(summaries) == 1 else ""
            lines.append(f"- 服务状态: {h_badge}{eq_hint}")

        now_ms = int(time.time() * 1000)
        for s in summaries:
            aid = str(s.get("account_id") or "default")
            exchange = str(s.get("exchange") or "binance")
            mode_str = "Hedge" if bool(s.get("hedge_mode", False)) else "One-Way"
            quote = str(s.get("quote_currency") or "USDT")
            age_str = self._format_paper_age(s.get("updated_ts_ms"), now_ms=now_ms)

            header_parts = [f"🔹 {aid} ({exchange} · {mode_str})"]
            if health is not None:
                acct_h_badge = "🟢 在线" if health.get("online") else "🔴 离线"
                acct_eq = self._extract_health_paper_equity(health, aid)
                if acct_eq is not None and len(summaries) > 1:
                    header_parts.append(f"{acct_h_badge} eq={acct_eq}")
                else:
                    header_parts.append(acct_h_badge)
            header_parts.append(f"更新: {age_str}")
            lines.append("\n" + " | ".join(header_parts))

            init_eq_txt = self._fmt_paper_num(s.get("initial_equity"), 2)
            curr_eq_txt = self._fmt_paper_num(s.get("equity"), 2)
            ret_txt = self._fmt_paper_num(s.get("return_pct"), 2, signed=True)
            dd_txt = self._fmt_paper_num(s.get("max_drawdown_pct"), 2)
            lines.append(
                f"  • 净值: {init_eq_txt} → {curr_eq_txt} {quote} | 净收益: {ret_txt}% | 最大回撤: {dd_txt}%"
            )

            rpnl_txt = self._fmt_paper_num(s.get("realized_pnl"), 2, signed=True)
            upnl_txt = self._fmt_paper_num(s.get("unrealized_pnl"), 2, signed=True)
            fees_txt = self._fmt_paper_num(s.get("total_fees"), 4)
            funding_txt = self._fmt_paper_num(s.get("total_funding"), 4, signed=True)
            lines.append(
                f"  • 已实现盈亏: {rpnl_txt} | 浮动盈亏: {upnl_txt} | 手续费: {fees_txt} | 资金费: {funding_txt}"
            )

            positions = s.get("positions") or []
            if positions:
                lines.append(f"  • 持仓 ({len(positions)}):")
                for pos in positions[:10]:
                    if not isinstance(pos, Mapping):
                        continue
                    sym = str(pos.get("symbol") or "-")
                    raw_qty = _safe_decimal(pos.get("qty"))
                    side = str(
                        pos.get("side")
                        or ("long" if raw_qty > 0 else ("short" if raw_qty < 0 else "-"))
                    ).upper()
                    qty_disp = abs(raw_qty)
                    entry_px = pos.get("entry_price")
                    mark_px = pos.get("mark_price")
                    p_upnl = pos.get("unrealized_pnl")
                    entry_str = str(entry_px) if entry_px not in (None, "") else "-"
                    mark_str = str(mark_px) if mark_px not in (None, "") else "-"
                    upnl_str = (
                        self._fmt_paper_num(p_upnl, 2, signed=True)
                        if p_upnl not in (None, "")
                        else "-"
                    )
                    lines.append(
                        f"    - {sym} {side} qty={qty_disp} | entry={entry_str} | mark={mark_str} | uPnL={upnl_str}"
                    )
            else:
                lines.append("  • 持仓: 空仓 (0)")

            open_orders_cnt = int(s.get("open_orders_count") or 0)
            total_trades_cnt = int(s.get("total_trades") or 0)
            lines.append(
                f"  • 挂单数: {open_orders_cnt} | 累计成交: {total_trades_cnt} 笔"
            )

        if errors:
            lines.append("\n⚠️ 部分状态文件读取异常（已跳过）:")
            for fname, err in errors[:5]:
                lines.append(f"  • {fname}: {err}")

        return _truncate_telegram_text("\n".join(lines)), markup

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
                f"- 自动扫盘: {s_badge} | 最近={_cn_scan_status(s_info.get('last_status'))}"
            )
        guide = _SIGNAL_GUIDE_CN.get(str(strategy_name))
        if guide:
            lines.append("- 📖 信号解读:")
            lines.extend(f"    {g}" for g in guide)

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
        strategy_id: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        scanners = self._resolve_scanners(runner)
        if not scanners:
            reply = "ℹ️ 当前未挂载自动策略扫盘器（请以 --strategy 参数启动 exbot watch 或配置 strategies.yaml）。"
            markup = {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]}
            return reply, markup

        # 指定了具体策略：渲染该策略完整信号详情
        if strategy_id:
            found = self._find_scanner(runner, strategy_id)
            if found is None:
                return (
                    f"⚠️ 未找到策略: {strategy_id}",
                    {
                        "inline_keyboard": [
                            [
                                {"text": "📡 全部信号", "callback_data": "menu:signal"},
                                {"text": "🤖 策略管理", "callback_data": "menu:strategies"},
                            ]
                        ]
                    },
                )
            scanner, target_runner = found
            s_info = scanner.status_summary()
            snap = s_info.get("signal_snapshot")
            refresh_err: Optional[str] = None
            if (force_refresh or snap is None) and hasattr(scanner, "refresh_signal_snapshot"):
                try:
                    snap = await scanner.refresh_signal_snapshot(target_runner)
                    s_info = scanner.status_summary()
                except Exception as exc:  # noqa: BLE001
                    refresh_err = _redact_token(str(exc), self.config.bot_token)
            cfg = getattr(scanner, "config", None)
            acc_id = str(getattr(cfg, "account_id", "") or "")
            sid = str(getattr(cfg, "strategy_id", "") or strategy_id)
            sid_disp = _STRATEGY_FRIENDLY_CN.get(sid.upper(), sid)
            prefix = f"【{acc_id} / {sid_disp}】\n" if (acc_id or sid) else ""
            route_ctx = _scanner_regime_ctx(scanner, s_info)
            route_line = f"\n🧭 路由{route_ctx.lstrip('｜')}" if route_ctx else ""
            if snap is None:
                reply = (
                    f"{prefix}📡 策略信号状态 ({s_info.get('strategy_name')} @ {s_info.get('exec_timeframe')})\n"
                    "- 暂无已缓存的市场信号快照，请点击「实时刷新」拉取最新已收盘 K 线。"
                )
                if refresh_err:
                    reply += f"\n- 刷新失败: {refresh_err}"
                reply += route_line
            else:
                reply = prefix + self._format_signal_snapshot(snap, s_info=s_info)
                if refresh_err:
                    reply += f"\n⚠️ 本次实时刷新失败，显示上次缓存: {refresh_err}"
                reply += route_line
            enabled = bool(s_info.get("enabled"))
            markup = {
                "inline_keyboard": [
                    [
                        {"text": "🔄 实时刷新", "callback_data": self._encode_strategy_cb("sr", sid)},
                        {
                            "text": "⏸️ 停用该策略" if enabled else "▶️ 启用该策略",
                            "callback_data": self._encode_strategy_cb("st", sid),
                        },
                    ],
                    [
                        {"text": "↩️ 全部信号", "callback_data": "menu:signal"},
                        {"text": "🤖 策略管理", "callback_data": "menu:strategies"},
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ],
                ]
            }
            return reply, markup

        # 单策略保持原完整详情视图（100% 向后兼容）
        if len(scanners) == 1:
            scanner, target_runner = scanners[0]
            s_info = scanner.status_summary()
            any_enabled = bool(s_info.get("enabled"))
            snap = s_info.get("signal_snapshot")
            refresh_err = None
            if (force_refresh or snap is None) and hasattr(scanner, "refresh_signal_snapshot"):
                try:
                    snap = await scanner.refresh_signal_snapshot(target_runner)
                    s_info = scanner.status_summary()
                except Exception as exc:  # noqa: BLE001
                    refresh_err = _redact_token(str(exc), self.config.bot_token)
            if snap is None:
                reply = (
                    f"📡 策略信号状态 ({s_info.get('strategy_name')} @ {s_info.get('exec_timeframe')})\n"
                    "- 暂无已缓存的市场信号快照，请点击「实时刷新」拉取最新已收盘 K 线。"
                )
                if refresh_err:
                    reply += f"\n- 刷新失败: {refresh_err}"
            else:
                reply = self._format_signal_snapshot(snap, s_info=s_info)
                if refresh_err:
                    reply += f"\n⚠️ 本次实时刷新失败，显示上次缓存: {refresh_err}"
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

        # 多策略模式：紧凑摘要总览 + 单策略详情按钮，避免超 4096 字符导致发送失败
        lines = [f"📡 多策略信号总览 ({len(scanners)} 条策略):"]
        rows: List[List[Dict[str, str]]] = []
        btn_row: List[Dict[str, str]] = []
        for idx, (scanner, target_runner) in enumerate(scanners, 1):
            s_info = scanner.status_summary()
            snap = s_info.get("signal_snapshot")
            refresh_err = None
            if (force_refresh or snap is None) and hasattr(scanner, "refresh_signal_snapshot"):
                try:
                    snap = await scanner.refresh_signal_snapshot(target_runner)
                    s_info = scanner.status_summary()
                except Exception as exc:  # noqa: BLE001
                    refresh_err = _redact_token(str(exc), self.config.bot_token)
            cfg = getattr(scanner, "config", None)
            acc_id = str(getattr(cfg, "account_id", "") or "")
            sid = str(getattr(cfg, "strategy_id", "") or s_info.get("strategy_name") or f"s{idx}")
            s_badge = "🟢 ON" if s_info.get("enabled") else "⏸️ OFF"
            lines.append(
                f"\n{idx}. 【{acc_id + ' / ' if acc_id else ''}{sid}】 {s_badge} | {s_info.get('symbol')} @ {s_info.get('exec_timeframe')}"
            )
            if snap is not None:
                bar_bj = snap.get("bar_time_bj") or "-"
                summary_line = snap.get("summary_line") or "-"
                lines.append(f"  • K线: {bar_bj} | {summary_line}")
            else:
                lines.append(
                    f"  • 暂无快照 (最近={_cn_scan_status(s_info.get('last_status'))}){_scanner_regime_ctx(scanner, s_info)}"
                )
            if refresh_err:
                lines.append(f"  ⚠️ 刷新失败: {refresh_err[:120]}")
            btn_row.append(
                {
                    "text": f"📡 {sid[:14]}",
                    "callback_data": self._encode_strategy_cb("ss", sid),
                }
            )
            if len(btn_row) == 2:
                rows.append(btn_row)
                btn_row = []
        if btn_row:
            rows.append(btn_row)

        rows.append(
            [
                {"text": "🔄 全部刷新", "callback_data": "action:refresh_signal"},
                {"text": "🤖 策略管理", "callback_data": "menu:strategies"},
            ]
        )
        rows.append(
            [
                {"text": "📊 状态概览", "callback_data": "menu:status"},
                {"text": "📱 主菜单", "callback_data": "menu:home"},
            ]
        )
        return "\n".join(lines), {"inline_keyboard": rows}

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

            env_tag = self._detect_env_tag(ctx, acct_runner)
            lines.append(f"\n🔹 {aid} {env_tag} | 余额: {bal_txt}")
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
                    if str(rec.status) in ("active", "closing", "entering"):
                        rows.append(
                            [
                                {
                                    "text": f"🔎 详情/平仓 {aid}: {rec.intent_id[:14]}",
                                    "callback_data": self._encode_intent_cb("iv", rec.intent_id),
                                }
                            ]
                        )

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
                        "text": f"🔎 详情/平仓 {sym.split('/')[0]} ({rec.intent_id})",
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
        acc_id, ctx, acct_runner, rec = self._resolve_intent_owner(runner, intent_id)
        if rec is None:
            return (
                f"⚠️ 未找到意图: {intent_id}",
                {"inline_keyboard": [[{"text": "↩️ 返回列表", "callback_data": "menu:positions"}]]},
            )
        tps = ", ".join(f"{tp.price}({tp.ratio})" for tp in rec.intent.take_profits) or "-"
        lines = [f"🔎 意图详情: {rec.intent_id}"]
        if self._is_multi_account(runner) and acc_id:
            env_tag = self._detect_env_tag(ctx, acct_runner)
            lines.append(f"- 归属账号: {acc_id} {env_tag}")
        lines.extend(
            [
                f"- 标的/方向: {rec.intent.symbol} {rec.intent.direction}",
                f"- 模式/状态: {'DRY-RUN' if rec.dry_run else 'LIVE'} · {rec.status}",
                f"- 数量: {rec.filled_qty} / {rec.suggested_qty} (杠杆 {rec.effective_leverage}x)",
                f"- 入场价: {rec.avg_entry_price or rec.intent.entry_price or '-'}",
                f"- 止损/止盈: SL={rec.intent.stop_loss} | TP=[{tps}]",
                f"- 订单ID: entry={rec.entry_order_id or '-'} | sl={rec.stop_order_id or '-'}",
                f"- 已实现盈亏: {_format_pnl_value(rec.realized_pnl)}",
            ]
        )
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
        _acc_id, _ctx, owner_runner, rec = self._resolve_intent_owner(runner, intent_id)
        if rec is None:
            return self._build_intent_detail_view(runner, intent_id)

        positions, prices, _ = await self._fetch_live_positions_and_prices(
            owner_runner or runner,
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

    async def _build_multi_pnl_view_async(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        all_ids = self._list_account_ids(runner)
        stats = self._calc_multi_pnl_stats(runner)
        lines = [
            "💰 多账号盈亏与风控概览",
            f"- 全部账号累计已实现盈亏: {_format_pnl_value(stats['total_realized_pnl'])} USDT",
            f"- 意图汇总: 总计 {stats['total_intents']} | 在途 {stats['active_intents']} | 已平仓 {stats['closed_intents']} (胜 {stats['win_intents']} / 负 {stats['loss_intents']})",
        ]
        total_upnl = Decimal("0")
        has_upnl = False
        per_acc_lines: List[str] = []
        for aid in all_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            env_tag = self._detect_env_tag(ctx, acct_runner)
            recs = self._account_non_terminal_intents(runner, aid, ctx, acct_runner)
            active_recs = [
                r
                for r in recs
                if str(r.status) in ("active", "closing")
                or (str(r.status) == "entering" and _safe_decimal(r.filled_qty) > Decimal("0"))
            ]
            positions, prices, _ = await self._fetch_live_positions_and_prices(
                acct_runner,
                extra_symbols=[str(r.intent.symbol) for r in active_recs],
            )
            acc_upnl = Decimal("0")
            acc_has_upnl = False
            for pos in positions:
                raw_u = getattr(pos, "unrealized_pnl", None)
                if raw_u is not None:
                    acc_upnl += _safe_decimal(raw_u)
                    acc_has_upnl = True
                else:
                    sym = str(getattr(pos, "symbol", ""))
                    mp = _safe_decimal(getattr(pos, "mark_price", 0)) or prices.get(sym, Decimal("0"))
                    ep = _safe_decimal(getattr(pos, "entry_price", 0))
                    qty = _safe_decimal(getattr(pos, "contracts", 0))
                    csize = _safe_decimal(getattr(pos, "contract_size", 1)) or Decimal("1")
                    if mp > Decimal("0") and ep > Decimal("0") and qty > Decimal("0"):
                        acc_upnl += _signed_pnl(str(getattr(pos, "side", "net")), ep, mp, qty, csize)
                        acc_has_upnl = True
            if acc_has_upnl:
                total_upnl += acc_upnl
                has_upnl = True
            upnl_txt = f" | 浮盈 {_format_pnl_value(acc_upnl)}" if acc_has_upnl else ""
            per_acc_lines.append(
                f"  • {aid} {env_tag} | 在途 {len(recs)} | 持仓 {len(positions)}{upnl_txt}"
            )
        if has_upnl:
            lines.insert(2, f"- 全部账号当前浮动盈亏: {_format_pnl_value(total_upnl)} USDT")
        if per_acc_lines:
            lines.append("\n🔹 分账号明细:")
            lines.extend(per_acc_lines)
        sup = self._resolve_supervisor(runner)
        prg = getattr(sup, "portfolio_risk_guard", None) if sup is not None else None
        if prg is not None:
            pol = getattr(prg, "policy", None)
            lines.extend(
                [
                    "\n🛡️ 组合级风控:",
                    f"- 全组合最大同时持仓: {getattr(pol, 'max_total_open_positions', '-')}",
                    f"- 全组合单日最大亏损: {getattr(pol, 'max_total_daily_loss_quote', '-')}",
                    f"- kill_switch={getattr(prg, 'kill_switch_active', False)}",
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
        if self._is_multi_account(runner):
            return await self._build_multi_pnl_view_async(runner)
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

    def _build_data_status_view(self, runner: Any) -> Tuple[str, Dict[str, Any]]:
        dc_runner = self._resolve_data_collector_runner(runner)
        collector = getattr(dc_runner, "data_collector", None) if dc_runner is not None else None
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
            "🤖 exbot 控制指令与菜单说明（日常直接点底部按钮即可）\n\n"
            "【常用查看】\n"
            "• /menu — 打开主控菜单\n"
            "• /livepos — 查看实时持仓、浮盈亏与余额\n"
            "• /status [账号] — 查看各账号状态与止盈止损\n"
            "• /paper [账号] — 查看模拟盘状态、净值与持仓\n"
            "• /pnl — 查看累计盈亏与风控配额\n"
            "• /positions [账号] — 查看与管理在途订单\n\n"
            "【动态路由与策略控制】\n"
            "• /regime — 查看 HMM 行情状态、动态杠杆与子账本\n"
            "• /drain — 平滑停止开新仓（保留原止盈止损离场）\n"
            "• /auto_route — 恢复 HMM 自动切换路由\n"
            "• /strategies — 查看并独立开关各策略\n"
            "• /signal [策略] — 查看最新信号进度与触发条件\n\n"
            "【运维与应急】\n"
            "• /reconcile — 立即执行持仓与挂单对账\n"
            "• /pause [账号] / /resume [账号] — 暂停或恢复运行\n"
            "• /panic [账号|all] — 紧急全撤/强平（需二次确认）\n"
            "• /datastatus / /collect — 查看或触发数据归集"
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

    async def _run_multi_reconcile_view(
        self,
        runner: Any,
        account_filter: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        all_ids = self._list_account_ids(runner)
        if account_filter:
            if account_filter not in all_ids:
                return (
                    f"⚠️ 未找到账号: {account_filter}（已注册: {', '.join(all_ids) or '无'}）",
                    {"inline_keyboard": [[{"text": "🔍 全部对账", "callback_data": "menu:reconcile"}]]},
                )
            target_ids = [account_filter]
        else:
            target_ids = all_ids
        if not target_ids:
            return (
                "⚠️ 当前未注册任何账号，无法执行对账。",
                {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]},
            )

        @asynccontextmanager
        async def _noop_lock() -> Any:
            yield

        any_issues = False
        lines: List[str] = []
        for aid in target_ids:
            ctx, acct_runner = self._get_account_ctx_and_runner(runner, aid)
            env_tag = self._detect_env_tag(ctx, acct_runner)
            reconcile_fn = getattr(acct_runner, "reconcile_all", None)
            if not callable(reconcile_fn):
                lines.append(f"• {aid} {env_tag}: ⚠️ 不支持 reconcile_all")
                continue
            lock_cm = getattr(ctx, "op_lock", None) or _noop_lock()
            try:
                async with lock_cm:
                    kw: Dict[str, Any] = {}
                    prec = getattr(ctx, "precision_by_symbol", None) or getattr(
                        acct_runner, "_cached_precision_by_symbol", None
                    )
                    if isinstance(prec, Mapping) and prec:
                        kw["precision_by_symbol"] = dict(prec)
                    syms = getattr(ctx, "symbols", None) or getattr(
                        acct_runner, "_cached_symbols", None
                    )
                    if syms:
                        kw["symbols"] = list(syms)
                    if kw:
                        try:
                            summary = await reconcile_fn(**kw)
                        except TypeError:
                            summary = await reconcile_fn()
                    else:
                        summary = await reconcile_fn()
                if summary.has_issues:
                    any_issues = True
                badge = "⚠️ 异常" if summary.has_issues else "✅ 正常"
                lines.append(
                    f"• {aid} {env_tag}: {badge} | 检查={summary.checked_intents} "
                    f"更新={summary.reconciled_intents} 平仓={summary.closed_intents} "
                    f"| 缺SL={len(summary.missing_stop_losses)} 孤儿仓={len(summary.orphan_positions)} "
                    f"孤儿单={len(summary.orphan_orders)} 错误={len(summary.errors)}"
                )
            except Exception as exc:  # noqa: BLE001
                any_issues = True
                lines.append(f"• {aid} {env_tag}: 🚨 异常 ({_redact_token(str(exc), self.config.bot_token)})")

        scope_txt = account_filter or f"全部 {len(target_ids)} 个账号"
        header = f"🔍 多账号对账巡检完成 [{scope_txt}] ({'⚠️ 发现异常' if any_issues else '✅ 全部正常'})"
        cb_again = f"menu:reconcile:{account_filter}" if account_filter else "menu:reconcile"
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🔄 再次对账", "callback_data": cb_again},
                    {"text": "📊 状态概览", "callback_data": "menu:status"},
                ],
                [{"text": "📱 主菜单", "callback_data": "menu:home"}],
            ]
        }
        return header + "\n" + "\n".join(lines), markup

    async def _run_reconcile_view(
        self,
        runner: Any,
        account_filter: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        if self._is_multi_account(runner):
            return await self._run_multi_reconcile_view(runner, account_filter=account_filter)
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
        orphan_canceled = 0
        orphan_flattened = 0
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
            # P0-08 Exchange-Truth Sweep：清理完本地非终态意图后，全量清扫交易所孤儿挂单与残留仓位
            sweep_fn = getattr(runner, "exchange_truth_sweep", None)
            if callable(sweep_fn):
                try:
                    sweep_res = await sweep_fn(reason="telegram_panic")
                    if isinstance(sweep_res, Mapping):
                        orphan_canceled = int(sweep_res.get("orphan_canceled", 0) or 0)
                        orphan_flattened = int(sweep_res.get("orphan_flattened", 0) or 0)
                        for s_err in sweep_res.get("errors") or ():
                            errors.append(f"sweep: {s_err}")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("_execute_panic Exchange-Truth Sweep 异常: %s", exc)
                    errors.append(f"sweep: {exc}")
        lines = [
            "🛑 已执行紧急暂停与清理:",
            "- runner 状态: PAUSED",
            f"- 撤单关闭: {canceled} 笔 | 市价强平: {exited} 笔",
            f"- 交易所真值清扫: orphan_canceled={orphan_canceled} | orphan_flattened={orphan_flattened}",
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
            ok = await self.notifier.edit_message_text(
                chat_id,
                message_id,
                text,
                reply_markup=reply_markup,
            )
            if ok:
                return
        await self.notifier.send_text(
            text,
            chat_id=str(chat_id),
            reply_markup=reply_markup,
        )

    def _build_cancel_confirm_view(
        self, runner: Any, intent_id: str
    ) -> Tuple[str, Dict[str, Any]]:
        _acc_id, _ctx, _owner_runner, rec = self._resolve_intent_owner(runner, intent_id)
        if rec is None and (self._is_multi_account(runner) or getattr(runner, "store", None) is not None):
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
        _acc_id, _ctx, _owner_runner, rec = self._resolve_intent_owner(runner, intent_id)
        if rec is None and (self._is_multi_account(runner) or getattr(runner, "store", None) is not None):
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

        # P1-05 / P2-07 / AUD-SR-P0-05: 敏感指令同时校验 chat_id 与 from.id（当 allowed_user_ids 非空时强制要求）
        if cmd in (
            "/panic",
            "/exit",
            "/cancel",
            "/pause",
            "/resume",
            "/drain",
            "/auto_route",
            "/audit_ack",
            "/autoscan",
            "/collect",
        ):
            if not self.config.is_authorized(chat_id, user_id=user_id, require_user=True):
                return None

        is_multi = self._is_multi_account(runner)

        if cmd in ("/start", "/menu"):
            reply, markup = self.build_main_menu(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/strategies":
            reply, markup = self._build_strategies_view(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/audit":
            reply, markup = self._build_audit_view(runner, account_filter=arg or None)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/audit_ack":
            all_ids = self._list_account_ids(runner)
            ack_acc: Optional[str] = None
            ack_scope: Optional[str] = None
            rest_tokens: List[str] = []
            if len(parts) >= 2:
                cand = parts[1].strip()
                if cand.lower() == "all" or cand in all_ids:
                    ack_acc = cand
                    rest_tokens = [p.strip() for p in parts[2:] if p.strip()]
                elif len(all_ids) <= 1:
                    ack_acc = all_ids[0] if all_ids else None
                    rest_tokens = [p.strip() for p in parts[1:] if p.strip()]
                else:
                    ack_acc = cand
                    rest_tokens = [p.strip() for p in parts[2:] if p.strip()]
            note_tokens: List[str] = []
            for idx_tok, tok in enumerate(rest_tokens):
                if tok.lower().startswith("scope=") and ack_scope is None:
                    ack_scope = tok.split("=", 1)[1].strip() or None
                elif idx_tok == 0 and ack_scope is None and ("/" in tok or "::" in tok):
                    ack_scope = tok
                else:
                    note_tokens.append(tok)
            ack_note = " ".join(note_tokens).strip() or "telegram_ack"
            reply, markup = self._build_audit_ack_confirm_view(
                runner, account_id=ack_acc, operator_note=ack_note, scope=ack_scope
            )
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/pause":
            if is_multi:
                reply, markup = await self._pause_accounts_async(runner, account_id=arg or None)
                self._record_operator_audit(
                    runner,
                    user_id=user_id,
                    chat_id=chat_id,
                    command="/pause",
                    target=arg or "all",
                    result=reply,
                )
                await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
                return reply
            pause_locked_fn = getattr(runner, "pause_locked", None)
            if callable(pause_locked_fn):
                await pause_locked_fn(reason="telegram")
            else:
                runner.pause(reason="telegram")
            reply = "⏸️ 已手动暂停 exbot（停止轮询对账与新单提交）。发送 /resume 恢复。"
            self._record_operator_audit(
                runner,
                user_id=user_id,
                chat_id=chat_id,
                command="/pause",
                target="default",
                result=reply,
            )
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
            reply, markup = self._build_resume_confirm_view(runner, arg or None)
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
            reply, markup = await self._run_reconcile_view(runner, account_filter=arg or None)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/cancel":
            if not arg:
                reply, markup = (
                    self._build_multi_positions_view(runner)
                    if is_multi
                    else self._build_positions_view(runner)
                )
                reply = "请选择要撤单的意图，或发送 /cancel <intent_id>：\n" + reply
                await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
                return reply
            reply, markup = self._build_cancel_confirm_view(runner, arg)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/exit":
            if not arg:
                reply, markup = (
                    self._build_multi_positions_view(runner)
                    if is_multi
                    else self._build_positions_view(runner)
                )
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
            arg2 = parts[2].strip().lower() if len(parts) > 2 else ""
            low_arg = arg.lower()
            target_scanners = scanners
            toggle_op = ""
            if low_arg in ("on", "enable", "start"):
                toggle_op = "on"
            elif low_arg in ("off", "disable", "stop"):
                toggle_op = "off"
            elif arg:
                found = self._find_scanner(runner, arg)
                if found is None:
                    reply = f"⚠️ 未找到策略: {arg}"
                    markup = {"inline_keyboard": [[{"text": "🤖 策略管理", "callback_data": "menu:strategies"}]]}
                    await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
                    return reply
                target_scanners = [found]
                if arg2 in ("on", "enable", "start"):
                    toggle_op = "on"
                elif arg2 in ("off", "disable", "stop"):
                    toggle_op = "off"
            lines_scan: List[str] = []
            any_enabled = False
            for scanner, _ in target_scanners:
                if toggle_op == "on":
                    scanner.enable()
                elif toggle_op == "off":
                    scanner.disable()
                s_info = scanner.status_summary()
                if s_info.get("enabled"):
                    any_enabled = True
                s_badge = "🟢 ON" if s_info.get("enabled") else "⏸️ OFF"
                cfg = getattr(scanner, "config", None)
                acc_id = str(getattr(cfg, "account_id", "") or "")
                sid = str(getattr(cfg, "strategy_id", "") or "")
                prefix = f"[{acc_id}/{sid}] " if len(scanners) > 1 and (acc_id or sid) else ""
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
                            "text": "🤖 策略管理" if len(scanners) > 1 else ("⏸️ 关闭自动策略" if any_enabled else "🤖 开启自动策略"),
                            "callback_data": "menu:strategies" if len(scanners) > 1 else "action:toggle_scan",
                        },
                        {"text": "📱 主菜单", "callback_data": "menu:home"},
                    ]
                ]
            }
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/signal":
            reply, markup = await self._build_signal_view_async(
                runner, force_refresh=False, strategy_id=arg or None
            )
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/regime":
            reply, markup = self._build_regime_view(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd in ("/drain", "/auto_route"):
            is_drain = cmd == "/drain"
            cmd_tokens = [p.strip() for p in parts[1:] if p.strip()]
            target = self._resolve_supervisor(runner) if is_multi else runner
            method_name = "force_draining_all" if is_drain else "restore_auto_routing"
            method_fn = getattr(target, method_name, None) if target is not None else None
            if callable(method_fn):
                all_ids = set(self._list_account_ids(runner)) if is_multi else set()
                target_acc: Optional[str] = None
                target_sym: Optional[str] = None
                if len(cmd_tokens) >= 2:
                    target_acc = None if cmd_tokens[0].lower() == "all" else cmd_tokens[0]
                    target_sym = None if cmd_tokens[1].lower() == "all" else cmd_tokens[1]
                elif len(cmd_tokens) == 1:
                    tok = cmd_tokens[0]
                    if tok.lower() != "all":
                        if tok in all_ids:
                            target_acc = tok
                        else:
                            target_sym = tok
                call_kw: Dict[str, Any] = {"reason": "telegram"}
                try:
                    sig_m = inspect.signature(method_fn)
                    if target_acc is not None and "account_id" in sig_m.parameters:
                        call_kw["account_id"] = target_acc
                    if target_sym is not None and "symbol" in sig_m.parameters:
                        call_kw["symbol"] = target_sym
                except (TypeError, ValueError):
                    if target_acc is not None:
                        call_kw["account_id"] = target_acc
                    if target_sym is not None:
                        call_kw["symbol"] = target_sym
                res_op = method_fn(**call_kw)
                if int(res_op.get("bridges_updated") or 0) <= 0:
                    if target_acc is not None or target_sym is not None:
                        reply = (
                            f"⚠️ 未找到匹配的账号或标的（account={target_acc or 'all'}, "
                            f"symbol={target_sym or 'all'}），未执行 {cmd}。"
                        )
                    else:
                        reply = f"ℹ️ 当前未启用 v3.2 动态路由，无法执行 {cmd}（不影响当前单策略正常运行）。"
                elif is_drain:
                    reply = (
                        f"🛑 已切换至 FORCE_DRAINING（严守 Gate G5：停止新开仓，已持仓保留原生 TP/SL 平滑退出）。\n"
                        f"- lifecycles: {res_op.get('lifecycles') or {}}"
                    )
                else:
                    reply = (
                        f"▶️ 已恢复 HMM 自动状态路由 (AUTO)。\n"
                        f"- lifecycles: {res_op.get('lifecycles') or {}}"
                    )
            else:
                rbs_map = dict(getattr(runner, "regime_bridges", None) or {})
                rb = getattr(runner, "regime_bridge", None)
                if not rbs_map and rb is not None:
                    rbs_map = {getattr(rb, "symbol", "default"): rb}
                vl = getattr(runner, "virtual_ledger", None)
                if rbs_map:
                    from .regime_bridge import ManualRoutingOverride

                    target_sym = cmd_tokens[0] if cmd_tokens else None
                    if target_sym and target_sym.lower() == "all":
                        target_sym = None
                    if target_sym is not None and target_sym not in rbs_map:
                        available_syms = ", ".join(sorted(str(k) for k in rbs_map.keys()))
                        reply = f"⚠️ 未找到标的: {target_sym}（可用标的: {available_syms}），未执行 {cmd}。"
                    else:
                        targets = {target_sym: rbs_map[target_sym]} if target_sym is not None else rbs_map
                        ov_val = ManualRoutingOverride.FORCE_DRAINING if is_drain else ManualRoutingOverride.AUTO
                        all_lcs: Dict[str, Any] = {}
                        for sym_k, bridge_i in targets.items():
                            bridge_i.set_manual_override(ov_val, reason="telegram")
                            if vl is not None:
                                lcs_i = bridge_i.sync_lifecycles_to_ledger(vl, symbol=getattr(bridge_i, "symbol", sym_k))
                                all_lcs[sym_k] = {k: v.value for k, v in lcs_i.items()}
                        if is_drain:
                            reply = (
                                f"🛑 已切换至 FORCE_DRAINING（严守 Gate G5：停止新开仓，已持仓保留原生 TP/SL 平滑退出）。\n"
                                f"- lifecycles: {all_lcs}"
                            )
                        else:
                            reply = (
                                f"▶️ 已恢复 HMM 自动状态路由 (AUTO)。\n"
                                f"- lifecycles: {all_lcs}"
                            )
                else:
                    reply = f"ℹ️ 当前未启用 v3.2 动态路由，无法执行 {cmd}（不影响当前单策略正常运行）。"
            if is_drain:
                self._record_operator_audit(
                    runner,
                    user_id=user_id,
                    chat_id=chat_id,
                    command="/drain",
                    target=" ".join(cmd_tokens) or "all",
                    result=reply,
                )
            markup = {"inline_keyboard": [[{"text": "📊 状态概览", "callback_data": "menu:status"}]]}
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/datastatus":
            reply, markup = self._build_data_status_view(runner)
            await self.notifier.send_text(reply, chat_id=str(chat_id), reply_markup=markup)
            return reply
        if cmd == "/collect":
            dc_runner = self._resolve_data_collector_runner(runner)
            trigger_fn = getattr(dc_runner, "trigger_data_collection", None) if dc_runner is not None else None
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
        if cmd == "/paper":
            reply, markup = await self._build_paper_view_async(runner, account_filter=arg or None)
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
            "action:drain",
            "action:auto_route",
            "action:toggle_scan",
            "action:collect_now",
            "menu:panic_confirm",
        ) or data.startswith((
            "action:panic_exec:",
            "action:pause:",
            "action:resume:",
            "menu:panic_confirm:",
            "px:",
            "rc:",
            "ac:",
            "ica:",
            "icd:",
            "iea:",
            "ied:",
            "st:",
            "strat:all:",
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

        try:
            if data == "menu:home":
                reply, markup = self.build_main_menu(runner)
                cb_notice = "主菜单"
            elif data == "menu:regime":
                reply, markup = self._build_regime_view(runner)
                cb_notice = "路由状态已刷新"
            elif data == "action:drain":
                target = self._resolve_supervisor(runner) if is_multi else runner
                if target is not None and callable(getattr(target, "force_draining_all", None)):
                    res_d = target.force_draining_all(reason="telegram")
                    cb_notice = "🛑 已切换为只减不增" if int(res_d.get("bridges_updated") or 0) > 0 else "未启用动态路由"
                else:
                    rbs_map = dict(getattr(runner, "regime_bridges", None) or {})
                    rb = getattr(runner, "regime_bridge", None)
                    if not rbs_map and rb is not None:
                        rbs_map = {getattr(rb, "symbol", "default"): rb}
                    vl = getattr(runner, "virtual_ledger", None)
                    if rbs_map:
                        from .regime_bridge import ManualRoutingOverride

                        for sym_k, bridge_i in rbs_map.items():
                            bridge_i.set_manual_override(ManualRoutingOverride.FORCE_DRAINING, reason="telegram")
                            if vl is not None:
                                bridge_i.sync_lifecycles_to_ledger(vl, symbol=getattr(bridge_i, "symbol", sym_k))
                        cb_notice = "🛑 已切换为只减不增"
                    else:
                        cb_notice = "未启用动态路由"
                self._record_operator_audit(
                    runner,
                    user_id=user_id,
                    chat_id=chat_id,
                    command="/drain",
                    target="all",
                    result=cb_notice or "drain",
                )
                reply, markup = self._build_regime_view(runner)
            elif data == "action:auto_route":
                target = self._resolve_supervisor(runner) if is_multi else runner
                if target is not None and callable(getattr(target, "restore_auto_routing", None)):
                    res_a = target.restore_auto_routing(reason="telegram")
                    cb_notice = "▶️ 已恢复自动路由" if int(res_a.get("bridges_updated") or 0) > 0 else "未启用动态路由"
                else:
                    rbs_map = dict(getattr(runner, "regime_bridges", None) or {})
                    rb = getattr(runner, "regime_bridge", None)
                    if not rbs_map and rb is not None:
                        rbs_map = {getattr(rb, "symbol", "default"): rb}
                    vl = getattr(runner, "virtual_ledger", None)
                    if rbs_map:
                        from .regime_bridge import ManualRoutingOverride

                        for sym_k, bridge_i in rbs_map.items():
                            bridge_i.set_manual_override(ManualRoutingOverride.AUTO, reason="telegram")
                            if vl is not None:
                                bridge_i.sync_lifecycles_to_ledger(vl, symbol=getattr(bridge_i, "symbol", sym_k))
                        cb_notice = "▶️ 已恢复自动路由"
                    else:
                        cb_notice = "未启用动态路由"
                reply, markup = self._build_regime_view(runner)
            elif data == "menu:status":
                if is_multi:
                    reply, markup = await self._build_multi_status_view_async(runner)
                else:
                    reply, markup = self._build_status_view(runner)
                cb_notice = "状态已刷新"
            elif data == "menu:paper":
                reply, markup = await self._build_paper_view_async(runner)
                cb_notice = "模拟盘状态已刷新"
            elif data.startswith("menu:paper:"):
                acct_filter = data.split(":", 2)[2].strip() or None
                reply, markup = await self._build_paper_view_async(runner, account_filter=acct_filter)
                cb_notice = "模拟盘状态已刷新"
            elif data.startswith("menu:status:") and is_multi:
                acct_filter = data.split(":", 2)[2].strip() or None
                reply, markup = await self._build_multi_status_view_async(runner, account_filter=acct_filter)
                cb_notice = "状态已刷新"
            elif data == "menu:strategies":
                reply, markup = self._build_strategies_view(runner)
                cb_notice = "策略列表"
            elif data == "strat:all:on":
                for sc, _ in self._resolve_scanners(runner):
                    sc.enable()
                reply, markup = self._build_strategies_view(runner)
                cb_notice = "🤖 已开启全部策略"
            elif data == "strat:all:off":
                for sc, _ in self._resolve_scanners(runner):
                    sc.disable()
                reply, markup = self._build_strategies_view(runner)
                cb_notice = "⏸️ 已关闭全部策略"
            elif data.startswith("st:"):
                sid = self._resolve_strategy_cb(data[3:], runner)
                found = self._find_scanner(runner, sid)
                if found is not None:
                    sc, _ = found
                    if getattr(sc, "enabled", False):
                        sc.disable()
                        cb_notice = f"⏸️ 已停用 {sid[:20]}"
                    else:
                        sc.enable()
                        cb_notice = f"▶️ 已启用 {sid[:20]}"
                else:
                    cb_notice = "未找到该策略"
                reply, markup = self._build_strategies_view(runner)
            elif data.startswith("ss:"):
                sid = self._resolve_strategy_cb(data[3:], runner)
                reply, markup = await self._build_signal_view_async(
                    runner, force_refresh=False, strategy_id=sid
                )
                cb_notice = "策略信号"
            elif data.startswith("sr:"):
                sid = self._resolve_strategy_cb(data[3:], runner)
                reply, markup = await self._build_signal_view_async(
                    runner, force_refresh=True, strategy_id=sid
                )
                cb_notice = "信号已实时刷新"
            elif data == "menu:live_positions":
                reply, markup = await self._build_live_positions_view_async(runner)
                cb_notice = "实时仓位已刷新"
            elif data == "menu:positions":
                if is_multi:
                    reply, markup = self._build_multi_positions_view(runner, page=0)
                else:
                    reply, markup = self._build_positions_view(runner, page=0)
                cb_notice = "列表已刷新"
            elif data.startswith("menu:positions:"):
                try:
                    page = int(data.split(":", 2)[2])
                except (ValueError, IndexError):
                    page = 0
                if is_multi:
                    reply, markup = self._build_multi_positions_view(runner, page=page)
                else:
                    reply, markup = self._build_positions_view(runner, page=page)
                cb_notice = f"第 {page + 1} 页"
            elif data.startswith("menu:positions_acc:") and is_multi:
                rest = data.split(":", 2)[2]
                if ":" in rest:
                    acct_filter, raw_pg = rest.rsplit(":", 1)
                    try:
                        page = int(raw_pg)
                    except ValueError:
                        page = 0
                else:
                    acct_filter, page = rest, 0
                reply, markup = self._build_multi_positions_view(
                    runner, account_filter=acct_filter.strip() or None, page=page
                )
                cb_notice = "列表已刷新"
            elif data == "menu:pnl":
                reply, markup = await self._build_pnl_view_async(runner)
                cb_notice = "盈亏统计已刷新"
            elif data == "menu:reconcile":
                reply, markup = await self._run_reconcile_view(runner)
                cb_notice = "对账完成"
            elif data.startswith("menu:reconcile:") and is_multi:
                acct_filter = data.split(":", 2)[2].strip() or None
                reply, markup = await self._run_reconcile_view(runner, account_filter=acct_filter)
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
                dc_runner = self._resolve_data_collector_runner(runner)
                trigger_fn = getattr(dc_runner, "trigger_data_collection", None) if dc_runner is not None else None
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
            elif data == "menu:audit":
                reply, markup = self._build_audit_view(runner, account_filter=None)
                cb_notice = "已刷新自审状态"
            elif data.startswith("menu:audit:"):
                target = data.split(":", 2)[2].strip() or None
                reply, markup = self._build_audit_view(runner, account_filter=target)
                cb_notice = "已刷新自审状态"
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
                self._record_operator_audit(
                    runner,
                    user_id=user_id,
                    chat_id=chat_id,
                    command="/pause",
                    target="all" if is_multi else "default",
                    result="paused",
                )
                cb_notice = "⏸️ 已暂停运行"
            elif data.startswith("action:pause:") and is_multi:
                target = data.split(":", 2)[2].strip() or None
                reply, markup = await self._pause_accounts_async(runner, account_id=target)
                self._record_operator_audit(
                    runner,
                    user_id=user_id,
                    chat_id=chat_id,
                    command="/pause",
                    target=target or "all",
                    result="paused",
                )
                cb_notice = "⏸️ 已暂停运行"
            elif data == "action:resume":
                reply, markup = self._build_resume_confirm_view(runner, None)
                cb_notice = "请二次确认恢复"
            elif data.startswith("action:resume:") and is_multi:
                target = data.split(":", 2)[2].strip() or None
                reply, markup = self._build_resume_confirm_view(runner, target)
                cb_notice = "请二次确认恢复"
            elif data.startswith("rc:"):
                nonce_payload = self._consume_confirm_nonce("resume", data[3:])
                if nonce_payload is None:
                    reply = "⏰ 恢复确认已过期或无效，请重新发送 /resume。"
                    markup = {"inline_keyboard": [[{"text": "📊 状态概览", "callback_data": "menu:status"}]]}
                    cb_notice = "确认已过期"
                else:
                    target = nonce_payload.get("target")
                    if is_multi:
                        reply, markup = await self._resume_accounts_async(runner, account_id=target)
                    else:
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
                    self._record_operator_audit(
                        runner,
                        user_id=user_id,
                        chat_id=chat_id,
                        command="/resume",
                        target=target or ("all" if is_multi else "default"),
                        result=reply,
                    )
                    cb_notice = "▶️ 已恢复运行"
            elif data.startswith("ac:"):
                nonce_payload = self._consume_confirm_nonce("audit_ack", data[3:])
                if nonce_payload is None:
                    reply = "⏰ 自审解除确认已过期或无效，请重新发送 /audit_ack。"
                    markup = {"inline_keyboard": [[{"text": "🛡️ 自审状态", "callback_data": "menu:audit"}]]}
                    cb_notice = "确认已过期"
                else:
                    ack_acc = nonce_payload.get("account_id")
                    ack_note = str(nonce_payload.get("operator_note") or "telegram_ack")
                    ack_scope = nonce_payload.get("scope")
                    reply, markup = await self._ack_audit_accounts_async(
                        runner,
                        account_id=ack_acc,
                        operator_note=ack_note,
                        scope=ack_scope,
                    )
                    self._record_operator_audit(
                        runner,
                        user_id=user_id,
                        chat_id=chat_id,
                        command="/audit_ack",
                        target=f"{ack_acc or 'all'}:{ack_scope or 'global'}",
                        result=reply,
                    )
                    cb_notice = "🔓 已解除自审保护"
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
                self._record_operator_audit(
                    runner,
                    user_id=user_id,
                    chat_id=chat_id,
                    command="/panic",
                    target="all" if is_multi else "default",
                    result=reply,
                )
                cb_notice = "🛑 已执行紧急清理"
            elif data.startswith("action:panic_exec:") and is_multi:
                target = data.split(":", 2)[2].strip() or "all"
                reply, markup = await self._execute_multi_panic_async(runner, target)
                self._record_operator_audit(
                    runner,
                    user_id=user_id,
                    chat_id=chat_id,
                    command="/panic",
                    target=target,
                    result=reply,
                )
                cb_notice = "🛑 已执行紧急清理"
            elif data.startswith("px:") and is_multi:
                target = self._resolve_intent_cb(data[3:], runner)
                reply, markup = await self._execute_multi_panic_async(runner, target)
                self._record_operator_audit(
                    runner,
                    user_id=user_id,
                    chat_id=chat_id,
                    command="/panic",
                    target=target,
                    result=reply,
                )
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
                _acc_id, owner_ctx, owner_runner, _rec = self._resolve_intent_owner(runner, intent_id)
                try:
                    if owner_runner is None or not callable(getattr(owner_runner, "cancel_intent", None)):
                        raise RuntimeError(f"未找到意图 {intent_id} 对应的执行器")
                    op_lock = getattr(owner_ctx, "op_lock", None)
                    if op_lock is not None:
                        async with op_lock:
                            rec = await owner_runner.cancel_intent(intent_id)
                    else:
                        rec = await owner_runner.cancel_intent(intent_id)
                    reply = f"❎ 已撤单关闭意图: {rec.intent_id} (status={rec.status})"
                    self._record_operator_audit(
                        owner_runner,
                        user_id=user_id,
                        chat_id=chat_id,
                        command="/cancel",
                        target=intent_id,
                        result=reply,
                    )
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
                _acc_id, owner_ctx, owner_runner, _rec = self._resolve_intent_owner(runner, intent_id)
                try:
                    if owner_runner is None or not callable(getattr(owner_runner, "force_exit_intent", None)):
                        raise RuntimeError(f"未找到意图 {intent_id} 对应的执行器")
                    op_lock = getattr(owner_ctx, "op_lock", None)
                    if op_lock is not None:
                        async with op_lock:
                            rec = await owner_runner.force_exit_intent(
                                intent_id,
                                reason="telegram_manual_exit",
                                emergency=False,
                            )
                    else:
                        rec = await owner_runner.force_exit_intent(
                            intent_id,
                            reason="telegram_manual_exit",
                            emergency=False,
                        )
                    reply = (
                        f"🏁 已限价平仓意图: {rec.intent_id} "
                        f"(status={rec.status}, pnl={_format_pnl_value(rec.realized_pnl)})"
                    )
                    self._record_operator_audit(
                        owner_runner,
                        user_id=user_id,
                        chat_id=chat_id,
                        command="/exit",
                        target=intent_id,
                        result=reply,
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
        except Exception as exc:  # noqa: BLE001
            err_txt = _redact_token(str(exc), self.config.bot_token)
            logger.warning("Telegram 回调处理异常 (%s): %s", data, err_txt)
            cb_notice = "操作异常"
            reply = f"🚨 菜单交互异常: {err_txt}"
            markup = {"inline_keyboard": [[{"text": "📱 主菜单", "callback_data": "menu:home"}]]}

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
                    try:
                        await self.handle_callback(
                            runner,
                            cb_chat_id,
                            cb_msg_id,
                            cb_data,
                            callback_query_id=cb_id or None,
                            user_id=cb_user_id,
                        )
                        processed += 1
                    except Exception as exc:  # noqa: BLE001
                        self.last_error = _redact_token(str(exc), self.config.bot_token)
                        logger.warning("Telegram 处理回调异常: %s", self.last_error)
                        if cb_id:
                            await self.notifier.answer_callback_query(cb_id, text="操作异常")
                continue

            msg = upd.get("message")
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
            try:
                res = await self.handle_command(runner, chat["id"], text, user_id=msg_user_id)
                if res is not None:
                    processed += 1
            except Exception as exc:  # noqa: BLE001
                self.last_error = _redact_token(str(exc), self.config.bot_token)
                logger.warning("Telegram 处理指令异常: %s", self.last_error)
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
            try:
                await self.sync_menu()
            except Exception as exc:  # noqa: BLE001
                self.last_error = _redact_token(str(exc), self.config.bot_token)
                logger.warning(
                    "Telegram 启动同步菜单 sync_menu 失败（已隔离，继续轮询）: %s",
                    self.last_error,
                )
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
