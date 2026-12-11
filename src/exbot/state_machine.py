# -*- coding: utf-8 -*-
"""TradeIntent 显式状态转移矩阵（P2-02）。

集中声明允许的生命周期状态迁移，防止终态回滚或非法跳转。
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Optional

from .intent import IntentStatus

__all__ = [
    "ALLOWED_TRANSITIONS",
    "ACTIVE_STATUSES",
    "TERMINAL_STATUSES",
    "InvalidTransitionError",
    "can_transition",
    "assert_transition",
    "is_terminal",
    "is_active",
]


class InvalidTransitionError(ValueError):
    """非法意图状态转移异常。"""


#: 终态集合：进入后禁止再迁移到其它状态。
TERMINAL_STATUSES: FrozenSet[IntentStatus] = frozenset(
    {
        IntentStatus.CLOSED,
        IntentStatus.REJECTED,
        IntentStatus.EXPIRED,
    }
)

#: 活跃在途状态集合（计入持仓配额）。
ACTIVE_STATUSES: FrozenSet[IntentStatus] = frozenset(
    {
        IntentStatus.ENTERING,
        IntentStatus.ACTIVE,
        IntentStatus.CLOSING,
    }
)

#: 显式状态转移矩阵：prev_status -> 允许迁移到的 next_status 集合。
ALLOWED_TRANSITIONS: Dict[IntentStatus, FrozenSet[IntentStatus]] = {
    IntentStatus.PENDING: frozenset(
        {
            IntentStatus.VALIDATED,
            IntentStatus.ENTERING,
            IntentStatus.REJECTED,
            IntentStatus.EXPIRED,
        }
    ),
    IntentStatus.VALIDATED: frozenset(
        {
            IntentStatus.ENTERING,
            IntentStatus.REJECTED,
            IntentStatus.EXPIRED,
        }
    ),
    IntentStatus.ENTERING: frozenset(
        {
            IntentStatus.ACTIVE,
            IntentStatus.PAUSED,
            IntentStatus.CLOSING,
            IntentStatus.CLOSED,
            IntentStatus.EXPIRED,
            IntentStatus.REJECTED,
        }
    ),
    IntentStatus.ACTIVE: frozenset(
        {
            IntentStatus.PAUSED,
            IntentStatus.CLOSING,
            IntentStatus.CLOSED,
        }
    ),
    IntentStatus.PAUSED: frozenset(
        {
            IntentStatus.ENTERING,
            IntentStatus.ACTIVE,
            IntentStatus.CLOSING,
            IntentStatus.CLOSED,
        }
    ),
    IntentStatus.CLOSING: frozenset(
        {
            IntentStatus.ACTIVE,
            IntentStatus.CLOSED,
        }
    ),
    IntentStatus.CLOSED: frozenset(),
    IntentStatus.REJECTED: frozenset(),
    IntentStatus.EXPIRED: frozenset(),
}


def is_terminal(status: IntentStatus) -> bool:
    """判断状态是否为终态。"""
    return status in TERMINAL_STATUSES


def is_active(status: IntentStatus) -> bool:
    """判断状态是否为活跃在途状态。"""
    return status in ACTIVE_STATUSES


def can_transition(
    prev: IntentStatus,
    nxt: IntentStatus,
    *,
    allow_self: bool = False,
) -> bool:
    """判断从 ``prev`` 迁移到 ``nxt`` 是否合法。"""
    if allow_self and prev == nxt:
        return True
    return nxt in ALLOWED_TRANSITIONS.get(prev, frozenset())


def assert_transition(
    prev: IntentStatus,
    nxt: IntentStatus,
    *,
    allow_self: bool = False,
    intent_id: Optional[str] = None,
) -> None:
    """校验状态转移合法性；非法时抛出 :class:`InvalidTransitionError`。"""
    if can_transition(prev, nxt, allow_self=allow_self):
        return
    prefix = f"[{intent_id}] " if intent_id else ""
    allowed = sorted(str(s) for s in ALLOWED_TRANSITIONS.get(prev, frozenset()))
    raise InvalidTransitionError(
        f"{prefix}非法状态转移: {prev} -> {nxt}（允许目标: {allowed}）"
    )
