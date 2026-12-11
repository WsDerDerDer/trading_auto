# -*- coding: utf-8 -*-
"""对账与持仓漂移检测辅助模块（P2-02）。

从 ``runner.py`` 拆分而来，封装纯函数/无副作用的对账计算：
* :class:`ReconcileSummary` 对账摘要数据类；
* :func:`compute_expected_positions` 本地活跃意图聚合预期持仓；
* :func:`detect_position_drifts` 交易所实际持仓与本地预期三元组 ``(symbol, side, qty)`` 漂移比对；
* :func:`detect_orphan_orders` 未知孤儿挂单识别；
* :func:`calc_realized_pnl` 已实现盈亏计算（含 ``contract_size`` 折算）。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from exexec.models import ZERO, MarketPrecision

from .intent import IntentStatus, TradeDirection
from .planner import default_precision_for_symbol
from .store import IntentRecord

__all__ = [
    "ReconcileSummary",
    "compute_expected_positions",
    "detect_position_drifts",
    "detect_orphan_orders",
    "calc_realized_pnl",
]

ONE = Decimal("1")


@dataclass(frozen=True)
class ReconcileSummary:
    """启动/全局对账结果摘要。"""

    checked_intents: int
    reconciled_intents: int
    closed_intents: int
    missing_stop_losses: Tuple[Dict[str, Any], ...] = ()
    orphan_positions: Tuple[Dict[str, Any], ...] = ()
    orphan_orders: Tuple[Dict[str, Any], ...] = ()
    auto_exited_intents: Tuple[Dict[str, Any], ...] = ()
    errors: Tuple[Dict[str, Any], ...] = ()

    @property
    def has_issues(self) -> bool:
        return bool(
            self.missing_stop_losses
            or self.orphan_positions
            or self.orphan_orders
            or self.errors
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checked_intents": self.checked_intents,
            "reconciled_intents": self.reconciled_intents,
            "closed_intents": self.closed_intents,
            "has_issues": self.has_issues,
            "missing_stop_losses": list(self.missing_stop_losses),
            "orphan_positions": list(self.orphan_positions),
            "orphan_orders": list(self.orphan_orders),
            "auto_exited_intents": list(self.auto_exited_intents),
            "errors": list(self.errors),
        }


def compute_expected_positions(
    active_records: Sequence[IntentRecord],
) -> Dict[Tuple[str, str], Decimal]:
    """按 ``(symbol, side)`` 聚合本地非终态意图的预期净持仓量。"""
    expected: Dict[Tuple[str, str], Decimal] = {}
    for rec in active_records:
        has_exp = rec.status in (IntentStatus.ACTIVE, IntentStatus.CLOSING) or (
            rec.status == IntentStatus.ENTERING and Decimal(rec.filled_qty) > ZERO
        )
        if not has_exp:
            continue
        closed_qty = Decimal(getattr(rec, "closed_qty", "0") or "0")
        exp_qty = max(ZERO, Decimal(rec.filled_qty) - closed_qty)
        if exp_qty <= ZERO:
            continue
        exp_side = "long" if rec.intent.direction == TradeDirection.LONG else "short"
        key = (rec.intent.symbol, exp_side)
        expected[key] = expected.get(key, ZERO) + exp_qty
    return expected


def detect_position_drifts(
    positions: Sequence[Any],
    expected_qty_by_key: Mapping[Tuple[str, str], Decimal],
    *,
    precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
    default_precision: Optional[MarketPrecision] = None,
) -> List[Dict[str, Any]]:
    """对比交易所实际持仓与本地预期持仓（双向并集），返回孤儿仓位、数量漂移及缺失仓位明细列表。"""
    drifts: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, str]] = set()
    for pos in positions:
        actual_qty = abs(pos.contracts)
        if actual_qty <= ZERO:
            continue
        pos_side = str(pos.side or "").lower().strip()
        if not pos_side:
            pos_side = "long" if pos.contracts > ZERO else "short"
        key = (pos.symbol, pos_side)
        seen_keys.add(key)
        expected_qty = expected_qty_by_key.get(key, ZERO)
        prec_for_sym = (
            (precision_by_symbol or {}).get(pos.symbol)
            or default_precision
            or default_precision_for_symbol(pos.symbol)
        )
        qty_tol = prec_for_sym.amount_step if prec_for_sym is not None else Decimal("0.0001")
        drift = actual_qty - expected_qty
        if expected_qty <= ZERO or abs(drift) > qty_tol:
            reason_str = (
                "untracked_position" if expected_qty <= ZERO else "position_qty_drift"
            )
            drift_direction = "surplus" if drift > ZERO else "shortfall"
            severity = "warning" if drift_direction == "surplus" else "blocking"
            drifts.append(
                {
                    "symbol": pos.symbol,
                    "side": pos_side,
                    "contracts": str(pos.contracts),
                    "expected_contracts": str(expected_qty),
                    "drift": str(drift),
                    "drift_direction": drift_direction,
                    "severity": severity,
                    "reason": reason_str,
                    "entry_price": str(pos.entry_price)
                    if pos.entry_price is not None
                    else None,
                }
            )
    # AUD-RN-P1-02: 检查本地预期有持仓但交易所实际持仓为 0 的缺失仓位漂移
    for (sym, exp_side), expected_qty in expected_qty_by_key.items():
        if (sym, exp_side) in seen_keys:
            continue
        if expected_qty <= ZERO:
            continue
        prec_for_sym = (
            (precision_by_symbol or {}).get(sym)
            or default_precision
            or default_precision_for_symbol(sym)
        )
        qty_tol = prec_for_sym.amount_step if prec_for_sym is not None else Decimal("0.0001")
        if expected_qty > qty_tol:
            drifts.append(
                {
                    "symbol": sym,
                    "side": exp_side,
                    "contracts": "0",
                    "expected_contracts": str(expected_qty),
                    "drift": str(-expected_qty),
                    "drift_direction": "shortfall",
                    "severity": "blocking",
                    "reason": "missing_exchange_position",
                    "entry_price": None,
                }
            )
    return drifts


def detect_orphan_orders(
    open_orders: Sequence[Any],
    known_ids: Set[str],
    symbol: str,
) -> List[Dict[str, Any]]:
    """识别不属于任何本地活跃意图的孤儿挂单。"""
    orphans: List[Dict[str, Any]] = []
    for order in open_orders:
        if order.id not in known_ids:
            orphans.append(
                {
                    "symbol": symbol,
                    "order_id": order.id,
                    "client_id": order.client_id,
                    "side": str(order.side),
                    "amount": str(order.amount),
                    "price": str(order.price) if order.price is not None else None,
                }
            )
    return orphans


def calc_realized_pnl(
    direction: TradeDirection,
    avg_entry: Decimal,
    exit_price: Decimal,
    qty: Decimal,
    contract_size: Decimal = ONE,
) -> Decimal:
    """按方向与合约面值计算已实现盈亏。"""
    cs = contract_size if contract_size and contract_size > ZERO else ONE
    if direction == TradeDirection.LONG:
        return (exit_price - avg_entry) * qty * cs
    return (avg_entry - exit_price) * qty * cs
