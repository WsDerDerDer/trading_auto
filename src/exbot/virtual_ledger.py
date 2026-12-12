# -*- coding: utf-8 -*-
"""v3.2/v4.0 Persistent Virtual Sub-Ledger for Single-Account Multi-Symbol Multi-Strategy Live Execution.

Maintains independent virtual positions, native TP/SL prices, lifecycles (Gate G5),
and exchange order IDs for arbitrary strategies across one or multiple symbols sharing
a single exchange margin account, with atomic JSON persistence
(``tempfile -> flush + fsync -> os.replace``) and Hedge-Mode / One-Way-Mode reconciliation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Iterable, Iterator, List, Literal, Mapping, Optional, Sequence, Tuple, Union

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from exexec.models import ZERO, Position, to_decimal
from routing.types import ALL_STRATEGY_IDS, StrategyLifecycle

from .asset_profile import symbol_to_slug
from .intent import TradeDirection

logger = logging.getLogger(__name__)

__all__ = [
    "LegOwnershipStatus",
    "LegReconcileDetail",
    "VirtualStrategyPosition",
    "VirtualReconcileReport",
    "PersistentVirtualLedger",
    "compute_reconcile_tolerance",
    "compute_safe_close_qty",
    "make_ledger_key",
    "split_ledger_key",
    "migrate_legacy_v32_state_if_needed",
]


def _dec(val: Any, default: Decimal = ZERO) -> Decimal:
    if val is None or val == "":
        return default
    d = to_decimal(val)
    return d if d is not None else default


def _opt_dec(val: Any) -> Optional[Decimal]:
    if val is None or val == "":
        return None
    return to_decimal(val)


def make_ledger_key(symbol: str, strategy_id: str) -> str:
    """Build composite multi-symbol ledger key ``<symbol>::<strategy_id>``."""
    return f"{str(symbol).strip()}::{str(strategy_id).strip()}"


def split_ledger_key(key: str, default_symbol: str = "SOXL/USDT:USDT") -> Tuple[str, str]:
    """Split a ledger key into ``(symbol, strategy_id)``."""
    s = str(key or "").strip()
    if "::" in s:
        sym, sid = s.split("::", 1)
        return (sym.strip() or default_symbol, sid.strip())
    return (default_symbol, s)


@dataclass
class VirtualStrategyPosition:
    """Independent virtual position state for one (symbol, strategy) inside a shared live account."""

    strategy_id: str
    symbol: str = "SOXL/USDT:USDT"
    qty: Decimal = ZERO  # signed: >0 long, <0 short, 0 flat
    entry_price: Decimal = ZERO
    leverage: Decimal = Decimal("2.0")
    hard_sl: Optional[Decimal] = None
    tp1_price: Optional[Decimal] = None
    tp2_price: Optional[Decimal] = None
    lifecycle: StrategyLifecycle = StrategyLifecycle.ACTIVE
    intent_id: Optional[str] = None
    entry_order_ids: List[str] = field(default_factory=list)
    stop_order_id: Optional[str] = None
    tp_order_ids: List[str] = field(default_factory=list)
    contract_size: Decimal = Decimal("1")
    updated_ts_ms: int = 0
    opened_ts_ms: int = 0
    entry_atr: Optional[Decimal] = None
    peak_favorable_price: Optional[Decimal] = None
    funding_pnl_accum: Decimal = ZERO
    slippage_bps_ewma: Decimal = ZERO

    @property
    def is_open(self) -> bool:
        return abs(self.qty) > ZERO

    @property
    def abs_qty(self) -> Decimal:
        return abs(self.qty)

    @property
    def side(self) -> Optional[str]:
        if self.qty > ZERO:
            return "long"
        if self.qty < ZERO:
            return "short"
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "symbol": self.symbol,
            "qty": str(self.qty),
            "entry_price": str(self.entry_price),
            "leverage": str(self.leverage),
            "hard_sl": str(self.hard_sl) if self.hard_sl is not None else None,
            "tp1_price": str(self.tp1_price) if self.tp1_price is not None else None,
            "tp2_price": str(self.tp2_price) if self.tp2_price is not None else None,
            "lifecycle": self.lifecycle.value,
            "intent_id": self.intent_id,
            "entry_order_ids": list(self.entry_order_ids),
            "stop_order_id": self.stop_order_id,
            "tp_order_ids": list(self.tp_order_ids),
            "contract_size": str(self.contract_size),
            "updated_ts_ms": int(self.updated_ts_ms),
            "opened_ts_ms": int(self.opened_ts_ms),
            "entry_atr": str(self.entry_atr) if self.entry_atr is not None else None,
            "peak_favorable_price": (
                str(self.peak_favorable_price) if self.peak_favorable_price is not None else None
            ),
            "funding_pnl_accum": str(self.funding_pnl_accum),
            "slippage_bps_ewma": str(self.slippage_bps_ewma),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "VirtualStrategyPosition":
        raw_lc = str(raw.get("lifecycle", StrategyLifecycle.ACTIVE.value)).strip().upper()
        try:
            lc = StrategyLifecycle(raw_lc)
        except ValueError:
            lc = StrategyLifecycle.ACTIVE
        qty_val = _dec(raw.get("qty"), ZERO)
        updated_ts = int(raw.get("updated_ts_ms") or 0)
        raw_opened = raw.get("opened_ts_ms")
        opened_ts = (
            int(raw_opened)
            if raw_opened is not None
            else (updated_ts if qty_val != ZERO else 0)
        )
        return cls(
            strategy_id=str(raw["strategy_id"]),
            symbol=str(raw.get("symbol") or "SOXL/USDT:USDT"),
            qty=qty_val,
            entry_price=_dec(raw.get("entry_price"), ZERO),
            leverage=_dec(raw.get("leverage"), Decimal("2.0")),
            hard_sl=_opt_dec(raw.get("hard_sl")),
            tp1_price=_opt_dec(raw.get("tp1_price")),
            tp2_price=_opt_dec(raw.get("tp2_price")),
            lifecycle=lc,
            intent_id=str(raw["intent_id"]) if raw.get("intent_id") else None,
            entry_order_ids=[str(x) for x in (raw.get("entry_order_ids") or ())],
            stop_order_id=str(raw["stop_order_id"]) if raw.get("stop_order_id") else None,
            tp_order_ids=[str(x) for x in (raw.get("tp_order_ids") or ())],
            contract_size=(
                _dec(raw.get("contract_size"), Decimal("1"))
                if _dec(raw.get("contract_size"), Decimal("1")) > ZERO
                else Decimal("1")
            ),
            updated_ts_ms=updated_ts,
            opened_ts_ms=opened_ts,
            entry_atr=_opt_dec(raw.get("entry_atr")),
            peak_favorable_price=_opt_dec(raw.get("peak_favorable_price")),
            funding_pnl_accum=_dec(raw.get("funding_pnl_accum"), ZERO),
            slippage_bps_ewma=_dec(raw.get("slippage_bps_ewma"), ZERO),
        )


class LegOwnershipStatus(str, Enum):
    """非对称虚拟账本单腿对账状态（Module 3 §3.3.1）。"""

    OK = "ok"
    SURPLUS_WARNING = "surplus_warning"
    SHORTFALL_BLOCKED = "shortfall_blocked"
    SNAPSHOT_UNAVAILABLE = "snapshot_unavailable"


@dataclass(frozen=True)
class LegReconcileDetail:
    """单腿对账明细（纯 Decimal，严禁 float）。"""

    side: str
    status: LegOwnershipStatus
    drift_direction: Optional[Literal["surplus", "shortfall"]]
    virtual_qty: Decimal
    exchange_qty: Decimal
    diff_qty: Decimal
    tolerance: Decimal

    def to_dict(self) -> Dict[str, Any]:
        return {
            "side": self.side,
            "status": self.status.value,
            "drift_direction": self.drift_direction,
            "virtual_qty": str(self.virtual_qty),
            "exchange_qty": str(self.exchange_qty),
            "diff_qty": str(self.diff_qty),
            "tolerance": str(self.tolerance),
        }


_DEFAULT_REL_TOL = Decimal("0.002")
_DEFAULT_QUOTE_TOL = Decimal("5.0")


def _floor_to_step_dec(qty: Decimal, step: Decimal) -> Decimal:
    if qty <= ZERO:
        return ZERO
    if step <= ZERO:
        return qty
    return (qty // step) * step


def compute_reconcile_tolerance(
    virtual_qty: Decimal,
    amount_step: Decimal,
    mark_price: Optional[Decimal] = None,
    *,
    rel_tol: Decimal = _DEFAULT_REL_TOL,
    quote_tol: Decimal = _DEFAULT_QUOTE_TOL,
) -> Decimal:
    """纯 Decimal 容差公式：``max(amount_step, |Q_v| * 0.002, 5.0 / mark_price)``。"""
    step = _dec(amount_step, Decimal("0.01"))
    vq = abs(_dec(virtual_qty, ZERO))
    rt = _dec(rel_tol, _DEFAULT_REL_TOL)
    qt = _dec(quote_tol, _DEFAULT_QUOTE_TOL)
    tol = step
    rel_part = vq * rt
    if rel_part > tol:
        tol = rel_part
    mp = _opt_dec(mark_price)
    if mp is not None and mp > ZERO:
        quote_part = qt / mp
        if quote_part > tol:
            tol = quote_part
    return tol


def compute_safe_close_qty(
    strategy_qty: Decimal,
    exchange_qty: Decimal,
    amount_step: Decimal,
    *,
    other_strategies_qty: Decimal = ZERO,
    is_protective: bool = True,
) -> Tuple[Decimal, Decimal]:
    """缺口态安全减仓/止损钳位计算（纯 Decimal，返回 ``(order_qty, writeoff_qty)``）。

    - 常规减仓/止盈（``is_protective=False``）：
      ``Q_order = floor_to_step(min(Q_s, max(0, Q_ex - Q_other)), amount_step)``；
      若 ``Q_order < amount_step`` 则返回 ``(0, 0)`` 拒绝本次常规减仓且不核销账本。
    - 保护性止损/紧急平仓（``is_protective=True``）：
      只要 ``Q_ex > 0``，钳位至 ``floor_to_step(min(Q_s, Q_ex), amount_step)`` 绝不归零，
      并计算 ``Q_writeoff = max(0, Q_s - Q_order)``；
      全量短缺（``Q_ex <= 0``）返回 ``(0, Q_s)`` 安全收口。
    """
    q_s = max(ZERO, _dec(strategy_qty, ZERO))
    q_ex = max(ZERO, _dec(exchange_qty, ZERO))
    step = max(ZERO, _dec(amount_step, ZERO))
    if q_s <= ZERO:
        return (ZERO, ZERO)

    if not is_protective:
        q_other = max(ZERO, _dec(other_strategies_qty, ZERO))
        avail = max(ZERO, q_ex - q_other)
        raw_order = min(q_s, avail)
        q_order = _floor_to_step_dec(raw_order, step)
        if step > ZERO and q_order < step:
            return (ZERO, ZERO)
        return (q_order, ZERO)

    if q_ex <= ZERO:
        return (ZERO, q_s)
    raw_order = min(q_s, q_ex)
    q_order = _floor_to_step_dec(raw_order, step)
    q_writeoff = max(ZERO, q_s - q_order)
    return (q_order, q_writeoff)


@dataclass(frozen=True)
class VirtualReconcileReport:
    """Result of comparing virtual sub-ledger positions against live exchange positions."""

    ok: bool
    auto_paused: bool
    hedge_mode: bool
    symbol: str
    virtual_long_qty: Decimal
    virtual_short_qty: Decimal
    exchange_long_qty: Decimal
    exchange_short_qty: Decimal
    virtual_net_qty: Decimal
    exchange_net_qty: Decimal
    long_drift: Decimal
    short_drift: Decimal
    net_drift: Decimal
    amount_step: Decimal
    reasons: Tuple[str, ...] = ()
    drift_direction: Optional[Literal["surplus", "shortfall"]] = None
    blocked_legs: Tuple[Tuple[str, str], ...] = ()
    surplus_legs: Tuple[Tuple[str, str], ...] = ()
    leg_details: Tuple[LegReconcileDetail, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "auto_paused": self.auto_paused,
            "hedge_mode": self.hedge_mode,
            "symbol": self.symbol,
            "virtual_long_qty": str(self.virtual_long_qty),
            "virtual_short_qty": str(self.virtual_short_qty),
            "exchange_long_qty": str(self.exchange_long_qty),
            "exchange_short_qty": str(self.exchange_short_qty),
            "virtual_net_qty": str(self.virtual_net_qty),
            "exchange_net_qty": str(self.exchange_net_qty),
            "long_drift": str(self.long_drift),
            "short_drift": str(self.short_drift),
            "net_drift": str(self.net_drift),
            "amount_step": str(self.amount_step),
            "reasons": list(self.reasons),
            "drift_direction": self.drift_direction,
            "blocked_legs": [list(pair) for pair in self.blocked_legs],
            "surplus_legs": [list(pair) for pair in self.surplus_legs],
            "leg_details": [d.to_dict() for d in self.leg_details],
        }


def _resolve_mark_price(
    mark_price: Union[Decimal, float, str, Mapping[str, Union[Decimal, float, str]]],
    symbol: str,
) -> Optional[Decimal]:
    """Resolve mark price for ``symbol`` from either a scalar or a ``{symbol: price}`` mapping."""
    if isinstance(mark_price, Mapping):
        if symbol not in mark_price:
            return None
        val = _dec(mark_price[symbol], ZERO)
        return val if val > ZERO else None
    val = _dec(mark_price, ZERO)
    return val if val > ZERO else None


class PersistentVirtualLedger:
    """Atomic JSON-persisted virtual sub-ledger supporting multi-symbol and custom strategies.

    Backward compatibility:
      - When accessed with bare ``strategy_id`` on the primary ``self.symbol``, maps seamlessly
        to the bare key if present (or creates it under ``strategy_id`` for single-symbol compat).
      - When accessed with a different ``symbol`` (or explicit composite key ``symbol::strategy_id``),
        stores under ``f"{symbol}::{strategy_id}"`` so concurrent symbols on the same account
        never collide.
    """

    def __init__(
        self,
        *,
        state_path: Optional[Union[str, Path]] = None,
        symbol: str = "SOXL/USDT:USDT",
        account_id: str = "default",
        strategy_ids: Iterable[str] = ALL_STRATEGY_IDS,
        default_leverage: Decimal = Decimal("2.0"),
        auto_load: bool = True,
        store: Optional[Any] = None,
        export_json_snapshot: bool = True,
    ) -> None:
        self.state_path: Optional[Path] = Path(state_path) if state_path is not None else None
        self.store: Optional[Any] = store
        self.export_json_snapshot: bool = bool(export_json_snapshot)
        self.symbol: str = str(symbol)
        self.account_id: str = str(account_id)
        self.default_leverage: Decimal = _dec(default_leverage, Decimal("2.0"))
        self.last_known_equity: Decimal = ZERO
        self.positions: Dict[str, VirtualStrategyPosition] = {
            str(sid): VirtualStrategyPosition(
                strategy_id=str(sid),
                symbol=self.symbol,
                leverage=self.default_leverage,
            )
            for sid in strategy_ids
        }
        self.last_reconcile: Optional[VirtualReconcileReport] = None
        if auto_load and (
            self.store is not None
            or (self.state_path is not None and self.state_path.exists())
        ):
            self.load()

    @property
    def total_equity(self) -> Decimal:
        """Latest observed account total equity (P1-2)."""
        return self.last_known_equity

    def update_equity(self, equity: Union[Decimal, float, str]) -> Decimal:
        val = _dec(equity, ZERO)
        if val > ZERO:
            self.last_known_equity = val
        return self.last_known_equity

    def _storage_key(self, strategy_id: str, symbol: Optional[str] = None) -> Tuple[str, str, str]:
        """Return ``(storage_key, resolved_symbol, resolved_strategy_id)``."""
        raw_sid = str(strategy_id).strip()
        if "::" in raw_sid:
            sym, sid = split_ledger_key(raw_sid, default_symbol=self.symbol)
            if symbol and str(symbol).strip():
                sym = str(symbol).strip()
            comp = make_ledger_key(sym, sid)
            if sym == self.symbol and sid in self.positions and comp not in self.positions:
                return (sid, sym, sid)
            return (comp, sym, sid)

        sym = str(symbol).strip() if symbol else self.symbol
        comp = make_ledger_key(sym, raw_sid)
        if comp in self.positions:
            return (comp, sym, raw_sid)
        if sym == self.symbol:
            return (raw_sid, sym, raw_sid)
        return (comp, sym, raw_sid)

    def get_position(
        self,
        strategy_id: str,
        *,
        symbol: Optional[str] = None,
    ) -> VirtualStrategyPosition:
        key, sym, sid = self._storage_key(strategy_id, symbol=symbol)
        if key not in self.positions:
            self.positions[key] = VirtualStrategyPosition(
                strategy_id=sid,
                symbol=sym,
                leverage=self.default_leverage,
            )
        return self.positions[key]

    def positions_for_symbol(self, symbol: str) -> Dict[str, VirtualStrategyPosition]:
        """Return ``{strategy_id: position}`` for all entries belonging to ``symbol``."""
        sym = str(symbol).strip()
        out: Dict[str, VirtualStrategyPosition] = {}
        for pos in self.positions.values():
            if pos.symbol == sym:
                out[pos.strategy_id] = pos
        return out

    def active_symbols(self) -> Tuple[str, ...]:
        """Return sorted unique symbols that currently hold an open virtual position."""
        return tuple(sorted({pos.symbol for pos in self.positions.values() if pos.is_open}))

    def set_lifecycle(
        self,
        strategy_id: str,
        lifecycle: StrategyLifecycle,
        *,
        symbol: Optional[str] = None,
        persist: bool = True,
    ) -> None:
        pos = self.get_position(strategy_id, symbol=symbol)
        if pos.lifecycle != lifecycle:
            pos.lifecycle = lifecycle
            pos.updated_ts_ms = int(time.time() * 1000)
            if persist:
                self.save()

    def record_fill(
        self,
        strategy_id: str,
        *,
        signed_qty: Union[Decimal, float, str],
        price: Union[Decimal, float, str],
        symbol: Optional[str] = None,
        leverage: Optional[Union[Decimal, float, str]] = None,
        hard_sl: Optional[Union[Decimal, float, str]] = None,
        tp1_price: Optional[Union[Decimal, float, str]] = None,
        tp2_price: Optional[Union[Decimal, float, str]] = None,
        intent_id: Optional[str] = None,
        entry_order_ids: Optional[Sequence[str]] = None,
        stop_order_id: Optional[str] = None,
        tp_order_ids: Optional[Sequence[str]] = None,
        contract_size: Optional[Union[Decimal, float, str]] = None,
        entry_atr: Optional[Union[Decimal, float, str]] = None,
        peak_favorable_price: Optional[Union[Decimal, float, str]] = None,
        ts_ms: Optional[int] = None,
        persist: bool = True,
    ) -> VirtualStrategyPosition:
        """Apply a fill to a strategy's virtual position and persist atomically."""
        pos = self.get_position(strategy_id, symbol=symbol)
        dq = _dec(signed_qty, ZERO)
        px = _dec(price, ZERO)
        now = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)

        old_q = pos.qty
        new_q = old_q + dq

        if old_q == ZERO:
            pos.qty = new_q
            pos.entry_price = px
            pos.opened_ts_ms = now if new_q != ZERO else 0
        elif (old_q > ZERO and dq > ZERO) or (old_q < ZERO and dq < ZERO):
            tot_abs = abs(old_q) + abs(dq)
            if tot_abs > ZERO:
                pos.entry_price = (abs(old_q) * pos.entry_price + abs(dq) * px) / tot_abs
            pos.qty = new_q
            if pos.opened_ts_ms <= 0:
                pos.opened_ts_ms = now
        else:
            if new_q == ZERO:
                pos.qty = ZERO
                pos.entry_price = ZERO
                pos.hard_sl = None
                pos.tp1_price = None
                pos.tp2_price = None
                pos.intent_id = None
                pos.entry_order_ids = []
                pos.stop_order_id = None
                pos.tp_order_ids = []
                pos.opened_ts_ms = 0
                pos.entry_atr = None
                pos.peak_favorable_price = None
            elif (old_q > ZERO and new_q < ZERO) or (old_q < ZERO and new_q > ZERO):
                pos.qty = new_q
                pos.entry_price = px
                pos.opened_ts_ms = now
                pos.entry_atr = None
                pos.peak_favorable_price = None
            else:
                pos.qty = new_q

        if pos.is_open:
            if leverage is not None:
                pos.leverage = _dec(leverage, pos.leverage)
            if hard_sl is not None:
                pos.hard_sl = _opt_dec(hard_sl)
            if tp1_price is not None:
                pos.tp1_price = _opt_dec(tp1_price)
            if tp2_price is not None:
                pos.tp2_price = _opt_dec(tp2_price)
            if intent_id is not None:
                pos.intent_id = intent_id
            if entry_order_ids is not None:
                pos.entry_order_ids = [str(x) for x in entry_order_ids]
            if stop_order_id is not None:
                pos.stop_order_id = stop_order_id
            if tp_order_ids is not None:
                pos.tp_order_ids = [str(x) for x in tp_order_ids]
            if contract_size is not None:
                cs_val = _dec(contract_size, Decimal("1"))
                if cs_val > ZERO:
                    pos.contract_size = cs_val
            if entry_atr is not None:
                atr_val = _opt_dec(entry_atr)
                if atr_val is not None and atr_val > ZERO:
                    pos.entry_atr = atr_val
            if peak_favorable_price is not None:
                peak_val = _opt_dec(peak_favorable_price)
                if peak_val is not None and peak_val > ZERO:
                    pos.peak_favorable_price = peak_val

        pos.updated_ts_ms = now
        if persist:
            self.save()
        return pos

    def close_position(
        self,
        strategy_id: str,
        *,
        symbol: Optional[str] = None,
        ts_ms: Optional[int] = None,
        persist: bool = True,
    ) -> VirtualStrategyPosition:
        pos = self.get_position(strategy_id, symbol=symbol)
        pos.qty = ZERO
        pos.entry_price = ZERO
        pos.hard_sl = None
        pos.tp1_price = None
        pos.tp2_price = None
        pos.intent_id = None
        pos.entry_order_ids = []
        pos.stop_order_id = None
        pos.tp_order_ids = []
        pos.opened_ts_ms = 0
        pos.entry_atr = None
        pos.peak_favorable_price = None
        pos.updated_ts_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        if persist:
            self.save()
        return pos

    def compute_e_drain(
        self,
        mark_price: Union[Decimal, float, str, Mapping[str, Union[Decimal, float, str]]],
        *,
        draining_ids: Optional[Iterable[str]] = None,
        symbol: Optional[str] = None,
    ) -> Decimal:
        """Compute E_drain = sum_{j in DRAINING} (|q_j| * P_j / L_j + max(0, -U_j)).

        Supports scalar ``mark_price`` (single-symbol) or ``{symbol: price}`` dict (multi-symbol).
        """
        target_set: Optional[set] = {str(s) for s in draining_ids} if draining_ids is not None else None
        e_drain = ZERO
        for key, pos in self.positions.items():
            if not pos.is_open:
                continue
            if symbol is not None and pos.symbol != symbol:
                continue
            if target_set is not None:
                if key not in target_set and pos.strategy_id not in target_set and make_ledger_key(pos.symbol, pos.strategy_id) not in target_set:
                    continue
            elif pos.lifecycle != StrategyLifecycle.DRAINING:
                continue

            p = _resolve_mark_price(mark_price, pos.symbol)
            if p is None:
                # Conservative fallback to entry_price if mark price for another symbol is unavailable
                p = pos.entry_price if pos.entry_price > ZERO else ZERO
            if p <= ZERO:
                continue
            lev = pos.leverage if pos.leverage > ZERO else self.default_leverage
            cs = pos.contract_size if (pos.contract_size is not None and pos.contract_size > ZERO) else Decimal("1")
            u = pos.qty * cs * (p - pos.entry_price)
            im = abs(pos.qty) * cs * p / lev
            loss_buf = max(ZERO, -u)
            e_drain += im + loss_buf
        return e_drain

    def available_equity_for_active(
        self,
        total_equity: Union[Decimal, float, str],
        mark_price: Union[Decimal, float, str, Mapping[str, Union[Decimal, float, str]]],
        *,
        draining_ids: Optional[Iterable[str]] = None,
        symbol: Optional[str] = None,
    ) -> Decimal:
        """Return free equity available for ACTIVE strategies: max(0, E_t - E_drain)."""
        eq = _dec(total_equity, ZERO)
        if eq > ZERO:
            self.last_known_equity = eq
        e_drain = self.compute_e_drain(mark_price, draining_ids=draining_ids, symbol=symbol)
        return max(ZERO, eq - e_drain)

    def gross_notional(
        self,
        mark_price: Union[Decimal, float, str, Mapping[str, Union[Decimal, float, str]]],
        *,
        symbol: Optional[str] = None,
        strict: bool = False,
    ) -> Optional[Decimal]:
        """Sum of |q_j| * P_j across open positions (all symbols or filtered to ``symbol``).

        When ``strict=True`` and ``mark_price`` is a mapping missing any open position's symbol,
        returns ``None`` so callers can enforce Fail-Closed risk checks (P0-2).
        """
        total = ZERO
        for pos in self.positions.values():
            if not pos.is_open:
                continue
            if symbol is not None and pos.symbol != symbol:
                continue
            p = _resolve_mark_price(mark_price, pos.symbol)
            if p is None:
                if strict:
                    return None
                continue
            cs = pos.contract_size if (pos.contract_size is not None and pos.contract_size > ZERO) else Decimal("1")
            total += abs(pos.qty) * cs * p
        return total

    def same_direction_notional(
        self,
        mark_price: Union[Decimal, float, str, Mapping[str, Union[Decimal, float, str]]],
        direction: Union[TradeDirection, str],
        *,
        symbol: Optional[str] = None,
        strict: bool = False,
    ) -> Optional[Decimal]:
        """Sum of |q_j| * P_j across open positions matching ``direction`` (LONG/BUY or SHORT/SELL)."""
        raw_dir = (direction.value if isinstance(direction, TradeDirection) else str(direction or "")).strip().upper()
        want_long = raw_dir in ("LONG", "BUY")
        want_short = raw_dir in ("SHORT", "SELL")
        if not (want_long or want_short):
            return ZERO
        total = ZERO
        for pos in self.positions.values():
            if not pos.is_open:
                continue
            if symbol is not None and pos.symbol != symbol:
                continue
            if want_long and pos.qty <= ZERO:
                continue
            if want_short and pos.qty >= ZERO:
                continue
            p = _resolve_mark_price(mark_price, pos.symbol)
            if p is None:
                if strict:
                    return None
                continue
            cs = pos.contract_size if (pos.contract_size is not None and pos.contract_size > ZERO) else Decimal("1")
            total += abs(pos.qty) * cs * p
        return total

    def gross_notional_by_symbol(
        self,
        mark_prices: Mapping[str, Union[Decimal, float, str]],
        *,
        strict: bool = False,
    ) -> Optional[Dict[str, Decimal]]:
        """Return ``{symbol: gross_notional}`` across all symbols with open virtual positions."""
        out: Dict[str, Decimal] = {}
        for pos in self.positions.values():
            if not pos.is_open:
                continue
            p = _resolve_mark_price(mark_prices, pos.symbol)
            if p is None:
                if strict:
                    return None
                continue
            cs = pos.contract_size if (pos.contract_size is not None and pos.contract_size > ZERO) else Decimal("1")
            out[pos.symbol] = out.get(pos.symbol, ZERO) + abs(pos.qty) * cs * p
        return out

    def has_opposite_direction_position(
        self,
        strategy_id: str,
        direction: Union[TradeDirection, str],
        *,
        symbol: Optional[str] = None,
    ) -> bool:
        """Return True if another strategy on the SAME symbol holds an open opposite position."""
        sym = str(symbol).strip() if symbol else self.symbol
        _, _, target_sid = self._storage_key(strategy_id, symbol=sym)
        target = (
            direction.value.lower()
            if isinstance(direction, TradeDirection)
            else str(direction).strip().lower()
        )
        want_long = target in ("long", "buy")
        for pos in self.positions.values():
            if pos.symbol != sym or not pos.is_open:
                continue
            if pos.strategy_id == target_sid:
                continue
            if want_long and pos.qty < ZERO:
                return True
            if (not want_long) and pos.qty > ZERO:
                return True
        return False

    def reconcile_with_exchange(
        self,
        exchange_positions: Sequence[Position],
        *,
        symbol: Optional[str] = None,
        hedge_mode: bool = True,
        amount_step: Decimal = Decimal("0.01"),
        mark_price: Optional[Union[Decimal, str]] = None,
        strict_account_pause_on_drift: Optional[bool] = None,
        allow_external_surplus_positions: bool = False,
        rel_tol: Decimal = _DEFAULT_REL_TOL,
        quote_tol: Decimal = _DEFAULT_QUOTE_TOL,
    ) -> VirtualReconcileReport:
        """Compare virtual sub-ledger against exchange positions with asymmetric surplus/shortfall semantics.

        - ``SURPLUS_WARNING`` (``diff > tol``): ``ok=True, auto_paused=False, drift_direction="surplus"``.
        - ``SHORTFALL_BLOCKED`` (``diff < -tol``): ``ok=False``, populates ``blocked_legs``;
          sets ``auto_paused=True`` only when ``strict_account_pause_on_drift=True``,
          unisolatable (``hedge_mode=False``), or legacy direct call (``strict_account_pause_on_drift=None``).
        """
        sym = symbol or self.symbol
        step = _dec(amount_step, Decimal("0.01"))
        resolved_mp = _opt_dec(mark_price)

        v_long = ZERO
        v_short = ZERO
        for pos in self.positions.values():
            if pos.symbol != sym or not pos.is_open:
                continue
            if pos.qty > ZERO:
                v_long += pos.qty
            elif pos.qty < ZERO:
                v_short += abs(pos.qty)
        v_net = v_long - v_short

        e_long = ZERO
        e_short = ZERO
        for ep in exchange_positions:
            if ep.symbol != sym:
                continue
            raw_contracts = _dec(ep.contracts, ZERO)
            contracts = abs(raw_contracts)
            if contracts <= ZERO:
                continue
            side_l = str(ep.side or "").strip().lower()
            if side_l == "long":
                e_long += contracts
            elif side_l == "short":
                e_short += contracts
            elif side_l == "net":
                if raw_contracts > ZERO:
                    e_long += raw_contracts
                elif raw_contracts < ZERO:
                    e_short += abs(raw_contracts)
            if resolved_mp is None:
                ep_mp = _opt_dec(getattr(ep, "mark_price", None))
                if ep_mp is not None and ep_mp > ZERO:
                    resolved_mp = ep_mp
        e_net = e_long - e_short

        long_drift = abs(v_long - e_long)
        short_drift = abs(v_short - e_short)
        net_drift = abs(v_net - e_net)

        reasons: List[str] = []
        blocked_legs: List[Tuple[str, str]] = []
        surplus_legs: List[Tuple[str, str]] = []
        leg_details: List[LegReconcileDetail] = []

        if hedge_mode:
            for side_name, v_q, e_q in (("long", v_long, e_long), ("short", v_short, e_short)):
                tol = compute_reconcile_tolerance(
                    v_q, step, resolved_mp, rel_tol=rel_tol, quote_tol=quote_tol
                )
                diff = e_q - v_q
                if diff > tol:
                    surplus_legs.append((sym, side_name))
                    leg_details.append(
                        LegReconcileDetail(
                            side=side_name,
                            status=LegOwnershipStatus.SURPLUS_WARNING,
                            drift_direction="surplus",
                            virtual_qty=v_q,
                            exchange_qty=e_q,
                            diff_qty=diff,
                            tolerance=tol,
                        )
                    )
                    reasons.append(
                        f"hedge_{side_name}_surplus: virtual={v_q} vs exchange={e_q} (diff=+{diff} > {tol})"
                    )
                elif diff < -tol:
                    blocked_legs.append((sym, side_name))
                    leg_details.append(
                        LegReconcileDetail(
                            side=side_name,
                            status=LegOwnershipStatus.SHORTFALL_BLOCKED,
                            drift_direction="shortfall",
                            virtual_qty=v_q,
                            exchange_qty=e_q,
                            diff_qty=diff,
                            tolerance=tol,
                        )
                    )
                    reasons.append(
                        f"hedge_{side_name}_shortfall: virtual={v_q} vs exchange={e_q} (diff={diff} < -{tol})"
                    )
                else:
                    leg_details.append(
                        LegReconcileDetail(
                            side=side_name,
                            status=LegOwnershipStatus.OK,
                            drift_direction=None,
                            virtual_qty=v_q,
                            exchange_qty=e_q,
                            diff_qty=diff,
                            tolerance=tol,
                        )
                    )
        else:
            tol = compute_reconcile_tolerance(
                abs(v_net), step, resolved_mp, rel_tol=rel_tol, quote_tol=quote_tol
            )
            diff = e_net - v_net
            if abs(diff) > tol:
                # One-Way: surplus if exchange holds strictly more exposure in the same direction
                # (or virtual is flat and exchange has untracked position); shortfall otherwise.
                is_surplus = (
                    (v_net == ZERO and e_net != ZERO)
                    or (v_net > ZERO and e_net > v_net + tol)
                    or (v_net < ZERO and e_net < v_net - tol)
                )
                if is_surplus:
                    surplus_legs.append((sym, "net"))
                    leg_details.append(
                        LegReconcileDetail(
                            side="net",
                            status=LegOwnershipStatus.SURPLUS_WARNING,
                            drift_direction="surplus",
                            virtual_qty=v_net,
                            exchange_qty=e_net,
                            diff_qty=diff,
                            tolerance=tol,
                        )
                    )
                    reasons.append(
                        f"oneway_net_surplus: virtual={v_net} vs exchange={e_net} (diff={diff}, tol={tol})"
                    )
                else:
                    blocked_legs.append((sym, "net"))
                    leg_details.append(
                        LegReconcileDetail(
                            side="net",
                            status=LegOwnershipStatus.SHORTFALL_BLOCKED,
                            drift_direction="shortfall",
                            virtual_qty=v_net,
                            exchange_qty=e_net,
                            diff_qty=diff,
                            tolerance=tol,
                        )
                    )
                    reasons.append(
                        f"oneway_net_shortfall: virtual={v_net} vs exchange={e_net} (diff={diff}, tol={tol})"
                    )
            else:
                leg_details.append(
                    LegReconcileDetail(
                        side="net",
                        status=LegOwnershipStatus.OK,
                        drift_direction=None,
                        virtual_qty=v_net,
                        exchange_qty=e_net,
                        diff_qty=diff,
                        tolerance=tol,
                    )
                )

        has_shortfall = len(blocked_legs) > 0
        has_surplus = len(surplus_legs) > 0
        surplus_blocks = has_surplus and not bool(allow_external_surplus_positions)
        ok = (not has_shortfall) and (not surplus_blocks)
        drift_direction: Optional[Literal["surplus", "shortfall"]] = (
            "shortfall" if has_shortfall else ("surplus" if has_surplus else None)
        )
        if surplus_blocks:
            auto_paused = True
        elif not has_shortfall:
            auto_paused = False
        elif strict_account_pause_on_drift is True:
            auto_paused = True
        elif strict_account_pause_on_drift is False:
            auto_paused = not bool(hedge_mode)
        else:
            # Backward-compatible default for legacy direct callers omitting strict_account_pause_on_drift
            auto_paused = True

        report = VirtualReconcileReport(
            ok=ok,
            auto_paused=auto_paused,
            hedge_mode=bool(hedge_mode),
            symbol=sym,
            virtual_long_qty=v_long,
            virtual_short_qty=v_short,
            exchange_long_qty=e_long,
            exchange_short_qty=e_short,
            virtual_net_qty=v_net,
            exchange_net_qty=e_net,
            long_drift=long_drift,
            short_drift=short_drift,
            net_drift=net_drift,
            amount_step=step,
            reasons=tuple(reasons),
            drift_direction=drift_direction,
            blocked_legs=tuple(blocked_legs),
            surplus_legs=tuple(surplus_legs),
            leg_details=tuple(leg_details),
        )
        self.last_reconcile = report
        return report

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "v3.3",
            "account_id": self.account_id,
            "symbol": self.symbol,
            "default_leverage": str(self.default_leverage),
            "last_known_equity": str(self.last_known_equity),
            "positions": {
                key: pos.to_dict() for key, pos in sorted(self.positions.items())
            },
        }

    @staticmethod
    def _fsync_dir(dir_path: Path) -> None:
        """Fsync parent directory so rename/directory entry survives power loss (AUD-RN-P2-04)."""
        dir_fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    @contextmanager
    def _state_file_lock(self) -> Iterator[None]:
        """Acquire cross-process advisory exclusive lock on sibling ``.lock`` file (AUD-RN-P2-04)."""
        if self.state_path is None:
            yield
            return
        parent = self.state_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        lock_path = parent / f".{self.state_path.name}.lock"
        if fcntl is None:
            yield
            return
        with lock_path.open("a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def bind_store(self, store: Any, *, auto_load: bool = True) -> None:
        """绑定 SQLiteIntentStore 作为主权威持久化源（P2-05）。"""
        self.store = store
        if auto_load and self.store is not None:
            self.load()

    def to_sqlite_row(self, pos: VirtualStrategyPosition) -> Dict[str, Any]:
        """将 ``VirtualStrategyPosition`` 序列化为 ``virtual_positions`` 表行字典（全 Decimal 存 TEXT）。"""
        return {
            "account_id": self.account_id,
            "strategy_id": pos.strategy_id,
            "symbol": pos.symbol,
            "side": pos.side or "flat",
            "qty": str(pos.qty),
            "avg_entry_price": str(pos.entry_price),
            "entry_atr": str(pos.entry_atr) if pos.entry_atr is not None else None,
            "peak_favorable_price": (
                str(pos.peak_favorable_price) if pos.peak_favorable_price is not None else None
            ),
            "funding_pnl_accum": str(pos.funding_pnl_accum),
            "slippage_bps_ewma": str(pos.slippage_bps_ewma),
            "updated_at_ms": int(pos.updated_ts_ms),
            "payload": pos.to_dict(),
        }

    def export_snapshot(self, target_path: Optional[Union[str, Path]] = None) -> Optional[Path]:
        """导出向后兼容的只读 JSON 快照（采用 flock + fsync + 原子替换）。"""
        out_path = Path(target_path) if target_path is not None else self.state_path
        if out_path is None:
            return None
        parent = out_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        prev_state_path = self.state_path
        try:
            self.state_path = out_path
            with self._state_file_lock():
                payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
                fd, tmp_name = tempfile.mkstemp(
                    dir=str(parent),
                    prefix=f".{out_path.name}.",
                    suffix=".tmp",
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(payload)
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp_name, out_path)
                    try:
                        self._fsync_dir(parent)
                    except OSError:
                        pass
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
        finally:
            self.state_path = prev_state_path
        return out_path

    def save(self) -> None:
        """持久化虚拟账本：若绑定 SQLite store 则以单事务 ``virtual_positions`` 为主权威源，
        同时按需导出向后兼容 JSON 快照（P2-05 / AUD-RN-P2-04）。"""
        if self.store is not None:
            rows = [
                self.to_sqlite_row(pos)
                for _, pos in sorted(self.positions.items())
            ]
            replace_fn = getattr(self.store, "replace_virtual_positions_for_account", None)
            upsert_batch = getattr(self.store, "upsert_virtual_positions_batch", None)
            if callable(replace_fn):
                replace_fn(self.account_id, rows)
            elif callable(upsert_batch):
                upsert_batch(self.account_id, rows, replace_account=True)
            if self.state_path is not None and self.export_json_snapshot:
                self.export_snapshot(self.state_path)
            return
        if self.state_path is None:
            return
        self.export_snapshot(self.state_path)

    def _load_from_sqlite(self) -> bool:
        if self.store is None:
            return False
        list_fn = getattr(self.store, "list_virtual_positions", None)
        if not callable(list_fn):
            return False
        rows = list_fn(account_id=self.account_id)
        if not rows:
            return False
        for row in rows:
            payload = dict(row.get("payload") or {})
            payload.setdefault("strategy_id", row["strategy_id"])
            payload.setdefault("symbol", row["symbol"])
            payload["qty"] = row.get("qty", payload.get("qty", "0"))
            payload["entry_price"] = row.get("avg_entry_price", payload.get("entry_price", "0"))
            if row.get("entry_atr") is not None:
                payload["entry_atr"] = row["entry_atr"]
            if row.get("peak_favorable_price") is not None:
                payload["peak_favorable_price"] = row["peak_favorable_price"]
            if row.get("funding_pnl_accum") is not None:
                payload["funding_pnl_accum"] = row["funding_pnl_accum"]
            if row.get("slippage_bps_ewma") is not None:
                payload["slippage_bps_ewma"] = row["slippage_bps_ewma"]
            if row.get("updated_at_ms") is not None:
                payload["updated_ts_ms"] = int(row["updated_at_ms"])
            pos = VirtualStrategyPosition.from_dict(payload)
            norm_key, res_sym, res_sid = self._storage_key(pos.strategy_id, symbol=pos.symbol)
            pos.symbol = res_sym
            pos.strategy_id = res_sid
            self.positions[norm_key] = pos
        return True

    def load(self) -> None:
        """优先从 SQLite ``virtual_positions`` 加载；若表为空且存在旧 JSON 文件则自动导入迁移（P2-05）。

        AUD-RN-P1-08: Normalize both legacy bare keys (``strategy_id``) and
        composite keys (``symbol::strategy_id``) through ``_storage_key(...)``
        and deduplicate deterministically so a ``(symbol, strategy_id)`` pair
        can never exist twice in ``self.positions`` and double-count exposure.
        """
        if self.store is not None:
            if self._load_from_sqlite():
                return
            # SQLite 尚无该账号记录：若旧 JSON 存在则自动导入迁移并立即落库
            if self.state_path is not None and self.state_path.exists():
                self._load_from_json_file()
                self.save()
            return
        self._load_from_json_file()

    def _load_from_json_file(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Invalid virtual ledger JSON at {self.state_path}")
        if raw.get("last_known_equity") is not None:
            self.last_known_equity = _dec(raw.get("last_known_equity"), ZERO)
        raw_pos = raw.get("positions") or {}
        if isinstance(raw_pos, Mapping):
            # Deduplicate entries from disk by canonical (symbol, strategy_id)
            merged: Dict[Tuple[str, str], Tuple[VirtualStrategyPosition, bool]] = {}
            for raw_key, item in sorted(raw_pos.items(), key=lambda kv: str(kv[0])):
                if not isinstance(item, Mapping):
                    continue
                key_str = str(raw_key).strip()
                is_composite = "::" in key_str
                key_sym, key_sid = split_ledger_key(key_str, default_symbol=self.symbol)
                item_dict = dict(item)
                if not item_dict.get("strategy_id"):
                    item_dict["strategy_id"] = key_sid or key_str
                if not item_dict.get("symbol"):
                    item_dict["symbol"] = key_sym
                pos = VirtualStrategyPosition.from_dict(item_dict)
                eff_sym = str(pos.symbol or key_sym or self.symbol).strip() or self.symbol
                eff_sid = str(pos.strategy_id or key_sid or key_str).strip()
                pos.symbol = eff_sym
                pos.strategy_id = eff_sid
                pair = (eff_sym, eff_sid)
                prev = merged.get(pair)
                if prev is None:
                    merged[pair] = (pos, is_composite)
                else:
                    prev_pos, prev_comp = prev
                    # Deterministic winner: open > flat, then higher updated_ts_ms, then composite > bare
                    prev_rank = (1 if prev_pos.is_open else 0, int(prev_pos.updated_ts_ms), 1 if prev_comp else 0)
                    curr_rank = (1 if pos.is_open else 0, int(pos.updated_ts_ms), 1 if is_composite else 0)
                    if curr_rank > prev_rank:
                        merged[pair] = (pos, is_composite)

            for (eff_sym, eff_sid), (pos, _is_comp) in merged.items():
                norm_key, res_sym, res_sid = self._storage_key(eff_sid, symbol=eff_sym)
                pos.symbol = res_sym
                pos.strategy_id = res_sid
                # Remove any duplicate alias key (bare vs composite) for the same (symbol, strategy_id)
                comp_key = make_ledger_key(res_sym, res_sid)
                for alias_key in (res_sid, comp_key):
                    if alias_key != norm_key and alias_key in self.positions:
                        existing_alias = self.positions[alias_key]
                        if existing_alias.symbol == res_sym and existing_alias.strategy_id == res_sid:
                            del self.positions[alias_key]
                self.positions[norm_key] = pos

    def summary(
        self,
        mark_price: Optional[Union[Decimal, float, Mapping[str, Union[Decimal, float]]]] = None,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "account_id": self.account_id,
            "symbol": self.symbol,
            "last_known_equity": str(self.last_known_equity),
            "strategies": {},
        }
        for key, pos in sorted(self.positions.items()):
            out["strategies"][key] = {
                "symbol": pos.symbol,
                "strategy_id": pos.strategy_id,
                "lifecycle": pos.lifecycle.value,
                "side": pos.side or "flat",
                "qty": str(pos.qty),
                "entry_price": str(pos.entry_price),
                "hard_sl": str(pos.hard_sl) if pos.hard_sl is not None else None,
            }
        if mark_price is not None:
            gn = self.gross_notional(mark_price)
            out["gross_notional"] = str(gn if gn is not None else ZERO)
            out["e_drain"] = str(self.compute_e_drain(mark_price))
        return out


def _atomic_copy_json(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = src.read_bytes()
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst.parent),
        prefix=f".{dst.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dst)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def migrate_legacy_v32_state_if_needed(
    state_dir: Union[str, Path],
    account_id: str,
    symbol: str,
) -> Dict[str, Optional[Path]]:
    """Atomically & idempotently migrate legacy v3.2 state files to deterministic v3.3 names (P1-5).

    Safety guarantees:
      - Never overwrites an already-existing v3.3 target file (idempotent).
      - Strictly verifies ``account_id`` and ``symbol`` inside legacy JSON before copying so
        a secondary account or a non-SOXL symbol NEVER inherits another account/symbol's state.
      - For legacy ``regime_snapshot_v32.json`` that predates ``account_id``/``symbol`` fields,
        cross-checks ``virtual_ledger_v32.json`` in the same ``state_dir`` and requires an exact
        match on both ``account_id`` and ``symbol`` (and only permits SOXL if ledger is absent
        and account_id is default/primary).
    """
    base = Path(state_dir)
    slug = symbol_to_slug(symbol)
    acc = str(account_id or "default").strip()
    sym = str(symbol or "").strip()
    migrated: Dict[str, Optional[Path]] = {"virtual_ledger": None, "regime_snapshot": None}

    legacy_vl = base / "virtual_ledger_v32.json"
    new_vl = base / f"virtual_ledger_{acc}.json"
    legacy_vl_meta: Optional[Mapping[str, Any]] = None
    if legacy_vl.exists():
        try:
            parsed = json.loads(legacy_vl.read_text(encoding="utf-8"))
            if isinstance(parsed, Mapping):
                legacy_vl_meta = parsed
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to parse legacy virtual_ledger_v32.json: %s", exc)

    if legacy_vl_meta is not None and not new_vl.exists():
        l_acc = str(legacy_vl_meta.get("account_id") or "").strip()
        if l_acc == acc:
            _atomic_copy_json(legacy_vl, new_vl)
            migrated["virtual_ledger"] = new_vl

    legacy_rs = base / "regime_snapshot_v32.json"
    new_rs = base / f"regime_snapshot_{acc}_{slug}.json"
    if legacy_rs.exists() and not new_rs.exists():
        try:
            rs_data = json.loads(legacy_rs.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to parse legacy regime_snapshot_v32.json: %s", exc)
            rs_data = None
        if isinstance(rs_data, Mapping):
            rs_acc = str(rs_data.get("account_id") or "").strip()
            rs_sym = str(rs_data.get("symbol") or "").strip()
            allowed = False
            if rs_acc and rs_sym:
                allowed = (rs_acc == acc and rs_sym == sym)
            elif legacy_vl_meta is not None:
                l_acc = str(legacy_vl_meta.get("account_id") or "").strip()
                l_sym = str(legacy_vl_meta.get("symbol") or "").strip()
                allowed = (l_acc == acc and l_sym == sym)
            elif slug.startswith("soxl") and acc in ("default", "primary", "main"):
                allowed = True
            if allowed:
                _atomic_copy_json(legacy_rs, new_rs)
                migrated["regime_snapshot"] = new_rs

    return migrated
