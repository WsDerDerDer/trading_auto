# -*- coding: utf-8 -*-
"""v3.2 Persistent Virtual Sub-Ledger for Single-Account Multi-Strategy Live Execution.

Maintains independent virtual positions, native TP/SL prices, lifecycles (Gate G5),
and exchange order IDs for ``RBOT``, ``DMRR``, and ``BBSS`` sharing a single exchange
margin account, with atomic JSON persistence (``tempfile -> flush + fsync -> os.replace``)
and Hedge-Mode / One-Way-Mode exchange reconciliation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from exexec.models import ZERO, Position, to_decimal
from routing.types import ALL_STRATEGY_IDS, StrategyLifecycle

from .intent import TradeDirection

__all__ = [
    "VirtualStrategyPosition",
    "VirtualReconcileReport",
    "PersistentVirtualLedger",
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


@dataclass
class VirtualStrategyPosition:
    """Independent virtual position state for one strategy inside a shared live account."""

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
    updated_ts_ms: int = 0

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
            "updated_ts_ms": int(self.updated_ts_ms),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "VirtualStrategyPosition":
        raw_lc = str(raw.get("lifecycle", StrategyLifecycle.ACTIVE.value)).strip().upper()
        try:
            lc = StrategyLifecycle(raw_lc)
        except ValueError:
            lc = StrategyLifecycle.ACTIVE
        return cls(
            strategy_id=str(raw["strategy_id"]),
            symbol=str(raw.get("symbol") or "SOXL/USDT:USDT"),
            qty=_dec(raw.get("qty"), ZERO),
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
            updated_ts_ms=int(raw.get("updated_ts_ms") or 0),
        )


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
        }


class PersistentVirtualLedger:
    """Atomic JSON-persisted virtual sub-ledger for RBOT/DMRR/BBSS on one account."""

    def __init__(
        self,
        *,
        state_path: Optional[Union[str, Path]] = None,
        symbol: str = "SOXL/USDT:USDT",
        account_id: str = "default",
        strategy_ids: Iterable[str] = ALL_STRATEGY_IDS,
        default_leverage: Decimal = Decimal("2.0"),
        auto_load: bool = True,
    ) -> None:
        self.state_path: Optional[Path] = Path(state_path) if state_path is not None else None
        self.symbol: str = str(symbol)
        self.account_id: str = str(account_id)
        self.default_leverage: Decimal = _dec(default_leverage, Decimal("2.0"))
        self.positions: Dict[str, VirtualStrategyPosition] = {
            str(sid): VirtualStrategyPosition(
                strategy_id=str(sid),
                symbol=self.symbol,
                leverage=self.default_leverage,
            )
            for sid in strategy_ids
        }
        self.last_reconcile: Optional[VirtualReconcileReport] = None
        if auto_load and self.state_path is not None and self.state_path.exists():
            self.load()

    def get_position(self, strategy_id: str) -> VirtualStrategyPosition:
        sid = str(strategy_id)
        if sid not in self.positions:
            self.positions[sid] = VirtualStrategyPosition(
                strategy_id=sid,
                symbol=self.symbol,
                leverage=self.default_leverage,
            )
        return self.positions[sid]

    def set_lifecycle(
        self,
        strategy_id: str,
        lifecycle: StrategyLifecycle,
        *,
        persist: bool = True,
    ) -> None:
        pos = self.get_position(strategy_id)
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
        leverage: Optional[Union[Decimal, float, str]] = None,
        hard_sl: Optional[Union[Decimal, float, str]] = None,
        tp1_price: Optional[Union[Decimal, float, str]] = None,
        tp2_price: Optional[Union[Decimal, float, str]] = None,
        intent_id: Optional[str] = None,
        entry_order_ids: Optional[Sequence[str]] = None,
        stop_order_id: Optional[str] = None,
        tp_order_ids: Optional[Sequence[str]] = None,
        ts_ms: Optional[int] = None,
        persist: bool = True,
    ) -> VirtualStrategyPosition:
        """Apply a fill to a strategy's virtual position and persist atomically."""
        pos = self.get_position(strategy_id)
        dq = _dec(signed_qty, ZERO)
        px = _dec(price, ZERO)
        now = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)

        old_q = pos.qty
        new_q = old_q + dq

        if old_q == ZERO:
            pos.qty = new_q
            pos.entry_price = px
        elif (old_q > ZERO and dq > ZERO) or (old_q < ZERO and dq < ZERO):
            tot_abs = abs(old_q) + abs(dq)
            if tot_abs > ZERO:
                pos.entry_price = (abs(old_q) * pos.entry_price + abs(dq) * px) / tot_abs
            pos.qty = new_q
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
            elif (old_q > ZERO and new_q < ZERO) or (old_q < ZERO and new_q > ZERO):
                pos.qty = new_q
                pos.entry_price = px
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

        pos.updated_ts_ms = now
        if persist:
            self.save()
        return pos

    def close_position(
        self,
        strategy_id: str,
        *,
        ts_ms: Optional[int] = None,
        persist: bool = True,
    ) -> VirtualStrategyPosition:
        pos = self.get_position(strategy_id)
        pos.qty = ZERO
        pos.entry_price = ZERO
        pos.hard_sl = None
        pos.tp1_price = None
        pos.tp2_price = None
        pos.intent_id = None
        pos.entry_order_ids = []
        pos.stop_order_id = None
        pos.tp_order_ids = []
        pos.updated_ts_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        if persist:
            self.save()
        return pos

    def compute_e_drain(
        self,
        mark_price: Union[Decimal, float, str],
        *,
        draining_ids: Optional[Iterable[str]] = None,
    ) -> Decimal:
        """Compute E_drain = sum_{j in DRAINING} (|q_j| * P / L_j + max(0, -U_j))."""
        p = _dec(mark_price, ZERO)
        if p <= ZERO:
            return ZERO
        if draining_ids is not None:
            target_set = {str(s) for s in draining_ids}
        else:
            target_set = {
                sid
                for sid, pos in self.positions.items()
                if pos.lifecycle == StrategyLifecycle.DRAINING
            }

        e_drain = ZERO
        for sid in target_set:
            pos = self.positions.get(sid)
            if pos is None or not pos.is_open:
                continue
            lev = pos.leverage if pos.leverage > ZERO else self.default_leverage
            u = pos.qty * (p - pos.entry_price)
            im = abs(pos.qty) * p / lev
            loss_buf = max(ZERO, -u)
            e_drain += im + loss_buf
        return e_drain

    def available_equity_for_active(
        self,
        total_equity: Union[Decimal, float, str],
        mark_price: Union[Decimal, float, str],
        *,
        draining_ids: Optional[Iterable[str]] = None,
    ) -> Decimal:
        """Return free equity available for ACTIVE strategies: max(0, E_t - E_drain)."""
        eq = _dec(total_equity, ZERO)
        e_drain = self.compute_e_drain(mark_price, draining_ids=draining_ids)
        return max(ZERO, eq - e_drain)

    def gross_notional(self, mark_price: Union[Decimal, float, str]) -> Decimal:
        """Sum of |q_j| * P across all open virtual strategy positions."""
        p = _dec(mark_price, ZERO)
        if p <= ZERO:
            return ZERO
        return sum((abs(pos.qty) * p for pos in self.positions.values() if pos.is_open), ZERO)

    def has_opposite_direction_position(
        self,
        strategy_id: str,
        direction: Union[TradeDirection, str],
    ) -> bool:
        """Return True if another strategy holds an open position in the opposite direction."""
        target = (
            direction.value.lower()
            if isinstance(direction, TradeDirection)
            else str(direction).strip().lower()
        )
        want_long = target in ("long", "buy")
        for sid, pos in self.positions.items():
            if sid == str(strategy_id) or not pos.is_open:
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
    ) -> VirtualReconcileReport:
        """Compare virtual sub-ledger against exchange positions in Hedge or One-Way mode.

        Drift strictly greater than ``amount_step`` triggers ``ok=False, auto_paused=True``.
        """
        sym = symbol or self.symbol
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
            contracts = abs(_dec(ep.contracts, ZERO))
            if contracts <= ZERO:
                continue
            side_l = str(ep.side or "").strip().lower()
            if side_l == "long":
                e_long += contracts
            elif side_l == "short":
                e_short += contracts
        e_net = e_long - e_short

        long_drift = abs(v_long - e_long)
        short_drift = abs(v_short - e_short)
        net_drift = abs(v_net - e_net)

        reasons: List[str] = []
        if hedge_mode:
            if long_drift > amount_step:
                reasons.append(
                    f"hedge_long_drift: virtual={v_long} vs exchange={e_long} (diff={long_drift} > {amount_step})"
                )
            if short_drift > amount_step:
                reasons.append(
                    f"hedge_short_drift: virtual={v_short} vs exchange={e_short} (diff={short_drift} > {amount_step})"
                )
        else:
            if net_drift > amount_step:
                reasons.append(
                    f"oneway_net_drift: virtual={v_net} vs exchange={e_net} (diff={net_drift} > {amount_step})"
                )

        ok = len(reasons) == 0
        report = VirtualReconcileReport(
            ok=ok,
            auto_paused=not ok,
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
            amount_step=amount_step,
            reasons=tuple(reasons),
        )
        self.last_reconcile = report
        return report

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "v3.2",
            "account_id": self.account_id,
            "symbol": self.symbol,
            "default_leverage": str(self.default_leverage),
            "positions": {
                sid: pos.to_dict() for sid, pos in sorted(self.positions.items())
            },
        }

    def save(self) -> None:
        """Atomically persist ledger JSON via tempfile -> flush + fsync -> os.replace."""
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.state_path.parent),
            prefix=f".{self.state_path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.state_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def load(self) -> None:
        """Load persisted ledger JSON from ``self.state_path``."""
        if self.state_path is None or not self.state_path.exists():
            return
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Invalid virtual ledger JSON at {self.state_path}")
        raw_pos = raw.get("positions") or {}
        if isinstance(raw_pos, Mapping):
            for sid, item in raw_pos.items():
                if isinstance(item, Mapping):
                    pos = VirtualStrategyPosition.from_dict(item)
                    self.positions[str(sid)] = pos

    def summary(self, mark_price: Optional[Union[Decimal, float]] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "account_id": self.account_id,
            "symbol": self.symbol,
            "strategies": {},
        }
        for sid, pos in sorted(self.positions.items()):
            out["strategies"][sid] = {
                "lifecycle": pos.lifecycle.value,
                "side": pos.side or "flat",
                "qty": str(pos.qty),
                "entry_price": str(pos.entry_price),
                "hard_sl": str(pos.hard_sl) if pos.hard_sl is not None else None,
            }
        if mark_price is not None:
            out["gross_notional"] = str(self.gross_notional(mark_price))
            out["e_drain"] = str(self.compute_e_drain(mark_price))
        return out
