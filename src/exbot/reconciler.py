# -*- coding: utf-8 -*-
"""对账与持仓漂移检测及自愈修复模块（P2-02 / P1-02）。

从 ``runner.py`` 拆分而来，封装对账计算与受控修复：
* :class:`ReconcileSummary` 对账摘要数据类；
* :func:`compute_expected_positions` 本地活跃意图聚合预期持仓；
* :func:`detect_position_drifts` 交易所实际持仓与本地预期三元组 ``(symbol, side, qty)`` 漂移比对；
* :func:`detect_orphan_orders` 未知孤儿挂单识别；
* :func:`calc_realized_pnl` 已实现盈亏计算（含 ``contract_size`` 折算）；
* :class:`RepairResult` / :func:`repair_account_state` （P1-02）：
  ``exbot reconcile --repair --mode {adopt,flatten} [--dry-run] [--confirm]``。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
import inspect
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows only
    fcntl = None  # type: ignore[assignment]

from exexec.models import ZERO, MarginMode, MarketPrecision, Side

from .intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
from .planner import PlannedOrder, default_precision_for_symbol
from .store import IntentRecord, IntentStore

logger = logging.getLogger(__name__)

__all__ = [
    "ReconcileSummary",
    "RepairResult",
    "compute_expected_positions",
    "detect_position_drifts",
    "detect_orphan_orders",
    "calc_realized_pnl",
    "acquire_repair_state_lock",
    "repair_account_state",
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


# ---------------------------------------------------------------------------
# P1-02: exbot reconcile --repair (--mode adopt|flatten, --dry-run, --confirm)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepairResult:
    """``exbot reconcile --repair`` 的结构化执行/预览结果。"""

    mode: str
    dry_run: bool
    executed: bool
    account_id: str
    position_drifts: Tuple[Dict[str, Any], ...] = ()
    orphan_orders: Tuple[Dict[str, Any], ...] = ()
    exchange_positions: Tuple[Dict[str, Any], ...] = ()
    exchange_open_orders: Tuple[Dict[str, Any], ...] = ()
    actions_planned: Tuple[Dict[str, Any], ...] = ()
    actions_executed: Tuple[Dict[str, Any], ...] = ()
    errors: Tuple[Dict[str, Any], ...] = ()

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "dry_run": self.dry_run,
            "executed": self.executed,
            "account_id": self.account_id,
            "has_errors": self.has_errors,
            "position_drifts": list(self.position_drifts),
            "orphan_orders": list(self.orphan_orders),
            "exchange_positions": list(self.exchange_positions),
            "exchange_open_orders": list(self.exchange_open_orders),
            "actions_planned": list(self.actions_planned),
            "actions_executed": list(self.actions_executed),
            "errors": list(self.errors),
        }


def _lock_nonblocking(fh: Any) -> None:
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    import msvcrt  # pragma: no cover - Windows only

    fh.seek(0)
    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)


def _unlock_file(fh: Any) -> None:
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return
    import msvcrt  # pragma: no cover - Windows only

    fh.seek(0)
    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def acquire_repair_state_lock(
    state_db_path: Optional[Union[str, Path]],
) -> Iterator[Optional[Path]]:
    """检查并持有状态库排他 ``.lock`` 文件，若主交易进程正在运行则 fail-fast 抛出 ``RuntimeError``。"""
    if state_db_path is None:
        yield None
        return
    raw = str(state_db_path).strip()
    if not raw or raw == ":memory:":
        yield None
        return
    resolved = Path(raw).resolve()
    lock_path = Path(f"{resolved}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        try:
            _lock_nonblocking(fh)
        except OSError as exc:
            raise RuntimeError(
                f"状态库排他锁被占用，主交易进程可能仍在运行，拒绝执行 reconcile --repair: {lock_path} ({exc})"
            ) from exc
        yield lock_path
    finally:
        try:
            _unlock_file(fh)
        except OSError as exc:
            logger.warning("释放 repair 排他锁失败 (%s): %s", lock_path, exc)
        try:
            fh.close()
        except OSError as exc:
            logger.warning("关闭 repair 锁文件失败 (%s): %s", lock_path, exc)


def _normalize_pos_side(pos: Any) -> str:
    pos_side = str(getattr(pos, "side", "") or "").lower().strip()
    if pos_side in ("long", "short"):
        return pos_side
    contracts = Decimal(str(getattr(pos, "contracts", "0") or "0"))
    return "long" if contracts >= ZERO else "short"


def _symbol_slug(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", str(symbol or "SYM")).lower()[:12] or "sym"


def _rewrite_virtual_ledger_atomically(
    virtual_ledger_path: Optional[Union[str, Path]],
    account_id: str,
    adopted_entries: Sequence[Tuple[str, str, Decimal, Decimal, str, str]],
    *,
    now_ms: int,
    store: Optional[Any] = None,
    virtual_ledger_backend: str = "json",
) -> None:
    """使用 ``PersistentVirtualLedger`` 原子重建或清空虚拟账本（支持 JSON 与 SQLite 双源同步）。

    当 ``virtual_ledger_backend == "sqlite"`` 且传入 ``store`` 时：
    - 在单个事务内先清空 ``account_id`` 的旧 ``virtual_positions`` 行，再写入新真值；
    - 同步导出只读 ``virtual_ledger.json`` 快照（若提供了 ``virtual_ledger_path``），杜绝脑裂。
    """
    from .virtual_ledger import PersistentVirtualLedger

    norm_backend = str(virtual_ledger_backend or "json").strip().lower()
    if norm_backend not in ("json", "sqlite"):
        raise ValueError(
            f"不支持的 virtual_ledger_backend={virtual_ledger_backend!r}，仅支持 'json' 或 'sqlite'"
        )
    use_sqlite = norm_backend == "sqlite" and store is not None

    primary_sym = adopted_entries[0][0] if adopted_entries else "BTC/USDT:USDT"
    strategy_ids: Sequence[str] = (
        () if use_sqlite else sorted({entry[4] for entry in adopted_entries} or {"RECONCILE_ADOPT"})
    )
    vl = PersistentVirtualLedger(
        state_path=virtual_ledger_path,
        symbol=primary_sym,
        account_id=account_id,
        strategy_ids=strategy_ids,
        auto_load=False,
        store=store if use_sqlite else None,
        export_json_snapshot=True,
    )
    for sym, side_str, abs_qty, entry_px, strat_id, intent_id in adopted_entries:
        signed_qty = abs_qty if side_str == "long" else -abs_qty
        vl.record_fill(
            strat_id,
            signed_qty=signed_qty,
            price=entry_px,
            symbol=sym,
            intent_id=intent_id,
            ts_ms=now_ms,
        )
    if use_sqlite and not adopted_entries:
        del_fn = getattr(store, "delete_virtual_positions_for_account", None)
        if callable(del_fn):
            del_fn(account_id)
        else:
            vl.save()
            return
        if virtual_ledger_path is not None:
            vl.export_snapshot(virtual_ledger_path)
        return
    vl.save()


async def _fetch_exchange_open_orders(
    backend: Any,
    symbols: Sequence[str],
) -> List[Any]:
    fetch_fn = getattr(backend, "fetch_open_orders", None)
    if not callable(fetch_fn):
        return []
    seen_ids: Set[str] = set()
    orders: List[Any] = []
    if symbols:
        for sym in symbols:
            res = await fetch_fn(sym)
            for o in res or ():
                if o.id not in seen_ids:
                    seen_ids.add(o.id)
                    orders.append(o)
    else:
        res = await fetch_fn(None)
        for o in res or ():
            if o.id not in seen_ids:
                seen_ids.add(o.id)
                orders.append(o)
    return orders


async def _close_exchange_position_reduce_only(
    backend: Any,
    symbol: str,
    pos_side: str,
    abs_qty: Decimal,
    *,
    hedge_mode: bool,
    client_id: str,
) -> Any:
    exit_side = Side.SELL if pos_side == "long" else Side.BUY
    close_fn = getattr(backend, "close_position_market", None)
    if callable(close_fn):
        kwargs: Dict[str, Any] = {}
        try:
            sig = inspect.signature(close_fn)
            if "position_side" in sig.parameters and hedge_mode:
                kwargs["position_side"] = pos_side
            if "client_id" in sig.parameters:
                kwargs["client_id"] = client_id
        except (TypeError, ValueError):
            if hedge_mode:
                kwargs["position_side"] = pos_side
        return await close_fn(symbol, exit_side, abs_qty, **kwargs)

    place_fn = getattr(backend, "place_order", None)
    if not callable(place_fn):
        raise RuntimeError("backend 不支持 close_position_market 或 place_order")
    order = PlannedOrder(
        role="reconcile_flatten",
        symbol=symbol,
        side=exit_side,
        order_type="market",
        qty=abs_qty,
        price=None,
        trigger_price=None,
        reduce_only=True,
        post_only=False,
        client_id=client_id,
        position_side=pos_side if hedge_mode else None,
    )
    return await place_fn(order)


async def repair_account_state(
    *,
    store: IntentStore,
    backend: Any,
    mode: str,
    dry_run: bool = True,
    account_id: str = "default",
    symbols: Optional[Sequence[str]] = None,
    virtual_ledger_path: Optional[Union[str, Path]] = None,
    virtual_ledger_backend: Optional[str] = None,
    state_db_path: Optional[Union[str, Path]] = None,
    check_lock: bool = True,
    hedge_mode: bool = True,
    exchange: str = "binance",
    margin_mode: MarginMode = MarginMode.CROSS,
    now_ms: Optional[int] = None,
) -> RepairResult:
    """P1-02: 以交易所真值执行 ``adopt`` 或 ``flatten`` 对账修复（支持 ``dry_run`` 预览与 ``.lock`` 排他校验）。"""
    norm_mode = str(mode or "").strip().lower()
    if norm_mode not in ("adopt", "flatten"):
        raise ValueError(f"不支持的修复模式 {mode!r}，仅支持 'adopt' 或 'flatten'")

    ts_ms = int(now_ms) if now_ms is not None else int(time.time() * 1000)
    resolved_db_path = state_db_path if state_db_path is not None else getattr(store, "db_path", None)
    if virtual_ledger_backend is not None:
        resolved_vl_backend = str(virtual_ledger_backend).strip().lower()
        if resolved_vl_backend not in ("json", "sqlite"):
            raise ValueError(
                f"不支持的 virtual_ledger_backend={virtual_ledger_backend!r}，仅支持 'json' 或 'sqlite'"
            )
    else:
        list_vp_fn = getattr(store, "list_virtual_positions", None)
        has_sqlite_vp = bool(callable(list_vp_fn) and list_vp_fn(account_id=account_id))
        resolved_vl_backend = "sqlite" if has_sqlite_vp else "json"
    should_sync_vl = virtual_ledger_path is not None or resolved_vl_backend == "sqlite"

    lock_cm = acquire_repair_state_lock(resolved_db_path) if check_lock else _null_lock_cm()
    with lock_cm:
        active_records = list(store.list_non_terminal_intents(account_id=account_id))
        expected = compute_expected_positions(active_records)

        fetch_pos_fn = getattr(backend, "fetch_positions", None)
        raw_positions = list(await fetch_pos_fn() or ()) if callable(fetch_pos_fn) else []
        live_positions = [
            p for p in raw_positions if abs(Decimal(str(getattr(p, "contracts", "0") or "0"))) > ZERO
        ]

        target_symbols: List[str] = []
        for s in list(symbols or ()):
            if s and s not in target_symbols:
                target_symbols.append(s)
        for rec in active_records:
            if rec.intent.symbol not in target_symbols:
                target_symbols.append(rec.intent.symbol)
        for pos in live_positions:
            if pos.symbol not in target_symbols:
                target_symbols.append(pos.symbol)

        open_orders = await _fetch_exchange_open_orders(backend, target_symbols)

        known_ids: Set[str] = set()
        for rec in active_records:
            for oid in rec.get_entry_order_ids():
                known_ids.add(oid)
            if rec.stop_order_id:
                known_ids.add(rec.stop_order_id)
            for tp_id in rec.tp_order_ids:
                known_ids.add(tp_id)

        position_drifts = detect_position_drifts(live_positions, expected)
        orphan_orders: List[Dict[str, Any]] = []
        orders_by_sym: Dict[str, List[Any]] = {}
        for o in open_orders:
            orders_by_sym.setdefault(o.symbol, []).append(o)
        for sym, sym_orders in orders_by_sym.items():
            orphan_orders.extend(detect_orphan_orders(sym_orders, known_ids, sym))

        ex_pos_dicts = [
            {
                "symbol": p.symbol,
                "side": _normalize_pos_side(p),
                "contracts": str(abs(Decimal(str(p.contracts)))),
                "entry_price": str(p.entry_price) if p.entry_price is not None else None,
            }
            for p in live_positions
        ]
        ex_order_dicts = [
            {
                "symbol": o.symbol,
                "order_id": o.id,
                "client_id": o.client_id,
                "side": str(o.side),
                "amount": str(o.amount),
                "price": str(o.price) if o.price is not None else None,
            }
            for o in open_orders
        ]

        actions_planned: List[Dict[str, Any]] = []
        actions_executed: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []

        if norm_mode == "adopt":
            ex_by_key: Dict[Tuple[str, str], Tuple[Decimal, Decimal]] = {}
            for p in live_positions:
                side_str = _normalize_pos_side(p)
                abs_qty = abs(Decimal(str(p.contracts)))
                px = (
                    Decimal(str(p.entry_price))
                    if getattr(p, "entry_price", None) is not None
                    else Decimal("0")
                )
                key = (p.symbol, side_str)
                if key in ex_by_key:
                    prev_qty, prev_px = ex_by_key[key]
                    tot_qty = prev_qty + abs_qty
                    avg_px = (
                        (prev_qty * prev_px + abs_qty * px) / tot_qty
                        if tot_qty > ZERO
                        else prev_px
                    )
                    ex_by_key[key] = (tot_qty, avg_px)
                else:
                    ex_by_key[key] = (abs_qty, px)

            recs_by_key: Dict[Tuple[str, str], List[IntentRecord]] = {}
            for rec in active_records:
                rec_side = "long" if rec.intent.direction == TradeDirection.LONG else "short"
                recs_by_key.setdefault((rec.intent.symbol, rec_side), []).append(rec)

            # Plan closing stale local intents whose leg no longer exists on exchange
            stale_recs: List[IntentRecord] = []
            for key, recs in recs_by_key.items():
                if key not in ex_by_key:
                    for rec in recs:
                        stale_recs.append(rec)
                        actions_planned.append(
                            {
                                "action": "close_stale_intent",
                                "intent_id": rec.intent_id,
                                "symbol": rec.intent.symbol,
                                "side": key[1],
                                "reason": "reconcile_repair_adopt_writeoff",
                            }
                        )

            # Plan adopting / aligning each exchange leg
            adopt_leg_plans: List[Dict[str, Any]] = []
            for (sym, side_str), (abs_qty, entry_px) in ex_by_key.items():
                matching = recs_by_key.get((sym, side_str), [])
                if len(matching) == 1:
                    rec = matching[0]
                    plan = {
                        "action": "align_intent_qty",
                        "intent_id": rec.intent_id,
                        "symbol": sym,
                        "side": side_str,
                        "from_qty": rec.filled_qty,
                        "to_qty": str(abs_qty),
                        "entry_price": str(entry_px),
                        "strategy_id": rec.strategy_id or "RECONCILE_ADOPT",
                    }
                    actions_planned.append(plan)
                    adopt_leg_plans.append({"kind": "align", "rec": rec, "qty": abs_qty, "px": entry_px, "side": side_str, "symbol": sym})
                else:
                    for rec in matching:
                        stale_recs.append(rec)
                        actions_planned.append(
                            {
                                "action": "close_superseded_intent",
                                "intent_id": rec.intent_id,
                                "symbol": sym,
                                "side": side_str,
                                "reason": "reconcile_repair_adopt_replaced",
                            }
                        )
                    new_id = f"adopt-{account_id}-{_symbol_slug(sym)}-{side_str}-{ts_ms}"
                    plan = {
                        "action": "create_adopted_intent",
                        "intent_id": new_id,
                        "symbol": sym,
                        "side": side_str,
                        "qty": str(abs_qty),
                        "entry_price": str(entry_px),
                        "strategy_id": "RECONCILE_ADOPT",
                    }
                    actions_planned.append(plan)
                    adopt_leg_plans.append({"kind": "create", "intent_id": new_id, "qty": abs_qty, "px": entry_px, "side": side_str, "symbol": sym})

            if should_sync_vl:
                actions_planned.append(
                    {
                        "action": "rebuild_virtual_ledger",
                        "path": str(virtual_ledger_path) if virtual_ledger_path is not None else None,
                        "legs_count": len(ex_by_key),
                        "backend": resolved_vl_backend,
                    }
                )

            if not dry_run:
                for rec in stale_recs:
                    rec.status = IntentStatus.CLOSED
                    rec.closed_qty = rec.filled_qty
                    rec.stop_order_id = None
                    rec.sl_covered_qty = "0"
                    rec.reject_reason = "reconcile_repair_adopt_writeoff"
                    rec.updated_ts_ms = ts_ms
                    store.upsert_intent_with_event(
                        rec,
                        "reconcile_repair_adopt_writeoff",
                        {"mode": "adopt", "account_id": account_id},
                        ts_ms=ts_ms,
                    )
                    actions_executed.append(
                        {"action": "close_stale_intent", "intent_id": rec.intent_id}
                    )

                adopted_vl_entries: List[Tuple[str, str, Decimal, Decimal, str, str]] = []
                for lp in adopt_leg_plans:
                    sym = lp["symbol"]
                    side_str = lp["side"]
                    abs_qty: Decimal = lp["qty"]
                    entry_px: Decimal = lp["px"]
                    if lp["kind"] == "align":
                        rec = lp["rec"]
                        rec.status = IntentStatus.ACTIVE
                        rec.filled_qty = str(abs_qty)
                        rec.closed_qty = "0"
                        if entry_px > ZERO:
                            rec.avg_entry_price = str(entry_px)
                        rec.updated_ts_ms = ts_ms
                        store.upsert_intent_with_event(
                            rec,
                            "reconcile_repair_adopt_aligned",
                            {"filled_qty": str(abs_qty), "entry_price": str(entry_px)},
                            ts_ms=ts_ms,
                        )
                        strat_id = rec.strategy_id or "RECONCILE_ADOPT"
                        eff_px = entry_px if entry_px > ZERO else Decimal(rec.avg_entry_price or "1")
                        adopted_vl_entries.append((sym, side_str, abs_qty, eff_px, strat_id, rec.intent_id))
                        actions_executed.append(
                            {"action": "align_intent_qty", "intent_id": rec.intent_id, "qty": str(abs_qty)}
                        )
                    else:
                        direction = TradeDirection.LONG if side_str == "long" else TradeDirection.SHORT
                        eff_px = entry_px if entry_px > ZERO else Decimal("1")
                        # 保守默认止损（长仓 -5%、空仓 +5%），后续需人工或自愈补挂真实保护单
                        fallback_sl = (
                            eff_px * Decimal("0.95")
                            if direction == TradeDirection.LONG
                            else eff_px * Decimal("1.05")
                        )
                        notional = abs_qty * eff_px
                        adopted_intent = TradeIntent(
                            intent_id=lp["intent_id"],
                            exchange=exchange,
                            symbol=sym,
                            market_type=margin_mode,
                            direction=direction,
                            execution_mode=ExecutionMode.MARKET,
                            stop_loss=fallback_sl,
                            risk_budget_quote=max(Decimal("1"), notional * Decimal("0.05")),
                            max_notional_quote=max(Decimal("1"), notional),
                            entry_price=eff_px,
                            thesis="reconcile_repair_adopt",
                            dry_run=False,
                            account_id=account_id,
                            strategy_id="RECONCILE_ADOPT",
                        )
                        new_rec = IntentRecord(
                            intent_id=lp["intent_id"],
                            status=IntentStatus.ACTIVE,
                            intent=adopted_intent,
                            dry_run=False,
                            suggested_qty=str(abs_qty),
                            effective_leverage="1",
                            filled_qty=str(abs_qty),
                            closed_qty="0",
                            avg_entry_price=str(eff_px),
                            activated_ts_ms=ts_ms,
                            created_ts_ms=ts_ms,
                            updated_ts_ms=ts_ms,
                            account_id=account_id,
                            strategy_id="RECONCILE_ADOPT",
                        )
                        store.upsert_intent_with_event(
                            new_rec,
                            "reconcile_repair_adopted",
                            {"symbol": sym, "side": side_str, "qty": str(abs_qty), "entry_price": str(eff_px)},
                            ts_ms=ts_ms,
                        )
                        adopted_vl_entries.append((sym, side_str, abs_qty, eff_px, "RECONCILE_ADOPT", lp["intent_id"]))
                        actions_executed.append(
                            {"action": "create_adopted_intent", "intent_id": lp["intent_id"], "qty": str(abs_qty)}
                        )

                if should_sync_vl:
                    _rewrite_virtual_ledger_atomically(
                        virtual_ledger_path,
                        account_id,
                        adopted_vl_entries,
                        now_ms=ts_ms,
                        store=store,
                        virtual_ledger_backend=resolved_vl_backend,
                    )
                    actions_executed.append(
                        {
                            "action": "rebuild_virtual_ledger",
                            "path": str(virtual_ledger_path) if virtual_ledger_path is not None else None,
                            "backend": resolved_vl_backend,
                        }
                    )

        else:
            # norm_mode == "flatten"
            for o in open_orders:
                actions_planned.append(
                    {
                        "action": "cancel_open_order",
                        "symbol": o.symbol,
                        "order_id": o.id,
                    }
                )
            for p in live_positions:
                side_str = _normalize_pos_side(p)
                abs_qty = abs(Decimal(str(p.contracts)))
                actions_planned.append(
                    {
                        "action": "flatten_position_market_reduce_only",
                        "symbol": p.symbol,
                        "side": side_str,
                        "qty": str(abs_qty),
                    }
                )
            for rec in active_records:
                actions_planned.append(
                    {
                        "action": "close_local_intent",
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "reason": "reconcile_repair_flatten",
                    }
                )
            if should_sync_vl:
                actions_planned.append(
                    {
                        "action": "clear_virtual_ledger",
                        "path": str(virtual_ledger_path) if virtual_ledger_path is not None else None,
                        "backend": resolved_vl_backend,
                    }
                )

            if not dry_run:
                # 1. Cancel all open orders
                cancel_all_fn = getattr(backend, "cancel_all_orders", None)
                cancel_one_fn = getattr(backend, "cancel_order", None)
                canceled_syms: Set[str] = set()
                if callable(cancel_all_fn) and target_symbols:
                    for sym in target_symbols:
                        try:
                            await cancel_all_fn(sym)
                            canceled_syms.add(sym)
                            actions_executed.append(
                                {"action": "cancel_all_orders", "symbol": sym}
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("reconcile flatten cancel_all_orders(%s) 失败: %s", sym, exc)
                            errors.append({"action": "cancel_all_orders", "symbol": sym, "error": str(exc)})
                for o in open_orders:
                    if o.symbol in canceled_syms:
                        continue
                    if callable(cancel_one_fn):
                        try:
                            await cancel_one_fn(o.id, o.symbol)
                            actions_executed.append(
                                {"action": "cancel_open_order", "symbol": o.symbol, "order_id": o.id}
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("reconcile flatten cancel_order(%s) 失败: %s", o.id, exc)
                            errors.append({"action": "cancel_open_order", "order_id": o.id, "error": str(exc)})

                # 2. Reduce-only market close all exchange positions
                for idx, p in enumerate(live_positions):
                    side_str = _normalize_pos_side(p)
                    abs_qty = abs(Decimal(str(p.contracts)))
                    cid = f"flt{_symbol_slug(p.symbol)[:8]}{ts_ms % 1000000}{idx}"[:32]
                    try:
                        res = await _close_exchange_position_reduce_only(
                            backend,
                            p.symbol,
                            side_str,
                            abs_qty,
                            hedge_mode=hedge_mode,
                            client_id=cid,
                        )
                        actions_executed.append(
                            {
                                "action": "flatten_position_market_reduce_only",
                                "symbol": p.symbol,
                                "side": side_str,
                                "qty": str(abs_qty),
                                "order_id": getattr(res, "id", None),
                            }
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("reconcile flatten 平仓失败 (%s %s): %s", p.symbol, side_str, exc)
                        errors.append(
                            {
                                "action": "flatten_position_market_reduce_only",
                                "symbol": p.symbol,
                                "side": side_str,
                                "error": str(exc),
                            }
                        )

                # 3. Write off all local non-terminal intents
                for rec in active_records:
                    rec.status = IntentStatus.CLOSED
                    rec.closed_qty = rec.filled_qty
                    rec.stop_order_id = None
                    rec.sl_covered_qty = "0"
                    rec.reject_reason = "reconcile_repair_flatten"
                    rec.updated_ts_ms = ts_ms
                    store.upsert_intent_with_event(
                        rec,
                        "reconcile_repair_flatten",
                        {"mode": "flatten", "account_id": account_id},
                        ts_ms=ts_ms,
                    )
                    actions_executed.append(
                        {"action": "close_local_intent", "intent_id": rec.intent_id}
                    )

                # 4. Atomically clear virtual_positions (SQLite when enabled) & virtual_ledger.json
                if should_sync_vl:
                    _rewrite_virtual_ledger_atomically(
                        virtual_ledger_path,
                        account_id,
                        (),
                        now_ms=ts_ms,
                        store=store,
                        virtual_ledger_backend=resolved_vl_backend,
                    )
                    actions_executed.append(
                        {
                            "action": "clear_virtual_ledger",
                            "path": str(virtual_ledger_path) if virtual_ledger_path is not None else None,
                            "backend": resolved_vl_backend,
                        }
                    )

        return RepairResult(
            mode=norm_mode,
            dry_run=bool(dry_run),
            executed=not bool(dry_run),
            account_id=account_id,
            position_drifts=tuple(position_drifts),
            orphan_orders=tuple(orphan_orders),
            exchange_positions=tuple(ex_pos_dicts),
            exchange_open_orders=tuple(ex_order_dicts),
            actions_planned=tuple(actions_planned),
            actions_executed=tuple(actions_executed),
            errors=tuple(errors),
        )


@contextmanager
def _null_lock_cm() -> Iterator[None]:
    yield None
