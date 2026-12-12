# -*- coding: utf-8 -*-
"""保护单与紧急风控平仓管理器（ProtectionManager，P2-05）。

从 ``runner.py`` 渐进抽离，统一收敛：
* SL/TP 首次挂载与部分成交扩容（:meth:`mount_sl_order` / :meth:`expand_sl_protection`）；
* TP1 成交后止损保本上移（:meth:`maybe_move_sl_to_breakeven`）；
* ATR 追踪止损与显式止损价更新（:meth:`update_trailing_stop_impl` / :meth:`update_stop_loss_price_impl` / :meth:`evaluate_trailing_stops`）；
* 缺失止损自愈与无保护裸仓紧急市价平仓（:meth:`heal_missing_stop_loss` / :meth:`emergency_close_unprotected`）。
"""

from __future__ import annotations

import logging
import time
from decimal import Decimal
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from exexec.exchanges.common import floor_to_step, quantize_to_step
from exexec.models import ZERO, MarketPrecision, OrderResult, OrderStatus, Side, to_decimal

from .virtual_ledger import compute_safe_close_qty
from .intent import TradeDirection
from .planner import (
    PlannedOrder,
    _build_sl_order,
    _stop_limit_price,
    default_precision_for_symbol,
    make_client_id,
)
from .store import IntentRecord, IntentStatus
from .trailing import compute_breakeven_stop_price, compute_trailing_stop_price

logger = logging.getLogger(__name__)

ONE = Decimal("1")

__all__ = ["ProtectionManager"]


def _runner_mod() -> Any:
    from . import runner as _rm
    return _rm


def _ensure_sl_order_accepted(sl_res: OrderResult) -> OrderResult:
    return _runner_mod()._ensure_sl_order_accepted(sl_res)


def _extract_leg_position_qty(*args: Any, **kwargs: Any) -> Decimal:
    return _runner_mod()._extract_leg_position_qty(*args, **kwargs)


def _is_reduce_only_no_position_error(
    exc: Optional[BaseException] = None,
    order_res: Optional[OrderResult] = None,
) -> bool:
    return _runner_mod()._is_reduce_only_no_position_error(exc=exc, order_res=order_res)


def _scoped_prefix(*args: Any, **kwargs: Any) -> str:
    return _runner_mod()._scoped_prefix(*args, **kwargs)



def _parse_bool_flag(val: Any) -> bool:
    """将交易所 raw 字段中的布尔标记安全归一化。"""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    if isinstance(val, (int, Decimal)):
        return val != 0
    return False


def _is_close_position_order(ord_res: Optional[OrderResult]) -> bool:
    """识别交易所 closePosition=True 形态的止损单（如 Binance 返回 origQty=0）。"""
    if ord_res is None:
        return False
    raw = getattr(ord_res, "raw", None)
    if isinstance(raw, Mapping):
        if _parse_bool_flag(raw.get("closePosition")) or _parse_bool_flag(raw.get("close_position")):
            return True
        info = raw.get("info")
        if isinstance(info, Mapping):
            if _parse_bool_flag(info.get("closePosition")) or _parse_bool_flag(info.get("close_position")):
                return True
    stop_px = getattr(ord_res, "stop_price", None)
    amt = getattr(ord_res, "amount", None)
    if stop_px is not None and stop_px > ZERO and (amt is None or amt <= ZERO):
        return True
    return False


def _safe_decimal(val: Any) -> Decimal:
    if val is None or val == "":
        return ZERO
    try:
        d = to_decimal(val)
        return d if d is not None else ZERO
    except Exception:  # noqa: BLE001
        return ZERO


class ProtectionManager:
    """统一收敛 ExecutionRunner 的 SL/TP 保护挂载、扩容、保本、追踪与裸仓紧急平仓逻辑。"""

    def __init__(self, runner: Any) -> None:
        self.runner = runner

    async def mount_sl_order(
        self,
        rec: IntentRecord,
        *,
        qty: Decimal,
        precision: MarketPrecision,
        now_ms: int,
        stop_price: Optional[Decimal] = None,
        client_id_suffix: str = "sl",
        emergency_reason: str = "sl_mount_failed",
    ) -> Optional[OrderResult]:
        """统一入口：首次挂载原生止损单并验证 ACK；失败时立即对裸仓执行紧急平仓。"""
        runner = self.runner
        if qty <= ZERO:
            return None
        eff_stop = stop_price if stop_price is not None else rec.intent.stop_loss
        suffix_arg = client_id_suffix if (client_id_suffix and client_id_suffix != "sl") else None
        sl_req = _build_sl_order(
            rec.intent,
            qty,
            eff_stop,
            precision,
            suffix=suffix_arg,
            hedge_mode=runner.hedge_mode,
            client_id_prefix=runner.client_id_prefix,
        )
        try:
            sl_res = await runner.backend.place_order(sl_req)
            _ensure_sl_order_accepted(sl_res)
            rec.stop_order_id = sl_res.id
            rec.sl_covered_qty = str(qty)
            rec.client_order_ids["sl"] = sl_req.client_id
            rec.updated_ts_ms = now_ms
            runner.store.upsert_intent(rec)
            return sl_res
        except Exception as exc:  # noqa: BLE001
            runner._record_api_error("mount_sl_order", str(exc), exc=exc)
            await self.emergency_close_unprotected(
                rec,
                qty=qty,
                reason=emergency_reason,
                error=str(exc),
                now_ms=now_ms,
                contract_size=precision.contract_size or ONE,
            )
            return None

    async def expand_sl_protection(
        self,
        rec: IntentRecord,
        *,
        expected_rem_qty: Decimal,
        precision: MarketPrecision,
        now_ms: int,
    ) -> bool:
        """统一入口（P0-02）：当已覆盖止损量不足时先挂新 SL、ACK 后撤旧 SL；失败紧急平仓差额。"""
        runner = self.runner
        sl_covered = Decimal(getattr(rec, "sl_covered_qty", "0") or "0")
        uncovered = expected_rem_qty - sl_covered
        if uncovered < precision.amount_step:
            return False
        old_sl_id = rec.stop_order_id
        raw_cur_stop = (rec.client_order_ids or {}).get("current_stop_price")
        eff_stop = Decimal(raw_cur_stop) if raw_cur_stop else rec.intent.stop_loss
        sl_req = _build_sl_order(
            rec.intent,
            expected_rem_qty,
            eff_stop,
            precision,
            suffix=f"slx{now_ms % 100000}",
            hedge_mode=runner.hedge_mode,
            client_id_prefix=runner.client_id_prefix,
        )
        try:
            new_sl = await runner.backend.place_order(sl_req)
            _ensure_sl_order_accepted(new_sl)
            rec.stop_order_id = new_sl.id
            rec.sl_covered_qty = str(expected_rem_qty)
            rec.client_order_ids["sl"] = sl_req.client_id
            rec.updated_ts_ms = now_ms
            runner.store.upsert_intent(rec)
            if old_sl_id and old_sl_id != new_sl.id:
                try:
                    await runner.backend.cancel_order(old_sl_id, rec.intent.symbol)
                except Exception as cancel_exc:  # noqa: BLE001
                    logger.warning(
                        "expand_sl_protection 撤旧止损单 %s 失败（新止损已生效）: %s",
                        old_sl_id,
                        cancel_exc,
                    )
            return True
        except Exception as exc:  # noqa: BLE001
            runner._record_api_error("expand_sl_protection", str(exc), exc=exc)
            await self.emergency_close_unprotected(
                rec,
                qty=uncovered,
                reason="sl_expand_failed",
                error=str(exc),
                now_ms=now_ms,
                contract_size=precision.contract_size or ONE,
            )
            return False

    async def maybe_move_sl_to_breakeven(
        self,
        rec: IntentRecord,
        *,
        remaining_qty: Decimal,
        precision: MarketPrecision,
        now_ms: int,
    ) -> bool:
        """统一入口：TP1 成交后将剩余仓位止损单向移动至保本价。"""
        runner = self.runner
        if remaining_qty <= ZERO or not rec.avg_entry_price:
            return False
        entry_px = Decimal(rec.avg_entry_price)
        raw_cur_sl = (rec.client_order_ids or {}).get("current_stop_price")
        cur_sl = Decimal(raw_cur_sl) if raw_cur_sl else rec.intent.stop_loss
        q_be = compute_breakeven_stop_price(
            rec.intent.direction,
            avg_entry_price=entry_px,
            current_stop=cur_sl,
            fee_buffer=runner.config.breakeven_fee_buffer,
            price_tick=precision.price_tick,
        )
        if q_be is None:
            return False
        await self.update_stop_loss_price_impl(
            rec.intent_id,
            new_stop_price=q_be,
            reason="tp1_breakeven",
            precision=precision,
            ts_ms=now_ms,
        )
        return True

    async def emergency_close_unprotected(
        self,
        rec: IntentRecord,
        *,
        qty: Decimal,
        reason: str,
        error: Optional[str],
        now_ms: int,
        contract_size: Decimal = ONE,
        prior_exit_orders: Optional[Sequence[OrderResult]] = None,
    ) -> Optional[IntentRecord]:
        """对无止损保护的持仓执行紧急市价平仓并回写已实现盈亏。

        ``prior_exit_orders`` —— 本次平仓之前已经成交的退出单（止盈）。
        必须一并计入已实现盈亏，否则会覆盖掉已落袋的止盈盈亏，导致日内亏损
        熔断少计亏损（审计复核高危项）。

        返回关闭后的记录；后端不支持市价平仓或平仓失败时返回 ``None``，
        由调用方继续上抛/告警。
        """
        runner = self.runner
        if qty <= ZERO:
            return None
        close_fn = getattr(runner.backend, "close_position_market", None)
        if not callable(close_fn):
            runner.store.record_event(
                rec.intent_id,
                "critical_unprotected_position",
                {
                    "filled_qty": str(qty),
                    "reason": f"{reason}:no_market_close_backend",
                    "error": error,
                },
                ts_ms=now_ms,
            )
            await runner._notify(
                "error",
                "裸仓保护失败：后端不支持市价平仓",
                {
                    "intent_id": rec.intent_id,
                    "symbol": rec.intent.symbol,
                    "qty": str(qty),
                    "reason": reason,
                },
            )
            return None

        exit_side = Side.SELL if rec.intent.direction == TradeDirection.LONG else Side.BUY
        em_close_cid = runner._next_close_client_id(rec, "emergency_close")
        try:
            _t0_em_u = time.perf_counter()
            close_res = await runner._call_close_position_market(
                close_fn,
                rec.intent,
                exit_side,
                qty,
                client_id=em_close_cid,
            )
            _em_u_latency_ms = (time.perf_counter() - _t0_em_u) * 1000.0
            runner._observe_order_latency(_em_u_latency_ms)
            close_res = await runner._resolve_exit_fill(close_res, rec.intent.symbol)
        except Exception as close_exc:
            runner._record_api_error("emergency_close_market", str(close_exc), exc=close_exc)
            runner.store.record_event(
                rec.intent_id,
                "critical_unprotected_position",
                {
                    "filled_qty": str(qty),
                    "reason": f"{reason}:emergency_close_failed",
                    "error": str(close_exc),
                    "trigger_error": error,
                },
                ts_ms=now_ms,
            )
            await runner._notify(
                "error",
                "裸仓保护失败：紧急市价平仓被拒",
                {
                    "intent_id": rec.intent_id,
                    "symbol": rec.intent.symbol,
                    "qty": str(qty),
                    "reason": reason,
                    "error": str(close_exc),
                },
            )
            return None

        em_unprot_realized = runner._calc_realized_pnl(
            rec.intent.direction,
            rec.avg_entry_price,
            [*(prior_exit_orders or ()), close_res],
            contract_size,
        )
        rec.realized_pnl = str(em_unprot_realized)
        prev_closed = Decimal(getattr(rec, "closed_qty", "0") or "0")
        prior_tp_filled = sum((o.filled for o in (prior_exit_orders or ())), ZERO)
        base_already_closed = max(prev_closed, prior_tp_filled)
        total_closed = base_already_closed + close_res.filled
        filled_total = Decimal(rec.filled_qty or "0")
        if filled_total > ZERO:
            total_closed = min(filled_total, total_closed)
        rec.closed_qty = str(max(prev_closed, total_closed))
        prec_em = (
            runner._cached_precision_by_symbol.get(rec.intent.symbol)
            or default_precision_for_symbol(rec.intent.symbol)
        )
        step_em = prec_em.amount_step if prec_em is not None else Decimal("0.0001")
        fully_closed = (
            close_res.status == OrderStatus.CLOSED
            and (filled_total <= ZERO or Decimal(rec.closed_qty) >= filled_total - step_em)
            and close_res.filled >= qty - step_em
        )

        if not fully_closed:
            # AUD-RN-P0-04: 紧急平仓仅覆盖部分仓位或市价单未完全成交时，保持 ACTIVE 并同步虚拟账本剩余量
            rec.updated_ts_ms = now_ms
            if close_res.filled > ZERO:
                _em_leg_gross = runner._calc_realized_pnl(
                    rec.intent.direction, rec.avg_entry_price, [close_res], contract_size
                )
                await runner._record_telemetry_fill(
                    rec,
                    close_res,
                    fill_role="EMERGENCY_CLOSE",
                    ref_price=(
                        close_res.price
                        or runner._last_mark_prices.get(rec.intent.symbol)
                        or (Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.stop_loss)
                    ),
                    ts_ms=now_ms,
                    contract_size=contract_size,
                    realized_pnl_gross=_em_leg_gross,
                    order_latency_ms=_em_u_latency_ms,
                    extra={"path": "emergency_close_unprotected_partial", "reason": reason},
                )
            rem_open_qty = max(ZERO, filled_total - Decimal(rec.closed_qty))
            if rem_open_qty > ZERO:
                await runner._sync_virtual_ledger_open(
                    rec,
                    open_qty=rem_open_qty,
                    entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.entry_price,
                    ts_ms=now_ms,
                )
            runner.store.upsert_intent_with_event(
                rec,
                "emergency_close_partial",
                {
                    "order_id": close_res.id,
                    "status": str(close_res.status),
                    "requested_qty": str(qty),
                    "filled_qty": str(close_res.filled),
                    "closed_qty": rec.closed_qty,
                    "remaining_qty": str(rem_open_qty),
                    "reason": reason,
                    "trigger_error": error,
                },
                ts_ms=now_ms,
            )
            # 撤掉残留未成交入场单（绝不撤止损单）防止继续加仓
            for _e_oid in rec.get_entry_order_ids():
                try:
                    await runner.backend.cancel_order(_e_oid, rec.intent.symbol)
                except Exception as _ce:  # noqa: BLE001
                    runner.store.record_event(
                        rec.intent_id,
                        "close_cancel_failed",
                        {"order_id": _e_oid, "role": "entry", "reason": reason, "error": str(_ce)},
                        ts_ms=now_ms,
                    )
            return rec

        runner._set_status(rec, IntentStatus.CLOSED)
        for _p_idx, _p_ord in enumerate(prior_exit_orders or ()):
            if _p_ord.filled > ZERO:
                await runner._record_telemetry_fill(
                    rec,
                    _p_ord,
                    fill_role="TP",
                    ref_price=runner._resolve_tp_ref_price(rec, _p_ord, _p_idx),
                    ts_ms=now_ms,
                    contract_size=contract_size,
                    realized_pnl_gross=runner._calc_realized_pnl(
                        rec.intent.direction, rec.avg_entry_price, [_p_ord], contract_size
                    ),
                    extra={"path": "emergency_close_prior_tp"},
                )
        _em_leg_gross = runner._calc_realized_pnl(
            rec.intent.direction, rec.avg_entry_price, [close_res], contract_size
        )
        await runner._record_telemetry_fill(
            rec,
            close_res,
            fill_role="EMERGENCY_CLOSE",
            ref_price=(
                close_res.price
                or runner._last_mark_prices.get(rec.intent.symbol)
                or (Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.stop_loss)
            ),
            ts_ms=now_ms,
            contract_size=contract_size,
            realized_pnl_gross=_em_leg_gross,
            order_latency_ms=_em_u_latency_ms,
            extra={"path": "emergency_close_unprotected", "reason": reason},
        )
        await runner._notify_audit_trade_closed(rec, realized_pnl=em_unprot_realized, ts_ms=now_ms)
        rec.reject_reason = reason
        rec.updated_ts_ms = now_ms
        runner.store.upsert_intent_with_event(
            rec,
            "emergency_close_executed",
            {
                "order_id": close_res.id,
                "qty": str(qty),
                "reason": reason,
                "trigger_error": error,
                "realized_pnl": rec.realized_pnl,
            },
            ts_ms=now_ms,
        )
        runner._sync_virtual_ledger_close(rec, ts_ms=now_ms)
        runner._cleanup_terminal_intent_state(rec.intent_id)
        await runner._cancel_leftover_orders(rec, now_ms=now_ms, reason=reason)
        await runner._notify(
            "intent_closed",
            "无止损保护，已执行紧急市价平仓",
            {
                "intent_id": rec.intent_id,
                "symbol": rec.intent.symbol,
                "direction": str(rec.intent.direction),
                "qty": str(qty),
                "realized_pnl": rec.realized_pnl,
                "reason": reason,
            },
        )
        return rec

    async def _resolve_trailing_sl_qty(
        self,
        rec: IntentRecord,
        sl_ord: OrderResult,
        precision: MarketPrecision,
    ) -> Tuple[Decimal, str]:
        """解析追踪止损/止损改价的有效保护数量（P0-2）。

        * 普通止损单（非 closePosition 且 ``sl_ord.amount > 0``）：沿用
          ``min(sl_ord.amount, rec.remaining_qty)``（``rec_rem <= 0`` 时取 ``sl_ord.amount``）；
        * ``closePosition=True`` 或 ``sl_ord.amount <= 0`` 止损单：按优先级回退
          ``rec.remaining_qty`` → ``rec.sl_covered_qty`` → ``rec.filled_qty`` → 交易所实盘同向持仓量
          （若 ``backend.fetch_positions`` 可用），每级均经 ``floor_to_step`` 校验 > 0；
        * 全部回退仍 ``<= 0`` 时返回 ``(ZERO, "zero_qty")``，由调用方记录审计事件并安全返回。
        """
        runner = self.runner
        step = precision.amount_step
        rec_rem = rec.remaining_qty
        is_close_pos = _is_close_position_order(sl_ord)
        sl_amt = getattr(sl_ord, "amount", None)

        if not is_close_pos and sl_amt is not None and sl_amt > ZERO:
            raw_rem = min(sl_amt, rec_rem) if rec_rem > ZERO else sl_amt
            qty = floor_to_step(raw_rem, step)
            if qty > ZERO:
                return qty, "sl_order_amount"
            return ZERO, "zero_qty"

        # closePosition=True 或 sl_ord.amount <= 0：多级有效仓位回退
        candidates: List[Tuple[Decimal, str]] = [
            (rec_rem, "rec_remaining_qty"),
            (_safe_decimal(getattr(rec, "sl_covered_qty", None)), "sl_covered_qty"),
            (_safe_decimal(getattr(rec, "filled_qty", None)), "filled_qty"),
        ]
        for raw_val, source in candidates:
            if raw_val > ZERO:
                q = floor_to_step(raw_val, step)
                if q > ZERO:
                    return q, source

        # 交易所真实持仓兜底
        fetch_pos_fn = getattr(runner.backend, "fetch_positions", None)
        if callable(fetch_pos_fn):
            expected_side = "long" if rec.intent.direction == TradeDirection.LONG else "short"
            positions: Any = None
            try:
                positions = await fetch_pos_fn(rec.intent.symbol)
            except TypeError:
                try:
                    positions = await fetch_pos_fn()
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "_resolve_trailing_sl_qty fetch_positions 兜底失败 (%s): %s",
                        rec.intent.symbol,
                        exc,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "_resolve_trailing_sl_qty fetch_positions 兜底失败 (%s): %s",
                    rec.intent.symbol,
                    exc,
                )
            if positions:
                ex_leg_qty = _extract_leg_position_qty(positions, rec.intent.symbol, expected_side)
                if ex_leg_qty > ZERO:
                    q = floor_to_step(ex_leg_qty, step)
                    if q > ZERO:
                        return q, "exchange_position"

        if sl_amt is not None and sl_amt > ZERO:
            q = floor_to_step(sl_amt, step)
            if q > ZERO:
                return q, "sl_order_amount_fallback"

        return ZERO, "zero_qty"

    async def update_trailing_stop_impl(
        self,
        intent_id: str,
        *,
        reference_price: Decimal,
        atr: Decimal,
        precision: Optional[MarketPrecision] = None,
        ts_ms: Optional[int] = None,
    ) -> IntentRecord:
        runner = self.runner
        rec = runner.store.get_intent(intent_id)
        if rec is None:
            raise KeyError(f"未找到意图: {intent_id}")
        if rec.status != IntentStatus.ACTIVE or not rec.stop_order_id:
            return rec
        mult = rec.intent.trailing_atr_mult
        if mult is None or mult <= ZERO or atr <= ZERO or reference_price <= ZERO:
            return rec

        prec = precision or default_precision_for_symbol(rec.intent.symbol)
        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)

        sl_ord = await runner.backend.fetch_order(rec.stop_order_id, rec.intent.symbol)
        if sl_ord.status != OrderStatus.OPEN:
            return rec

        cur_sl = sl_ord.stop_price if sl_ord.stop_price is not None else sl_ord.price
        if cur_sl is None or cur_sl <= ZERO:
            return rec

        avg_entry = Decimal(rec.avg_entry_price) if rec.avg_entry_price is not None else None
        q_trail = compute_trailing_stop_price(
            rec.intent.direction,
            reference_price=reference_price,
            atr=atr,
            current_stop=cur_sl,
            trailing_atr_mult=mult,
            price_tick=prec.price_tick,
            avg_entry_price=avg_entry,
            trailing_activation_atr_mult=rec.intent.trailing_activation_atr_mult,
        )
        if q_trail is None:
            return rec

        is_close_pos = _is_close_position_order(sl_ord)
        rem_qty, qty_source = await self._resolve_trailing_sl_qty(rec, sl_ord, prec)
        if rem_qty <= ZERO:
            runner.store.record_event(
                intent_id,
                "trailing_stop_skipped_zero_qty",
                {
                    "stop_order_id": rec.stop_order_id,
                    "is_close_position": is_close_pos,
                    "sl_amount": str(sl_ord.amount) if sl_ord.amount is not None else "None",
                    "rec_remaining_qty": str(rec.remaining_qty),
                    "rec_sl_covered_qty": str(getattr(rec, "sl_covered_qty", "0") or "0"),
                    "rec_filled_qty": str(getattr(rec, "filled_qty", "0") or "0"),
                    "qty_source": qty_source,
                    "path": "update_trailing_stop",
                },
                ts_ms=now_ms,
            )
            return rec

        old_sl_id = rec.stop_order_id
        exit_side = Side.SELL if rec.intent.direction == TradeDirection.LONG else Side.BUY
        trail_seq = (
            sum(
                1
                for ev in runner.store.list_events(intent_id)
                if ev.get("event_type") in ("stop_trailed", "stop_loss_updated")
            )
            + 1
        )
        trail_client_id = make_client_id(
            _scoped_prefix("extr", runner.client_id_prefix),
            rec.intent.symbol,
            trail_seq,
            extra=intent_id[:6],
        )
        if isinstance(rec.client_order_ids, dict):
            rec.client_order_ids["sl_cid"] = trail_client_id
            rec.updated_ts_ms = now_ms
            runner.store.upsert_intent(rec)
        q_trail_lim = _stop_limit_price(
            rec.intent.direction,
            q_trail,
            prec.price_tick,
            runner.config.stop_limit_slippage_pct,
        )
        new_sl = await runner.backend.place_order(
            PlannedOrder(
                role="stop_loss",
                symbol=rec.intent.symbol,
                side=exit_side,
                order_type="stop_limit",
                qty=rem_qty,
                price=q_trail_lim,
                stop_price=q_trail,
                reduce_only=True,
                margin=rec.intent.market_type.is_margin,
                client_id=trail_client_id,
                position_side=runner._effective_position_side(rec.intent),
            )
        )
        _ensure_sl_order_accepted(new_sl)
        rec.stop_order_id = new_sl.id
        if getattr(new_sl, "amount", None) is not None and new_sl.amount > ZERO:
            rec.sl_covered_qty = str(new_sl.amount)
        else:
            rec.sl_covered_qty = str(rem_qty)
        if isinstance(rec.client_order_ids, dict):
            rec.client_order_ids["current_stop_price"] = str(q_trail)
        rec.updated_ts_ms = now_ms
        runner.store.upsert_intent(rec)
        runner._sync_virtual_ledger_stop(
            rec,
            stop_price=q_trail,
            stop_order_id=new_sl.id,
            ts_ms=now_ms,
        )

        cancel_error: Optional[str] = None
        try:
            await runner.backend.cancel_order(old_sl_id, rec.intent.symbol)
        except Exception as exc:
            cancel_error = str(exc)
            runner.store.record_event(
                intent_id,
                "old_stop_cancel_failed",
                {
                    "old_stop_order_id": old_sl_id,
                    "new_stop_order_id": new_sl.id,
                    "error": cancel_error,
                },
                ts_ms=now_ms,
            )

        runner.store.record_event(
            intent_id,
            "stop_trailed",
            {
                "old_stop_order_id": old_sl_id,
                "new_stop_order_id": new_sl.id,
                "old_stop_price": str(cur_sl),
                "new_stop_price": str(q_trail),
                "remaining_qty": str(rem_qty),
                "is_close_position": is_close_pos,
                "qty_source": qty_source,
                "old_stop_canceled": cancel_error is None,
            },
            ts_ms=now_ms,
        )
        await runner._notify(
            "stop_loss_updated",
            "追踪止损点位已上移/下移",
            {
                "intent_id": intent_id,
                "symbol": rec.intent.symbol,
                "direction": str(rec.intent.direction),
                "stop_loss": str(cur_sl),
                "new_stop_loss": str(q_trail),
                "stop_order_id": new_sl.id,
                "filled_qty": str(rem_qty),
            },
        )
        return rec

    async def update_stop_loss_price_impl(
        self,
        intent_id: str,
        *,
        new_stop_price: Decimal,
        reason: str = "strategy_update_sl",
        precision: Optional[MarketPrecision] = None,
        ts_ms: Optional[int] = None,
    ) -> IntentRecord:
        runner = self.runner
        rec = runner.store.get_intent(intent_id)
        if rec is None:
            raise KeyError(f"未找到意图: {intent_id}")
        if rec.status != IntentStatus.ACTIVE or not rec.stop_order_id:
            return rec
        if new_stop_price <= ZERO:
            return rec

        prec = precision or default_precision_for_symbol(rec.intent.symbol)
        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)

        sl_ord = await runner.backend.fetch_order(rec.stop_order_id, rec.intent.symbol)
        if sl_ord.status != OrderStatus.OPEN:
            return rec

        cur_sl = sl_ord.stop_price if sl_ord.stop_price is not None else sl_ord.price
        if cur_sl is None or cur_sl <= ZERO:
            return rec

        q_new = quantize_to_step(new_stop_price, prec.price_tick)
        if rec.intent.direction == TradeDirection.LONG and q_new <= cur_sl:
            return rec
        if rec.intent.direction == TradeDirection.SHORT and q_new >= cur_sl:
            return rec

        is_close_pos = _is_close_position_order(sl_ord)
        rem_qty, qty_source = await self._resolve_trailing_sl_qty(rec, sl_ord, prec)
        if rem_qty <= ZERO:
            runner.store.record_event(
                intent_id,
                "trailing_stop_skipped_zero_qty",
                {
                    "stop_order_id": rec.stop_order_id,
                    "is_close_position": is_close_pos,
                    "sl_amount": str(sl_ord.amount) if sl_ord.amount is not None else "None",
                    "rec_remaining_qty": str(rec.remaining_qty),
                    "rec_sl_covered_qty": str(getattr(rec, "sl_covered_qty", "0") or "0"),
                    "rec_filled_qty": str(getattr(rec, "filled_qty", "0") or "0"),
                    "qty_source": qty_source,
                    "path": "update_stop_loss_price",
                },
                ts_ms=now_ms,
            )
            return rec

        old_sl_id = rec.stop_order_id
        exit_side = Side.SELL if rec.intent.direction == TradeDirection.LONG else Side.BUY
        trail_seq = (
            sum(
                1
                for ev in runner.store.list_events(intent_id)
                if ev.get("event_type") in ("stop_trailed", "stop_loss_updated")
            )
            + 1
        )
        trail_client_id = make_client_id(
            _scoped_prefix("extr", runner.client_id_prefix),
            rec.intent.symbol,
            trail_seq,
            extra=intent_id[:6],
        )
        if isinstance(rec.client_order_ids, dict):
            rec.client_order_ids["sl_cid"] = trail_client_id
            rec.updated_ts_ms = now_ms
            runner.store.upsert_intent(rec)
        q_new_lim = _stop_limit_price(
            rec.intent.direction,
            q_new,
            prec.price_tick,
            runner.config.stop_limit_slippage_pct,
        )
        new_sl = await runner.backend.place_order(
            PlannedOrder(
                role="stop_loss",
                symbol=rec.intent.symbol,
                side=exit_side,
                order_type="stop_limit",
                qty=rem_qty,
                price=q_new_lim,
                stop_price=q_new,
                reduce_only=True,
                margin=rec.intent.market_type.is_margin,
                client_id=trail_client_id,
                position_side=runner._effective_position_side(rec.intent),
            )
        )
        _ensure_sl_order_accepted(new_sl)
        rec.stop_order_id = new_sl.id
        if getattr(new_sl, "amount", None) is not None and new_sl.amount > ZERO:
            rec.sl_covered_qty = str(new_sl.amount)
        else:
            rec.sl_covered_qty = str(rem_qty)
        if isinstance(rec.client_order_ids, dict):
            rec.client_order_ids["current_stop_price"] = str(q_new)
        rec.updated_ts_ms = now_ms
        runner.store.upsert_intent(rec)
        runner._sync_virtual_ledger_stop(
            rec,
            stop_price=q_new,
            stop_order_id=new_sl.id,
            ts_ms=now_ms,
        )

        cancel_error: Optional[str] = None
        try:
            await runner.backend.cancel_order(old_sl_id, rec.intent.symbol)
        except Exception as exc:  # noqa: BLE001
            cancel_error = str(exc)
            runner.store.record_event(
                intent_id,
                "old_stop_cancel_failed",
                {
                    "old_stop_order_id": old_sl_id,
                    "new_stop_order_id": new_sl.id,
                    "error": cancel_error,
                },
                ts_ms=now_ms,
            )

        runner.store.record_event(
            intent_id,
            "stop_loss_updated",
            {
                "old_stop_order_id": old_sl_id,
                "new_stop_order_id": new_sl.id,
                "old_stop_price": str(cur_sl),
                "new_stop_price": str(q_new),
                "remaining_qty": str(rem_qty),
                "reason": reason,
                "is_close_position": is_close_pos,
                "qty_source": qty_source,
                "old_stop_canceled": cancel_error is None,
            },
            ts_ms=now_ms,
        )
        await runner._notify(
            "stop_loss_updated",
            f"策略主动收紧止损 ({reason})",
            {
                "intent_id": intent_id,
                "symbol": rec.intent.symbol,
                "direction": str(rec.intent.direction),
                "stop_loss": str(cur_sl),
                "new_stop_loss": str(q_new),
                "stop_order_id": new_sl.id,
                "filled_qty": str(rem_qty),
                "reason": reason,
            },
        )
        return rec

    async def heal_missing_stop_loss(
        self,
        rec: IntentRecord,
        precision: MarketPrecision,
        now_ms: int,
    ) -> Optional[IntentRecord]:
        """按 ``RunnerConfig.missing_stop_loss_policy`` 自愈裸仓。

        * ``replace`` —— 补挂原生止损单；失败降级为紧急市价平仓。
        * ``close`` —— 直接紧急市价平仓。
        返回自愈后的记录；未执行任何动作时返回 ``None``。
        """
        runner = self.runner
        if rec.intent_id in runner._flat_sl_mismatch_intent_ids:
            return None
        policy = runner.config.missing_stop_loss_policy
        filled = Decimal(rec.filled_qty)
        tp_filled = ZERO
        tp_ords: List[OrderResult] = []
        tp_fetch_incomplete = False
        for tp_id in rec.tp_order_ids:
            tp_ord = await runner._safe_fetch_order(
                tp_id, rec.intent.symbol, intent_id=rec.intent_id, role="take_profit", now_ms=now_ms, rec=rec
            )
            if tp_ord is None:
                # 止盈状态未拉全时 rem_qty 会被高估；本轮不自愈，下轮重试。
                # 否则可能以偏大数量市价平仓，在不校验持仓的后端上反向开仓。
                tp_fetch_incomplete = True
                continue
            tp_ords.append(tp_ord)
            tp_filled += tp_ord.filled
        if tp_fetch_incomplete:
            return None
        rem_qty = floor_to_step(max(ZERO, filled - tp_filled), precision.amount_step)
        if rem_qty <= ZERO:
            return None

        # Module 3 (§3.3.2 & §3.3.3): 自愈前强制失效并刷新仓位快照；缺口态按 Q_ex 钳位 SL 绝不归零
        runner.invalidate_position_snapshot_cache()
        _expected_side_heal = "long" if rec.intent.direction == TradeDirection.LONG else "short"
        _is_plain_empty_dry_run = (
            type(runner.backend) is _runner_mod().DryRunBackend
            and not getattr(runner.backend, "simulated_positions", None)
        )
        if not _is_plain_empty_dry_run and callable(getattr(runner.backend, "fetch_positions", None)):
            _fresh_positions = await runner.get_positions_snapshot(
                symbol=rec.intent.symbol,
                force_refresh=True,
                now_ms=now_ms,
            )
            if _fresh_positions is not None:
                _ex_leg_qty = _extract_leg_position_qty(
                    _fresh_positions, rec.intent.symbol, _expected_side_heal
                )
                if _ex_leg_qty <= ZERO and (
                    runner.virtual_ledger is not None
                    or (rec.intent.symbol, _expected_side_heal) in runner._shortfall_blocked_legs
                ):
                    # 全量短缺（Q_ex == 0）：安全收口，不再向交易所发送必拒的 reduceOnly 止损/平仓单
                    runner._flat_sl_mismatch_intent_ids.add(rec.intent_id)
                    runner.store.record_event(
                        rec.intent_id,
                        "missing_stop_loss_heal_failed",
                        {
                            "policy": policy,
                            "error": "exchange_position_flat_zero_qty",
                            "symbol": rec.intent.symbol,
                            "expected_side": _expected_side_heal,
                        },
                        ts_ms=now_ms,
                    )
                    runner.store.record_event(
                        rec.intent_id,
                        "shortfall_external_closed_writeoff",
                        {
                            "policy": policy,
                            "symbol": rec.intent.symbol,
                            "expected_side": _expected_side_heal,
                            "rem_qty": str(rem_qty),
                            "exchange_qty": "0",
                        },
                        ts_ms=now_ms,
                    )
                    runner.store.record_event(
                        rec.intent_id,
                        "missing_stop_loss_position_already_flat",
                        {
                            "policy": policy,
                            "symbol": rec.intent.symbol,
                            "expected_side": _expected_side_heal,
                            "filled_qty": rec.filled_qty,
                            "rem_qty": str(rem_qty),
                        },
                        ts_ms=now_ms,
                    )
                    runner._sync_virtual_ledger_close(rec, ts_ms=now_ms)
                    # P1-01: 确认交易所仓位归零并核销虚拟账本后，同步在 SQLite 将意图置为 CLOSED
                    # 并清理终态资源，释放 max_open_positions 与 D3 单策略持仓互斥锁。
                    runner._set_status(rec, IntentStatus.CLOSED)
                    rec.closed_qty = rec.filled_qty
                    rec.stop_order_id = None
                    rec.sl_covered_qty = "0"
                    rec.reject_reason = "shortfall_external_closed_writeoff"
                    rec.updated_ts_ms = now_ms
                    runner.store.upsert_intent(rec)
                    runner._cleanup_terminal_intent_state(rec.intent_id)
                    if runner.config.strict_account_pause_on_drift or (
                        (rec.intent.symbol, _expected_side_heal) not in runner._shortfall_blocked_legs
                        and runner.virtual_ledger is None
                    ):
                        runner.pause(reason="missing_sl_position_mismatch")
                    return None
                if _ex_leg_qty < rem_qty:
                    # 部分短缺（0 < Q_ex < rem_qty）：钳位至 floor_to_step(min(rem_qty, Q_ex), amount_step)，绝不归零
                    _clamped_qty, _writeoff_qty = compute_safe_close_qty(
                        rem_qty,
                        _ex_leg_qty,
                        precision.amount_step,
                        is_protective=True,
                    )
                    if _clamped_qty > ZERO:
                        runner.store.record_event(
                            rec.intent_id,
                            "missing_stop_loss_shortfall_clamped",
                            {
                                "symbol": rec.intent.symbol,
                                "expected_side": _expected_side_heal,
                                "original_rem_qty": str(rem_qty),
                                "exchange_qty": str(_ex_leg_qty),
                                "clamped_qty": str(_clamped_qty),
                                "writeoff_qty": str(_writeoff_qty),
                            },
                            ts_ms=now_ms,
                        )
                        rem_qty = _clamped_qty

        if policy == "replace":
            sl_req = _build_sl_order(
                rec.intent,
                rem_qty,
                rec.intent.stop_loss,
                precision,
                suffix=f"h{len(runner.store.list_events(rec.intent_id))}",
                stop_limit_slippage_pct=runner.config.stop_limit_slippage_pct,
                hedge_mode=runner.hedge_mode,
                client_id_prefix=runner.client_id_prefix,
            )
            if sl_req.qty > ZERO:
                if isinstance(rec.client_order_ids, dict) and sl_req.client_id:
                    rec.client_order_ids["sl_cid"] = sl_req.client_id
                    rec.updated_ts_ms = now_ms
                    runner.store.upsert_intent(rec)
                sl_rejected_no_pos = False
                sl_res_for_check: Optional[OrderResult] = None
                try:
                    sl_res = await runner.backend.place_order(sl_req)
                    sl_res_for_check = sl_res
                    _ensure_sl_order_accepted(sl_res)
                    rec.stop_order_id = sl_res.id
                    rec.sl_covered_qty = str(sl_req.qty)
                    rec.updated_ts_ms = now_ms
                    runner.store.upsert_intent(rec)
                    runner.store.record_event(
                        rec.intent_id,
                        "missing_stop_loss_healed",
                        {"policy": "replace", "stop_order_id": sl_res.id, "qty": str(sl_req.qty)},
                        ts_ms=now_ms,
                    )
                    await runner._notify(
                        "stop_loss_updated",
                        "检测到缺失止损，已自动补挂",
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stop_order_id": sl_res.id,
                            "qty": str(sl_req.qty),
                        },
                    )
                    return rec
                except Exception as exc:  # noqa: BLE001
                    sl_rejected_no_pos = _is_reduce_only_no_position_error(
                        exc=exc, order_res=sl_res_for_check
                    )
                    runner._record_api_error("heal_place_stop_loss", str(exc), exc=exc)
                    runner.store.record_event(
                        rec.intent_id,
                        "missing_stop_loss_heal_failed",
                        {"policy": "replace", "error": str(exc)},
                        ts_ms=now_ms,
                    )
                    # 若因无持仓被拒（reduce_only_no_position / -2022），且后端确认该方向仓位为 0：
                    # 不再调用 _emergency_close_unprotected，也不留给 15s reconcile 死循环，直接 Fail-Closed 暂停。
                    if sl_rejected_no_pos:
                        fetch_pos_fn = getattr(runner.backend, "fetch_positions", None)
                        if callable(fetch_pos_fn):
                            expected_side = (
                                "long" if rec.intent.direction == TradeDirection.LONG else "short"
                            )
                            backend_positions = await runner.get_positions_snapshot(
                                symbol=rec.intent.symbol,
                                force_refresh=True,
                                now_ms=now_ms,
                            )
                            if backend_positions is not None:
                                leg_qty = _extract_leg_position_qty(
                                    backend_positions, rec.intent.symbol, expected_side
                                )
                                if leg_qty <= ZERO:
                                    runner._flat_sl_mismatch_intent_ids.add(rec.intent_id)
                                    runner.store.record_event(
                                        rec.intent_id,
                                        "missing_stop_loss_position_already_flat",
                                        {
                                            "policy": policy,
                                            "symbol": rec.intent.symbol,
                                            "expected_side": expected_side,
                                            "filled_qty": rec.filled_qty,
                                            "rem_qty": str(rem_qty),
                                        },
                                        ts_ms=now_ms,
                                    )
                                    runner.pause(reason="missing_sl_position_mismatch")
                                    return None
                    # 补挂失败必须降级为平仓，不能留着裸仓。

        return await runner._emergency_close_unprotected(
            rec,
            qty=rem_qty,
            reason=f"missing_stop_loss_{policy}",
            error=None,
            now_ms=now_ms,
            contract_size=precision.contract_size or ONE,
            prior_exit_orders=tp_ords,
        )

    async def evaluate_trailing_stops(
        self,
        now_ms: int,
        *,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
        price_fn: Optional[Callable[[str], Any]] = None,
        atr_fn: Optional[Callable[[str], Any]] = None,
    ) -> List[Dict[str, Any]]:
        """在 run_loop 中为存活 ACTIVE 仓位推进追踪止损（需 atr_fn 可用）。"""
        runner = self.runner
        if atr_fn is None:
            return []
        price_cache: Dict[str, Tuple[Optional[Decimal], Optional[str]]] = {}
        atr_cache: Dict[str, Tuple[Optional[Decimal], Optional[str]]] = {}
        trail_errors: List[Dict[str, Any]] = []
        non_terminal = runner._list_account_non_terminal_intents()
        for rec in non_terminal:
            if isinstance(runner.backend, _runner_mod().DryRunBackend) and not rec.dry_run:
                continue
            if rec.status != IntentStatus.ACTIVE or not rec.stop_order_id:
                continue
            mult = rec.intent.trailing_atr_mult
            if mult is None or mult <= ZERO:
                continue

            cur_px, px_err = await runner._resolve_symbol_price(rec.intent.symbol, price_fn, price_cache)
            if px_err is not None:
                trail_errors.append(
                    {
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "stage": "trailing_price_fetch",
                        "error": px_err,
                    }
                )
            cur_atr, atr_err = await runner._resolve_symbol_atr(rec.intent.symbol, atr_fn, atr_cache, strategy_id=rec.strategy_id or rec.intent.strategy_id)
            if atr_err is not None:
                trail_errors.append(
                    {
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "stage": "trailing_atr_fetch",
                        "error": atr_err,
                    }
                )
            if cur_px is None or cur_px <= ZERO or cur_atr is None or cur_atr <= ZERO:
                continue

            prec = (
                (precision_by_symbol or {}).get(rec.intent.symbol)
                or default_precision
                or default_precision_for_symbol(rec.intent.symbol)
            )
            try:
                await runner.update_trailing_stop(
                    rec.intent_id,
                    reference_price=cur_px,
                    atr=cur_atr,
                    precision=prec,
                    ts_ms=now_ms,
                )
            except Exception as exc:
                trail_errors.append(
                    {
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "stage": "trailing_stop_update",
                        "error": str(exc),
                    }
                )
        return trail_errors
