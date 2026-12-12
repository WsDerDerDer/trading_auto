# -*- coding: utf-8 -*-
"""追单与过期 ENTERING 意图清理管理器（OrderChaser，P2-05）。

从 ``runner.py`` 渐进抽离，收敛：
* ``ENTERING`` 挂单的 Maker 追价、退化 Taker 与状态迁移（:meth:`chase_entering_intents`）；
* 超时 ``ENTERING`` 意图的撤单、部分成交原地转 ``ACTIVE`` 与保护单挂载（:meth:`expire_stale_entering_intents`）；
* 同时重新导出 :mod:`exbot.chaser` 的纯价格/数量计算函数。
"""

from __future__ import annotations

import logging
import time
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Tuple

from exexec.exchanges.common import check_min_amount, check_min_notional, floor_to_step
from exexec.exchanges.base import GridNotSupported
from exexec.models import ZERO, MarketPrecision, OrderResult, Side

from .chaser import (
    clamp_chase_price,
    compute_chase_qty,
    maker_chase_target_price,
    taker_chase_target_price,
)
from .intent import ExecutionMode, TradeDirection
from .maker_executor import MakerPlaceStatus
from .planner import (
    PlannedOrder,
    _build_sl_order,
    _build_tp_orders,
    default_precision_for_symbol,
)
from .store import IntentStatus

logger = logging.getLogger(__name__)

ONE = Decimal("1")

__all__ = [
    "OrderChaser",
    "maker_chase_target_price",
    "taker_chase_target_price",
    "clamp_chase_price",
    "compute_chase_qty",
]


def _runner_mod() -> Any:
    from . import runner as _rm
    return _rm


def _ensure_sl_order_accepted(sl_res: OrderResult) -> OrderResult:
    return _runner_mod()._ensure_sl_order_accepted(sl_res)


def _defer_empty_entry(*args: Any, **kwargs: Any) -> Any:
    return _runner_mod()._defer_empty_entry(*args, **kwargs)


class OrderChaser:
    """收敛 ExecutionRunner 的 ENTERING 意图追单与过期清理逻辑。"""

    def __init__(self, runner: Any) -> None:
        self.runner = runner

    async def chase_entering_intents(
        self,
        now_ms: int,
        *,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
    ) -> List[Dict[str, Any]]:
        """对未成交的 ENTERING Maker 限价单执行有界追价（统一委托 MakerEntryExecutor）。"""
        runner = self.runner
        errors: List[Dict[str, Any]] = []
        if runner._paused:
            return errors
        if not runner.config.chase_enabled:
            return errors
        fetch_ticker_fn = getattr(runner.backend, "fetch_ticker", None)
        if runner._public_ws_pool is None and not callable(fetch_ticker_fn):
            return errors

        maker_exec = runner._get_maker_executor()
        interval_ms = int(runner.config.chase_interval_sec * 1000)
        for rec in runner._list_account_non_terminal_intents():
            if rec.intent_id in runner._inflight_intents:
                continue
            if rec.status != IntentStatus.ENTERING:
                continue
            # AUD-EX-P0-07: Never chase / place duplicate attempt_seq while ambiguous entry awaits reconcile
            if isinstance(rec.client_order_ids, Mapping) and rec.client_order_ids.get("pending_reconcile_cids"):
                continue
            if rec.intent.execution_mode not in (ExecutionMode.BRACKET, ExecutionMode.TWAP_CHASE):
                continue
            if isinstance(runner.backend, _runner_mod().DryRunBackend) and not rec.dry_run:
                continue

            if rec.intent_id not in runner._chase_counts:
                runner._chase_counts[rec.intent_id] = sum(
                    1
                    for ev in runner.store.list_events(rec.intent_id)
                    if ev.get("event_type") in ("entry_chased", "entry_post_only_deferred")
                )
            chase_count = runner._chase_counts[rec.intent_id]
            entry_ids = [oid for oid in (rec.entry_order_id or "").split(",") if oid]

            if not entry_ids:
                if Decimal(rec.filled_qty) > ZERO:
                    continue
                if chase_count >= runner.config.chase_max_reprices:
                    rec.sync_entry_order_ids([])
                    if isinstance(rec.client_order_ids, dict):
                        rec.client_order_ids["entry_cids"] = []
                    runner._set_status(rec, IntentStatus.CLOSED)
                    rec.updated_ts_ms = now_ms
                    runner.store.upsert_intent(rec)
                    runner.store.record_event(
                        rec.intent_id,
                        "entries_terminated_unfilled",
                        {"entry_order_ids": []},
                        ts_ms=now_ms,
                    )
                    runner._cleanup_terminal_intent_state(rec.intent_id)
                    await runner._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=False)
                    continue

            if chase_count >= runner.config.chase_max_reprices:
                continue

            last_ts = runner._last_chase_ts_ms.get(rec.intent_id)
            if last_ts is not None and (now_ms - last_ts) < interval_ms:
                continue

            prec = (
                (precision_by_symbol or {}).get(rec.intent.symbol)
                or default_precision
                or default_precision_for_symbol(rec.intent.symbol)
            )
            tick = prec.price_tick
            min_step = tick * Decimal(runner.config.chase_min_step_ticks)

            try:
                ticker = await runner._fetch_ticker_prefer_ws(rec.intent.symbol)
                if ticker is None:
                    continue
            except (KeyError, NotImplementedError, GridNotSupported):
                continue
            except Exception as exc:
                errors.append(
                    {
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "stage": "chase_fetch_ticker",
                        "error": str(exc),
                    }
                )
                continue

            chase_seq = chase_count + 1
            is_taker_fallback = bool(
                runner.config.chase_fallback_to_taker
                and chase_seq >= runner.config.chase_max_reprices
            )
            raw_target = (
                runner._taker_chase_target_price(rec.intent.direction, ticker, tick)
                if is_taker_fallback
                else runner._maker_chase_target_price(rec.intent.direction, ticker, tick)
            )

            async def _defer_empty_entry(reason: str) -> None:
                """P0-3：无挂单轨道前置越界/最小量不足/Post-Only 被拒统一计次并按上限安静收敛。"""
                runner._chase_counts[rec.intent_id] = chase_seq
                runner._last_chase_ts_ms[rec.intent_id] = now_ms
                runner.store.record_event(
                    rec.intent_id,
                    "entry_post_only_deferred",
                    {
                        "chase_seq": chase_seq,
                        "reason": reason,
                        "post_only": not is_taker_fallback,
                    },
                    ts_ms=now_ms,
                )
                if chase_seq >= runner.config.chase_max_reprices:
                    rec.sync_entry_order_ids([])
                    if isinstance(rec.client_order_ids, dict):
                        rec.client_order_ids["entry_cids"] = []
                    runner._set_status(rec, IntentStatus.CLOSED)
                    rec.updated_ts_ms = now_ms
                    runner.store.upsert_intent(rec)
                    runner.store.record_event(
                        rec.intent_id,
                        "entries_terminated_unfilled",
                        {
                            "entry_order_ids": [],
                            "reason": reason,
                            "chase_seq": chase_seq,
                        },
                        ts_ms=now_ms,
                    )
                    runner._cleanup_terminal_intent_state(rec.intent_id)
                    await runner._notify_audit_entry_outcome(
                        rec, ts_ms=now_ms, chase_filled=False
                    )

            if raw_target is None:
                if not entry_ids and Decimal(rec.filled_qty) <= ZERO:
                    await _defer_empty_entry("chase_raw_target_unavailable")
                continue

            entry_side = Side.BUY if rec.intent.direction == TradeDirection.LONG else Side.SELL
            prev_status = rec.status
            sl_covered_qty = Decimal(rec.filled_qty) if rec.stop_order_id else ZERO

            # 轨道 2：无挂单恢复（首单被拒延迟入场，或上次撤单后空挂单）
            if not entry_ids:
                base_px = rec.intent.entry_price or raw_target
                target_px = runner._clamp_chase_price(rec.intent, raw_target, base_px, tick)
                if target_px is None:
                    await _defer_empty_entry("chase_price_out_of_bounds")
                    continue
                stop_dist = abs(target_px - rec.intent.stop_loss)
                if stop_dist <= ZERO:
                    await _defer_empty_entry("chase_stop_dist_invalid")
                    continue
                contract_size = prec.contract_size or ONE
                risk_qty = rec.intent.risk_budget_quote / (stop_dist * contract_size)
                cap_qty = rec.intent.max_notional_quote / (target_px * contract_size)
                max_allowed = floor_to_step(min(risk_qty, cap_qty), prec.amount_step)
                order_qty = min(Decimal(rec.suggested_qty), max_allowed)
                if (
                    order_qty <= ZERO
                    or not check_min_amount(order_qty, prec.min_amount)
                    or not check_min_notional(target_px * contract_size, order_qty, prec.min_notional)
                ):
                    await _defer_empty_entry("chase_qty_below_min")
                    continue
                use_post_only = (
                    rec.intent.execution_mode == ExecutionMode.BRACKET
                    and not is_taker_fallback
                )
                new_ord = PlannedOrder(
                    role="entry",
                    symbol=rec.intent.symbol,
                    side=entry_side,
                    order_type="limit",
                    qty=order_qty,
                    price=target_px,
                    post_only=use_post_only,
                    reduce_only=False,
                    margin=rec.intent.market_type.is_margin,
                    time_in_force="IOC" if is_taker_fallback else None,
                    client_id=maker_exec.derive_entry_client_id(rec.intent, chase_seq, "p"),
                    position_side=runner._effective_position_side(rec.intent),
                )
                _t0_ch1 = time.perf_counter()
                outcome = await maker_exec.place_entry_order(
                    new_ord,
                    intent=rec.intent,
                    precision=prec,
                    attempt_seq=chase_seq,
                    allow_immediate_reprice=True,
                    allow_taker_fallback=is_taker_fallback,
                )
                _ch1_latency_ms = (time.perf_counter() - _t0_ch1) * 1000.0
                runner._observe_order_latency(_ch1_latency_ms)
                if outcome.status == MakerPlaceStatus.RECONCILIATION_REQUIRED:
                    runner._record_entry_reconciliation_required(
                        rec, outcome, now_ms=now_ms, stage="chase_empty_entry"
                    )
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "chase_reconciliation_required",
                            "client_id": outcome.used_client_id,
                            "error": str(outcome.error or outcome.reason or "reconciliation_required"),
                        }
                    )
                    continue
                if outcome.status == MakerPlaceStatus.FATAL_ERROR:
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "chase_place_order",
                            "error": str(outcome.error or outcome.reason or "chase_place_failed"),
                        }
                    )
                    continue
                if outcome.status in (
                    MakerPlaceStatus.POST_ONLY_REJECTED,
                    MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS,
                ):
                    await _defer_empty_entry(outcome.reason or outcome.status.value)
                    continue

                placed = outcome.order
                if placed is None:
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "chase_place_order",
                            "error": "maker_executor_missing_order_result",
                        }
                    )
                    continue

                used_px = outcome.used_price or target_px
                if outcome.repriced:
                    runner.store.record_event(
                        rec.intent_id,
                        "entry_post_only_repriced",
                        {
                            "old_price": str(target_px),
                            "new_price": str(used_px),
                            "order_id": placed.id,
                        },
                        ts_ms=now_ms,
                    )
                if outcome.fallback_taker:
                    runner.store.record_event(
                        rec.intent_id,
                        "entry_post_only_fallback_taker",
                        {"price": str(used_px), "order_id": placed.id},
                        ts_ms=now_ms,
                    )

                rec.sync_entry_order_ids([placed.id] if placed.id else [])
                if isinstance(rec.client_order_ids, dict) and outcome.used_client_id:
                    rec.client_order_ids["entry_cids"] = [outcome.used_client_id]
                runner._chase_counts[rec.intent_id] = chase_seq
                runner._last_chase_ts_ms[rec.intent_id] = now_ms
                runner.store.record_event(
                    rec.intent_id,
                    "entry_chased",
                    {
                        "old_order_id": None,
                        "new_order_id": placed.id,
                        "old_price": None,
                        "new_price": str(used_px),
                        "qty": str(order_qty),
                        "chase_seq": chase_seq,
                        "post_only": bool(use_post_only and not outcome.fallback_taker),
                    },
                    ts_ms=now_ms,
                )
                if placed.filled > ZERO:
                    p_px = placed.avg_price or placed.price or used_px
                    rec.filled_qty = str(placed.filled)
                    rec.avg_entry_price = str(p_px)
                    runner._set_status(rec, IntentStatus.ACTIVE)
                    if rec.activated_ts_ms is None:
                        rec.activated_ts_ms = now_ms
                    await runner._record_telemetry_fill(
                        rec,
                        placed,
                        fill_role="ENTRY",
                        ref_price=rec.intent.entry_price or target_px,
                        ts_ms=now_ms,
                        contract_size=prec.contract_size or ONE,
                        order_latency_ms=_ch1_latency_ms,
                        chase_attempts=chase_seq,
                        extra={
                            "path": "chase_empty_entry",
                            "fallback_taker": bool(outcome.fallback_taker),
                        },
                    )
                    await runner._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)
                    sl_req = _build_sl_order(
                        rec.intent,
                        placed.filled,
                        rec.intent.stop_loss,
                        prec,
                        suffix=f"c{chase_seq}",
                        stop_limit_slippage_pct=runner.config.stop_limit_slippage_pct,
                        client_id_prefix=runner.client_id_prefix,
                        hedge_mode=runner.hedge_mode,
                    )
                    if sl_req.qty > ZERO:
                        try:
                            sl_res = await runner.backend.place_order(sl_req)
                            _ensure_sl_order_accepted(sl_res)
                            rec.stop_order_id = sl_res.id
                            rec.sl_covered_qty = str(sl_req.qty)
                            sl_covered_qty = placed.filled
                        except Exception as sl_exc:  # noqa: BLE001 - P0-04 追价成交后挂止损失败立即紧急平仓
                            runner._record_api_error("chase_place_stop_loss", str(sl_exc), exc=sl_exc)
                            errors.append(
                                {
                                    "intent_id": rec.intent_id,
                                    "symbol": rec.intent.symbol,
                                    "stage": "chase_place_stop_loss",
                                    "error": str(sl_exc),
                                }
                            )
                            rec.updated_ts_ms = now_ms
                            runner.store.upsert_intent(rec)
                            await runner._emergency_close_unprotected(
                                rec,
                                qty=sl_req.qty,
                                reason="chase_stop_loss_placement_failed",
                                error=str(sl_exc),
                                now_ms=now_ms,
                                contract_size=prec.contract_size or ONE,
                            )
                            continue
                rec.updated_ts_ms = now_ms
                runner.store.upsert_intent(rec)
                if rec.status == IntentStatus.ACTIVE:
                    _ch2_rem = max(
                        ZERO, Decimal(rec.filled_qty) - Decimal(getattr(rec, "closed_qty", "0") or "0")
                    )
                    if _ch2_rem > ZERO:
                        await runner._sync_virtual_ledger_open(
                            rec,
                            open_qty=_ch2_rem,
                            entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.entry_price,
                            ts_ms=now_ms,
                        )
                    if not rec.tp_order_ids and rec.intent.take_profits:
                        tp_ids: List[str] = []
                        for tp_req in _build_tp_orders(
                            rec.intent,
                            Decimal(rec.filled_qty),
                            prec,
                            suffix=f"c{chase_seq}",
                            client_id_prefix=runner.client_id_prefix,
                            hedge_mode=runner.hedge_mode,
                        ):
                            tp_res = await runner.backend.place_order(tp_req)
                            if tp_res.id:
                                tp_ids.append(tp_res.id)
                        if tp_ids:
                            rec.tp_order_ids = tp_ids
                            rec.updated_ts_ms = now_ms
                            runner.store.upsert_intent(rec)
                    runner.store.record_event(
                        rec.intent_id,
                        "entry_filled",
                        {"filled_qty": rec.filled_qty, "avg_entry_price": rec.avg_entry_price},
                        ts_ms=now_ms,
                    )
                    await runner._notify(
                        "entry_filled",
                        "限价入场已成交并挂载止盈止损",
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "direction": str(rec.intent.direction),
                            "status": str(rec.status),
                            "avg_entry_price": rec.avg_entry_price,
                            "filled_qty": rec.filled_qty,
                            "stop_loss": str(rec.intent.stop_loss),
                            "take_profits": [
                                {"price": str(tp.price), "ratio": str(tp.ratio)}
                                for tp in rec.intent.take_profits
                            ],
                            "stop_order_id": rec.stop_order_id,
                            "tp_order_ids": list(rec.tp_order_ids),
                        },
                    )
                continue

            fetched: List[Tuple[str, Optional[OrderResult]]] = []
            for oid in entry_ids:
                try:
                    e_ord = await runner.backend.fetch_order(oid, rec.intent.symbol)
                    fetched.append((oid, e_ord))
                except Exception as exc:
                    fetched.append((oid, None))
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "chase_fetch_order",
                            "error": str(exc),
                        }
                    )

            already_filled = max(
                Decimal(rec.filled_qty),
                sum((o.filled for _, o in fetched if o is not None), ZERO),
            )
            total_open_qty = sum(
                (
                    (o.remaining if o.remaining > ZERO else o.amount)
                    for _, o in fetched
                    if o is not None and not o.is_terminal and o.filled <= ZERO
                ),
                ZERO,
            )

            updated_ids: List[str] = []
            updated_cids: List[str] = []
            ids_changed = False
            chased_any = False
            deferred_any = False
            any_slippage_oob = False
            last_deferred_reason: Optional[str] = None

            for oid, e_ord in fetched:
                if e_ord is None:
                    updated_ids.append(oid)
                    continue

                if e_ord.is_terminal or e_ord.filled > ZERO:
                    updated_ids.append(oid)
                    continue

                cur_px = e_ord.price
                if cur_px is None or cur_px <= ZERO:
                    updated_ids.append(oid)
                    continue

                base_px = rec.intent.entry_price or cur_px
                target_px = runner._clamp_chase_price(rec.intent, raw_target, base_px, tick)
                if target_px is None:
                    any_slippage_oob = True
                    updated_ids.append(oid)
                    continue

                if runner.config.chase_max_slippage_pct > ZERO and base_px > ZERO:
                    if (
                        (rec.intent.direction == TradeDirection.LONG and raw_target > target_px)
                        or (rec.intent.direction == TradeDirection.SHORT and raw_target < target_px)
                    ):
                        any_slippage_oob = True

                should_chase = (
                    (target_px >= cur_px + min_step)
                    if rec.intent.direction == TradeDirection.LONG
                    else (target_px <= cur_px - min_step)
                )
                if not should_chase:
                    updated_ids.append(oid)
                    continue

                stop_dist = abs(target_px - rec.intent.stop_loss)
                if stop_dist <= ZERO:
                    updated_ids.append(oid)
                    continue

                orig_qty = e_ord.remaining if e_ord.remaining > ZERO else e_ord.amount
                contract_size = prec.contract_size or ONE
                risk_qty = rec.intent.risk_budget_quote / (stop_dist * contract_size)
                cap_qty = rec.intent.max_notional_quote / (target_px * contract_size)
                max_total_allowed = floor_to_step(min(risk_qty, cap_qty), prec.amount_step)
                remaining_total_budget = max(ZERO, max_total_allowed - already_filled)
                if len(entry_ids) == 1 or total_open_qty <= ZERO:
                    new_qty = min(orig_qty, remaining_total_budget)
                else:
                    slice_cap = floor_to_step(
                        remaining_total_budget * orig_qty / total_open_qty,
                        prec.amount_step,
                    )
                    new_qty = min(orig_qty, slice_cap)

                if (
                    new_qty <= ZERO
                    or not check_min_amount(new_qty, prec.min_amount)
                    or not check_min_notional(target_px * contract_size, new_qty, prec.min_notional)
                ):
                    updated_ids.append(oid)
                    continue

                try:
                    cancel_res = await runner.backend.cancel_order(oid, rec.intent.symbol)
                except Exception as exc:
                    updated_ids.append(oid)
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "chase_cancel_order",
                            "error": str(exc),
                        }
                    )
                    continue

                if cancel_res.filled > ZERO:
                    updated_ids.append(oid)
                    ids_changed = True
                    prev_filled = Decimal(rec.filled_qty)
                    new_filled = prev_filled + cancel_res.filled
                    already_filled = max(already_filled, new_filled)
                    fill_px = cancel_res.avg_price or cancel_res.price or cur_px
                    if prev_filled > ZERO and rec.avg_entry_price is not None and fill_px is not None:
                        tot_n = prev_filled * Decimal(rec.avg_entry_price) + cancel_res.filled * fill_px
                        rec.avg_entry_price = str(tot_n / new_filled)
                    elif fill_px is not None:
                        rec.avg_entry_price = str(fill_px)
                    rec.filled_qty = str(new_filled)
                    runner._set_status(rec, IntentStatus.ACTIVE)
                    if rec.activated_ts_ms is None:
                        rec.activated_ts_ms = now_ms
                    await runner._record_telemetry_fill(
                        rec,
                        cancel_res,
                        fill_role="ENTRY",
                        ref_price=rec.intent.entry_price or cur_px,
                        ts_ms=now_ms,
                        contract_size=prec.contract_size or ONE,
                        chase_attempts=chase_seq,
                        extra={"path": "chase_cancel_filled"},
                    )
                    await runner._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)
                    rec.updated_ts_ms = now_ms
                    if rec.stop_order_id is None:
                        sl_req = _build_sl_order(
                            rec.intent,
                            new_filled,
                            rec.intent.stop_loss,
                            prec,
                            suffix=f"c{chase_seq}",
                            stop_limit_slippage_pct=runner.config.stop_limit_slippage_pct,
                            client_id_prefix=runner.client_id_prefix,
                            hedge_mode=runner.hedge_mode,
                        )
                        if sl_req.qty > ZERO:
                            try:
                                sl_res = await runner.backend.place_order(sl_req)
                                _ensure_sl_order_accepted(sl_res)
                                rec.stop_order_id = sl_res.id
                                rec.sl_covered_qty = str(sl_req.qty)
                                sl_covered_qty = new_filled
                            except Exception as sl_exc:  # noqa: BLE001 - P0-04
                                runner._record_api_error("chase_place_stop_loss", str(sl_exc), exc=sl_exc)
                                errors.append(
                                    {
                                        "intent_id": rec.intent_id,
                                        "symbol": rec.intent.symbol,
                                        "stage": "chase_place_stop_loss",
                                        "error": str(sl_exc),
                                    }
                                )
                                rec.updated_ts_ms = now_ms
                                runner.store.upsert_intent(rec)
                                await runner._emergency_close_unprotected(
                                    rec,
                                    qty=sl_req.qty,
                                    reason="chase_stop_loss_placement_failed",
                                    error=str(sl_exc),
                                    now_ms=now_ms,
                                    contract_size=contract_size,
                                )
                                break
                    rem_qty = floor_to_step(new_qty - cancel_res.filled, prec.amount_step)
                    if (
                        rem_qty <= ZERO
                        or not check_min_amount(rem_qty, prec.min_amount)
                        or not check_min_notional(target_px * contract_size, rem_qty, prec.min_notional)
                    ):
                        continue
                    order_qty = rem_qty
                else:
                    ids_changed = True
                    order_qty = new_qty

                use_post_only = (
                    rec.intent.execution_mode == ExecutionMode.BRACKET
                    and not is_taker_fallback
                )

                new_ord = PlannedOrder(
                    role="entry",
                    symbol=rec.intent.symbol,
                    side=entry_side,
                    order_type="limit",
                    qty=order_qty,
                    price=target_px,
                    post_only=use_post_only,
                    reduce_only=False,
                    margin=rec.intent.market_type.is_margin,
                    time_in_force="IOC" if is_taker_fallback else None,
                    client_id=maker_exec.derive_entry_client_id(rec.intent, chase_seq, "p"),
                    position_side=runner._effective_position_side(rec.intent),
                )

                # 轨道 3：统一委托 MakerEntryExecutor 执行重挂（P0-2/P0-5/P1-1/P1-2）
                _t0_ch2 = time.perf_counter()
                outcome = await maker_exec.place_entry_order(
                    new_ord,
                    intent=rec.intent,
                    precision=prec,
                    attempt_seq=chase_seq,
                    allow_immediate_reprice=True,
                    allow_taker_fallback=is_taker_fallback,
                )
                _ch2_latency_ms = (time.perf_counter() - _t0_ch2) * 1000.0
                runner._observe_order_latency(_ch2_latency_ms)
                if outcome.status == MakerPlaceStatus.RECONCILIATION_REQUIRED:
                    runner._record_entry_reconciliation_required(
                        rec, outcome, now_ms=now_ms, stage="chase_replace_entry"
                    )
                    if outcome.used_client_id and outcome.used_client_id not in updated_cids:
                        updated_cids.append(outcome.used_client_id)
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "chase_reconciliation_required",
                            "client_id": outcome.used_client_id,
                            "error": str(outcome.error or outcome.reason or "reconciliation_required"),
                        }
                    )
                    break
                if outcome.status == MakerPlaceStatus.FATAL_ERROR:
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "chase_place_order",
                            "error": str(outcome.error or outcome.reason or "chase_place_failed"),
                        }
                    )
                    runner.store.record_event(
                        rec.intent_id,
                        "entry_chase_failed",
                        {"old_order_id": oid, "old_price": str(cur_px), "target_price": str(target_px)},
                        ts_ms=now_ms,
                    )
                    continue

                if outcome.status in (
                    MakerPlaceStatus.POST_ONLY_REJECTED,
                    MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS,
                ):
                    # P1-2：不写 errors；若撤单已部分成交，ACTIVE 与已成交 oid 均已完整保留
                    deferred_any = True
                    last_deferred_reason = outcome.reason or outcome.status.value
                    runner.store.record_event(
                        rec.intent_id,
                        "entry_post_only_deferred",
                        {
                            "old_order_id": oid,
                            "old_price": str(cur_px),
                            "target_price": str(target_px),
                            "chase_seq": chase_seq,
                            "reason": last_deferred_reason,
                        },
                        ts_ms=now_ms,
                    )
                    continue

                placed = outcome.order
                if placed is None:
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "chase_place_order",
                            "error": "maker_executor_missing_order_result",
                        }
                    )
                    runner.store.record_event(
                        rec.intent_id,
                        "entry_chase_failed",
                        {"old_order_id": oid, "old_price": str(cur_px), "target_price": str(target_px)},
                        ts_ms=now_ms,
                    )
                    continue

                used_px = outcome.used_price or target_px
                if outcome.repriced:
                    runner.store.record_event(
                        rec.intent_id,
                        "entry_post_only_repriced",
                        {
                            "old_price": str(target_px),
                            "new_price": str(used_px),
                            "order_id": placed.id,
                        },
                        ts_ms=now_ms,
                    )
                if outcome.fallback_taker:
                    runner.store.record_event(
                        rec.intent_id,
                        "entry_post_only_fallback_taker",
                        {"price": str(used_px), "order_id": placed.id},
                        ts_ms=now_ms,
                    )
                target_px = used_px

                if placed.id:
                    updated_ids.append(placed.id)
                if outcome.used_client_id:
                    updated_cids.append(outcome.used_client_id)
                if placed.filled > ZERO:
                    already_filled += placed.filled
                chased_any = True

                runner.store.record_event(
                    rec.intent_id,
                    "entry_chased",
                    {
                        "old_order_id": oid,
                        "new_order_id": placed.id,
                        "old_price": str(cur_px),
                        "new_price": str(target_px),
                        "qty": str(order_qty),
                        "chase_seq": chase_seq,
                        "post_only": bool(use_post_only and not outcome.fallback_taker),
                    },
                    ts_ms=now_ms,
                )

                if placed.filled > ZERO:
                    prev_f = Decimal(rec.filled_qty)
                    tot_f = prev_f + placed.filled
                    p_px = placed.avg_price or placed.price or target_px
                    if prev_f > ZERO and rec.avg_entry_price is not None:
                        tot_notional = prev_f * Decimal(rec.avg_entry_price) + placed.filled * p_px
                        rec.avg_entry_price = str(tot_notional / tot_f)
                    else:
                        rec.avg_entry_price = str(p_px)
                    rec.filled_qty = str(tot_f)
                    runner._set_status(rec, IntentStatus.ACTIVE)
                    if rec.activated_ts_ms is None:
                        rec.activated_ts_ms = now_ms
                    await runner._record_telemetry_fill(
                        rec,
                        placed,
                        fill_role="ENTRY",
                        ref_price=rec.intent.entry_price or target_px,
                        ts_ms=now_ms,
                        contract_size=prec.contract_size or ONE,
                        order_latency_ms=_ch2_latency_ms,
                        chase_attempts=chase_seq,
                        extra={
                            "path": "chase_reprice",
                            "fallback_taker": bool(outcome.fallback_taker),
                        },
                    )
                    await runner._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)

            if not any_slippage_oob:
                runner._set_oob_count(rec, 0)
            elif (
                not chased_any
                and not deferred_any
                and already_filled <= ZERO
                and rec.status == IntentStatus.ENTERING
                and runner.config.chase_max_oob_checks > 0
            ):
                oob_seq = runner._get_oob_count(rec) + 1
                runner._set_oob_count(rec, oob_seq)
                runner._last_chase_ts_ms[rec.intent_id] = now_ms
                runner.store.record_event(
                    rec.intent_id,
                    "entry_chase_slippage_oob",
                    {
                        "oob_seq": oob_seq,
                        "max_oob_checks": runner.config.chase_max_oob_checks,
                        "raw_target": str(raw_target),
                        "max_slippage_pct": str(runner.config.chase_max_slippage_pct),
                    },
                    ts_ms=now_ms,
                )
                if oob_seq >= runner.config.chase_max_oob_checks:
                    remaining_ids: List[str] = []
                    oob_filled = Decimal(rec.filled_qty)
                    for cancel_oid in list(updated_ids):
                        try:
                            c_res = await runner.backend.cancel_order(cancel_oid, rec.intent.symbol)
                            if c_res.filled > ZERO:
                                oob_filled += c_res.filled
                                remaining_ids.append(cancel_oid)
                                c_px = c_res.avg_price or c_res.price or rec.intent.entry_price
                                if c_px is not None:
                                    rec.avg_entry_price = str(c_px)
                        except Exception as c_exc:  # noqa: BLE001
                            remaining_ids.append(cancel_oid)
                            errors.append(
                                {
                                    "intent_id": rec.intent_id,
                                    "symbol": rec.intent.symbol,
                                    "stage": "chase_oob_cancel_order",
                                    "error": str(c_exc),
                                }
                            )
                    if oob_filled > ZERO:
                        rec.filled_qty = str(oob_filled)
                        rec.sync_entry_order_ids(remaining_ids)
                        runner._set_status(rec, IntentStatus.ACTIVE)
                        if rec.activated_ts_ms is None:
                            rec.activated_ts_ms = now_ms
                        rec.updated_ts_ms = now_ms
                        runner.store.upsert_intent(rec)
                        await runner._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)
                    elif not remaining_ids:
                        rec.sync_entry_order_ids([])
                        if isinstance(rec.client_order_ids, dict):
                            rec.client_order_ids["entry_cids"] = []
                        runner._set_status(rec, IntentStatus.CLOSED)
                        rec.updated_ts_ms = now_ms
                        runner.store.upsert_intent(rec)
                        runner.store.record_event(
                            rec.intent_id,
                            "entries_terminated_unfilled",
                            {
                                "entry_order_ids": [],
                                "reason": "chase_slippage_oob_exceeded",
                                "oob_seq": oob_seq,
                            },
                            ts_ms=now_ms,
                        )
                        runner._cleanup_terminal_intent_state(rec.intent_id)
                        await runner._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=False)
                        continue

            if chased_any or deferred_any:
                runner._chase_counts[rec.intent_id] = chase_seq
                runner._last_chase_ts_ms[rec.intent_id] = now_ms

            if ids_changed or chased_any or deferred_any:
                rec.sync_entry_order_ids(updated_ids)
                if isinstance(rec.client_order_ids, dict):
                    pending_cids = list(rec.client_order_ids.get("pending_reconcile_cids") or [])
                    if pending_cids:
                        merged_cids: List[str] = []
                        for _c in list(updated_cids) + pending_cids:
                            if _c and _c not in merged_cids:
                                merged_cids.append(_c)
                        rec.client_order_ids["entry_cids"] = merged_cids
                        if not rec.client_order_ids.get("entry_cid"):
                            rec.client_order_ids["entry_cid"] = pending_cids[-1]
                    elif not updated_ids:
                        rec.client_order_ids["entry_cids"] = []
                    elif updated_cids:
                        rec.client_order_ids["entry_cids"] = list(updated_cids)
                rec.updated_ts_ms = now_ms
                runner.store.upsert_intent(rec)

            if (
                deferred_any
                and not updated_ids
                and not (isinstance(rec.client_order_ids, Mapping) and rec.client_order_ids.get("pending_reconcile_cids"))
                and Decimal(rec.filled_qty) <= ZERO
                and rec.status == IntentStatus.ENTERING
                and chase_seq >= runner.config.chase_max_reprices
            ):
                runner._set_status(rec, IntentStatus.CLOSED)
                rec.updated_ts_ms = now_ms
                runner.store.upsert_intent(rec)
                runner.store.record_event(
                    rec.intent_id,
                    "entries_terminated_unfilled",
                    {
                        "entry_order_ids": [],
                        "reason": last_deferred_reason or "post_only_rejected",
                        "chase_seq": chase_seq,
                    },
                    ts_ms=now_ms,
                )
                runner._cleanup_terminal_intent_state(rec.intent_id)
                await runner._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=False)
                continue

            if rec.status == IntentStatus.ACTIVE:
                tot_f = Decimal(rec.filled_qty)
                if tot_f > ZERO:
                    if rec.stop_order_id is None:
                        sl_req = _build_sl_order(
                            rec.intent,
                            tot_f,
                            rec.intent.stop_loss,
                            prec,
                            suffix=f"c{chase_seq}",
                            stop_limit_slippage_pct=runner.config.stop_limit_slippage_pct,
                            client_id_prefix=runner.client_id_prefix,
                            hedge_mode=runner.hedge_mode,
                        )
                        if sl_req.qty > ZERO:
                            try:
                                sl_res = await runner.backend.place_order(sl_req)
                                _ensure_sl_order_accepted(sl_res)
                                rec.stop_order_id = sl_res.id
                                rec.sl_covered_qty = str(sl_req.qty)
                                rec.updated_ts_ms = now_ms
                                runner.store.upsert_intent_with_event(
                                    rec,
                                    "stop_loss_placed",
                                    {"stop_order_id": sl_res.id, "qty": str(sl_req.qty)},
                                    ts_ms=now_ms,
                                )
                            except Exception as sl_exc:  # noqa: BLE001 - P0-04
                                runner._record_api_error("chase_place_stop_loss", str(sl_exc), exc=sl_exc)
                                errors.append(
                                    {
                                        "intent_id": rec.intent_id,
                                        "symbol": rec.intent.symbol,
                                        "stage": "chase_place_stop_loss",
                                        "error": str(sl_exc),
                                    }
                                )
                                await runner._emergency_close_unprotected(
                                    rec,
                                    qty=sl_req.qty,
                                    reason="chase_stop_loss_placement_failed",
                                    error=str(sl_exc),
                                    now_ms=now_ms,
                                    contract_size=prec.contract_size or ONE,
                                )
                                continue
                    elif tot_f > sl_covered_qty:
                        old_sl_id = rec.stop_order_id
                        ev_seq = len(runner.store.list_events(rec.intent_id))
                        sl_req = _build_sl_order(
                            rec.intent,
                            tot_f,
                            rec.intent.stop_loss,
                            prec,
                            suffix=f"s{ev_seq}",
                            stop_limit_slippage_pct=runner.config.stop_limit_slippage_pct,
                            client_id_prefix=runner.client_id_prefix,
                            hedge_mode=runner.hedge_mode,
                        )
                        if sl_req.qty > ZERO:
                            try:
                                new_sl = await runner.backend.place_order(sl_req)
                                _ensure_sl_order_accepted(new_sl)
                            except Exception as sl_exc:  # noqa: BLE001 - P0-04 扩容止损失败立即紧急平仓未保护差额
                                runner._record_api_error("chase_resize_stop_loss", str(sl_exc), exc=sl_exc)
                                errors.append(
                                    {
                                        "intent_id": rec.intent_id,
                                        "symbol": rec.intent.symbol,
                                        "stage": "chase_resize_stop_loss",
                                        "error": str(sl_exc),
                                    }
                                )
                                unprotected_qty = max(ZERO, tot_f - sl_covered_qty) or tot_f
                                await runner._emergency_close_unprotected(
                                    rec,
                                    qty=unprotected_qty,
                                    reason="chase_stop_loss_resize_failed",
                                    error=str(sl_exc),
                                    now_ms=now_ms,
                                    contract_size=prec.contract_size or ONE,
                                )
                                continue
                            rec.stop_order_id = new_sl.id
                            rec.sl_covered_qty = str(sl_req.qty)
                            rec.updated_ts_ms = now_ms
                            runner.store.upsert_intent(rec)
                            try:
                                await runner.backend.cancel_order(old_sl_id, rec.intent.symbol)
                            except Exception as exc:
                                runner.store.record_event(
                                    rec.intent_id,
                                    "old_stop_cancel_failed",
                                    {
                                        "old_stop_order_id": old_sl_id,
                                        "new_stop_order_id": new_sl.id,
                                        "error": str(exc),
                                    },
                                    ts_ms=now_ms,
                                )
                            runner.store.record_event(
                                rec.intent_id,
                                "stop_loss_resized",
                                {
                                    "old_stop_order_id": old_sl_id,
                                    "new_stop_order_id": new_sl.id,
                                    "qty": str(tot_f),
                                },
                                ts_ms=now_ms,
                            )

                    if not rec.tp_order_ids and rec.intent.take_profits:
                        tp_ids = []
                        for tp_req in _build_tp_orders(
                            rec.intent,
                            tot_f,
                            prec,
                            suffix=f"c{chase_seq}",
                            client_id_prefix=runner.client_id_prefix,
                            hedge_mode=runner.hedge_mode,
                        ):
                            tp_res = await runner.backend.place_order(tp_req)
                            if tp_res.id:
                                tp_ids.append(tp_res.id)
                        if tp_ids:
                            rec.tp_order_ids = tp_ids
                            rec.updated_ts_ms = now_ms
                            runner.store.upsert_intent(rec)
                            runner.store.record_event(
                                rec.intent_id,
                                "take_profits_placed",
                                {"tp_order_ids": tp_ids, "qty": str(tot_f)},
                                ts_ms=now_ms,
                            )

                    _ch3_rem = max(
                        ZERO, tot_f - Decimal(getattr(rec, "closed_qty", "0") or "0")
                    )
                    if _ch3_rem > ZERO:
                        await runner._sync_virtual_ledger_open(
                            rec,
                            open_qty=_ch3_rem,
                            entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.entry_price,
                            ts_ms=now_ms,
                        )

                if prev_status == IntentStatus.ENTERING:
                    runner.store.record_event(
                        rec.intent_id,
                        "entry_filled",
                        {"filled_qty": rec.filled_qty, "avg_entry_price": rec.avg_entry_price},
                        ts_ms=now_ms,
                    )
                    await runner._notify(
                        "entry_filled",
                        "限价入场已成交并挂载止盈止损",
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "direction": str(rec.intent.direction),
                            "status": str(rec.status),
                            "avg_entry_price": rec.avg_entry_price,
                            "filled_qty": rec.filled_qty,
                            "stop_loss": str(rec.intent.stop_loss),
                            "take_profits": [
                                {"price": str(tp.price), "ratio": str(tp.ratio)}
                                for tp in rec.intent.take_profits
                            ],
                            "stop_order_id": rec.stop_order_id,
                            "tp_order_ids": list(rec.tp_order_ids),
                        },
                    )

        return errors

    async def expire_stale_entering_intents(self, now_ms: int) -> None:
        """检查已过 expires_at_ms 的未终态挂单，自动撤单并标记 EXPIRED（有成交则仅撤剩余入场单）。"""
        runner = self.runner
        for rec in runner._list_account_non_terminal_intents():
            if rec.intent.expires_at_ms is None or now_ms <= rec.intent.expires_at_ms:
                continue
            if rec.status != IntentStatus.ENTERING:
                continue
            if isinstance(runner.backend, _runner_mod().DryRunBackend) and not rec.dry_run:
                continue
            entry_ids = [oid for oid in (rec.entry_order_id or "").split(",") if oid]
            prev_filled = Decimal(rec.filled_qty)
            loop_filled = ZERO
            observed_notional = ZERO
            cancel_failed = False
            for oid in entry_ids:
                ord_res: Optional[OrderResult] = None
                try:
                    e_ord = await runner.backend.fetch_order(oid, rec.intent.symbol)
                    ord_res = e_ord
                    if not e_ord.is_terminal:
                        ord_res = await runner.backend.cancel_order(oid, rec.intent.symbol)
                except Exception:
                    try:
                        ord_res = await runner.backend.cancel_order(oid, rec.intent.symbol)
                    except Exception as cancel_exc:
                        cancel_failed = True
                        runner.store.record_event(
                            rec.intent_id,
                            "expire_cancel_failed",
                            {"order_id": oid, "error": str(cancel_exc)},
                            ts_ms=now_ms,
                        )
                if ord_res is not None and ord_res.filled > ZERO:
                    loop_filled += ord_res.filled
                    px = ord_res.avg_price or ord_res.price
                    if px is not None:
                        observed_notional += ord_res.filled * px

            effective_filled = max(prev_filled, loop_filled)

            if effective_filled > ZERO:
                rec.filled_qty = str(effective_filled)
                if observed_notional > ZERO:
                    rec.avg_entry_price = str(observed_notional / effective_filled)
                # P1-01: 撤单发现已有部分成交时，就地完成 ENTERING -> ACTIVE 迁移、
                # VirtualLedger 同步与保护单挂载，绝不留裸仓滞留在 ENTERING 态。
                runner._set_status(rec, IntentStatus.ACTIVE)
                rec.updated_ts_ms = now_ms
                runner.store.upsert_intent(rec)
                runner.store.record_event(
                    rec.intent_id,
                    "entry_expired_partial_canceled",
                    {"expires_at_ms": rec.intent.expires_at_ms, "filled_qty": rec.filled_qty, "ts_ms": now_ms},
                    ts_ms=now_ms,
                )
                _active_rem_qty = max(
                    ZERO, effective_filled - Decimal(getattr(rec, "closed_qty", "0") or "0")
                )
                if _active_rem_qty > ZERO:
                    await runner._sync_virtual_ledger_open(
                        rec,
                        open_qty=_active_rem_qty,
                        entry_price=(
                            Decimal(rec.avg_entry_price)
                            if rec.avg_entry_price
                            else rec.intent.entry_price
                        ),
                        ts_ms=now_ms,
                    )
                    precision = default_precision_for_symbol(rec.intent.symbol)
                    if rec.stop_order_id is None:
                        sl_req = _build_sl_order(
                            rec.intent,
                            _active_rem_qty,
                            rec.intent.stop_loss,
                            precision,
                            suffix="ep",
                            stop_limit_slippage_pct=runner.config.stop_limit_slippage_pct,
                            client_id_prefix=runner.client_id_prefix,
                            hedge_mode=runner.hedge_mode,
                        )
                        if sl_req.qty > ZERO:
                            if isinstance(rec.client_order_ids, dict) and sl_req.client_id:
                                rec.client_order_ids["sl_cid"] = sl_req.client_id
                                rec.updated_ts_ms = now_ms
                                runner.store.upsert_intent(rec)
                            try:
                                sl_res = await runner.backend.place_order(sl_req)
                                _ensure_sl_order_accepted(sl_res)
                            except Exception as sl_exc:  # noqa: BLE001
                                runner._record_api_error(
                                    "expire_partial_place_stop_loss", str(sl_exc), exc=sl_exc
                                )
                                await runner._emergency_close_unprotected(
                                    rec,
                                    qty=sl_req.qty,
                                    reason="expire_partial_stop_loss_failed",
                                    error=str(sl_exc),
                                    now_ms=now_ms,
                                    contract_size=precision.contract_size or ONE,
                                )
                                continue
                            rec.stop_order_id = sl_res.id
                            rec.sl_covered_qty = str(sl_req.qty)
                            rec.updated_ts_ms = now_ms
                            runner.store.upsert_intent(rec)
                            runner.store.record_event(
                                rec.intent_id,
                                "stop_loss_placed",
                                {
                                    "stop_order_id": sl_res.id,
                                    "qty": str(sl_req.qty),
                                    "source": "expire_stale_entering_partial",
                                },
                                ts_ms=now_ms,
                            )
                    if (
                        rec.status == IntentStatus.ACTIVE
                        and not rec.tp_order_ids
                        and rec.intent.take_profits
                    ):
                        tp_reqs = _build_tp_orders(
                            rec.intent,
                            _active_rem_qty,
                            precision,
                            suffix="ep",
                            client_id_prefix=runner.client_id_prefix,
                            hedge_mode=runner.hedge_mode,
                        )
                        placed_tp_ids: List[str] = []
                        for tp_req in tp_reqs:
                            try:
                                tp_res = await runner.backend.place_order(tp_req)
                                placed_tp_ids.append(tp_res.id)
                            except Exception as tp_exc:  # noqa: BLE001
                                runner._record_api_error(
                                    "expire_partial_place_take_profit", str(tp_exc), exc=tp_exc
                                )
                                logger.warning(
                                    "过期部分成交补挂止盈失败 (%s): %s", rec.intent_id, tp_exc
                                )
                        if placed_tp_ids:
                            rec.tp_order_ids = placed_tp_ids
                            rec.updated_ts_ms = now_ms
                            runner.store.upsert_intent(rec)
                            runner.store.record_event(
                                rec.intent_id,
                                "take_profits_placed",
                                {
                                    "tp_order_ids": placed_tp_ids,
                                    "source": "expire_stale_entering_partial",
                                },
                                ts_ms=now_ms,
                            )
            elif not cancel_failed:
                runner._set_status(rec, IntentStatus.EXPIRED)
                rec.reject_reason = "挂单超时过期撤单"
                rec.updated_ts_ms = now_ms
                runner.store.upsert_intent_with_event(
                    rec,
                    "expired_canceled",
                    {"expires_at_ms": rec.intent.expires_at_ms, "ts_ms": now_ms},
                    ts_ms=now_ms,
                )
                runner._cleanup_terminal_intent_state(rec.intent_id)
                await runner._notify(
                    "signal_expired",
                    "挂单超时过期已撤单",
                    {
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "direction": str(rec.intent.direction),
                        "reason": "挂单超时过期撤单",
                    },
                )
