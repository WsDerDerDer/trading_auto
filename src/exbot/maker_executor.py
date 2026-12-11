# -*- coding: utf-8 -*-
"""统一 Maker / Post-Only 入场单执行器（MakerEntryExecutor）。

将 ``ExecutionRunner`` 中分散的三套入场下单轨道（首次提交、无挂单恢复、撤旧重挂）
收敛为单一执行内核，统一处理：

* **P0-2**：Binance 异常态（``-5022`` / ``is_post_only_rejection``）与 OKX 受理后
  0 成交即刻撤单态（``post_only=True and status == CANCELED and filled <= 0``）等价判定；
* **P0-5**：通过 ``planner._resolve_order_client_id(..., suffix=f"a{attempt_seq}{tag}")``
  派生确定性且任意追单轮次零碰撞、严格 ``<= 32`` ASCII 字符的 ``client_id``；
* **P1-1**：``chase_fallback_to_taker=False`` 双重硬锁绝对禁止 ``post_only=False``；
  即使 ``chase_fallback_to_taker=True`` 且 ``allow_taker_fallback=True``，若盘口越过
  ``clamp_chase_price`` 滑点或 SL/TP 边界也绝不越界吃单，返回 ``SKIPPED_OUT_OF_BOUNDS``。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
from typing import Any, Optional

from exexec.exchanges.common import is_post_only_rejection
from exexec.models import ZERO, MarketPrecision, OrderResult, OrderStatus

from .chaser import clamp_chase_price, maker_chase_target_price
from .intent import TradeIntent
from .planner import PlannedOrder, _resolve_order_client_id

__all__ = [
    "MakerPlaceStatus",
    "MakerPlaceOutcome",
    "MakerEntryExecutor",
]


class MakerPlaceStatus(str, Enum):
    """Maker 入场单单次尝试的结构化结果枚举。"""

    PLACED = "placed"
    POST_ONLY_REJECTED = "post_only_rejected"
    SKIPPED_OUT_OF_BOUNDS = "skipped_bounds"
    FATAL_ERROR = "fatal_error"


@dataclass(frozen=True)
class MakerPlaceOutcome:
    """``MakerEntryExecutor.place_entry_order`` 的结构化返回值。"""

    status: MakerPlaceStatus
    order: Optional[OrderResult] = None
    used_price: Optional[Decimal] = None
    used_client_id: Optional[str] = None
    repriced: bool = False
    fallback_taker: bool = False
    attempts_used: int = 1
    reason: Optional[str] = None
    error: Optional[Exception] = None


class MakerEntryExecutor:
    """统一的 Maker / Post-Only 入场单执行器。"""

    def __init__(
        self,
        backend: Any,
        config: Any,
        *,
        client_id_prefix: Optional[str] = None,
    ) -> None:
        self.backend = backend
        self.config = config
        self.client_id_prefix = client_id_prefix

    @staticmethod
    def is_silent_post_only_cancel(ord_req: PlannedOrder, res: OrderResult) -> bool:
        """P0-2：识别 OKX 等交易所 post_only 穿盘后受理但 0 成交即刻撤单的非异常形态。"""
        return bool(
            ord_req.post_only
            and res.status == OrderStatus.CANCELED
            and res.filled <= ZERO
        )

    def derive_entry_client_id(
        self,
        intent: TradeIntent,
        attempt_seq: int,
        tag: str,
    ) -> str:
        """P0-5：统一派生入场单 client_id（兼容 strategy_id 为空与任意大 attempt_seq，严格 <= 32 字符）。"""
        safe_seq = max(0, int(attempt_seq))
        safe_tag = str(tag or "p")[:2]
        return _resolve_order_client_id(
            "exbot",
            "entry",
            intent,
            safe_seq,
            extra=f"{intent.intent_id[:4]}{safe_tag}",
            suffix=f"a{safe_seq}{safe_tag}",
            client_id_prefix=self.client_id_prefix,
        )

    async def place_entry_order(
        self,
        ord_req: PlannedOrder,
        *,
        intent: TradeIntent,
        precision: MarketPrecision,
        attempt_seq: int,
        allow_immediate_reprice: bool = True,
        allow_taker_fallback: bool = False,
    ) -> MakerPlaceOutcome:
        """执行单笔入场单下单，并在 post_only 穿盘拒单/静默撤单时执行即时重算或受控兜底。"""
        attempts = 1
        last_reason = "post_only_rejected"

        # 步骤 1：按调用方给定的 ord_req 直接下单
        try:
            res = await self.backend.place_order(ord_req)
            if not self.is_silent_post_only_cancel(ord_req, res):
                return MakerPlaceOutcome(
                    status=MakerPlaceStatus.PLACED,
                    order=res,
                    used_price=ord_req.price,
                    used_client_id=ord_req.client_id,
                    repriced=False,
                    fallback_taker=False,
                    attempts_used=attempts,
                )
            last_reason = "post_only_silent_cancel"
        except Exception as exc:  # noqa: BLE001
            if not (ord_req.post_only and is_post_only_rejection(exc)):
                return MakerPlaceOutcome(
                    status=MakerPlaceStatus.FATAL_ERROR,
                    used_price=ord_req.price,
                    used_client_id=ord_req.client_id,
                    attempts_used=attempts,
                    reason=str(exc),
                    error=exc,
                )
            last_reason = str(exc)

        # 步骤 2：post_only 拒单或静默撤单 -> 按最新盘口即时重算 1 次
        retry_req = ord_req
        did_reprice_attempt = False
        if allow_immediate_reprice:
            fetch_ticker_fn = getattr(self.backend, "fetch_ticker", None)
            new_price = ord_req.price
            if callable(fetch_ticker_fn):
                try:
                    ticker = await fetch_ticker_fn(intent.symbol)
                    target_px = maker_chase_target_price(
                        intent.direction,
                        ticker,
                        precision.price_tick,
                    )
                    if target_px is not None:
                        base_px = intent.entry_price or ord_req.price or target_px
                        clamped_px = clamp_chase_price(
                            intent,
                            target_px,
                            base_px,
                            precision.price_tick,
                            max_slippage_pct=self.config.chase_max_slippage_pct,
                        )
                        if clamped_px is None:
                            # P1-1：盘口已越过滑点或 SL/TP 安全边界，绝不强行挂单或越界吃单
                            return MakerPlaceOutcome(
                                status=MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS,
                                used_price=None,
                                used_client_id=None,
                                repriced=False,
                                fallback_taker=False,
                                attempts_used=attempts,
                                reason="maker_reprice_out_of_bounds",
                            )
                        new_price = clamped_px
                except Exception:  # noqa: BLE001
                    pass

            retry_cid = self.derive_entry_client_id(intent, attempt_seq, "r")
            retry_req = replace(ord_req, price=new_price, client_id=retry_cid)
            did_reprice_attempt = True
            attempts += 1
            try:
                retry_res = await self.backend.place_order(retry_req)
                if not self.is_silent_post_only_cancel(retry_req, retry_res):
                    return MakerPlaceOutcome(
                        status=MakerPlaceStatus.PLACED,
                        order=retry_res,
                        used_price=retry_req.price,
                        used_client_id=retry_req.client_id,
                        repriced=True,
                        fallback_taker=False,
                        attempts_used=attempts,
                    )
                last_reason = "post_only_silent_cancel"
            except Exception as retry_exc:  # noqa: BLE001
                if not is_post_only_rejection(retry_exc):
                    return MakerPlaceOutcome(
                        status=MakerPlaceStatus.FATAL_ERROR,
                        used_price=retry_req.price,
                        used_client_id=retry_req.client_id,
                        repriced=True,
                        fallback_taker=False,
                        attempts_used=attempts,
                        reason=str(retry_exc),
                        error=retry_exc,
                    )
                last_reason = str(retry_exc)

        # 步骤 3：P1-1 双重硬锁 —— 仅当 config.chase_fallback_to_taker 与 allow_taker_fallback 同时为 True 时才允许受控限价兜底
        if bool(getattr(self.config, "chase_fallback_to_taker", False)) and bool(
            allow_taker_fallback
        ):
            fb_price = retry_req.price
            if not allow_immediate_reprice:
                fetch_ticker_fn = getattr(self.backend, "fetch_ticker", None)
                if callable(fetch_ticker_fn):
                    try:
                        ticker = await fetch_ticker_fn(intent.symbol)
                        target_px = maker_chase_target_price(
                            intent.direction,
                            ticker,
                            precision.price_tick,
                        )
                        if target_px is not None:
                            base_px = intent.entry_price or ord_req.price or target_px
                            clamped_px = clamp_chase_price(
                                intent,
                                target_px,
                                base_px,
                                precision.price_tick,
                                max_slippage_pct=self.config.chase_max_slippage_pct,
                            )
                            if clamped_px is None:
                                return MakerPlaceOutcome(
                                    status=MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS,
                                    used_price=None,
                                    used_client_id=None,
                                    repriced=did_reprice_attempt,
                                    fallback_taker=False,
                                    attempts_used=attempts,
                                    reason="taker_fallback_out_of_bounds",
                                )
                            fb_price = clamped_px
                    except Exception:  # noqa: BLE001
                        pass

            fb_cid = self.derive_entry_client_id(intent, attempt_seq, "t")
            fb_req = replace(
                retry_req,
                price=fb_price,
                post_only=False,
                time_in_force="IOC",
                client_id=fb_cid,
            )
            attempts += 1
            try:
                fb_res = await self.backend.place_order(fb_req)
                return MakerPlaceOutcome(
                    status=MakerPlaceStatus.PLACED,
                    order=fb_res,
                    used_price=fb_req.price,
                    used_client_id=fb_req.client_id,
                    repriced=did_reprice_attempt,
                    fallback_taker=True,
                    attempts_used=attempts,
                )
            except Exception as fb_exc:  # noqa: BLE001
                return MakerPlaceOutcome(
                    status=MakerPlaceStatus.FATAL_ERROR,
                    used_price=fb_req.price,
                    used_client_id=fb_req.client_id,
                    repriced=did_reprice_attempt,
                    fallback_taker=True,
                    attempts_used=attempts,
                    reason=str(fb_exc),
                    error=fb_exc,
                )

        # 未允许 Taker 兜底：安静返回 POST_ONLY_REJECTED，由调用方按追单策略延迟或终结
        return MakerPlaceOutcome(
            status=MakerPlaceStatus.POST_ONLY_REJECTED,
            used_price=retry_req.price,
            used_client_id=retry_req.client_id,
            repriced=did_reprice_attempt,
            fallback_taker=False,
            attempts_used=attempts,
            reason=last_reason,
        )
