# -*- coding: utf-8 -*-
"""统一 Maker / Post-Only 入场单执行器（MakerEntryExecutor）。

将 ``ExecutionRunner`` 中分散的三套入场下单轨道（首次提交、无挂单恢复、撤旧重挂）
收敛为单一执行内核，统一处理：

* **P0-2 / AUD-EX-P1-04**：Binance 异常态（``-5022`` / ``is_post_only_rejection``）、
  Binance GTX 过期态（``post_only=True and status == EXPIRED and filled <= 0``）与
  OKX 受理后 0 成交即刻撤单态（``post_only=True and status == CANCELED and filled <= 0``）等价判定；
* **P0-5 / AUD-EX-P1-05**：通过 ``planner._resolve_order_client_id(..., suffix=f"a{attempt_seq}{tag}")``
  派生确定性且任意追单轮次零碰撞、严格 ``<= 32`` 纯字母数字 ASCII 的 ``client_id``；
* **AUD-EX-P0-07**：在 ``GridNetworkTimeoutError`` / ``GridTemporaryNetworkError`` 时，
  先调用 ``backend.fetch_order_by_client_id`` 核查交易所状态防止重复下单；找回有效单直接返回
  ``PLACED``，未找到或查询失败返回 ``RECONCILIATION_REQUIRED`` 并保留 ``used_client_id``；
* **P1-1 / AUD-EX-P1-02 / AUD-EX-P1-03**：``chase_fallback_to_taker=False`` 双重硬锁绝对禁止
  ``post_only=False``；Step 3 Taker 兜底始终刷新盘口、使用 ``taker_chase_target_price`` +
  ``clamp_chase_price(..., reject_on_slippage_exceeded=True)``、``fetch_ticker`` 异常 Fail-Closed，
  且 IOC 0 成交撤单/过期绝不返回 ``PLACED``。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
import hashlib
import re
from typing import Any, Awaitable, Callable, Mapping, Optional

import inspect
import logging

from exexec.exchanges.base import (
    GridDuplicateOrderError,
    GridNetworkTimeoutError,
    GridTemporaryNetworkError,
)

logger = logging.getLogger(__name__)
from exexec.exchanges.common import is_post_only_rejection
from exexec.models import ZERO, MarketPrecision, OrderResult, OrderStatus, Ticker, to_decimal

from .chaser import clamp_chase_price, maker_chase_target_price, taker_chase_target_price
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
    RECONCILIATION_REQUIRED = "reconciliation_required"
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
        ticker_fn: Optional[Callable[[str], Awaitable[Optional[Ticker]]]] = None,
    ) -> None:
        self.backend = backend
        self.config = config
        self.client_id_prefix = client_id_prefix
        self.ticker_fn = ticker_fn

    @staticmethod
    def _has_valid_bbo(ticker: Any) -> bool:
        """检查行情快照是否包含有效的 L1 买卖盘报价（bid > 0 且 ask > 0，全 Decimal）。"""
        if ticker is None:
            return False
        bid_raw = ticker.get("bid") if isinstance(ticker, Mapping) else getattr(ticker, "bid", None)
        ask_raw = ticker.get("ask") if isinstance(ticker, Mapping) else getattr(ticker, "ask", None)
        try:
            bid = to_decimal(bid_raw) if bid_raw is not None else None
            ask = to_decimal(ask_raw) if ask_raw is not None else None
        except Exception:  # noqa: BLE001
            return False
        return bool(bid is not None and bid > ZERO and ask is not None and ask > ZERO)

    async def _fetch_reprice_ticker(self, symbol: str) -> Optional[Ticker]:
        """P1-1: 优先通过 ``self.ticker_fn`` 获取 WS 实时 BBO，异常或缺失有效 bid/ask 时自动回退 REST。"""
        rest_fetch = getattr(self.backend, "fetch_ticker", None)
        ws_fn = self.ticker_fn
        if callable(ws_fn):
            try:
                ws_ticker = await ws_fn(symbol)
            except Exception as ws_exc:  # noqa: BLE001
                logger.warning(
                    "MakerEntryExecutor ticker_fn failed for %s, falling back to REST fetch_ticker: %s",
                    symbol,
                    ws_exc,
                )
                if callable(rest_fetch):
                    return await rest_fetch(symbol)
                raise
            if self._has_valid_bbo(ws_ticker):
                return ws_ticker
            if callable(rest_fetch):
                rest_ticker = await rest_fetch(symbol)
                return rest_ticker if rest_ticker is not None else ws_ticker
            return ws_ticker
        if callable(rest_fetch):
            return await rest_fetch(symbol)
        return None

    @staticmethod
    def is_silent_post_only_cancel(ord_req: PlannedOrder, res: OrderResult) -> bool:
        """P0-2 / AUD-EX-P1-04：识别 OKX / Binance GTX 等交易所 post_only 穿盘后受理但 0 成交即刻撤单或过期的非异常形态。"""
        return bool(
            ord_req.post_only
            and res.status in (OrderStatus.CANCELED, OrderStatus.EXPIRED)
            and res.filled <= ZERO
        )

    @staticmethod
    def _is_transient_network_error(exc: BaseException) -> bool:
        return isinstance(exc, (GridNetworkTimeoutError, GridTemporaryNetworkError))

    @staticmethod
    def _is_recovered_order_valid(res: OrderResult) -> bool:
        if res.status == OrderStatus.REJECTED:
            return False
        if res.status in (OrderStatus.CANCELED, OrderStatus.EXPIRED) and res.filled <= ZERO:
            return False
        return True

    async def _recover_after_network_error(
        self,
        ord_req: PlannedOrder,
        exc: Exception,
        *,
        repriced: bool,
        fallback_taker: bool,
        attempts: int,
    ) -> MakerPlaceOutcome:
        """AUD-EX-P0-07：超时/断连后按 client_id 查单幂等恢复；无法确认则返回 RECONCILIATION_REQUIRED。"""
        cid = ord_req.client_id
        fetch_by_cid = getattr(self.backend, "fetch_order_by_client_id", None)
        if cid and callable(fetch_by_cid):
            try:
                _param_names = []
                try:
                    _sig = inspect.signature(fetch_by_cid)
                    _param_names = [
                        name
                        for name, param in _sig.parameters.items()
                        if param.kind
                        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    ]
                except (TypeError, ValueError):
                    _param_names = []
                if _param_names and _param_names[0] == "symbol":
                    recovered = await fetch_by_cid(ord_req.symbol, cid)
                else:
                    recovered = await fetch_by_cid(cid, ord_req.symbol)
            except Exception as lookup_exc:  # noqa: BLE001
                return MakerPlaceOutcome(
                    status=MakerPlaceStatus.RECONCILIATION_REQUIRED,
                    order=None,
                    used_price=ord_req.price,
                    used_client_id=cid,
                    repriced=repriced,
                    fallback_taker=fallback_taker,
                    attempts_used=attempts,
                    reason=f"reconciliation_required:lookup_failed:{lookup_exc}",
                    error=exc,
                )
            if recovered is not None:
                if self._is_recovered_order_valid(recovered):
                    return MakerPlaceOutcome(
                        status=MakerPlaceStatus.PLACED,
                        order=recovered,
                        used_price=ord_req.price,
                        used_client_id=cid,
                        repriced=repriced,
                        fallback_taker=fallback_taker,
                        attempts_used=attempts,
                        reason="recovered_by_client_id",
                    )
                return MakerPlaceOutcome(
                    status=MakerPlaceStatus.RECONCILIATION_REQUIRED,
                    order=None,
                    used_price=ord_req.price,
                    used_client_id=cid,
                    repriced=repriced,
                    fallback_taker=fallback_taker,
                    attempts_used=attempts,
                    reason=f"reconciliation_required:recovered_unusable_{recovered.status.value}",
                    error=exc,
                )
            return MakerPlaceOutcome(
                status=MakerPlaceStatus.RECONCILIATION_REQUIRED,
                order=None,
                used_price=ord_req.price,
                used_client_id=cid,
                repriced=repriced,
                fallback_taker=fallback_taker,
                attempts_used=attempts,
                reason=f"reconciliation_required:not_found_after_network_error:{exc}",
                error=exc,
            )

        return MakerPlaceOutcome(
            status=MakerPlaceStatus.RECONCILIATION_REQUIRED,
            order=None,
            used_price=ord_req.price,
            used_client_id=cid,
            repriced=repriced,
            fallback_taker=fallback_taker,
            attempts_used=attempts,
            reason=f"reconciliation_required:lookup_unsupported:{exc}",
            error=exc,
        )

    def derive_entry_client_id(
        self,
        intent: TradeIntent,
        attempt_seq: int,
        tag: str,
    ) -> str:
        """P0-5 / AUD-EX-P1-05：统一派生入场单 client_id（兼容 strategy_id 为空与任意大 attempt_seq，严格 <= 32 字符）。"""
        safe_seq = max(0, int(attempt_seq))
        safe_tag = re.sub(r"[^A-Za-z0-9]", "", str(tag or "p"))[:2] or "p"
        suffix = f"a{safe_seq}{safe_tag}"
        short_digest = hashlib.sha1(f"{intent.intent_id}:{suffix}".encode("utf-8")).hexdigest()[:8]
        return _resolve_order_client_id(
            "exbot",
            "entry",
            intent,
            safe_seq,
            extra=short_digest,
            suffix=suffix,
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
            if self._is_transient_network_error(exc) or isinstance(exc, GridDuplicateOrderError):
                return await self._recover_after_network_error(
                    ord_req,
                    exc,
                    repriced=False,
                    fallback_taker=False,
                    attempts=attempts,
                )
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
            has_ticker_source = callable(self.ticker_fn) or callable(
                getattr(self.backend, "fetch_ticker", None)
            )
            new_price = ord_req.price
            if has_ticker_source:
                try:
                    ticker = await self._fetch_reprice_ticker(intent.symbol)
                    target_px = (
                        maker_chase_target_price(
                            intent.direction,
                            ticker,
                            precision.price_tick,
                        )
                        if ticker is not None
                        else None
                    )
                    if target_px is not None:
                        base_px = intent.entry_price or ord_req.price or target_px
                        clamped_px = clamp_chase_price(
                            intent,
                            target_px,
                            base_px,
                            precision.price_tick,
                            max_slippage_pct=self.config.chase_max_slippage_pct,
                            reject_on_slippage_exceeded=True,
                        )
                        if clamped_px is None:
                            # P1-1 / AUD-EX-P1-03：盘口已越过滑点或 SL/TP 安全边界，绝不强行挂单或越界吃单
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
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "MakerEntryExecutor reprice fetch_ticker failed for %s: %s",
                        intent.symbol,
                        exc,
                    )
                    return MakerPlaceOutcome(
                        status=MakerPlaceStatus.POST_ONLY_REJECTED,
                        used_price=None,
                        used_client_id=None,
                        repriced=False,
                        fallback_taker=False,
                        attempts_used=attempts,
                        reason=f"reprice_ticker_failed:{exc}",
                        error=exc,
                    )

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
                if self._is_transient_network_error(retry_exc) or isinstance(retry_exc, GridDuplicateOrderError):
                    return await self._recover_after_network_error(
                        retry_req,
                        retry_exc,
                        repriced=True,
                        fallback_taker=False,
                        attempts=attempts,
                    )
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

        # 步骤 3：P1-1 / AUD-EX-P1-02 双重硬锁 —— 仅当 config.chase_fallback_to_taker 与 allow_taker_fallback 同时为 True 时才允许受控限价兜底
        if bool(getattr(self.config, "chase_fallback_to_taker", False)) and bool(
            allow_taker_fallback
        ):
            fb_price = retry_req.price
            fetch_ticker_fn = getattr(self.backend, "fetch_ticker", None)
            if callable(fetch_ticker_fn):
                try:
                    ticker = await fetch_ticker_fn(intent.symbol)
                except Exception as ticker_exc:  # noqa: BLE001
                    # AUD-EX-P1-02: Fail-Closed —— 行情刷新异常绝不静默吞错或下发无保护 Taker 单
                    return MakerPlaceOutcome(
                        status=MakerPlaceStatus.FATAL_ERROR,
                        used_price=None,
                        used_client_id=None,
                        repriced=did_reprice_attempt,
                        fallback_taker=False,
                        attempts_used=attempts,
                        reason=f"taker_fallback_ticker_fetch_failed:{ticker_exc}",
                        error=ticker_exc,
                    )
                target_px = taker_chase_target_price(
                    intent.direction,
                    ticker,
                    precision.price_tick,
                )
                if target_px is None:
                    return MakerPlaceOutcome(
                        status=MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS,
                        used_price=None,
                        used_client_id=None,
                        repriced=did_reprice_attempt,
                        fallback_taker=False,
                        attempts_used=attempts,
                        reason="taker_fallback_no_valid_ticker_price",
                    )
                base_px = intent.entry_price or ord_req.price or target_px
                clamped_px = clamp_chase_price(
                    intent,
                    target_px,
                    base_px,
                    precision.price_tick,
                    max_slippage_pct=self.config.chase_max_slippage_pct,
                    reject_on_slippage_exceeded=True,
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
                # AUD-EX-P1-02: IOC Taker 单若 0 成交撤单或过期，绝不返回 PLACED
                if (
                    fb_res.status in (OrderStatus.CANCELED, OrderStatus.EXPIRED)
                    and fb_res.filled <= ZERO
                ):
                    return MakerPlaceOutcome(
                        status=MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS,
                        order=None,
                        used_price=fb_req.price,
                        used_client_id=fb_req.client_id,
                        repriced=did_reprice_attempt,
                        fallback_taker=True,
                        attempts_used=attempts,
                        reason="taker_ioc_unfilled",
                    )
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
                if self._is_transient_network_error(fb_exc) or isinstance(fb_exc, GridDuplicateOrderError):
                    return await self._recover_after_network_error(
                        fb_req,
                        fb_exc,
                        repriced=did_reprice_attempt,
                        fallback_taker=True,
                        attempts=attempts,
                    )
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
