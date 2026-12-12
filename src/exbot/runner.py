# -*- coding: utf-8 -*-
"""exbot 执行编排引擎（ExecutionRunner）。

职责：
1. 三重实盘安全门控：``intent.dry_run == False`` 且 ``policy.allow_live == True``
   且 ``runner_cfg.confirm_live == True`` 三者同时满足才允许进入真实适配器；
   任一条件不满足时，要么被风控拒绝，要么强制在 ``DryRunBackend`` 中执行；
2. 强制挂载**交易所原生 Stop-Limit 条件止损单**（触发后按限价委托，不依赖收盘 bar 轮询止损；仅紧急平仓使用市价）；
3. 支持 ``bracket`` / ``twap_chase`` / ``dca`` 三种执行模式的分批与限价规划；
4. 持久化状态机与审计事件到 :class:`IntentStore`，支持对账与撤单。
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import inspect
import json
from pathlib import Path
import time
from dataclasses import dataclass, field, replace
from decimal import Decimal, ROUND_CEILING
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Set, Tuple

import hashlib
import re

from exexec.exchanges.base import (
    GridAuthError,
    GridDuplicateOrderError,
    GridExchangeError,
    GridNetworkTimeoutError,
    GridNotSupported,
    GridOrderRejected,
    GridRateLimitError,
    GridTemporaryNetworkError,
)
from exexec.exchanges.common import (
    check_min_amount,
    check_min_notional,
    floor_to_step,
    is_post_only_rejection,
    make_client_id,
    quantize_to_step,
    split_symbol,
)
from exexec.models import (
    ZERO,
    Balance,
    MarginMode,
    MarketPrecision,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Side,
    Ticker,
    to_decimal,
)

from .chaser import (
    clamp_chase_price,
    maker_chase_target_price,
    taker_chase_target_price,
)
from .guards import ExecutionGuard
from .intent import ExecutionMode, IntentStatus, TradeDirection, TradeIntent
from .maker_executor import (
    MakerEntryExecutor,
    MakerPlaceOutcome,
    MakerPlaceStatus,
)
from .planner import (
    DEFAULT_STOP_LIMIT_SLIPPAGE_PCT,
    ExecutionPlan,
    PlannedOrder,
    _build_sl_order,
    _build_tp_orders,
    _scoped_prefix,
    _stop_limit_price,
    build_execution_plan,
    default_precision_for_symbol,
    make_strategy_client_id,
    resolve_order_position_side,
)
from .reconciler import (
    ReconcileSummary,
    compute_expected_positions,
    detect_position_drifts,
)
from .risk import (
    AccountRiskPolicy,
    PortfolioRiskGuard,
    RiskCheckContext,
    RiskGuard,
)
from .state_machine import assert_transition
from .store import IntentRecord, IntentStore, StrategyCircuitSnapshot
from .trailing import compute_breakeven_stop_price, compute_trailing_stop_price
from .virtual_ledger import compute_safe_close_qty
from .ws_state import PrivateAccountWsBridge, PublicMarketWsPool, WsStateBridge

__all__ = [
    "_COOLDOWN_EXEMPT_ROLES",
    "OrderErrorAction",
    "RunnerConfig",
    "compute_safe_close_qty",
    "PlannedOrder",
    "ExecutionPlan",
    "ReconcileSummary",
    "ExecutionBackend",
    "DryRunBackend",
    "AdapterBackend",
    "ExecutionRunner",
    "WsStateBridge",
    "build_execution_plan",
    "default_precision_for_symbol",
    "day_start_utc_ms",
]

ONE = Decimal("1")

logger = logging.getLogger(__name__)


class OrderErrorAction(str, Enum):
    """交易所异常精确分诊动作（Module 1 §3.1.2）。"""

    ACCOUNT_PAUSE = "account_pause"            # GridAuthError -> 立即账号级停机告警
    RATE_LIMIT_BACKOFF = "rate_limit_backoff"  # GridRateLimitError -> 429 指数退避，绝不累加 _consecutive_api_errors
    RECONCILE_CLIENT_ID = "reconcile_cid"      # GridNetworkTimeoutError -> 严禁裸重试，写入 pending_reconcile_cids
    STRATEGY_REJECT = "strategy_reject"        # GridOrderRejected -> 策略级拒单，不累加账号 API 错误
    TEMP_NETWORK_BACKOFF = "temp_net_backoff"  # GridTemporaryNetworkError -> 受控退避，不打停全账号
    UNKNOWN_API_ERROR = "unknown_api_error"    # 其余未知异常 -> 走原有 _consecutive_api_errors


_CLOSE_RECONCILE_ROLES: Set[str] = {"emergency_close", "force_exit", "sl_failsafe"}
_COOLDOWN_EXEMPT_ROLES = frozenset({"SL", "STOP_LOSS", "TRAIL_SL", "SL_FAILSAFE", "EMERGENCY_CLOSE"})


def _extract_leg_position_qty(
    positions: Optional[Sequence[Position]],
    symbol: str,
    expected_side: str,
) -> Decimal:
    """提取指定标的与方向（兼容双向 long/short 与单向 net）的交易所持仓数量（§3.1.4）。"""
    side_norm = str(expected_side or "").strip().lower()
    leg_qty = ZERO
    for pos in positions or []:
        if getattr(pos, "symbol", None) != symbol:
            continue
        contracts = getattr(pos, "contracts", ZERO)
        if contracts is None or abs(contracts) <= ZERO:
            continue
        pos_side = str(getattr(pos, "side", "") or "").strip().lower()
        if pos_side == side_norm:
            leg_qty += abs(contracts)
        elif pos_side == "net":
            if side_norm == "long" and contracts > ZERO:
                leg_qty += contracts
            elif side_norm == "short" and contracts < ZERO:
                leg_qty += abs(contracts)
        elif not pos_side:
            leg_qty += abs(contracts)
    return leg_qty


def _build_risk_check_context(**kwargs: Any) -> RiskCheckContext:
    """Construct RiskCheckContext safely across optional dataclass fields (AUD-SC-P0-01)."""
    fields = getattr(RiskCheckContext, "__dataclass_fields__", None)
    if fields is not None:
        kwargs = {k: v for k, v in kwargs.items() if k in fields}
    return RiskCheckContext(**kwargs)


def _parse_daily_hhmm(value: str) -> Tuple[int, int]:
    """解析 HH:MM 格式的每日定时时间。"""
    text = str(value).strip()
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError(f"每日归集时间格式必须为 HH:MM，当前 {value!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"每日归集时间越界，当前 {value!r}")
    return hour, minute


def _seconds_until_next_daily_time(
    hour: int,
    minute: int,
    tz_offset_hours: int = 8,
    now_utc: Optional[datetime] = None,
) -> float:
    """计算距离下一次指定时区 HH:MM 的等待秒数（默认北京时间 UTC+8）。"""
    tz = timezone(timedelta(hours=tz_offset_hours))
    now_local = (now_utc or datetime.now(timezone.utc)).astimezone(tz)
    target = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now_local:
        target = target + timedelta(days=1)
    return max(0.001, (target - now_local).total_seconds())


def day_start_utc_ms(ts_ms: int) -> int:
    """返回 ``ts_ms`` 所在 UTC 自然日的 00:00:00 毫秒时间戳。

    日内亏损熔断必须按交易日过滤，否则跨日历史盈亏会永久累加进「日内亏损」
    （审计 P0-1）。
    """
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    return int(dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)


@dataclass(frozen=True)
class RunnerConfig:
    """执行器配置（默认强制 dry_run 与 shadow_mode=True）。"""

    confirm_live: bool = False
    #: v3.2 影子执行模式：严格显式布尔值，默认 True（必须显式传入 shadow_mode=False 才允许放行实盘）。
    shadow_mode: bool = True
    #: 影子执行策略："intercept"（默认，仅拦截写审计）| "paper"（完整本地 PaperBackend 模拟撮合）。
    shadow_execution: str = "intercept"
    #: 可选：paper 模拟盘原始配置字典（仅 shadow_execution="paper" 时使用）。
    paper_config: Optional[Mapping[str, Any]] = field(default=None, hash=False)
    #: 影子执行 JSONL 审计日志路径（可选）。
    shadow_audit_path: Optional[str] = None
    #: v3.2 原生 Stop-Limit 失灵兜底阈值（默认 80bp = 0.008）。
    #: 标记价击穿 hard_sl 超过该比例且 Stop-Limit 未成交时，撤单并执行 reduce_only 紧急市价平仓。
    stop_limit_failsafe_pct: Decimal = Decimal("0.008")
    twap_slices: int = 3
    dca_slices: int = 3
    breakeven_fee_buffer: Decimal = Decimal("0.0012")
    chase_enabled: bool = True
    chase_interval_sec: float = 5.0
    chase_max_slippage_pct: Decimal = Decimal("0.006")
    chase_max_reprices: int = 36
    chase_min_step_ticks: int = 1
    chase_fallback_to_taker: bool = False
    #: 轨道 3 挂单持续超出 chase_max_slippage_pct 上限的连续容忍轮次（0 表示关闭越界自动撤单）。
    chase_max_oob_checks: int = 3
    stop_limit_slippage_pct: Decimal = DEFAULT_STOP_LIMIT_SLIPPAGE_PCT
    #: 连续 API 异常达到该阈值时自动暂停并告警（0 表示关闭）。
    api_error_pause_threshold: int = 5
    #: 同一订单连续「查不到」多少次后视为已终态（撤单/过期被交易所清理）。
    #: 0 表示永不视为终态（保持每轮重试）。
    order_not_found_terminal_threshold: int = 3
    #: ``missing_stop_loss_detected`` 自愈策略：
    #: ``"none"`` 只告警（历史行为）；``"replace"`` 自动补挂止损；
    #: ``"close"`` 强制市价平仓。补挂/平仓失败时降级为告警。
    missing_stop_loss_policy: Optional[str] = None
    #: 是否启用 WebSocket 增量状态（阶段三第 10 项）。
    #: 开启后私有订单流 + 公开 ticker 流常驻，REST 轮询退化为低频兜底对账。
    ws_enabled: bool = False
    #: WS 健康时的兜底 REST 对账间隔（秒）。必须 >= poll_interval_sec 才算「降频」。
    ws_poll_interval_sec: float = 30.0
    #: 显式放行单向持仓（hedge_mode=False）同标的多策略并发，默认 False 保持 Fail-Safe。
    allow_oneway_multi_strategy: bool = False
    #: WS ticker 缓存有效期（毫秒）；超期视为陈旧，读价自动回退 REST。
    ws_stale_ms: int = 5_000
    #: 启动后等待首个 ticker 推送的宽限期（毫秒）。宽限期内不做健康判定，
    #: 统一走 REST，避免"刚启动还没数据"被误判为降级并把桥停掉。
    ws_warmup_ms: int = 3_000
    #: AUD-RN-P1-07: 紧急市价平仓前是否先撤保护性止损并核验终态，防止 SL + 市价平仓双成交竞态；
    #: None 时实盘（shadow_mode=False）默认 True，影子/模拟模式默认 False（保留 AUD-RN-P0-05 兼容）。
    cancel_sl_before_emergency_close: Optional[bool] = None
    #: Module 2 (§3.2.1): 单策略连续业务拒单触发持久化熔断阈值（默认 5，0 表示关闭）。
    strategy_reject_circuit_threshold: int = 5
    #: Module 2 (§3.2.1): 常规非保护退出零成交明确拒单后的退出冷却时长（毫秒，默认 60_000）。
    exit_cooldown_ms: int = 60_000
    #: Module 3 (§3.3.1): 虚拟账本缺口漂移时是否回退至全账号暂停语义（默认 False 仅阻断受影响单腿）。
    strict_account_pause_on_drift: bool = False
    #: Module 3 (§3.3.3): get_positions_snapshot 共享内存缓存有效期（毫秒，默认 15_000）。
    position_snapshot_ttl_ms: int = 15_000
    #: P0-04: 是否允许自动化子账号存在交易所外部盈余仓位（默认 False，超容差即停机）。
    allow_external_surplus_positions: bool = False
    #: P0-01 红线 #4: 连续 TBV 降级 4h bar 上限（超过即暂停账号）。
    max_consecutive_tbv_degraded_bars: int = 3
    #: P0-01 红线 #4: 4h 收线到下单 ACK 最大允许滞后秒数（>= 3600s 拒单并暂停）。
    max_signal_bar_lag_sec: int = 3600
    #: P0-01 红线 #4: 4h 收线到下单 ACK 告警阈值秒数（> 900s 告警）。
    signal_bar_lag_warn_sec: int = 900
    #: P1-03: SIGTERM 优雅停机时是否自动撤销未成交的 ENTERING 挂单（默认 True）。
    shutdown_cancel_entering: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "shadow_mode", bool(self.shadow_mode))
        norm_shadow_exec = (
            str(self.shadow_execution or "intercept").strip().lower()
            if self.shadow_execution is not None
            else "intercept"
        )
        if norm_shadow_exec not in ("intercept", "paper"):
            raise ValueError(
                f"shadow_execution 必须是 'intercept' 或 'paper'，当前 {self.shadow_execution!r}"
            )
        object.__setattr__(self, "shadow_execution", norm_shadow_exec)
        if self.stop_limit_failsafe_pct < ZERO:
            raise ValueError("stop_limit_failsafe_pct 必须 >= 0")
        if self.twap_slices < 1:
            raise ValueError("twap_slices 必须 >= 1")
        if self.dca_slices < 1:
            raise ValueError("dca_slices 必须 >= 1")
        if self.chase_interval_sec < 0:
            raise ValueError("chase_interval_sec 必须 >= 0")
        if self.chase_max_slippage_pct < ZERO:
            raise ValueError("chase_max_slippage_pct 必须 >= 0")
        if self.chase_max_reprices < 0:
            raise ValueError("chase_max_reprices 必须 >= 0")
        if self.chase_min_step_ticks < 1:
            raise ValueError("chase_min_step_ticks 必须 >= 1")
        if self.chase_max_oob_checks < 0:
            raise ValueError("chase_max_oob_checks 必须 >= 0")
        if self.stop_limit_slippage_pct < ZERO:
            raise ValueError("stop_limit_slippage_pct 必须 >= 0")
        if self.api_error_pause_threshold < 0:
            raise ValueError("api_error_pause_threshold 必须 >= 0")
        if self.order_not_found_terminal_threshold < 0:
            raise ValueError("order_not_found_terminal_threshold 必须 >= 0")
        if self.missing_stop_loss_policy is None:
            object.__setattr__(
                self,
                "missing_stop_loss_policy",
                "replace" if not self.shadow_mode else "none",
            )
        if self.cancel_sl_before_emergency_close is None:
            object.__setattr__(
                self,
                "cancel_sl_before_emergency_close",
                not self.shadow_mode,
            )
        if self.missing_stop_loss_policy not in ("none", "replace", "close"):
            raise ValueError(
                "missing_stop_loss_policy 必须是 'none' / 'replace' / 'close'，"
                f"当前 {self.missing_stop_loss_policy!r}"
            )
        if self.ws_poll_interval_sec <= 0:
            raise ValueError("ws_poll_interval_sec 必须 > 0")
        if self.strategy_reject_circuit_threshold < 0:
            raise ValueError("strategy_reject_circuit_threshold 必须 >= 0")
        if self.exit_cooldown_ms < 0:
            raise ValueError("exit_cooldown_ms 必须 >= 0")
        if self.position_snapshot_ttl_ms < 0:
            raise ValueError("position_snapshot_ttl_ms 必须 >= 0")
        if self.ws_stale_ms < 1:
            raise ValueError("ws_stale_ms 必须 >= 1")
        if self.ws_warmup_ms < 0:
            raise ValueError("ws_warmup_ms 必须 >= 0")



class ExecutionBackend(Protocol):
    """执行后端协议（DryRunBackend 或 AdapterBackend）。"""

    async def place_order(self, order: PlannedOrder) -> OrderResult: ...

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult: ...

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult: ...


class DryRunBackend:
    """纯内存 Dry-Run 仿真后端：绝不触网，记录全部下单与撤单。"""

    def __init__(self, *, fill_entries_immediately: bool = True) -> None:
        self.fill_entries_immediately = fill_entries_immediately
        self._seq = 0
        self.orders: Dict[str, OrderResult] = {}
        self._order_symbols: Dict[str, str] = {}
        self.placed_log: List[PlannedOrder] = []
        self.simulated_positions: List[Position] = []
        self.simulated_prices: Dict[str, Decimal] = {}

    def set_price(self, symbol: str, price: Decimal) -> None:
        """测试辅助方法：设置标的当前仿真市价。"""
        self.simulated_prices[symbol] = price

    def _next_id(self) -> str:
        self._seq += 1
        return f"dry-{self._seq:06d}"

    async def place_order(self, order: PlannedOrder) -> OrderResult:
        oid = self._next_id()
        self.placed_log.append(order)
        self._order_symbols[oid] = order.symbol
        is_filled = (
            (order.role == "emergency_close" and order.order_type == "market")
            or (order.role == "force_exit" and order.order_type == "limit")
            or (
                self.fill_entries_immediately
                and order.role == "entry"
                and order.order_type in ("limit", "market")
            )
        )
        px = order.price if order.price is not None else order.stop_price
        if px is None and order.order_type == "market":
            px = self.simulated_prices.get(order.symbol)
        res = OrderResult(
            id=oid,
            client_id=order.client_id,
            status=OrderStatus.CLOSED if is_filled else OrderStatus.OPEN,
            side=order.side,
            price=px,
            amount=order.qty,
            filled=order.qty if is_filled else ZERO,
            remaining=ZERO if is_filled else order.qty,
            avg_price=px if is_filled else None,
            stop_price=order.stop_price,
            timestamp=int(time.time() * 1000),
        )
        self.orders[oid] = res
        return res

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        cur = self.orders.get(order_id)
        if cur is None:
            return OrderResult(
                id=order_id,
                client_id=None,
                status=OrderStatus.CANCELED,
                side=Side.BUY,
                price=None,
                amount=ZERO,
                filled=ZERO,
                remaining=ZERO,
                timestamp=int(time.time() * 1000),
            )
        canceled = OrderResult(
            id=cur.id,
            client_id=cur.client_id,
            status=OrderStatus.CANCELED,
            side=cur.side,
            price=cur.price,
            amount=cur.amount,
            filled=cur.filled,
            remaining=ZERO,
            avg_price=cur.avg_price,
            timestamp=int(time.time() * 1000),
        )
        self.orders[order_id] = canceled
        return canceled

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        if order_id not in self.orders:
            raise KeyError(f"DryRunBackend 未找到订单: {order_id}")
        return self.orders[order_id]

    async def fetch_order_by_client_id(
        self, client_id: str, symbol: str
    ) -> Optional[OrderResult]:
        for oid, ord_res in self.orders.items():
            if ord_res.client_id == client_id and (
                not symbol or self._order_symbols.get(oid) == symbol
            ):
                return ord_res
        return None

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        return [
            ord_res
            for oid, ord_res in self.orders.items()
            if self._order_symbols.get(oid) == symbol and ord_res.status == OrderStatus.OPEN
        ]

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        if symbol is None:
            return list(self.simulated_positions)
        return [p for p in self.simulated_positions if p.symbol == symbol]

    async def fetch_ticker(self, symbol: str) -> Ticker:
        if symbol not in self.simulated_prices:
            raise KeyError(f"DryRunBackend 未设置 {symbol} 仿真价格")
        px = self.simulated_prices[symbol]
        return Ticker(
            symbol=symbol,
            last=px,
            bid=px,
            ask=px,
            timestamp=int(time.time() * 1000),
        )

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        return await self.place_order(
            PlannedOrder(
                role="emergency_close",
                symbol=symbol,
                side=side,
                order_type="market",
                qty=qty,
                price=self.simulated_prices.get(symbol),
                reduce_only=True,
                client_id=client_id,
                position_side=position_side,
            )
        )

    def simulate_fill(self, order_id: str, fill_price: Optional[Decimal] = None) -> OrderResult:
        """测试辅助方法：手动触发挂单成交（如 TP1 成交或 Stop-Market 触发）。"""
        cur = self.orders[order_id]
        px = fill_price if fill_price is not None else cur.price
        filled = OrderResult(
            id=cur.id,
            client_id=cur.client_id,
            status=OrderStatus.CLOSED,
            side=cur.side,
            price=px,
            amount=cur.amount,
            filled=cur.amount,
            remaining=ZERO,
            avg_price=px,
            timestamp=int(time.time() * 1000),
        )
        self.orders[order_id] = filled
        return filled


class AdapterBackend:
    """连接真实 :class:`exexec.exchanges.ExchangeAdapter` 的受控后端。"""

    def __init__(self, adapter: Any) -> None:
        self._adapter = adapter

    async def _recover_duplicate_order(
        self, order: PlannedOrder, exc: Exception
    ) -> Optional[OrderResult]:
        cid = str(order.client_id or "").strip()
        if not cid:
            return None
        try:
            existing = await self.fetch_order_by_client_id(cid, order.symbol)
        except Exception as lookup_exc:  # noqa: BLE001
            logger.warning(
                "GridDuplicateOrderError 幂等回查失败 (symbol=%s, client_id=%s): %s (orig=%s)",
                order.symbol,
                cid,
                lookup_exc,
                exc,
            )
            return None
        if existing is not None:
            logger.warning(
                "下单触发 GridDuplicateOrderError，已按 client_id=%s 幂等回查已有订单 id=%s",
                cid,
                getattr(existing, "id", None),
            )
        return existing

    async def place_order(self, order: PlannedOrder) -> OrderResult:
        try:
            return await self._place_order_inner(order)
        except GridDuplicateOrderError as dup_exc:
            existing = await self._recover_duplicate_order(order, dup_exc)
            if existing is not None:
                return existing
            raise

    async def _place_order_inner(self, order: PlannedOrder) -> OrderResult:
        if order.order_type == "stop_limit":
            if order.stop_price is None or order.stop_price <= ZERO:
                raise ValueError(f"stop_limit 订单必须提供有效的 stop_price: {order}")
            if order.price is None or order.price <= ZERO:
                raise ValueError(f"stop_limit 订单必须提供有效的 price: {order}")
            sl_kwargs: Dict[str, Any] = {
                "reduce_only": order.reduce_only,
                "margin": order.margin,
                "client_id": order.client_id,
            }
            if order.position_side:
                try:
                    sig = inspect.signature(self._adapter.create_stop_limit_order)
                    if "position_side" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        sl_kwargs["position_side"] = order.position_side
                except (TypeError, ValueError):
                    sl_kwargs["position_side"] = order.position_side
            return await self._adapter.create_stop_limit_order(
                order.symbol,
                order.side,
                order.qty,
                order.price,
                order.stop_price,
                **sl_kwargs,
            )
        if order.order_type == "stop_market":
            if order.stop_price is None or order.stop_price <= ZERO:
                raise ValueError(f"stop_market 订单必须提供有效的 stop_price: {order}")
            sm_kwargs: Dict[str, Any] = {
                "reduce_only": order.reduce_only,
                "margin": order.margin,
                "client_id": order.client_id,
            }
            if order.position_side:
                try:
                    sig = inspect.signature(self._adapter.create_stop_market_order)
                    if "position_side" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        sm_kwargs["position_side"] = order.position_side
                except (TypeError, ValueError):
                    sm_kwargs["position_side"] = order.position_side
            return await self._adapter.create_stop_market_order(
                order.symbol,
                order.side,
                order.qty,
                order.stop_price,
                **sm_kwargs,
            )
        if order.order_type == "market":
            mkt_kwargs: Dict[str, Any] = {
                "reduce_only": order.reduce_only,
                "client_id": order.client_id,
            }
            if order.position_side:
                try:
                    sig = inspect.signature(self._adapter.create_market_order)
                    if "position_side" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        mkt_kwargs["position_side"] = order.position_side
                except (TypeError, ValueError):
                    mkt_kwargs["position_side"] = order.position_side
            return await self._adapter.create_market_order(
                order.symbol,
                order.side,
                order.qty,
                **mkt_kwargs,
            )
        if order.price is None:
            raise ValueError(f"{order.order_type} 订单必须提供 price: {order}")
        req = OrderRequest(
            symbol=order.symbol,
            side=order.side,
            qty=order.qty,
            price=order.price,
            post_only=order.post_only,
            client_id=order.client_id,
            margin=order.margin,
            reduce_only=order.reduce_only,
            fallback="none" if (order.post_only or order.time_in_force == "IOC") else None,
            time_in_force=order.time_in_force,
            position_side=order.position_side,
        )
        return await self._adapter.create_order(req)

    async def load_markets(self) -> None:
        await self._adapter.load_markets()

    async def prepare_margin(self, symbol: str, mode: MarginMode, leverage: int) -> None:
        await self._adapter.prepare_margin(symbol, mode, leverage)

    async def market_precision(self, symbol: str) -> MarketPrecision:
        return await self._adapter.market_precision(symbol)

    async def fetch_balance(self, currency: Optional[str] = None) -> Dict[str, Balance]:
        return await self._adapter.fetch_balance(currency)

    async def close(self) -> None:
        await self._adapter.close()

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        mkt_kwargs: Dict[str, Any] = {
            "reduce_only": True,
            "client_id": client_id,
        }
        if position_side:
            try:
                sig = inspect.signature(self._adapter.create_market_order)
                if "position_side" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    mkt_kwargs["position_side"] = position_side
            except (TypeError, ValueError):
                mkt_kwargs["position_side"] = position_side
        return await self._adapter.create_market_order(
            symbol,
            side,
            qty,
            **mkt_kwargs,
        )

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        return await self._adapter.cancel_order(order_id, symbol)

    async def fetch_order(self, order_id: str, symbol: str) -> OrderResult:
        return await self._adapter.fetch_order(order_id, symbol)

    async def fetch_order_by_client_id(
        self, client_id: str, symbol: str
    ) -> Optional[OrderResult]:
        fn = getattr(self._adapter, "fetch_order_by_client_id", None)
        if callable(fn):
            return await fn(client_id, symbol)
        return None

    async def fetch_my_trades(
        self,
        symbol: str,
        *,
        since_ms: Optional[int] = None,
        limit: int = 50,
    ) -> List[Any]:
        fn = getattr(self._adapter, "fetch_my_trades", None)
        if callable(fn):
            return list(await fn(symbol, since=since_ms, limit=limit))
        return []

    async def fetch_open_orders(self, symbol: str) -> List[OrderResult]:
        return await self._adapter.fetch_open_orders(symbol)

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        return await self._adapter.fetch_positions(symbol)

    async def fetch_ticker(self, symbol: str) -> Ticker:
        return await self._adapter.fetch_ticker(symbol)

    async def fetch_margin_info(self, symbol: str) -> Any:
        return await self._adapter.fetch_margin_info(symbol)

    async def fetch_funding_rate_history(
        self,
        symbol: str,
        *,
        since: Optional[int] = None,
        limit: int = 30,
    ) -> List[Any]:
        fn = getattr(self._adapter, "fetch_funding_rate_history", None)
        if callable(fn):
            try:
                sig = inspect.signature(fn)
                kwargs: Dict[str, Any] = {"limit": limit}
                if since is not None and (
                    "since" in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                ):
                    kwargs["since"] = since
                return list(await fn(symbol, **kwargs))
            except (TypeError, ValueError):
                return list(await fn(symbol, limit=limit))
        fr_fn = getattr(self._adapter, "fetch_funding_rate", None)
        if callable(fr_fn):
            latest = await fr_fn(symbol)
            return [latest] if latest is not None else []
        return []

    @staticmethod
    def _filter_supported_kwargs(fn: Any, candidates: Mapping[str, Any]) -> Dict[str, Any]:
        if not candidates:
            return {}
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return {}
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(candidates)
        return {k: v for k, v in candidates.items() if k in params}

    async def fetch_ohlcv(
        self,
        symbol: str,
        *,
        timeframe: str = "4h",
        limit: int = 60,
        forbid_spot_fallback: Optional[bool] = None,
    ) -> List[List[Any]]:
        fetch_fn = getattr(self._adapter, "fetch_ohlcv", None)
        if callable(fetch_fn):
            extra: Dict[str, Any] = {}
            if forbid_spot_fallback is not None:
                extra = self._filter_supported_kwargs(
                    fetch_fn,
                    {"forbid_spot_fallback": bool(forbid_spot_fallback)},
                )
            return list(await fetch_fn(symbol, timeframe=timeframe, limit=limit, **extra))
        ex = getattr(self._adapter, "_ex", None)
        ex_fetch = getattr(ex, "fetch_ohlcv", None) if ex is not None else None
        if callable(ex_fetch):
            return list(await ex_fetch(symbol, timeframe=timeframe, limit=limit))
        raise GridNotSupported(getattr(self._adapter, "id", "adapter"), "fetch_ohlcv")

    async def fetch_ohlcv_extended(
        self,
        symbol: str,
        *,
        timeframe: str = "4h",
        limit: int = 200,
        forbid_spot_fallback: Optional[bool] = None,
        require_tbv: bool = False,
    ) -> List[List[Any]]:
        ext_fn = getattr(self._adapter, "fetch_ohlcv_extended", None)
        if callable(ext_fn):
            opt_kwargs: Dict[str, Any] = {}
            if forbid_spot_fallback is not None:
                opt_kwargs["forbid_spot_fallback"] = bool(forbid_spot_fallback)
            if require_tbv:
                opt_kwargs["require_tbv"] = True
            filtered = self._filter_supported_kwargs(ext_fn, opt_kwargs)
            try:
                return list(await ext_fn(symbol, timeframe=timeframe, limit=limit, **filtered))
            except TypeError:
                return list(await ext_fn(symbol, timeframe, limit))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "AdapterBackend.fetch_ohlcv_extended(%s, %s) 失败 (forbid_spot=%s, require_tbv=%s): %s",
                    symbol,
                    timeframe,
                    forbid_spot_fallback,
                    require_tbv,
                    exc,
                )
                if forbid_spot_fallback or require_tbv:
                    raise
        elif require_tbv:
            logger.warning(
                "AdapterBackend 底层适配器不支持 fetch_ohlcv_extended(%s, %s) 且 require_tbv=True",
                symbol,
                timeframe,
            )
        return await self.fetch_ohlcv(
            symbol,
            timeframe=timeframe,
            limit=limit,
            forbid_spot_fallback=forbid_spot_fallback,
        )

    # -- WebSocket 增量状态 ------------------------------------------------ #

    def supports_ws(self) -> bool:
        fn = getattr(self._adapter, "supports_ws", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:  # noqa: BLE001
                return False
        return bool(getattr(self._adapter, "supports_ws_flag", False))

    async def watch_ticker(self, symbol: str) -> Ticker:
        return await self._adapter.watch_ticker(symbol)

    async def watch_orders(self, symbol: str) -> List[OrderResult]:
        return await self._adapter.watch_orders(symbol)



def _ensure_sl_order_accepted(sl_res: OrderResult) -> OrderResult:
    """Guard against backends (e.g. PaperBackend) returning REJECTED/CANCELED/EXPIRED without raising."""
    if sl_res.status in (OrderStatus.REJECTED, OrderStatus.CANCELED, OrderStatus.EXPIRED):
        raw_reason = (sl_res.raw or {}).get("reason") if isinstance(sl_res.raw, Mapping) else None
        raise RuntimeError(
            f"stop_loss_order_rejected: status={sl_res.status} reason={raw_reason}"
        )
    return sl_res


def _is_reduce_only_no_position_error(
    exc: Optional[BaseException] = None,
    order_res: Optional[OrderResult] = None,
) -> bool:
    """Return True when a reduce_only order failed specifically because no position exists."""
    if order_res is not None and isinstance(order_res.raw, Mapping):
        reason = str(order_res.raw.get("reason") or "")
        code = str(order_res.raw.get("code") or "")
        if "reduce_only_no_position" in reason or "-2022" in reason or "-2022" in code:
            return True
    if exc is not None:
        msg = str(exc)
        if (
            "reduce_only_no_position" in msg
            or "-2022" in msg
            or "ReduceOnly Order is rejected" in msg
        ):
            return True
    return False


class ExecutionRunner:
    """半自动交易执行器：护栏预检 -> 计划生成 -> 下单与原生止损挂载 -> 对账。"""

    @staticmethod
    def _set_status(rec: IntentRecord, new_status: IntentStatus) -> None:
        """经由显式状态机 assert_transition 校验后更新意图状态（同态更新幂等放行）。"""
        assert_transition(
            rec.status,
            new_status,
            allow_self=True,
            intent_id=rec.intent_id,
        )
        rec.status = new_status

    def _vl_strategy_key(self, rec: IntentRecord) -> Optional[str]:
        raw_sid = str(getattr(rec.intent, "strategy_id", None) or "").strip()
        if not raw_sid:
            return None
        from .regime_bridge import canonical_strategy_id

        return canonical_strategy_id(raw_sid)

    async def _sync_virtual_ledger_open(
        self,
        rec: IntentRecord,
        *,
        open_qty: Decimal,
        entry_price: Optional[Decimal],
        ts_ms: int,
        precision: Optional[MarketPrecision] = None,
    ) -> None:
        if self.virtual_ledger is None or open_qty <= ZERO:
            return
        sid = self._vl_strategy_key(rec)
        if not sid:
            return
        target_signed = open_qty if rec.intent.direction == TradeDirection.LONG else -open_qty
        pos = self.virtual_ledger.get_position(sid, symbol=rec.intent.symbol)
        px = entry_price if (entry_price is not None and entry_price > ZERO) else (rec.intent.entry_price or ZERO)
        if pos.is_open and pos.intent_id != rec.intent_id:
            # D2: Fail-closed — never silently discard a conflicting fill against an existing open intent.
            conflict_reason = f"ledger_intent_conflict:{sid}:{pos.intent_id}!={rec.intent_id}"
            payload = {
                "strategy_id": sid,
                "symbol": rec.intent.symbol,
                "existing_intent_id": pos.intent_id,
                "existing_qty": str(pos.qty),
                "existing_entry_price": str(pos.entry_price),
                "incoming_intent_id": rec.intent_id,
                "incoming_qty": str(target_signed),
                "incoming_price": str(px),
                "reason": conflict_reason,
            }
            logger.error(
                "Virtual ledger intent conflict for %s/%s: existing=%s (qty=%s) vs incoming=%s (qty=%s); pausing runner",
                sid,
                rec.intent.symbol,
                pos.intent_id,
                pos.qty,
                rec.intent_id,
                target_signed,
            )
            self.store.record_event(
                rec.intent_id,
                "ledger_intent_conflict",
                payload,
                ts_ms=ts_ms,
            )
            self.pause(reason=conflict_reason)
            await self._notify(
                "ledger_intent_conflict",
                f"虚拟账本意图冲突，已自动暂停执行 ({sid} · {rec.intent.symbol})",
                payload,
                now_ms=ts_ms,
            )
            return
        delta = target_signed - pos.qty
        tp1_px = rec.intent.take_profits[0].price if len(rec.intent.take_profits) >= 1 else None
        tp2_px = rec.intent.take_profits[1].price if len(rec.intent.take_profits) >= 2 else None
        eff_prec = precision or self._cached_precision_by_symbol.get(rec.intent.symbol)
        cs = (
            eff_prec.contract_size
            if (eff_prec is not None and eff_prec.contract_size > ZERO)
            else Decimal("1")
        )
        if delta != ZERO:
            self.virtual_ledger.record_fill(
                sid,
                signed_qty=delta,
                price=px,
                symbol=rec.intent.symbol,
                leverage=rec.intent.leverage,
                hard_sl=rec.intent.stop_loss,
                tp1_price=tp1_px,
                tp2_price=tp2_px,
                intent_id=rec.intent_id,
                entry_order_ids=rec.get_entry_order_ids(),
                stop_order_id=rec.stop_order_id,
                tp_order_ids=list(rec.tp_order_ids),
                contract_size=cs,
                ts_ms=ts_ms,
                persist=True,
            )
        else:
            changed = False
            if rec.stop_order_id and pos.stop_order_id != rec.stop_order_id:
                pos.stop_order_id = rec.stop_order_id
                changed = True
            if list(pos.tp_order_ids) != list(rec.tp_order_ids):
                pos.tp_order_ids = list(rec.tp_order_ids)
                changed = True
            if changed:
                pos.updated_ts_ms = int(ts_ms)
                self.virtual_ledger.save()

    def _sync_virtual_ledger_close(self, rec: IntentRecord, *, ts_ms: int) -> None:
        if self.virtual_ledger is None:
            return
        sid = self._vl_strategy_key(rec)
        if not sid:
            return
        pos = self.virtual_ledger.get_position(sid, symbol=rec.intent.symbol)
        if pos.intent_id in (None, rec.intent_id) and pos.is_open:
            self.virtual_ledger.close_position(sid, symbol=rec.intent.symbol, ts_ms=ts_ms, persist=True)
            self.invalidate_position_snapshot_cache()
        elif pos.is_open:
            logger.warning(
                "Virtual ledger close skipped due to intent mismatch for %s/%s: ledger=%s vs closing=%s",
                sid,
                rec.intent.symbol,
                pos.intent_id,
                rec.intent_id,
            )
            self.store.record_event(
                rec.intent_id,
                "ledger_close_intent_mismatch",
                {
                    "strategy_id": sid,
                    "symbol": rec.intent.symbol,
                    "ledger_intent_id": pos.intent_id,
                    "ledger_qty": str(pos.qty),
                    "closing_intent_id": rec.intent_id,
                },
                ts_ms=ts_ms,
            )

    def _sync_virtual_ledger_stop(
        self,
        rec: IntentRecord,
        *,
        stop_price: Optional[Decimal] = None,
        stop_order_id: Optional[str] = None,
        ts_ms: int,
    ) -> None:
        """同步追踪/保本止损单 ID 与止损价到虚拟账本（AUD-RN-P1-04）。"""
        if self.virtual_ledger is None:
            return
        sid = self._vl_strategy_key(rec)
        if not sid:
            return
        pos = self.virtual_ledger.get_position(sid, symbol=rec.intent.symbol)
        if not pos.is_open or pos.intent_id not in (None, rec.intent_id):
            return
        changed = False
        if stop_order_id and pos.stop_order_id != stop_order_id:
            pos.stop_order_id = stop_order_id
            changed = True
        if stop_price is not None and stop_price > ZERO and getattr(pos, "hard_sl", None) != stop_price:
            pos.hard_sl = stop_price
            changed = True
        if changed:
            pos.updated_ts_ms = int(ts_ms)
            self.virtual_ledger.save()

    def _list_account_non_terminal_intents(
        self,
        *,
        dry_run: Optional[bool] = None,
    ) -> List[IntentRecord]:
        """按当前 runner 的 account_id 隔离列出非终态意图（AUD-RN-P0-07）。"""
        if self.account_id != "default":
            return self.store.list_non_terminal_intents(
                dry_run=dry_run,
                account_id=self.account_id,
            )
        return self.store.list_non_terminal_intents(dry_run=dry_run)

    async def _dispatch_audit_eval_result(self, result: Optional[Any]) -> None:
        if result is None or self.notifier is None:
            return
        emitted = getattr(result, "emitted_events", None) or ()
        for ev in emitted:
            try:
                ev_type = f"self_audit_{ev.level.value.lower()}"
                await self._notify(ev_type, ev.format_telegram(), ev.to_dict())
            except Exception as exc:  # noqa: BLE001
                logger.warning("self_audit telegram notify isolated: %s", exc)

    async def _notify_audit_trade_closed(
        self,
        rec: IntentRecord,
        *,
        realized_pnl: Decimal,
        ts_ms: int,
    ) -> None:
        """Blocker-3: Idempotent closed-trade feed to SelfAuditMonitor across all 8 close paths."""
        if self.audit_monitor is None:
            return
        if rec.intent_id in self._audited_closed_intents:
            return
        self._audited_closed_intents.add(rec.intent_id)
        if len(self._audited_closed_intents) > 2000:
            self._audited_closed_intents.clear()
            self._audited_closed_intents.add(rec.intent_id)
        try:
            from .audit_monitor import normalize_audit_strategy_id, safe_audit_invoke

            raw_sid = getattr(rec.intent, "strategy_id", None) or getattr(rec, "strategy_id", None) or "PORTFOLIO"
            sid = normalize_audit_strategy_id(str(raw_sid))
            eq_val: Optional[float] = None
            if self.virtual_ledger is not None:
                try:
                    vl_eq = float(self.virtual_ledger.total_equity)
                    if vl_eq > 0.0:
                        eq_val = vl_eq
                except Exception:  # noqa: BLE001
                    eq_val = None
            res = await safe_audit_invoke(
                self.audit_monitor,
                "record_closed_trade",
                ts_ms=int(ts_ms),
                strategy_id=sid,
                realized_pnl=float(realized_pnl),
                account_equity=eq_val,
                intent_id=rec.intent_id,
                symbol=getattr(rec.intent, "symbol", None),
            )
            await self._dispatch_audit_eval_result(res)
        except Exception as exc:  # noqa: BLE001
            logger.warning("audit trade_closed hook isolated: %s", exc)

    async def _notify_audit_entry_outcome(
        self,
        rec: IntentRecord,
        *,
        ts_ms: int,
        chase_filled: bool,
    ) -> None:
        """Blocker-2: Idempotent entry fill / unfilled chase outcome feed to SelfAuditMonitor."""
        if self.audit_monitor is None:
            return
        if rec.intent_id in self._audited_entry_intents:
            return
        self._audited_entry_intents.add(rec.intent_id)
        if len(self._audited_entry_intents) > 2000:
            self._audited_entry_intents.clear()
            self._audited_entry_intents.add(rec.intent_id)
        try:
            from .audit_monitor import normalize_audit_strategy_id, safe_audit_invoke

            raw_sid = getattr(rec.intent, "strategy_id", None) or getattr(rec, "strategy_id", None) or "PORTFOLIO"
            sid = normalize_audit_strategy_id(str(raw_sid))
            side_str = "buy" if rec.intent.direction == TradeDirection.LONG else "sell"
            if chase_filled:
                ref_px = float(rec.intent.entry_price) if rec.intent.entry_price is not None else 0.0
                fill_px = float(Decimal(rec.avg_entry_price)) if rec.avg_entry_price else 0.0
            else:
                ref_px = 0.0
                fill_px = 0.0
            res = await safe_audit_invoke(
                self.audit_monitor,
                "record_execution_fill",
                ts_ms=int(ts_ms),
                strategy_id=sid,
                ref_price=ref_px,
                fill_price=fill_px,
                side=side_str,
                chase_filled=bool(chase_filled),
                intent_id=rec.intent_id,
                symbol=getattr(rec.intent, "symbol", None),
            )
            await self._dispatch_audit_eval_result(res)
        except Exception as exc:  # noqa: BLE001
            logger.warning("audit entry_outcome hook isolated: %s", exc)

    def __init__(
        self,
        *,
        policy: AccountRiskPolicy,
        store: Optional[IntentStore] = None,
        backend: Optional[ExecutionBackend] = None,
        execution_guard: Optional[ExecutionGuard] = None,
        config: Optional[RunnerConfig] = None,
        notifier: Optional[Any] = None,
        paused: bool = False,
        account_id: str = "default",
        client_id_prefix: Optional[str] = None,
        portfolio_risk_guard: Optional[PortfolioRiskGuard] = None,
        hedge_mode: bool = False,
        public_ws_pool: Optional[PublicMarketWsPool] = None,
        private_ws_bridge: Optional[PrivateAccountWsBridge] = None,
        allow_virtual_subledger_concurrency: bool = False,
        regime_bridge: Optional[Any] = None,
        virtual_ledger: Optional[Any] = None,
        leverage_controller: Optional[Any] = None,
        audit_monitor: Optional[Any] = None,
        regime_bridges: Optional[Mapping[str, Any]] = None,
        leverage_controllers: Optional[Mapping[str, Any]] = None,
        asset_profiles: Optional[Mapping[str, Any]] = None,
        asset_profile_registry: Optional[Any] = None,
        portfolio_allocator: Optional[Any] = None,
        telemetry_store: Optional[Any] = None,
        health_server: Optional[Any] = None,
    ) -> None:
        self.policy = policy
        self.store = store or IntentStore(":memory:")
        self.execution_guard = execution_guard or ExecutionGuard()
        self.risk_guard = RiskGuard(policy, execution_guard=self.execution_guard)
        self.config = config or RunnerConfig()
        self.backend: ExecutionBackend = backend or DryRunBackend()
        _is_paper_backend = bool(getattr(self.backend, "is_paper_backend", False))
        if self.config.shadow_mode and self.config.shadow_execution == "paper" and not _is_paper_backend:
            raise RuntimeError("shadow_execution='paper' 必须配合 PaperBackend 使用，禁止挂载实盘后端")
        if not self.config.shadow_mode and _is_paper_backend:
            raise RuntimeError("shadow_mode=False（实盘模式）禁止使用 PaperBackend")
        self.notifier = notifier
        self._paused: bool = bool(paused)
        self._pause_reason: Optional[str] = "init" if paused else None
        self.account_id: str = str(account_id or "default").strip() or "default"
        self.client_id_prefix: Optional[str] = (
            str(client_id_prefix).strip() if client_id_prefix else None
        )
        self.portfolio_risk_guard: Optional[PortfolioRiskGuard] = portfolio_risk_guard
        self.hedge_mode: bool = bool(hedge_mode)
        self.allow_virtual_subledger_concurrency: bool = bool(allow_virtual_subledger_concurrency)
        self.regime_bridges: Dict[str, Any] = dict(regime_bridges or {})
        self.leverage_controllers: Dict[str, Any] = dict(leverage_controllers or {})
        self.asset_profiles: Dict[str, Any] = dict(asset_profiles or {})
        self.asset_profile_registry: Optional[Any] = asset_profile_registry
        self.portfolio_allocator: Optional[Any] = portfolio_allocator
        self.regime_bridge: Optional[Any] = (
            regime_bridge
            if regime_bridge is not None
            else (next(iter(self.regime_bridges.values())) if self.regime_bridges else None)
        )
        self.virtual_ledger: Optional[Any] = virtual_ledger
        self.leverage_controller: Optional[Any] = (
            leverage_controller
            if leverage_controller is not None
            else (next(iter(self.leverage_controllers.values())) if self.leverage_controllers else None)
        )
        self.audit_monitor: Optional[Any] = audit_monitor
        self.telemetry_store: Optional[Any] = telemetry_store
        self.health_server: Optional[Any] = health_server
        self._api_errors_total: int = 0
        self._rate_limit_429_total: int = 0
        self._rate_limit_429_streak: int = 0
        self._last_rate_limit_backoff_s: float = 0.0
        self._transient_network_errors_total: int = 0
        self._strategy_order_rejects_total: int = 0
        self._last_mark_prices: Dict[str, Decimal] = {}
        self._audited_closed_intents: Set[str] = set()
        self._audited_entry_intents: Set[str] = set()
        self._atr_fn_accepts_strategy_id_cache: Dict[int, bool] = {}
        self._public_ws_pool: Optional[PublicMarketWsPool] = public_ws_pool
        self._private_ws_bridge: Optional[PrivateAccountWsBridge] = private_ws_bridge
        self._inflight_intents: Set[str] = set()
        self._chase_counts: Dict[str, int] = {}
        self._last_chase_ts_ms: Dict[str, int] = {}
        self._oob_counts: Dict[str, int] = {}
        self._close_cid_seq: Dict[str, int] = {}
        self._maker_executor: MakerEntryExecutor = MakerEntryExecutor(
            self.backend,
            self.config,
            client_id_prefix=self.client_id_prefix,
        )
        self._strategy_scanner: Optional[Any] = None
        self._data_collector: Optional[Any] = None
        self._collect_lock: Optional[asyncio.Lock] = None
        self._manual_collect_tasks: Set[asyncio.Task[Any]] = set()
        #: 全局操作锁（P1-1）：reconcile_all / 追踪止损调单 / Telegram /panic / /reconcile 互斥串行。
        self._op_lock: Optional[asyncio.Lock] = None
        self._op_lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._op_lock_owner: Optional[asyncio.Task[Any]] = None
        self._op_lock_depth: int = 0
        #: 连续 API 异常计数（P1-2）。
        self._consecutive_api_errors: int = 0
        self._api_error_paused: bool = False
        # AUD-RN-P0-01 / P0-08: 启动时从持久化状态恢复暂停/熔断标志，防止进程重启静默解除暂停
        _get_pause_fn = getattr(self.store, "get_runner_pause_state", None)
        if callable(_get_pause_fn):
            try:
                _persisted_pause = _get_pause_fn(self.account_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("读取 runner_state 失败 (%s): %s", self.account_id, exc)
                _persisted_pause = None
            if isinstance(_persisted_pause, Mapping) and _persisted_pause.get("paused"):
                self._paused = True
                self._pause_reason = _persisted_pause.get("pause_reason")
                self._api_error_paused = bool(_persisted_pause.get("api_error_paused", False))
        _get_flag_fn = getattr(self.store, "get_runtime_flag", None)
        if callable(_get_flag_fn):
            for _flag_scope in (self.account_id, "global"):
                try:
                    _rflag = _get_flag_fn(_flag_scope)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("读取 runtime_flags 失败 (scope=%s): %s", _flag_scope, exc)
                    _rflag = None
                if isinstance(_rflag, Mapping) and _rflag.get("paused"):
                    self._paused = True
                    _flag_reason = str(_rflag.get("pause_reason") or "").strip()
                    if _flag_reason:
                        self._pause_reason = _flag_reason
                    break
        #: 同一订单连续「查不到」计数：``intent_id:role:order_id`` -> 次数。
        self._not_found_counts: Dict[str, int] = {}
        #: 宏观事件表枯竭告警的最近一次时间（6 小时冷却）。
        self._macro_exhausted_notified_ms: Optional[int] = None
        #: WebSocket 增量状态桥（阶段三第 10 项），由 ``run_loop`` 启停。
        self._ws_bridge: Optional[WsStateBridge] = None
        #: 本轮是否允许读 WS 缓存（每轮 ``run_loop`` 统一判定，保证价源一致）。
        self._ws_price_gate: bool = False
        #: 缓存最近一次 run_loop / reconcile_all 的精度表与标的列表，供 Telegram /reconcile 复用（P1-05）。
        self._cached_precision_by_symbol: Dict[str, MarketPrecision] = {}
        self._cached_symbols: List[str] = []
        #: 对账持仓漂移去重状态（跨重启从 audit_events 恢复），避免每 15s 重复刷写 orphan_position_detected。
        self._last_orphan_drift_fingerprints: Dict[Tuple[str, str], Tuple[str, str, str]] = {}
        self._last_surplus_warning_fingerprints: Dict[Tuple[str, str], Tuple[str, str]] = {}
        self._flat_sl_mismatch_intent_ids: set[str] = set()
        self._orphan_drift_hydrated: bool = False
        #: Module 2 (§3.2.2): 持久化策略熔断作用域集合（与 normalize_audit_scope 对齐）。
        self._paused_strategy_scopes: Set[str] = set()
        #: Module 3 (§3.3.1): 缺口漂移阻断的单腿集合 (symbol, side)。
        self._shortfall_blocked_legs: Set[Tuple[str, str]] = set()
        #: Module 3 (§3.3.3): 15s TTL 纯内存仓位快照缓存（严禁绑定 event loop 对象）。
        self._position_snapshot_cache: Optional[Tuple[int, List[Position]]] = None
        self._hydrate_strategy_circuit_scopes()

    # -- WebSocket 增量状态 ------------------------------------------------ #

    @property
    def ws_bridge(self) -> Optional[WsStateBridge]:
        return self._ws_bridge

    def ws_status(self, now_ms: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """返回 WS 桥运行状态；未启用或未启动时为 ``None``。"""
        if self._ws_bridge is None:
            return None
        return self._ws_bridge.status(now_ms)

    def ws_healthy(self, now_ms: Optional[int] = None) -> bool:
        bridge = self._ws_bridge
        return bool(bridge is not None and bridge.healthy(now_ms))

    def _resolve_public_ws_target(self, symbol: str) -> Tuple[Optional[str], bool]:
        """Resolve ``(exchange, sandbox)`` used in ``self._public_ws_pool`` for ``symbol``."""
        pool = self._public_ws_pool
        if pool is None:
            return (None, False)
        ws_sandbox_attr = getattr(self, "_public_ws_sandbox", None)
        if ws_sandbox_attr is not None:
            sandbox = bool(ws_sandbox_attr)
        else:
            sandbox = bool(
                getattr(self.backend, "sandbox", False)
                or getattr(getattr(self.backend, "_adapter", None), "sandbox", False)
                or (str(getattr(self.backend, "environment", "") or "").lower() == "sandbox")
            )
        ex = self._resolve_exchange_name()
        if ex and ex not in ("unknown", "dry_run"):
            return (ex, sandbox)
        # Fallback: if pool has a unique subscription for this symbol, use its (exchange, sandbox)
        subs = getattr(pool, "_subscriptions", None)
        if subs:
            matches: List[Tuple[str, bool]] = []
            for entry in subs:
                if isinstance(entry, tuple) and len(entry) == 3 and entry[2] == symbol:
                    matches.append((str(entry[0]), bool(entry[1])))
                elif isinstance(entry, tuple) and len(entry) == 2 and entry[1] == symbol:
                    matches.append((str(entry[0]), False))
            if len(matches) == 1:
                return matches[0]
        return (ex if ex else None, sandbox)

    @staticmethod
    def _pool_call_with_sandbox(fn: Callable[..., Any], *args: Any, sandbox: bool = False) -> Any:
        try:
            sig = inspect.signature(fn)
            if "sandbox" in sig.parameters:
                return fn(*args, sandbox=sandbox)
        except (TypeError, ValueError):
            pass
        return fn(*args)

    def _public_ws_ticker(
        self, symbol: str, now_ms: Optional[int] = None
    ) -> Optional[Ticker]:
        """AUD-SR-P1-01: Return fresh cached Ticker from ``self._public_ws_pool`` if healthy."""
        pool = self._public_ws_pool
        if pool is None:
            return None
        try:
            ex, sandbox = self._resolve_public_ws_target(symbol)
            if not ex:
                return None
            if not self._pool_call_with_sandbox(pool.symbol_healthy, ex, symbol, now_ms, sandbox=sandbox):
                return None
            return self._pool_call_with_sandbox(pool.latest_ticker, ex, symbol, sandbox=sandbox)
        except Exception:  # noqa: BLE001 - WS 缓存读取异常直接回退 REST
            return None

    async def _fetch_ticker_prefer_ws(
        self, symbol: str, *, now_ms: Optional[int] = None
    ) -> Optional[Ticker]:
        """AUD-SR-P1-01: Prefer healthy fresh ``self._public_ws_pool`` ticker before REST."""
        ws_tk = self._public_ws_ticker(symbol, now_ms=now_ms)
        if ws_tk is not None:
            return ws_tk
        fetch_ticker_fn = getattr(self.backend, "fetch_ticker", None)
        if callable(fetch_ticker_fn):
            return await fetch_ticker_fn(symbol)
        return None

    def _private_ws_cached_order(
        self, order_id: str, now_ms: Optional[int] = None
    ) -> Optional[OrderResult]:
        """AUD-SR-P1-01: Return fresh cached OrderResult from ``self._private_ws_bridge`` if healthy."""
        bridge = self._private_ws_bridge
        if bridge is None:
            return None
        try:
            if not bridge.healthy(now_ms):
                return None
            return bridge.cached_order(order_id, now_ms)
        except Exception:  # noqa: BLE001
            return None

    def _private_ws_position_hint(
        self, symbol: Optional[str] = None, now_ms: Optional[int] = None
    ) -> Optional[List[Position]]:
        """AUD-SR-P1-01: Optional fresh position hint from ``self._private_ws_bridge`` (falls back to REST)."""
        bridge = self._private_ws_bridge
        if bridge is None:
            return None
        try:
            if not bridge.healthy(now_ms):
                return None
            cached_pos_fn = getattr(bridge, "cached_positions", None)
            if callable(cached_pos_fn):
                res = cached_pos_fn(symbol=symbol, now_ms=now_ms)
                if res is not None:
                    return list(res)
        except Exception:  # noqa: BLE001
            return None
        return None

    def _ws_price(self, symbol: str, now_ms: Optional[int] = None) -> Optional[Decimal]:
        """从 WS 缓存读最新价；未启用/本轮未启用/过期时返回 ``None``（回退 REST）。

        优先检查共享 ``self._public_ws_pool``（健康且未过期），否则回退受
        :attr:`_ws_price_gate` 控制的单账号 :attr:`_ws_bridge`。
        """
        pool = self._public_ws_pool
        if pool is not None:
            try:
                ex, sandbox = self._resolve_public_ws_target(symbol)
                if ex and self._pool_call_with_sandbox(pool.symbol_healthy, ex, symbol, now_ms, sandbox=sandbox):
                    px = self._pool_call_with_sandbox(pool.latest_price, ex, symbol, now_ms, sandbox=sandbox)
                    if px is not None and px > ZERO:
                        return px
            except Exception:  # noqa: BLE001
                pass
        if not self._ws_price_gate:
            return None
        bridge = self._ws_bridge
        if bridge is None:
            return None
        try:
            return bridge.latest_price(symbol, now_ms)
        except Exception:  # noqa: BLE001 - 缓存读失败等价于未命中
            return None

    def _ws_cached_order(
        self, order_id: str, now_ms: Optional[int] = None
    ) -> Optional[OrderResult]:
        """从 WS 私有订单流缓存读订单快照；未命中/过期返回 ``None``（回退 REST）。

        优先读取按账号隔离的 ``self._private_ws_bridge``，未命中时回退单账号 ``self._ws_bridge``。
        """
        priv_ord = self._private_ws_cached_order(order_id, now_ms=now_ms)
        if priv_ord is not None:
            return priv_ord
        if not self._ws_price_gate:
            return None
        bridge = self._ws_bridge
        if bridge is None:
            return None
        try:
            return bridge.cached_order(order_id)
        except Exception:  # noqa: BLE001
            return None

    def _collect_ws_symbols(
        self,
        symbols: Optional[Sequence[str]],
        strategy_scanner: Optional[Any],
    ) -> List[str]:
        """汇总需要订阅 WS 的标的：显式 symbols + 持仓意图 + 策略扫盘标的。

        持仓意图读取失败时记事件告警：静默漏订阅持仓标的会让它的止损/退出
        判定只能靠被降频的 REST 兜底。
        """
        out: Set[str] = set(str(s) for s in (symbols or []) if s)
        try:
            for rec in self._list_account_non_terminal_intents():
                sym = getattr(getattr(rec, "intent", None), "symbol", None)
                if sym:
                    out.add(str(sym))
        except Exception as exc:  # noqa: BLE001 - 订阅集合不完整必须可见
            logger.warning("WS 订阅集合不完整: %s", exc)
            try:
                self.store.record_event(
                    "__runner__",
                    "ws_bridge_symbols_incomplete",
                    {"error": str(exc)},
                )
            except Exception:  # noqa: BLE001
                pass
        scanner_symbol = getattr(getattr(strategy_scanner, "config", None), "symbol", None)
        if scanner_symbol:
            out.add(str(scanner_symbol))
        return sorted(out)

    async def _start_ws_bridge(
        self,
        symbols: Optional[Sequence[str]],
        strategy_scanner: Optional[Any],
    ) -> bool:
        """按配置启动 WS 桥；不支持或未启用时返回 ``False``（全程走 REST）。"""
        if not self.config.ws_enabled:
            return False
        if isinstance(self.backend, DryRunBackend):
            # 模拟后端没有真实订单流，WS 无意义。
            return False
        syms = self._collect_ws_symbols(symbols, strategy_scanner)
        if not syms:
            self.store.record_event(
                "__runner__", "ws_bridge_start_skipped", {"reason": "no_symbols"}
            )
            return False
        bridge = WsStateBridge(self.backend, syms, stale_ms=self.config.ws_stale_ms)
        try:
            started = await bridge.start()
        except Exception as exc:  # noqa: BLE001 - 启动失败即降级 REST
            logger.warning("WS 桥启动失败，降级 REST 轮询: %s", exc)
            self.store.record_event(
                "__runner__", "ws_bridge_start_failed", {"error": str(exc)}
            )
            return False
        if not started:
            self.store.record_event(
                "__runner__", "ws_bridge_start_skipped", {"reason": "backend_unsupported"}
            )
            return False
        self._ws_bridge = bridge
        try:
            self.store.record_event(
                "__runner__", "ws_bridge_started", {"symbols": syms}
            )
        except Exception as exc:  # noqa: BLE001 - 记事件失败必须停桥，避免任务泄漏
            logger.warning("WS 桥启动事件写入失败，停止桥: %s", exc)
            await self._stop_ws_bridge()
            return False
        return True

    async def _stop_ws_bridge(self) -> None:
        """停止 WS 桥。先成功停止再清引用，避免悬挂任务失去句柄。"""
        bridge = self._ws_bridge
        if bridge is None:
            return
        try:
            await bridge.stop()
        except Exception as exc:  # noqa: BLE001 - 停止失败只记事件
            logger.warning("WS 桥停止异常: %s", exc)
        finally:
            self._ws_bridge = None
            self._ws_price_gate = False

    # -- 全局操作锁 -------------------------------------------------------- #

    def _get_op_lock(self) -> asyncio.Lock:
        # asyncio.Lock 在首次竞争等待时绑定 event loop；同一 runner 跨 loop 复用
        # （CLI 多次 asyncio.run / 测试复用）会抛 "bound to a different event loop"。
        # AUD-RN-P2-03: 跨 loop 重建锁时同步清理旧 loop 绑定的全部锁元数据（owner/depth/collect_lock）。
        try:
            loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._op_lock is None or (loop is not None and self._op_lock_loop is not loop):
            self._op_lock = asyncio.Lock()
            self._op_lock_loop = loop
            self._op_lock_owner = None
            self._op_lock_depth = 0
            self._collect_lock = None
        return self._op_lock

    @asynccontextmanager
    async def _exclusive(self) -> Any:
        """可重入的全局操作锁（同一 task 重入不阻塞，跨 task 互斥）。

        审计 P1-1：``_inflight_intents`` 只保护提交与追价，未覆盖 ``reconcile_all``、
        追踪止损调单与 Telegram ``/panic``，在 ``await`` 让出控制权期间可能交叉执行，
        导致撤单后又补挂或状态覆盖。
        """
        task = asyncio.current_task()
        lock = self._get_op_lock()
        if task is not None and self._op_lock_owner is task:
            self._op_lock_depth += 1
            try:
                yield
            finally:
                self._op_lock_depth -= 1
            return
        await lock.acquire()
        self._op_lock_owner = task
        self._op_lock_depth = 1
        try:
            yield
        finally:
            if self._op_lock is lock:
                self._op_lock_owner = None
                self._op_lock_depth = 0
            lock.release()

    # -- API 异常计数与熔断 ----------------------------------------------- #

    def _record_api_ok(self) -> None:
        self._consecutive_api_errors = 0
        self._rate_limit_429_streak = 0

    def _resolve_exchange_name(self, rec: Optional[IntentRecord] = None) -> str:
        if rec is not None:
            ex = getattr(getattr(rec, "intent", None), "exchange", None)
            if ex:
                return str(ex).strip().lower()
        for obj in (self.backend, getattr(self.backend, "_adapter", None)):
            if obj is None:
                continue
            for attr in ("exchange", "exchange_id", "exchange_name", "name"):
                val = getattr(obj, attr, None)
                if isinstance(val, str) and val.strip():
                    return val.strip().lower()
        if isinstance(self.backend, DryRunBackend):
            return "dry_run"
        return "unknown"

    def _observe_order_latency(self, latency_ms: float) -> None:
        """OBS-P2-1: 隔离上报下单延迟至 health_server（秒）。"""
        if self.health_server is None:
            return
        try:
            registry = getattr(self.health_server, "registry", None)
            if registry is not None:
                registry.observe_order_latency(
                    self.account_id, max(0.0, float(latency_ms)) / 1000.0
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("health_server observe_order_latency isolated: %s", exc)

    async def _lookup_order_by_client_id_safe(
        self, symbol: str, client_id: Optional[str]
    ) -> Optional[OrderResult]:
        cid = str(client_id or "").strip()
        if not cid:
            return None
        fetch_fn = getattr(self.backend, "fetch_order_by_client_id", None)
        if not callable(fetch_fn):
            return None
        try:
            sig = inspect.signature(fetch_fn)
            param_names = [
                name
                for name, param in sig.parameters.items()
                if param.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            param_names = []
        if param_names and param_names[0] == "symbol":
            return await fetch_fn(symbol, cid)
        return await fetch_fn(cid, symbol)

    async def _place_order_timed(self, order: PlannedOrder) -> Tuple[OrderResult, float]:
        """封装下单调用并计时上报下单延迟（OBS-P2-1），并处理 GridDuplicateOrderError 幂等回查（P0-05）。"""
        t0 = time.perf_counter()
        try:
            res = await self.backend.place_order(order)
        except GridDuplicateOrderError as dup_exc:
            existing: Optional[OrderResult] = None
            try:
                existing = await self._lookup_order_by_client_id_safe(order.symbol, order.client_id)
            except Exception as lookup_exc:  # noqa: BLE001
                logger.warning(
                    "GridDuplicateOrderError 回查已有订单失败 (symbol=%s, client_id=%s): %s",
                    order.symbol,
                    order.client_id,
                    lookup_exc,
                )
            if existing is None:
                raise
            logger.warning(
                "下单遇到 GridDuplicateOrderError，已通过 fetch_order_by_client_id 幂等回查已有订单 (symbol=%s, client_id=%s, order_id=%s): %s",
                order.symbol,
                order.client_id,
                getattr(existing, "id", None),
                dup_exc,
            )
            res = existing
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._observe_order_latency(latency_ms)
        return res, latency_ms

    @staticmethod
    def _resolve_sl_fill_role(rec: IntentRecord, sl_ord: OrderResult) -> str:
        cid = str(getattr(sl_ord, "client_id", None) or "").lower()
        if "extr" in cid or "trail" in cid:
            return "TRAIL_SL"
        if sl_ord.stop_price is not None and rec.intent.stop_loss is not None:
            if sl_ord.stop_price != rec.intent.stop_loss:
                return "TRAIL_SL"
        return "SL"

    @staticmethod
    def _resolve_tp_ref_price(
        rec: IntentRecord, tp_ord: OrderResult, idx: int = 0
    ) -> Optional[Decimal]:
        if tp_ord.price is not None and tp_ord.price > ZERO:
            return tp_ord.price
        tps = getattr(rec.intent, "take_profits", None) or ()
        if 0 <= idx < len(tps):
            return tps[idx].price
        return None

    @staticmethod
    def _convert_fee_to_quote(
        fee_cost: Decimal,
        fee_currency: Optional[str],
        symbol: str,
        fill_price: Decimal,
    ) -> Tuple[Decimal, Optional[str]]:
        if fee_cost == ZERO:
            return ZERO, None
        ccy = str(fee_currency or "").strip().upper()
        base_ccy = ""
        quote_ccy = "USDT"
        sym_clean = str(symbol or "").strip().upper()
        if "/" in sym_clean:
            base_part, rest = sym_clean.split("/", 1)
            base_ccy = base_part.strip()
            quote_ccy = rest.split(":", 1)[0].strip() or "USDT"
        if not ccy or ccy in {quote_ccy, "USDT", "USDC", "USD", "FDUSD"}:
            return fee_cost, None
        if base_ccy and ccy == base_ccy and fill_price > ZERO:
            return fee_cost * fill_price, None
        return fee_cost, ccy

    async def _backfill_order_fee(
        self,
        symbol: str,
        order_id: Optional[str],
    ) -> Tuple[Optional[Decimal], Optional[str], Optional[str]]:
        """OBS-P0-2: 当 OrderResult.fee_cost 为 None 时尝试通过 fetch_my_trades 补查一次手续费。"""
        if not order_id:
            return None, None, None
        fetch_trades_fn = getattr(self.backend, "fetch_my_trades", None)
        if not callable(fetch_trades_fn):
            return None, None, None
        try:
            trades = await fetch_trades_fn(symbol)
        except Exception as exc:  # noqa: BLE001
            logger.warning("telemetry fetch_my_trades fee backfill failed (isolated): %s", exc)
            return None, None, None

        total_fee = ZERO
        found_fee = False
        fee_ccy: Optional[str] = None
        maker_taker: Optional[str] = None
        target_oid = str(order_id)
        for tr in trades or []:
            if isinstance(tr, Mapping):
                tr_oid = tr.get("order") or tr.get("order_id")
            else:
                tr_oid = getattr(tr, "order", None) or getattr(tr, "order_id", None)
            if str(tr_oid or "") != target_oid:
                continue

            if maker_taker is None:
                raw_mt = (
                    tr.get("takerOrMaker") or tr.get("maker_taker")
                    if isinstance(tr, Mapping)
                    else getattr(tr, "takerOrMaker", None) or getattr(tr, "maker_taker", None)
                )
                if raw_mt and str(raw_mt).strip().lower() in {"maker", "taker"}:
                    maker_taker = str(raw_mt).strip().lower()

            fee_obj = tr.get("fee") if isinstance(tr, Mapping) else getattr(tr, "fee", None)
            if isinstance(fee_obj, Mapping) and fee_obj.get("cost") is not None:
                c_dec = to_decimal(fee_obj.get("cost"))
                if c_dec is not None:
                    total_fee += c_dec
                    found_fee = True
                    if fee_ccy is None and fee_obj.get("currency"):
                        fee_ccy = str(fee_obj.get("currency"))
                continue

            fees_list = tr.get("fees") if isinstance(tr, Mapping) else getattr(tr, "fees", None)
            if isinstance(fees_list, (list, tuple)) and fees_list:
                for f_item in fees_list:
                    if isinstance(f_item, Mapping) and f_item.get("cost") is not None:
                        c_dec = to_decimal(f_item.get("cost"))
                        if c_dec is not None:
                            total_fee += c_dec
                            found_fee = True
                            if fee_ccy is None and f_item.get("currency"):
                                fee_ccy = str(f_item.get("currency"))
                continue

            fc_raw = (
                tr.get("fee_cost")
                if isinstance(tr, Mapping)
                else getattr(tr, "fee_cost", None)
            )
            if fc_raw is not None:
                c_dec = to_decimal(fc_raw)
                if c_dec is not None:
                    total_fee += c_dec
                    found_fee = True
                    fcur = (
                        tr.get("fee_currency")
                        if isinstance(tr, Mapping)
                        else getattr(tr, "fee_currency", None)
                    )
                    if fee_ccy is None and fcur:
                        fee_ccy = str(fcur)

        if not found_fee:
            return None, fee_ccy, maker_taker
        return total_fee, fee_ccy, maker_taker

    async def _record_telemetry_fill(
        self,
        rec: IntentRecord,
        order: OrderResult,
        *,
        fill_role: str,
        ref_price: Optional[Decimal],
        ts_ms: int,
        contract_size: Decimal = ONE,
        realized_pnl_gross: Optional[Decimal] = None,
        order_latency_ms: Optional[float] = None,
        chase_attempts: int = 0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """OBS-P0-2 & OBS-P1-2: 逐笔成交遥测落盘 + 出场滑点上报自审计（严格异常隔离）。"""
        try:
            if order is None:
                return
            qty = order.filled
            if qty is None or qty <= ZERO:
                return
            fill_price = order.avg_price or order.price
            if fill_price is None or fill_price <= ZERO:
                return

            from .telemetry_store import allocate_entry_fee, compute_slippage_bps

            role_norm = str(fill_role or "ENTRY").strip().upper() or "ENTRY"
            is_exit = role_norm != "ENTRY"
            account_id = str(
                getattr(rec, "account_id", None)
                or getattr(rec.intent, "account_id", None)
                or self.account_id
                or "default"
            )
            dry_run = bool(getattr(rec, "dry_run", getattr(rec.intent, "dry_run", True)) or self.config.shadow_mode)
            exchange = self._resolve_exchange_name(rec)
            symbol = str(order.symbol or rec.intent.symbol)
            strategy_id = (
                getattr(rec.intent, "strategy_id", None)
                or getattr(rec, "strategy_id", None)
            )
            order_id = str(
                order.id or order.client_id or f"{rec.intent_id}:{role_norm}:{int(ts_ms)}"
            )

            raw_side = getattr(order, "side", None)
            side_str = (
                str(raw_side.value if hasattr(raw_side, "value") else raw_side).strip().lower()
                if raw_side is not None
                else ""
            )
            if side_str not in {"buy", "sell"}:
                if is_exit:
                    side_str = "sell" if rec.intent.direction == TradeDirection.LONG else "buy"
                else:
                    side_str = "buy" if rec.intent.direction == TradeDirection.LONG else "sell"

            direction_str = str(
                rec.intent.direction.value
                if hasattr(rec.intent.direction, "value")
                else rec.intent.direction
            ).strip().lower()

            extra_dict: Dict[str, Any] = dict(extra) if extra else {}

            maker_taker = "unknown"
            if isinstance(order.raw, Mapping):
                raw_mt = order.raw.get("takerOrMaker") or order.raw.get("maker_taker")
                if raw_mt and str(raw_mt).strip().lower() in {"maker", "taker"}:
                    maker_taker = str(raw_mt).strip().lower()
            if maker_taker == "unknown":
                tif = str(order.time_in_force or "").strip().upper()
                otype = str(order.order_type or "").strip().lower()
                if tif in {"PO", "GTX", "POST_ONLY"}:
                    maker_taker = "maker"
                elif otype in {"market", "stop_market"}:
                    maker_taker = "taker"

            fee_cost: Optional[Decimal] = order.fee_cost
            fee_currency: Optional[str] = order.fee_currency
            if fee_cost is None:
                bf_fee, bf_ccy, bf_mt = await self._backfill_order_fee(symbol, order.id)
                if bf_fee is not None:
                    fee_cost = bf_fee
                    if bf_ccy is not None:
                        fee_currency = bf_ccy
                if maker_taker == "unknown" and bf_mt is not None:
                    maker_taker = bf_mt
            if fee_cost is None:
                extra_dict["fee_missing"] = True
                fee_cost = ZERO

            fee_quote, unconverted_ccy = self._convert_fee_to_quote(
                fee_cost, fee_currency, symbol, fill_price
            )
            if unconverted_ccy is not None:
                extra_dict["fee_currency_unconverted"] = unconverted_ccy

            slippage_bps = compute_slippage_bps(side_str, ref_price, fill_price)

            realized_pnl_net: Optional[Decimal] = None
            if is_exit and realized_pnl_gross is not None:
                allocated_entry_fee = ZERO
                if self.telemetry_store is not None:
                    try:
                        total_entry_fee, total_entry_qty = (
                            self.telemetry_store.get_intent_entry_fee_summary(
                                account_id, rec.intent_id, dry_run=dry_run
                            )
                        )
                        if total_entry_qty <= ZERO:
                            total_entry_qty = to_decimal(rec.filled_qty) or ZERO
                        allocated_entry_fee = allocate_entry_fee(
                            total_entry_fee, qty, total_entry_qty
                        )
                    except Exception as alloc_exc:  # noqa: BLE001
                        logger.warning(
                            "telemetry allocate_entry_fee failed (isolated): %s", alloc_exc
                        )
                        allocated_entry_fee = ZERO
                realized_pnl_net = realized_pnl_gross - fee_quote - allocated_entry_fee
                extra_dict["allocated_entry_fee_quote"] = str(allocated_entry_fee)

            if self.telemetry_store is not None:
                try:
                    self.telemetry_store.record_trade_fill(
                        ts_ms=int(ts_ms),
                        account_id=account_id,
                        dry_run=dry_run,
                        exchange=exchange,
                        symbol=symbol,
                        strategy_id=strategy_id,
                        intent_id=rec.intent_id,
                        order_id=order_id,
                        client_order_id=order.client_id,
                        fill_role=role_norm,
                        side=side_str,
                        direction=direction_str,
                        order_type=order.order_type,
                        maker_taker=maker_taker,
                        qty=qty,
                        contract_size=contract_size,
                        ref_price=ref_price,
                        fill_price=fill_price,
                        slippage_bps=slippage_bps,
                        fee_cost=fee_cost,
                        fee_currency=fee_currency,
                        fee_quote=fee_quote,
                        realized_pnl_gross=realized_pnl_gross,
                        realized_pnl_net=realized_pnl_net,
                        order_latency_ms=order_latency_ms,
                        chase_attempts=int(chase_attempts or 0),
                        extra=extra_dict,
                    )
                except Exception as store_exc:  # noqa: BLE001
                    logger.warning(
                        "telemetry record_trade_fill failed (isolated, intent=%s role=%s): %s",
                        rec.intent_id,
                        role_norm,
                        store_exc,
                    )

                if is_exit and isinstance(order.raw, Mapping):
                    try:
                        raw_info = order.raw.get("info")
                        info_map = raw_info if isinstance(raw_info, Mapping) else {}
                        raw_rpnl = None
                        for _key in ("realizedPnl", "pnl", "realized_pnl", "fillPnl"):
                            if _key in info_map and info_map[_key] not in (None, ""):
                                raw_rpnl = info_map[_key]
                                break
                            if _key in order.raw and order.raw[_key] not in (None, ""):
                                raw_rpnl = order.raw[_key]
                                break
                        if raw_rpnl is not None:
                            rpnl_dec = to_decimal(raw_rpnl)
                            if rpnl_dec is not None:
                                raw_funding = None
                                for _fkey in ("funding", "fundingFee", "funding_quote"):
                                    if _fkey in info_map and info_map[_fkey] not in (None, ""):
                                        raw_funding = info_map[_fkey]
                                        break
                                    if _fkey in order.raw and order.raw[_fkey] not in (None, ""):
                                        raw_funding = order.raw[_fkey]
                                        break
                                funding_dec = to_decimal(raw_funding) if raw_funding is not None else ZERO
                                if funding_dec is None:
                                    funding_dec = ZERO
                                raw_src = str(order.raw.get("source") or "").strip().lower()
                                pnl_source = "ws_fill" if raw_src in ("ws", "ws_fill") else "my_trades"
                                self.telemetry_store.record_exchange_order_pnl(
                                    account_id=account_id,
                                    dry_run=dry_run,
                                    exchange=exchange,
                                    symbol=symbol,
                                    exchange_order_id=order_id,
                                    client_order_id=order.client_id,
                                    strategy_id=strategy_id,
                                    cached_filled_qty=qty,
                                    reported_realized_pnl=rpnl_dec,
                                    reported_fee_quote=fee_quote,
                                    reported_funding_quote=funding_dec,
                                    slippage_bps=slippage_bps,
                                    local_net_pnl=realized_pnl_net,
                                    source=pnl_source,
                                    fetched_ts_ms=int(ts_ms),
                                    raw=order.raw,
                                )
                    except Exception as ex_pnl_exc:  # noqa: BLE001
                        logger.debug(
                            "telemetry record_exchange_order_pnl failed (isolated, intent=%s role=%s): %s",
                            rec.intent_id,
                            role_norm,
                            ex_pnl_exc,
                        )

            if is_exit and self.audit_monitor is not None and ref_price is not None and ref_price > ZERO:
                try:
                    from .audit_monitor import normalize_audit_strategy_id, safe_audit_invoke

                    raw_sid = strategy_id or "PORTFOLIO"
                    sid = normalize_audit_strategy_id(str(raw_sid))
                    res = await safe_audit_invoke(
                        self.audit_monitor,
                        "record_execution_fill",
                        ts_ms=int(ts_ms),
                        strategy_id=sid,
                        ref_price=float(ref_price),
                        fill_price=float(fill_price),
                        side=side_str,
                        chase_filled=True,
                        intent_id=rec.intent_id,
                        symbol=symbol,
                        is_exit=True,
                        fill_role=role_norm,
                        order_id=order_id,
                    )
                    await self._dispatch_audit_eval_result(res)
                except Exception as audit_exc:  # noqa: BLE001
                    logger.warning(
                        "audit exit_slippage hook isolated (intent=%s role=%s): %s",
                        rec.intent_id,
                        role_norm,
                        audit_exc,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "telemetry _record_telemetry_fill isolated (intent=%s role=%s): %s",
                getattr(rec, "intent_id", None),
                fill_role,
                exc,
            )

    @staticmethod
    def _classify_exchange_error(
        exc: Optional[BaseException],
        error: str = "",
    ) -> OrderErrorAction:
        """将交易所异常精确分诊为 6 类动作（Module 1 §3.1.2）。"""
        if exc is not None:
            if isinstance(exc, GridAuthError):
                return OrderErrorAction.ACCOUNT_PAUSE
            if isinstance(exc, GridRateLimitError):
                return OrderErrorAction.RATE_LIMIT_BACKOFF
            payload = getattr(exc, "payload", None)
            outcome_unknown = isinstance(payload, Mapping) and bool(payload.get("outcome_unknown"))
            if isinstance(exc, GridNetworkTimeoutError) or outcome_unknown:
                return OrderErrorAction.RECONCILE_CLIENT_ID
            if isinstance(exc, GridOrderRejected):
                return OrderErrorAction.STRATEGY_REJECT
            if isinstance(exc, GridTemporaryNetworkError):
                return OrderErrorAction.TEMP_NETWORK_BACKOFF
        return OrderErrorAction.UNKNOWN_API_ERROR

    def _next_close_client_id(
        self,
        rec: IntentRecord,
        role: str,
        *,
        event_types: Sequence[str] = ("auto_exit_executed", "auto_exit_close_failed"),
    ) -> str:
        """为应急平仓 / 强平 / SL Failsafe 生成策略归属且递增 seq 的 OKX 合规 client_id（§3.1.4）。"""
        intent_id = rec.intent_id
        prev_seq = self._close_cid_seq.get(intent_id, 0)
        if prev_seq == 0:
            if event_types:
                try:
                    ev_set = set(event_types)
                    prev_seq = sum(
                        1
                        for ev in self.store.list_events(intent_id)
                        if ev.get("event_type") in ev_set
                    )
                except Exception:  # noqa: BLE001
                    prev_seq = 0
            if isinstance(rec.client_order_ids, Mapping) and rec.client_order_ids.get("close_cid"):
                prev_seq = max(prev_seq, 1)
        close_seq = prev_seq + 1
        self._close_cid_seq[intent_id] = close_seq

        strategy_id = getattr(rec.intent, "strategy_id", None)
        if strategy_id:
            return make_strategy_client_id(
                self.client_id_prefix,
                str(strategy_id),
                role,
                intent_id,
                seq=close_seq,
            )
        fallback_prefix_map = {
            "emergency_close": "exem",
            "sl_failsafe": "exfs",
            "force_exit": "exex",
        }
        base_prefix = fallback_prefix_map.get(role, "exex")
        return make_client_id(
            _scoped_prefix(base_prefix, self.client_id_prefix),
            rec.intent.symbol,
            close_seq,
            extra=intent_id[:8],
        )

    def _record_api_error(
        self,
        stage: str,
        error: str,
        *,
        exc: Optional[BaseException] = None,
    ) -> OrderErrorAction:
        """按精确异常子类分诊 API 异常；仅未知异常累加 _consecutive_api_errors。"""
        action = self._classify_exchange_error(exc, error)

        # Post-Only 拒单属于正常 Maker 追价，不计入任何错误或熔断
        if action == OrderErrorAction.STRATEGY_REJECT and exc is not None and is_post_only_rejection(exc):
            return action

        if action == OrderErrorAction.ACCOUNT_PAUSE:
            self._api_errors_total += 1
            self._api_error_paused = True
            self.pause(reason=f"auth_error:{stage}")
            self.store.record_event(
                "__runner__",
                "auth_error_account_paused",
                {"stage": stage, "error": str(error)},
            )
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(
                    self._notify(
                        "error",
                        "认证异常触发账号级停机",
                        {"stage": stage, "error": str(error), "account_id": self.account_id},
                    )
                )
            except RuntimeError:
                pass
            return action

        if action == OrderErrorAction.RATE_LIMIT_BACKOFF:
            self._api_errors_total += 1
            self._rate_limit_429_total += 1
            self._rate_limit_429_streak += 1
            self._last_rate_limit_backoff_s = min(
                30.0, 1.0 * (2 ** min(self._rate_limit_429_streak, 4))
            )
            if self.health_server is not None:
                try:
                    registry = getattr(self.health_server, "registry", None)
                    if registry is not None:
                        registry.inc_api_errors(
                            self.account_id, self._resolve_exchange_name()
                        )
                except Exception as metric_exc:  # noqa: BLE001
                    logger.warning("health_server inc_api_errors isolated: %s", metric_exc)
            return action

        if action == OrderErrorAction.RECONCILE_CLIENT_ID:
            self._api_errors_total += 1
            return action

        if action == OrderErrorAction.STRATEGY_REJECT:
            self._strategy_order_rejects_total += 1
            return action

        if action == OrderErrorAction.TEMP_NETWORK_BACKOFF:
            self._api_errors_total += 1
            self._transient_network_errors_total += 1
            return action

        # OrderErrorAction.UNKNOWN_API_ERROR: 走原有连续 API 异常计数与账号熔断逻辑
        self._consecutive_api_errors += 1
        self._api_errors_total += 1
        err_lower = str(error or "").lower()
        if (
            "429" in err_lower
            or "rate limit" in err_lower
            or "too many requests" in err_lower
        ):
            self._rate_limit_429_total += 1
        if self.health_server is not None:
            try:
                registry = getattr(self.health_server, "registry", None)
                if registry is not None:
                    registry.inc_api_errors(
                        self.account_id, self._resolve_exchange_name()
                    )
            except Exception as metric_exc:  # noqa: BLE001
                logger.warning("health_server inc_api_errors isolated: %s", metric_exc)
        threshold = self.config.api_error_pause_threshold
        if threshold <= 0 or self._consecutive_api_errors < threshold:
            return action
        if self._api_error_paused:
            return action
        self._api_error_paused = True
        self.pause(reason=f"api_error_circuit_breaker:{stage}")
        self.store.record_event(
            "__runner__",
            "api_error_circuit_breaker",
            {
                "stage": stage,
                "error": error,
                "consecutive_errors": self._consecutive_api_errors,
                "threshold": threshold,
            },
        )
        return action

    @property
    def consecutive_api_errors(self) -> int:
        return self._consecutive_api_errors

    def daily_realized_pnl(
        self,
        now_ms: Optional[int] = None,
        *,
        dry_run: Optional[bool] = None,
        account_id: Optional[str] = None,
    ) -> Decimal:
        """当日（UTC 日界）已实现盈亏，可按模拟/实盘与账号隔离（审计 P0-1 / P2-04）。"""
        ts = now_ms if now_ms is not None else int(time.time() * 1000)
        eff_acc = account_id if account_id is not None else (self.account_id if self.account_id != "default" else None)
        return self.store.total_realized_pnl(
            since_ts_ms=day_start_utc_ms(ts),
            dry_run=dry_run,
            account_id=eff_acc,
        )

    @property
    def strategy_scanner(self) -> Optional[Any]:
        return self._strategy_scanner

    @property
    def data_collector(self) -> Optional[Any]:
        return self._data_collector

    async def _run_collect_and_notify(
        self,
        collector: Any,
        *,
        manual: bool = False,
    ) -> Optional[Dict[str, Any]]:
        collect_fn = getattr(collector, "collect_once", None)
        if not callable(collect_fn):
            return None
        if self._collect_lock is None:
            self._collect_lock = asyncio.Lock()
        async with self._collect_lock:
            try:
                res = await asyncio.to_thread(collect_fn)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                try:
                    await self._notify("error", "数据归集失败", {"error": str(exc)})
                except Exception:
                    pass
                return None
            if isinstance(res, dict):
                status = str(res.get("status") or "ok")
                err_cnt = int(res.get("error_count") or 0)
                rows_upserted = int(res.get("rows_upserted") or 0)
                gaps_filled = int(res.get("gaps_filled") or 0)
                if not manual and status == "ok" and err_cnt == 0 and rows_upserted == 0 and gaps_filled == 0:
                    return res
                details: Dict[str, Any] = {
                    "status": status,
                    "rows_upserted": rows_upserted,
                    "gaps_filled": gaps_filled,
                    "streams": f"{res.get('succeeded_streams', 0)}/{res.get('attempted_streams', 0)}",
                }
                if err_cnt > 0:
                    details["error_count"] = err_cnt
                try:
                    await self._notify(
                        "data_collection" if status == "ok" else "reconcile_issues",
                        "行情数据归集完成" if status == "ok" else "行情数据归集部分异常",
                        details,
                    )
                except Exception:
                    pass
                return res
            return None

    def trigger_data_collection(self) -> Tuple[bool, str]:
        """在后台触发一次手动数据归集，不阻塞事件循环。"""
        collector = self._data_collector
        if collector is None or not callable(getattr(collector, "collect_once", None)):
            return False, "ℹ️ 当前未挂载数据归集器。"
        if self._collect_lock is not None and self._collect_lock.locked():
            return False, "⏳ 数据归集正在进行中，请稍候（完成后将推送通知）。"
        task = asyncio.create_task(self._run_collect_and_notify(collector, manual=True))
        self._manual_collect_tasks.add(task)
        task.add_done_callback(self._manual_collect_tasks.discard)
        return True, "🔄 已在后台启动手动数据归集，完成后将通过 Telegram 推送结果。"

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def pause_reason(self) -> Optional[str]:
        return self._pause_reason

    def _effective_position_side(self, intent: TradeIntent) -> Optional[str]:
        return resolve_order_position_side(intent, hedge_mode=self.hedge_mode)

    async def _call_close_position_market(
        self,
        close_fn: Any,
        intent: TradeIntent,
        exit_side: Side,
        qty: Decimal,
        *,
        client_id: str,
    ) -> OrderResult:
        """统一调用 backend.close_position_market，按 hedge_mode 安全透传 position_side（D4）。"""
        close_kw: Dict[str, Any] = {"client_id": client_id}
        pos_side = self._effective_position_side(intent)
        if pos_side is not None:
            try:
                c_sig = inspect.signature(close_fn)
                if "position_side" in c_sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in c_sig.parameters.values()
                ):
                    close_kw["position_side"] = pos_side
            except (TypeError, ValueError):
                close_kw["position_side"] = pos_side
        return await close_fn(intent.symbol, exit_side, qty, **close_kw)

    def _cleanup_terminal_intent_state(self, intent_id: str) -> None:
        """意图进入终态时清理内存字典，防止 7×24 运行无界泄漏（P1-01）。"""
        self._chase_counts.pop(intent_id, None)
        self._last_chase_ts_ms.pop(intent_id, None)
        self._oob_counts.pop(intent_id, None)
        self._close_cid_seq.pop(intent_id, None)
        prefix = f"{intent_id}:"
        for k in [key for key in self._not_found_counts if key.startswith(prefix)]:
            self._not_found_counts.pop(k, None)

    def pause(self, *, reason: str = "manual", operator: str = "") -> None:
        was_paused = self._paused
        if not was_paused:
            self._paused = True
            self._pause_reason = reason
            self.store.record_event(
                "__runner__",
                "runner_paused",
                {"reason": reason, "api_error_paused": self._api_error_paused},
                account_id=self.account_id,
            )
        elif self._api_error_paused:
            self._pause_reason = reason
        _set_pause_fn = getattr(self.store, "set_runner_pause_state", None)
        if callable(_set_pause_fn) and (not was_paused or self._api_error_paused):
            try:
                _set_pause_fn(
                    self.account_id,
                    paused=True,
                    reason=self._pause_reason or reason,
                    api_error_paused=self._api_error_paused,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("持久化 runner pause 状态失败: %s", exc)
        _set_flag_fn = getattr(self.store, "set_runtime_flag", None)
        if callable(_set_flag_fn):
            try:
                _set_flag_fn(
                    self.account_id,
                    paused=True,
                    pause_reason=self._pause_reason or reason,
                    operator=operator or reason,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("持久化 runtime_flags pause 状态失败: %s", exc)

    async def pause_locked(self, *, reason: str = "manual", operator: str = "") -> None:
        """在 ``_exclusive()`` 锁保护下切换暂停状态（P1-05 / P0-08）。"""
        async with self._exclusive():
            self.pause(reason=reason, operator=operator)

    def resume(self, *, reason: str = "manual", operator: str = "") -> None:
        # 审计复核：API 异常熔断标志必须随 resume 复位，否则熔断器永久失效
        # （`_record_api_error` 在 `_api_error_paused` 为真时直接 return）。
        self._api_error_paused = False
        self._consecutive_api_errors = 0
        self._flat_sl_mismatch_intent_ids.clear()
        self._pause_reason = None
        _set_pause_fn = getattr(self.store, "set_runner_pause_state", None)
        if callable(_set_pause_fn):
            try:
                _set_pause_fn(
                    self.account_id,
                    paused=False,
                    reason=reason,
                    api_error_paused=False,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("持久化 runner resume 状态失败: %s", exc)
        _set_flag_fn = getattr(self.store, "set_runtime_flag", None)
        if callable(_set_flag_fn):
            try:
                _set_flag_fn(
                    self.account_id,
                    paused=False,
                    pause_reason=reason,
                    operator=operator or reason,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("持久化 runtime_flags resume 状态失败: %s", exc)
        if self._paused:
            self._paused = False
            self.store.record_event(
                "__runner__",
                "runner_resumed",
                {"reason": reason},
                account_id=self.account_id,
            )

    async def resume_locked(self, *, reason: str = "manual", operator: str = "") -> None:
        """在 ``_exclusive()`` 锁保护下恢复运行状态（AUD-RN-P1-05 / P0-08）。"""
        async with self._exclusive():
            self.resume(reason=reason, operator=operator)

    async def exchange_truth_sweep(
        self,
        *,
        reason: str = "panic",
        ts_ms: Optional[int] = None,
        symbols: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """P0-08 Exchange-Truth Sweep：撤销交易所全部孤儿普通单/条件单并市价 reduceOnly 平掉全部残留仓位。"""
        eff_ts = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        orphan_canceled = 0
        orphan_flattened = 0
        errors: List[str] = []

        cand_symbols: List[str] = []
        seen_syms: Set[str] = set()

        def _add_sym(s: Optional[str]) -> None:
            text = str(s or "").strip()
            if text and text not in seen_syms:
                seen_syms.add(text)
                cand_symbols.append(text)

        for s in symbols or ():
            _add_sym(s)
        for s in self._cached_symbols:
            _add_sym(s)
        try:
            for rec in self.store.list_non_terminal_intents(account_id=self.account_id):
                _add_sym(rec.intent.symbol)
        except Exception as exc:  # noqa: BLE001
            logger.warning("exchange_truth_sweep 读取本地意图标的失败: %s", exc)

        # 1. 拉取交易所真实持仓，补齐候选标的集合
        positions: List[Any] = []
        fetch_pos_fn = getattr(self.backend, "fetch_positions", None)
        if callable(fetch_pos_fn):
            try:
                raw_positions = await fetch_pos_fn()
                positions = list(raw_positions or [])
                for pos in positions:
                    _add_sym(
                        pos.get("symbol") if isinstance(pos, Mapping) else getattr(pos, "symbol", None)
                    )
            except Exception as exc:  # noqa: BLE001
                err_msg = f"fetch_positions: {exc}"
                logger.warning("exchange_truth_sweep 拉取持仓失败 (%s): %s", self.account_id, exc)
                errors.append(err_msg)

        # 2. 撤销交易所所有未成普通单与条件单
        canceled_order_ids: Set[str] = set()
        cancel_all_fn = getattr(self.backend, "cancel_all_orders", None)
        if callable(cancel_all_fn):
            try:
                sig = inspect.signature(cancel_all_fn)
                req_symbol = (
                    "symbol" in sig.parameters
                    and sig.parameters["symbol"].default is inspect.Parameter.empty
                )
            except (TypeError, ValueError):
                req_symbol = False
            if not req_symbol:
                try:
                    res = await cancel_all_fn()
                    if isinstance(res, int):
                        orphan_canceled += max(0, res)
                    elif isinstance(res, (list, tuple)):
                        for item in res:
                            oid = (
                                item.get("id")
                                if isinstance(item, Mapping)
                                else getattr(item, "id", None)
                            )
                            if oid:
                                canceled_order_ids.add(str(oid))
                            orphan_canceled += 1
                    elif isinstance(res, Mapping):
                        orphan_canceled += int(res.get("canceled", 0) or 0)
                except Exception as exc:  # noqa: BLE001
                    err_msg = f"cancel_all_orders: {exc}"
                    logger.warning("exchange_truth_sweep 全撤单失败 (%s): %s", self.account_id, exc)
                    errors.append(err_msg)
            else:
                for sym in cand_symbols:
                    try:
                        res = await cancel_all_fn(sym)
                        if isinstance(res, int):
                            orphan_canceled += max(0, res)
                        elif isinstance(res, (list, tuple)):
                            for item in res:
                                oid = (
                                    item.get("id")
                                    if isinstance(item, Mapping)
                                    else getattr(item, "id", None)
                                )
                                if oid:
                                    canceled_order_ids.add(str(oid))
                                orphan_canceled += 1
                        elif isinstance(res, Mapping):
                            orphan_canceled += int(res.get("canceled", 0) or 0)
                    except Exception as exc:  # noqa: BLE001
                        err_msg = f"cancel_all_orders({sym}): {exc}"
                        logger.warning("exchange_truth_sweep 撤单失败 (%s/%s): %s", self.account_id, sym, exc)
                        errors.append(err_msg)

        fetch_open_fn = getattr(self.backend, "fetch_open_orders", None)
        cancel_ord_fn = getattr(self.backend, "cancel_order", None)
        if callable(fetch_open_fn) and callable(cancel_ord_fn):
            open_targets = list(cand_symbols)
            if not open_targets:
                try:
                    sig = inspect.signature(fetch_open_fn)
                    if "symbol" not in sig.parameters or sig.parameters["symbol"].default is not inspect.Parameter.empty:
                        open_targets = [""]
                except (TypeError, ValueError):
                    pass
            for sym in open_targets:
                try:
                    open_orders = (
                        await fetch_open_fn(sym) if sym else await fetch_open_fn()
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "exchange_truth_sweep 查询挂单失败 (%s/%s): %s",
                        self.account_id,
                        sym or "*",
                        exc,
                    )
                    errors.append(f"fetch_open_orders({sym or '*'}): {exc}")
                    continue
                for ord_obj in open_orders or ():
                    oid = (
                        ord_obj.get("id")
                        if isinstance(ord_obj, Mapping)
                        else getattr(ord_obj, "id", None)
                    )
                    osym = (
                        ord_obj.get("symbol")
                        if isinstance(ord_obj, Mapping)
                        else getattr(ord_obj, "symbol", sym)
                    ) or sym
                    if not oid or str(oid) in canceled_order_ids:
                        continue
                    try:
                        await cancel_ord_fn(str(oid), str(osym))
                        canceled_order_ids.add(str(oid))
                        orphan_canceled += 1
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "exchange_truth_sweep 撤销孤儿挂单失败 (%s/%s/%s): %s",
                            self.account_id,
                            osym,
                            oid,
                            exc,
                        )
                        errors.append(f"cancel_order({osym}/{oid}): {exc}")

        # 3. 逐个清扫交易所残留仓位（abs(contracts) > 0），使用确定性 client_id 发 reduceOnly 市价单
        close_mkt_fn = getattr(self.backend, "close_position_market", None)
        place_fn = getattr(self.backend, "place_order", None)
        prefix = re.sub(r"[^A-Za-z0-9]", "", str(self.client_id_prefix or "ex"))[:4] or "ex"

        for idx, pos in enumerate(positions):
            if isinstance(pos, Mapping):
                sym = str(pos.get("symbol") or "").strip()
                raw_qty = pos.get("contracts")
                if raw_qty is None:
                    raw_qty = pos.get("size")
                if raw_qty is None:
                    raw_qty = pos.get("amount")
                raw_side = pos.get("side")
            else:
                sym = str(getattr(pos, "symbol", "") or "").strip()
                raw_qty = getattr(pos, "contracts", None)
                if raw_qty is None:
                    raw_qty = getattr(pos, "size", None)
                if raw_qty is None:
                    raw_qty = getattr(pos, "amount", None)
                raw_side = getattr(pos, "side", None)
            if not sym or raw_qty is None:
                continue
            try:
                qty_dec = to_decimal(raw_qty)
            except Exception as exc:  # noqa: BLE001
                logger.warning("exchange_truth_sweep 无法解析仓位数量 (%s): %s", sym, exc)
                errors.append(f"parse_position({sym}): {exc}")
                continue
            abs_qty = abs(qty_dec)
            if abs_qty <= ZERO:
                continue
            side_text = str(getattr(raw_side, "value", raw_side) or "").strip().lower()
            if side_text in ("short", "sell") or (not side_text and qty_dec < ZERO):
                exit_side = Side.BUY
                pos_side_str = "SHORT"
            else:
                exit_side = Side.SELL
                pos_side_str = "LONG"

            seed = f"panic:{self.account_id}:{sym}:{pos_side_str}:{eff_ts // 1000}:{idx}"
            det_cid = f"{prefix}pnc{hashlib.sha1(seed.encode('utf-8')).hexdigest()[:12]}"

            try:
                if callable(close_mkt_fn):
                    close_kw: Dict[str, Any] = {"client_id": det_cid}
                    if self.hedge_mode:
                        try:
                            c_sig = inspect.signature(close_mkt_fn)
                            if "position_side" in c_sig.parameters or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD
                                for p in c_sig.parameters.values()
                            ):
                                close_kw["position_side"] = pos_side_str
                        except (TypeError, ValueError):
                            close_kw["position_side"] = pos_side_str
                    await close_mkt_fn(sym, exit_side, abs_qty, **close_kw)
                    orphan_flattened += 1
                elif callable(place_fn):
                    ord_req = PlannedOrder(
                        role="panic_flatten",
                        symbol=sym,
                        side=exit_side,
                        order_type="market",
                        qty=abs_qty,
                        price=None,
                        reduce_only=True,
                        post_only=False,
                        client_id=det_cid,
                        position_side=pos_side_str if self.hedge_mode else None,
                    )
                    await place_fn(ord_req)
                    orphan_flattened += 1
                else:
                    raise RuntimeError("后端不支持 close_position_market 或 place_order")
            except Exception as exc:  # noqa: BLE001
                err_msg = f"flatten({sym} {pos_side_str} {abs_qty}): {exc}"
                logger.warning("exchange_truth_sweep 平仓孤儿仓位失败 (%s): %s", self.account_id, err_msg)
                errors.append(err_msg)

        try:
            self.store.record_event(
                "__runner__",
                "exchange_truth_sweep",
                {
                    "reason": reason,
                    "orphan_canceled": orphan_canceled,
                    "orphan_flattened": orphan_flattened,
                    "errors": errors,
                },
                ts_ms=eff_ts,
                account_id=self.account_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("记录 exchange_truth_sweep 审计事件失败: %s", exc)

        return {
            "orphan_canceled": orphan_canceled,
            "orphan_flattened": orphan_flattened,
            "errors": errors,
        }

    async def _notify(
        self,
        event_type: str,
        title: str,
        details: Mapping[str, Any],
        *,
        now_ms: Optional[int] = None,
    ) -> None:
        if self.notifier is None:
            return
        notify_fn = getattr(self.notifier, "notify", None)
        if not callable(notify_fn):
            return
        enriched: Mapping[str, Any] = details
        acc_id = str(getattr(self, "account_id", "") or "").strip()
        if acc_id and acc_id != "default" and "account_id" not in details:
            enriched = {"account_id": acc_id, **dict(details)}
        try:
            if now_ms is not None:
                try:
                    res = notify_fn(event_type, title, enriched, now_sec=float(now_ms) / 1000.0)
                except TypeError:
                    res = notify_fn(event_type, title, enriched)
            else:
                res = notify_fn(event_type, title, enriched)
            if inspect.isawaitable(res):
                await res
        except Exception:
            pass

    async def close(self) -> None:
        close_fn = getattr(self.backend, "close", None)
        if callable(close_fn):
            await close_fn()
        self.store.close()

    def _write_shadow_audit(self, payload: Mapping[str, Any]) -> None:
        """Append a structured JSONL shadow-mode audit record when shadow_audit_path is configured."""
        path_str = getattr(self.config, "shadow_audit_path", None)
        if not path_str:
            return
        try:
            audit_path = Path(path_str)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(dict(payload), ensure_ascii=False) + "\n"
            with audit_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        except Exception as exc:  # noqa: BLE001
            logger.warning("写入 shadow JSONL 审计日志失败: %s", exc)

    def _is_paper_mode(self) -> bool:
        return bool(self.config.shadow_mode and self.config.shadow_execution == "paper")

    def _mode_tag(self) -> str:
        if self._is_paper_mode():
            return "[PAPER]"
        return "[SHADOW]" if self.config.shadow_mode else "[LIVE]"

    def _can_run_live(self, intent: TradeIntent) -> Tuple[bool, Optional[str]]:
        if self._is_paper_mode():
            if not bool(getattr(self.backend, "is_paper_backend", False)):
                raise RuntimeError("shadow_execution='paper' 必须配合 PaperBackend 使用，禁止挂载实盘后端")
            return True, None
        if intent.dry_run:
            return False, None
        if not self.policy.allow_live:
            return False, "账户策略 allow_live=False，禁止实盘"
        if not self.config.confirm_live:
            return False, "RunnerConfig confirm_live=False，禁止实盘"
        if self.config.shadow_mode:
            return False, "shadow_mode=True，绝对拦截实盘下单"
        if isinstance(self.backend, DryRunBackend):
            return False, "当前后端为 DryRunBackend，无法执行实盘意图"
        return True, None

    # -- Module 2: 统一 L0/L1/L2 门控与持久化策略熔断同步（§3.2.2）--------- #

    def _hydrate_strategy_circuit_scopes(self) -> None:
        """启动水合：从 IntentStore 加载已持久化熔断的 L2 策略作用域并同步至 SelfAuditMonitor。"""
        list_fn = getattr(self.store, "list_paused_strategy_scopes", None)
        if not callable(list_fn):
            return
        try:
            scopes = set(list_fn(self.account_id) or ())
        except Exception:  # noqa: BLE001
            scopes = set()
        self._paused_strategy_scopes = scopes
        self._sync_audit_monitor_circuit_scopes()

    def _sync_audit_monitor_circuit_scopes(self) -> None:
        """将当前持久化策略熔断集合同步刷新到关联的 SelfAuditMonitor 可观测快照。"""
        if self.audit_monitor is None:
            return
        sync_fn = getattr(self.audit_monitor, "sync_strategy_circuit_scopes", None)
        if not callable(sync_fn):
            return
        try:
            sync_fn(sorted(self._paused_strategy_scopes))
        except Exception:  # noqa: BLE001
            pass

    def _record_strategy_rejection(
        self,
        symbol: str,
        strategy_id: Optional[str],
        action: str,
        *,
        exc: Optional[BaseException] = None,
        reject_code: str = "",
        reject_detail: str = "",
        now_ms: Optional[int] = None,
    ) -> Optional[StrategyCircuitSnapshot]:
        """记录策略级业务拒单（剔除 Post-Only 拒单）；达阈值时触发持久化熔断并刷新监控快照。"""
        if exc is not None and is_post_only_rejection(exc):
            return None
        sid = str(strategy_id or "").strip()
        sym = str(symbol or "").strip()
        if not sid or not sym:
            return None
        rec_fn = getattr(self.store, "record_strategy_rejection", None)
        if not callable(rec_fn):
            return None
        ts = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        code = str(reject_code or (type(exc).__name__ if exc is not None else "rejected"))
        detail = str(reject_detail or (str(exc) if exc is not None else ""))
        snap = rec_fn(
            self.account_id,
            sym,
            sid,
            action,
            reject_code=code,
            reject_detail=detail,
            threshold=self.config.strategy_reject_circuit_threshold,
            now_ts_ms=ts,
        )
        if snap is not None and snap.paused:
            from .audit_monitor import normalize_audit_scope

            scope = normalize_audit_scope(sid, sym)
            was_paused = scope in self._paused_strategy_scopes
            self._paused_strategy_scopes.add(scope)
            self._sync_audit_monitor_circuit_scopes()
            if not was_paused:
                self.store.record_event(
                    "__runner__",
                    "strategy_circuit_paused",
                    snap.to_dict(),
                    ts_ms=ts,
                    account_id=self.account_id,
                    strategy_id=sid,
                )
        return snap

    def _reset_strategy_rejection_on_fill(
        self,
        symbol: str,
        strategy_id: Optional[str],
        action: str,
        *,
        filled_qty: Decimal,
        now_ms: Optional[int] = None,
    ) -> None:
        """清零铁律：仅在 ``filled_qty > 0`` 时清零策略连续拒单计数。"""
        if filled_qty <= ZERO:
            return
        sid = str(strategy_id or "").strip()
        sym = str(symbol or "").strip()
        if not sid or not sym:
            return
        reset_fn = getattr(self.store, "reset_strategy_rejection_on_fill", None)
        if not callable(reset_fn):
            return
        ts = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        try:
            reset_fn(
                self.account_id,
                sym,
                sid,
                action,
                filled_qty=filled_qty,
                now_ts_ms=ts,
            )
        except Exception:  # noqa: BLE001
            pass

    def resume_strategy_circuit(
        self,
        symbol: str,
        strategy_id: str,
        *,
        action: Optional[str] = None,
        now_ms: Optional[int] = None,
    ) -> int:
        """人工恢复策略级熔断并同步刷新 SelfAuditMonitor 快照。"""
        resume_fn = getattr(self.store, "resume_strategy_circuit", None)
        if not callable(resume_fn):
            return 0
        ts = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        updated = int(
            resume_fn(
                self.account_id,
                symbol,
                strategy_id,
                action=action,
                now_ts_ms=ts,
            )
        )
        self._hydrate_strategy_circuit_scopes()
        if updated > 0:
            self.store.record_event(
                "__runner__",
                "strategy_circuit_resumed",
                {
                    "account_id": self.account_id,
                    "symbol": symbol,
                    "strategy_id": strategy_id,
                    "action": action,
                    "updated_rows": updated,
                },
                ts_ms=ts,
                account_id=self.account_id,
                strategy_id=strategy_id,
            )
        return updated

    def check_entry_gate(
        self,
        symbol: str,
        strategy_id: Optional[str],
        *,
        target_side: Optional[str] = None,
        fill_role: str = "ENTRY",
        now_ms: Optional[int] = None,
    ) -> Tuple[bool, Optional[str]]:
        """统一三点 L0/L1/L2 入场门控（Module 2 §3.2.2）。

        - 前置硬豁免 ``_COOLDOWN_EXEMPT_ROLES``（SL/STOP_LOSS/TRAIL_SL/SL_FAILSAFE/EMERGENCY_CLOSE）无条件放行；
        - 严格按 L0（账号暂停/PORTFOLIO）-> L1（标的排空/_shortfall_blocked_legs）-> L2（策略排空/持久化策略熔断）校验。
        """
        del now_ms
        role_norm = str(fill_role or "ENTRY").strip().upper()
        if role_norm in _COOLDOWN_EXEMPT_ROLES:
            return (False, None)

        sym = str(symbol or "").strip()

        # L0: 账号暂停或 PORTFOLIO 级审计排空
        if self._paused:
            return (
                True,
                f"runner_paused:{self._pause_reason}" if self._pause_reason else "runner_paused",
            )
        if self.audit_monitor is not None and bool(getattr(self.audit_monitor, "draining_active", False)):
            return (
                True,
                str(getattr(self.audit_monitor, "draining_reason", None) or "audit_l0_draining"),
            )

        # L1: 标的级审计排空 或 虚拟账本缺口单腿阻断
        if self.audit_monitor is not None and sym and callable(getattr(self.audit_monitor, "is_entry_blocked", None)):
            sym_blk, sym_reason = self.audit_monitor.is_entry_blocked(symbol=sym, strategy_id=None)
            if sym_blk:
                return (True, str(sym_reason or f"audit_l1_draining:{sym}"))

        if sym and self._shortfall_blocked_legs:
            side_norm = str(target_side or "").strip().lower()
            if side_norm in ("buy", "long"):
                side_norm = "long"
            elif side_norm in ("sell", "short"):
                side_norm = "short"
            if (sym, "net") in self._shortfall_blocked_legs:
                return (True, f"shortfall_leg_blocked:{sym}:net")
            if side_norm in ("long", "short"):
                if (sym, side_norm) in self._shortfall_blocked_legs:
                    return (True, f"shortfall_leg_blocked:{sym}:{side_norm}")
            else:
                if (sym, "long") in self._shortfall_blocked_legs and (sym, "short") in self._shortfall_blocked_legs:
                    return (True, f"shortfall_leg_blocked:{sym}:both")

        # L2: 策略级审计排空 或 持久化策略熔断
        if self.audit_monitor is not None and strategy_id and callable(getattr(self.audit_monitor, "is_entry_blocked", None)):
            strat_blk, strat_reason = self.audit_monitor.is_entry_blocked(
                symbol=sym or None,
                strategy_id=strategy_id,
            )
            if strat_blk:
                return (True, str(strat_reason or f"audit_l2_draining:{strategy_id}"))

        if strategy_id:
            from .audit_monitor import normalize_audit_scope

            scope = normalize_audit_scope(strategy_id, sym or None)
            if scope in self._paused_strategy_scopes:
                return (True, f"strategy_circuit_paused:{scope}")

        return (False, None)

    # -- Module 3: 15s TTL 仓位快照共享缓存（§3.3.3）----------------------- #

    def invalidate_position_snapshot_cache(self) -> None:
        """立即清空纯内存仓位快照缓存。"""
        self._position_snapshot_cache = None

    async def get_positions_snapshot(
        self,
        *,
        symbol: Optional[str] = None,
        max_age_ms: Optional[int] = None,
        force_refresh: bool = False,
        now_ms: Optional[int] = None,
    ) -> Optional[List[Position]]:
        """获取 15s TTL 共享仓位快照；任何异常（含 GridNotSupported）按 Fail-Closed 返回 None。"""
        now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        ttl = (
            self.config.position_snapshot_ttl_ms
            if max_age_ms is None
            else max(0, int(max_age_ms))
        )

        if not force_refresh:
            ws_hint = self._private_ws_position_hint(symbol, now_ms=now)
            if ws_hint is not None:
                return list(ws_hint)
            cache = self._position_snapshot_cache
            if cache is not None:
                cached_ts, cached_positions = cache
                if (now - cached_ts) <= ttl:
                    if symbol is not None:
                        return [p for p in cached_positions if getattr(p, "symbol", None) == symbol]
                    return list(cached_positions)

        fetch_positions_fn = getattr(self.backend, "fetch_positions", None)
        if not callable(fetch_positions_fn):
            return None
        try:
            raw_positions = await fetch_positions_fn()
        except GridNotSupported:
            return None
        except Exception:  # noqa: BLE001
            return None

        pos_list = list(raw_positions or ())
        self._position_snapshot_cache = (now, pos_list)
        if symbol is not None:
            return [p for p in pos_list if getattr(p, "symbol", None) == symbol]
        return list(pos_list)

    async def submit_intent(
        self,
        intent: TradeIntent,
        *,
        precision: MarketPrecision,
        reference_price: Decimal,
        ts_ms: Optional[int] = None,
        daily_realized_pnl: Optional[Decimal] = None,
        open_positions_count: Optional[int] = None,
        available_margin_quote: Optional[Decimal] = None,
        equity_quote: Optional[Decimal] = None,
        account_equity_quote: Optional[Decimal] = None,
        signal_bar_close_ts_ms: Optional[int] = None,
        daily_unrealized_pnl: Optional[Decimal] = None,
    ) -> IntentRecord:
        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)

        # 0. 幂等锁：防止并发或重复提交相同 intent_id 覆盖状态或重复下单
        if intent.intent_id in self._inflight_intents:
            raise RuntimeError(f"意图 {intent.intent_id} 正在提交中，拒绝并发重复提交")

        existing = self.store.get_intent(intent.intent_id)
        if existing is not None and existing.status != IntentStatus.REJECTED:
            self.store.record_event(
                intent.intent_id,
                "duplicate_submit_ignored",
                {"existing_status": str(existing.status)},
                ts_ms=now_ms,
            )
            return existing

        self._inflight_intents.add(intent.intent_id)
        try:
            async with self._exclusive():
                return await self._submit_intent_impl(
                    intent,
                    precision=precision,
                    reference_price=reference_price,
                    now_ms=now_ms,
                    daily_realized_pnl=daily_realized_pnl,
                    open_positions_count=open_positions_count,
                    available_margin_quote=available_margin_quote,
                    equity_quote=equity_quote,
                    account_equity_quote=account_equity_quote,
                    signal_bar_close_ts_ms=signal_bar_close_ts_ms,
                    daily_unrealized_pnl=daily_unrealized_pnl,
                )
        finally:
            self._inflight_intents.discard(intent.intent_id)

    async def _submit_intent_impl(
        self,
        intent: TradeIntent,
        *,
        precision: MarketPrecision,
        reference_price: Decimal,
        now_ms: int,
        daily_realized_pnl: Optional[Decimal],
        open_positions_count: Optional[int],
        available_margin_quote: Optional[Decimal],
        equity_quote: Optional[Decimal] = None,
        account_equity_quote: Optional[Decimal] = None,
        signal_bar_close_ts_ms: Optional[int] = None,
        daily_unrealized_pnl: Optional[Decimal] = None,
    ) -> IntentRecord:
        if precision is not None:
            self._cached_precision_by_symbol[intent.symbol] = precision
        # P0-01 红线 #4: 4h 收线到下单 ACK 延迟 SLA 硬门控（>900s 告警，>=3600s 拒单并停机）
        if signal_bar_close_ts_ms is not None and int(signal_bar_close_ts_ms) > 0:
            _bar_lag_sec = (Decimal(int(now_ms)) - Decimal(int(signal_bar_close_ts_ms))) / Decimal("1000")
            _sla_hard = Decimal(str(max(1, int(self.config.max_signal_bar_lag_sec))))
            _sla_warn = Decimal(str(max(1, int(self.config.signal_bar_lag_warn_sec))))
            if _bar_lag_sec >= _sla_hard:
                rec = IntentRecord(
                    intent_id=intent.intent_id,
                    status=IntentStatus.REJECTED,
                    intent=intent,
                    dry_run=intent.dry_run,
                    suggested_qty="0",
                    effective_leverage=str(intent.leverage or Decimal("1")),
                    reject_reason="signal_bar_sla_breach_1h",
                    created_ts_ms=now_ms,
                    updated_ts_ms=now_ms,
                    signal_bar_close_ts_ms=int(signal_bar_close_ts_ms),
                )
                self.store.upsert_intent(rec)
                self.store.record_event(
                    intent.intent_id,
                    "signal_bar_sla_breach",
                    {
                        "bar_lag_sec": str(_bar_lag_sec),
                        "max_signal_bar_lag_sec": str(_sla_hard),
                        "signal_bar_close_ts_ms": int(signal_bar_close_ts_ms),
                        "now_ms": int(now_ms),
                    },
                    ts_ms=now_ms,
                    account_id=self.account_id,
                    strategy_id=intent.strategy_id,
                )
                self.pause(reason="signal_bar_sla_breach_1h")
                await self._notify(
                    "runner_paused",
                    f"{self._mode_tag()} 信号延迟突破 1h SLA ({_bar_lag_sec}s >= {_sla_hard}s)，拒单并暂停账号",
                    {
                        "intent_id": intent.intent_id,
                        "symbol": intent.symbol,
                        "bar_lag_sec": str(_bar_lag_sec),
                        "reason": "signal_bar_sla_breach_1h",
                    },
                    now_ms=now_ms,
                )
                return rec
            if _bar_lag_sec > _sla_warn:
                self.store.record_event(
                    intent.intent_id,
                    "signal_bar_sla_warn",
                    {
                        "bar_lag_sec": str(_bar_lag_sec),
                        "warn_sec": str(_sla_warn),
                        "signal_bar_close_ts_ms": int(signal_bar_close_ts_ms),
                        "now_ms": int(now_ms),
                    },
                    ts_ms=now_ms,
                    account_id=self.account_id,
                    strategy_id=intent.strategy_id,
                )
                await self._notify(
                    "warning",
                    f"{self._mode_tag()} 信号延迟超过 15m 预警线 ({_bar_lag_sec}s > {_sla_warn}s)",
                    {
                        "intent_id": intent.intent_id,
                        "symbol": intent.symbol,
                        "bar_lag_sec": str(_bar_lag_sec),
                    },
                    now_ms=now_ms,
                )
        # 0.5 手动暂停门控
        if self._paused:
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.REJECTED,
                intent=intent,
                dry_run=intent.dry_run,
                suggested_qty="0",
                effective_leverage=str(intent.leverage or Decimal("1")),
                reject_reason="runner_paused",
                created_ts_ms=now_ms,
                updated_ts_ms=now_ms,
            )
            self.store.upsert_intent(rec)
            self.store.record_event(
                intent.intent_id,
                "rejected",
                {"reason": "runner_paused"},
                ts_ms=now_ms,
            )
            await self._notify(
                "signal_rejected",
                "Runner 已暂停，拒绝新意图",
                {
                    "intent_id": intent.intent_id,
                    "symbol": intent.symbol,
                    "direction": str(intent.direction),
                    "reason": "runner_paused",
                },
            )
            return rec

        # 0.6 Module 2 (§3.2.2): 统一 L0/L1/L2 入场门控（绝不递增 consecutive_rejects，防自激递归）
        _target_leg_side = "long" if intent.direction == TradeDirection.LONG else "short"
        _gate_blocked, _gate_reason = self.check_entry_gate(
            intent.symbol,
            intent.strategy_id,
            target_side=_target_leg_side,
            fill_role="ENTRY",
            now_ms=now_ms,
        )
        if _gate_blocked:
            _eff_gate_reason = str(_gate_reason or "audit_blocked")
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.REJECTED,
                intent=intent,
                dry_run=intent.dry_run,
                suggested_qty="0",
                effective_leverage=str(intent.leverage or Decimal("1")),
                reject_reason=_eff_gate_reason,
                created_ts_ms=now_ms,
                updated_ts_ms=now_ms,
            )
            self.store.upsert_intent(rec)
            self.store.record_event(
                intent.intent_id,
                "rejected",
                {"reason": _eff_gate_reason, "gate": "unified_entry_gate"},
                ts_ms=now_ms,
            )
            return rec

        # 1. 过期检查
        if intent.expires_at_ms is not None and now_ms > intent.expires_at_ms:
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.EXPIRED,
                intent=intent,
                dry_run=intent.dry_run,
                suggested_qty="0",
                effective_leverage=str(intent.leverage or Decimal("1")),
                reject_reason="意图已过期",
                created_ts_ms=now_ms,
                updated_ts_ms=now_ms,
            )
            self.store.upsert_intent(rec)
            self.store.record_event(intent.intent_id, "expired", {"ts_ms": now_ms}, ts_ms=now_ms)
            await self._notify(
                "signal_expired",
                "交易意图已过期",
                {"intent_id": intent.intent_id, "symbol": intent.symbol, "reason": "意图已过期"},
            )
            return rec

        # 1.5 封堵 dry_run=True 直接透传真实实盘 AdapterBackend 的高危陷阱
        if intent.dry_run and isinstance(self.backend, AdapterBackend):
            _inner_adapter = getattr(self.backend, "_adapter", None)
            _is_sandbox_backend = bool(getattr(_inner_adapter, "sandbox", False)) or (
                str(getattr(self.backend, "environment", "") or "").strip().lower() == "sandbox"
            )
            if not _is_sandbox_backend:
                _block_reason = "dry_run=True 禁止直接透传真实实盘 AdapterBackend"
                rec = IntentRecord(
                    intent_id=intent.intent_id,
                    status=IntentStatus.REJECTED,
                    intent=intent,
                    dry_run=intent.dry_run,
                    suggested_qty="0",
                    effective_leverage=str(intent.leverage or Decimal("1")),
                    reject_reason=_block_reason,
                    created_ts_ms=now_ms,
                    updated_ts_ms=now_ms,
                )
                self.store.upsert_intent(rec)
                self.store.record_event(
                    intent.intent_id,
                    "dry_run_on_live_backend_blocked",
                    {"reason": _block_reason},
                    ts_ms=now_ms,
                )
                if self.config.shadow_mode:
                    self._write_shadow_audit(
                        {
                            "ts_ms": now_ms,
                            "event": "dry_run_on_live_backend_blocked",
                            "intent_id": intent.intent_id,
                            "account_id": intent.account_id,
                            "strategy_id": intent.strategy_id,
                            "symbol": intent.symbol,
                            "direction": str(intent.direction),
                            "reason": _block_reason,
                        }
                    )
                return rec

        # 2. 实盘四重门控检查（含 v3.2 shadow_mode 绝对拦截 + Paper 模式放行 + JSONL 审计）
        if self._is_paper_mode():
            if not bool(getattr(self.backend, "is_paper_backend", False)):
                raise RuntimeError("shadow_execution='paper' 必须配合 PaperBackend 使用，禁止挂载实盘后端")
            self._write_shadow_audit(
                {
                    "ts_ms": now_ms,
                    "event": "paper_intent_accepted",
                    "intent_id": intent.intent_id,
                    "account_id": intent.account_id,
                    "strategy_id": intent.strategy_id,
                    "symbol": intent.symbol,
                    "direction": str(intent.direction),
                    "entry_price": str(intent.entry_price) if intent.entry_price is not None else str(reference_price),
                    "stop_loss": str(intent.stop_loss),
                    "leverage": str(intent.leverage or Decimal("1")),
                    "shadow_execution": self.config.shadow_execution,
                }
            )
        live_ok, live_err = self._can_run_live(intent)
        if not intent.dry_run and not live_ok:
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.REJECTED,
                intent=intent,
                dry_run=intent.dry_run,
                suggested_qty="0",
                effective_leverage=str(intent.leverage or Decimal("1")),
                reject_reason=live_err,
                created_ts_ms=now_ms,
                updated_ts_ms=now_ms,
            )
            self.store.upsert_intent(rec)
            ev_name = "shadow_mode_intercepted" if self.config.shadow_mode else "rejected"
            self.store.record_event(intent.intent_id, ev_name, {"reason": live_err}, ts_ms=now_ms)
            if self.config.shadow_mode:
                self._write_shadow_audit(
                    {
                        "ts_ms": now_ms,
                        "event": "shadow_mode_intercepted",
                        "intent_id": intent.intent_id,
                        "account_id": intent.account_id,
                        "strategy_id": intent.strategy_id,
                        "symbol": intent.symbol,
                        "direction": str(intent.direction),
                        "entry_price": str(intent.entry_price) if intent.entry_price is not None else str(reference_price),
                        "stop_loss": str(intent.stop_loss),
                        "leverage": str(intent.leverage or Decimal("1")),
                        "reason": live_err,
                    }
                )
            return rec

        # 2.2 策略级单仓互斥（D3）：同一 (account_id, symbol, canonical_strategy_id) 仅允许 1 条非终态意图
        eff_account_id = intent.account_id or self.account_id
        raw_sid = str(getattr(intent, "strategy_id", None) or "").strip()
        if raw_sid:
            from .regime_bridge import canonical_strategy_id

            canon_sid = canonical_strategy_id(raw_sid)
            conflict_iid: Optional[str] = None
            conflict_detail: Optional[str] = None
            list_non_term = getattr(self.store, "list_non_terminal_intents", None)
            if callable(list_non_term):
                for act_rec in list_non_term() or ():
                    if getattr(act_rec, "intent_id", None) == intent.intent_id:
                        continue
                    if bool(getattr(act_rec, "dry_run", True)) != bool(intent.dry_run):
                        continue
                    act_intent = getattr(act_rec, "intent", None)
                    if act_intent is None:
                        continue
                    act_acct = (
                        getattr(act_intent, "account_id", None)
                        or getattr(act_rec, "account_id", None)
                        or "default"
                    )
                    if act_acct != eff_account_id:
                        continue
                    if getattr(act_intent, "symbol", None) != intent.symbol:
                        continue
                    act_raw_sid = str(
                        getattr(act_intent, "strategy_id", None)
                        or getattr(act_rec, "strategy_id", None)
                        or ""
                    ).strip()
                    if act_raw_sid and canonical_strategy_id(act_raw_sid) == canon_sid:
                        conflict_iid = getattr(act_rec, "intent_id", None)
                        conflict_detail = f"strategy_active_intent_exists:{canon_sid}:{conflict_iid}"
                        break
            if conflict_detail is None and self.virtual_ledger is not None:
                vpos = self.virtual_ledger.get_position(canon_sid, symbol=intent.symbol)
                if vpos is not None and vpos.is_open and vpos.intent_id != intent.intent_id:
                    conflict_iid = vpos.intent_id
                    conflict_detail = f"strategy_open_position_exists:{canon_sid}:{conflict_iid or 'open'}"
            if conflict_detail is not None:
                rec = IntentRecord(
                    intent_id=intent.intent_id,
                    status=IntentStatus.REJECTED,
                    intent=intent,
                    dry_run=intent.dry_run,
                    suggested_qty="0",
                    effective_leverage=str(intent.leverage or Decimal("1")),
                    reject_reason=conflict_detail,
                    created_ts_ms=now_ms,
                    updated_ts_ms=now_ms,
                    account_id=eff_account_id,
                    strategy_id=intent.strategy_id,
                )
                self.store.upsert_intent_with_event(
                    rec,
                    "rejected",
                    {
                        "reason": conflict_detail,
                        "stage": "strategy_mutex",
                        "strategy_id": canon_sid,
                        "existing_intent_id": conflict_iid,
                    },
                    ts_ms=now_ms,
                )
                await self._notify(
                    "signal_rejected",
                    f"同策略已有在途意图/持仓，拒绝重复开仓 ({canon_sid})",
                    {
                        "intent_id": intent.intent_id,
                        "existing_intent_id": conflict_iid,
                        "strategy_id": canon_sid,
                        "symbol": intent.symbol,
                        "direction": str(intent.direction),
                        "reason": conflict_detail,
                    },
                    now_ms=now_ms,
                )
                return rec

        # 2.5 实盘后端生命周期初始化与可用保证金/权益查询（P0-08: 实盘 fail-closed）
        avail_margin = available_margin_quote
        resolved_equity = equity_quote
        if live_ok:
            load_markets_fn = getattr(self.backend, "load_markets", None)
            if callable(load_markets_fn):
                await load_markets_fn()
            if avail_margin is None or resolved_equity is None:
                fetch_balance_fn = getattr(self.backend, "fetch_balance", None)
                bal_err: Optional[str] = None
                bal_exc: Optional[BaseException] = None
                if not callable(fetch_balance_fn):
                    bal_err = "实盘后端未实现 fetch_balance，拒绝开仓 (fail-closed)"
                else:
                    _, quote_ccy = split_symbol(intent.symbol)
                    quote_ccy = quote_ccy or "USDT"
                    try:
                        balances = await fetch_balance_fn(quote_ccy)
                        bal = None
                        if isinstance(balances, Mapping):
                            bal = balances.get(quote_ccy) or balances.get(quote_ccy.upper())
                        if bal is None:
                            bal_err = f"实盘余额响应缺少计价币种 {quote_ccy}"
                        else:
                            if avail_margin is None:
                                avail_margin = bal.free
                            if resolved_equity is None:
                                tot = getattr(bal, "total", None)
                                resolved_equity = tot if (tot is not None and tot > ZERO) else bal.free
                    except Exception as exc:  # noqa: BLE001
                        bal_exc = exc
                        bal_err = f"实盘余额查询失败: {exc}"
                if bal_err is not None or resolved_equity is None or resolved_equity <= ZERO:
                    reason_msg = bal_err or f"实盘账户权益无效 ({resolved_equity})，拒绝开仓 (fail-closed)"
                    self._record_api_error("submit_fetch_balance", reason_msg, exc=bal_exc)
                    rec = IntentRecord(
                        intent_id=intent.intent_id,
                        status=IntentStatus.REJECTED,
                        intent=intent,
                        dry_run=intent.dry_run,
                        suggested_qty="0",
                        effective_leverage=str(intent.leverage or Decimal("1")),
                        reject_reason=reason_msg,
                        created_ts_ms=now_ms,
                        updated_ts_ms=now_ms,
                    )
                    self.store.upsert_intent_with_event(
                        rec, "rejected", {"reason": reason_msg, "stage": "fetch_balance"}, ts_ms=now_ms
                    )
                    await self._notify(
                        "signal_rejected",
                        "实盘余额校验失败，拒绝开仓",
                        {
                            "intent_id": intent.intent_id,
                            "symbol": intent.symbol,
                            "direction": str(intent.direction),
                            "reason": reason_msg,
                        },
                    )
                    return rec
            elif resolved_equity <= ZERO:
                reason_msg = f"实盘账户权益无效 ({resolved_equity})，拒绝开仓 (fail-closed)"
                self._record_api_error("submit_fetch_balance", reason_msg, exc=None)
                rec = IntentRecord(
                    intent_id=intent.intent_id,
                    status=IntentStatus.REJECTED,
                    intent=intent,
                    dry_run=intent.dry_run,
                    suggested_qty="0",
                    effective_leverage=str(intent.leverage or Decimal("1")),
                    reject_reason=reason_msg,
                    created_ts_ms=now_ms,
                    updated_ts_ms=now_ms,
                )
                self.store.upsert_intent_with_event(
                    rec, "rejected", {"reason": reason_msg, "stage": "fetch_balance"}, ts_ms=now_ms
                )
                return rec

        # 3. 风控与宏观/开盘护栏预检（含 P2-04 按 account_id 隔离 + 组合级风控）
        eff_account_id = intent.account_id or self.account_id
        if self.portfolio_risk_guard is not None:
            total_open = self.store.active_count(dry_run=intent.dry_run)
            total_pnl = self.store.total_realized_pnl(
                since_ts_ms=day_start_utc_ms(now_ms),
                dry_run=intent.dry_run,
            )
            port_res = self.portfolio_risk_guard.validate(
                total_open_positions=total_open,
                total_daily_realized_pnl=total_pnl,
            )
            if not port_res.approved:
                reason_str = "; ".join(port_res.reasons)
                rec = IntentRecord(
                    intent_id=intent.intent_id,
                    status=IntentStatus.REJECTED,
                    intent=intent,
                    dry_run=intent.dry_run,
                    suggested_qty="0",
                    effective_leverage=str(intent.leverage or Decimal("1")),
                    reject_reason=reason_str,
                    created_ts_ms=now_ms,
                    updated_ts_ms=now_ms,
                    account_id=eff_account_id,
                    strategy_id=intent.strategy_id,
                )
                self.store.upsert_intent_with_event(
                    rec,
                    "rejected",
                    {"reasons": port_res.reasons, "stage": "portfolio_risk"},
                    ts_ms=now_ms,
                )
                return rec

        pnl = (
            daily_realized_pnl
            if daily_realized_pnl is not None
            else self.daily_realized_pnl(now_ms, dry_run=intent.dry_run, account_id=eff_account_id)
        )
        open_cnt = (
            open_positions_count
            if open_positions_count is not None
            else self.store.active_count(dry_run=intent.dry_run, account_id=eff_account_id)
        )
        if reference_price is not None and reference_price > ZERO:
            self._last_mark_prices[intent.symbol] = reference_price

        # v4.0 P0-2: Resolve AssetProfile, active symbols, and cross-symbol gross notionals (Fail-Closed)
        def _resolve_profile_for_symbol(sym_key: str) -> Optional[Any]:
            prof_local = self.asset_profiles.get(sym_key)
            if prof_local is not None:
                return prof_local
            reg_ref = self.asset_profile_registry
            if reg_ref is None:
                from .asset_profile import AssetProfileRegistry

                reg_ref = AssetProfileRegistry()
            try:
                return reg_ref.resolve(sym_key)
            except Exception:  # noqa: BLE001
                return None

        resolved_profile = self.asset_profiles.get(intent.symbol)
        if resolved_profile is None and self.asset_profile_registry is not None:
            try:
                resolved_profile = self.asset_profile_registry.resolve(intent.symbol)
            except Exception:  # noqa: BLE001
                resolved_profile = None
        if resolved_profile is None and getattr(self.policy, "correlated_group_max_leverage", None) is not None:
            resolved_profile = _resolve_profile_for_symbol(intent.symbol)

        active_syms_set: Set[str] = set()
        _active_statuses = (IntentStatus.ENTERING, IntentStatus.ACTIVE, IntentStatus.CLOSING)
        if hasattr(self.store, "list_non_terminal_intents"):
            try:
                for act_rec in self.store.list_non_terminal_intents(
                    dry_run=intent.dry_run, account_id=eff_account_id
                ):
                    if getattr(act_rec, "intent_id", None) == intent.intent_id:
                        continue
                    if getattr(act_rec, "status", None) not in _active_statuses:
                        continue
                    sym_a = getattr(act_rec, "symbol", None) or getattr(
                        getattr(act_rec, "intent", None), "symbol", None
                    )
                    if sym_a:
                        active_syms_set.add(str(sym_a))
            except Exception:  # noqa: BLE001
                pass

        acct_gross_notional: Optional[Decimal] = None
        sym_gross_notional: Optional[Decimal] = None
        grp_gross_notional: Optional[Decimal] = None
        needs_notional_check = any(
            getattr(self.policy, f, None) is not None
            for f in (
                "max_account_gross_leverage",
                "max_symbol_gross_leverage",
                "correlated_group_max_leverage",
            )
        )
        if needs_notional_check:
            if self.virtual_ledger is not None and hasattr(self.virtual_ledger, "gross_notional_by_symbol"):
                mark_map: Dict[str, Decimal] = dict(self._last_mark_prices)
                if reference_price is not None and reference_price > ZERO:
                    mark_map[intent.symbol] = reference_price
                vl_active_syms = (
                    self.virtual_ledger.active_symbols()
                    if hasattr(self.virtual_ledger, "active_symbols")
                    else ()
                )
                for asym in vl_active_syms:
                    if asym not in mark_map and (self._public_ws_pool is not None or hasattr(self.backend, "fetch_ticker")):
                        try:
                            tk = await self._fetch_ticker_prefer_ws(asym)
                            px = getattr(tk, "last", None) or getattr(tk, "mark_price", None)
                            if px is not None and Decimal(str(px)) > ZERO:
                                mark_map[asym] = Decimal(str(px))
                                self._last_mark_prices[asym] = mark_map[asym]
                        except Exception:  # noqa: BLE001
                            pass
                by_sym = self.virtual_ledger.gross_notional_by_symbol(mark_map, strict=True)
                if by_sym is not None:
                    acct_gross_notional = sum(by_sym.values(), ZERO)
                    sym_gross_notional = by_sym.get(intent.symbol, ZERO)
                    corr_grp = (
                        getattr(resolved_profile, "correlation_group", None)
                        if resolved_profile is not None
                        else None
                    )
                    if corr_grp:
                        grp_total = ZERO
                        for s_k, s_val in by_sym.items():
                            s_prof = _resolve_profile_for_symbol(s_k)
                            if s_prof is not None and getattr(s_prof, "correlation_group", None) == corr_grp:
                                grp_total += s_val
                        grp_gross_notional = grp_total
            elif hasattr(self.backend, "fetch_positions"):
                try:
                    ex_positions = await self.get_positions_snapshot(now_ms=now_ms)
                    if ex_positions is None:
                        raise RuntimeError("position_snapshot_unavailable")
                    by_sym_ex: Dict[str, Decimal] = {}
                    for ep in ex_positions or ():
                        ct = abs(Decimal(str(getattr(ep, "contracts", 0) or 0)))
                        if ct <= ZERO:
                            continue
                        px = (
                            getattr(ep, "mark_price", None)
                            or getattr(ep, "entry_price", None)
                            or self._last_mark_prices.get(ep.symbol)
                        )
                        if px is None or Decimal(str(px)) <= ZERO:
                            by_sym_ex = None  # type: ignore[assignment]
                            break
                        raw_cs = getattr(ep, "contract_size", None)
                        cs_val = Decimal(str(raw_cs)) if raw_cs is not None and Decimal(str(raw_cs)) > ZERO else Decimal("1")
                        by_sym_ex[ep.symbol] = by_sym_ex.get(ep.symbol, ZERO) + ct * Decimal(str(px)) * cs_val
                    if by_sym_ex is not None:
                        acct_gross_notional = sum(by_sym_ex.values(), ZERO)
                        sym_gross_notional = by_sym_ex.get(intent.symbol, ZERO)
                        corr_grp = (
                            getattr(resolved_profile, "correlation_group", None)
                            if resolved_profile is not None
                            else None
                        )
                        if corr_grp:
                            grp_total = ZERO
                            for s_k, s_val in by_sym_ex.items():
                                s_prof = _resolve_profile_for_symbol(s_k)
                                if s_prof is not None and getattr(s_prof, "correlation_group", None) == corr_grp:
                                    grp_total += s_val
                            grp_gross_notional = grp_total
                except Exception:  # noqa: BLE001
                    # Keep None -> RiskGuard enforces strict Fail-Closed when open_cnt > 0
                    pass

        resolved_unrealized_pnl: Optional[Decimal] = (
            Decimal(str(daily_unrealized_pnl))
            if daily_unrealized_pnl is not None
            else None
        )
        if resolved_unrealized_pnl is None:
            if open_cnt <= 0:
                resolved_unrealized_pnl = ZERO
            elif hasattr(self.backend, "fetch_positions"):
                try:
                    _upnl_positions = await self.get_positions_snapshot(now_ms=now_ms)
                    if _upnl_positions is not None:
                        _upnl_sum = ZERO
                        for _up in _upnl_positions:
                            _u_raw = getattr(_up, "unrealized_pnl", None)
                            if _u_raw is not None:
                                _upnl_sum += Decimal(str(_u_raw))
                        resolved_unrealized_pnl = _upnl_sum
                except Exception:  # noqa: BLE001
                    resolved_unrealized_pnl = None
            if resolved_unrealized_pnl is None and hasattr(self.backend, "fetch_margin_info"):
                try:
                    _minfo = await self.backend.fetch_margin_info(intent.symbol)
                    _u_m = getattr(_minfo, "unrealized_pnl", None)
                    if _u_m is not None:
                        resolved_unrealized_pnl = Decimal(str(_u_m))
                except Exception:  # noqa: BLE001
                    resolved_unrealized_pnl = None

        ctx = _build_risk_check_context(
            daily_realized_pnl=pnl,
            open_positions_count=open_cnt,
            market_precision=precision,
            reference_price=reference_price,
            ts_ms=now_ms,
            available_margin_quote=avail_margin,
            equity_quote=resolved_equity if resolved_equity is not None else avail_margin,
            account_equity_quote=account_equity_quote,
            allocated_equity_quote=equity_quote,
            active_symbols_for_account=frozenset(active_syms_set),
            hedge_mode=self.hedge_mode,
            allow_virtual_subledger_concurrency=bool(
                self.allow_virtual_subledger_concurrency
                or self.virtual_ledger is not None
                or (
                    intent.dry_run
                    and isinstance(self.backend, DryRunBackend)
                    and eff_account_id == "default"
                    and not self.policy.allow_live
                    and not needs_notional_check
                )
            ),
            account_gross_notional_quote=acct_gross_notional,
            symbol_gross_notional_quote=sym_gross_notional,
            group_gross_notional_quote=grp_gross_notional,
            asset_profile=resolved_profile,
            daily_unrealized_pnl=resolved_unrealized_pnl,
            has_open_positions=open_cnt > 0,
        )
        _risk_intent = (
            replace(intent, dry_run=True)
            if (self._is_paper_mode() and not intent.dry_run)
            else intent
        )
        risk_res = self.risk_guard.validate(_risk_intent, ctx)
        if not risk_res.approved:
            reason_str = "; ".join(risk_res.reasons)
            rec = IntentRecord(
                intent_id=intent.intent_id,
                status=IntentStatus.REJECTED,
                intent=intent,
                dry_run=intent.dry_run,
                suggested_qty="0",
                effective_leverage=str(risk_res.effective_leverage),
                reject_reason=reason_str,
                created_ts_ms=now_ms,
                updated_ts_ms=now_ms,
            )
            self.store.upsert_intent(rec)
            self.store.record_event(
                intent.intent_id,
                "rejected",
                {"reasons": risk_res.reasons},
                ts_ms=now_ms,
            )
            await self._notify(
                "signal_rejected",
                "风控预检拒绝意图",
                {
                    "intent_id": intent.intent_id,
                    "symbol": intent.symbol,
                    "direction": str(intent.direction),
                    "reason": reason_str,
                },
            )
            return rec

        if live_ok:
            prepare_margin_fn = getattr(self.backend, "prepare_margin", None)
            if callable(prepare_margin_fn):
                lev_int = max(
                    1,
                    int(risk_res.effective_leverage.to_integral_value(rounding=ROUND_CEILING)),
                )
                await prepare_margin_fn(intent.symbol, intent.market_type, lev_int)

        # 4. 生成执行计划并预持久化意图，随后逐笔增量落库
        slices = (
            self.config.dca_slices
            if intent.execution_mode == ExecutionMode.DCA
            else self.config.twap_slices
        )
        plan = build_execution_plan(
            intent,
            risk_res,
            precision,
            slices=slices,
            stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
            client_id_prefix=self.client_id_prefix,
            hedge_mode=self.hedge_mode,
        )

        planned_cids: Dict[str, Any] = {
            "entry_cids": [o.client_id for o in plan.entry_orders if o.client_id],
            "sl_cid": plan.stop_loss_order.client_id,
            "tp_cids": [o.client_id for o in plan.take_profit_orders if o.client_id],
        }
        rec = IntentRecord(
            intent_id=intent.intent_id,
            status=IntentStatus.ENTERING,
            intent=intent,
            dry_run=intent.dry_run,
            suggested_qty=str(plan.total_qty),
            effective_leverage=str(plan.effective_leverage),
            entry_order_id=None,
            entry_order_ids=[],
            stop_order_id=None,
            tp_order_ids=[],
            client_order_ids=planned_cids,
            filled_qty="0",
            avg_entry_price=None,
            created_ts_ms=now_ms,
            updated_ts_ms=now_ms,
            signal_bar_close_ts_ms=int(signal_bar_close_ts_ms or 0),
        )
        # P0-07: 落库先于发单（单事务原子写入 client_id 与计划事件）
        self.store.upsert_intent_with_event(
            rec,
            "plan_persisted",
            {
                "suggested_qty": str(plan.total_qty),
                "effective_leverage": str(plan.effective_leverage),
                "us_open_capped": plan.us_open_capped,
                "client_order_ids": planned_cids,
            },
            ts_ms=now_ms,
        )

        entry_ids: List[str] = []
        open_entry_ids: List[str] = []
        actual_entry_cids: List[str] = []
        deferred_reasons: List[str] = []
        filled_qty = ZERO
        filled_notional = ZERO
        tp_ids: List[str] = []
        sl_order_id: Optional[str] = None

        # P0-4 & P1-1：仅在追单白名单模式且开启追单时允许首单 0 挂单延迟入场；
        # 否则仅在 chase_fallback_to_taker=True 时允许首单受控限价兜底，越界仍绝不吃单。
        can_defer_to_chase = bool(
            self.config.chase_enabled
            and self.config.chase_max_reprices > 0
            and intent.execution_mode in (ExecutionMode.BRACKET, ExecutionMode.TWAP_CHASE)
        )
        allow_taker_on_first = bool(
            self.config.chase_fallback_to_taker and not can_defer_to_chase
        )
        maker_exec = self._get_maker_executor()
        entry_reconcile_required = False

        try:
            for ord_req in plan.entry_orders:
                _t0_entry = time.perf_counter()
                outcome = await maker_exec.place_entry_order(
                    ord_req,
                    intent=intent,
                    precision=precision,
                    attempt_seq=1,
                    allow_immediate_reprice=True,
                    allow_taker_fallback=allow_taker_on_first,
                )
                _entry_latency_ms = (time.perf_counter() - _t0_entry) * 1000.0
                self._observe_order_latency(_entry_latency_ms)
                if outcome.status == MakerPlaceStatus.RECONCILIATION_REQUIRED:
                    self._set_status(rec, IntentStatus.ACTIVE if filled_qty > ZERO else IntentStatus.ENTERING)
                    if rec.status == IntentStatus.ACTIVE and rec.activated_ts_ms is None:
                        rec.activated_ts_ms = now_ms
                    self._record_entry_reconciliation_required(
                        rec, outcome, now_ms=now_ms, stage="submit_intent"
                    )
                    entry_reconcile_required = True
                    break
                if outcome.status == MakerPlaceStatus.FATAL_ERROR:
                    if outcome.error is not None:
                        raise outcome.error
                    raise RuntimeError(outcome.reason or "entry_order_place_failed")
                if outcome.status in (
                    MakerPlaceStatus.POST_ONLY_REJECTED,
                    MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS,
                ):
                    deferred_reasons.append(outcome.reason or outcome.status.value)
                    continue
                res = outcome.order
                if res is None:
                    raise RuntimeError("maker_executor_missing_order_result")
                if outcome.repriced:
                    self.store.record_event(
                        intent.intent_id,
                        "entry_post_only_repriced",
                        {
                            "old_price": str(ord_req.price),
                            "new_price": str(outcome.used_price),
                            "order_id": res.id,
                        },
                        ts_ms=now_ms,
                    )
                if outcome.fallback_taker:
                    self.store.record_event(
                        intent.intent_id,
                        "entry_post_only_fallback_taker",
                        {"price": str(outcome.used_price), "order_id": res.id},
                        ts_ms=now_ms,
                    )
                if outcome.used_client_id:
                    actual_entry_cids.append(outcome.used_client_id)
                if res.id:
                    entry_ids.append(res.id)
                    if res.status == OrderStatus.OPEN or not res.is_terminal:
                        open_entry_ids.append(res.id)
                if res.filled > ZERO:
                    px = res.avg_price or res.price or outcome.used_price or ord_req.price
                    filled_qty += res.filled
                    if px is not None:
                        filled_notional += res.filled * px
                avg_px: Optional[Decimal] = (
                    (filled_notional / filled_qty)
                    if filled_qty > ZERO and filled_notional > ZERO
                    else None
                )
                rec.sync_entry_order_ids(entry_ids)
                if isinstance(rec.client_order_ids, dict):
                    rec.client_order_ids["entry_cids"] = list(actual_entry_cids)
                rec.filled_qty = str(filled_qty)
                rec.avg_entry_price = str(avg_px) if avg_px is not None else None
                self._set_status(rec, IntentStatus.ACTIVE if filled_qty > ZERO else IntentStatus.ENTERING)
                if rec.status == IntentStatus.ACTIVE and rec.activated_ts_ms is None:
                    rec.activated_ts_ms = now_ms
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent(rec)
                if res.filled > ZERO:
                    await self._record_telemetry_fill(
                        rec,
                        res,
                        fill_role="ENTRY",
                        ref_price=intent.entry_price or reference_price or ord_req.price,
                        ts_ms=now_ms,
                        contract_size=precision.contract_size or ONE,
                        order_latency_ms=_entry_latency_ms,
                        chase_attempts=0,
                        extra={
                            "path": "submit_intent",
                            "repriced": bool(outcome.repriced),
                            "fallback_taker": bool(outcome.fallback_taker),
                        },
                    )
                if rec.status == IntentStatus.ACTIVE:
                    await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)

            if entry_reconcile_required and filled_qty <= ZERO:
                return rec
            if deferred_reasons and not entry_ids and filled_qty <= ZERO:
                rec.sync_entry_order_ids([])
                if isinstance(rec.client_order_ids, dict):
                    rec.client_order_ids["entry_cids"] = []
                if can_defer_to_chase:
                    # 首单即追单 Attempt #1：安全滞留 ENTERING (entry_order_id=None) 等待追单循环接手
                    self._set_status(rec, IntentStatus.ENTERING)
                    self._chase_counts[intent.intent_id] = 1
                    self._last_chase_ts_ms[intent.intent_id] = now_ms
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    self.store.record_event(
                        intent.intent_id,
                        "entry_post_only_deferred",
                        {
                            "chase_seq": 1,
                            "reason": deferred_reasons[-1],
                            "reasons": list(deferred_reasons),
                        },
                        ts_ms=now_ms,
                    )
                else:
                    # P0-4 & P1-1：不支持追单（含 DCA / chase_enabled=False / chase_max_reprices==0）时安静收敛
                    self._set_status(rec, IntentStatus.CLOSED)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    self.store.record_event(
                        intent.intent_id,
                        "entries_terminated_unfilled",
                        {
                            "entry_order_ids": [],
                            "reason": deferred_reasons[-1],
                            "reasons": list(deferred_reasons),
                        },
                        ts_ms=now_ms,
                    )
                    self._cleanup_terminal_intent_state(intent.intent_id)
                    await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=False)
            elif deferred_reasons and entry_ids:
                # 多腿中部分腿挂单成功、部分腿被拒：保留已挂单，不回滚，仅记录审计事件
                self.store.record_event(
                    intent.intent_id,
                    "entry_post_only_deferred",
                    {
                        "chase_seq": 1,
                        "partial_placed_ids": list(entry_ids),
                        "reason": deferred_reasons[-1],
                        "reasons": list(deferred_reasons),
                    },
                    ts_ms=now_ms,
                )

            # 仅在已有实际成交持仓 (filled_qty > 0) 时挂载 reduce_only 止损/止盈单，
            # 避免 0 持仓下发 reduceOnly=True 被 Binance -2022 拒绝。
            if filled_qty > ZERO:
                self._reset_strategy_rejection_on_fill(
                    intent.symbol,
                    intent.strategy_id,
                    "ENTRY",
                    filled_qty=filled_qty,
                    now_ms=now_ms,
                )
                sl_req = _build_sl_order(
                    intent,
                    filled_qty,
                    risk_res.quantized_stop_loss,
                    precision,
                    stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                    client_id_prefix=self.client_id_prefix,
                    hedge_mode=self.hedge_mode,
                )
                tp_reqs = (
                    []
                    if entry_reconcile_required
                    else _build_tp_orders(
                        intent, filled_qty, precision, client_id_prefix=self.client_id_prefix,
                        hedge_mode=self.hedge_mode,
                    )
                )
                # AUD-RN-P0-02: 下发 SL/TP 前持久化 client_id，确保中途崩溃后可凭 cid 反查认领
                if isinstance(rec.client_order_ids, dict):
                    if sl_req.client_id:
                        rec.client_order_ids["sl_cid"] = sl_req.client_id
                    if tp_reqs:
                        rec.client_order_ids["tp_cids"] = [
                            t.client_id for t in tp_reqs if t.client_id
                        ]
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)

                if sl_req.qty > ZERO:
                    sl_res, _ = await self._place_order_timed(sl_req)
                    _ensure_sl_order_accepted(sl_res)
                    sl_order_id = sl_res.id
                    rec.stop_order_id = sl_res.id
                    rec.sl_covered_qty = str(sl_req.qty)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)

                # 先同步虚拟账本，避免后续 TP 下单异常时遗漏持仓
                await self._sync_virtual_ledger_open(
                    rec,
                    open_qty=filled_qty,
                    entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else intent.entry_price,
                    ts_ms=now_ms,
                )

                for tp_req in tp_reqs:
                    tp_res, _ = await self._place_order_timed(tp_req)
                    if tp_res.id:
                        tp_ids.append(tp_res.id)
                        rec.tp_order_ids = list(tp_ids)
                        rec.updated_ts_ms = now_ms
                        self.store.upsert_intent(rec)

                if tp_ids:
                    await self._sync_virtual_ledger_open(
                        rec,
                        open_qty=filled_qty,
                        entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else intent.entry_price,
                        ts_ms=now_ms,
                    )
        except Exception as exc:
            if isinstance(
                exc,
                (
                    GridAuthError,
                    GridRateLimitError,
                    GridNetworkTimeoutError,
                    GridOrderRejected,
                    GridTemporaryNetworkError,
                ),
            ):
                self._record_api_error("submit_intent", str(exc), exc=exc)
            if isinstance(exc, GridOrderRejected) and not is_post_only_rejection(exc):
                self._record_strategy_rejection(
                    intent.symbol,
                    intent.strategy_id,
                    "ENTRY",
                    exc=exc,
                    now_ms=now_ms,
                )
            self.store.record_event(
                intent.intent_id,
                "submit_interrupted",
                {
                    "error": str(exc),
                    "entry_order_id": rec.entry_order_id,
                    "stop_order_id": rec.stop_order_id,
                    "tp_order_ids": list(rec.tp_order_ids),
                    "filled_qty": rec.filled_qty,
                },
                ts_ms=now_ms,
            )
            # 回滚：撤销已挂出的未成交入场单与止盈单
            rollback_cancel_failed = False
            for oid in open_entry_ids:
                try:
                    await self.backend.cancel_order(oid, intent.symbol)
                except Exception as cancel_exc:
                    rollback_cancel_failed = True
                    self.store.record_event(
                        intent.intent_id,
                        "rollback_cancel_failed",
                        {"order_id": oid, "role": "entry", "error": str(cancel_exc)},
                        ts_ms=now_ms,
                    )
            for tp_id in tp_ids:
                try:
                    await self.backend.cancel_order(tp_id, intent.symbol)
                except Exception as cancel_exc:
                    rollback_cancel_failed = True
                    self.store.record_event(
                        intent.intent_id,
                        "rollback_cancel_failed",
                        {"order_id": tp_id, "role": "take_profit", "error": str(cancel_exc)},
                        ts_ms=now_ms,
                    )
            _exc_payload = getattr(exc, "payload", None)
            _exc_outcome_unknown = isinstance(_exc_payload, Mapping) and bool(
                _exc_payload.get("outcome_unknown")
            )
            is_timeout_err = (
                isinstance(exc, (GridNetworkTimeoutError, TimeoutError, asyncio.TimeoutError))
                or _exc_outcome_unknown
                or (
                    "timeout" in type(exc).__name__.lower()
                    or "timed out" in str(exc).lower()
                    or "timeout" in str(exc).lower()
                )
            )
            if filled_qty <= ZERO and not rollback_cancel_failed and not is_timeout_err:
                self._set_status(rec, IntentStatus.REJECTED)
                rec.reject_reason = f"submit_rolled_back: {exc}"
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent_with_event(
                    rec,
                    "submit_rolled_back",
                    {"error": str(exc)},
                    ts_ms=now_ms,
                )
                self._cleanup_terminal_intent_state(intent.intent_id)
            # 若已有成交持仓但未挂载止损，尝试紧急 reduce-only 市价平仓（支持 place_order 回退）或记录严重告警
            if filled_qty > ZERO and rec.stop_order_id is None:
                close_fn = getattr(self.backend, "close_position_market", None)
                place_fn = None if rec.dry_run else getattr(self.backend, "place_order", None)
                if callable(close_fn) or callable(place_fn):
                    exit_side = Side.SELL if intent.direction == TradeDirection.LONG else Side.BUY
                    em_close_cid = self._next_close_client_id(rec, "emergency_close")
                    try:
                        _t0_em = time.perf_counter()
                        if callable(close_fn):
                            close_res = await self._call_close_position_market(
                                close_fn,
                                intent,
                                exit_side,
                                filled_qty,
                                client_id=em_close_cid,
                            )
                        else:
                            close_res = await self.backend.place_order(
                                PlannedOrder(
                                    role="emergency_close",
                                    symbol=intent.symbol,
                                    side=exit_side,
                                    order_type="market",
                                    qty=filled_qty,
                                    price=None,
                                    reduce_only=True,
                                    margin=intent.market_type.is_margin,
                                    client_id=em_close_cid,
                                    position_side=self._effective_position_side(intent),
                                )
                            )
                        _em_latency_ms = (time.perf_counter() - _t0_em) * 1000.0
                        self._observe_order_latency(_em_latency_ms)
                        close_res = await self._resolve_exit_fill(close_res, intent.symbol)
                        em_realized = self._calc_realized_pnl(
                            intent.direction,
                            rec.avg_entry_price,
                            [close_res],
                            precision.contract_size or ONE,
                        )
                        rec.realized_pnl = str(em_realized)
                        em_fully_closed = (
                            close_res.status == OrderStatus.CLOSED
                            and close_res.filled >= filled_qty - precision.amount_step
                        )
                        if em_fully_closed:
                            self._set_status(rec, IntentStatus.CLOSED)
                            rec.closed_qty = str(filled_qty)
                            rec.updated_ts_ms = now_ms
                            self.store.upsert_intent(rec)
                            self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
                        else:
                            rec.closed_qty = str(min(filled_qty, close_res.filled))
                            rec.updated_ts_ms = now_ms
                            self.store.upsert_intent(rec)
                            rem_after_em = max(ZERO, filled_qty - close_res.filled)
                            if rem_after_em > ZERO:
                                await self._sync_virtual_ledger_open(
                                    rec,
                                    open_qty=rem_after_em,
                                    entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else intent.entry_price,
                                    ts_ms=now_ms,
                                )
                        await self._record_telemetry_fill(
                            rec,
                            close_res,
                            fill_role="EMERGENCY_CLOSE",
                            ref_price=(
                                reference_price
                                or (Decimal(rec.avg_entry_price) if rec.avg_entry_price else None)
                                or intent.entry_price
                            ),
                            ts_ms=now_ms,
                            contract_size=precision.contract_size or ONE,
                            realized_pnl_gross=em_realized,
                            order_latency_ms=_em_latency_ms,
                            extra={"path": "submit_interrupted_emergency_close"},
                        )
                        await self._notify_audit_trade_closed(rec, realized_pnl=em_realized, ts_ms=now_ms)
                        self.store.record_event(
                            intent.intent_id,
                            "emergency_close_executed",
                            {
                                "order_id": close_res.id,
                                "qty": str(filled_qty),
                                "realized_pnl": rec.realized_pnl,
                            },
                            ts_ms=now_ms,
                        )
                    except Exception as close_exc:
                        self.store.record_event(
                            intent.intent_id,
                            "critical_unprotected_position",
                            {
                                "filled_qty": str(filled_qty),
                                "error": str(close_exc),
                                "reason": "emergency_close_failed",
                            },
                            ts_ms=now_ms,
                        )
                else:
                    self.store.record_event(
                        intent.intent_id,
                        "critical_unprotected_position",
                        {
                            "filled_qty": str(filled_qty),
                            "reason": "stop_loss_placement_failed_no_market_close",
                        },
                        ts_ms=now_ms,
                    )
            await self._notify(
                "error",
                "意图下单中断/异常",
                {
                    "intent_id": intent.intent_id,
                    "symbol": intent.symbol,
                    "filled_qty": rec.filled_qty,
                    "error": str(exc),
                },
            )
            raise

        self.store.record_event(
            intent.intent_id,
            "submitted",
            {
                "status": str(rec.status),
                "dry_run": intent.dry_run,
                "us_open_capped": plan.us_open_capped,
                "effective_leverage": str(plan.effective_leverage),
                "stop_order_id": sl_order_id,
                "tp_order_ids": tp_ids,
                "waiting_for_fill": filled_qty <= ZERO,
            },
            ts_ms=now_ms,
        )
        tp_summary = [
            {"price": str(tp.price), "ratio": str(tp.ratio)}
            for tp in intent.take_profits
        ]
        await self._notify(
            "entry_filled" if filled_qty > ZERO else "signal_approved",
            "入场已成交并挂载止盈止损" if filled_qty > ZERO else "信号已批准并挂出限价入场单",
            {
                "intent_id": intent.intent_id,
                "symbol": intent.symbol,
                "direction": str(intent.direction),
                "execution_mode": str(intent.execution_mode),
                "dry_run": intent.dry_run,
                "status": str(rec.status),
                "reference_price": str(reference_price),
                "entry_price": str(intent.entry_price) if intent.entry_price is not None else None,
                "avg_entry_price": rec.avg_entry_price,
                "suggested_qty": rec.suggested_qty,
                "filled_qty": rec.filled_qty,
                "effective_leverage": rec.effective_leverage,
                "stop_loss": str(risk_res.quantized_stop_loss),
                "take_profits": tp_summary,
                "stop_order_id": sl_order_id,
                "tp_order_ids": tp_ids,
            },
        )
        return rec

    async def _resolve_exit_fill(
        self,
        order: OrderResult,
        symbol: str,
        *,
        attempts: int = 3,
        delay_sec: float = 0.2,
    ) -> OrderResult:
        """补齐平仓单的真实成交均价。

        Binance 市价单首次返回的 ``avgPrice`` 常为 0，若直接用它计算已实现盈亏会得到 0，
        进而让 ``max_daily_loss_quote`` 日内熔断低估亏损。此处对已成交但缺价的单子
        重新拉取快照，取不到时保留原值由调用方兜底。
        """
        if order.filled <= ZERO:
            return order
        if order.avg_price is not None and order.avg_price > ZERO:
            return order
        for _ in range(max(1, attempts)):
            try:
                fresh = await self.backend.fetch_order(order.id, symbol)
            except Exception:  # noqa: BLE001
                break
            if fresh.filled > ZERO and fresh.avg_price is not None and fresh.avg_price > ZERO:
                return fresh
            await asyncio.sleep(delay_sec)
        return order

    @staticmethod
    def _calc_realized_pnl(
        direction: TradeDirection,
        avg_entry_price: Optional[str],
        exit_orders: List[OrderResult],
        contract_size: Decimal = ONE,
    ) -> Decimal:
        """按成交明细计算已实现盈亏。

        ``contract_size`` —— 合约标的的数量单位是「张」，必须乘面值才是币数
        （审计 P0-4）。现货/线性合约面值为 1。
        """
        if avg_entry_price is None:
            return ZERO
        entry_px = Decimal(avg_entry_price)
        sign = ONE if direction == TradeDirection.LONG else -ONE
        pnl = ZERO
        for ord_res in exit_orders:
            if ord_res.filled > ZERO:
                exit_px = ord_res.avg_price or ord_res.price
                if exit_px is not None:
                    pnl += (exit_px - entry_px) * ord_res.filled * sign * contract_size
        return pnl

    async def _emergency_close_unprotected(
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
        if qty <= ZERO:
            return None
        close_fn = getattr(self.backend, "close_position_market", None)
        if not callable(close_fn):
            self.store.record_event(
                rec.intent_id,
                "critical_unprotected_position",
                {
                    "filled_qty": str(qty),
                    "reason": f"{reason}:no_market_close_backend",
                    "error": error,
                },
                ts_ms=now_ms,
            )
            await self._notify(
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
        em_close_cid = self._next_close_client_id(rec, "emergency_close")
        try:
            _t0_em_u = time.perf_counter()
            close_res = await self._call_close_position_market(
                close_fn,
                rec.intent,
                exit_side,
                qty,
                client_id=em_close_cid,
            )
            _em_u_latency_ms = (time.perf_counter() - _t0_em_u) * 1000.0
            self._observe_order_latency(_em_u_latency_ms)
            close_res = await self._resolve_exit_fill(close_res, rec.intent.symbol)
        except Exception as close_exc:
            self._record_api_error("emergency_close_market", str(close_exc), exc=close_exc)
            self.store.record_event(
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
            await self._notify(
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

        em_unprot_realized = self._calc_realized_pnl(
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
            self._cached_precision_by_symbol.get(rec.intent.symbol)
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
                _em_leg_gross = self._calc_realized_pnl(
                    rec.intent.direction, rec.avg_entry_price, [close_res], contract_size
                )
                await self._record_telemetry_fill(
                    rec,
                    close_res,
                    fill_role="EMERGENCY_CLOSE",
                    ref_price=(
                        close_res.price
                        or self._last_mark_prices.get(rec.intent.symbol)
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
                await self._sync_virtual_ledger_open(
                    rec,
                    open_qty=rem_open_qty,
                    entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.entry_price,
                    ts_ms=now_ms,
                )
            self.store.upsert_intent_with_event(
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
                    await self.backend.cancel_order(_e_oid, rec.intent.symbol)
                except Exception as _ce:  # noqa: BLE001
                    self.store.record_event(
                        rec.intent_id,
                        "close_cancel_failed",
                        {"order_id": _e_oid, "role": "entry", "reason": reason, "error": str(_ce)},
                        ts_ms=now_ms,
                    )
            return rec

        self._set_status(rec, IntentStatus.CLOSED)
        for _p_idx, _p_ord in enumerate(prior_exit_orders or ()):
            if _p_ord.filled > ZERO:
                await self._record_telemetry_fill(
                    rec,
                    _p_ord,
                    fill_role="TP",
                    ref_price=self._resolve_tp_ref_price(rec, _p_ord, _p_idx),
                    ts_ms=now_ms,
                    contract_size=contract_size,
                    realized_pnl_gross=self._calc_realized_pnl(
                        rec.intent.direction, rec.avg_entry_price, [_p_ord], contract_size
                    ),
                    extra={"path": "emergency_close_prior_tp"},
                )
        _em_leg_gross = self._calc_realized_pnl(
            rec.intent.direction, rec.avg_entry_price, [close_res], contract_size
        )
        await self._record_telemetry_fill(
            rec,
            close_res,
            fill_role="EMERGENCY_CLOSE",
            ref_price=(
                close_res.price
                or self._last_mark_prices.get(rec.intent.symbol)
                or (Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.stop_loss)
            ),
            ts_ms=now_ms,
            contract_size=contract_size,
            realized_pnl_gross=_em_leg_gross,
            order_latency_ms=_em_u_latency_ms,
            extra={"path": "emergency_close_unprotected", "reason": reason},
        )
        await self._notify_audit_trade_closed(rec, realized_pnl=em_unprot_realized, ts_ms=now_ms)
        rec.reject_reason = reason
        rec.updated_ts_ms = now_ms
        self.store.upsert_intent_with_event(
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
        self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
        self._cleanup_terminal_intent_state(rec.intent_id)
        await self._cancel_leftover_orders(rec, now_ms=now_ms, reason=reason)
        await self._notify(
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

    async def _cancel_leftover_orders(
        self,
        rec: IntentRecord,
        *,
        now_ms: int,
        reason: str,
    ) -> None:
        """紧急平仓后撤销残留挂单（止盈 / 未成交入场）。

        不撤会留下 reduce_only 挂单，同标的新开仓时可能成交到新仓位，
        造成跨意图污染（审计复核高危项）。撤单失败只记事件，不影响已平仓结果。
        """
        order_ids: List[Tuple[str, str]] = [
            (tp_id, "take_profit") for tp_id in rec.tp_order_ids if tp_id
        ]
        for oid in (rec.entry_order_id or "").split(","):
            if oid:
                order_ids.append((oid, "entry"))
        for oid, role in order_ids:
            try:
                await self.backend.cancel_order(oid, rec.intent.symbol)
            except Exception as exc:  # noqa: BLE001 - 撤单失败只告警
                self.store.record_event(
                    rec.intent_id,
                    "rollback_cancel_failed",
                    {"order_id": oid, "role": role, "reason": reason, "error": str(exc)},
                    ts_ms=now_ms,
                )

    def _get_oob_count(self, rec: IntentRecord) -> int:
        """读取连续追价越界计数，并与 ``rec.client_order_ids['_oob_count']`` 对齐（AUD-RN-P2-03）。"""
        mem = int(self._oob_counts.get(rec.intent_id, 0) or 0)
        persisted = 0
        if isinstance(rec.client_order_ids, Mapping):
            raw = rec.client_order_ids.get("_oob_count")
            if raw is not None:
                try:
                    persisted = max(0, int(raw))
                except (TypeError, ValueError):
                    persisted = 0
        val = max(mem, persisted)
        if val > 0:
            self._oob_counts[rec.intent_id] = val
        return val

    def _set_oob_count(
        self,
        rec: IntentRecord,
        count: int,
        *,
        persist: bool = True,
    ) -> int:
        """更新或清零连续追价越界计数，并同步持久化到 ``rec.client_order_ids['_oob_count']``（AUD-RN-P2-03）。"""
        if count <= 0:
            self._oob_counts.pop(rec.intent_id, None)
            if isinstance(rec.client_order_ids, dict) and "_oob_count" in rec.client_order_ids:
                rec.client_order_ids.pop("_oob_count", None)
                if persist:
                    self.store.upsert_intent(rec)
            return 0
        val = int(count)
        self._oob_counts[rec.intent_id] = val
        if not isinstance(rec.client_order_ids, dict):
            rec.client_order_ids = {}
        rec.client_order_ids["_oob_count"] = val
        if persist:
            self.store.upsert_intent(rec)
        return val

    def _get_not_found_count(
        self,
        intent_id: str,
        role: str,
        order_id: str,
        *,
        rec: Optional[IntentRecord] = None,
    ) -> int:
        """读取连续查无订单计数，并与 ``rec.client_order_ids['_not_found_counts']`` 对齐（AUD-RN-P2-03）。"""
        key = f"{intent_id}:{role}:{order_id}"
        subkey = f"{role}:{order_id}"
        mem = int(self._not_found_counts.get(key, 0) or 0)
        target_rec = rec if rec is not None else self.store.get_intent(intent_id)
        persisted = 0
        if target_rec is not None and isinstance(target_rec.client_order_ids, Mapping):
            nf_map = target_rec.client_order_ids.get("_not_found_counts")
            if isinstance(nf_map, Mapping):
                raw = nf_map.get(subkey)
                if raw is None:
                    raw = nf_map.get(key)
                if raw is not None:
                    try:
                        persisted = max(0, int(raw))
                    except (TypeError, ValueError):
                        persisted = 0
        val = max(mem, persisted)
        if val > 0:
            self._not_found_counts[key] = val
        return val

    def _set_not_found_count(
        self,
        intent_id: str,
        role: str,
        order_id: str,
        count: int,
        *,
        rec: Optional[IntentRecord] = None,
        persist: bool = True,
    ) -> int:
        """更新或清零连续查无订单计数，并同步持久化到 ``rec.client_order_ids['_not_found_counts']``（AUD-RN-P2-03）。"""
        key = f"{intent_id}:{role}:{order_id}"
        subkey = f"{role}:{order_id}"
        if count <= 0:
            self._not_found_counts.pop(key, None)
            target_rec = rec if rec is not None else self.store.get_intent(intent_id)
            if target_rec is not None and isinstance(target_rec.client_order_ids, dict):
                nf_map = target_rec.client_order_ids.get("_not_found_counts")
                if isinstance(nf_map, dict) and (subkey in nf_map or key in nf_map):
                    nf_map.pop(subkey, None)
                    nf_map.pop(key, None)
                    if not nf_map:
                        target_rec.client_order_ids.pop("_not_found_counts", None)
                    if persist:
                        self.store.upsert_intent(target_rec)
            return 0
        val = int(count)
        self._not_found_counts[key] = val
        target_rec = rec if rec is not None else self.store.get_intent(intent_id)
        if target_rec is not None:
            if not isinstance(target_rec.client_order_ids, dict):
                target_rec.client_order_ids = {}
            nf_map = target_rec.client_order_ids.get("_not_found_counts")
            if not isinstance(nf_map, dict):
                nf_map = {}
                target_rec.client_order_ids["_not_found_counts"] = nf_map
            nf_map[subkey] = val
            if persist:
                self.store.upsert_intent(target_rec)
        return val

    async def _safe_fetch_order(
        self,
        order_id: str,
        symbol: str,
        *,
        intent_id: str,
        role: str,
        now_ms: int,
        rec: Optional[IntentRecord] = None,
    ) -> Optional[OrderResult]:
        """单笔查单，失败只记事件，不中断整条意图对账（审计 P1-2）。

        优先读 WS 私有订单流缓存（阶段三第 10 项）：命中且未过期时跳过 REST，
        降低对账延迟与限频压力；未命中则回退 ``backend.fetch_order``。

        REST 失败分两类，处理方式不同：

        * **订单不存在**（交易所已撤单/清理）：属于确定性业务结果，**不计入**
          API 异常熔断。连续达到 ``order_not_found_terminal_threshold`` 次后
          返回一张合成的 CANCELED 快照，让对账继续走到终态，避免意图永久停在
          ACTIVE（审计复核发现：原实现把 not-found 当成"状态不全"永久跳过，
          既漏算盈亏又会触发对已平仓意图反复发起市价平仓）。
        * **其它异常**（网络/超时/限频/5xx）：计入连续 API 异常并可能熔断，
          本轮返回 ``None``（下一轮重试）。
        """
        cached = self._ws_cached_order(order_id, now_ms)
        if cached is not None:
            self._record_api_ok()
            self._set_not_found_count(intent_id, role, order_id, 0, rec=rec)
            return cached
        try:
            res = await self.backend.fetch_order(order_id, symbol)
        except Exception as exc:  # noqa: BLE001
            if self._is_order_not_found_error(exc):
                return await self._handle_order_not_found_async(
                    order_id, symbol, intent_id=intent_id, role=role, now_ms=now_ms, rec=rec
                )
            self._record_api_error(f"reconcile_fetch_{role}", str(exc), exc=exc)
            self.store.record_event(
                intent_id,
                "reconcile_fetch_failed",
                {"order_id": order_id, "role": role, "error": str(exc)},
                ts_ms=now_ms,
            )
            return None
        self._record_api_ok()
        self._set_not_found_count(intent_id, role, order_id, 0, rec=rec)
        return res

    @staticmethod
    def _is_order_not_found_error(exc: BaseException) -> bool:
        """判定异常是否表示"订单不存在"（与适配器侧判定口径一致）。"""
        try:
            import ccxt

            if isinstance(exc, ccxt.OrderNotFound):
                return True
        except Exception:  # pragma: no cover - ccxt 必然可导入
            pass
        text = str(exc).lower()
        if any(code in text for code in ("-2011", "51400", "51401", "51603")):
            return True
        return (
            "does not exist" in text
            or "unknown order" in text
            or "order not found" in text
        )

    def _handle_order_not_found(
        self,
        order_id: str,
        symbol: str,
        *,
        intent_id: str,
        role: str,
        now_ms: int,
        rec: Optional[IntentRecord] = None,
    ) -> Optional[OrderResult]:
        """订单查不到：计数并在达到阈值后返回合成终态（同步接口向后兼容）。"""
        count = self._get_not_found_count(intent_id, role, order_id, rec=rec) + 1
        self._set_not_found_count(intent_id, role, order_id, count, rec=rec)
        threshold = self.config.order_not_found_terminal_threshold
        if threshold <= 0 or count < threshold:
            self.store.record_event(
                intent_id,
                "reconcile_fetch_not_found",
                {"order_id": order_id, "role": role, "consecutive": count},
                ts_ms=now_ms,
            )
            return None
        self.store.record_event(
            intent_id,
            "order_assumed_terminal",
            {
                "order_id": order_id,
                "role": role,
                "consecutive": count,
                "assumed_status": "canceled",
            },
            ts_ms=now_ms,
        )
        return OrderResult(
            id=order_id,
            client_id=None,
            status=OrderStatus.CANCELED,
            side=Side.BUY,
            price=None,
            amount=ZERO,
            filled=ZERO,
            remaining=ZERO,
        )

    async def _handle_order_not_found_async(
        self,
        order_id: str,
        symbol: str,
        *,
        intent_id: str,
        role: str,
        now_ms: int,
        rec: Optional[IntentRecord] = None,
    ) -> Optional[OrderResult]:
        """订单查不到异步处理：达到阈值前先核对近期成交/持仓防误判撤单（P1-03）。"""
        next_count = self._get_not_found_count(intent_id, role, order_id, rec=rec) + 1
        threshold = self.config.order_not_found_terminal_threshold
        if threshold <= 0 or next_count < threshold:
            return self._handle_order_not_found(
                order_id, symbol, intent_id=intent_id, role=role, now_ms=now_ms, rec=rec
            )
        count = next_count
        self._set_not_found_count(intent_id, role, order_id, count, rec=rec)

        # P1-03: 合成 CANCELED(filled=0) 前先核对近期成交与交易所持仓，防止归档成交单被误判撤单导致脱管
        fetch_trades_fn = getattr(self.backend, "fetch_my_trades", None)
        if callable(fetch_trades_fn):
            try:
                trades = await fetch_trades_fn(symbol)
                matched = []
                for tr in trades or []:
                    tr_oid = (
                        tr.get("order") or tr.get("order_id")
                        if isinstance(tr, Mapping)
                        else getattr(tr, "order_id", None)
                    )
                    if str(tr_oid or "") == str(order_id):
                        matched.append(tr)
                if matched:
                    tot_qty = ZERO
                    tot_notional = ZERO
                    tr_side = Side.BUY
                    for tr in matched:
                        if isinstance(tr, Mapping):
                            qty_raw = tr.get("amount")
                            if qty_raw is None:
                                qty_raw = tr.get("qty")
                        else:
                            qty_raw = getattr(tr, "amount", None)
                            if qty_raw is None:
                                qty_raw = getattr(tr, "qty", None)
                        px_raw = (
                            tr.get("price")
                            if isinstance(tr, Mapping)
                            else getattr(tr, "price", None)
                        )
                        side_raw = (
                            tr.get("side")
                            if isinstance(tr, Mapping)
                            else getattr(tr, "side", None)
                        )
                        q_dec = to_decimal(qty_raw) or ZERO
                        p_dec = to_decimal(px_raw)
                        if q_dec > ZERO:
                            tot_qty += q_dec
                            if p_dec is not None:
                                tot_notional += q_dec * p_dec
                        if side_raw is not None:
                            tr_side = (
                                side_raw
                                if isinstance(side_raw, Side)
                                else Side.from_value(str(side_raw))
                            )
                    if tot_qty > ZERO:
                        avg_px = (tot_notional / tot_qty) if tot_notional > ZERO else None
                        self._set_not_found_count(intent_id, role, order_id, 0, rec=rec)
                        self.store.record_event(
                            intent_id,
                            "order_recovered_from_trades",
                            {
                                "order_id": order_id,
                                "role": role,
                                "filled": str(tot_qty),
                                "avg_price": str(avg_px) if avg_px is not None else None,
                            },
                            ts_ms=now_ms,
                        )
                        return OrderResult(
                            id=order_id,
                            client_id=None,
                            status=OrderStatus.CLOSED,
                            side=tr_side,
                            price=avg_px,
                            amount=tot_qty,
                            filled=tot_qty,
                            remaining=ZERO,
                            avg_price=avg_px,
                        )
            except Exception:  # noqa: BLE001
                pass

        if role == "entry":
            rec = self.store.get_intent(intent_id)
            fetch_positions_fn = getattr(self.backend, "fetch_positions", None)
            if rec is not None and callable(fetch_positions_fn):
                try:
                    positions = await self.get_positions_snapshot(symbol=symbol, now_ms=now_ms)
                    if positions is None:
                        positions = []
                    expected_side = "long" if rec.intent.direction == TradeDirection.LONG else "short"
                    live_pos_qty = _extract_leg_position_qty(positions, symbol, expected_side)
                    if live_pos_qty > Decimal(rec.filled_qty):
                        self.store.record_event(
                            intent_id,
                            "order_not_found_position_conflict",
                            {
                                "order_id": order_id,
                                "role": role,
                                "local_filled_qty": rec.filled_qty,
                                "exchange_position_qty": str(live_pos_qty),
                            },
                            ts_ms=now_ms,
                        )
                        return None
                except Exception:  # noqa: BLE001
                    pass

        self.store.record_event(
            intent_id,
            "order_assumed_terminal",
            {
                "order_id": order_id,
                "role": role,
                "consecutive": count,
                "assumed_status": "canceled",
            },
            ts_ms=now_ms,
        )
        return OrderResult(
            id=order_id,
            client_id=None,
            status=OrderStatus.CANCELED,
            side=Side.BUY,
            price=None,
            amount=ZERO,
            filled=ZERO,
            remaining=ZERO,
        )

    async def reconcile_intent(
        self,
        intent_id: str,
        *,
        precision: MarketPrecision,
        ts_ms: Optional[int] = None,
    ) -> IntentRecord:
        """同步订单状态；支持入场成交同步、Stop-Market 触发平仓、TP1 保本止损与盈亏归集。"""
        async with self._exclusive():
            return await self._reconcile_intent_impl(
                intent_id, precision=precision, ts_ms=ts_ms
            )

    async def _reconcile_intent_impl(
        self,
        intent_id: str,
        *,
        precision: MarketPrecision,
        ts_ms: Optional[int] = None,
    ) -> IntentRecord:
        rec = self.store.get_intent(intent_id)
        if rec is None:
            raise KeyError(f"未找到意图: {intent_id}")
        if rec.status in (IntentStatus.CLOSED, IntentStatus.REJECTED, IntentStatus.EXPIRED):
            return rec

        if precision is not None:
            self._cached_precision_by_symbol[rec.intent.symbol] = precision
        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)

        # 0. 崩溃/超时恢复：优先反查并消费 pending_reconcile_cids（不受 entry_order_ids 是否为空限制，AUD-EX-P0-07）
        fetch_by_cid_fn = getattr(self.backend, "fetch_order_by_client_id", None)
        if callable(fetch_by_cid_fn):
            pending_cids_raw = (
                list(rec.client_order_ids.get("pending_reconcile_cids") or [])
                if isinstance(rec.client_order_ids, dict)
                else []
            )
            if pending_cids_raw:
                existing_eids = list(rec.get_entry_order_ids())
                newly_claimed_eids: List[str] = []
                newly_claimed_close_ids: List[str] = []
                remaining_pending: List[str] = []
                resolved_dead_cids: Set[str] = set()
                resolved_close_cids: Set[str] = set()
                close_settled_fully = False
                has_in_flight_close = False
                pending_meta_raw = (
                    rec.client_order_ids.get("pending_reconcile_meta")
                    if isinstance(rec.client_order_ids, dict)
                    else None
                )
                pending_meta: Dict[str, Any] = (
                    dict(pending_meta_raw) if isinstance(pending_meta_raw, Mapping) else {}
                )

                for cid in pending_cids_raw:
                    if not cid:
                        continue
                    cid_str = str(cid)
                    cid_meta = pending_meta.get(cid_str)
                    cid_role = (
                        str(cid_meta.get("role", "entry")).strip().lower()
                        if isinstance(cid_meta, Mapping)
                        else "entry"
                    ) or "entry"
                    try:
                        found = await fetch_by_cid_fn(cid_str, rec.intent.symbol)
                    except Exception:  # noqa: BLE001
                        remaining_pending.append(cid_str)
                        continue

                    if cid_role in _CLOSE_RECONCILE_ROLES:
                        resolved_close_cids.add(cid_str)
                        if found is not None and found.id:
                            if not found.is_terminal:
                                rec.close_order_id = found.id
                                has_in_flight_close = True
                                self._set_status(rec, IntentStatus.CLOSING)
                                newly_claimed_close_ids.append(found.id)
                            elif found.filled > ZERO:
                                newly_claimed_close_ids.append(found.id)
                                prev_closed_q = Decimal(rec.closed_qty or "0")
                                eff_filled_q = Decimal(rec.filled_qty or "0")
                                new_closed_q = prev_closed_q + found.filled
                                if eff_filled_q > ZERO:
                                    new_closed_q = min(eff_filled_q, new_closed_q)
                                rec.closed_qty = str(new_closed_q)
                                _cs_rc = precision.contract_size or ONE
                                if rec.avg_entry_price:
                                    prev_rpnl = Decimal(rec.realized_pnl or "0")
                                    leg_rpnl = self._calc_realized_pnl(
                                        rec.intent.direction,
                                        rec.avg_entry_price,
                                        [found],
                                        _cs_rc,
                                    )
                                    rec.realized_pnl = str(prev_rpnl + leg_rpnl)
                                if eff_filled_q > ZERO and new_closed_q >= eff_filled_q - precision.amount_step:
                                    rec.close_order_id = found.id
                                    self._set_status(rec, IntentStatus.CLOSED)
                                    close_settled_fully = True
                                else:
                                    # 终态部分成交：绝不将已终态 found.id 写入 rec.close_order_id，防止穿透 L5357 误结单
                                    if not has_in_flight_close:
                                        rec.close_order_id = None
                                    rem_after_rc = max(ZERO, eff_filled_q - new_closed_q)
                                    if rem_after_rc > ZERO:
                                        await self._sync_virtual_ledger_open(
                                            rec,
                                            open_qty=rem_after_rc,
                                            entry_price=(
                                                Decimal(rec.avg_entry_price)
                                                if rec.avg_entry_price
                                                else rec.intent.entry_price
                                            ),
                                            ts_ms=now_ms,
                                        )
                            else:
                                # 终态零成交：清空 close_order_id 并从队列移除
                                if not has_in_flight_close:
                                    rec.close_order_id = None
                        else:
                            # 不存在：清空 close_order_id 并从队列移除
                            if not has_in_flight_close:
                                rec.close_order_id = None
                    else:
                        if found is not None and found.id and (not found.is_terminal or found.filled > ZERO):
                            if found.id not in existing_eids:
                                existing_eids.append(found.id)
                                newly_claimed_eids.append(found.id)
                        else:
                            resolved_dead_cids.add(cid_str)

                if resolved_close_cids and not close_settled_fully and not has_in_flight_close:
                    has_remaining_pending_close = any(
                        (
                            str(pending_meta.get(str(rem_cid), {}).get("role", "entry")).strip().lower()
                            in _CLOSE_RECONCILE_ROLES
                            if isinstance(pending_meta.get(str(rem_cid)), Mapping)
                            else False
                        )
                        for rem_cid in remaining_pending
                    )
                    if not has_remaining_pending_close:
                        rec.close_order_id = None
                        rem_open_qty = max(
                            ZERO,
                            Decimal(rec.filled_qty or "0") - Decimal(rec.closed_qty or "0"),
                        )
                        if rem_open_qty > ZERO and rec.status == IntentStatus.CLOSING:
                            self._set_status(rec, IntentStatus.ACTIVE)

                pending_changed = remaining_pending != pending_cids_raw
                if pending_changed or newly_claimed_eids or newly_claimed_close_ids:
                    if newly_claimed_eids:
                        rec.sync_entry_order_ids(existing_eids)
                    if isinstance(rec.client_order_ids, dict):
                        if remaining_pending:
                            rec.client_order_ids["pending_reconcile_cids"] = remaining_pending
                        else:
                            rec.client_order_ids.pop("pending_reconcile_cids", None)
                        if pending_meta:
                            for consumed_cid in (set(pending_cids_raw) - set(remaining_pending)):
                                pending_meta.pop(str(consumed_cid), None)
                            if pending_meta:
                                rec.client_order_ids["pending_reconcile_meta"] = pending_meta
                            else:
                                rec.client_order_ids.pop("pending_reconcile_meta", None)
                        if resolved_dead_cids:
                            cur_ecids = list(rec.client_order_ids.get("entry_cids") or [])
                            rec.client_order_ids["entry_cids"] = [
                                c for c in cur_ecids if str(c) not in resolved_dead_cids
                            ]
                            if rec.client_order_ids.get("entry_cid") in resolved_dead_cids:
                                rec.client_order_ids.pop("entry_cid", None)
                    rec.updated_ts_ms = now_ms
                    if newly_claimed_eids:
                        self.store.upsert_intent_with_event(
                            rec,
                            "order_claimed_by_client_id",
                            {"role": "entry", "entry_order_ids": newly_claimed_eids},
                            ts_ms=now_ms,
                        )
                    if newly_claimed_close_ids:
                        self.store.upsert_intent_with_event(
                            rec,
                            "order_claimed_by_client_id",
                            {
                                "role": "close",
                                "close_order_ids": newly_claimed_close_ids,
                                "closed_qty": rec.closed_qty,
                                "status": str(rec.status),
                            },
                            ts_ms=now_ms,
                        )
                    if not newly_claimed_eids and not newly_claimed_close_ids:
                        self.store.upsert_intent(rec)
                    if close_settled_fully:
                        self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
                        self._cleanup_terminal_intent_state(intent_id)
                        return rec

            if not rec.get_entry_order_ids() and rec.client_order_ids.get("entry_cids"):
                claimed_eids: List[str] = []
                for cid in rec.client_order_ids.get("entry_cids") or []:
                    if not cid:
                        continue
                    try:
                        found = await fetch_by_cid_fn(str(cid), rec.intent.symbol)
                    except Exception:  # noqa: BLE001
                        found = None
                    if found is not None and found.id and (not found.is_terminal or found.filled > ZERO):
                        claimed_eids.append(found.id)
                if claimed_eids:
                    rec.sync_entry_order_ids(claimed_eids)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent_with_event(
                        rec,
                        "order_claimed_by_client_id",
                        {"role": "entry", "entry_order_ids": claimed_eids},
                        ts_ms=now_ms,
                    )
            existing_entry_ids = set(rec.get_entry_order_ids())
            if rec.stop_order_id is None and rec.client_order_ids.get("sl_cid"):
                sl_cid = str(rec.client_order_ids["sl_cid"])
                try:
                    found_sl = await fetch_by_cid_fn(sl_cid, rec.intent.symbol)
                except Exception:  # noqa: BLE001
                    found_sl = None
                if (
                    found_sl is not None
                    and found_sl.id
                    and found_sl.id not in existing_entry_ids
                    and (not found_sl.client_id or found_sl.client_id == sl_cid)
                    and found_sl.status
                    not in (OrderStatus.REJECTED, OrderStatus.CANCELED, OrderStatus.EXPIRED)
                ):
                    rec.stop_order_id = found_sl.id
                    if getattr(found_sl, "amount", None) is not None and found_sl.amount > ZERO:
                        rec.sl_covered_qty = str(found_sl.amount)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent_with_event(
                        rec,
                        "order_claimed_by_client_id",
                        {"role": "stop_loss", "stop_order_id": found_sl.id},
                        ts_ms=now_ms,
                    )
            if not rec.tp_order_ids and rec.client_order_ids.get("tp_cids"):
                claimed_tp_ids: List[str] = []
                for tp_cid in rec.client_order_ids.get("tp_cids") or []:
                    if not tp_cid:
                        continue
                    try:
                        found_tp = await fetch_by_cid_fn(str(tp_cid), rec.intent.symbol)
                    except Exception:  # noqa: BLE001
                        found_tp = None
                    if (
                        found_tp is not None
                        and found_tp.id
                        and found_tp.id not in existing_entry_ids
                        and found_tp.id != rec.stop_order_id
                        and found_tp.id not in claimed_tp_ids
                        and (not found_tp.client_id or found_tp.client_id == str(tp_cid))
                        and found_tp.status
                        not in (OrderStatus.REJECTED, OrderStatus.CANCELED, OrderStatus.EXPIRED)
                    ):
                        claimed_tp_ids.append(found_tp.id)
                if claimed_tp_ids:
                    rec.tp_order_ids = list(claimed_tp_ids)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent_with_event(
                        rec,
                        "order_claimed_by_client_id",
                        {"role": "take_profit", "tp_order_ids": claimed_tp_ids},
                        ts_ms=now_ms,
                    )

        # 0.5 同步入场单成交进度（ENTERING -> ACTIVE，计算加权均价，并按实际成交量补挂/调整止损与止盈）
        entry_ords: List[Tuple[str, OrderResult]] = []
        entry_fetch_incomplete = False
        prev_status = rec.status
        prev_filled_dec = Decimal(rec.filled_qty)
        total_filled = ZERO
        entry_ids = rec.get_entry_order_ids()
        if entry_ids:
            total_notional = ZERO
            for oid in entry_ids:
                e_ord = await self._safe_fetch_order(
                    oid, rec.intent.symbol, intent_id=intent_id, role="entry", now_ms=now_ms, rec=rec
                )
                if e_ord is None:
                    # 单笔查单失败：不把该单当作终态，本轮跳过（下一轮重试）。
                    entry_fetch_incomplete = True
                    continue
                entry_ords.append((oid, e_ord))
                if e_ord.filled > ZERO:
                    px = e_ord.avg_price or e_ord.price
                    total_filled += e_ord.filled
                    if px is not None:
                        total_notional += e_ord.filled * px
            if total_filled > ZERO:
                prev_filled = rec.filled_qty
                prev_avg = rec.avg_entry_price
                rec.filled_qty = str(total_filled)
                if total_notional > ZERO:
                    rec.avg_entry_price = str(total_notional / total_filled)
                if rec.status == IntentStatus.ENTERING:
                    self._set_status(rec, IntentStatus.ACTIVE)
                    if rec.activated_ts_ms is None:
                        rec.activated_ts_ms = now_ms
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    self.store.record_event(
                        intent_id,
                        "entry_filled",
                        {"filled_qty": rec.filled_qty, "avg_entry_price": rec.avg_entry_price},
                        ts_ms=now_ms,
                    )
                    await self._sync_virtual_ledger_open(
                        rec,
                        open_qty=total_filled,
                        entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.entry_price,
                        ts_ms=now_ms,
                    )
                    for _, _e_ord in entry_ords:
                        if _e_ord.filled > ZERO:
                            await self._record_telemetry_fill(
                                rec,
                                _e_ord,
                                fill_role="ENTRY",
                                ref_price=rec.intent.entry_price or _e_ord.price,
                                ts_ms=now_ms,
                                contract_size=precision.contract_size or ONE,
                                chase_attempts=self._chase_counts.get(intent_id, 0),
                                extra={"path": "reconcile_entry_filled"},
                            )
                elif rec.filled_qty != prev_filled or rec.avg_entry_price != prev_avg:
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    self.store.record_event(
                        intent_id,
                        "entry_progress_updated",
                        {"filled_qty": rec.filled_qty, "avg_entry_price": rec.avg_entry_price},
                        ts_ms=now_ms,
                    )
                    _sec_rem = max(ZERO, total_filled - Decimal(getattr(rec, "closed_qty", "0") or "0"))
                    if _sec_rem > ZERO:
                        await self._sync_virtual_ledger_open(
                            rec,
                            open_qty=_sec_rem,
                            entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.entry_price,
                            ts_ms=now_ms,
                        )
                    for _, _e_ord in entry_ords:
                        if _e_ord.filled > ZERO:
                            await self._record_telemetry_fill(
                                rec,
                                _e_ord,
                                fill_role="ENTRY",
                                ref_price=rec.intent.entry_price or _e_ord.price,
                                ts_ms=now_ms,
                                contract_size=precision.contract_size or ONE,
                                chase_attempts=self._chase_counts.get(intent_id, 0),
                                extra={"path": "reconcile_entry_progress"},
                            )
            elif (
                rec.status == IntentStatus.ENTERING
                and not entry_fetch_incomplete
                and entry_ords
                and all(o.is_terminal for _, o in entry_ords)
            ):
                self._set_status(rec, IntentStatus.CLOSED)
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent_with_event(
                    rec,
                    "entries_terminated_unfilled",
                    {"entry_order_ids": [oid for oid, _ in entry_ords]},
                    ts_ms=now_ms,
                )
                self._cleanup_terminal_intent_state(intent_id)
                await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=False)
                return rec

        # 1. 拉取止盈单最新状态（P1-03: 用 tp_ord_by_id 字典映射替代 zip，防单笔查单失败错位）
        tp_ord_by_id: Dict[str, Optional[OrderResult]] = {}
        tp_fetch_incomplete = False
        for tp_id in rec.tp_order_ids:
            tp_ord = await self._safe_fetch_order(
                tp_id, rec.intent.symbol, intent_id=intent_id, role="take_profit", now_ms=now_ms, rec=rec
            )
            tp_ord_by_id[tp_id] = tp_ord
            if tp_ord is None:
                tp_fetch_incomplete = True
        tp_ords: List[OrderResult] = [o for o in tp_ord_by_id.values() if o is not None]

        # 1.5 成交驱动的止损/止盈挂载与扩容（仅在 filled_qty > 0 时下发 reduce_only）
        # 注意：若意图原本已是 ACTIVE 但 stop_order_id 为空（如提交中途崩溃），保留给 reconcile_all 报 missing_stop_loss_detected
        just_activated = prev_status == IntentStatus.ENTERING and rec.status == IntentStatus.ACTIVE
        if just_activated:
            await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)
        if total_filled > ZERO:
            self._reset_strategy_rejection_on_fill(
                rec.intent.symbol,
                rec.intent.strategy_id,
                "ENTRY",
                filled_qty=total_filled,
                now_ms=now_ms,
            )
        effective_filled = total_filled if total_filled > ZERO else Decimal(rec.filled_qty)

        # 1.6 同步已部分成交的止盈量至 rec.closed_qty，避免 TP1 部分平仓后对账误报 position_qty_drift
        if tp_ords:
            tp_filled_total = sum((o.filled for o in tp_ords), ZERO)
            prev_closed_dec = Decimal(getattr(rec, "closed_qty", "0") or "0")
            if not tp_fetch_incomplete:
                synced_closed = (
                    min(effective_filled, tp_filled_total)
                    if effective_filled > ZERO
                    else tp_filled_total
                )
            else:
                synced_closed = max(prev_closed_dec, tp_filled_total)
            if synced_closed != prev_closed_dec:
                rec.closed_qty = str(synced_closed)
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent(rec)
                self.invalidate_position_snapshot_cache()
                if synced_closed > prev_closed_dec:
                    self._reset_strategy_rejection_on_fill(
                        rec.intent.symbol,
                        rec.intent.strategy_id,
                        "EXIT",
                        filled_qty=synced_closed - prev_closed_dec,
                        now_ms=now_ms,
                    )
                rem_after_tp = max(ZERO, effective_filled - synced_closed)
                self.store.record_event(
                    intent_id,
                    "partial_exit_synced",
                    {
                        "filled_qty": rec.filled_qty,
                        "closed_qty": rec.closed_qty,
                        "remaining_qty": str(rem_after_tp),
                    },
                    ts_ms=now_ms,
                )
                _cs_tp = precision.contract_size or ONE
                for _tp_idx, _tp_ord in enumerate(tp_ords):
                    if _tp_ord.filled > ZERO and _tp_ord.status == OrderStatus.CLOSED:
                        await self._record_telemetry_fill(
                            rec,
                            _tp_ord,
                            fill_role="TP",
                            ref_price=self._resolve_tp_ref_price(rec, _tp_ord, _tp_idx),
                            ts_ms=now_ms,
                            contract_size=_cs_tp,
                            realized_pnl_gross=self._calc_realized_pnl(
                                rec.intent.direction, rec.avg_entry_price, [_tp_ord], _cs_tp
                            ),
                            extra={"path": "partial_exit_synced"},
                        )
                if rem_after_tp > ZERO and rec.status == IntentStatus.ACTIVE:
                    await self._sync_virtual_ledger_open(
                        rec,
                        open_qty=rem_after_tp,
                        entry_price=Decimal(rec.avg_entry_price)
                        if rec.avg_entry_price
                        else rec.intent.entry_price,
                        ts_ms=now_ms,
                    )
        if effective_filled > ZERO:
            # AUD-RN-P0-02 / AUD-RN-P0-04: 确保 ACTIVE 有成交仓位时虚拟账本已同步（幂等），
            # 覆盖提交中途崩溃或 TP 下单异常导致虚拟账本缺失仓位的场景。
            if rec.status == IntentStatus.ACTIVE:
                _active_rem_qty = max(
                    ZERO, effective_filled - Decimal(getattr(rec, "closed_qty", "0") or "0")
                )
                if _active_rem_qty > ZERO:
                    await self._sync_virtual_ledger_open(
                        rec,
                        open_qty=_active_rem_qty,
                        entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.entry_price,
                        ts_ms=now_ms,
                    )
            if just_activated and rec.stop_order_id is None:
                sl_req = _build_sl_order(
                    rec.intent,
                    effective_filled,
                    rec.intent.stop_loss,
                    precision,
                    suffix="a",
                    stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                    client_id_prefix=self.client_id_prefix,
                    hedge_mode=self.hedge_mode,
                )
                if sl_req.qty > ZERO:
                    if isinstance(rec.client_order_ids, dict) and sl_req.client_id:
                        rec.client_order_ids["sl_cid"] = sl_req.client_id
                        rec.updated_ts_ms = now_ms
                        self.store.upsert_intent(rec)
                    try:
                        sl_res = await self.backend.place_order(sl_req)
                        _ensure_sl_order_accepted(sl_res)
                    except Exception as sl_exc:
                        # 审计 P0-3：异步限价/TWAP 路径挂止损失败时数据库已是 ACTIVE，
                        # 下一轮 just_activated=False 不再补挂，reconcile_all 也只告警不平仓，
                        # 会留下实盘裸仓。这里立即紧急市价平仓。
                        self._record_api_error("reconcile_place_stop_loss", str(sl_exc), exc=sl_exc)
                        closed = await self._emergency_close_unprotected(
                            rec,
                            qty=sl_req.qty,
                            reason="stop_loss_placement_failed",
                            error=str(sl_exc),
                            now_ms=now_ms,
                            contract_size=precision.contract_size or ONE,
                            prior_exit_orders=tp_ords,
                        )
                        if closed is not None:
                            return closed
                        raise
                    rec.stop_order_id = sl_res.id
                    rec.sl_covered_qty = str(sl_req.qty)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    self.store.record_event(
                        intent_id,
                        "stop_loss_placed",
                        {"stop_order_id": sl_res.id, "qty": str(sl_req.qty)},
                        ts_ms=now_ms,
                    )
            elif (
                not just_activated
                and rec.status == IntentStatus.ACTIVE
                and rec.stop_order_id is None
                and self.config.missing_stop_loss_policy != "none"
            ):
                # AUD-RN-P0-02: 中途崩溃遗留 ACTIVE + filled_qty > 0 但无止损，先记事件再触发保护自愈
                if rec.intent_id not in self._flat_sl_mismatch_intent_ids:
                    self.store.record_event(
                        rec.intent_id,
                        "missing_stop_loss_detected",
                        {"reason": "missing_stop_order_id", "filled_qty": rec.filled_qty},
                        ts_ms=now_ms,
                    )
                healed = await self._heal_missing_stop_loss(rec, precision, now_ms)
                if healed is not None:
                    rec = healed
                    if rec.status == IntentStatus.CLOSED:
                        return rec
            elif (
                rec.stop_order_id is not None
                and not tp_fetch_incomplete
            ):
                # P0-02: 以 expected_rem_qty - sl_covered_qty >= amount_step 作为扩容触发条件，
                # 防止单次扩容失败后下一轮因 total_filled == prev_filled_dec 永不重试形成永久裸仓。
                total_tp_filled = sum((o.filled for o in tp_ords), ZERO)
                closed_dec = max(Decimal(getattr(rec, "closed_qty", "0") or "0"), total_tp_filled)
                expected_rem_qty = floor_to_step(max(ZERO, effective_filled - closed_dec), precision.amount_step)
                sl_covered_dec = Decimal(getattr(rec, "sl_covered_qty", "0") or "0")
                # 存量旧库迁移后 sl_covered_qty 默认为 0（未知历史覆盖量）：
                # 仅在已记录有效覆盖量 (sl_covered_dec > 0) 或本轮检测到真实新增成交 (total_filled > prev_filled_dec)
                # 时才在 _reconcile_intent_impl 直接触发扩容；否则交由 _reconcile_all_impl 查单核验原 open_sl 后决定回填或扩容。
                _can_resize_sl = sl_covered_dec > ZERO or total_filled > prev_filled_dec
                if (
                    expected_rem_qty > ZERO
                    and _can_resize_sl
                    and (expected_rem_qty - sl_covered_dec) >= precision.amount_step
                ):
                    old_sl_id = rec.stop_order_id
                    ev_seq = len(self.store.list_events(intent_id))
                    sl_req = _build_sl_order(
                        rec.intent,
                        expected_rem_qty,
                        rec.intent.stop_loss,
                        precision,
                        suffix=f"s{ev_seq}",
                        stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                        client_id_prefix=self.client_id_prefix,
                        hedge_mode=self.hedge_mode,
                    )
                    try:
                        new_sl = await self.backend.place_order(sl_req)
                        _ensure_sl_order_accepted(new_sl)
                    except Exception as sl_exc:
                        self._record_api_error("reconcile_resize_stop_loss", str(sl_exc), exc=sl_exc)
                        uncovered_qty = floor_to_step(
                            max(ZERO, expected_rem_qty - sl_covered_dec),
                            precision.amount_step,
                        )
                        if uncovered_qty > ZERO:
                            closed = await self._emergency_close_unprotected(
                                rec,
                                qty=uncovered_qty,
                                reason="stop_loss_resize_failed",
                                error=str(sl_exc),
                                now_ms=now_ms,
                                contract_size=precision.contract_size or ONE,
                                prior_exit_orders=tp_ords,
                            )
                            if closed is not None and closed.status == IntentStatus.CLOSED:
                                return closed
                            if closed is not None:
                                rec = closed
                    else:
                        rec.stop_order_id = new_sl.id
                        rec.sl_covered_qty = str(sl_req.qty)
                        rec.updated_ts_ms = now_ms
                        self.store.upsert_intent(rec)
                        try:
                            await self.backend.cancel_order(old_sl_id, rec.intent.symbol)
                        except Exception as exc:
                            self.store.record_event(
                                intent_id,
                                "old_stop_cancel_failed",
                                {"old_stop_order_id": old_sl_id, "new_stop_order_id": new_sl.id, "error": str(exc)},
                                ts_ms=now_ms,
                            )
                        self.store.record_event(
                            intent_id,
                            "stop_loss_resized",
                            {"old_stop_order_id": old_sl_id, "new_stop_order_id": new_sl.id, "qty": str(expected_rem_qty)},
                            ts_ms=now_ms,
                        )

            if (
                (
                    just_activated
                    or (
                        rec.status == IntentStatus.ACTIVE
                        and rec.stop_order_id is not None
                        and self.config.missing_stop_loss_policy != "none"
                    )
                )
                and not rec.tp_order_ids
                and rec.intent.take_profits
                and rec.intent_id not in self._flat_sl_mismatch_intent_ids
            ):
                tp_ids: List[str] = []
                new_tp_ords: List[OrderResult] = []
                _tp_reqs_rec = _build_tp_orders(
                    rec.intent,
                    effective_filled,
                    precision,
                    suffix="a" if just_activated else f"h{len(self.store.list_events(intent_id))}",
                    hedge_mode=self.hedge_mode,
                    client_id_prefix=self.client_id_prefix,
                )
                if isinstance(rec.client_order_ids, dict) and _tp_reqs_rec:
                    rec.client_order_ids["tp_cids"] = [t.client_id for t in _tp_reqs_rec if t.client_id]
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                for tp_req in _tp_reqs_rec:
                    tp_res = await self.backend.place_order(tp_req)
                    if tp_res.id:
                        tp_ids.append(tp_res.id)
                        new_tp_ords.append(tp_res)
                        rec.tp_order_ids = list(tp_ids)
                        rec.updated_ts_ms = now_ms
                        self.store.upsert_intent(rec)
                if tp_ids:
                    tp_ords = new_tp_ords
                    tp_ord_by_id = {o.id: o for o in new_tp_ords if o.id}
                    self.store.record_event(
                        intent_id,
                        "take_profits_placed",
                        {"tp_order_ids": tp_ids, "qty": str(effective_filled)},
                        ts_ms=now_ms,
                    )
            elif (
                total_filled > prev_filled_dec
                and rec.tp_order_ids
                and rec.intent.take_profits
                and all(o.status == OrderStatus.OPEN for o in tp_ords)
            ):
                old_tp_ids = list(rec.tp_order_ids)
                tp_ids = []
                new_tp_ords = []
                ev_seq = len(self.store.list_events(intent_id))
                try:
                    for tp_req in _build_tp_orders(
                        rec.intent,
                        total_filled,
                        precision,
                        suffix=f"r{ev_seq}",
                        hedge_mode=self.hedge_mode,
                        client_id_prefix=self.client_id_prefix,
                    ):
                        tp_res = await self.backend.place_order(tp_req)
                        if tp_res.id:
                            tp_ids.append(tp_res.id)
                            new_tp_ords.append(tp_res)
                except Exception as tp_exc:
                    self._record_api_error("reconcile_resize_take_profits", str(tp_exc), exc=tp_exc)
                    for partial_id in tp_ids:
                        try:
                            await self.backend.cancel_order(partial_id, rec.intent.symbol)
                        except Exception as rollback_exc:  # noqa: BLE001
                            logger.warning(
                                "TP 扩容回滚撤销新建 TP 订单失败: intent_id=%s order_id=%s error=%s",
                                intent_id,
                                partial_id,
                                rollback_exc,
                            )
                            self.store.record_event(
                                intent_id,
                                "tp_scale_up_rollback_cancel_failed",
                                {
                                    "intent_id": intent_id,
                                    "order_id": partial_id,
                                    "phase": "cancel_partial_new_tp",
                                    "error": str(rollback_exc),
                                },
                                ts_ms=now_ms,
                                account_id=self.account_id,
                                strategy_id=rec.intent.strategy_id,
                            )
                    for old_id in old_tp_ids:
                        try:
                            await self.backend.cancel_order(old_id, rec.intent.symbol)
                        except Exception as rollback_exc:  # noqa: BLE001
                            logger.warning(
                                "TP 扩容回滚撤销旧 TP 订单失败: intent_id=%s order_id=%s error=%s",
                                intent_id,
                                old_id,
                                rollback_exc,
                            )
                            self.store.record_event(
                                intent_id,
                                "tp_scale_up_rollback_cancel_failed",
                                {
                                    "intent_id": intent_id,
                                    "order_id": old_id,
                                    "phase": "cancel_old_tp",
                                    "error": str(rollback_exc),
                                },
                                ts_ms=now_ms,
                                account_id=self.account_id,
                                strategy_id=rec.intent.strategy_id,
                            )
                    rec.tp_order_ids = []
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    tp_ords = []
                    tp_ord_by_id = {}
                    self.store.record_event(
                        intent_id,
                        "take_profits_resize_failed",
                        {"old_tp_order_ids": old_tp_ids, "error": str(tp_exc)},
                        ts_ms=now_ms,
                    )
                else:
                    for old_id in old_tp_ids:
                        try:
                            await self.backend.cancel_order(old_id, rec.intent.symbol)
                        except Exception as exc:
                            self.store.record_event(
                                intent_id,
                                "old_tp_cancel_failed",
                                {"old_tp_order_id": old_id, "error": str(exc)},
                                ts_ms=now_ms,
                            )
                    rec.tp_order_ids = list(tp_ids)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    tp_ords = new_tp_ords
                    tp_ord_by_id = {o.id: o for o in new_tp_ords if o.id}
                    self.store.record_event(
                        intent_id,
                        "take_profits_resized",
                        {"tp_order_ids": tp_ids, "qty": str(total_filled)},
                        ts_ms=now_ms,
                    )

            if just_activated:
                tp_summary = [
                    {"price": str(tp.price), "ratio": str(tp.ratio)}
                    for tp in rec.intent.take_profits
                ]
                await self._notify(
                    "entry_filled",
                    "限价入场已成交并挂载止盈止损",
                    {
                        "intent_id": intent_id,
                        "symbol": rec.intent.symbol,
                        "direction": str(rec.intent.direction),
                        "status": str(rec.status),
                        "avg_entry_price": rec.avg_entry_price,
                        "filled_qty": rec.filled_qty,
                        "stop_loss": str(rec.intent.stop_loss),
                        "take_profits": tp_summary,
                        "stop_order_id": rec.stop_order_id,
                        "tp_order_ids": list(rec.tp_order_ids),
                    },
                )

        # 2. 检查原生 Stop-Market 是否已触发
        sl_ord: Optional[OrderResult] = None
        if rec.stop_order_id:
            sl_ord = await self._safe_fetch_order(
                rec.stop_order_id,
                rec.intent.symbol,
                intent_id=intent_id,
                role="stop_loss",
                now_ms=now_ms,
                rec=rec,
            )
            if sl_ord is not None and sl_ord.status == OrderStatus.CLOSED:
                for tp_id, tp_ord in tp_ord_by_id.items():
                    if tp_ord is None or tp_ord.status == OrderStatus.OPEN:
                        try:
                            await self.backend.cancel_order(tp_id, rec.intent.symbol)
                        except Exception as exc:
                            self.store.record_event(
                                intent_id,
                                "close_cancel_failed",
                                {"order_id": tp_id, "role": "take_profit", "error": str(exc)},
                                ts_ms=now_ms,
                            )
                if rec.close_order_id:
                    try:
                        await self.backend.cancel_order(rec.close_order_id, rec.intent.symbol)
                    except Exception as exc:
                        self.store.record_event(
                            intent_id,
                            "close_cancel_failed",
                            {"order_id": rec.close_order_id, "role": "force_exit", "error": str(exc)},
                            ts_ms=now_ms,
                        )
                for oid, e_ord in entry_ords:
                    if not e_ord.is_terminal:
                        try:
                            await self.backend.cancel_order(oid, rec.intent.symbol)
                        except Exception as exc:
                            self.store.record_event(
                                intent_id,
                                "close_cancel_failed",
                                {"order_id": oid, "role": "entry", "error": str(exc)},
                                ts_ms=now_ms,
                            )
                _cs_sl = precision.contract_size or ONE
                realized = self._calc_realized_pnl(
                    rec.intent.direction,
                    rec.avg_entry_price,
                    [*tp_ords, sl_ord],
                    _cs_sl,
                )
                rec.realized_pnl = str(realized)
                self._set_status(rec, IntentStatus.CLOSED)
                rec.updated_ts_ms = now_ms
                for _tp_idx, _tp_ord in enumerate(tp_ords):
                    if _tp_ord.filled > ZERO:
                        await self._record_telemetry_fill(
                            rec,
                            _tp_ord,
                            fill_role="TP",
                            ref_price=self._resolve_tp_ref_price(rec, _tp_ord, _tp_idx),
                            ts_ms=now_ms,
                            contract_size=_cs_sl,
                            realized_pnl_gross=self._calc_realized_pnl(
                                rec.intent.direction, rec.avg_entry_price, [_tp_ord], _cs_sl
                            ),
                            extra={"path": "stop_loss_filled_prior_tp"},
                        )
                _sl_leg_gross = self._calc_realized_pnl(
                    rec.intent.direction, rec.avg_entry_price, [sl_ord], _cs_sl
                )
                await self._record_telemetry_fill(
                    rec,
                    sl_ord,
                    fill_role=self._resolve_sl_fill_role(rec, sl_ord),
                    ref_price=sl_ord.stop_price or rec.intent.stop_loss,
                    ts_ms=now_ms,
                    contract_size=_cs_sl,
                    realized_pnl_gross=_sl_leg_gross,
                    extra={"path": "stop_loss_filled"},
                )
                await self._notify_audit_trade_closed(rec, realized_pnl=realized, ts_ms=now_ms)
                self.store.upsert_intent_with_event(
                    rec,
                    "stop_loss_filled",
                    {
                        "stop_order_id": rec.stop_order_id,
                        "avg_price": str(sl_ord.avg_price),
                        "realized_pnl": rec.realized_pnl,
                    },
                    ts_ms=now_ms,
                )
                self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
                self._cleanup_terminal_intent_state(intent_id)
                await self._notify(
                    "intent_closed",
                    "止损单触发平仓",
                    {
                        "intent_id": intent_id,
                        "symbol": rec.intent.symbol,
                        "direction": str(rec.intent.direction),
                        "stop_order_id": rec.stop_order_id,
                        "avg_entry_price": rec.avg_entry_price,
                        "realized_pnl": rec.realized_pnl,
                        "reason": "stop_loss_filled",
                    },
                )
                return rec
            elif (
                sl_ord is not None
                and sl_ord.status in (OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.REJECTED)
                and rec.status == IntentStatus.ACTIVE
                and effective_filled > ZERO
            ):
                # AUD-RN-P1-03: 显式处理非成交终态止损单（CANCELED/EXPIRED/REJECTED）
                dead_sl_id = rec.stop_order_id
                self.store.record_event(
                    intent_id,
                    "stop_loss_terminated_unexpectedly",
                    {
                        "stop_order_id": dead_sl_id,
                        "status": str(sl_ord.status),
                        "filled_qty": rec.filled_qty,
                    },
                    ts_ms=now_ms,
                )
                if self.config.missing_stop_loss_policy != "none":
                    rec.stop_order_id = None
                    rec.sl_covered_qty = "0"
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    healed = await self._heal_missing_stop_loss(rec, precision, now_ms)
                    if healed is not None:
                        rec = healed
                        if rec.status == IntentStatus.CLOSED:
                            return rec
                        if rec.stop_order_id:
                            sl_ord = await self._safe_fetch_order(
                                rec.stop_order_id,
                                rec.intent.symbol,
                                intent_id=intent_id,
                                role="stop_loss",
                                now_ms=now_ms,
                                rec=rec,
                            )

        # 2.2 v3.2 Stop-Limit 失灵兜底：标记价击穿 hard_sl 超过 stop_limit_failsafe_pct 且原生 SL 未成交时紧急市价平仓
        if (
            rec.status == IntentStatus.ACTIVE
            and rec.stop_order_id
            and (sl_ord is None or sl_ord.status != OrderStatus.CLOSED)
            and self.config.stop_limit_failsafe_pct > ZERO
            and rec.intent.stop_loss > ZERO
        ):
            cur_mark_px: Optional[Decimal] = self._ws_price(rec.intent.symbol, now_ms)
            if cur_mark_px is None:
                try:
                    tkr = await self._fetch_ticker_prefer_ws(rec.intent.symbol)
                    t_last = getattr(tkr, "last", None) if tkr is not None else None
                    if t_last is not None and t_last > ZERO:
                        cur_mark_px = t_last
                except Exception:  # noqa: BLE001
                    cur_mark_px = None
            if cur_mark_px is not None and cur_mark_px > ZERO:
                hard_sl_px = rec.intent.stop_loss
                fs_pct = self.config.stop_limit_failsafe_pct
                breached = (
                    cur_mark_px <= hard_sl_px * (ONE - fs_pct)
                    if rec.intent.direction == TradeDirection.LONG
                    else cur_mark_px >= hard_sl_px * (ONE + fs_pct)
                )
                if breached:
                    tp_filled_qty = sum((o.filled for o in tp_ords), ZERO)
                    rem_close_qty = floor_to_step(
                        max(ZERO, effective_filled - tp_filled_qty),
                        precision.amount_step,
                    )
                    if rem_close_qty > ZERO:
                        # P0-4(1): Paper 模式在 PaperBackend 上真实执行模拟兜底平仓；intercept / dry_run 严格拦截
                        if self._is_paper_mode():
                            if not bool(getattr(self.backend, "is_paper_backend", False)):
                                raise RuntimeError("shadow_execution='paper' 必须配合 PaperBackend 使用，禁止挂载实盘后端")
                            paper_fs_payload = {
                                "ts_ms": now_ms,
                                "event": "sl_failsafe_paper_executed",
                                "intent_id": intent_id,
                                "account_id": rec.intent.account_id,
                                "strategy_id": rec.intent.strategy_id,
                                "symbol": rec.intent.symbol,
                                "direction": str(rec.intent.direction),
                                "mark_price": str(cur_mark_px),
                                "hard_sl": str(hard_sl_px),
                                "failsafe_pct": str(fs_pct),
                                "qty": str(rem_close_qty),
                                "shadow_mode": bool(self.config.shadow_mode),
                                "shadow_execution": self.config.shadow_execution,
                                "dry_run": bool(rec.dry_run),
                            }
                            self.store.record_event(
                                intent_id,
                                "sl_failsafe_paper_executed",
                                paper_fs_payload,
                                ts_ms=now_ms,
                            )
                            self._write_shadow_audit(paper_fs_payload)
                        elif self.config.shadow_mode or rec.dry_run:
                            audit_payload = {
                                "ts_ms": now_ms,
                                "event": "sl_failsafe_shadow_intercepted",
                                "intent_id": intent_id,
                                "account_id": rec.intent.account_id,
                                "strategy_id": rec.intent.strategy_id,
                                "symbol": rec.intent.symbol,
                                "direction": str(rec.intent.direction),
                                "mark_price": str(cur_mark_px),
                                "hard_sl": str(hard_sl_px),
                                "failsafe_pct": str(fs_pct),
                                "qty": str(rem_close_qty),
                                "shadow_mode": bool(self.config.shadow_mode),
                                "dry_run": bool(rec.dry_run),
                            }
                            self.store.record_event(
                                intent_id,
                                "sl_failsafe_shadow_intercepted",
                                audit_payload,
                                ts_ms=now_ms,
                            )
                            self._write_shadow_audit(audit_payload)
                            return rec

                        # P0-4(2): 撤销原生止损并核验终态，防竞态重复平仓/裸发市价单
                        sl_filled_during_cancel: Optional[OrderResult] = None
                        sl_cancel_failed_reason: Optional[str] = None
                        try:
                            cancel_res = await self.backend.cancel_order(
                                rec.stop_order_id, rec.intent.symbol
                            )
                            if cancel_res is not None and cancel_res.status == OrderStatus.CLOSED:
                                sl_filled_during_cancel = cancel_res
                            elif cancel_res is not None and cancel_res.status == OrderStatus.OPEN:
                                sl_cancel_failed_reason = "cancel_returned_open"
                        except Exception as exc:  # noqa: BLE001
                            self.store.record_event(
                                intent_id,
                                "close_cancel_failed",
                                {"order_id": rec.stop_order_id, "role": "stop_loss", "error": str(exc)},
                                ts_ms=now_ms,
                            )
                            verify_sl = await self._safe_fetch_order(
                                rec.stop_order_id,
                                rec.intent.symbol,
                                intent_id=intent_id,
                                role="stop_loss",
                                now_ms=now_ms,
                                rec=rec,
                            )
                            if verify_sl is not None and verify_sl.status == OrderStatus.CLOSED:
                                sl_filled_during_cancel = verify_sl
                            else:
                                sl_cancel_failed_reason = f"cancel_failed:{exc}"

                        # 原生止损已成交 -> 走正常止损结案路径，严禁再发市价平仓
                        if sl_filled_during_cancel is not None:
                            for tp_id, tp_ord in tp_ord_by_id.items():
                                if tp_ord is None or tp_ord.status == OrderStatus.OPEN:
                                    try:
                                        await self.backend.cancel_order(tp_id, rec.intent.symbol)
                                    except Exception as exc:  # noqa: BLE001
                                        self.store.record_event(
                                            intent_id,
                                            "close_cancel_failed",
                                            {"order_id": tp_id, "role": "take_profit", "error": str(exc)},
                                            ts_ms=now_ms,
                                        )
                            for oid, e_ord in entry_ords:
                                if not e_ord.is_terminal:
                                    try:
                                        await self.backend.cancel_order(oid, rec.intent.symbol)
                                    except Exception as exc:  # noqa: BLE001
                                        self.store.record_event(
                                            intent_id,
                                            "close_cancel_failed",
                                            {"order_id": oid, "role": "entry", "error": str(exc)},
                                            ts_ms=now_ms,
                                        )
                            _cs_sl_fc = precision.contract_size or ONE
                            realized = self._calc_realized_pnl(
                                rec.intent.direction,
                                rec.avg_entry_price,
                                [*tp_ords, sl_filled_during_cancel],
                                _cs_sl_fc,
                            )
                            rec.realized_pnl = str(realized)
                            self._set_status(rec, IntentStatus.CLOSED)
                            rec.updated_ts_ms = now_ms
                            for _tp_idx, _tp_ord in enumerate(tp_ords):
                                if _tp_ord.filled > ZERO:
                                    await self._record_telemetry_fill(
                                        rec,
                                        _tp_ord,
                                        fill_role="TP",
                                        ref_price=self._resolve_tp_ref_price(rec, _tp_ord, _tp_idx),
                                        ts_ms=now_ms,
                                        contract_size=_cs_sl_fc,
                                        realized_pnl_gross=self._calc_realized_pnl(
                                            rec.intent.direction, rec.avg_entry_price, [_tp_ord], _cs_sl_fc
                                        ),
                                        extra={"path": "stop_loss_filled_failsafe_prior_tp"},
                                    )
                            _sl_fc_gross = self._calc_realized_pnl(
                                rec.intent.direction,
                                rec.avg_entry_price,
                                [sl_filled_during_cancel],
                                _cs_sl_fc,
                            )
                            await self._record_telemetry_fill(
                                rec,
                                sl_filled_during_cancel,
                                fill_role=self._resolve_sl_fill_role(rec, sl_filled_during_cancel),
                                ref_price=sl_filled_during_cancel.stop_price or rec.intent.stop_loss,
                                ts_ms=now_ms,
                                contract_size=_cs_sl_fc,
                                realized_pnl_gross=_sl_fc_gross,
                                extra={"path": "stop_loss_filled", "verified_during_failsafe": True},
                            )
                            await self._notify_audit_trade_closed(rec, realized_pnl=realized, ts_ms=now_ms)
                            self.store.upsert_intent_with_event(
                                rec,
                                "stop_loss_filled",
                                {
                                    "stop_order_id": rec.stop_order_id,
                                    "avg_price": str(sl_filled_during_cancel.avg_price),
                                    "realized_pnl": rec.realized_pnl,
                                    "verified_during_failsafe": True,
                                },
                                ts_ms=now_ms,
                            )
                            self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
                            self._cleanup_terminal_intent_state(intent_id)
                            await self._notify(
                                "intent_closed",
                                "止损单触发平仓",
                                {
                                    "intent_id": intent_id,
                                    "symbol": rec.intent.symbol,
                                    "direction": str(rec.intent.direction),
                                    "stop_order_id": rec.stop_order_id,
                                    "avg_entry_price": rec.avg_entry_price,
                                    "realized_pnl": rec.realized_pnl,
                                    "reason": "stop_loss_filled",
                                },
                            )
                            return rec

                        # 原生止损仍 OPEN 且撤单失败 -> 写告警并 pause() 中止，严禁裸发市价单
                        if sl_cancel_failed_reason is not None:
                            self.store.record_event(
                                intent_id,
                                "sl_failsafe_cancel_failed_paused",
                                {
                                    "stop_order_id": rec.stop_order_id,
                                    "reason": sl_cancel_failed_reason,
                                    "mark_price": str(cur_mark_px),
                                    "hard_sl": str(hard_sl_px),
                                },
                                ts_ms=now_ms,
                            )
                            self.pause(reason=f"sl_failsafe_cancel_failed:{rec.stop_order_id}")
                            _v32_on = (
                                self.regime_bridge is not None
                                or self.virtual_ledger is not None
                                or self.leverage_controller is not None
                            )
                            _sl_cancel_details: Dict[str, Any] = {
                                "intent_id": intent_id,
                                "symbol": rec.intent.symbol,
                                "stop_order_id": rec.stop_order_id,
                                "mark_price": str(cur_mark_px),
                                "stop_loss": str(hard_sl_px),
                                "event": "sl_failsafe_cancel_failed",
                                "reason": sl_cancel_failed_reason,
                            }
                            if getattr(rec.intent, "strategy_id", None):
                                _sl_cancel_details["strategy_id"] = rec.intent.strategy_id
                            if _v32_on:
                                _sl_cancel_details["mode"] = (
                                    self._mode_tag()
                                )
                            await self._notify(
                                "runner_paused",
                                "Stop-Limit 兜底撤单失败，已暂停执行以防重复平仓",
                                _sl_cancel_details,
                            )
                            return rec

                        for tp_id, tp_ord in tp_ord_by_id.items():
                            if tp_ord is None or tp_ord.status == OrderStatus.OPEN:
                                try:
                                    await self.backend.cancel_order(tp_id, rec.intent.symbol)
                                except Exception as exc:  # noqa: BLE001
                                    self.store.record_event(
                                        intent_id,
                                        "close_cancel_failed",
                                        {"order_id": tp_id, "role": "take_profit", "error": str(exc)},
                                        ts_ms=now_ms,
                                    )
                        for oid, e_ord in entry_ords:
                            if not e_ord.is_terminal:
                                try:
                                    await self.backend.cancel_order(oid, rec.intent.symbol)
                                except Exception as exc:  # noqa: BLE001
                                    self.store.record_event(
                                        intent_id,
                                        "close_cancel_failed",
                                        {"order_id": oid, "role": "entry", "error": str(exc)},
                                        ts_ms=now_ms,
                                    )
                        exit_side = (
                            Side.SELL if rec.intent.direction == TradeDirection.LONG else Side.BUY
                        )
                        pos_side: Optional[str] = self._effective_position_side(rec.intent)
                        close_fn = getattr(self.backend, "close_position_market", None)
                        fs_cid = self._next_close_client_id(rec, "sl_failsafe")
                        _t0_fs = time.perf_counter()
                        if callable(close_fn):
                            close_kw: Dict[str, Any] = {"client_id": fs_cid}
                            if pos_side is not None:
                                try:
                                    c_sig = inspect.signature(close_fn)
                                    if "position_side" in c_sig.parameters or any(
                                        p.kind == inspect.Parameter.VAR_KEYWORD
                                        for p in c_sig.parameters.values()
                                    ):
                                        close_kw["position_side"] = pos_side
                                except (TypeError, ValueError):
                                    close_kw["position_side"] = pos_side
                            fs_ord = await close_fn(
                                rec.intent.symbol,
                                exit_side,
                                rem_close_qty,
                                **close_kw,
                            )
                        else:
                            fs_ord = await self.backend.place_order(
                                PlannedOrder(
                                    role="emergency_close",
                                    symbol=rec.intent.symbol,
                                    side=exit_side,
                                    order_type="market",
                                    qty=rem_close_qty,
                                    price=cur_mark_px,
                                    reduce_only=True,
                                    margin=rec.intent.market_type.is_margin,
                                    client_id=fs_cid,
                                    position_side=pos_side,
                                )
                            )
                        _fs_latency_ms = (time.perf_counter() - _t0_fs) * 1000.0
                        self._observe_order_latency(_fs_latency_ms)
                        rec.close_order_id = fs_ord.id
                        rec.updated_ts_ms = now_ms
                        # P0-4(4): 仅在兜底市价单 CLOSED 且成交量覆盖剩余持仓时置 CLOSED，否则置 CLOSING
                        fully_closed = (
                            fs_ord.status == OrderStatus.CLOSED
                            and fs_ord.filled >= max(ZERO, rem_close_qty - precision.amount_step)
                        )
                        if fully_closed:
                            _cs_fs = precision.contract_size or ONE
                            realized = self._calc_realized_pnl(
                                rec.intent.direction,
                                rec.avg_entry_price,
                                [*tp_ords, fs_ord],
                                _cs_fs,
                            )
                            rec.realized_pnl = str(realized)
                            self._set_status(rec, IntentStatus.CLOSED)
                            for _tp_idx, _tp_ord in enumerate(tp_ords):
                                if _tp_ord.filled > ZERO:
                                    await self._record_telemetry_fill(
                                        rec,
                                        _tp_ord,
                                        fill_role="TP",
                                        ref_price=self._resolve_tp_ref_price(rec, _tp_ord, _tp_idx),
                                        ts_ms=now_ms,
                                        contract_size=_cs_fs,
                                        realized_pnl_gross=self._calc_realized_pnl(
                                            rec.intent.direction, rec.avg_entry_price, [_tp_ord], _cs_fs
                                        ),
                                        extra={"path": "sl_failsafe_prior_tp"},
                                    )
                            _fs_leg_gross = self._calc_realized_pnl(
                                rec.intent.direction, rec.avg_entry_price, [fs_ord], _cs_fs
                            )
                            await self._record_telemetry_fill(
                                rec,
                                fs_ord,
                                fill_role="SL_FAILSAFE",
                                ref_price=hard_sl_px,
                                ts_ms=now_ms,
                                contract_size=_cs_fs,
                                realized_pnl_gross=_fs_leg_gross,
                                order_latency_ms=_fs_latency_ms,
                                extra={
                                    "path": "sl_failsafe_market_triggered",
                                    "mark_price": str(cur_mark_px),
                                    "hard_sl": str(hard_sl_px),
                                },
                            )
                            await self._notify_audit_trade_closed(rec, realized_pnl=realized, ts_ms=now_ms)
                            self.store.upsert_intent_with_event(
                                rec,
                                "sl_failsafe_market_triggered",
                                {
                                    "stop_order_id": rec.stop_order_id,
                                    "close_order_id": fs_ord.id,
                                    "mark_price": str(cur_mark_px),
                                    "hard_sl": str(hard_sl_px),
                                    "failsafe_pct": str(fs_pct),
                                    "qty": str(rem_close_qty),
                                    "position_side": pos_side,
                                    "realized_pnl": rec.realized_pnl,
                                },
                                ts_ms=now_ms,
                            )
                            self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
                            self._cleanup_terminal_intent_state(intent_id)
                            _v32_on = (
                                self.regime_bridge is not None
                                or self.virtual_ledger is not None
                                or self.leverage_controller is not None
                            )
                            _sl_mkt_details: Dict[str, Any] = {
                                "intent_id": intent_id,
                                "symbol": rec.intent.symbol,
                                "direction": str(rec.intent.direction),
                                "mark_price": str(cur_mark_px),
                                "stop_loss": str(hard_sl_px),
                                "realized_pnl": rec.realized_pnl,
                                "reason": "sl_failsafe_market_triggered",
                            }
                            if getattr(rec.intent, "strategy_id", None):
                                _sl_mkt_details["strategy_id"] = rec.intent.strategy_id
                            if _v32_on:
                                _sl_mkt_details["mode"] = (
                                    self._mode_tag()
                                )
                            await self._notify(
                                "intent_closed",
                                "Stop-Limit 击穿兜底触发紧急市价平仓",
                                _sl_mkt_details,
                            )
                        else:
                            self._set_status(rec, IntentStatus.CLOSING)
                            self.store.upsert_intent_with_event(
                                rec,
                                "sl_failsafe_market_pending",
                                {
                                    "stop_order_id": rec.stop_order_id,
                                    "close_order_id": fs_ord.id,
                                    "status": str(fs_ord.status),
                                    "filled": str(fs_ord.filled),
                                    "expected_qty": str(rem_close_qty),
                                    "position_side": pos_side,
                                },
                                ts_ms=now_ms,
                            )
                            await self._notify(
                                "reconcile_issues",
                                "Stop-Limit 击穿兜底紧急市价平仓单挂起待成交",
                                {
                                    "intent_id": intent_id,
                                    "symbol": rec.intent.symbol,
                                    "direction": str(rec.intent.direction),
                                    "close_order_id": fs_ord.id,
                                    "status": str(fs_ord.status),
                                    "filled": str(fs_ord.filled),
                                    "expected_qty": str(rem_close_qty),
                                    "reason": "sl_failsafe_market_pending",
                                },
                            )
                        return rec

        # 2.5 检查独立限价强平单（P0-07: close_order_id 不再污染 tp_order_ids）
        if prev_status == IntentStatus.CLOSING and rec.close_order_id:
            close_ord = await self._safe_fetch_order(
                rec.close_order_id,
                rec.intent.symbol,
                intent_id=intent_id,
                role="force_exit",
                now_ms=now_ms,
                rec=rec,
            )
            if close_ord is not None and close_ord.status == OrderStatus.CLOSED:
                if rec.stop_order_id:
                    try:
                        await self.backend.cancel_order(rec.stop_order_id, rec.intent.symbol)
                    except Exception as exc:
                        self.store.record_event(
                            intent_id,
                            "close_cancel_failed",
                            {"order_id": rec.stop_order_id, "role": "stop_loss", "error": str(exc)},
                            ts_ms=now_ms,
                        )
                for oid, e_ord in entry_ords:
                    if not e_ord.is_terminal:
                        try:
                            await self.backend.cancel_order(oid, rec.intent.symbol)
                        except Exception as exc:
                            self.store.record_event(
                                intent_id,
                                "close_cancel_failed",
                                {"order_id": oid, "role": "entry", "error": str(exc)},
                                ts_ms=now_ms,
                            )
                _cs_fe = precision.contract_size or ONE
                realized = self._calc_realized_pnl(
                    rec.intent.direction,
                    rec.avg_entry_price,
                    [*tp_ords, close_ord],
                    _cs_fe,
                )
                rec.realized_pnl = str(realized)
                self._set_status(rec, IntentStatus.CLOSED)
                rec.updated_ts_ms = now_ms
                for _tp_idx, _tp_ord in enumerate(tp_ords):
                    if _tp_ord.filled > ZERO:
                        await self._record_telemetry_fill(
                            rec,
                            _tp_ord,
                            fill_role="TP",
                            ref_price=self._resolve_tp_ref_price(rec, _tp_ord, _tp_idx),
                            ts_ms=now_ms,
                            contract_size=_cs_fe,
                            realized_pnl_gross=self._calc_realized_pnl(
                                rec.intent.direction, rec.avg_entry_price, [_tp_ord], _cs_fe
                            ),
                            extra={"path": "force_exit_prior_tp"},
                        )
                _fe_leg_gross = self._calc_realized_pnl(
                    rec.intent.direction, rec.avg_entry_price, [close_ord], _cs_fe
                )
                await self._record_telemetry_fill(
                    rec,
                    close_ord,
                    fill_role="FORCE_EXIT",
                    ref_price=close_ord.price or self._last_mark_prices.get(rec.intent.symbol),
                    ts_ms=now_ms,
                    contract_size=_cs_fe,
                    realized_pnl_gross=_fe_leg_gross,
                    extra={"path": "force_exit_filled", "reason": rec.reject_reason or "force_exit_filled"},
                )
                await self._notify_audit_trade_closed(rec, realized_pnl=realized, ts_ms=now_ms)
                self.store.upsert_intent_with_event(
                    rec,
                    "force_exit_filled",
                    {"close_order_id": rec.close_order_id, "realized_pnl": rec.realized_pnl},
                    ts_ms=now_ms,
                )
                self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
                self._cleanup_terminal_intent_state(intent_id)
                await self._notify(
                    "intent_closed",
                    "限价平仓/自动退出完成",
                    {
                        "intent_id": intent_id,
                        "symbol": rec.intent.symbol,
                        "direction": str(rec.intent.direction),
                        "avg_entry_price": rec.avg_entry_price,
                        "realized_pnl": rec.realized_pnl,
                        "reason": rec.reject_reason or "force_exit_filled",
                    },
                )
                return rec
            if (
                close_ord is not None
                and close_ord.status != OrderStatus.CLOSED
                and close_ord.filled > ZERO
            ):
                tp_filled_so_far = sum((o.filled for o in tp_ords), ZERO)
                prev_closed_dec = Decimal(getattr(rec, "closed_qty", "0") or "0")
                synced_closed = (
                    min(effective_filled, tp_filled_so_far + close_ord.filled)
                    if effective_filled > ZERO
                    else tp_filled_so_far + close_ord.filled
                )
                if synced_closed > prev_closed_dec:
                    rec.closed_qty = str(synced_closed)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
            if close_ord is not None and close_ord.is_terminal and close_ord.status != OrderStatus.CLOSED:
                old_close_id = rec.close_order_id
                self._set_status(rec, IntentStatus.ACTIVE)
                rec.close_order_id = None
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent_with_event(
                    rec,
                    "force_exit_canceled",
                    {"close_order_id": old_close_id, "tp_order_ids": list(rec.tp_order_ids)},
                    ts_ms=now_ms,
                )
                return rec

        # 3. 检查止盈单是否成交
        if tp_ords and not tp_fetch_incomplete:
            if all(o.status == OrderStatus.CLOSED for o in tp_ords):
                if rec.stop_order_id:
                    try:
                        await self.backend.cancel_order(rec.stop_order_id, rec.intent.symbol)
                    except Exception as exc:
                        self.store.record_event(
                            intent_id,
                            "close_cancel_failed",
                            {"order_id": rec.stop_order_id, "role": "stop_loss", "error": str(exc)},
                            ts_ms=now_ms,
                        )
                for oid, e_ord in entry_ords:
                    if not e_ord.is_terminal:
                        try:
                            await self.backend.cancel_order(oid, rec.intent.symbol)
                        except Exception as exc:
                            self.store.record_event(
                                intent_id,
                                "close_cancel_failed",
                                {"order_id": oid, "role": "entry", "error": str(exc)},
                                ts_ms=now_ms,
                            )
                _cs_all_tp = precision.contract_size or ONE
                realized = self._calc_realized_pnl(
                    rec.intent.direction,
                    rec.avg_entry_price,
                    tp_ords,
                    _cs_all_tp,
                )
                rec.realized_pnl = str(realized)
                self._set_status(rec, IntentStatus.CLOSED)
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent(rec)
                _all_tp_role = "FORCE_EXIT" if prev_status == IntentStatus.CLOSING else "TP"
                for _tp_idx, _tp_ord in enumerate(tp_ords):
                    if _tp_ord.filled > ZERO:
                        await self._record_telemetry_fill(
                            rec,
                            _tp_ord,
                            fill_role=_all_tp_role,
                            ref_price=(
                                _tp_ord.price
                                if _all_tp_role == "FORCE_EXIT"
                                else self._resolve_tp_ref_price(rec, _tp_ord, _tp_idx)
                            ),
                            ts_ms=now_ms,
                            contract_size=_cs_all_tp,
                            realized_pnl_gross=self._calc_realized_pnl(
                                rec.intent.direction, rec.avg_entry_price, [_tp_ord], _cs_all_tp
                            ),
                            extra={
                                "path": "force_exit_filled"
                                if _all_tp_role == "FORCE_EXIT"
                                else "all_take_profits_filled"
                            },
                        )
                self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
                await self._notify_audit_trade_closed(rec, realized_pnl=realized, ts_ms=now_ms)
                self._cleanup_terminal_intent_state(intent_id)
                if prev_status == IntentStatus.CLOSING:
                    self.store.record_event(
                        intent_id,
                        "force_exit_filled",
                        {"realized_pnl": rec.realized_pnl},
                        ts_ms=now_ms,
                    )
                    await self._notify(
                        "intent_closed",
                        "限价平仓/自动退出完成",
                        {
                            "intent_id": intent_id,
                            "symbol": rec.intent.symbol,
                            "direction": str(rec.intent.direction),
                            "avg_entry_price": rec.avg_entry_price,
                            "realized_pnl": rec.realized_pnl,
                            "reason": rec.reject_reason or "force_exit_filled",
                        },
                    )
                else:
                    self.store.record_event(
                        intent_id,
                        "all_take_profits_filled",
                        {"realized_pnl": rec.realized_pnl},
                        ts_ms=now_ms,
                    )
                    await self._notify(
                        "intent_closed",
                        "全部止盈目标达成平仓",
                        {
                            "intent_id": intent_id,
                            "symbol": rec.intent.symbol,
                            "direction": str(rec.intent.direction),
                            "avg_entry_price": rec.avg_entry_price,
                            "realized_pnl": rec.realized_pnl,
                            "reason": "all_take_profits_filled",
                        },
                    )
                return rec

            if prev_status == IntentStatus.CLOSING and any(
                o.is_terminal and o.status != OrderStatus.CLOSED for o in tp_ords
            ):
                self._set_status(rec, IntentStatus.ACTIVE)
                rec.tp_order_ids = [o.id for o in tp_ords if o.status == OrderStatus.CLOSED and o.id]
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent(rec)
                self.store.record_event(
                    intent_id,
                    "force_exit_canceled",
                    {"tp_order_ids": list(rec.tp_order_ids)},
                    ts_ms=now_ms,
                )
                return rec

            # AUD-RN-P0-03: 若 TP1 已成交且仍有剩余仓位，用 compute_breakeven_stop_price() 单向校验后移动止损，
            # 严禁将已推进的 ATR 追踪止损回退至保本位；使用单调递增 client_id 并隔离异常。
            if (
                rec.status != IntentStatus.CLOSING
                and tp_ords[0].status == OrderStatus.CLOSED
                and rec.avg_entry_price is not None
                and rec.stop_order_id
            ):
                entry_px = Decimal(rec.avg_entry_price)
                base_qty = (
                    Decimal(rec.filled_qty)
                    if Decimal(rec.filled_qty) > ZERO
                    else Decimal(rec.suggested_qty)
                )
                total_tp_filled = sum((o.filled for o in tp_ords), ZERO)
                rem_qty = floor_to_step(max(ZERO, base_qty - total_tp_filled), precision.amount_step)
                if rem_qty > ZERO:
                    await self._sync_virtual_ledger_open(
                        rec,
                        open_qty=rem_qty,
                        entry_price=entry_px,
                        ts_ms=now_ms,
                    )
                    cur_sl_px: Optional[Decimal] = None
                    if sl_ord is not None and sl_ord.status == OrderStatus.OPEN:
                        cur_sl_px = sl_ord.stop_price if sl_ord.stop_price is not None else sl_ord.price
                    if cur_sl_px is None or cur_sl_px <= ZERO:
                        cur_sl_px = rec.intent.stop_loss
                    q_be = compute_breakeven_stop_price(
                        rec.intent.direction,
                        avg_entry_price=entry_px,
                        current_stop=cur_sl_px,
                        fee_buffer=self.config.breakeven_fee_buffer,
                        price_tick=precision.price_tick,
                    )
                    sl_qty_matches = (
                        sl_ord is not None
                        and sl_ord.status == OrderStatus.OPEN
                        and (sl_ord.amount == rem_qty or sl_ord.amount <= ZERO)
                    )
                    # q_be is None 表示现有止损已优于或等于保本位：数量一致则跳过；数量不一致则保持更优止损价仅缩量
                    target_sl_px: Optional[Decimal] = None
                    if q_be is not None:
                        target_sl_px = q_be
                    elif not sl_qty_matches and cur_sl_px is not None and cur_sl_px > ZERO:
                        target_sl_px = cur_sl_px

                    if target_sl_px is not None:
                        old_sl_id = rec.stop_order_id
                        exit_side = Side.SELL if rec.intent.direction == TradeDirection.LONG else Side.BUY
                        be_seq = (
                            sum(
                                1
                                for ev in self.store.list_events(intent_id)
                                if ev.get("event_type") in ("stop_moved_to_breakeven", "stop_breakeven_failed")
                            )
                            + 1
                        )
                        be_client_id = make_client_id(
                            _scoped_prefix("exbe", self.client_id_prefix),
                            rec.intent.symbol,
                            be_seq,
                            extra=intent_id[:6],
                        )
                        q_be_lim = _stop_limit_price(
                            rec.intent.direction,
                            target_sl_px,
                            precision.price_tick,
                            self.config.stop_limit_slippage_pct,
                        )
                        try:
                            if isinstance(rec.client_order_ids, dict):
                                rec.client_order_ids["sl_cid"] = be_client_id
                                rec.updated_ts_ms = now_ms
                                self.store.upsert_intent(rec)
                            new_sl = await self.backend.place_order(
                                PlannedOrder(
                                    role="stop_loss",
                                    symbol=rec.intent.symbol,
                                    side=exit_side,
                                    order_type="stop_limit",
                                    qty=rem_qty,
                                    price=q_be_lim,
                                    stop_price=target_sl_px,
                                    reduce_only=True,
                                    margin=rec.intent.market_type.is_margin,
                                    client_id=be_client_id,
                                    position_side=self._effective_position_side(rec.intent),
                                )
                            )
                            _ensure_sl_order_accepted(new_sl)
                            rec.stop_order_id = new_sl.id
                            if getattr(new_sl, "amount", None) is not None and new_sl.amount > ZERO:
                                rec.sl_covered_qty = str(new_sl.amount)
                            if isinstance(rec.client_order_ids, dict):
                                rec.client_order_ids["current_stop_price"] = str(target_sl_px)
                            rec.updated_ts_ms = now_ms
                            self.store.upsert_intent(rec)
                            self._sync_virtual_ledger_stop(
                                rec,
                                stop_price=target_sl_px,
                                stop_order_id=new_sl.id,
                                ts_ms=now_ms,
                            )

                            cancel_error: Optional[str] = None
                            try:
                                await self.backend.cancel_order(old_sl_id, rec.intent.symbol)
                            except Exception as exc:
                                cancel_error = str(exc)
                                self.store.record_event(
                                    intent_id,
                                    "old_stop_cancel_failed",
                                    {
                                        "old_stop_order_id": old_sl_id,
                                        "new_stop_order_id": new_sl.id,
                                        "error": cancel_error,
                                    },
                                    ts_ms=now_ms,
                                )

                            self.store.record_event(
                                intent_id,
                                "stop_moved_to_breakeven",
                                {
                                    "old_stop_order_id": old_sl_id,
                                    "new_stop_order_id": new_sl.id,
                                    "breakeven_price": str(target_sl_px),
                                    "remaining_qty": str(rem_qty),
                                    "old_stop_canceled": cancel_error is None,
                                },
                                ts_ms=now_ms,
                            )
                            await self._notify(
                                "stop_loss_updated",
                                "TP1 成交，止损已移至手续费保本位",
                                {
                                    "intent_id": intent_id,
                                    "symbol": rec.intent.symbol,
                                    "direction": str(rec.intent.direction),
                                    "new_stop_loss": str(target_sl_px),
                                    "stop_order_id": new_sl.id,
                                    "filled_qty": str(rem_qty),
                                },
                            )
                        except Exception as be_exc:  # noqa: BLE001
                            self._record_api_error("reconcile_breakeven_stop", str(be_exc), exc=be_exc)
                            self.store.record_event(
                                intent_id,
                                "stop_breakeven_failed",
                                {
                                    "old_stop_order_id": old_sl_id,
                                    "target_stop_price": str(target_sl_px),
                                    "remaining_qty": str(rem_qty),
                                    "error": str(be_exc),
                                },
                                ts_ms=now_ms,
                            )
                            raise

        return rec

    async def update_trailing_stop(
        self,
        intent_id: str,
        *,
        reference_price: Decimal,
        atr: Decimal,
        precision: Optional[MarketPrecision] = None,
        ts_ms: Optional[int] = None,
    ) -> IntentRecord:
        """按 intent.trailing_atr_mult 推进交易所原生 Stop-Market（只向有利方向移动，零空窗替换）。"""
        async with self._exclusive():
            return await self._update_trailing_stop_impl(
                intent_id,
                reference_price=reference_price,
                atr=atr,
                precision=precision,
                ts_ms=ts_ms,
            )

    async def _update_trailing_stop_impl(
        self,
        intent_id: str,
        *,
        reference_price: Decimal,
        atr: Decimal,
        precision: Optional[MarketPrecision] = None,
        ts_ms: Optional[int] = None,
    ) -> IntentRecord:
        rec = self.store.get_intent(intent_id)
        if rec is None:
            raise KeyError(f"未找到意图: {intent_id}")
        if rec.status != IntentStatus.ACTIVE or not rec.stop_order_id:
            return rec
        mult = rec.intent.trailing_atr_mult
        if mult is None or mult <= ZERO or atr <= ZERO or reference_price <= ZERO:
            return rec

        prec = precision or default_precision_for_symbol(rec.intent.symbol)
        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)

        sl_ord = await self.backend.fetch_order(rec.stop_order_id, rec.intent.symbol)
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

        rec_rem = rec.remaining_qty
        if sl_ord.amount is not None and sl_ord.amount > ZERO:
            raw_rem = min(sl_ord.amount, rec_rem) if rec_rem > ZERO else sl_ord.amount
        else:
            raw_rem = rec_rem
        rem_qty = floor_to_step(raw_rem, prec.amount_step)
        if rem_qty <= ZERO:
            return rec

        old_sl_id = rec.stop_order_id
        exit_side = Side.SELL if rec.intent.direction == TradeDirection.LONG else Side.BUY
        trail_seq = (
            sum(
                1
                for ev in self.store.list_events(intent_id)
                if ev.get("event_type") in ("stop_trailed", "stop_loss_updated")
            )
            + 1
        )
        trail_client_id = make_client_id(
            _scoped_prefix("extr", self.client_id_prefix),
            rec.intent.symbol,
            trail_seq,
            extra=intent_id[:6],
        )
        if isinstance(rec.client_order_ids, dict):
            rec.client_order_ids["sl_cid"] = trail_client_id
            rec.updated_ts_ms = now_ms
            self.store.upsert_intent(rec)
        q_trail_lim = _stop_limit_price(
            rec.intent.direction,
            q_trail,
            prec.price_tick,
            self.config.stop_limit_slippage_pct,
        )
        new_sl = await self.backend.place_order(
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
                position_side=self._effective_position_side(rec.intent),
            )
        )
        _ensure_sl_order_accepted(new_sl)
        rec.stop_order_id = new_sl.id
        if getattr(new_sl, "amount", None) is not None and new_sl.amount > ZERO:
            rec.sl_covered_qty = str(new_sl.amount)
        if isinstance(rec.client_order_ids, dict):
            rec.client_order_ids["current_stop_price"] = str(q_trail)
        rec.updated_ts_ms = now_ms
        self.store.upsert_intent(rec)
        self._sync_virtual_ledger_stop(
            rec,
            stop_price=q_trail,
            stop_order_id=new_sl.id,
            ts_ms=now_ms,
        )

        cancel_error: Optional[str] = None
        try:
            await self.backend.cancel_order(old_sl_id, rec.intent.symbol)
        except Exception as exc:
            cancel_error = str(exc)
            self.store.record_event(
                intent_id,
                "old_stop_cancel_failed",
                {
                    "old_stop_order_id": old_sl_id,
                    "new_stop_order_id": new_sl.id,
                    "error": cancel_error,
                },
                ts_ms=now_ms,
            )

        self.store.record_event(
            intent_id,
            "stop_trailed",
            {
                "old_stop_order_id": old_sl_id,
                "new_stop_order_id": new_sl.id,
                "old_stop_price": str(cur_sl),
                "new_stop_price": str(q_trail),
                "remaining_qty": str(rem_qty),
                "old_stop_canceled": cancel_error is None,
            },
            ts_ms=now_ms,
        )
        await self._notify(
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

    async def update_stop_loss_price(
        self,
        intent_id: str,
        *,
        new_stop_price: Decimal,
        reason: str = "strategy_update_sl",
        precision: Optional[MarketPrecision] = None,
        ts_ms: Optional[int] = None,
    ) -> IntentRecord:
        """由策略显式指定的目标止损价零空窗替换交易所原生止损单（仅允许向有利方向收紧）。"""
        async with self._exclusive():
            return await self._update_stop_loss_price_impl(
                intent_id,
                new_stop_price=new_stop_price,
                reason=reason,
                precision=precision,
                ts_ms=ts_ms,
            )

    async def _update_stop_loss_price_impl(
        self,
        intent_id: str,
        *,
        new_stop_price: Decimal,
        reason: str = "strategy_update_sl",
        precision: Optional[MarketPrecision] = None,
        ts_ms: Optional[int] = None,
    ) -> IntentRecord:
        rec = self.store.get_intent(intent_id)
        if rec is None:
            raise KeyError(f"未找到意图: {intent_id}")
        if rec.status != IntentStatus.ACTIVE or not rec.stop_order_id:
            return rec
        if new_stop_price <= ZERO:
            return rec

        prec = precision or default_precision_for_symbol(rec.intent.symbol)
        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)

        sl_ord = await self.backend.fetch_order(rec.stop_order_id, rec.intent.symbol)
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

        rec_rem = rec.remaining_qty
        if sl_ord.amount is not None and sl_ord.amount > ZERO:
            raw_rem = min(sl_ord.amount, rec_rem) if rec_rem > ZERO else sl_ord.amount
        else:
            raw_rem = rec_rem
        rem_qty = floor_to_step(raw_rem, prec.amount_step)
        if rem_qty <= ZERO:
            return rec

        old_sl_id = rec.stop_order_id
        exit_side = Side.SELL if rec.intent.direction == TradeDirection.LONG else Side.BUY
        trail_seq = (
            sum(
                1
                for ev in self.store.list_events(intent_id)
                if ev.get("event_type") in ("stop_trailed", "stop_loss_updated")
            )
            + 1
        )
        trail_client_id = make_client_id(
            _scoped_prefix("extr", self.client_id_prefix),
            rec.intent.symbol,
            trail_seq,
            extra=intent_id[:6],
        )
        if isinstance(rec.client_order_ids, dict):
            rec.client_order_ids["sl_cid"] = trail_client_id
            rec.updated_ts_ms = now_ms
            self.store.upsert_intent(rec)
        q_new_lim = _stop_limit_price(
            rec.intent.direction,
            q_new,
            prec.price_tick,
            self.config.stop_limit_slippage_pct,
        )
        new_sl = await self.backend.place_order(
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
                position_side=self._effective_position_side(rec.intent),
            )
        )
        _ensure_sl_order_accepted(new_sl)
        rec.stop_order_id = new_sl.id
        if getattr(new_sl, "amount", None) is not None and new_sl.amount > ZERO:
            rec.sl_covered_qty = str(new_sl.amount)
        if isinstance(rec.client_order_ids, dict):
            rec.client_order_ids["current_stop_price"] = str(q_new)
        rec.updated_ts_ms = now_ms
        self.store.upsert_intent(rec)
        self._sync_virtual_ledger_stop(
            rec,
            stop_price=q_new,
            stop_order_id=new_sl.id,
            ts_ms=now_ms,
        )

        cancel_error: Optional[str] = None
        try:
            await self.backend.cancel_order(old_sl_id, rec.intent.symbol)
        except Exception as exc:  # noqa: BLE001
            cancel_error = str(exc)
            self.store.record_event(
                intent_id,
                "old_stop_cancel_failed",
                {
                    "old_stop_order_id": old_sl_id,
                    "new_stop_order_id": new_sl.id,
                    "error": cancel_error,
                },
                ts_ms=now_ms,
            )

        self.store.record_event(
            intent_id,
            "stop_loss_updated",
            {
                "old_stop_order_id": old_sl_id,
                "new_stop_order_id": new_sl.id,
                "old_stop_price": str(cur_sl),
                "new_stop_price": str(q_new),
                "remaining_qty": str(rem_qty),
                "reason": reason,
                "old_stop_canceled": cancel_error is None,
            },
            ts_ms=now_ms,
        )
        await self._notify(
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

    async def cancel_entering_intents(
        self,
        *,
        reason: str = "audit_l2_protect",
        now_ms: Optional[int] = None,
    ) -> List[str]:
        """P0-03: L2 保护激活时自动撤销当前账号所有 ENTERING 态在途/追单挂单。"""
        ts = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        canceled_ids: List[str] = []
        entering_recs = self.store.list_intents(
            status=IntentStatus.ENTERING,
            account_id=self.account_id,
        )
        for rec in entering_recs:
            try:
                await self.cancel_intent(rec.intent_id)
                canceled_ids.append(rec.intent_id)
                self.store.record_event(
                    rec.intent_id,
                    "entering_intent_canceled_on_l2",
                    {"reason": reason},
                    ts_ms=ts,
                    account_id=self.account_id,
                    strategy_id=rec.strategy_id,
                )
            except Exception as exc:  # noqa: BLE001
                self._record_api_error("cancel_entering_intent", str(exc), exc=exc)
        return canceled_ids

    async def cancel_intent(self, intent_id: str) -> IntentRecord:
        """撤销指定意图的所有挂单并将状态置为 CLOSED。"""
        async with self._exclusive():
            return await self._cancel_intent_impl(intent_id)

    async def _cancel_intent_impl(self, intent_id: str) -> IntentRecord:
        """撤销未成交意图挂单（P0-03：有持仓或 ACTIVE/CLOSING 严禁撤止损与置 CLOSED）。"""
        rec = self.store.get_intent(intent_id)
        if rec is None:
            raise KeyError(f"未找到意图: {intent_id}")
        now_ms = int(time.time() * 1000)
        entry_ids = rec.get_entry_order_ids()

        # 1. 实时查单确认最新 filled_qty，防部分成交/刚成交瞬间被误撤止损造裸仓
        live_filled = ZERO
        live_notional = ZERO
        open_entry_ids: List[str] = []
        for oid in entry_ids:
            try:
                e_ord = await self.backend.fetch_order(oid, rec.intent.symbol)
                if e_ord.filled > ZERO:
                    live_filled += e_ord.filled
                    px = e_ord.avg_price or e_ord.price
                    if px is not None:
                        live_notional += e_ord.filled * px
                if not e_ord.is_terminal:
                    open_entry_ids.append(oid)
            except Exception:  # noqa: BLE001
                open_entry_ids.append(oid)

        effective_filled = max(Decimal(rec.filled_qty), live_filled)
        has_position = effective_filled > ZERO or rec.status in (
            IntentStatus.ACTIVE,
            IntentStatus.CLOSING,
        )

        if has_position:
            # 仅允许撤销尚未成交的入场挂单，严禁撤销 stop_order_id 或将意图置 CLOSED
            for oid in open_entry_ids:
                try:
                    c_res = await self.backend.cancel_order(oid, rec.intent.symbol)
                    if c_res.filled > ZERO:
                        effective_filled = max(effective_filled, c_res.filled)
                except Exception:  # noqa: BLE001
                    pass
            if effective_filled > Decimal(rec.filled_qty):
                rec.filled_qty = str(effective_filled)
                if live_notional > ZERO and live_filled >= effective_filled:
                    rec.avg_entry_price = str(live_notional / live_filled)
            if rec.status == IntentStatus.ENTERING and effective_filled > ZERO:
                self._set_status(rec, IntentStatus.ACTIVE)
                if rec.activated_ts_ms is None:
                    rec.activated_ts_ms = now_ms
            rec.updated_ts_ms = now_ms
            self.store.upsert_intent_with_event(
                rec,
                "cancel_rejected_has_position",
                {
                    "status": str(rec.status),
                    "filled_qty": rec.filled_qty,
                    "stop_order_id": rec.stop_order_id,
                },
                ts_ms=now_ms,
            )
            raise RuntimeError(
                f"意图 {intent_id} 已有持仓或处于 {rec.status} 状态 (filled_qty={rec.filled_qty})，"
                "严禁撤销止损单并关闭意图，请改走 force_exit_intent 平仓"
            )

        # 2. 尚未成交：逐笔撤入场挂单，并二次检查撤单回执中是否发生竞态成交
        raced_filled = ZERO
        raced_notional = ZERO
        for oid in entry_ids:
            c_res = await self.backend.cancel_order(oid, rec.intent.symbol)
            if c_res.filled > ZERO:
                raced_filled += c_res.filled
                px = c_res.avg_price or c_res.price
                if px is not None:
                    raced_notional += c_res.filled * px

        if raced_filled > ZERO:
            rec.filled_qty = str(raced_filled)
            if raced_notional > ZERO:
                rec.avg_entry_price = str(raced_notional / raced_filled)
            self._set_status(rec, IntentStatus.ACTIVE)
            if rec.activated_ts_ms is None:
                rec.activated_ts_ms = now_ms
            rec.updated_ts_ms = now_ms
            self.store.upsert_intent_with_event(
                rec,
                "cancel_rejected_has_position",
                {
                    "status": str(rec.status),
                    "filled_qty": rec.filled_qty,
                    "reason": "filled_during_cancel",
                },
                ts_ms=now_ms,
            )
            raise RuntimeError(
                f"意图 {intent_id} 撤单瞬间已有成交 (filled_qty={rec.filled_qty})，"
                "已保留止损并将状态置为 ACTIVE，请改走 force_exit_intent 平仓"
            )

        if rec.stop_order_id:
            await self.backend.cancel_order(rec.stop_order_id, rec.intent.symbol)
        for tp_id in rec.tp_order_ids:
            await self.backend.cancel_order(tp_id, rec.intent.symbol)
        self._set_status(rec, IntentStatus.CLOSED)
        rec.updated_ts_ms = now_ms
        self.store.upsert_intent_with_event(rec, "canceled", {}, ts_ms=now_ms)
        self._cleanup_terminal_intent_state(intent_id)
        await self._notify(
            "intent_canceled",
            "意图已撤单并关闭",
            {
                "intent_id": intent_id,
                "symbol": rec.intent.symbol,
                "direction": str(rec.intent.direction),
                "status": str(rec.status),
            },
        )
        return rec

    def _hydrate_orphan_drift_fingerprints(self) -> None:
        """重启后从 audit_events 恢复最近的持仓漂移指纹，防止未变化的漂移每 15s 重复写入。"""
        self._orphan_drift_hydrated = True
        try:
            events = self.store.list_events("__reconcile__", account_id=self.account_id)
        except Exception:  # noqa: BLE001
            return
        for ev in events:
            ev_type = ev.get("event_type")
            payload = ev.get("payload")
            if not isinstance(payload, Mapping):
                continue
            sym = payload.get("symbol")
            side = payload.get("side")
            if not sym or not side:
                continue
            d_key = (str(sym), str(side))
            if ev_type == "orphan_position_detected":
                self._last_orphan_drift_fingerprints[d_key] = (
                    str(payload.get("contracts") or ""),
                    str(payload.get("expected_contracts") or ""),
                    str(payload.get("reason") or ""),
                )
            elif ev_type == "orphan_position_resolved":
                self._last_orphan_drift_fingerprints.pop(d_key, None)

    async def reconcile_all(
        self,
        *,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
        symbols: Optional[Sequence[str]] = None,
        ts_ms: Optional[int] = None,
    ) -> ReconcileSummary:
        """启动/全局对账：扫描全部非终态意图并交叉校验交易所持仓与活动挂单。"""
        async with self._exclusive():
            return await self._reconcile_all_impl(
                precision_by_symbol=precision_by_symbol,
                default_precision=default_precision,
                symbols=symbols,
                ts_ms=ts_ms,
            )

    async def _reconcile_all_impl(
        self,
        *,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
        symbols: Optional[Sequence[str]] = None,
        ts_ms: Optional[int] = None,
    ) -> ReconcileSummary:
        if precision_by_symbol:
            self._cached_precision_by_symbol.update(precision_by_symbol)
        if symbols:
            self._cached_symbols = sorted(set(self._cached_symbols) | {str(s) for s in symbols if s})
        non_terminal = self._list_account_non_terminal_intents()
        reconciled_intents = 0
        closed_intents = 0
        missing_stop_losses: List[Dict[str, Any]] = []
        orphan_positions: List[Dict[str, Any]] = []
        orphan_orders: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        updated_records: Dict[str, IntentRecord] = {}
        missing_sl_intent_ids: set[str] = set()

        for rec in non_terminal:
            prec = (
                (precision_by_symbol or {}).get(rec.intent.symbol)
                or default_precision
                or default_precision_for_symbol(rec.intent.symbol)
            )
            cur_rec = rec
            if isinstance(self.backend, DryRunBackend):
                if not rec.dry_run:
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "reconcile_intent",
                            "error": "实盘意图无法在 DryRunBackend 中对账",
                        }
                    )
                else:
                    tracked_ids: List[str] = []
                    if rec.entry_order_id:
                        tracked_ids.extend(oid for oid in rec.entry_order_id.split(",") if oid)
                    if rec.stop_order_id:
                        tracked_ids.append(rec.stop_order_id)
                    if rec.close_order_id:
                        tracked_ids.append(rec.close_order_id)
                    tracked_ids.extend(rec.tp_order_ids)
                    if all(oid in self.backend.orders for oid in tracked_ids):
                        try:
                            cur_rec = await self.reconcile_intent(rec.intent_id, precision=prec, ts_ms=ts_ms)
                            reconciled_intents += 1
                            if cur_rec.status == IntentStatus.CLOSED:
                                closed_intents += 1
                        except Exception as exc:
                            errors.append(
                                {
                                    "intent_id": rec.intent_id,
                                    "symbol": rec.intent.symbol,
                                    "stage": "reconcile_intent",
                                    "error": str(exc),
                                }
                            )
            else:
                try:
                    cur_rec = await self.reconcile_intent(rec.intent_id, precision=prec, ts_ms=ts_ms)
                    reconciled_intents += 1
                    if cur_rec.status == IntentStatus.CLOSED:
                        closed_intents += 1
                except Exception as exc:
                    errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "reconcile_intent",
                            "error": str(exc),
                        }
                    )

            updated_records[rec.intent_id] = cur_rec

            has_open_exposure = cur_rec.status in (
                IntentStatus.ACTIVE,
                IntentStatus.CLOSING,
            ) or (
                cur_rec.status == IntentStatus.ENTERING
                and Decimal(cur_rec.filled_qty) > ZERO
            )
            if has_open_exposure and not cur_rec.stop_order_id:
                missing_sl_intent_ids.add(cur_rec.intent_id)
                missing_stop_losses.append(
                    {
                        "intent_id": cur_rec.intent_id,
                        "symbol": cur_rec.intent.symbol,
                        "filled_qty": cur_rec.filled_qty,
                        "reason": "missing_stop_order_id",
                    }
                )
                if cur_rec.intent_id not in self._flat_sl_mismatch_intent_ids:
                    self.store.record_event(
                        cur_rec.intent_id,
                        "missing_stop_loss_detected",
                        {"reason": "missing_stop_order_id", "filled_qty": cur_rec.filled_qty},
                    )

        active_records = [
            r
            for r in updated_records.values()
            if r.status not in (IntentStatus.CLOSED, IntentStatus.REJECTED, IntentStatus.EXPIRED)
        ]
        check_symbols = sorted({r.intent.symbol for r in active_records} | set(symbols or ()))

        reconcile_now_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        fetch_positions_fn = getattr(self.backend, "fetch_positions", None)
        if callable(fetch_positions_fn):
            positions_fetch_ok = True
            try:
                positions = await fetch_positions_fn()
                self._position_snapshot_cache = (reconcile_now_ms, list(positions or ()))
            except GridNotSupported as exc:
                positions_fetch_ok = False
                self.invalidate_position_snapshot_cache()
                errors.append(
                    {
                        "stage": "fetch_positions",
                        "error": f"not_supported:{exc}",
                    }
                )
                positions = []
            except Exception as exc:
                positions_fetch_ok = False
                self.invalidate_position_snapshot_cache()
                errors.append(
                    {
                        "stage": "fetch_positions",
                        "error": str(exc),
                    }
                )
                positions = []

            # P1-03 / P2-02 / AUD-RN-P1-01: 仅在 fetch_positions 成功时执行仓位漂移比对
            expected_qty_by_key = compute_expected_positions(active_records)
            _unpopulated_dry_run = (
                isinstance(self.backend, DryRunBackend)
                and not getattr(self.backend, "simulated_positions", None)
            )
            detected_drifts = (
                detect_position_drifts(
                    positions,
                    {} if _unpopulated_dry_run else expected_qty_by_key,
                    precision_by_symbol=precision_by_symbol,
                    default_precision=default_precision,
                )
                if positions_fetch_ok
                else []
            )
            if not self._orphan_drift_hydrated:
                self._hydrate_orphan_drift_fingerprints()
            current_drift_keys: Set[Tuple[str, str]] = set()
            for item in detected_drifts:
                is_surplus_item = str(item.get("drift_direction") or "").lower() == "surplus"
                # P0-04: 仅在显式允许外部盈余仓位 (allow_external_surplus_positions=True) 时抑制双轨告警
                _suppress_surplus_orphan = bool(
                    is_surplus_item
                    and self.virtual_ledger is not None
                    and self.config.allow_external_surplus_positions
                )
                if not _suppress_surplus_orphan:
                    orphan_positions.append(item)
                d_key = (str(item["symbol"]), str(item["side"]))
                d_fp = (
                    str(item["contracts"]),
                    str(item["expected_contracts"]),
                    str(item["reason"]),
                )
                current_drift_keys.add(d_key)
                if self._last_orphan_drift_fingerprints.get(d_key) != d_fp:
                    self._last_orphan_drift_fingerprints[d_key] = d_fp
                    if not _suppress_surplus_orphan:
                        self.store.record_event(
                            "__reconcile__",
                            "orphan_position_detected",
                            {
                                "symbol": item["symbol"],
                                "side": item["side"],
                                "contracts": item["contracts"],
                                "expected_contracts": item["expected_contracts"],
                                "drift": item["drift"],
                                "drift_direction": item.get("drift_direction"),
                                "severity": item.get("severity"),
                                "reason": item["reason"],
                            },
                            account_id=self.account_id,
                        )
            if positions_fetch_ok:
                for r_key in [
                    k for k in list(self._last_orphan_drift_fingerprints)
                    if k not in current_drift_keys
                ]:
                    prev_fp = self._last_orphan_drift_fingerprints.pop(r_key, None)
                    self.store.record_event(
                        "__reconcile__",
                        "orphan_position_resolved",
                        {
                            "symbol": r_key[0],
                            "side": r_key[1],
                            "previous_contracts": prev_fp[0] if prev_fp else None,
                            "previous_expected_contracts": prev_fp[1] if prev_fp else None,
                            "previous_reason": prev_fp[2] if prev_fp else None,
                        },
                        account_id=self.account_id,
                    )

            if positions_fetch_ok and self.virtual_ledger is not None:
                vl_default_sym = getattr(self.virtual_ledger, "symbol", None)
                vl_sym_candidates: set[str] = set()
                if vl_default_sym:
                    vl_sym_candidates.add(vl_default_sym)
                vl_sym_candidates.update(s for s in check_symbols if s)
                vl_positions_map = getattr(self.virtual_ledger, "positions", None)
                if isinstance(vl_positions_map, Mapping):
                    vl_sym_candidates.update(
                        p.symbol
                        for p in vl_positions_map.values()
                        if getattr(p, "is_open", False) and getattr(p, "symbol", None)
                    )
                vl_sym_candidates.update(
                    ep.symbol
                    for ep in positions
                    if getattr(ep, "symbol", None) and abs(ep.contracts) > ZERO
                )
                vl_symbols = sorted(vl_sym_candidates) if vl_sym_candidates else [vl_default_sym]
                first_failed_vl_report = None
                next_blocked_legs: Set[Tuple[str, str]] = {
                    leg for leg in self._shortfall_blocked_legs if leg[0] not in vl_symbols
                }
                for vl_sym in vl_symbols:
                    vl_prec = (
                        (precision_by_symbol or {}).get(vl_sym)
                        or default_precision
                        or default_precision_for_symbol(vl_sym or "")
                    )
                    _eff_strict_pause = bool(
                        self.config.strict_account_pause_on_drift
                        or not self.allow_virtual_subledger_concurrency
                    )
                    vl_report = self.virtual_ledger.reconcile_with_exchange(
                        positions,
                        symbol=vl_sym,
                        amount_step=vl_prec.amount_step,
                        hedge_mode=self.hedge_mode,
                        mark_price=self._last_mark_prices.get(vl_sym),
                        strict_account_pause_on_drift=_eff_strict_pause,
                        allow_external_surplus_positions=self.config.allow_external_surplus_positions,
                    )
                    rep_dict = vl_report.to_dict()

                    # 1) SURPLUS_WARNING: 去重告警，不暂停整账户
                    surplus_legs = getattr(vl_report, "surplus_legs", ()) or ()
                    for s_sym, s_side in surplus_legs:
                        s_key = (str(s_sym), str(s_side))
                        s_fp = (
                            str(vl_report.exchange_long_qty if s_side == "long" else (vl_report.exchange_short_qty if s_side == "short" else vl_report.exchange_net_qty)),
                            str(vl_report.virtual_long_qty if s_side == "long" else (vl_report.virtual_short_qty if s_side == "short" else vl_report.virtual_net_qty)),
                        )
                        if self._last_surplus_warning_fingerprints.get(s_key) != s_fp:
                            self._last_surplus_warning_fingerprints[s_key] = s_fp
                            self.store.record_event(
                                "__reconcile__",
                                "virtual_ledger_surplus_warning",
                                {
                                    **rep_dict,
                                    "surplus_symbol": s_sym,
                                    "surplus_side": s_side,
                                    "drift_direction": "surplus",
                                    "severity": "warning",
                                },
                                ts_ms=reconcile_now_ms,
                                account_id=self.account_id,
                            )
                            await self._notify(
                                "warning",
                                f"{self._mode_tag()} 虚拟子账本盈余告警 ({s_sym} {s_side})，账号继续运行",
                                {
                                    "symbol": s_sym,
                                    "side": s_side,
                                    "drift_direction": "surplus",
                                    "reasons": list(vl_report.reasons),
                                },
                            )
                    if not surplus_legs:
                        for stale_k in [k for k in list(self._last_surplus_warning_fingerprints) if k[0] == vl_sym]:
                            self._last_surplus_warning_fingerprints.pop(stale_k, None)

                    # 2) SHORTFALL_BLOCKED: 单腿 L1 阻断 + 失效快照缓存；仅 auto_paused=True 时暂停整账户
                    blocked_legs = tuple(getattr(vl_report, "blocked_legs", ()) or ())
                    if blocked_legs:
                        if first_failed_vl_report is None:
                            first_failed_vl_report = vl_report
                        self.invalidate_position_snapshot_cache()
                        for b_sym, b_side in blocked_legs:
                            next_blocked_legs.add((str(b_sym), str(b_side)))
                        orphan_positions.append(
                            {
                                "symbol": vl_report.symbol,
                                "side": blocked_legs[0][1] if len(blocked_legs) == 1 else ("hedge" if vl_report.hedge_mode else "net"),
                                "contracts": str(vl_report.exchange_net_qty),
                                "expected_contracts": str(vl_report.virtual_net_qty),
                                "drift": str(max(vl_report.long_drift, vl_report.short_drift, vl_report.net_drift)),
                                "drift_direction": "shortfall",
                                "severity": "blocking",
                                "blocked_legs": [list(leg) for leg in blocked_legs],
                                "reason": "virtual_ledger_drift:" + ";".join(vl_report.reasons),
                            }
                        )
                        self.store.record_event(
                            "__reconcile__",
                            "virtual_ledger_shortfall_blocked",
                            rep_dict,
                            ts_ms=reconcile_now_ms,
                            account_id=self.account_id,
                        )
                    if vl_report.auto_paused:
                        if first_failed_vl_report is None:
                            first_failed_vl_report = vl_report
                        _vl_pause_reason = (
                            "virtual_ledger_surplus_drift"
                            if (surplus_legs and not self.config.allow_external_surplus_positions and not blocked_legs)
                            else "virtual_ledger_drift"
                        )
                        self.pause(reason=_vl_pause_reason)
                        self.store.record_event(
                            "__reconcile__",
                            "virtual_ledger_drift_paused",
                            rep_dict,
                            ts_ms=reconcile_now_ms,
                            account_id=self.account_id,
                        )
                        _vl_notify_payload = dict(rep_dict)
                        _vl_notify_payload["mode"] = self._mode_tag()
                        _vl_notify_payload["reason"] = "virtual_ledger_drift:" + ";".join(
                            vl_report.reasons
                        )
                        await self._notify(
                            "runner_paused",
                            f"{_vl_notify_payload['mode']} 虚拟子账本与交易所仓位漂移 ({vl_report.symbol})，已自动暂停执行",
                            _vl_notify_payload,
                        )
                self._shortfall_blocked_legs = next_blocked_legs
                if first_failed_vl_report is not None:
                    self.virtual_ledger.last_reconcile = first_failed_vl_report

        fetch_open_orders_fn = getattr(self.backend, "fetch_open_orders", None)
        if callable(fetch_open_orders_fn):
            for sym in check_symbols:
                try:
                    open_orders = await fetch_open_orders_fn(sym)
                except Exception as exc:
                    errors.append(
                        {
                            "symbol": sym,
                            "stage": "fetch_open_orders",
                            "error": str(exc),
                        }
                    )
                    continue

                open_ids = {o.id for o in open_orders}
                open_orders_by_id = {o.id: o for o in open_orders if o.id}
                sym_records = [r for r in active_records if r.intent.symbol == sym]
                known_ids: set[str] = set()
                for r in sym_records:
                    if r.entry_order_id:
                        known_ids.update(oid for oid in r.entry_order_id.split(",") if oid)
                    if r.stop_order_id:
                        known_ids.add(r.stop_order_id)
                    if r.close_order_id:
                        known_ids.add(r.close_order_id)
                    known_ids.update(r.tp_order_ids)

                    has_open_exposure = r.status in (
                        IntentStatus.ACTIVE,
                        IntentStatus.CLOSING,
                    ) or (
                        r.status == IntentStatus.ENTERING
                        and Decimal(r.filled_qty) > ZERO
                    )
                    can_verify_sl = (
                        not isinstance(self.backend, DryRunBackend)
                        or (r.stop_order_id is not None and r.stop_order_id in self.backend.orders)
                    )
                    if (
                        has_open_exposure
                        and r.stop_order_id is not None
                        and can_verify_sl
                        and r.stop_order_id not in open_ids
                        and r.intent_id not in missing_sl_intent_ids
                    ):
                        sl_still_open = False
                        sl_fetch_transient_error = False
                        try:
                            sl_check = await self.backend.fetch_order(r.stop_order_id, sym)
                            sl_still_open = sl_check.status == OrderStatus.OPEN
                        except Exception as sl_exc:
                            if self._is_order_not_found_error(sl_exc):
                                sl_still_open = False
                            else:
                                sl_fetch_transient_error = True
                                self._record_api_error("reconcile_verify_stop_order", str(sl_exc), exc=sl_exc)
                                errors.append(
                                    {
                                        "intent_id": r.intent_id,
                                        "symbol": sym,
                                        "stage": "verify_stop_order",
                                        "error": str(sl_exc),
                                    }
                                )

                        if not sl_still_open and not sl_fetch_transient_error:
                            missing_sl_intent_ids.add(r.intent_id)
                            missing_stop_losses.append(
                                {
                                    "intent_id": r.intent_id,
                                    "symbol": sym,
                                    "stop_order_id": r.stop_order_id,
                                    "filled_qty": r.filled_qty,
                                    "reason": "stop_order_not_open_on_exchange",
                                }
                            )
                            if r.intent_id not in self._flat_sl_mismatch_intent_ids:
                                self.store.record_event(
                                    r.intent_id,
                                    "missing_stop_loss_detected",
                                    {
                                        "stop_order_id": r.stop_order_id,
                                        "reason": "stop_order_not_open_on_exchange",
                                    },
                                )
                    elif (
                        has_open_exposure
                        and r.stop_order_id is not None
                        and can_verify_sl
                        and r.stop_order_id in open_orders_by_id
                        and r.intent_id not in missing_sl_intent_ids
                    ):
                        # P0-02: 核验活跃 SL 覆盖数量 open_sl.amount >= expected_rem_qty - amount_step
                        _open_sl = open_orders_by_id[r.stop_order_id]
                        _prec_sl = (
                            (precision_by_symbol or {}).get(sym)
                            or default_precision
                            or default_precision_for_symbol(sym)
                        )
                        _exp_rem = r.remaining_qty
                        if _open_sl.amount < _exp_rem - _prec_sl.amount_step:
                            r.sl_covered_qty = str(_open_sl.amount)
                            r.updated_ts_ms = reconcile_now_ms
                            self.store.upsert_intent(r)
                            self.store.record_event(
                                r.intent_id,
                                "stop_loss_undercovered_detected",
                                {
                                    "stop_order_id": r.stop_order_id,
                                    "open_sl_amount": str(_open_sl.amount),
                                    "expected_rem_qty": str(_exp_rem),
                                },
                                ts_ms=reconcile_now_ms,
                                account_id=self.account_id,
                            )
                            if self.config.missing_stop_loss_policy != "none":
                                _resized = await self._reconcile_intent_impl(
                                    r.intent_id,
                                    precision=_prec_sl,
                                    ts_ms=reconcile_now_ms,
                                )
                                if _resized is not None:
                                    updated_records[r.intent_id] = _resized
                        elif Decimal(getattr(r, "sl_covered_qty", "0") or "0") <= ZERO and _open_sl.amount > ZERO:
                            # 旧库存量意图原 SL 覆盖充足：回填 sl_covered_qty，避免误替换原 SL
                            r.sl_covered_qty = str(_open_sl.amount)
                            r.updated_ts_ms = reconcile_now_ms
                            self.store.upsert_intent(r)
                            updated_records[r.intent_id] = r

                for o in open_orders:
                    if o.id not in known_ids:
                        orphan_orders.append(
                            {
                                "symbol": sym,
                                "order_id": o.id,
                                "client_id": o.client_id,
                                "side": str(o.side),
                                "amount": str(o.amount),
                                "price": str(o.price) if o.price is not None else None,
                            }
                        )

        # 审计 P0-3 续：检测到裸仓后按配置自愈（补挂止损 / 强制平仓）。
        if missing_sl_intent_ids and self.config.missing_stop_loss_policy != "none":
            heal_now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)
            for intent_id in sorted(missing_sl_intent_ids):
                rec = updated_records.get(intent_id) or self.store.get_intent(intent_id)
                if rec is None:
                    continue
                if rec.status in (IntentStatus.CLOSED, IntentStatus.REJECTED, IntentStatus.EXPIRED):
                    continue
                prec = (
                    (precision_by_symbol or {}).get(rec.intent.symbol)
                    or default_precision
                    or default_precision_for_symbol(rec.intent.symbol)
                )
                healed = await self._heal_missing_stop_loss(rec, prec, heal_now_ms)
                if healed is not None:
                    updated_records[intent_id] = healed
                    if healed.status == IntentStatus.CLOSED:
                        closed_intents += 1

        return ReconcileSummary(
            checked_intents=len(non_terminal),
            reconciled_intents=reconciled_intents,
            closed_intents=closed_intents,
            missing_stop_losses=tuple(missing_stop_losses),
            orphan_positions=tuple(orphan_positions),
            orphan_orders=tuple(orphan_orders),
            errors=tuple(errors),
        )

    async def _heal_missing_stop_loss(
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
        if rec.intent_id in self._flat_sl_mismatch_intent_ids:
            return None
        policy = self.config.missing_stop_loss_policy
        filled = Decimal(rec.filled_qty)
        tp_filled = ZERO
        tp_ords: List[OrderResult] = []
        tp_fetch_incomplete = False
        for tp_id in rec.tp_order_ids:
            tp_ord = await self._safe_fetch_order(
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
        self.invalidate_position_snapshot_cache()
        _expected_side_heal = "long" if rec.intent.direction == TradeDirection.LONG else "short"
        _is_plain_empty_dry_run = (
            type(self.backend) is DryRunBackend
            and not getattr(self.backend, "simulated_positions", None)
        )
        if not _is_plain_empty_dry_run and callable(getattr(self.backend, "fetch_positions", None)):
            _fresh_positions = await self.get_positions_snapshot(
                symbol=rec.intent.symbol,
                force_refresh=True,
                now_ms=now_ms,
            )
            if _fresh_positions is not None:
                _ex_leg_qty = _extract_leg_position_qty(
                    _fresh_positions, rec.intent.symbol, _expected_side_heal
                )
                if _ex_leg_qty <= ZERO and (
                    self.virtual_ledger is not None
                    or (rec.intent.symbol, _expected_side_heal) in self._shortfall_blocked_legs
                ):
                    # 全量短缺（Q_ex == 0）：安全收口，不再向交易所发送必拒的 reduceOnly 止损/平仓单
                    self._flat_sl_mismatch_intent_ids.add(rec.intent_id)
                    self.store.record_event(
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
                    self.store.record_event(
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
                    self.store.record_event(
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
                    self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
                    # P1-01: 确认交易所仓位归零并核销虚拟账本后，同步在 SQLite 将意图置为 CLOSED
                    # 并清理终态资源，释放 max_open_positions 与 D3 单策略持仓互斥锁。
                    self._set_status(rec, IntentStatus.CLOSED)
                    rec.closed_qty = rec.filled_qty
                    rec.stop_order_id = None
                    rec.sl_covered_qty = "0"
                    rec.reject_reason = "shortfall_external_closed_writeoff"
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    self._cleanup_terminal_intent_state(rec.intent_id)
                    if self.config.strict_account_pause_on_drift or (
                        (rec.intent.symbol, _expected_side_heal) not in self._shortfall_blocked_legs
                        and self.virtual_ledger is None
                    ):
                        self.pause(reason="missing_sl_position_mismatch")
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
                        self.store.record_event(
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
                suffix=f"h{len(self.store.list_events(rec.intent_id))}",
                stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                hedge_mode=self.hedge_mode,
                client_id_prefix=self.client_id_prefix,
            )
            if sl_req.qty > ZERO:
                if isinstance(rec.client_order_ids, dict) and sl_req.client_id:
                    rec.client_order_ids["sl_cid"] = sl_req.client_id
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                sl_rejected_no_pos = False
                sl_res_for_check: Optional[OrderResult] = None
                try:
                    sl_res = await self.backend.place_order(sl_req)
                    sl_res_for_check = sl_res
                    _ensure_sl_order_accepted(sl_res)
                    rec.stop_order_id = sl_res.id
                    rec.sl_covered_qty = str(sl_req.qty)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    self.store.record_event(
                        rec.intent_id,
                        "missing_stop_loss_healed",
                        {"policy": "replace", "stop_order_id": sl_res.id, "qty": str(sl_req.qty)},
                        ts_ms=now_ms,
                    )
                    await self._notify(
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
                    self._record_api_error("heal_place_stop_loss", str(exc), exc=exc)
                    self.store.record_event(
                        rec.intent_id,
                        "missing_stop_loss_heal_failed",
                        {"policy": "replace", "error": str(exc)},
                        ts_ms=now_ms,
                    )
                    # 若因无持仓被拒（reduce_only_no_position / -2022），且后端确认该方向仓位为 0：
                    # 不再调用 _emergency_close_unprotected，也不留给 15s reconcile 死循环，直接 Fail-Closed 暂停。
                    if sl_rejected_no_pos:
                        fetch_pos_fn = getattr(self.backend, "fetch_positions", None)
                        if callable(fetch_pos_fn):
                            expected_side = (
                                "long" if rec.intent.direction == TradeDirection.LONG else "short"
                            )
                            backend_positions = await self.get_positions_snapshot(
                                symbol=rec.intent.symbol,
                                force_refresh=True,
                                now_ms=now_ms,
                            )
                            if backend_positions is not None:
                                leg_qty = _extract_leg_position_qty(
                                    backend_positions, rec.intent.symbol, expected_side
                                )
                                if leg_qty <= ZERO:
                                    self._flat_sl_mismatch_intent_ids.add(rec.intent_id)
                                    self.store.record_event(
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
                                    self.pause(reason="missing_sl_position_mismatch")
                                    return None
                    # 补挂失败必须降级为平仓，不能留着裸仓。

        return await self._emergency_close_unprotected(
            rec,
            qty=rem_qty,
            reason=f"missing_stop_loss_{policy}",
            error=None,
            now_ms=now_ms,
            contract_size=precision.contract_size or ONE,
            prior_exit_orders=tp_ords,
        )

    @staticmethod
    def _maker_chase_target_price(
        direction: TradeDirection,
        ticker: Any,
        tick: Decimal,
    ) -> Optional[Decimal]:
        return maker_chase_target_price(direction, ticker, tick)

    @staticmethod
    def _taker_chase_target_price(
        direction: TradeDirection,
        ticker: Any,
        tick: Decimal,
    ) -> Optional[Decimal]:
        return taker_chase_target_price(direction, ticker, tick)

    def _clamp_chase_price(
        self,
        intent: TradeIntent,
        target_px: Decimal,
        base_px: Decimal,
        tick: Decimal,
    ) -> Optional[Decimal]:
        return clamp_chase_price(
            intent,
            target_px,
            base_px,
            tick,
            max_slippage_pct=self.config.chase_max_slippage_pct,
        )

    def _get_maker_executor(self) -> MakerEntryExecutor:
        """返回与当前 backend / config / client_id_prefix 同步的统一 Maker 执行器。"""
        if (
            self._maker_executor.backend is not self.backend
            or self._maker_executor.config is not self.config
            or self._maker_executor.client_id_prefix != self.client_id_prefix
        ):
            self._maker_executor = MakerEntryExecutor(
                self.backend,
                self.config,
                client_id_prefix=self.client_id_prefix,
            )
        return self._maker_executor

    def _record_entry_reconciliation_required(
        self,
        rec: IntentRecord,
        outcome: MakerPlaceOutcome,
        *,
        now_ms: int,
        stage: str,
    ) -> None:
        """AUD-EX-P0-07: Persist ambiguous entry client_id and record reconciliation event."""
        cid = outcome.used_client_id
        if not isinstance(rec.client_order_ids, dict):
            rec.client_order_ids = {}
        if cid:
            pending = list(rec.client_order_ids.get("pending_reconcile_cids") or [])
            if cid not in pending:
                pending.append(cid)
            rec.client_order_ids["pending_reconcile_cids"] = pending
            entry_cids = list(rec.client_order_ids.get("entry_cids") or [])
            if cid not in entry_cids:
                entry_cids.append(cid)
            rec.client_order_ids["entry_cids"] = entry_cids
            rec.client_order_ids["entry_cid"] = cid
        rec.updated_ts_ms = now_ms
        self.store.upsert_intent(rec)
        self.store.record_event(
            rec.intent_id,
            "entry_reconciliation_required",
            {
                "client_id": cid,
                "stage": stage,
                "reason": outcome.reason or outcome.status.value,
                "error": str(outcome.error) if outcome.error is not None else None,
            },
            ts_ms=now_ms,
        )

    async def _place_entry_with_post_only_retry(
        self,
        ord_req: PlannedOrder,
        *,
        intent: TradeIntent,
        precision: MarketPrecision,
        now_ms: int,
        attempt_seq: int = 1,
        allow_taker_fallback: Optional[bool] = None,
    ) -> OrderResult:
        """兼容薄封装：委托统一 MakerEntryExecutor 执行下单与即时重算。"""
        eff_allow_taker = (
            bool(self.config.chase_fallback_to_taker)
            if allow_taker_fallback is None
            else bool(allow_taker_fallback)
        )
        outcome = await self._get_maker_executor().place_entry_order(
            ord_req,
            intent=intent,
            precision=precision,
            attempt_seq=attempt_seq,
            allow_immediate_reprice=True,
            allow_taker_fallback=eff_allow_taker,
        )
        if outcome.status == MakerPlaceStatus.PLACED and outcome.order is not None:
            if outcome.repriced:
                self.store.record_event(
                    intent.intent_id,
                    "entry_post_only_repriced",
                    {
                        "old_price": str(ord_req.price),
                        "new_price": str(outcome.used_price),
                        "order_id": outcome.order.id,
                    },
                    ts_ms=now_ms,
                )
            if outcome.fallback_taker:
                self.store.record_event(
                    intent.intent_id,
                    "entry_post_only_fallback_taker",
                    {"price": str(outcome.used_price), "order_id": outcome.order.id},
                    ts_ms=now_ms,
                )
            return outcome.order
        if outcome.status == MakerPlaceStatus.RECONCILIATION_REQUIRED:
            rec_existing = self.store.get_intent(intent.intent_id)
            if rec_existing is not None:
                self._record_entry_reconciliation_required(
                    rec_existing,
                    outcome,
                    now_ms=now_ms,
                    stage="place_entry_with_post_only_retry",
                )
            else:
                self.store.record_event(
                    intent.intent_id,
                    "entry_reconciliation_required",
                    {
                        "client_id": outcome.used_client_id,
                        "stage": "place_entry_with_post_only_retry",
                        "reason": outcome.reason or outcome.status.value,
                        "error": str(outcome.error) if outcome.error is not None else None,
                    },
                    ts_ms=now_ms,
                )
        if outcome.error is not None:
            raise outcome.error
        raise RuntimeError(outcome.reason or outcome.status.value)

    async def _chase_entering_intents(
        self,
        now_ms: int,
        *,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
    ) -> List[Dict[str, Any]]:
        """对未成交的 ENTERING Maker 限价单执行有界追价（统一委托 MakerEntryExecutor）。"""
        errors: List[Dict[str, Any]] = []
        if self._paused:
            return errors
        if not self.config.chase_enabled:
            return errors
        fetch_ticker_fn = getattr(self.backend, "fetch_ticker", None)
        if self._public_ws_pool is None and not callable(fetch_ticker_fn):
            return errors

        maker_exec = self._get_maker_executor()
        interval_ms = int(self.config.chase_interval_sec * 1000)
        for rec in self._list_account_non_terminal_intents():
            if rec.intent_id in self._inflight_intents:
                continue
            if rec.status != IntentStatus.ENTERING:
                continue
            # AUD-EX-P0-07: Never chase / place duplicate attempt_seq while ambiguous entry awaits reconcile
            if isinstance(rec.client_order_ids, Mapping) and rec.client_order_ids.get("pending_reconcile_cids"):
                continue
            if rec.intent.execution_mode not in (ExecutionMode.BRACKET, ExecutionMode.TWAP_CHASE):
                continue
            if isinstance(self.backend, DryRunBackend) and not rec.dry_run:
                continue

            if rec.intent_id not in self._chase_counts:
                self._chase_counts[rec.intent_id] = sum(
                    1
                    for ev in self.store.list_events(rec.intent_id)
                    if ev.get("event_type") in ("entry_chased", "entry_post_only_deferred")
                )
            chase_count = self._chase_counts[rec.intent_id]
            entry_ids = [oid for oid in (rec.entry_order_id or "").split(",") if oid]

            if not entry_ids:
                if Decimal(rec.filled_qty) > ZERO:
                    continue
                if chase_count >= self.config.chase_max_reprices:
                    rec.sync_entry_order_ids([])
                    if isinstance(rec.client_order_ids, dict):
                        rec.client_order_ids["entry_cids"] = []
                    self._set_status(rec, IntentStatus.CLOSED)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    self.store.record_event(
                        rec.intent_id,
                        "entries_terminated_unfilled",
                        {"entry_order_ids": []},
                        ts_ms=now_ms,
                    )
                    self._cleanup_terminal_intent_state(rec.intent_id)
                    await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=False)
                    continue

            if chase_count >= self.config.chase_max_reprices:
                continue

            last_ts = self._last_chase_ts_ms.get(rec.intent_id)
            if last_ts is not None and (now_ms - last_ts) < interval_ms:
                continue

            prec = (
                (precision_by_symbol or {}).get(rec.intent.symbol)
                or default_precision
                or default_precision_for_symbol(rec.intent.symbol)
            )
            tick = prec.price_tick
            min_step = tick * Decimal(self.config.chase_min_step_ticks)

            try:
                ticker = await self._fetch_ticker_prefer_ws(rec.intent.symbol)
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
                self.config.chase_fallback_to_taker
                and chase_seq >= self.config.chase_max_reprices
            )
            raw_target = (
                self._taker_chase_target_price(rec.intent.direction, ticker, tick)
                if is_taker_fallback
                else self._maker_chase_target_price(rec.intent.direction, ticker, tick)
            )

            async def _defer_empty_entry(reason: str) -> None:
                """P0-3：无挂单轨道前置越界/最小量不足/Post-Only 被拒统一计次并按上限安静收敛。"""
                self._chase_counts[rec.intent_id] = chase_seq
                self._last_chase_ts_ms[rec.intent_id] = now_ms
                self.store.record_event(
                    rec.intent_id,
                    "entry_post_only_deferred",
                    {
                        "chase_seq": chase_seq,
                        "reason": reason,
                        "post_only": not is_taker_fallback,
                    },
                    ts_ms=now_ms,
                )
                if chase_seq >= self.config.chase_max_reprices:
                    rec.sync_entry_order_ids([])
                    if isinstance(rec.client_order_ids, dict):
                        rec.client_order_ids["entry_cids"] = []
                    self._set_status(rec, IntentStatus.CLOSED)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                    self.store.record_event(
                        rec.intent_id,
                        "entries_terminated_unfilled",
                        {
                            "entry_order_ids": [],
                            "reason": reason,
                            "chase_seq": chase_seq,
                        },
                        ts_ms=now_ms,
                    )
                    self._cleanup_terminal_intent_state(rec.intent_id)
                    await self._notify_audit_entry_outcome(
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
                target_px = self._clamp_chase_price(rec.intent, raw_target, base_px, tick)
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
                    position_side=self._effective_position_side(rec.intent),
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
                self._observe_order_latency(_ch1_latency_ms)
                if outcome.status == MakerPlaceStatus.RECONCILIATION_REQUIRED:
                    self._record_entry_reconciliation_required(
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
                    self.store.record_event(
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
                    self.store.record_event(
                        rec.intent_id,
                        "entry_post_only_fallback_taker",
                        {"price": str(used_px), "order_id": placed.id},
                        ts_ms=now_ms,
                    )

                rec.sync_entry_order_ids([placed.id] if placed.id else [])
                if isinstance(rec.client_order_ids, dict) and outcome.used_client_id:
                    rec.client_order_ids["entry_cids"] = [outcome.used_client_id]
                self._chase_counts[rec.intent_id] = chase_seq
                self._last_chase_ts_ms[rec.intent_id] = now_ms
                self.store.record_event(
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
                    self._set_status(rec, IntentStatus.ACTIVE)
                    if rec.activated_ts_ms is None:
                        rec.activated_ts_ms = now_ms
                    await self._record_telemetry_fill(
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
                    await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)
                    sl_req = _build_sl_order(
                        rec.intent,
                        placed.filled,
                        rec.intent.stop_loss,
                        prec,
                        suffix=f"c{chase_seq}",
                        stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                        client_id_prefix=self.client_id_prefix,
                        hedge_mode=self.hedge_mode,
                    )
                    if sl_req.qty > ZERO:
                        try:
                            sl_res = await self.backend.place_order(sl_req)
                            _ensure_sl_order_accepted(sl_res)
                            rec.stop_order_id = sl_res.id
                            rec.sl_covered_qty = str(sl_req.qty)
                            sl_covered_qty = placed.filled
                        except Exception as sl_exc:  # noqa: BLE001 - P0-04 追价成交后挂止损失败立即紧急平仓
                            self._record_api_error("chase_place_stop_loss", str(sl_exc), exc=sl_exc)
                            errors.append(
                                {
                                    "intent_id": rec.intent_id,
                                    "symbol": rec.intent.symbol,
                                    "stage": "chase_place_stop_loss",
                                    "error": str(sl_exc),
                                }
                            )
                            rec.updated_ts_ms = now_ms
                            self.store.upsert_intent(rec)
                            await self._emergency_close_unprotected(
                                rec,
                                qty=sl_req.qty,
                                reason="chase_stop_loss_placement_failed",
                                error=str(sl_exc),
                                now_ms=now_ms,
                                contract_size=prec.contract_size or ONE,
                            )
                            continue
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent(rec)
                if rec.status == IntentStatus.ACTIVE:
                    _ch2_rem = max(
                        ZERO, Decimal(rec.filled_qty) - Decimal(getattr(rec, "closed_qty", "0") or "0")
                    )
                    if _ch2_rem > ZERO:
                        await self._sync_virtual_ledger_open(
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
                            client_id_prefix=self.client_id_prefix,
                            hedge_mode=self.hedge_mode,
                        ):
                            tp_res = await self.backend.place_order(tp_req)
                            if tp_res.id:
                                tp_ids.append(tp_res.id)
                        if tp_ids:
                            rec.tp_order_ids = tp_ids
                            rec.updated_ts_ms = now_ms
                            self.store.upsert_intent(rec)
                    self.store.record_event(
                        rec.intent_id,
                        "entry_filled",
                        {"filled_qty": rec.filled_qty, "avg_entry_price": rec.avg_entry_price},
                        ts_ms=now_ms,
                    )
                    await self._notify(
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
                    e_ord = await self.backend.fetch_order(oid, rec.intent.symbol)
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
                target_px = self._clamp_chase_price(rec.intent, raw_target, base_px, tick)
                if target_px is None:
                    any_slippage_oob = True
                    updated_ids.append(oid)
                    continue

                if self.config.chase_max_slippage_pct > ZERO and base_px > ZERO:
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
                    cancel_res = await self.backend.cancel_order(oid, rec.intent.symbol)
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
                    self._set_status(rec, IntentStatus.ACTIVE)
                    if rec.activated_ts_ms is None:
                        rec.activated_ts_ms = now_ms
                    await self._record_telemetry_fill(
                        rec,
                        cancel_res,
                        fill_role="ENTRY",
                        ref_price=rec.intent.entry_price or cur_px,
                        ts_ms=now_ms,
                        contract_size=prec.contract_size or ONE,
                        chase_attempts=chase_seq,
                        extra={"path": "chase_cancel_filled"},
                    )
                    await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)
                    rec.updated_ts_ms = now_ms
                    if rec.stop_order_id is None:
                        sl_req = _build_sl_order(
                            rec.intent,
                            new_filled,
                            rec.intent.stop_loss,
                            prec,
                            suffix=f"c{chase_seq}",
                            stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                            client_id_prefix=self.client_id_prefix,
                            hedge_mode=self.hedge_mode,
                        )
                        if sl_req.qty > ZERO:
                            try:
                                sl_res = await self.backend.place_order(sl_req)
                                _ensure_sl_order_accepted(sl_res)
                                rec.stop_order_id = sl_res.id
                                rec.sl_covered_qty = str(sl_req.qty)
                                sl_covered_qty = new_filled
                            except Exception as sl_exc:  # noqa: BLE001 - P0-04
                                self._record_api_error("chase_place_stop_loss", str(sl_exc), exc=sl_exc)
                                errors.append(
                                    {
                                        "intent_id": rec.intent_id,
                                        "symbol": rec.intent.symbol,
                                        "stage": "chase_place_stop_loss",
                                        "error": str(sl_exc),
                                    }
                                )
                                rec.updated_ts_ms = now_ms
                                self.store.upsert_intent(rec)
                                await self._emergency_close_unprotected(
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
                    position_side=self._effective_position_side(rec.intent),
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
                self._observe_order_latency(_ch2_latency_ms)
                if outcome.status == MakerPlaceStatus.RECONCILIATION_REQUIRED:
                    self._record_entry_reconciliation_required(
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
                    self.store.record_event(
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
                    self.store.record_event(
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
                    self.store.record_event(
                        rec.intent_id,
                        "entry_chase_failed",
                        {"old_order_id": oid, "old_price": str(cur_px), "target_price": str(target_px)},
                        ts_ms=now_ms,
                    )
                    continue

                used_px = outcome.used_price or target_px
                if outcome.repriced:
                    self.store.record_event(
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
                    self.store.record_event(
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

                self.store.record_event(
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
                    self._set_status(rec, IntentStatus.ACTIVE)
                    if rec.activated_ts_ms is None:
                        rec.activated_ts_ms = now_ms
                    await self._record_telemetry_fill(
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
                    await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)

            if not any_slippage_oob:
                self._set_oob_count(rec, 0)
            elif (
                not chased_any
                and not deferred_any
                and already_filled <= ZERO
                and rec.status == IntentStatus.ENTERING
                and self.config.chase_max_oob_checks > 0
            ):
                oob_seq = self._get_oob_count(rec) + 1
                self._set_oob_count(rec, oob_seq)
                self._last_chase_ts_ms[rec.intent_id] = now_ms
                self.store.record_event(
                    rec.intent_id,
                    "entry_chase_slippage_oob",
                    {
                        "oob_seq": oob_seq,
                        "max_oob_checks": self.config.chase_max_oob_checks,
                        "raw_target": str(raw_target),
                        "max_slippage_pct": str(self.config.chase_max_slippage_pct),
                    },
                    ts_ms=now_ms,
                )
                if oob_seq >= self.config.chase_max_oob_checks:
                    remaining_ids: List[str] = []
                    oob_filled = Decimal(rec.filled_qty)
                    for cancel_oid in list(updated_ids):
                        try:
                            c_res = await self.backend.cancel_order(cancel_oid, rec.intent.symbol)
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
                        self._set_status(rec, IntentStatus.ACTIVE)
                        if rec.activated_ts_ms is None:
                            rec.activated_ts_ms = now_ms
                        rec.updated_ts_ms = now_ms
                        self.store.upsert_intent(rec)
                        await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=True)
                    elif not remaining_ids:
                        rec.sync_entry_order_ids([])
                        if isinstance(rec.client_order_ids, dict):
                            rec.client_order_ids["entry_cids"] = []
                        self._set_status(rec, IntentStatus.CLOSED)
                        rec.updated_ts_ms = now_ms
                        self.store.upsert_intent(rec)
                        self.store.record_event(
                            rec.intent_id,
                            "entries_terminated_unfilled",
                            {
                                "entry_order_ids": [],
                                "reason": "chase_slippage_oob_exceeded",
                                "oob_seq": oob_seq,
                            },
                            ts_ms=now_ms,
                        )
                        self._cleanup_terminal_intent_state(rec.intent_id)
                        await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=False)
                        continue

            if chased_any or deferred_any:
                self._chase_counts[rec.intent_id] = chase_seq
                self._last_chase_ts_ms[rec.intent_id] = now_ms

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
                self.store.upsert_intent(rec)

            if (
                deferred_any
                and not updated_ids
                and not (isinstance(rec.client_order_ids, Mapping) and rec.client_order_ids.get("pending_reconcile_cids"))
                and Decimal(rec.filled_qty) <= ZERO
                and rec.status == IntentStatus.ENTERING
                and chase_seq >= self.config.chase_max_reprices
            ):
                self._set_status(rec, IntentStatus.CLOSED)
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent(rec)
                self.store.record_event(
                    rec.intent_id,
                    "entries_terminated_unfilled",
                    {
                        "entry_order_ids": [],
                        "reason": last_deferred_reason or "post_only_rejected",
                        "chase_seq": chase_seq,
                    },
                    ts_ms=now_ms,
                )
                self._cleanup_terminal_intent_state(rec.intent_id)
                await self._notify_audit_entry_outcome(rec, ts_ms=now_ms, chase_filled=False)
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
                            stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                            client_id_prefix=self.client_id_prefix,
                            hedge_mode=self.hedge_mode,
                        )
                        if sl_req.qty > ZERO:
                            try:
                                sl_res = await self.backend.place_order(sl_req)
                                _ensure_sl_order_accepted(sl_res)
                                rec.stop_order_id = sl_res.id
                                rec.sl_covered_qty = str(sl_req.qty)
                                rec.updated_ts_ms = now_ms
                                self.store.upsert_intent_with_event(
                                    rec,
                                    "stop_loss_placed",
                                    {"stop_order_id": sl_res.id, "qty": str(sl_req.qty)},
                                    ts_ms=now_ms,
                                )
                            except Exception as sl_exc:  # noqa: BLE001 - P0-04
                                self._record_api_error("chase_place_stop_loss", str(sl_exc), exc=sl_exc)
                                errors.append(
                                    {
                                        "intent_id": rec.intent_id,
                                        "symbol": rec.intent.symbol,
                                        "stage": "chase_place_stop_loss",
                                        "error": str(sl_exc),
                                    }
                                )
                                await self._emergency_close_unprotected(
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
                        ev_seq = len(self.store.list_events(rec.intent_id))
                        sl_req = _build_sl_order(
                            rec.intent,
                            tot_f,
                            rec.intent.stop_loss,
                            prec,
                            suffix=f"s{ev_seq}",
                            stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                            client_id_prefix=self.client_id_prefix,
                            hedge_mode=self.hedge_mode,
                        )
                        if sl_req.qty > ZERO:
                            try:
                                new_sl = await self.backend.place_order(sl_req)
                                _ensure_sl_order_accepted(new_sl)
                            except Exception as sl_exc:  # noqa: BLE001 - P0-04 扩容止损失败立即紧急平仓未保护差额
                                self._record_api_error("chase_resize_stop_loss", str(sl_exc), exc=sl_exc)
                                errors.append(
                                    {
                                        "intent_id": rec.intent_id,
                                        "symbol": rec.intent.symbol,
                                        "stage": "chase_resize_stop_loss",
                                        "error": str(sl_exc),
                                    }
                                )
                                unprotected_qty = max(ZERO, tot_f - sl_covered_qty) or tot_f
                                await self._emergency_close_unprotected(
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
                            self.store.upsert_intent(rec)
                            try:
                                await self.backend.cancel_order(old_sl_id, rec.intent.symbol)
                            except Exception as exc:
                                self.store.record_event(
                                    rec.intent_id,
                                    "old_stop_cancel_failed",
                                    {
                                        "old_stop_order_id": old_sl_id,
                                        "new_stop_order_id": new_sl.id,
                                        "error": str(exc),
                                    },
                                    ts_ms=now_ms,
                                )
                            self.store.record_event(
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
                            client_id_prefix=self.client_id_prefix,
                            hedge_mode=self.hedge_mode,
                        ):
                            tp_res = await self.backend.place_order(tp_req)
                            if tp_res.id:
                                tp_ids.append(tp_res.id)
                        if tp_ids:
                            rec.tp_order_ids = tp_ids
                            rec.updated_ts_ms = now_ms
                            self.store.upsert_intent(rec)
                            self.store.record_event(
                                rec.intent_id,
                                "take_profits_placed",
                                {"tp_order_ids": tp_ids, "qty": str(tot_f)},
                                ts_ms=now_ms,
                            )

                    _ch3_rem = max(
                        ZERO, tot_f - Decimal(getattr(rec, "closed_qty", "0") or "0")
                    )
                    if _ch3_rem > ZERO:
                        await self._sync_virtual_ledger_open(
                            rec,
                            open_qty=_ch3_rem,
                            entry_price=Decimal(rec.avg_entry_price) if rec.avg_entry_price else rec.intent.entry_price,
                            ts_ms=now_ms,
                        )

                if prev_status == IntentStatus.ENTERING:
                    self.store.record_event(
                        rec.intent_id,
                        "entry_filled",
                        {"filled_qty": rec.filled_qty, "avg_entry_price": rec.avg_entry_price},
                        ts_ms=now_ms,
                    )
                    await self._notify(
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

    async def _expire_stale_entering_intents(self, now_ms: int) -> None:
        """检查已过 expires_at_ms 的未终态挂单，自动撤单并标记 EXPIRED（有成交则仅撤剩余入场单）。"""
        for rec in self._list_account_non_terminal_intents():
            if rec.intent.expires_at_ms is None or now_ms <= rec.intent.expires_at_ms:
                continue
            if rec.status != IntentStatus.ENTERING:
                continue
            if isinstance(self.backend, DryRunBackend) and not rec.dry_run:
                continue
            entry_ids = [oid for oid in (rec.entry_order_id or "").split(",") if oid]
            prev_filled = Decimal(rec.filled_qty)
            loop_filled = ZERO
            observed_notional = ZERO
            cancel_failed = False
            for oid in entry_ids:
                ord_res: Optional[OrderResult] = None
                try:
                    e_ord = await self.backend.fetch_order(oid, rec.intent.symbol)
                    ord_res = e_ord
                    if not e_ord.is_terminal:
                        ord_res = await self.backend.cancel_order(oid, rec.intent.symbol)
                except Exception:
                    try:
                        ord_res = await self.backend.cancel_order(oid, rec.intent.symbol)
                    except Exception as cancel_exc:
                        cancel_failed = True
                        self.store.record_event(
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
                self._set_status(rec, IntentStatus.ACTIVE)
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent(rec)
                self.store.record_event(
                    rec.intent_id,
                    "entry_expired_partial_canceled",
                    {"expires_at_ms": rec.intent.expires_at_ms, "filled_qty": rec.filled_qty, "ts_ms": now_ms},
                    ts_ms=now_ms,
                )
                _active_rem_qty = max(
                    ZERO, effective_filled - Decimal(getattr(rec, "closed_qty", "0") or "0")
                )
                if _active_rem_qty > ZERO:
                    await self._sync_virtual_ledger_open(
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
                            stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                            client_id_prefix=self.client_id_prefix,
                            hedge_mode=self.hedge_mode,
                        )
                        if sl_req.qty > ZERO:
                            if isinstance(rec.client_order_ids, dict) and sl_req.client_id:
                                rec.client_order_ids["sl_cid"] = sl_req.client_id
                                rec.updated_ts_ms = now_ms
                                self.store.upsert_intent(rec)
                            try:
                                sl_res = await self.backend.place_order(sl_req)
                                _ensure_sl_order_accepted(sl_res)
                            except Exception as sl_exc:  # noqa: BLE001
                                self._record_api_error(
                                    "expire_partial_place_stop_loss", str(sl_exc), exc=sl_exc
                                )
                                await self._emergency_close_unprotected(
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
                            self.store.upsert_intent(rec)
                            self.store.record_event(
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
                            client_id_prefix=self.client_id_prefix,
                            hedge_mode=self.hedge_mode,
                        )
                        placed_tp_ids: List[str] = []
                        for tp_req in tp_reqs:
                            try:
                                tp_res = await self.backend.place_order(tp_req)
                                placed_tp_ids.append(tp_res.id)
                            except Exception as tp_exc:  # noqa: BLE001
                                self._record_api_error(
                                    "expire_partial_place_take_profit", str(tp_exc), exc=tp_exc
                                )
                                logger.warning(
                                    "过期部分成交补挂止盈失败 (%s): %s", rec.intent_id, tp_exc
                                )
                        if placed_tp_ids:
                            rec.tp_order_ids = placed_tp_ids
                            rec.updated_ts_ms = now_ms
                            self.store.upsert_intent(rec)
                            self.store.record_event(
                                rec.intent_id,
                                "take_profits_placed",
                                {
                                    "tp_order_ids": placed_tp_ids,
                                    "source": "expire_stale_entering_partial",
                                },
                                ts_ms=now_ms,
                            )
            elif not cancel_failed:
                self._set_status(rec, IntentStatus.EXPIRED)
                rec.reject_reason = "挂单超时过期撤单"
                rec.updated_ts_ms = now_ms
                self.store.upsert_intent_with_event(
                    rec,
                    "expired_canceled",
                    {"expires_at_ms": rec.intent.expires_at_ms, "ts_ms": now_ms},
                    ts_ms=now_ms,
                )
                self._cleanup_terminal_intent_state(rec.intent_id)
                await self._notify(
                    "signal_expired",
                    "挂单超时过期已撤单",
                    {
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "direction": str(rec.intent.direction),
                        "reason": "挂单超时过期撤单",
                    },
                )

    @staticmethod
    async def _maybe_await(val_or_fn: Any, *args: Any) -> Any:
        res = val_or_fn(*args) if callable(val_or_fn) else val_or_fn
        if inspect.isawaitable(res):
            return await res
        return res

    async def _resolve_exit_limit_price(
        self,
        rec: IntentRecord,
        exit_side: Side,
        tick: Decimal,
        *,
        limit_price: Optional[Decimal] = None,
        reference_price: Optional[Decimal] = None,
    ) -> Decimal:
        """为非紧急平仓解析限价委托价格：显式限价 -> 实时盘口 -> 参考价/持仓均价兜底。"""
        if limit_price is not None and limit_price > ZERO:
            q_px = quantize_to_step(limit_price, tick)
            if q_px > ZERO:
                return q_px

        try:
            ticker = await self._fetch_ticker_prefer_ws(rec.intent.symbol)
            if ticker is not None:
                close_dir = (
                    TradeDirection.SHORT if exit_side == Side.SELL else TradeDirection.LONG
                )
                target = self._taker_chase_target_price(close_dir, ticker, tick)
                if target is not None and target > ZERO:
                    return target
        except Exception:
            pass

        for cand in (
            reference_price,
            to_decimal(rec.avg_entry_price) if rec.avg_entry_price is not None else None,
            rec.intent.entry_price,
            rec.intent.stop_loss,
        ):
            if cand is not None and cand > ZERO:
                q_px = quantize_to_step(cand, tick)
                if q_px > ZERO:
                    return q_px
        raise ValueError(f"无法为意图 {rec.intent_id} 解析有效的限价平仓价格")

    async def force_exit_intent(
        self,
        intent_id: str,
        *,
        reason: str,
        event_type: str = "auto_exit_executed",
        details: Optional[Dict[str, Any]] = None,
        precision: Optional[MarketPrecision] = None,
        ts_ms: Optional[int] = None,
        emergency: bool = False,
        limit_price: Optional[Decimal] = None,
        reference_price: Optional[Decimal] = None,
        cancel_sl_first: Optional[bool] = None,
    ) -> IntentRecord:
        """退出意图：撤销活动入场/止盈挂单；紧急平仓用市价，非紧急退出用限价单。"""
        async with self._exclusive():
            return await self._force_exit_intent_impl(
                intent_id,
                reason=reason,
                event_type=event_type,
                details=details,
                precision=precision,
                ts_ms=ts_ms,
                emergency=emergency,
                limit_price=limit_price,
                reference_price=reference_price,
                cancel_sl_first=cancel_sl_first,
            )

    async def _force_exit_intent_impl(
        self,
        intent_id: str,
        *,
        reason: str,
        event_type: str = "auto_exit_executed",
        details: Optional[Dict[str, Any]] = None,
        precision: Optional[MarketPrecision] = None,
        ts_ms: Optional[int] = None,
        emergency: bool = False,
        limit_price: Optional[Decimal] = None,
        reference_price: Optional[Decimal] = None,
        cancel_sl_first: Optional[bool] = None,
    ) -> IntentRecord:
        rec = self.store.get_intent(intent_id)
        if rec is None:
            raise KeyError(f"未找到意图: {intent_id}")
        if rec.status in (IntentStatus.CLOSED, IntentStatus.REJECTED, IntentStatus.EXPIRED):
            return rec

        now_ms = ts_ms if ts_ms is not None else int(time.time() * 1000)
        prec = precision or default_precision_for_symbol(rec.intent.symbol)

        # 1. 撤销未成交的入场单，并同步已成交数量
        entry_ids = [oid for oid in (rec.entry_order_id or "").split(",") if oid]
        prev_filled = Decimal(rec.filled_qty)
        observed_filled = ZERO
        observed_notional = ZERO
        entry_cancel_failed = False
        entry_cancel_err: Optional[str] = None
        for oid in entry_ids:
            ord_res: Optional[OrderResult] = None
            try:
                e_ord = await self.backend.fetch_order(oid, rec.intent.symbol)
                ord_res = e_ord
                if not e_ord.is_terminal:
                    ord_res = await self.backend.cancel_order(oid, rec.intent.symbol)
            except Exception:
                try:
                    ord_res = await self.backend.cancel_order(oid, rec.intent.symbol)
                except Exception as cancel_exc:
                    entry_cancel_failed = True
                    entry_cancel_err = str(cancel_exc)
                    self.store.record_event(
                        intent_id,
                        "auto_exit_cancel_failed",
                        {"order_id": oid, "role": "entry", "error": entry_cancel_err},
                        ts_ms=now_ms,
                    )
            if ord_res is not None and ord_res.filled > ZERO:
                observed_filled += ord_res.filled
                px = ord_res.avg_price or ord_res.price
                if px is not None:
                    observed_notional += ord_res.filled * px

        effective_filled = max(prev_filled, observed_filled)
        if effective_filled > ZERO:
            rec.filled_qty = str(effective_filled)
            if observed_notional > ZERO and observed_filled >= effective_filled:
                rec.avg_entry_price = str(observed_notional / observed_filled)

        # 2. 拉取并撤销活动止盈单，计算剩余未平仓数量
        tp_ords: List[OrderResult] = []
        for tp_id in rec.tp_order_ids:
            try:
                tp_ord = await self.backend.fetch_order(tp_id, rec.intent.symbol)
                if not tp_ord.is_terminal:
                    tp_ord = await self.backend.cancel_order(tp_id, rec.intent.symbol)
                tp_ords.append(tp_ord)
            except Exception:
                try:
                    tp_ord = await self.backend.cancel_order(tp_id, rec.intent.symbol)
                    tp_ords.append(tp_ord)
                except Exception as cancel_exc:
                    self.store.record_event(
                        intent_id,
                        "auto_exit_cancel_failed",
                        {"order_id": tp_id, "role": "take_profit", "error": str(cancel_exc)},
                        ts_ms=now_ms,
                    )

        # AUD-RN-P1-07: Bound remaining qty conservatively using max(closed_qty, total_tp_filled)
        # so TP order fetch failures never overestimate close qty.
        total_tp_filled = sum((o.filled for o in tp_ords), ZERO)
        prev_closed_qty = Decimal(getattr(rec, "closed_qty", "0") or "0")
        effective_already_closed = max(prev_closed_qty, total_tp_filled)
        rem_qty = floor_to_step(max(ZERO, effective_filled - effective_already_closed), prec.amount_step)

        # 3. 若止损单已在交易所触发成交，则直接归集盈亏并关闭；
        #    否则紧急平仓用市价、非紧急退出用限价（限价未立即成交时保留止损单并将状态置为 CLOSING）。
        exit_orders: List[OrderResult] = list(tp_ords)
        sl_already_filled = False
        sl_ord: Optional[OrderResult] = None
        if rec.stop_order_id:
            try:
                sl_ord = await self.backend.fetch_order(rec.stop_order_id, rec.intent.symbol)
                if sl_ord.status == OrderStatus.CLOSED:
                    sl_already_filled = True
                    exit_orders.append(sl_ord)
            except Exception:
                pass

        eff_cancel_sl_first = (
            bool(cancel_sl_first)
            if cancel_sl_first is not None
            else bool(self.config.cancel_sl_before_emergency_close)
        )
        sl_canceled_before_close = False
        sl_pre_cancel_failed = False

        # AUD-RN-P1-07: For emergency=True (when cancel_sl_first is active), cancel protective SL first
        # and verify terminal state before placing the emergency market close to prevent SL + market close
        # double-fill race, while preserving AUD-RN-P0-05 (if cancel fails or market close is partial,
        # remain CLOSING and handle safely).
        if (
            emergency
            and eff_cancel_sl_first
            and rem_qty > ZERO
            and rec.stop_order_id
            and not sl_already_filled
            and not entry_cancel_failed
        ):
            try:
                sl_cancel_res = await self.backend.cancel_order(rec.stop_order_id, rec.intent.symbol)
                if sl_cancel_res is None or not sl_cancel_res.is_terminal:
                    sl_cancel_res = await self.backend.fetch_order(rec.stop_order_id, rec.intent.symbol)
                if sl_cancel_res is not None and sl_cancel_res.status == OrderStatus.CLOSED:
                    sl_already_filled = True
                    sl_ord = sl_cancel_res
                    exit_orders.append(sl_cancel_res)
                elif sl_cancel_res is not None and sl_cancel_res.is_terminal:
                    sl_canceled_before_close = True
                    if sl_cancel_res.filled > ZERO:
                        exit_orders.append(sl_cancel_res)
                        effective_already_closed = max(
                            effective_already_closed,
                            total_tp_filled + sl_cancel_res.filled,
                        )
                        rem_qty = floor_to_step(
                            max(ZERO, effective_filled - effective_already_closed),
                            prec.amount_step,
                        )
                else:
                    sl_pre_cancel_failed = True
                    self.store.record_event(
                        intent_id,
                        "auto_exit_cancel_failed",
                        {
                            "order_id": rec.stop_order_id,
                            "role": "stop_loss",
                            "error": "stop_loss_not_terminal_after_cancel",
                        },
                        ts_ms=now_ms,
                    )
            except Exception as cancel_exc:
                sl_pre_cancel_failed = True
                self.store.record_event(
                    intent_id,
                    "auto_exit_cancel_failed",
                    {"order_id": rec.stop_order_id, "role": "stop_loss", "error": str(cancel_exc)},
                    ts_ms=now_ms,
                )

        if sl_pre_cancel_failed:
            # AUD-RN-P1-07: Do NOT transition to CLOSING with close_order_id=None (which strands the intent);
            # keep current status (e.g. ACTIVE) and return cleanly so the next tick or caller can retry.
            rec.updated_ts_ms = now_ms
            self.store.upsert_intent(rec)
            return rec

        close_order_id: Optional[str] = None
        close_pending = False
        close_res: Optional[OrderResult] = None
        close_cid: Optional[str] = None
        _close_latency_ms: Optional[float] = None
        _exit_limit_px: Optional[Decimal] = None
        _fc_leg_side = "long" if rec.intent.direction == TradeDirection.LONG else "short"
        if (
            rem_qty > ZERO
            and not sl_already_filled
            and not emergency
            and rec.intent.strategy_id
        ):
            _cd_check_fn = getattr(self.store, "is_exit_cooldown_active", None)
            if callable(_cd_check_fn):
                _cd_active, _cd_rem_ms = _cd_check_fn(
                    self.account_id,
                    rec.intent.symbol,
                    rec.intent.strategy_id,
                    _fc_leg_side,
                    requested_qty=rem_qty,
                    now_ts_ms=now_ms,
                )
                if _cd_active:
                    self.store.record_event(
                        intent_id,
                        "exit_cooldown_blocked",
                        {
                            "symbol": rec.intent.symbol,
                            "strategy_id": rec.intent.strategy_id,
                            "side": _fc_leg_side,
                            "requested_qty": str(rem_qty),
                            "remaining_ms": _cd_rem_ms,
                        },
                        ts_ms=now_ms,
                    )
                    return rec

        if rem_qty > ZERO and not sl_already_filled:
            exit_side = Side.SELL if rec.intent.direction == TradeDirection.LONG else Side.BUY
            close_role = "emergency_close" if emergency else "force_exit"
            close_cid = self._next_close_client_id(
                rec,
                close_role,
                event_types=("auto_exit_executed", "auto_exit_close_failed", event_type),
            )
            try:
                if emergency:
                    close_fn = getattr(self.backend, "close_position_market", None)
                    _t0_fc = time.perf_counter()
                    if callable(close_fn):
                        close_res = await self._call_close_position_market(
                            close_fn,
                            rec.intent,
                            exit_side,
                            rem_qty,
                            client_id=close_cid,
                        )
                    else:
                        close_res = await self.backend.place_order(
                            PlannedOrder(
                                role="emergency_close",
                                symbol=rec.intent.symbol,
                                side=exit_side,
                                order_type="market",
                                qty=rem_qty,
                                price=None,
                                reduce_only=True,
                                margin=rec.intent.market_type.is_margin,
                                client_id=close_cid,
                                position_side=self._effective_position_side(rec.intent),
                            )
                        )
                    _close_latency_ms = (time.perf_counter() - _t0_fc) * 1000.0
                    self._observe_order_latency(_close_latency_ms)
                else:
                    exit_limit_px = await self._resolve_exit_limit_price(
                        rec,
                        exit_side,
                        prec.price_tick,
                        limit_price=limit_price,
                        reference_price=reference_price,
                    )
                    _exit_limit_px = exit_limit_px
                    _t0_fc = time.perf_counter()
                    close_res = await self.backend.place_order(
                        PlannedOrder(
                            role="force_exit",
                            symbol=rec.intent.symbol,
                            side=exit_side,
                            order_type="limit",
                            qty=rem_qty,
                            price=exit_limit_px,
                            post_only=False,
                            reduce_only=True,
                            margin=rec.intent.market_type.is_margin,
                            client_id=close_cid,
                            position_side=self._effective_position_side(rec.intent),
                        )
                    )
                    _close_latency_ms = (time.perf_counter() - _t0_fc) * 1000.0
                    self._observe_order_latency(_close_latency_ms)
                close_res = await self._resolve_exit_fill(close_res, rec.intent.symbol)
                if emergency:
                    # AUD-RN-P0-05: 紧急市价平仓必须核验完全成交，否则转 CLOSING
                    if close_res.status != OrderStatus.CLOSED or close_res.filled < rem_qty - prec.amount_step:
                        close_pending = True
                        if sl_canceled_before_close:
                            rec.stop_order_id = None
                            rec.sl_covered_qty = "0"
                else:
                    if close_res.status != OrderStatus.CLOSED and close_res.filled < rem_qty:
                        close_pending = True
                close_order_id = close_res.id
                exit_orders.append(close_res)
                if close_res.filled > ZERO:
                    synced_qty = max(
                        prev_closed_qty,
                        effective_already_closed + close_res.filled,
                    )
                    if effective_filled > ZERO:
                        synced_qty = min(effective_filled, synced_qty)
                    rec.closed_qty = str(synced_qty)
                    self.invalidate_position_snapshot_cache()
                    self._reset_strategy_rejection_on_fill(
                        rec.intent.symbol,
                        rec.intent.strategy_id,
                        "EXIT",
                        filled_qty=close_res.filled,
                        now_ms=now_ms,
                    )
            except Exception as close_exc:
                if isinstance(
                    close_exc,
                    (
                        GridAuthError,
                        GridRateLimitError,
                        GridNetworkTimeoutError,
                        GridOrderRejected,
                        GridTemporaryNetworkError,
                    ),
                ):
                    self._record_api_error("force_close_intent", str(close_exc), exc=close_exc)

                if isinstance(close_exc, GridOrderRejected) and not is_post_only_rejection(close_exc):
                    self._record_strategy_rejection(
                        rec.intent.symbol,
                        rec.intent.strategy_id,
                        "EXIT",
                        exc=close_exc,
                        now_ms=now_ms,
                    )
                    if not emergency and rec.intent.strategy_id and rem_qty > ZERO:
                        _set_cd_fn = getattr(self.store, "set_exit_cooldown", None)
                        if callable(_set_cd_fn):
                            _set_cd_fn(
                                self.account_id,
                                rec.intent.symbol,
                                rec.intent.strategy_id,
                                _fc_leg_side,
                                failed_qty=rem_qty,
                                cooldown_ms=self.config.exit_cooldown_ms,
                                error=str(close_exc),
                                now_ts_ms=now_ms,
                            )

                if sl_canceled_before_close:
                    # AUD-RN-P1-07: Persist cleared stop_order_id and any partial SL fill before re-raising
                    rec.stop_order_id = None
                    rec.sl_covered_qty = "0"
                    if effective_already_closed > prev_closed_qty:
                        synced_sl_qty = (
                            min(effective_filled, effective_already_closed)
                            if effective_filled > ZERO
                            else effective_already_closed
                        )
                        rec.closed_qty = str(synced_sl_qty)

                _close_payload = getattr(close_exc, "payload", None)
                _close_outcome_unknown = isinstance(_close_payload, Mapping) and bool(
                    _close_payload.get("outcome_unknown")
                )
                is_ambiguous_close = (
                    isinstance(
                        close_exc,
                        (GridNetworkTimeoutError, GridRateLimitError, TimeoutError, asyncio.TimeoutError),
                    )
                    or _close_outcome_unknown
                )

                if is_ambiguous_close:
                    if not isinstance(rec.client_order_ids, dict):
                        rec.client_order_ids = {}
                    pending_list = list(rec.client_order_ids.get("pending_reconcile_cids") or [])
                    if close_cid not in pending_list:
                        pending_list.append(close_cid)
                    rec.client_order_ids["pending_reconcile_cids"] = pending_list
                    meta_dict = rec.client_order_ids.get("pending_reconcile_meta")
                    if not isinstance(meta_dict, dict):
                        meta_dict = {}
                        rec.client_order_ids["pending_reconcile_meta"] = meta_dict
                    meta_dict[close_cid] = {
                        "role": close_role,
                        "qty": str(rem_qty),
                        "ts_ms": now_ms,
                    }
                    rec.client_order_ids["close_cid"] = close_cid
                    self._set_status(rec, IntentStatus.CLOSING)
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)
                elif sl_canceled_before_close:
                    rec.updated_ts_ms = now_ms
                    self.store.upsert_intent(rec)

                self.store.record_event(
                    intent_id,
                    "auto_exit_close_failed",
                    {
                        "reason": reason,
                        "emergency": emergency,
                        "remaining_qty": str(rem_qty),
                        "close_cid": close_cid,
                        "reconcile_queued": is_ambiguous_close,
                        "error": str(close_exc),
                    },
                    ts_ms=now_ms,
                )

                if (
                    not is_ambiguous_close
                    and not _close_outcome_unknown
                    and isinstance(close_exc, (GridOrderRejected, GridTemporaryNetworkError))
                    and sl_canceled_before_close
                    and rem_qty > ZERO
                ):
                    try:
                        restore_sl_req = _build_sl_order(
                            rec.intent,
                            rem_qty,
                            rec.intent.stop_loss,
                            prec,
                            suffix=f"rs{self._close_cid_seq.get(intent_id, 0)}",
                            stop_limit_slippage_pct=self.config.stop_limit_slippage_pct,
                            client_id_prefix=self.client_id_prefix,
                            hedge_mode=self.hedge_mode,
                        )
                        if restore_sl_req.qty > ZERO:
                            if isinstance(rec.client_order_ids, dict) and restore_sl_req.client_id:
                                rec.client_order_ids["sl_cid"] = restore_sl_req.client_id
                            restore_sl_res = await self.backend.place_order(restore_sl_req)
                            _ensure_sl_order_accepted(restore_sl_res)
                            rec.stop_order_id = restore_sl_res.id
                            rec.sl_covered_qty = str(restore_sl_req.qty)
                            rec.updated_ts_ms = now_ms
                            self.store.upsert_intent_with_event(
                                rec,
                                "stop_loss_restored_after_close_reject",
                                {"stop_order_id": restore_sl_res.id, "qty": str(restore_sl_req.qty)},
                                ts_ms=now_ms,
                            )
                    except Exception as sl_restore_exc:  # noqa: BLE001
                        self.store.record_event(
                            intent_id,
                            "critical_unprotected_position",
                            {
                                "filled_qty": str(rem_qty),
                                "reason": "close_rejected_and_sl_restore_failed",
                                "error": str(sl_restore_exc),
                                "close_error": str(close_exc),
                            },
                            ts_ms=now_ms,
                        )
                        await self._notify(
                            "error",
                            "平仓被拒且补挂保护性止损失败（裸仓告警）",
                            {
                                "intent_id": intent_id,
                                "symbol": rec.intent.symbol,
                                "qty": str(rem_qty),
                                "error": str(sl_restore_exc),
                            },
                        )
                raise

        if (
            rec.stop_order_id
            and not sl_already_filled
            and not sl_canceled_before_close
            and not entry_cancel_failed
            and not close_pending
        ):
            try:
                await self.backend.cancel_order(rec.stop_order_id, rec.intent.symbol)
            except Exception as cancel_exc:
                self.store.record_event(
                    intent_id,
                    "auto_exit_cancel_failed",
                    {"order_id": rec.stop_order_id, "role": "stop_loss", "error": str(cancel_exc)},
                    ts_ms=now_ms,
                )

        realized = self._calc_realized_pnl(
            rec.intent.direction,
            rec.avg_entry_price,
            exit_orders,
            prec.contract_size or ONE,
        )
        rec.realized_pnl = str(realized)
        rec.updated_ts_ms = now_ms
        if entry_cancel_failed:
            self.store.upsert_intent(rec)
            raise RuntimeError(f"入场挂单撤销失败，无法安全关闭意图 {intent_id}: {entry_cancel_err}")

        if close_pending:
            closed_tp_ids = [
                o.id for o in tp_ords if o.status == OrderStatus.CLOSED and o.id
            ]
            self._set_status(rec, IntentStatus.CLOSING)
            rec.tp_order_ids = closed_tp_ids
            rec.close_order_id = close_order_id
            if close_order_id and close_cid:
                rec.client_order_ids["close_cid"] = close_cid
            rec.reject_reason = reason
            self.store.upsert_intent_with_event(
                rec,
                event_type,
                {
                    "reason": reason,
                    "emergency": bool(emergency),
                    "closing_pending": True,
                    "closed_qty": str(rem_qty),
                    "close_order_id": close_order_id,
                    "realized_pnl": rec.realized_pnl,
                    **(details or {}),
                },
                ts_ms=now_ms,
            )
            return rec

        self._set_status(rec, IntentStatus.CLOSED)
        rec.closed_qty = str(effective_filled)
        rec.close_order_id = close_order_id
        rec.reject_reason = reason
        self.store.upsert_intent(rec)
        _cs_fc = prec.contract_size or ONE
        for _tp_idx, _tp_ord in enumerate(tp_ords):
            if _tp_ord.filled > ZERO:
                await self._record_telemetry_fill(
                    rec,
                    _tp_ord,
                    fill_role="TP",
                    ref_price=self._resolve_tp_ref_price(rec, _tp_ord, _tp_idx),
                    ts_ms=now_ms,
                    contract_size=_cs_fc,
                    realized_pnl_gross=self._calc_realized_pnl(
                        rec.intent.direction, rec.avg_entry_price, [_tp_ord], _cs_fc
                    ),
                    extra={"path": "force_close_prior_tp"},
                )
        if sl_already_filled and sl_ord is not None and sl_ord.filled > ZERO:
            await self._record_telemetry_fill(
                rec,
                sl_ord,
                fill_role=self._resolve_sl_fill_role(rec, sl_ord),
                ref_price=sl_ord.stop_price or rec.intent.stop_loss,
                ts_ms=now_ms,
                contract_size=_cs_fc,
                realized_pnl_gross=self._calc_realized_pnl(
                    rec.intent.direction, rec.avg_entry_price, [sl_ord], _cs_fc
                ),
                extra={"path": "force_close_sl_already_filled"},
            )
        elif close_res is not None and close_res.filled > ZERO:
            _fc_role = "EMERGENCY_CLOSE" if emergency else "FORCE_EXIT"
            _fc_ref = (
                _exit_limit_px
                or limit_price
                or reference_price
                or close_res.price
                or self._last_mark_prices.get(rec.intent.symbol)
            )
            await self._record_telemetry_fill(
                rec,
                close_res,
                fill_role=_fc_role,
                ref_price=_fc_ref,
                ts_ms=now_ms,
                contract_size=_cs_fc,
                realized_pnl_gross=self._calc_realized_pnl(
                    rec.intent.direction, rec.avg_entry_price, [close_res], _cs_fc
                ),
                order_latency_ms=_close_latency_ms,
                extra={"path": event_type, "reason": reason, "emergency": bool(emergency)},
            )
        self._sync_virtual_ledger_close(rec, ts_ms=now_ms)
        await self._notify_audit_trade_closed(rec, realized_pnl=realized, ts_ms=now_ms)
        self._cleanup_terminal_intent_state(intent_id)
        self.store.record_event(
            intent_id,
            event_type,
            {
                "reason": reason,
                "emergency": emergency,
                "closed_qty": str(rem_qty),
                "close_order_id": close_order_id,
                "realized_pnl": rec.realized_pnl,
                **(details or {}),
            },
            ts_ms=now_ms,
        )
        await self._notify(
            "intent_closed",
            "紧急市价平仓完成" if emergency else "限价平仓/自动退出完成",
            {
                "intent_id": intent_id,
                "symbol": rec.intent.symbol,
                "direction": str(rec.intent.direction),
                "filled_qty": str(rem_qty),
                "realized_pnl": rec.realized_pnl,
                "reason": reason,
            },
        )
        return rec

    async def _maybe_refresh_macro_events(self, now_ms: int) -> None:
        """按配置定时刷新动态宏观事件（P0-2）。

        拉取失败时保留内置兜底表并告警——黑窗静默失效比报错更危险。
        """
        guard = self.execution_guard
        if guard is None:
            return
        if guard.events_exhausted(now_ms):
            # 内置表已无未来事件且动态刷新也没补上：黑窗会静默失效，必须告警。
            # 按 6 小时冷却，避免每轮刷屏。
            cooldown_ms = 6 * 3_600_000
            if (
                self._macro_exhausted_notified_ms is None
                or (now_ms - self._macro_exhausted_notified_ms) >= cooldown_ms
            ):
                self._macro_exhausted_notified_ms = now_ms
                self.store.record_event(
                    "__runner__",
                    "macro_events_exhausted",
                    {"last_dynamic_error": guard.last_dynamic_error},
                    ts_ms=now_ms,
                )
                await self._notify(
                    "reconcile_issues",
                    "宏观事件表已无未来事件，黑窗保护可能失效",
                    {"last_dynamic_error": guard.last_dynamic_error},
                )
        if not guard.needs_dynamic_refresh(now_ms):
            return
        try:
            ok, err = await asyncio.to_thread(guard.refresh_dynamic_events, now_ms)
        except Exception as exc:  # noqa: BLE001
            ok, err = False, f"{type(exc).__name__}: {exc}"
        if ok:
            dynamic = guard.dynamic_events
            try:
                self.store.replace_macro_events(
                    [(ev.name, ev.ts_ms) for ev in dynamic],
                    source="econ_calendar",
                    fetched_ts_ms=now_ms,
                )
            except Exception:  # noqa: BLE001 - 缓存失败不影响护栏生效
                pass
            self.store.record_event(
                "__runner__",
                "macro_events_refreshed",
                {"count": len(dynamic), "next_event": (
                    (lambda ev: f"{ev.name}@{ev.ts_ms}")(guard.next_macro_event(now_ms))
                    if guard.next_macro_event(now_ms) is not None else None
                )},
                ts_ms=now_ms,
            )
            return

        self.store.record_event(
            "__runner__",
            "macro_events_refresh_failed",
            {"error": err, "builtin_fallback_active": True},
            ts_ms=now_ms,
        )
        await self._notify(
            "reconcile_issues",
            "宏观事件日历刷新失败，已回退内置事件表",
            {"error": err},
        )

    async def _resolve_symbol_price(
        self,
        symbol: str,
        price_fn: Optional[Callable[[str], Any]],
        cache: Dict[str, Tuple[Optional[Decimal], Optional[str]]],
    ) -> Tuple[Optional[Decimal], Optional[str]]:
        if symbol in cache:
            return cache[symbol]
        px: Optional[Decimal] = None
        err: Optional[str] = None
        ws_px = self._ws_price(symbol)
        if ws_px is not None:
            # WS 缓存新鲜：直接用增量价，跳过一次 REST 行情请求（阶段三第 10 项）。
            px = ws_px
            if isinstance(self.backend, DryRunBackend):
                self.backend.set_price(symbol, px)
            cache[symbol] = (px, err)
            return px, err
        if price_fn is not None:
            try:
                raw = await self._maybe_await(price_fn, symbol)
                if raw is not None:
                    px = raw if isinstance(raw, Decimal) else to_decimal(str(raw))
                    if isinstance(self.backend, DryRunBackend) and px is not None:
                        self.backend.set_price(symbol, px)
            except Exception as exc:
                err = str(exc)
        else:
            try:
                ticker = await self._fetch_ticker_prefer_ws(symbol)
                if ticker is not None:
                    px = ticker.last or ticker.bid or ticker.ask
            except KeyError as exc:
                if not isinstance(self.backend, DryRunBackend):
                    err = str(exc)
            except Exception as exc:
                err = str(exc)
        cache[symbol] = (px, err)
        return px, err

    def _accepts_strategy_id_kwarg(self, fn: Callable[..., Any]) -> bool:
        fn_key = id(fn)
        cached = self._atr_fn_accepts_strategy_id_cache.get(fn_key)
        if cached is not None:
            return cached
        accepts = False
        try:
            sig = inspect.signature(fn)
            for param in sig.parameters.values():
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    accepts = True
                    break
                if param.name == "strategy_id" and param.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ):
                    accepts = True
                    break
        except (TypeError, ValueError):
            accepts = False
        if len(self._atr_fn_accepts_strategy_id_cache) > 256:
            self._atr_fn_accepts_strategy_id_cache.clear()
        self._atr_fn_accepts_strategy_id_cache[fn_key] = accepts
        return accepts

    async def _resolve_symbol_atr(
        self,
        symbol: str,
        atr_fn: Optional[Callable[..., Any]],
        cache: Dict[str, Tuple[Optional[Decimal], Optional[str]]],
        *,
        strategy_id: Optional[str] = None,
    ) -> Tuple[Optional[Decimal], Optional[str]]:
        cache_key = f"{strategy_id}::{symbol}" if strategy_id else symbol
        if cache_key in cache:
            return cache[cache_key]
        atr_val: Optional[Decimal] = None
        err: Optional[str] = None
        if atr_fn is not None:
            try:
                if strategy_id is not None and self._accepts_strategy_id_kwarg(atr_fn):
                    res = atr_fn(symbol, strategy_id=strategy_id)
                    raw = await res if inspect.isawaitable(res) else res
                else:
                    raw = await self._maybe_await(atr_fn, symbol)
                if raw is not None:
                    atr_val = raw if isinstance(raw, Decimal) else to_decimal(str(raw))
            except Exception as exc:
                err = str(exc)
        cache[cache_key] = (atr_val, err)
        return atr_val, err

    async def _evaluate_and_execute_exits(
        self,
        now_ms: int,
        *,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
        price_fn: Optional[Callable[[str], Any]] = None,
        atr_fn: Optional[Callable[[str], Any]] = None,
        macro_regime: Optional[str] = None,
        macro_regime_fn: Optional[Callable[[], Any]] = None,
        kill_switch_fn: Optional[Callable[[], Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
        """评估并执行预设失效、最大持仓时长、宏观冲突与 Kill-Switch 自动退出。"""
        kill_active = bool(self.policy.kill_switch)
        if not kill_active and kill_switch_fn is not None:
            kill_active = bool(await self._maybe_await(kill_switch_fn))

        raw_regime = (
            await self._maybe_await(macro_regime_fn)
            if macro_regime_fn is not None
            else macro_regime
        )
        cur_regime = (
            str(raw_regime).lower().strip()
            if raw_regime is not None and str(raw_regime).strip()
            else None
        )

        price_cache: Dict[str, Tuple[Optional[Decimal], Optional[str]]] = {}
        atr_cache: Dict[str, Tuple[Optional[Decimal], Optional[str]]] = {}
        auto_exited: List[Dict[str, Any]] = []
        exit_errors: List[Dict[str, Any]] = []

        for rec in self._list_account_non_terminal_intents():
            if isinstance(self.backend, DryRunBackend) and not rec.dry_run:
                continue

            trigger_reason: Optional[str] = None
            trigger_event: str = "auto_exit_executed"
            trigger_details: Dict[str, Any] = {}

            if kill_active:
                trigger_reason = "kill_switch_triggered"
                trigger_event = "kill_switch_exit"
            elif rec.status == IntentStatus.CLOSING:
                continue
            elif cur_regime is not None and rec.intent.macro_regime is not None:
                intent_regime = rec.intent.macro_regime.lower().strip()
                if intent_regime and cur_regime != intent_regime:
                    trigger_reason = f"macro_regime_conflict:{intent_regime}->{cur_regime}"
                    trigger_event = "macro_regime_exit"
                    trigger_details = {
                        "expected_macro_regime": intent_regime,
                        "actual_macro_regime": cur_regime,
                    }

            if trigger_reason is None and rec.status == IntentStatus.ACTIVE and rec.intent.max_hold_ms is not None:
                hold_start = rec.activated_ts_ms if rec.activated_ts_ms is not None else rec.created_ts_ms
                held_ms = now_ms - hold_start
                if held_ms >= rec.intent.max_hold_ms:
                    trigger_reason = f"max_hold_exceeded:{held_ms}>={rec.intent.max_hold_ms}"
                    trigger_event = "max_hold_exit"
                    trigger_details = {
                        "held_ms": held_ms,
                        "max_hold_ms": rec.intent.max_hold_ms,
                        "activated_ts_ms": hold_start,
                    }

            if trigger_reason is None and (
                rec.intent.invalidation_price_low is not None
                or rec.intent.invalidation_price_high is not None
            ):
                cur_px, px_err = await self._resolve_symbol_price(rec.intent.symbol, price_fn, price_cache)
                if px_err is not None:
                    exit_errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "price_fetch",
                            "error": px_err,
                        }
                    )
                if cur_px is not None:
                    if (
                        rec.intent.invalidation_price_low is not None
                        and cur_px <= rec.intent.invalidation_price_low
                    ):
                        trigger_reason = f"price_below_invalidation:{cur_px}<={rec.intent.invalidation_price_low}"
                        trigger_event = "invalidation_exit"
                        trigger_details = {
                            "trigger": "price_low",
                            "price": str(cur_px),
                            "bound": str(rec.intent.invalidation_price_low),
                        }
                    elif (
                        rec.intent.invalidation_price_high is not None
                        and cur_px >= rec.intent.invalidation_price_high
                    ):
                        trigger_reason = f"price_above_invalidation:{cur_px}>={rec.intent.invalidation_price_high}"
                        trigger_event = "invalidation_exit"
                        trigger_details = {
                            "trigger": "price_high",
                            "price": str(cur_px),
                            "bound": str(rec.intent.invalidation_price_high),
                        }

            if trigger_reason is None and rec.intent.invalidation_max_atr is not None:
                cur_atr, atr_err = await self._resolve_symbol_atr(rec.intent.symbol, atr_fn, atr_cache, strategy_id=rec.strategy_id or rec.intent.strategy_id)
                if atr_err is not None:
                    exit_errors.append(
                        {
                            "intent_id": rec.intent_id,
                            "symbol": rec.intent.symbol,
                            "stage": "atr_fetch",
                            "error": atr_err,
                        }
                    )
                if cur_atr is not None and cur_atr > rec.intent.invalidation_max_atr:
                    trigger_reason = f"atr_exceeded_invalidation:{cur_atr}>{rec.intent.invalidation_max_atr}"
                    trigger_event = "invalidation_exit"
                    trigger_details = {
                        "trigger": "max_atr",
                        "atr": str(cur_atr),
                        "bound": str(rec.intent.invalidation_max_atr),
                    }

            if trigger_reason is None:
                continue

            prec = (
                (precision_by_symbol or {}).get(rec.intent.symbol)
                or default_precision
                or default_precision_for_symbol(rec.intent.symbol)
            )
            is_emergency = trigger_event == "kill_switch_exit"
            ref_px_for_exit: Optional[Decimal] = None
            if not is_emergency:
                if rec.intent.symbol in price_cache:
                    ref_px_for_exit = price_cache[rec.intent.symbol][0]
                elif price_fn is not None:
                    ref_px_for_exit, _ = await self._resolve_symbol_price(
                        rec.intent.symbol, price_fn, price_cache
                    )
            try:
                closed_rec = await self.force_exit_intent(
                    rec.intent_id,
                    reason=trigger_reason,
                    event_type=trigger_event,
                    details=trigger_details,
                    precision=prec,
                    ts_ms=now_ms,
                    emergency=is_emergency,
                    reference_price=ref_px_for_exit,
                )
                auto_exited.append(
                    {
                        "intent_id": closed_rec.intent_id,
                        "symbol": closed_rec.intent.symbol,
                        "event_type": trigger_event,
                        "reason": trigger_reason,
                        "realized_pnl": closed_rec.realized_pnl,
                    }
                )
            except Exception as exc:
                exit_errors.append(
                    {
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "stage": trigger_event,
                        "error": str(exc),
                    }
                )

        return auto_exited, exit_errors, kill_active

    async def _evaluate_trailing_stops(
        self,
        now_ms: int,
        *,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
        price_fn: Optional[Callable[[str], Any]] = None,
        atr_fn: Optional[Callable[[str], Any]] = None,
    ) -> List[Dict[str, Any]]:
        """在 run_loop 中为存活 ACTIVE 仓位推进追踪止损（需 atr_fn 可用）。"""
        if atr_fn is None:
            return []
        price_cache: Dict[str, Tuple[Optional[Decimal], Optional[str]]] = {}
        atr_cache: Dict[str, Tuple[Optional[Decimal], Optional[str]]] = {}
        trail_errors: List[Dict[str, Any]] = []
        non_terminal = self._list_account_non_terminal_intents()
        for rec in non_terminal:
            if isinstance(self.backend, DryRunBackend) and not rec.dry_run:
                continue
            if rec.status != IntentStatus.ACTIVE or not rec.stop_order_id:
                continue
            mult = rec.intent.trailing_atr_mult
            if mult is None or mult <= ZERO:
                continue

            cur_px, px_err = await self._resolve_symbol_price(rec.intent.symbol, price_fn, price_cache)
            if px_err is not None:
                trail_errors.append(
                    {
                        "intent_id": rec.intent_id,
                        "symbol": rec.intent.symbol,
                        "stage": "trailing_price_fetch",
                        "error": px_err,
                    }
                )
            cur_atr, atr_err = await self._resolve_symbol_atr(rec.intent.symbol, atr_fn, atr_cache, strategy_id=rec.strategy_id or rec.intent.strategy_id)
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
                await self.update_trailing_stop(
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

    async def run_loop(
        self,
        *,
        poll_interval_sec: float = 5.0,
        max_iterations: Optional[int] = None,
        stop_event: Optional[asyncio.Event] = None,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
        symbols: Optional[Sequence[str]] = None,
        now_ms_fn: Optional[Callable[[], int]] = None,
        price_fn: Optional[Callable[[str], Any]] = None,
        atr_fn: Optional[Callable[[str], Any]] = None,
        macro_regime: Optional[str] = None,
        macro_regime_fn: Optional[Callable[[], Any]] = None,
        kill_switch_fn: Optional[Callable[[], Any]] = None,
        telegram_controller: Optional[Any] = None,
        strategy_scanner: Optional[Any] = None,
        issue_alert_cooldown_ms: int = 300_000,
        data_collector: Optional[Any] = None,
        collect_interval_sec: float = 300.0,
        collect_daily_time: Optional[str] = None,
        collect_tz_offset_hours: int = 8,
    ) -> List[ReconcileSummary]:
        """受控轮询循环：对账、过期撤单、失效/超时/宏观冲突/Kill-Switch 自动退出、策略扫盘并支持干净退出。"""
        if poll_interval_sec <= 0:
            raise ValueError("poll_interval_sec 必须 > 0")
        if max_iterations is not None and max_iterations < 1:
            raise ValueError("max_iterations 必须 >= 1")

        if precision_by_symbol:
            self._cached_precision_by_symbol.update(precision_by_symbol)
        if symbols:
            self._cached_symbols = sorted(set(self._cached_symbols) | {str(s) for s in symbols if s})
        summaries: Any = deque(maxlen=200) if max_iterations is None else []
        iteration = 0
        last_issue_sig: Optional[Tuple[Any, ...]] = None
        last_issue_notify_ms: int = 0
        if strategy_scanner is not None:
            self._strategy_scanner = strategy_scanner
        if data_collector is not None:
            self._data_collector = data_collector
        tg_stop_event = stop_event or asyncio.Event()
        tg_task: Optional[asyncio.Task[Any]] = None
        if telegram_controller is not None:
            run_polling_fn = getattr(telegram_controller, "run_polling", None)
            if callable(run_polling_fn):
                tg_task = asyncio.create_task(run_polling_fn(self, tg_stop_event))
        collect_task: Optional[asyncio.Task[Any]] = None
        if data_collector is not None:
            collect_fn = getattr(data_collector, "collect_once", None)
            if callable(collect_fn):
                daily_hm = _parse_daily_hhmm(collect_daily_time) if collect_daily_time else None
                interval_s = max(1.0, float(collect_interval_sec))

                async def _collector_loop() -> None:
                    while not tg_stop_event.is_set():
                        if daily_hm is not None:
                            wait_s = _seconds_until_next_daily_time(
                                daily_hm[0],
                                daily_hm[1],
                                tz_offset_hours=collect_tz_offset_hours,
                            )
                            try:
                                await asyncio.wait_for(tg_stop_event.wait(), timeout=wait_s)
                                break
                            except asyncio.TimeoutError:
                                pass
                            if tg_stop_event.is_set():
                                break
                            await self._run_collect_and_notify(data_collector)
                        else:
                            await self._run_collect_and_notify(data_collector)
                            try:
                                await asyncio.wait_for(tg_stop_event.wait(), timeout=interval_s)
                                break
                            except asyncio.TimeoutError:
                                continue

                collect_task = asyncio.create_task(_collector_loop())
        ws_started = False
        ws_was_healthy: Optional[bool] = None
        ws_started_ms = int(time.time() * 1000)
        last_reconcile_ms: Optional[int] = None
        try:
            ws_started = await self._start_ws_bridge(symbols, strategy_scanner)
            ws_started_ms = int(time.time() * 1000)
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                iteration += 1
                now_ms = now_ms_fn() if now_ms_fn is not None else int(time.time() * 1000)

                if ws_started:
                    bridge = self._ws_bridge
                    warming = bridge is not None and bridge.warming_up()
                    within_warmup = (now_ms - ws_started_ms) < self.config.ws_warmup_ms
                    if warming and within_warmup:
                        # 预热期：还没有任何推送，本轮统一走 REST，不做健康判定。
                        self._ws_price_gate = False
                    else:
                        # 桥内时间戳是墙钟时间，健康判定必须用墙钟，不能用
                        # 调用方传入的逻辑时间戳。
                        healthy = self.ws_healthy()
                        self._ws_price_gate = healthy
                        if healthy != ws_was_healthy:
                            ws_was_healthy = healthy
                            self.store.record_event(
                                "__runner__",
                                "ws_bridge_healthy" if healthy else "ws_bridge_degraded",
                                {"fallback": "rest_poll" if not healthy else "ws_cache"},
                                ts_ms=now_ms,
                            )
                            if not healthy:
                                await self._notify(
                                    "reconcile_issues",
                                    "WebSocket 状态流暂不可用，本轮回退 REST 轮询（后台自动重连中）",
                                    {"status": self.ws_status()},
                                )
                                # P1-02: 不再因单次断线永久停桥，保留桥内独立单标的指数退避重连
                else:
                    self._ws_price_gate = False

                if self._paused:
                    summary = ReconcileSummary(
                        checked_intents=0,
                        reconciled_intents=0,
                        closed_intents=0,
                    )
                    summaries.append(summary)
                else:
                    await self._maybe_refresh_macro_events(now_ms)
                    # WS 健康时只把 REST 全量对账降频；追价/退出/追踪止损仍按
                    # poll_interval_sec 执行——原生 stop-limit 只覆盖硬止损，
                    # 追踪止损上移与失效/超时退出没有原生单保护（审计复核阻断项）。
                    reconcile_due = True
                    if self._ws_price_gate:
                        interval_ms = int(
                            max(poll_interval_sec, float(self.config.ws_poll_interval_sec))
                            * 1000
                        )
                        reconcile_due = (
                            last_reconcile_ms is None
                            or (now_ms - last_reconcile_ms) >= interval_ms
                        )
                    if reconcile_due:
                        last_reconcile_ms = now_ms
                        # 每个阶段都持全局操作锁并在锁内复检 _paused（P1-1 / AUD-RN-P1-05）。
                        async with self._exclusive():
                            if self._paused:
                                summary = ReconcileSummary(
                                    checked_intents=0,
                                    reconciled_intents=0,
                                    closed_intents=0,
                                )
                            else:
                                await self._expire_stale_entering_intents(now_ms)
                                summary = await self.reconcile_all(
                                    precision_by_symbol=precision_by_symbol,
                                    default_precision=default_precision,
                                    symbols=symbols,
                                    ts_ms=now_ms,
                                )
                    else:
                        summary = ReconcileSummary(
                            checked_intents=0,
                            reconciled_intents=0,
                            closed_intents=0,
                        )
                    chase_errors: List[Dict[str, Any]] = []
                    async with self._exclusive():
                        if not self._paused:
                            chase_errors = await self._chase_entering_intents(
                                now_ms,
                                precision_by_symbol=precision_by_symbol,
                                default_precision=default_precision,
                            )
                    auto_exited: List[Dict[str, Any]] = []
                    exit_errors: List[Dict[str, Any]] = []
                    kill_active = False
                    async with self._exclusive():
                        if not self._paused:
                            auto_exited, exit_errors, kill_active = await self._evaluate_and_execute_exits(
                                now_ms,
                                precision_by_symbol=precision_by_symbol,
                                default_precision=default_precision,
                                price_fn=price_fn,
                                atr_fn=atr_fn,
                                macro_regime=macro_regime,
                                macro_regime_fn=macro_regime_fn,
                                kill_switch_fn=kill_switch_fn,
                            )
                    trail_errors: List[Dict[str, Any]] = []
                    if atr_fn is not None and not kill_active:
                        async with self._exclusive():
                            if not self._paused:
                                trail_errors = await self._evaluate_trailing_stops(
                                    now_ms,
                                    precision_by_symbol=precision_by_symbol,
                                    default_precision=default_precision,
                                    price_fn=price_fn,
                                    atr_fn=atr_fn,
                                )
                    scan_errors: List[Dict[str, Any]] = []
                    if strategy_scanner is not None and not kill_active:
                        try:
                            # P1-05 / AUD-RN-P1-05: 策略扫盘纳入 _exclusive() 锁保护并复检 _paused
                            async with self._exclusive():
                                if not self._paused:
                                    await strategy_scanner.scan_and_submit(
                                        self,
                                        now_ms=now_ms,
                                        precision_by_symbol=precision_by_symbol,
                                        default_precision=default_precision,
                                    )
                        except Exception as exc:
                            scan_errors.append(
                                {
                                    "intent_id": "__scanner__",
                                    "symbol": getattr(getattr(strategy_scanner, "config", None), "symbol", None),
                                    "stage": "strategy_scan",
                                    "error": str(exc),
                                }
                            )
                    all_errors = list(chase_errors) + list(exit_errors) + list(trail_errors) + scan_errors
                    if auto_exited or all_errors:
                        summary = replace(
                            summary,
                            closed_intents=summary.closed_intents + len(auto_exited),
                            auto_exited_intents=tuple(auto_exited),
                            errors=summary.errors + tuple(all_errors),
                        )
                    summaries.append(summary)

                    if summary.has_issues:
                        issue_sig: Tuple[Any, ...] = (
                            len(summary.missing_stop_losses),
                            len(summary.orphan_positions),
                            len(summary.orphan_orders),
                            tuple(
                                (
                                    str(e.get("intent_id") or ""),
                                    str(e.get("stage") or ""),
                                    str(e.get("error") or ""),
                                )
                                for e in summary.errors[:3]
                            ),
                        )
                        should_notify = (
                            issue_sig != last_issue_sig
                            or issue_alert_cooldown_ms <= 0
                            or (now_ms - last_issue_notify_ms) >= issue_alert_cooldown_ms
                        )
                        if should_notify:
                            last_issue_sig = issue_sig
                            last_issue_notify_ms = now_ms
                            await self._notify(
                                "reconcile_issues" if not summary.errors else "error",
                                "轮询对账/运行异常告警",
                                {
                                    "missing_stop_losses": len(summary.missing_stop_losses),
                                    "orphan_positions": len(summary.orphan_positions),
                                    "orphan_orders": len(summary.orphan_orders),
                                    "errors": summary.errors[:3] if summary.errors else None,
                                },
                                now_ms=now_ms,
                            )
                    else:
                        last_issue_sig = None

                    if kill_active:
                        break
                    if (
                        strategy_scanner is None
                        and auto_exited
                        and not exit_errors
                        and not self._list_account_non_terminal_intents()
                    ):
                        break

                if max_iterations is not None and iteration >= max_iterations:
                    break
                # 主循环节奏始终是 poll_interval_sec：WS 只让 REST 全量对账降频，
                # 追价/退出/追踪止损的判定周期不受影响。
                if stop_event is not None:
                    if stop_event.is_set():
                        break
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_sec)
                        break
                    except asyncio.TimeoutError:
                        continue
                else:
                    await asyncio.sleep(poll_interval_sec)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            await self._notify(
                "error",
                "run_loop 未捕获运行异常",
                {"error": str(exc)},
            )
            raise
        finally:
            if tg_task is not None or collect_task is not None:
                tg_stop_event.set()
            await self._stop_ws_bridge()
            if collect_task is not None:
                collect_task.cancel()
                try:
                    await collect_task
                except asyncio.CancelledError:
                    pass
            if tg_task is not None:
                tg_task.cancel()
                try:
                    await tg_task
                except asyncio.CancelledError:
                    pass
        return list(summaries)
