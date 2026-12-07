# -*- coding: utf-8 -*-
"""WebSocket 增量状态桥（WsStateBridge）。

审计阶段三第 10 项：对接交易所私有订单流与公开 ticker 流，降低止损/追单反应
延迟，REST 轮询退化为低频兜底对账。

设计要点：

* **只读缓存**：本模块不改任何订单状态，只把 WS 推送写进内存缓存，
  由 :class:`~exbot.runner.ExecutionRunner` 读取；任何状态变更仍走 REST
  对账与执行路径，避免 WS 与 REST 双写冲突。
* **可降级**：任一 watch 任务抛异常（``GridNotSupported`` / 网络断开）时，
  任务退出并把桥标记为不健康，调用方自动回退到 REST 轮询。
* **无事件循环外 IO**：全部 ``await``，任务可随时 cancel。
"""

from __future__ import annotations

import asyncio
import logging
import time
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence

from exexec.models import OrderResult, Ticker

__all__ = ["WsStateBridge"]

logger = logging.getLogger(__name__)

#: ``watch_*`` 立即返回（例如后端缓冲里已有数据、或假后端）时的最小让出时间。
#: 不让出会把事件循环饿死：订阅任务变成忙等，``run_loop`` 与 Telegram 全部停摆。
_MIN_YIELD_SEC = 0.001


class WsStateBridge:
    """订阅 ``watch_ticker`` / ``watch_orders`` 并维护最新状态缓存。"""

    def __init__(
        self,
        backend: Any,
        symbols: Sequence[str],
        *,
        stale_ms: int = 5_000,
        stop_timeout_sec: float = 5.0,
    ) -> None:
        self._backend = backend
        self._symbols: List[str] = sorted({str(s) for s in symbols if s})
        self._stale_ms = max(1, int(stale_ms))
        self._stop_timeout_sec = max(0.1, float(stop_timeout_sec))
        self._tickers: Dict[str, Ticker] = {}
        self._ticker_ts_ms: Dict[str, int] = {}
        self._orders: Dict[str, OrderResult] = {}
        self._order_ts_ms: Dict[str, int] = {}
        self._order_events: int = 0
        self._last_order_ts_ms: Optional[int] = None
        self._tasks: List[asyncio.Task[Any]] = []
        self._errors: Dict[str, str] = {}
        self._running = False

    # -- 生命周期 ---------------------------------------------------------- #

    @property
    def running(self) -> bool:
        return self._running

    @property
    def order_events(self) -> int:
        return self._order_events

    @property
    def errors(self) -> Dict[str, str]:
        return dict(self._errors)

    def supported(self) -> bool:
        fn = getattr(self._backend, "supports_ws", None)
        if not callable(fn):
            return False
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001
            return False

    async def start(self) -> bool:
        """启动订阅任务；后端不支持 WS 时返回 ``False``（调用方走 REST）。"""
        if self._running:
            return True
        if not self._symbols or not self.supported():
            return False
        self._tasks = []
        for sym in self._symbols:
            self._tasks.append(asyncio.create_task(self._ticker_loop(sym)))
            self._tasks.append(asyncio.create_task(self._orders_loop(sym)))
        self._running = True
        return True

    async def stop(self) -> None:
        """停止全部订阅任务。

        先 cancel 再 await；任一任务吞掉 cancel 或抛异常都不会阻塞退出，
        超时后强制放弃并记错误（避免悬挂任务长期占用连接）。
        """
        self._running = False
        tasks, self._tasks = self._tasks, []
        for task in tasks:
            task.cancel()
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=self._stop_timeout_sec,
                )
            except asyncio.TimeoutError:
                self._errors["stop"] = "timeout"
                logger.warning("WS 桥停止超时，放弃等待订阅任务")
            except Exception as exc:  # noqa: BLE001 - 停止失败只记错误
                self._errors["stop"] = f"{type(exc).__name__}: {exc}"
                logger.warning("WS 桥停止异常: %s", exc)
        for task in tasks:
            if not task.done():
                task.cancel()

    def _cancel_siblings(self, current: asyncio.Task[Any]) -> None:
        """某条订阅失败时取消同桥其它任务，避免「部分订阅」残留。"""
        for task in self._tasks:
            if task is not current and not task.done():
                task.cancel()

    # -- 订阅循环 ---------------------------------------------------------- #

    async def _ticker_loop(self, symbol: str) -> None:
        key = f"ticker:{symbol}"
        while True:
            started = time.monotonic()
            try:
                ticker = await self._backend.watch_ticker(symbol)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - 订阅失败即降级
                self._errors[key] = f"{type(exc).__name__}: {exc}"
                logger.warning("WS ticker 订阅失败 (%s): %s", symbol, exc)
                self._cancel_siblings(asyncio.current_task())
                return
            self._tickers[symbol] = ticker
            self._ticker_ts_ms[symbol] = int(time.time() * 1000)
            self._errors.pop(key, None)
            # 无条件让出：仅按耗时判断会让「耗时 >=1ms 且内部无 await」的后端
            # 把事件循环饿死（run_loop 与 Telegram 全部停摆）。
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    async def _orders_loop(self, symbol: str) -> None:
        key = f"orders:{symbol}"
        while True:
            started = time.monotonic()
            try:
                orders = await self._backend.watch_orders(symbol)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._errors[key] = f"{type(exc).__name__}: {exc}"
                logger.warning("WS orders 订阅失败 (%s): %s", symbol, exc)
                self._cancel_siblings(asyncio.current_task())
                return
            now_ms = int(time.time() * 1000)
            for order in orders or []:
                oid = str(order.id or "")
                if oid:
                    self._orders[oid] = order
                    self._order_ts_ms[oid] = now_ms
            self._order_events += len(orders or [])
            self._last_order_ts_ms = now_ms
            self._errors.pop(key, None)
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    # -- 读取 -------------------------------------------------------------- #

    def latest_ticker(self, symbol: str) -> Optional[Ticker]:
        return self._tickers.get(symbol)

    def ticker_age_ms(self, symbol: str, now_ms: Optional[int] = None) -> Optional[int]:
        ts = self._ticker_ts_ms.get(symbol)
        if ts is None:
            return None
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        return max(0, now - ts)

    def latest_price(self, symbol: str, now_ms: Optional[int] = None) -> Optional[Decimal]:
        """返回未过期的最新价；缓存缺失或过期返回 ``None``（调用方回退 REST）。"""
        ticker = self._tickers.get(symbol)
        if ticker is None:
            return None
        age = self.ticker_age_ms(symbol, now_ms)
        if age is None or age > self._stale_ms:
            return None
        px = ticker.last if ticker.last is not None else (ticker.bid or ticker.ask)
        if px is None or px <= Decimal("0"):
            return None
        return px

    def cached_order(
        self, order_id: str, now_ms: Optional[int] = None
    ) -> Optional[OrderResult]:
        """返回未过期的订单快照；缺失或过期返回 ``None``（调用方回退 REST）。"""
        oid = str(order_id)
        order = self._orders.get(oid)
        if order is None:
            return None
        ts = self._order_ts_ms.get(oid)
        if ts is None:
            return None
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        if max(0, now - ts) > self._stale_ms:
            return None
        return order

    def warming_up(self) -> bool:
        """是否还没有收到任何 ticker 数据（刚启动的预热期）。"""
        return all(sym not in self._ticker_ts_ms for sym in self._symbols)

    def healthy(self, now_ms: Optional[int] = None) -> bool:
        """全部订阅任务都在跑、且**所有**标的的 ticker 都未过期。

        用 ``all`` 而非 ``any``：多标的场景下「一个新鲜、其余全过期」若判健康，
        会让过期标的的退出/追踪判定只能靠被降频的 REST 兜底。
        """
        if not self._running or not self._tasks:
            return False
        if any(task.done() for task in self._tasks):
            return False
        return all(self.latest_price(sym, now_ms) is not None for sym in self._symbols)

    def status(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        return {
            "running": self._running,
            "healthy": self.healthy(now_ms),
            "symbols": list(self._symbols),
            "order_events": self._order_events,
            "last_order_ts_ms": self._last_order_ts_ms,
            "ticker_age_ms": {
                sym: self.ticker_age_ms(sym, now_ms) for sym in self._symbols
            },
            "errors": dict(self._errors),
        }
