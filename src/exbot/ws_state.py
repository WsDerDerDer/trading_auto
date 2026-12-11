# -*- coding: utf-8 -*-
"""WebSocket 增量状态桥与公私分离共享总线（P1-02 / P2-06）。

提供三类组件：
1. :class:`WsStateBridge`：向后兼容的单账号联合桥（同时订阅 ``watch_ticker`` 与 ``watch_orders``）；
2. :class:`PublicMarketWsPool`（P2-06 / AUD-SR-P0-04）：按 ``(exchange, sandbox, symbol)`` 共享公开行情流，
   同交易所同环境下多账号复用同一份行情缓存，实盘与沙盒严格隔离，单标的独立退避重连不连坐；
3. :class:`PrivateAccountWsBridge`（P2-06 / AUD-SR-P1-02）：按 ``account_id`` 严格隔离的私有订单流，
   缓存键 ``(account_id, order_id)`` 带 LRU 上限，单账号 WS 故障或心跳超时仅降级该账号回退 REST。
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import OrderedDict
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from exexec.models import OrderResult, Ticker

__all__ = [
    "DEFAULT_MAX_CACHED_ORDERS",
    "DEFAULT_WS_RECEIVE_TIMEOUT_SEC",
    "DEFAULT_PRIVATE_WS_RECEIVE_TIMEOUT_SEC",
    "WsStateBridge",
    "PublicMarketWsPool",
    "PrivateAccountWsBridge",
]

logger = logging.getLogger(__name__)

#: ``watch_*`` 立即返回时的最小让出时间，防止事件循环被忙等饿死。
_MIN_YIELD_SEC = 0.001
#: 默认有界订单 LRU 容量上限（P1-01）。
DEFAULT_MAX_CACHED_ORDERS = 2_000
#: 默认公开行情 WS 单次接收超时（秒），防止半开连接永久挂起（AUD-SR-P1-02）。
DEFAULT_WS_RECEIVE_TIMEOUT_SEC = 30.0
#: 默认私有订单流 WS 单次接收超时（秒），空闲账号避免 30s 误触发超时重连风暴。
DEFAULT_PRIVATE_WS_RECEIVE_TIMEOUT_SEC = 120.0


def _compute_backoff(attempt: int, base_sec: float, max_sec: float) -> float:
    exp = min(attempt, 10)
    raw = min(max_sec, base_sec * (2 ** exp))
    jitter = random.uniform(0.5, 1.5)
    return min(max_sec, raw * jitter)


def _backend_supports_ws(backend: Any) -> bool:
    fn = getattr(backend, "supports_ws", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001
        return False


class WsStateBridge:
    """订阅 ``watch_ticker`` / ``watch_orders`` 并维护最新状态缓存（向后兼容单账号桥）。"""

    def __init__(
        self,
        backend: Any,
        symbols: Sequence[str],
        *,
        stale_ms: int = 5_000,
        stop_timeout_sec: float = 5.0,
        max_orders: int = DEFAULT_MAX_CACHED_ORDERS,
        reconnect_base_sec: float = 0.5,
        reconnect_max_sec: float = 30.0,
        receive_timeout_sec: float = DEFAULT_WS_RECEIVE_TIMEOUT_SEC,
        orders_receive_timeout_sec: float = DEFAULT_PRIVATE_WS_RECEIVE_TIMEOUT_SEC,
        now_ms_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        self._backend = backend
        self._symbols: List[str] = sorted({str(s) for s in symbols if s})
        self._stale_ms = max(1, int(stale_ms))
        self._stop_timeout_sec = max(0.1, float(stop_timeout_sec))
        self._max_orders = max(1, int(max_orders))
        self._reconnect_base_sec = max(0.01, float(reconnect_base_sec))
        self._reconnect_max_sec = max(self._reconnect_base_sec, float(reconnect_max_sec))
        self._receive_timeout_sec = max(0.05, float(receive_timeout_sec))
        self._orders_receive_timeout_sec = max(0.05, float(orders_receive_timeout_sec))
        self._now_ms_fn = now_ms_fn
        self._tickers: Dict[str, Ticker] = {}
        self._ticker_ts_ms: Dict[str, int] = {}
        self._orders: "OrderedDict[str, OrderResult]" = OrderedDict()
        self._order_ts_ms: "OrderedDict[str, int]" = OrderedDict()
        self._order_events: int = 0
        self._last_order_ts_ms: Optional[int] = None
        self._reconnect_count: int = 0
        self._ticker_tasks: Dict[str, asyncio.Task[Any]] = {}
        self._orders_tasks: Dict[str, asyncio.Task[Any]] = {}
        self._errors: Dict[str, str] = {}
        self._running = False

    def _now_ms(self, now_ms: Optional[int] = None) -> int:
        if now_ms is not None:
            return int(now_ms)
        if self._now_ms_fn is not None:
            return int(self._now_ms_fn())
        return int(time.time() * 1000)

    def _put_order(self, order_id: str, order: OrderResult, ts_ms: int) -> None:
        if order_id in self._orders:
            self._orders.move_to_end(order_id)
        self._orders[order_id] = order
        if order_id in self._order_ts_ms:
            self._order_ts_ms.move_to_end(order_id)
        self._order_ts_ms[order_id] = ts_ms
        while len(self._orders) > self._max_orders:
            evicted_id, _ = self._orders.popitem(last=False)
            self._order_ts_ms.pop(evicted_id, None)
        while len(self._order_ts_ms) > self._max_orders:
            evicted_id, _ = self._order_ts_ms.popitem(last=False)
            self._orders.pop(evicted_id, None)

    def _backoff_delay(self, attempt: int) -> float:
        return _compute_backoff(attempt, self._reconnect_base_sec, self._reconnect_max_sec)

    @property
    def running(self) -> bool:
        return self._running

    @property
    def order_events(self) -> int:
        return self._order_events

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    def get_reconnect_count(self) -> int:
        return self._reconnect_count

    @property
    def errors(self) -> Dict[str, str]:
        return dict(self._errors)

    @property
    def symbols(self) -> List[str]:
        return list(self._symbols)

    def supported(self) -> bool:
        return _backend_supports_ws(self._backend)

    def _spawn_symbol_tasks(self, symbol: str) -> None:
        if symbol not in self._ticker_tasks or self._ticker_tasks[symbol].done():
            self._ticker_tasks[symbol] = asyncio.create_task(self._ticker_loop(symbol))
        if symbol not in self._orders_tasks or self._orders_tasks[symbol].done():
            self._orders_tasks[symbol] = asyncio.create_task(self._orders_loop(symbol))

    async def start(self) -> bool:
        if self._running:
            return True
        if not self._symbols or not self.supported():
            return False
        self._running = True
        for sym in self._symbols:
            self._spawn_symbol_tasks(sym)
        return True

    def add_symbol(self, symbol: str) -> bool:
        sym = str(symbol or "").strip()
        if not sym or sym in self._symbols:
            return False
        self._symbols = sorted(set(self._symbols) | {sym})
        if self._running:
            self._spawn_symbol_tasks(sym)
        return True

    async def remove_symbol(self, symbol: str) -> bool:
        sym = str(symbol or "").strip()
        if sym not in self._symbols:
            return False
        self._symbols = [s for s in self._symbols if s != sym]
        tasks: List[asyncio.Task[Any]] = []
        t_task = self._ticker_tasks.pop(sym, None)
        if t_task is not None:
            t_task.cancel()
            tasks.append(t_task)
        o_task = self._orders_tasks.pop(sym, None)
        if o_task is not None:
            o_task.cancel()
            tasks.append(o_task)
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=self._stop_timeout_sec,
                )
            except Exception:  # noqa: BLE001
                pass
        self._tickers.pop(sym, None)
        self._ticker_ts_ms.pop(sym, None)
        self._errors.pop(f"ticker:{sym}", None)
        self._errors.pop(f"orders:{sym}", None)
        return True

    async def stop(self) -> None:
        self._running = False
        tasks: List[asyncio.Task[Any]] = list(self._ticker_tasks.values()) + list(
            self._orders_tasks.values()
        )
        self._ticker_tasks.clear()
        self._orders_tasks.clear()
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
            except Exception as exc:  # noqa: BLE001
                self._errors["stop"] = f"{type(exc).__name__}: {exc}"
                logger.warning("WS 桥停止异常: %s", exc)
        for task in tasks:
            if not task.done():
                task.cancel()

    async def _ticker_loop(self, symbol: str) -> None:
        key = f"ticker:{symbol}"
        attempt = 0
        while self._running and symbol in self._symbols:
            started = time.monotonic()
            try:
                ticker = await asyncio.wait_for(
                    self._backend.watch_ticker(symbol),
                    timeout=self._receive_timeout_sec,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._errors[key] = f"{type(exc).__name__}: {exc}"
                self._reconnect_count += 1
                delay = self._backoff_delay(attempt)
                attempt += 1
                logger.warning(
                    "WS ticker 订阅异常 (%s), %.2fs 后重试 (attempt=%d): %s",
                    symbol,
                    delay,
                    attempt,
                    exc,
                )
                await asyncio.sleep(delay)
                continue
            attempt = 0
            self._tickers[symbol] = ticker
            self._ticker_ts_ms[symbol] = self._now_ms()
            self._errors.pop(key, None)
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    async def _orders_loop(self, symbol: str) -> None:
        key = f"orders:{symbol}"
        attempt = 0
        while self._running and symbol in self._symbols:
            started = time.monotonic()
            try:
                orders = await asyncio.wait_for(
                    self._backend.watch_orders(symbol),
                    timeout=self._orders_receive_timeout_sec,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._errors[key] = f"{type(exc).__name__}: {exc}"
                self._reconnect_count += 1
                delay = self._backoff_delay(attempt)
                attempt += 1
                logger.warning(
                    "WS orders 订阅异常 (%s), %.2fs 后重试 (attempt=%d): %s",
                    symbol,
                    delay,
                    attempt,
                    exc,
                )
                await asyncio.sleep(delay)
                continue
            attempt = 0
            now_ms = self._now_ms()
            for order in orders or []:
                oid = str(order.id or "")
                if oid:
                    self._put_order(oid, order, now_ms)
            self._order_events += len(orders or [])
            self._last_order_ts_ms = now_ms
            self._errors.pop(key, None)
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    def latest_ticker(self, symbol: str) -> Optional[Ticker]:
        return self._tickers.get(symbol)

    def ticker_age_ms(self, symbol: str, now_ms: Optional[int] = None) -> Optional[int]:
        ts = self._ticker_ts_ms.get(symbol)
        if ts is None:
            return None
        now = self._now_ms(now_ms)
        return max(0, now - ts)

    def latest_price(self, symbol: str, now_ms: Optional[int] = None) -> Optional[Decimal]:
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
        oid = str(order_id)
        order = self._orders.get(oid)
        if order is None:
            return None
        ts = self._order_ts_ms.get(oid)
        if ts is None:
            return None
        now = self._now_ms(now_ms)
        if max(0, now - ts) > self._stale_ms:
            return None
        return order

    def warming_up(self) -> bool:
        return all(sym not in self._ticker_ts_ms for sym in self._symbols)

    def symbol_healthy(self, symbol: str, now_ms: Optional[int] = None) -> bool:
        if not self._running or symbol not in self._symbols:
            return False
        t_task = self._ticker_tasks.get(symbol)
        o_task = self._orders_tasks.get(symbol)
        if t_task is None or t_task.done() or o_task is None or o_task.done():
            return False
        if f"ticker:{symbol}" in self._errors or f"orders:{symbol}" in self._errors:
            return False
        return self.latest_price(symbol, now_ms) is not None

    def healthy(self, now_ms: Optional[int] = None) -> bool:
        if not self._running or not self._symbols:
            return False
        return all(self.symbol_healthy(sym, now_ms) for sym in self._symbols)

    def status(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        return {
            "running": self._running,
            "healthy": self.healthy(now_ms),
            "symbols": list(self._symbols),
            "order_events": self._order_events,
            "cached_orders": len(self._orders),
            "last_order_ts_ms": self._last_order_ts_ms,
            "reconnect_count": self._reconnect_count,
            "ticker_age_ms": {
                sym: self.ticker_age_ms(sym, now_ms) for sym in self._symbols
            },
            "errors": dict(self._errors),
        }


# --------------------------------------------------------------------------- #
# P2-06: 公私分离共享 WS 总线
# --------------------------------------------------------------------------- #


class PublicMarketWsPool:
    """按 ``(exchange, sandbox, symbol)`` 共享的公开行情 WS 连接池（P2-06 / AUD-SR-P0-04）。

    同一交易所且同一环境（live / sandbox）下的多个账号共享同一套公开 ticker 缓存与订阅协程，
    实盘与沙盒行情严格隔离，单标的异常按指数退避带抖动独立重连，绝不连坐其它标的或交易所。
    """

    def __init__(
        self,
        *,
        stale_ms: int = 5_000,
        stop_timeout_sec: float = 5.0,
        reconnect_base_sec: float = 0.5,
        reconnect_max_sec: float = 30.0,
        receive_timeout_sec: float = DEFAULT_WS_RECEIVE_TIMEOUT_SEC,
        now_ms_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        self._stale_ms = max(1, int(stale_ms))
        self._stop_timeout_sec = max(0.1, float(stop_timeout_sec))
        self._reconnect_base_sec = max(0.01, float(reconnect_base_sec))
        self._reconnect_max_sec = max(self._reconnect_base_sec, float(reconnect_max_sec))
        self._receive_timeout_sec = max(0.05, float(receive_timeout_sec))
        self._now_ms_fn = now_ms_fn
        self._backends: Dict[Tuple[str, bool], Any] = {}
        self._subscriptions: set[Tuple[str, bool, str]] = set()
        self._tickers: Dict[Tuple[str, bool, str], Ticker] = {}
        self._ticker_ts_ms: Dict[Tuple[str, bool, str], int] = {}
        self._tasks: Dict[Tuple[str, bool, str], asyncio.Task[Any]] = {}
        self._errors: Dict[Tuple[str, bool, str], str] = {}
        self._reconnect_count: int = 0
        self._reconnect_counts: Dict[Tuple[str, bool, str], int] = {}
        self._running = False

    def _now_ms(self, now_ms: Optional[int] = None) -> int:
        if now_ms is not None:
            return int(now_ms)
        if self._now_ms_fn is not None:
            return int(self._now_ms_fn())
        return int(time.time() * 1000)

    @staticmethod
    def _backend_key(exchange: str, sandbox: bool = False) -> Tuple[str, bool]:
        return (str(exchange or "").strip().lower(), bool(sandbox))

    @staticmethod
    def _norm_key(exchange: str, symbol: str, sandbox: bool = False) -> Tuple[str, bool, str]:
        return (str(exchange or "").strip().lower(), bool(sandbox), str(symbol or "").strip())

    @staticmethod
    def _format_sub_key(key: Tuple[str, bool, str]) -> str:
        ex, sbx, sym = key
        env = "sandbox" if sbx else "live"
        return f"{ex}:{env}:{sym}"

    @property
    def running(self) -> bool:
        return self._running

    @property
    def errors(self) -> Dict[Tuple[str, bool, str], str]:
        return dict(self._errors)

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    def get_reconnect_count(
        self,
        exchange: Optional[str] = None,
        *,
        sandbox: Optional[bool] = None,
        symbol: Optional[str] = None,
    ) -> int:
        """返回累计重连次数，支持按 ``exchange`` / ``sandbox`` / ``symbol`` 过滤。"""
        if exchange is None and sandbox is None and symbol is None:
            return self._reconnect_count
        norm_ex = str(exchange).strip().lower() if exchange is not None else None
        norm_sbx = bool(sandbox) if sandbox is not None else None
        norm_sym = str(symbol).strip() if symbol is not None else None
        total = 0
        for (ex, sbx, sym), cnt in self._reconnect_counts.items():
            if norm_ex is not None and ex != norm_ex:
                continue
            if norm_sbx is not None and sbx != norm_sbx:
                continue
            if norm_sym is not None and sym != norm_sym:
                continue
            total += cnt
        return total

    def register_backend(self, exchange: str, backend: Any, *, sandbox: bool = False) -> None:
        """为指定 ``(exchange, sandbox)`` 注册公共行情 WS 后端（同环境多账号复用，实盘/沙盒隔离）。"""
        bkey = self._backend_key(exchange, sandbox=sandbox)
        if not bkey[0]:
            raise ValueError("exchange 不能为空")
        self._backends[bkey] = backend

    def _spawn_task(self, key: Tuple[str, bool, str]) -> None:
        ex, sbx, sym = key
        backend = self._backends.get((ex, sbx))
        if backend is None or not _backend_supports_ws(backend):
            return
        task = self._tasks.get(key)
        if task is None or task.done():
            self._tasks[key] = asyncio.create_task(self._ticker_loop(ex, sbx, sym, backend))

    def subscribe(
        self,
        exchange: str,
        symbol: str,
        *,
        backend: Optional[Any] = None,
        sandbox: bool = False,
    ) -> bool:
        """订阅 ``(exchange, sandbox, symbol)`` 公开行情；若已在运行则立即启动独立协程。"""
        key = self._norm_key(exchange, symbol, sandbox=sandbox)
        if not key[0] or not key[2]:
            return False
        bkey = (key[0], key[1])
        if backend is not None and bkey not in self._backends:
            self._backends[bkey] = backend
        is_new = key not in self._subscriptions
        self._subscriptions.add(key)
        if self._running:
            self._spawn_task(key)
        return is_new

    async def unsubscribe(self, exchange: str, symbol: str, *, sandbox: bool = False) -> bool:
        """取消 ``(exchange, sandbox, symbol)`` 公开行情订阅并停止其独立协程。"""
        key = self._norm_key(exchange, symbol, sandbox=sandbox)
        if key not in self._subscriptions:
            return False
        self._subscriptions.discard(key)
        task = self._tasks.pop(key, None)
        if task is not None:
            task.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(task, return_exceptions=True),
                    timeout=self._stop_timeout_sec,
                )
            except Exception:  # noqa: BLE001
                pass
        self._tickers.pop(key, None)
        self._ticker_ts_ms.pop(key, None)
        self._errors.pop(key, None)
        return True

    async def start(self) -> bool:
        if self._running:
            return True
        if not self._subscriptions:
            return False
        self._running = True
        started_any = False
        for key in sorted(self._subscriptions):
            self._spawn_task(key)
            if key in self._tasks:
                started_any = True
        if not started_any:
            self._running = False
            return False
        return True

    async def stop(self) -> None:
        self._running = False
        tasks = list(self._tasks.values())
        self._tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=self._stop_timeout_sec,
                )
            except Exception:  # noqa: BLE001
                pass

    async def _ticker_loop(
        self, exchange: str, sandbox: bool, symbol: str, backend: Any
    ) -> None:
        key = (exchange, sandbox, symbol)
        env = "sandbox" if sandbox else "live"
        attempt = 0
        while self._running and key in self._subscriptions:
            started = time.monotonic()
            try:
                ticker = await asyncio.wait_for(
                    backend.watch_ticker(symbol),
                    timeout=self._receive_timeout_sec,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._errors[key] = f"{type(exc).__name__}: {exc}"
                self._reconnect_count += 1
                self._reconnect_counts[key] = self._reconnect_counts.get(key, 0) + 1
                delay = _compute_backoff(
                    attempt, self._reconnect_base_sec, self._reconnect_max_sec
                )
                attempt += 1
                logger.warning(
                    "PublicMarketWsPool (%s:%s:%s) 异常，%.2fs 后重连 (attempt=%d): %s",
                    exchange,
                    env,
                    symbol,
                    delay,
                    attempt,
                    exc,
                )
                await asyncio.sleep(delay)
                continue
            attempt = 0
            self._tickers[key] = ticker
            self._ticker_ts_ms[key] = self._now_ms()
            self._errors.pop(key, None)
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    def latest_ticker(
        self, exchange: str, symbol: str, *, sandbox: bool = False
    ) -> Optional[Ticker]:
        return self._tickers.get(self._norm_key(exchange, symbol, sandbox=sandbox))

    def ticker_age_ms(
        self,
        exchange: str,
        symbol: str,
        now_ms: Optional[int] = None,
        *,
        sandbox: bool = False,
    ) -> Optional[int]:
        ts = self._ticker_ts_ms.get(self._norm_key(exchange, symbol, sandbox=sandbox))
        if ts is None:
            return None
        return max(0, self._now_ms(now_ms) - ts)

    def latest_price(
        self,
        exchange: str,
        symbol: str,
        now_ms: Optional[int] = None,
        *,
        sandbox: bool = False,
    ) -> Optional[Decimal]:
        key = self._norm_key(exchange, symbol, sandbox=sandbox)
        ticker = self._tickers.get(key)
        if ticker is None:
            return None
        age = self.ticker_age_ms(key[0], key[2], now_ms, sandbox=key[1])
        if age is None or age > self._stale_ms:
            return None
        px = ticker.last if ticker.last is not None else (ticker.bid or ticker.ask)
        if px is None or px <= Decimal("0"):
            return None
        return px

    def symbol_healthy(
        self,
        exchange: str,
        symbol: str,
        now_ms: Optional[int] = None,
        *,
        sandbox: bool = False,
    ) -> bool:
        key = self._norm_key(exchange, symbol, sandbox=sandbox)
        if not self._running or key not in self._subscriptions:
            return False
        task = self._tasks.get(key)
        if task is None or task.done():
            return False
        if key in self._errors:
            return False
        return self.latest_price(key[0], key[2], now_ms, sandbox=key[1]) is not None

    def healthy(self, now_ms: Optional[int] = None) -> bool:
        if not self._running or not self._subscriptions:
            return False
        return all(
            self.symbol_healthy(ex, sym, now_ms, sandbox=sbx)
            for ex, sbx, sym in self._subscriptions
        )

    def status(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        return {
            "running": self._running,
            "healthy": self.healthy(now_ms),
            "reconnect_count": self._reconnect_count,
            "subscriptions": [
                self._format_sub_key(key) for key in sorted(self._subscriptions)
            ],
            "ticker_age_ms": {
                self._format_sub_key(key): self.ticker_age_ms(
                    key[0], key[2], now_ms, sandbox=key[1]
                )
                for key in sorted(self._subscriptions)
            },
            "errors": {
                self._format_sub_key(key): err for key, err in self._errors.items()
            },
        }


class PrivateAccountWsBridge:
    """按 ``account_id`` 严格隔离的私有订单流 WS 桥（P2-06 / AUD-SR-P1-02）。

    * 缓存键为 ``(account_id, order_id)``，带 LRU 容量上限；
    * ``watch_orders`` 强制带 ``asyncio.wait_for`` 接收超时防止半开连接永久挂起；
    * ``healthy()`` 校验事件/心跳新鲜度，超时即报不健康触发重连与 REST 回退；
    * 单账号私有 WS 异常仅影响该账号自身，不影响同进程其它账号。
    """

    def __init__(
        self,
        account_id: str,
        backend: Any,
        symbols: Sequence[str],
        *,
        stale_ms: int = 5_000,
        heartbeat_stale_ms: Optional[int] = None,
        stop_timeout_sec: float = 5.0,
        max_orders: int = DEFAULT_MAX_CACHED_ORDERS,
        reconnect_base_sec: float = 0.5,
        reconnect_max_sec: float = 30.0,
        receive_timeout_sec: float = DEFAULT_PRIVATE_WS_RECEIVE_TIMEOUT_SEC,
        now_ms_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        self.account_id = str(account_id or "default").strip() or "default"
        self._backend = backend
        self._symbols: List[str] = sorted({str(s) for s in symbols if s})
        self._stale_ms = max(1, int(stale_ms))
        self._receive_timeout_sec = max(0.05, float(receive_timeout_sec))
        self._heartbeat_stale_ms = (
            max(1, int(heartbeat_stale_ms))
            if heartbeat_stale_ms is not None
            else max(self._stale_ms, int(self._receive_timeout_sec * 1000 * 1.5))
        )
        self._stop_timeout_sec = max(0.1, float(stop_timeout_sec))
        self._max_orders = max(1, int(max_orders))
        self._reconnect_base_sec = max(0.01, float(reconnect_base_sec))
        self._reconnect_max_sec = max(self._reconnect_base_sec, float(reconnect_max_sec))
        self._now_ms_fn = now_ms_fn
        self._orders: "OrderedDict[Tuple[str, str], OrderResult]" = OrderedDict()
        self._order_ts_ms: "OrderedDict[Tuple[str, str], int]" = OrderedDict()
        self._order_events: int = 0
        self._last_order_ts_ms: Optional[int] = None
        self._last_event_ts_ms: Optional[int] = None
        self._last_heartbeat_ts_ms: Optional[int] = None
        self._reconnect_count: int = 0
        self._reconnect_counts_by_symbol: Dict[str, int] = {}
        self._orders_tasks: Dict[str, asyncio.Task[Any]] = {}
        self._errors: Dict[str, str] = {}
        self._running = False

    def _now_ms(self, now_ms: Optional[int] = None) -> int:
        if now_ms is not None:
            return int(now_ms)
        if self._now_ms_fn is not None:
            return int(self._now_ms_fn())
        return int(time.time() * 1000)

    def _put_order(self, order_id: str, order: OrderResult, ts_ms: int) -> None:
        key = (self.account_id, str(order_id))
        if key in self._orders:
            self._orders.move_to_end(key)
        self._orders[key] = order
        if key in self._order_ts_ms:
            self._order_ts_ms.move_to_end(key)
        self._order_ts_ms[key] = ts_ms
        while len(self._orders) > self._max_orders:
            evicted_key, _ = self._orders.popitem(last=False)
            self._order_ts_ms.pop(evicted_key, None)
        while len(self._order_ts_ms) > self._max_orders:
            evicted_key, _ = self._order_ts_ms.popitem(last=False)
            self._orders.pop(evicted_key, None)

    @property
    def running(self) -> bool:
        return self._running

    @property
    def symbols(self) -> List[str]:
        return list(self._symbols)

    @property
    def order_events(self) -> int:
        return self._order_events

    @property
    def last_event_ts_ms(self) -> Optional[int]:
        return self._last_event_ts_ms

    @property
    def last_heartbeat_ts_ms(self) -> Optional[int]:
        return self._last_heartbeat_ts_ms

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    def get_reconnect_count(self, symbol: Optional[str] = None) -> int:
        if symbol is None:
            return self._reconnect_count
        return self._reconnect_counts_by_symbol.get(str(symbol).strip(), 0)

    def record_heartbeat(self, now_ms: Optional[int] = None) -> int:
        """记录私有流心跳时间戳并返回记录值。"""
        ts = self._now_ms(now_ms)
        self._last_heartbeat_ts_ms = ts
        return ts

    @property
    def errors(self) -> Dict[str, str]:
        return dict(self._errors)

    def supported(self) -> bool:
        return _backend_supports_ws(self._backend)

    def _spawn_symbol_task(self, symbol: str) -> None:
        task = self._orders_tasks.get(symbol)
        if task is None or task.done():
            self._orders_tasks[symbol] = asyncio.create_task(self._orders_loop(symbol))

    async def start(self) -> bool:
        if self._running:
            return True
        if not self._symbols or not self.supported():
            return False
        self._running = True
        self._last_heartbeat_ts_ms = self._now_ms()
        for sym in self._symbols:
            self._spawn_symbol_task(sym)
        return True

    def add_symbol(self, symbol: str) -> bool:
        sym = str(symbol or "").strip()
        if not sym or sym in self._symbols:
            return False
        self._symbols = sorted(set(self._symbols) | {sym})
        if self._running:
            self._spawn_symbol_task(sym)
        return True

    async def remove_symbol(self, symbol: str) -> bool:
        sym = str(symbol or "").strip()
        if sym not in self._symbols:
            return False
        self._symbols = [s for s in self._symbols if s != sym]
        task = self._orders_tasks.pop(sym, None)
        if task is not None:
            task.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(task, return_exceptions=True),
                    timeout=self._stop_timeout_sec,
                )
            except Exception:  # noqa: BLE001
                pass
        self._errors.pop(f"orders:{sym}", None)
        return True

    async def stop(self) -> None:
        self._running = False
        tasks = list(self._orders_tasks.values())
        self._orders_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=self._stop_timeout_sec,
                )
            except Exception:  # noqa: BLE001
                pass

    async def _orders_loop(self, symbol: str) -> None:
        err_key = f"orders:{symbol}"
        attempt = 0
        while self._running and symbol in self._symbols:
            if self._last_heartbeat_ts_ms is None or attempt > 0:
                self._last_heartbeat_ts_ms = self._now_ms()
            started = time.monotonic()
            try:
                orders = await asyncio.wait_for(
                    self._backend.watch_orders(symbol),
                    timeout=self._receive_timeout_sec,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._errors[err_key] = f"{type(exc).__name__}: {exc}"
                self._reconnect_count += 1
                self._reconnect_counts_by_symbol[symbol] = (
                    self._reconnect_counts_by_symbol.get(symbol, 0) + 1
                )
                delay = _compute_backoff(
                    attempt, self._reconnect_base_sec, self._reconnect_max_sec
                )
                attempt += 1
                logger.warning(
                    "PrivateAccountWsBridge [%s] orders(%s) 异常，%.2fs 后重连 (attempt=%d): %s",
                    self.account_id,
                    symbol,
                    delay,
                    attempt,
                    exc,
                )
                await asyncio.sleep(delay)
                continue
            attempt = 0
            now_ms = self._now_ms()
            for order in orders or []:
                oid = str(order.id or "")
                if oid:
                    self._put_order(oid, order, now_ms)
            self._order_events += len(orders or [])
            self._last_order_ts_ms = now_ms
            self._last_event_ts_ms = now_ms
            self._last_heartbeat_ts_ms = now_ms
            self._errors.pop(err_key, None)
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    def cached_order(
        self, order_id: str, now_ms: Optional[int] = None
    ) -> Optional[OrderResult]:
        """按 ``(self.account_id, order_id)`` 读取未过期的私有订单缓存。"""
        key = (self.account_id, str(order_id))
        order = self._orders.get(key)
        if order is None:
            return None
        ts = self._order_ts_ms.get(key)
        if ts is None:
            return None
        if max(0, self._now_ms(now_ms) - ts) > self._stale_ms:
            return None
        return order

    def healthy(self, now_ms: Optional[int] = None) -> bool:
        if not self._running or not self._symbols:
            return False
        for sym in self._symbols:
            t = self._orders_tasks.get(sym)
            if t is None or t.done() or f"orders:{sym}" in self._errors:
                return False
        candidates = [
            ts
            for ts in (
                self._last_event_ts_ms,
                self._last_heartbeat_ts_ms,
                self._last_order_ts_ms,
            )
            if ts is not None
        ]
        if not candidates:
            return False
        latest_ts = max(candidates)
        eff_stale_ms = self._heartbeat_stale_ms
        if max(0, self._now_ms(now_ms) - latest_ts) > eff_stale_ms:
            return False
        return True

    def status(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        return {
            "account_id": self.account_id,
            "running": self._running,
            "healthy": self.healthy(now_ms),
            "symbols": list(self._symbols),
            "order_events": self._order_events,
            "cached_orders": len(self._orders),
            "last_order_ts_ms": self._last_order_ts_ms,
            "last_event_ts_ms": self._last_event_ts_ms,
            "last_heartbeat_ts_ms": self._last_heartbeat_ts_ms,
            "reconnect_count": self._reconnect_count,
            "errors": dict(self._errors),
        }
