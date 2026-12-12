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
import inspect
import logging
import random
import time
import zlib
from collections import OrderedDict
from decimal import Decimal
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from exexec.exchanges.base import GridNotSupported
from exexec.models import OrderResult, Ticker

__all__ = [
    "DEFAULT_MAX_CACHED_ORDERS",
    "DEFAULT_WS_RECEIVE_TIMEOUT_SEC",
    "DEFAULT_PRIVATE_WS_RECEIVE_TIMEOUT_SEC",
    "WsStateBridge",
    "PublicMarketWsPool",
    "PrivateAccountWsBridge",
    "L2OrderBookCache",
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
#: 默认交易所行情时间戳滞后陈旧阈值（毫秒，P1-06）。
DEFAULT_STALE_EXCHANGE_MS = 3_000
#: 默认 Binance listenKey 定时续期间隔（秒，30 分钟，P1-06）。
DEFAULT_LISTEN_KEY_RENEW_INTERVAL_SEC = 1800.0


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


def _extract_exchange_ts_ms(ticker: Any) -> int:
    raw = getattr(ticker, "timestamp", None)
    if raw is None:
        return 0
    try:
        val = int(raw)
        return val if val > 0 else 0
    except (TypeError, ValueError):
        return 0


def _is_listen_key_expired_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "listenkeyexpired" in text or ("listenkey" in text and "expired" in text)


class WsStateBridge:
    """订阅 ``watch_ticker`` / ``watch_orders`` 并维护最新状态缓存（向后兼容单账号桥）。"""

    def __init__(
        self,
        backend: Any,
        symbols: Sequence[str],
        *,
        stale_ms: int = 5_000,
        stale_exchange_ms: int = DEFAULT_STALE_EXCHANGE_MS,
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
        self._stale_exchange_ms = max(1, int(stale_exchange_ms))
        self._stop_timeout_sec = max(0.1, float(stop_timeout_sec))
        self._max_orders = max(1, int(max_orders))
        self._reconnect_base_sec = max(0.01, float(reconnect_base_sec))
        self._reconnect_max_sec = max(self._reconnect_base_sec, float(reconnect_max_sec))
        self._receive_timeout_sec = max(0.05, float(receive_timeout_sec))
        self._orders_receive_timeout_sec = max(0.05, float(orders_receive_timeout_sec))
        self._now_ms_fn = now_ms_fn
        self._tickers: Dict[str, Ticker] = {}
        self._ticker_ts_ms: Dict[str, int] = {}
        self._ticker_exchange_ts_ms: Dict[str, int] = {}
        self._ticker_stale: Dict[str, bool] = {}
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
        watch_bt = getattr(self._backend, "watch_book_ticker", None)
        use_book_ticker = callable(watch_bt)
        downgraded_logged = False
        while self._running and symbol in self._symbols:
            started = time.monotonic()
            try:
                if use_book_ticker:
                    try:
                        ticker = await asyncio.wait_for(
                            watch_bt(symbol),
                            timeout=self._receive_timeout_sec,
                        )
                    except (GridNotSupported, NotImplementedError, AttributeError) as bt_exc:
                        use_book_ticker = False
                        if not downgraded_logged:
                            downgraded_logged = True
                            logger.warning(
                                "WS bookTicker 不支持 (%s)，已自动降级回 watch_ticker: %s",
                                symbol,
                                bt_exc,
                            )
                        ticker = await asyncio.wait_for(
                            self._backend.watch_ticker(symbol),
                            timeout=self._receive_timeout_sec,
                        )
                else:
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
            recv_ts = self._now_ms()
            ex_ts = _extract_exchange_ts_ms(ticker)
            prev_ex_ts = self._ticker_exchange_ts_ms.get(symbol, 0)
            is_stale = False
            if ex_ts > 0:
                if prev_ex_ts > 0 and ex_ts < prev_ex_ts:
                    is_stale = True
                elif (recv_ts - ex_ts) > self._stale_exchange_ms:
                    is_stale = True
                else:
                    self._ticker_exchange_ts_ms[symbol] = ex_ts
            self._tickers[symbol] = ticker
            self._ticker_ts_ms[symbol] = recv_ts
            self._ticker_stale[symbol] = is_stale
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
            except (asyncio.TimeoutError, TimeoutError):
                # P1-06: 私有订单流空闲接收超时与真实网络断连解耦，不计重连/错误
                continue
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

    def is_ticker_stale(self, symbol: str, now_ms: Optional[int] = None) -> bool:
        if self._ticker_stale.get(symbol, False):
            return True
        age = self.ticker_age_ms(symbol, now_ms)
        return age is None or age > self._stale_ms

    def latest_price(self, symbol: str, now_ms: Optional[int] = None) -> Optional[Decimal]:
        ticker = self._tickers.get(symbol)
        if ticker is None:
            return None
        if self.is_ticker_stale(symbol, now_ms):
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
        stale_exchange_ms: int = DEFAULT_STALE_EXCHANGE_MS,
        stop_timeout_sec: float = 5.0,
        reconnect_base_sec: float = 0.5,
        reconnect_max_sec: float = 30.0,
        receive_timeout_sec: float = DEFAULT_WS_RECEIVE_TIMEOUT_SEC,
        now_ms_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        self._stale_ms = max(1, int(stale_ms))
        self._stale_exchange_ms = max(1, int(stale_exchange_ms))
        self._stop_timeout_sec = max(0.1, float(stop_timeout_sec))
        self._reconnect_base_sec = max(0.01, float(reconnect_base_sec))
        self._reconnect_max_sec = max(self._reconnect_base_sec, float(reconnect_max_sec))
        self._receive_timeout_sec = max(0.05, float(receive_timeout_sec))
        self._now_ms_fn = now_ms_fn
        self._backends: Dict[Tuple[str, bool], Any] = {}
        self._subscriptions: set[Tuple[str, bool, str]] = set()
        self._tickers: Dict[Tuple[str, bool, str], Ticker] = {}
        self._ticker_ts_ms: Dict[Tuple[str, bool, str], int] = {}
        self._ticker_exchange_ts_ms: Dict[Tuple[str, bool, str], int] = {}
        self._ticker_stale: Dict[Tuple[str, bool, str], bool] = {}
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
        watch_bt = getattr(backend, "watch_book_ticker", None)
        use_book_ticker = callable(watch_bt)
        downgraded_logged = False
        while self._running and key in self._subscriptions:
            started = time.monotonic()
            try:
                if use_book_ticker:
                    try:
                        ticker = await asyncio.wait_for(
                            watch_bt(symbol),
                            timeout=self._receive_timeout_sec,
                        )
                    except (GridNotSupported, NotImplementedError, AttributeError) as bt_exc:
                        use_book_ticker = False
                        if not downgraded_logged:
                            downgraded_logged = True
                            logger.warning(
                                "PublicMarketWsPool (%s:%s:%s) bookTicker 不支持，已自动降级回 watch_ticker: %s",
                                exchange,
                                env,
                                symbol,
                                bt_exc,
                            )
                        ticker = await asyncio.wait_for(
                            backend.watch_ticker(symbol),
                            timeout=self._receive_timeout_sec,
                        )
                else:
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
            recv_ts = self._now_ms()
            ex_ts = _extract_exchange_ts_ms(ticker)
            prev_ex_ts = self._ticker_exchange_ts_ms.get(key, 0)
            is_stale = False
            if ex_ts > 0:
                if prev_ex_ts > 0 and ex_ts < prev_ex_ts:
                    is_stale = True
                elif (recv_ts - ex_ts) > self._stale_exchange_ms:
                    is_stale = True
                else:
                    self._ticker_exchange_ts_ms[key] = ex_ts
            self._tickers[key] = ticker
            self._ticker_ts_ms[key] = recv_ts
            self._ticker_stale[key] = is_stale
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

    def is_ticker_stale(
        self,
        exchange: str,
        symbol: str,
        now_ms: Optional[int] = None,
        *,
        sandbox: bool = False,
    ) -> bool:
        key = self._norm_key(exchange, symbol, sandbox=sandbox)
        if self._ticker_stale.get(key, False):
            return True
        age = self.ticker_age_ms(key[0], key[2], now_ms, sandbox=key[1])
        return age is None or age > self._stale_ms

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
        if self.is_ticker_stale(key[0], key[2], now_ms, sandbox=key[1]):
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
    """按 ``account_id`` 严格隔离的私有状态流 WS 桥（P2-06 / AUD-SR-P1-02 / P1-06）。

    * 订阅 ``watch_orders``，并按后端能力扩展订阅 ``watch_positions``、``watch_balance``、``watch_my_trades``；
    * 初次建连与断线重连后标记 ``syncing=True`` 执行全量 REST 快照补全与 ``on_reconnect_reconcile`` 回调；
    * 空闲接收超时（``TimeoutError``）与真实网络断连解耦：不计重连、不写错误字典；
    * 支持 Binance ``listenKey`` 每 30 分钟定时续期与 ``listenKeyExpired`` 触发重建连接。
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
        on_reconnect_reconcile: Optional[Callable[[], Any]] = None,
        enable_positions: bool = True,
        enable_balance: bool = True,
        enable_my_trades: bool = True,
        listen_key_renew_interval_sec: float = DEFAULT_LISTEN_KEY_RENEW_INTERVAL_SEC,
        reconcile_on_connect: bool = True,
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
        self._on_reconnect_reconcile = on_reconnect_reconcile
        self._enable_positions = bool(enable_positions)
        self._enable_balance = bool(enable_balance)
        self._enable_my_trades = bool(enable_my_trades)
        self._listen_key_renew_interval_sec = max(0.05, float(listen_key_renew_interval_sec))
        self._reconcile_on_connect = bool(reconcile_on_connect)

        self._orders: "OrderedDict[Tuple[str, str], OrderResult]" = OrderedDict()
        self._order_ts_ms: "OrderedDict[Tuple[str, str], int]" = OrderedDict()
        self._positions: Dict[str, Any] = {}
        self._positions_ts_ms: Optional[int] = None
        self._balances: Dict[str, Any] = {}
        self._balance_ts_ms: Optional[int] = None
        self._my_trades: "OrderedDict[Tuple[str, str], Any]" = OrderedDict()
        self._my_trades_ts_ms: Optional[int] = None

        self._order_events: int = 0
        self._position_events: int = 0
        self._balance_events: int = 0
        self._trade_events: int = 0
        self._last_order_ts_ms: Optional[int] = None
        self._last_event_ts_ms: Optional[int] = None
        self._last_heartbeat_ts_ms: Optional[int] = None
        self._reconnect_count: int = 0
        self._reconnect_counts_by_symbol: Dict[str, int] = {}
        self._syncing: bool = False
        self._reconcile_count: int = 0
        self._last_reconcile_ts_ms: Optional[int] = None
        self._reconcile_lock = asyncio.Lock()
        self._listen_key_renew_count: int = 0
        self._listen_key_expired_count: int = 0

        self._orders_tasks: Dict[str, asyncio.Task[Any]] = {}
        self._extra_tasks: Dict[str, asyncio.Task[Any]] = {}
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

    def _put_trade(self, trade: Any) -> None:
        tid = str(
            getattr(trade, "trade_id", None)
            or getattr(trade, "id", None)
            or (trade.get("trade_id") or trade.get("id") if isinstance(trade, Mapping) else "")
            or ""
        ).strip()
        if not tid:
            tid = f"t_{self._trade_events}_{self._now_ms()}"
        key = (self.account_id, tid)
        if key in self._my_trades:
            self._my_trades.move_to_end(key)
        self._my_trades[key] = trade
        while len(self._my_trades) > self._max_orders:
            self._my_trades.popitem(last=False)

    def _store_positions(self, positions: Any, ts_ms: int) -> None:
        if isinstance(positions, Mapping):
            self._positions = dict(positions)
        elif isinstance(positions, Sequence) and not isinstance(positions, (str, bytes)):
            updated: Dict[str, Any] = {}
            for idx, pos in enumerate(positions):
                sym = str(
                    getattr(pos, "symbol", None)
                    or (pos.get("symbol") if isinstance(pos, Mapping) else "")
                    or f"pos_{idx}"
                )
                side = str(
                    getattr(pos, "side", None)
                    or (pos.get("side") if isinstance(pos, Mapping) else "")
                    or ""
                )
                pkey = f"{sym}:{side}" if side else sym
                updated[pkey] = pos
            self._positions = updated
        self._positions_ts_ms = ts_ms

    def _store_balances(self, balances: Any, ts_ms: int) -> None:
        if isinstance(balances, Mapping):
            self._balances = dict(balances)
            self._balance_ts_ms = ts_ms

    def set_on_reconnect_reconcile(self, callback: Optional[Callable[[], Any]]) -> None:
        """注册建连/断线重连后的全量对账回调。"""
        self._on_reconnect_reconcile = callback

    @property
    def running(self) -> bool:
        return self._running

    @property
    def syncing(self) -> bool:
        return self._syncing

    @property
    def symbols(self) -> List[str]:
        return list(self._symbols)

    @property
    def order_events(self) -> int:
        return self._order_events

    @property
    def position_events(self) -> int:
        return self._position_events

    @property
    def balance_events(self) -> int:
        return self._balance_events

    @property
    def trade_events(self) -> int:
        return self._trade_events

    @property
    def reconcile_count(self) -> int:
        return self._reconcile_count

    @property
    def listen_key_renew_count(self) -> int:
        return self._listen_key_renew_count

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

    def latest_positions(self) -> Dict[str, Any]:
        return dict(self._positions)

    def latest_balances(self) -> Dict[str, Any]:
        return dict(self._balances)

    def recent_trades(self) -> List[Any]:
        return list(self._my_trades.values())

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

    def _has_listen_key_renew_hook(self) -> bool:
        for attr in ("renew_listen_key", "keepalive_listen_key"):
            if callable(getattr(self._backend, attr, None)):
                return True
        ex = getattr(self._backend, "_ex", None)
        if ex is not None:
            for attr in (
                "fapiPrivatePutListenKey",
                "dapiPrivatePutListenKey",
                "sapiPutUserDataStream",
                "publicPutUserDataStream",
            ):
                if callable(getattr(ex, attr, None)):
                    return True
        return False

    async def _renew_listen_key_once(self) -> bool:
        for attr in ("renew_listen_key", "keepalive_listen_key"):
            fn = getattr(self._backend, attr, None)
            if callable(fn):
                res = fn()
                if inspect.isawaitable(res):
                    await res
                return True
        ex = getattr(self._backend, "_ex", None)
        if ex is not None:
            for attr in (
                "fapiPrivatePutListenKey",
                "dapiPrivatePutListenKey",
                "sapiPutUserDataStream",
                "publicPutUserDataStream",
            ):
                fn = getattr(ex, attr, None)
                if callable(fn):
                    res = fn()
                    if inspect.isawaitable(res):
                        await res
                    return True
        return False

    async def _run_reconnect_reconcile(self, *, reason: str = "reconnect") -> None:
        """P1-06: 建连/断线重连后置 syncing=True 执行全量 REST 快照补全与外部回调。"""
        async with self._reconcile_lock:
            self._syncing = True
            try:
                now_ms = self._now_ms()
                fetch_open = getattr(self._backend, "fetch_open_orders", None)
                if callable(fetch_open):
                    for sym in list(self._symbols):
                        try:
                            res = fetch_open(sym)
                            orders = await res if inspect.isawaitable(res) else res
                            for order in orders or ():
                                oid = str(getattr(order, "id", "") or "")
                                if oid:
                                    self._put_order(oid, order, now_ms)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "PrivateAccountWsBridge [%s] %s REST fetch_open_orders(%s) 失败: %s",
                                self.account_id,
                                reason,
                                sym,
                                exc,
                            )

                fetch_pos = getattr(self._backend, "fetch_positions", None)
                if callable(fetch_pos):
                    try:
                        res = fetch_pos()
                        positions = await res if inspect.isawaitable(res) else res
                        if positions is not None:
                            self._store_positions(positions, now_ms)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "PrivateAccountWsBridge [%s] %s REST fetch_positions 失败: %s",
                            self.account_id,
                            reason,
                            exc,
                        )

                fetch_bal = getattr(self._backend, "fetch_balance", None)
                if callable(fetch_bal):
                    try:
                        res = fetch_bal()
                        balances = await res if inspect.isawaitable(res) else res
                        if balances is not None:
                            self._store_balances(balances, now_ms)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "PrivateAccountWsBridge [%s] %s REST fetch_balance 失败: %s",
                            self.account_id,
                            reason,
                            exc,
                        )

                fetch_trades = getattr(self._backend, "fetch_my_trades", None)
                if callable(fetch_trades):
                    for sym in list(self._symbols):
                        try:
                            res = fetch_trades(sym)
                            trades = await res if inspect.isawaitable(res) else res
                            for tr in trades or ():
                                self._put_trade(tr)
                            if trades is not None:
                                self._my_trades_ts_ms = now_ms
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "PrivateAccountWsBridge [%s] %s REST fetch_my_trades(%s) 失败: %s",
                                self.account_id,
                                reason,
                                sym,
                                exc,
                            )

                cb = self._on_reconnect_reconcile
                if callable(cb):
                    try:
                        res = cb()
                        if inspect.isawaitable(res):
                            await res
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "PrivateAccountWsBridge [%s] %s on_reconnect_reconcile 回调失败: %s",
                            self.account_id,
                            reason,
                            exc,
                        )

                self._reconcile_count += 1
                self._last_reconcile_ts_ms = self._now_ms()
            finally:
                self._syncing = False

    async def handle_listen_key_expired(self) -> None:
        """P1-06: 收到 Binance ``listenKeyExpired`` 事件时触发重建连接并全量 REST 补全。"""
        self._listen_key_expired_count += 1
        logger.warning(
            "PrivateAccountWsBridge [%s] 检测到 listenKeyExpired，触发重建连接与全量对账",
            self.account_id,
        )
        reset_fn = getattr(self._backend, "reset_listen_key", None) or getattr(
            self._backend, "close_ws", None
        )
        if callable(reset_fn):
            try:
                res = reset_fn()
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "PrivateAccountWsBridge [%s] 重建 listenKey/WS 连接失败: %s",
                    self.account_id,
                    exc,
                )
        await self._run_reconnect_reconcile(reason="listen_key_expired")

    def _spawn_extra_tasks(self) -> None:
        if self._enable_positions:
            if callable(getattr(self._backend, "watch_positions", None)):
                t = self._extra_tasks.get("positions")
                if t is None or t.done():
                    self._extra_tasks["positions"] = asyncio.create_task(self._positions_loop())
            else:
                logger.info(
                    "PrivateAccountWsBridge [%s] 后端不支持 watch_positions，已优雅降级",
                    self.account_id,
                )

        if self._enable_balance:
            if callable(getattr(self._backend, "watch_balance", None)):
                t = self._extra_tasks.get("balance")
                if t is None or t.done():
                    self._extra_tasks["balance"] = asyncio.create_task(self._balance_loop())
            else:
                logger.info(
                    "PrivateAccountWsBridge [%s] 后端不支持 watch_balance，已优雅降级",
                    self.account_id,
                )

        if self._enable_my_trades:
            if callable(getattr(self._backend, "watch_my_trades", None)):
                for sym in self._symbols:
                    key = f"my_trades:{sym}"
                    t = self._extra_tasks.get(key)
                    if t is None or t.done():
                        self._extra_tasks[key] = asyncio.create_task(self._my_trades_loop(sym))
            else:
                logger.info(
                    "PrivateAccountWsBridge [%s] 后端不支持 watch_my_trades，已优雅降级",
                    self.account_id,
                )

        if self._has_listen_key_renew_hook():
            t = self._extra_tasks.get("listen_key")
            if t is None or t.done():
                self._extra_tasks["listen_key"] = asyncio.create_task(self._listen_key_loop())

    async def start(self) -> bool:
        if self._running:
            return True
        if not self._symbols or not self.supported():
            return False
        self._running = True
        self._last_heartbeat_ts_ms = self._now_ms()
        for sym in self._symbols:
            self._spawn_symbol_task(sym)
        self._spawn_extra_tasks()
        if self._reconcile_on_connect:
            await self._run_reconnect_reconcile(reason="initial_connect")
        return True

    def add_symbol(self, symbol: str) -> bool:
        sym = str(symbol or "").strip()
        if not sym or sym in self._symbols:
            return False
        self._symbols = sorted(set(self._symbols) | {sym})
        if self._running:
            self._spawn_symbol_task(sym)
            if self._enable_my_trades and callable(getattr(self._backend, "watch_my_trades", None)):
                key = f"my_trades:{sym}"
                t = self._extra_tasks.get(key)
                if t is None or t.done():
                    self._extra_tasks[key] = asyncio.create_task(self._my_trades_loop(sym))
        return True

    async def remove_symbol(self, symbol: str) -> bool:
        sym = str(symbol or "").strip()
        if sym not in self._symbols:
            return False
        self._symbols = [s for s in self._symbols if s != sym]
        tasks_to_cancel: List[asyncio.Task[Any]] = []
        task = self._orders_tasks.pop(sym, None)
        if task is not None:
            tasks_to_cancel.append(task)
        mt_task = self._extra_tasks.pop(f"my_trades:{sym}", None)
        if mt_task is not None:
            tasks_to_cancel.append(mt_task)
        for t in tasks_to_cancel:
            t.cancel()
        if tasks_to_cancel:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks_to_cancel, return_exceptions=True),
                    timeout=self._stop_timeout_sec,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("PrivateAccountWsBridge remove_symbol(%s) stop error: %s", sym, exc)
        self._errors.pop(f"orders:{sym}", None)
        self._errors.pop(f"my_trades:{sym}", None)
        return True

    async def stop(self) -> None:
        self._running = False
        tasks = list(self._orders_tasks.values()) + list(self._extra_tasks.values())
        self._orders_tasks.clear()
        self._extra_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=self._stop_timeout_sec,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("PrivateAccountWsBridge stop gather error: %s", exc)

    async def _orders_loop(self, symbol: str) -> None:
        err_key = f"orders:{symbol}"
        attempt = 0
        needs_reconcile = False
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
            except (asyncio.TimeoutError, TimeoutError):
                # P1-06: 空闲超时与真实网络断连解耦（不递增 reconnect_count、不写错误字典）
                self._last_heartbeat_ts_ms = self._now_ms()
                continue
            except Exception as exc:  # noqa: BLE001
                self._errors[err_key] = f"{type(exc).__name__}: {exc}"
                self._reconnect_count += 1
                self._reconnect_counts_by_symbol[symbol] = (
                    self._reconnect_counts_by_symbol.get(symbol, 0) + 1
                )
                needs_reconcile = True
                if _is_listen_key_expired_error(exc):
                    await self.handle_listen_key_expired()
                    needs_reconcile = False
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
            if needs_reconcile:
                needs_reconcile = False
                await self._run_reconnect_reconcile(reason="orders_reconnect")
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    async def _positions_loop(self) -> None:
        err_key = "positions"
        attempt = 0
        needs_reconcile = False
        watch_fn = getattr(self._backend, "watch_positions", None)
        if not callable(watch_fn):
            return
        while self._running:
            started = time.monotonic()
            try:
                positions = await asyncio.wait_for(
                    watch_fn(),
                    timeout=self._receive_timeout_sec,
                )
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, TimeoutError):
                self._last_heartbeat_ts_ms = self._now_ms()
                continue
            except Exception as exc:  # noqa: BLE001
                self._errors[err_key] = f"{type(exc).__name__}: {exc}"
                self._reconnect_count += 1
                needs_reconcile = True
                if _is_listen_key_expired_error(exc):
                    await self.handle_listen_key_expired()
                    needs_reconcile = False
                delay = _compute_backoff(
                    attempt, self._reconnect_base_sec, self._reconnect_max_sec
                )
                attempt += 1
                logger.warning(
                    "PrivateAccountWsBridge [%s] positions 异常，%.2fs 后重连 (attempt=%d): %s",
                    self.account_id,
                    delay,
                    attempt,
                    exc,
                )
                await asyncio.sleep(delay)
                continue
            attempt = 0
            now_ms = self._now_ms()
            if positions is not None:
                self._store_positions(positions, now_ms)
                self._position_events += len(positions) if isinstance(positions, (list, tuple, dict)) else 1
            self._last_event_ts_ms = now_ms
            self._last_heartbeat_ts_ms = now_ms
            self._errors.pop(err_key, None)
            if needs_reconcile:
                needs_reconcile = False
                await self._run_reconnect_reconcile(reason="positions_reconnect")
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    async def _balance_loop(self) -> None:
        err_key = "balance"
        attempt = 0
        needs_reconcile = False
        watch_fn = getattr(self._backend, "watch_balance", None)
        if not callable(watch_fn):
            return
        while self._running:
            started = time.monotonic()
            try:
                balances = await asyncio.wait_for(
                    watch_fn(),
                    timeout=self._receive_timeout_sec,
                )
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, TimeoutError):
                self._last_heartbeat_ts_ms = self._now_ms()
                continue
            except Exception as exc:  # noqa: BLE001
                self._errors[err_key] = f"{type(exc).__name__}: {exc}"
                self._reconnect_count += 1
                needs_reconcile = True
                if _is_listen_key_expired_error(exc):
                    await self.handle_listen_key_expired()
                    needs_reconcile = False
                delay = _compute_backoff(
                    attempt, self._reconnect_base_sec, self._reconnect_max_sec
                )
                attempt += 1
                logger.warning(
                    "PrivateAccountWsBridge [%s] balance 异常，%.2fs 后重连 (attempt=%d): %s",
                    self.account_id,
                    delay,
                    attempt,
                    exc,
                )
                await asyncio.sleep(delay)
                continue
            attempt = 0
            now_ms = self._now_ms()
            if balances is not None:
                self._store_balances(balances, now_ms)
                self._balance_events += 1
            self._last_event_ts_ms = now_ms
            self._last_heartbeat_ts_ms = now_ms
            self._errors.pop(err_key, None)
            if needs_reconcile:
                needs_reconcile = False
                await self._run_reconnect_reconcile(reason="balance_reconnect")
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    async def _my_trades_loop(self, symbol: str) -> None:
        err_key = f"my_trades:{symbol}"
        attempt = 0
        needs_reconcile = False
        watch_fn = getattr(self._backend, "watch_my_trades", None)
        if not callable(watch_fn):
            return
        while self._running and symbol in self._symbols:
            started = time.monotonic()
            try:
                trades = await asyncio.wait_for(
                    watch_fn(symbol),
                    timeout=self._receive_timeout_sec,
                )
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, TimeoutError):
                self._last_heartbeat_ts_ms = self._now_ms()
                continue
            except (GridNotSupported, NotImplementedError) as unsup_exc:
                self._errors.pop(err_key, None)
                logger.info(
                    "PrivateAccountWsBridge [%s] my_trades(%s) 后端不支持，已优雅降级: %s",
                    self.account_id,
                    symbol,
                    unsup_exc,
                )
                return
            except Exception as exc:  # noqa: BLE001
                self._errors[err_key] = f"{type(exc).__name__}: {exc}"
                self._reconnect_count += 1
                needs_reconcile = True
                if _is_listen_key_expired_error(exc):
                    await self.handle_listen_key_expired()
                    needs_reconcile = False
                delay = _compute_backoff(
                    attempt, self._reconnect_base_sec, self._reconnect_max_sec
                )
                attempt += 1
                logger.warning(
                    "PrivateAccountWsBridge [%s] my_trades(%s) 异常，%.2fs 后重连 (attempt=%d): %s",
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
            for tr in trades or ():
                self._put_trade(tr)
            self._trade_events += len(trades or ())
            self._my_trades_ts_ms = now_ms
            self._last_event_ts_ms = now_ms
            self._last_heartbeat_ts_ms = now_ms
            self._errors.pop(err_key, None)
            if needs_reconcile:
                needs_reconcile = False
                await self._run_reconnect_reconcile(reason="my_trades_reconnect")
            await asyncio.sleep(0)
            if time.monotonic() - started < _MIN_YIELD_SEC:
                await asyncio.sleep(_MIN_YIELD_SEC)

    async def _listen_key_loop(self) -> None:
        """P1-06: Binance listenKey 每 30 分钟定时续期，过期则触发重建连接。"""
        while self._running:
            await asyncio.sleep(self._listen_key_renew_interval_sec)
            if not self._running:
                break
            try:
                renewed = await self._renew_listen_key_once()
                if renewed:
                    self._listen_key_renew_count += 1
                    self._last_heartbeat_ts_ms = self._now_ms()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "PrivateAccountWsBridge [%s] listenKey 续期异常: %s",
                    self.account_id,
                    exc,
                )
                if _is_listen_key_expired_error(exc):
                    await self.handle_listen_key_expired()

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
        if not self._running or not self._symbols or self._syncing:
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
            "syncing": self._syncing,
            "healthy": self.healthy(now_ms),
            "symbols": list(self._symbols),
            "order_events": self._order_events,
            "position_events": self._position_events,
            "balance_events": self._balance_events,
            "trade_events": self._trade_events,
            "cached_orders": len(self._orders),
            "cached_positions": len(self._positions),
            "cached_balances": len(self._balances),
            "cached_trades": len(self._my_trades),
            "reconcile_count": self._reconcile_count,
            "last_reconcile_ts_ms": self._last_reconcile_ts_ms,
            "listen_key_renew_count": self._listen_key_renew_count,
            "listen_key_expired_count": self._listen_key_expired_count,
            "last_order_ts_ms": self._last_order_ts_ms,
            "last_event_ts_ms": self._last_event_ts_ms,
            "last_heartbeat_ts_ms": self._last_heartbeat_ts_ms,
            "reconnect_count": self._reconnect_count,
            "errors": dict(self._errors),
        }


# --------------------------------------------------------------------------- #
# P2-07C: L2 Top-N 盘口缓存（OKX CRC32 + Binance lastUpdateId 校验 + 纯 Decimal 滑点估算）
# --------------------------------------------------------------------------- #

_ZERO = Decimal("0")
_TEN_THOUSAND = Decimal("10000")
_TWO = Decimal("2")


def _to_dec(val: Any) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


def _raw_str(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, Decimal):
        return format(val, "f")
    return str(val)


class _L2BookState:
    __slots__ = (
        "bids",
        "asks",
        "bid_raw",
        "ask_raw",
        "last_update_id",
        "initialized",
        "needs_resync",
        "last_ts_ms",
        "last_checksum",
        "exchange",
    )

    def __init__(self, exchange: str = "binance") -> None:
        # Decimal price -> Decimal qty
        self.bids: Dict[Decimal, Decimal] = {}
        self.asks: Dict[Decimal, Decimal] = {}
        # Decimal price -> (raw_px_str, raw_qty_str) for exact OKX CRC32 verification
        self.bid_raw: Dict[Decimal, Tuple[str, str]] = {}
        self.ask_raw: Dict[Decimal, Tuple[str, str]] = {}
        self.last_update_id: Optional[int] = None
        self.initialized: bool = False
        self.needs_resync: bool = False
        self.last_ts_ms: int = 0
        self.last_checksum: Optional[int] = None
        self.exchange: str = exchange


class L2OrderBookCache:
    """带完整性校验的 L2 Top-N 盘口缓存（P2-07C，全 ``Decimal`` 精度）。

    支持：
    - Binance ``lastUpdateId`` 连续性校验（``U <= lastUpdateId + 1 <= u`` 或 ``pu == lastUpdateId``），
      发现断序立即标记 ``needs_resync=True`` 并拒绝污染本地盘口；
    - OKX 官方前 25 档交错 CRC32 校验（有符号 32 位整型），校验不通过自动回滚并标记 ``needs_resync=True``；
    - 纯 ``Decimal`` 滑点估算 ``estimate_slippage(side, qty)``。
    """

    def __init__(
        self,
        symbol: Optional[str] = None,
        *,
        depth: int = 25,
        exchange: str = "binance",
    ) -> None:
        self._default_symbol: str = str(symbol or "DEFAULT").strip() or "DEFAULT"
        self._depth: int = max(1, int(depth))
        self._default_exchange: str = str(exchange or "binance").strip().lower()
        self._books: Dict[str, _L2BookState] = {}

    def _resolve_sym(self, symbol: Optional[str]) -> str:
        if symbol is not None and str(symbol).strip():
            return str(symbol).strip()
        return self._default_symbol

    def _get_book(self, symbol: Optional[str], exchange: Optional[str] = None) -> _L2BookState:
        sym = self._resolve_sym(symbol)
        book = self._books.get(sym)
        if book is None:
            book = _L2BookState(exchange=str(exchange or self._default_exchange).strip().lower())
            self._books[sym] = book
        elif exchange:
            book.exchange = str(exchange).strip().lower()
        return book

    @staticmethod
    def _trim_book(book: _L2BookState, depth: int) -> None:
        if len(book.bids) > depth:
            keep_bids = sorted(book.bids.keys(), reverse=True)[:depth]
            keep_set = set(keep_bids)
            for k in list(book.bids.keys()):
                if k not in keep_set:
                    book.bids.pop(k, None)
                    book.bid_raw.pop(k, None)
        if len(book.asks) > depth:
            keep_asks = sorted(book.asks.keys())[:depth]
            keep_set = set(keep_asks)
            for k in list(book.asks.keys()):
                if k not in keep_set:
                    book.asks.pop(k, None)
                    book.ask_raw.pop(k, None)

    @staticmethod
    def compute_okx_crc32(
        bids: Sequence[Tuple[Any, Any]],
        asks: Sequence[Tuple[Any, Any]],
        *,
        depth: int = 25,
    ) -> int:
        """按 OKX 官方规范计算 Top-25 买/卖盘交错字符串的有符号 32 位 CRC32 校验和。"""
        limit = max(1, int(depth))
        b_list = list(bids[:limit])
        a_list = list(asks[:limit])
        parts: List[str] = []
        max_len = max(len(b_list), len(a_list))
        for i in range(max_len):
            if i < len(b_list):
                parts.append(f"{_raw_str(b_list[i][0])}:{_raw_str(b_list[i][1])}")
            if i < len(a_list):
                parts.append(f"{_raw_str(a_list[i][0])}:{_raw_str(a_list[i][1])}")
        raw_bytes = ":".join(parts).encode("utf-8")
        crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
        return crc - 0x100000000 if crc >= 0x80000000 else crc

    def _compute_book_okx_crc32(self, book: _L2BookState, *, depth: int = 25) -> int:
        sorted_bids = [
            book.bid_raw[p] for p in sorted(book.bids.keys(), reverse=True)[:depth]
        ]
        sorted_asks = [
            book.ask_raw[p] for p in sorted(book.asks.keys())[:depth]
        ]
        return self.compute_okx_crc32(sorted_bids, sorted_asks, depth=depth)

    def apply_snapshot(
        self,
        bids: Sequence[Tuple[Any, Any]],
        asks: Sequence[Tuple[Any, Any]],
        *,
        symbol: Optional[str] = None,
        last_update_id: Optional[int] = None,
        checksum: Optional[int] = None,
        exchange: Optional[str] = None,
        ts_ms: Optional[int] = None,
    ) -> bool:
        """应用全量盘口快照；若提供 OKX ``checksum`` 则先做 CRC32 校验再提交。"""
        sym = self._resolve_sym(symbol)
        ex_name = str(exchange or self._default_exchange).strip().lower()
        candidate = _L2BookState(exchange=ex_name)
        for lvl in bids or ():
            px = _to_dec(lvl[0])
            qty = _to_dec(lvl[1])
            if px > _ZERO and qty > _ZERO:
                candidate.bids[px] = qty
                candidate.bid_raw[px] = (_raw_str(lvl[0]), _raw_str(lvl[1]))
        for lvl in asks or ():
            px = _to_dec(lvl[0])
            qty = _to_dec(lvl[1])
            if px > _ZERO and qty > _ZERO:
                candidate.asks[px] = qty
                candidate.ask_raw[px] = (_raw_str(lvl[0]), _raw_str(lvl[1]))

        if checksum is not None:
            expected_crc = int(checksum)
            actual_crc = self._compute_book_okx_crc32(candidate, depth=25)
            if actual_crc != expected_crc:
                book = self._get_book(sym, exchange=ex_name)
                book.needs_resync = True
                logger.warning(
                    "L2OrderBookCache(%s) OKX 快照 CRC32 校验失败: expected=%s actual=%s，已标记 needs_resync",
                    sym,
                    expected_crc,
                    actual_crc,
                )
                return False
            candidate.last_checksum = expected_crc

        self._trim_book(candidate, self._depth)
        candidate.last_update_id = int(last_update_id) if last_update_id is not None else None
        candidate.initialized = True
        candidate.needs_resync = False
        candidate.last_ts_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        self._books[sym] = candidate
        return True

    def apply_binance_diff(
        self,
        bids: Sequence[Tuple[Any, Any]],
        asks: Sequence[Tuple[Any, Any]],
        *,
        first_update_id: int,
        final_update_id: int,
        prev_final_update_id: Optional[int] = None,
        symbol: Optional[str] = None,
        ts_ms: Optional[int] = None,
    ) -> bool:
        """应用 Binance 增量深度更新并校验 ``lastUpdateId`` 连续性。

        规则：
        - 未初始化快照时返回 ``False`` 并标记 ``needs_resync``；
        - 陈旧事件（``final_update_id <= last_update_id``）安全忽略返回 ``True``；
        - 若提供 ``prev_final_update_id``（合约 ``pu`` 字段），要求 ``pu == last_update_id``
          或首包满足 ``U <= last_update_id + 1 <= u``；否则要求 ``U <= last_update_id + 1 <= u``；
        - 出现序列号断层时拒绝更新并标记 ``needs_resync = True``，返回 ``False``。
        """
        sym = self._resolve_sym(symbol)
        book = self._get_book(sym, exchange="binance")
        if not book.initialized or book.last_update_id is None:
            book.needs_resync = True
            logger.warning("L2OrderBookCache(%s) 尚未初始化快照，无法应用 Binance diff", sym)
            return False

        u_first = int(first_update_id)
        u_final = int(final_update_id)
        cur_id = int(book.last_update_id)

        if u_final <= cur_id:
            # 陈旧事件安全丢弃
            return True

        contiguous = False
        if prev_final_update_id is not None:
            pu = int(prev_final_update_id)
            contiguous = (pu == cur_id) or (u_first <= cur_id + 1 <= u_final)
        else:
            contiguous = u_first <= cur_id + 1 <= u_final

        if not contiguous:
            book.needs_resync = True
            logger.warning(
                "L2OrderBookCache(%s) Binance lastUpdateId 断层: cur=%d, U=%d, u=%d, pu=%s，已标记 needs_resync",
                sym,
                cur_id,
                u_first,
                u_final,
                prev_final_update_id,
            )
            return False

        for lvl in bids or ():
            px = _to_dec(lvl[0])
            qty = _to_dec(lvl[1])
            if qty <= _ZERO:
                book.bids.pop(px, None)
                book.bid_raw.pop(px, None)
            elif px > _ZERO:
                book.bids[px] = qty
                book.bid_raw[px] = (_raw_str(lvl[0]), _raw_str(lvl[1]))
        for lvl in asks or ():
            px = _to_dec(lvl[0])
            qty = _to_dec(lvl[1])
            if qty <= _ZERO:
                book.asks.pop(px, None)
                book.ask_raw.pop(px, None)
            elif px > _ZERO:
                book.asks[px] = qty
                book.ask_raw[px] = (_raw_str(lvl[0]), _raw_str(lvl[1]))

        self._trim_book(book, self._depth)
        book.last_update_id = u_final
        book.needs_resync = False
        book.last_ts_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        return True

    def apply_okx_update(
        self,
        bids: Sequence[Tuple[Any, Any]],
        asks: Sequence[Tuple[Any, Any]],
        *,
        checksum: int,
        is_snapshot: bool = False,
        symbol: Optional[str] = None,
        ts_ms: Optional[int] = None,
    ) -> bool:
        """应用 OKX 快照或增量盘口更新并强制校验 Top-25 CRC32；校验失败时原子回滚并标记 ``needs_resync``。"""
        sym = self._resolve_sym(symbol)
        if is_snapshot:
            return self.apply_snapshot(
                bids,
                asks,
                symbol=sym,
                checksum=checksum,
                exchange="okx",
                ts_ms=ts_ms,
            )

        book = self._get_book(sym, exchange="okx")
        if not book.initialized:
            book.needs_resync = True
            logger.warning("L2OrderBookCache(%s) 尚未初始化快照，无法应用 OKX 增量更新", sym)
            return False

        # 在副本上应用更新，校验 CRC32 通过后才提交，失败则零污染回滚
        next_book = _L2BookState(exchange="okx")
        next_book.bids = dict(book.bids)
        next_book.asks = dict(book.asks)
        next_book.bid_raw = dict(book.bid_raw)
        next_book.ask_raw = dict(book.ask_raw)
        next_book.last_update_id = book.last_update_id

        for lvl in bids or ():
            px = _to_dec(lvl[0])
            qty = _to_dec(lvl[1])
            if qty <= _ZERO:
                next_book.bids.pop(px, None)
                next_book.bid_raw.pop(px, None)
            elif px > _ZERO:
                next_book.bids[px] = qty
                next_book.bid_raw[px] = (_raw_str(lvl[0]), _raw_str(lvl[1]))
        for lvl in asks or ():
            px = _to_dec(lvl[0])
            qty = _to_dec(lvl[1])
            if qty <= _ZERO:
                next_book.asks.pop(px, None)
                next_book.ask_raw.pop(px, None)
            elif px > _ZERO:
                next_book.asks[px] = qty
                next_book.ask_raw[px] = (_raw_str(lvl[0]), _raw_str(lvl[1]))

        expected_crc = int(checksum)
        actual_crc = self._compute_book_okx_crc32(next_book, depth=25)
        if actual_crc != expected_crc:
            book.needs_resync = True
            logger.warning(
                "L2OrderBookCache(%s) OKX 增量 CRC32 校验失败: expected=%s actual=%s，已回滚并标记 needs_resync",
                sym,
                expected_crc,
                actual_crc,
            )
            return False

        self._trim_book(next_book, self._depth)
        next_book.initialized = True
        next_book.needs_resync = False
        next_book.last_checksum = expected_crc
        next_book.last_ts_ms = int(ts_ms) if ts_ms is not None else int(time.time() * 1000)
        self._books[sym] = next_book
        return True

    def get_top_n(
        self,
        n: Optional[int] = None,
        *,
        symbol: Optional[str] = None,
    ) -> Tuple[Tuple[Tuple[Decimal, Decimal], ...], Tuple[Tuple[Decimal, Decimal], ...]]:
        """返回 ``(bids_desc, asks_asc)`` Top-N 档位元组（全 ``Decimal``）。"""
        sym = self._resolve_sym(symbol)
        book = self._books.get(sym)
        if book is None:
            return ((), ())
        limit = self._depth if n is None else max(1, int(n))
        bids = tuple((p, book.bids[p]) for p in sorted(book.bids.keys(), reverse=True)[:limit])
        asks = tuple((p, book.asks[p]) for p in sorted(book.asks.keys())[:limit])
        return (bids, asks)

    def needs_resync(self, symbol: Optional[str] = None) -> bool:
        sym = self._resolve_sym(symbol)
        book = self._books.get(sym)
        return True if book is None else bool(book.needs_resync)

    def last_update_id(self, symbol: Optional[str] = None) -> Optional[int]:
        sym = self._resolve_sym(symbol)
        book = self._books.get(sym)
        return None if book is None else book.last_update_id

    def estimate_slippage(
        self,
        side: str,
        qty: Any,
        *,
        symbol: Optional[str] = None,
    ) -> Dict[str, Any]:
        """纯 ``Decimal`` 撮合盘口深度并估算执行均价与滑点（bps）。

        参数
        ----
        side:
            ``"buy"`` / ``"long"`` 吃卖盘（asks 升序）；``"sell"`` / ``"short"`` 吃买盘（bids 降序）。
        qty:
            下单数量（基准币/合约数量，全 ``Decimal`` 精度）。
        """
        sym = self._resolve_sym(symbol)
        book = self._books.get(sym)
        req_qty = _to_dec(qty)
        if req_qty <= _ZERO:
            raise ValueError(f"qty 必须 > 0，收到 {qty!r}")
        if book is None or not book.initialized:
            raise ValueError(f"L2OrderBookCache({sym}) 尚未初始化盘口快照")

        norm_side = str(side or "").strip().lower()
        if norm_side in ("buy", "long"):
            is_buy = True
            levels = [(p, book.asks[p]) for p in sorted(book.asks.keys())]
        elif norm_side in ("sell", "short"):
            is_buy = False
            levels = [(p, book.bids[p]) for p in sorted(book.bids.keys(), reverse=True)]
        else:
            raise ValueError(f"不支持的 side={side!r}，仅支持 buy/long/sell/short")

        if not levels:
            raise ValueError(f"L2OrderBookCache({sym}) 目标方向盘口为空 (side={side})")

        best_bid = max(book.bids.keys()) if book.bids else None
        best_ask = min(book.asks.keys()) if book.asks else None
        best_price = levels[0][0]
        if best_bid is not None and best_ask is not None:
            mid_price = (best_bid + best_ask) / _TWO
        else:
            mid_price = best_price

        remaining = req_qty
        filled = _ZERO
        total_notional = _ZERO
        levels_consumed = 0

        for px, lvl_qty in levels:
            if remaining <= _ZERO:
                break
            take = lvl_qty if lvl_qty <= remaining else remaining
            total_notional += take * px
            filled += take
            remaining -= take
            levels_consumed += 1

        if filled <= _ZERO:
            raise ValueError(f"L2OrderBookCache({sym}) 盘口无可用流动性")

        vwap = total_notional / filled
        if is_buy:
            slippage_bps = ((vwap - best_price) / best_price) * _TEN_THOUSAND
            mid_slippage_bps = ((vwap - mid_price) / mid_price) * _TEN_THOUSAND
        else:
            slippage_bps = ((best_price - vwap) / best_price) * _TEN_THOUSAND
            mid_slippage_bps = ((mid_price - vwap) / mid_price) * _TEN_THOUSAND

        return {
            "symbol": sym,
            "side": "buy" if is_buy else "sell",
            "requested_qty": req_qty,
            "filled_qty": filled,
            "unfilled_qty": remaining,
            "fully_filled": remaining <= _ZERO,
            "best_price": best_price,
            "mid_price": mid_price,
            "vwap_price": vwap,
            "slippage_bps": slippage_bps,
            "mid_slippage_bps": mid_slippage_bps,
            "levels_consumed": levels_consumed,
        }
