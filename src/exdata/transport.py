# -*- coding: utf-8 -*-
"""HTTP 传输层：令牌桶限频 + 权重感知 + LRU TTL 缓存 + Single-flight + 418/429/50011/5xx 退避重试。

为什么不用 ccxt：
- ccxt 的 parse 会把各家单位抹平，也偶尔抹错（OKX 合约盘口的 sz 是"张"，ccxt 原样返回）。
  本工具的目标是给出**可直接下单的精确规格**，所以直连原生 REST，自己控制单位口径。
- ccxt 每次 load_markets 要 1.5–2s，且会预取全部标的；这里按需取。
"""
import copy
from datetime import timezone
from email.utils import parsedate_to_datetime
import json
import math
import random
import threading
import time
from collections import OrderedDict, deque
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

from . import errors

DEFAULT_TIMEOUT = 15.0
USER_AGENT = "trading-auto-exdata/1.0 (+mcp)"
POOL_MAXSIZE = 32
DEFAULT_CACHE_MAXSIZE = 512

# Binance 1 分钟权重上限（fapi/dapi 2400，spot 6000）
_HOST_WEIGHT_LIMIT = {
    "fapi.binance.com": 2400,
    "dapi.binance.com": 2400,
    "api.binance.com": 6000,
}


class RateLimiter:
    """每 host 的滑动窗口限频 + Binance 权重感知降速。

    实测过的坑：OKX rubik 系列在密集连发时会直接 429（我探测时撞到两次），
    所以缓存和令牌桶都要有，不能靠"调用方会注意"。
    """

    def __init__(self, per_second, weight_limit=None):
        self.per_second = max(1, int(per_second))
        self.weight_limit = int(weight_limit) if weight_limit else None
        self._hits = deque()
        self._lock = threading.Lock()
        self._used_weight_1m = 0
        self._weight_pause_until = 0.0

    def observe_weight(self, used_weight, limit=None):
        """根据 Binance `X-MBX-USED-WEIGHT-1M` 动态施加退避冷却。"""
        try:
            used = int(used_weight)
        except (TypeError, ValueError):
            return
        lim = int(limit or self.weight_limit or 2400)
        if lim <= 0:
            return
        ratio = used / float(lim)
        now = time.monotonic()
        with self._lock:
            self._used_weight_1m = used
            if ratio >= 0.95:
                # 逼近封禁线：主动冷却到下一分钟窗口或最多 5 秒
                sec_to_next_min = max(0.5, 60.0 - (time.time() % 60.0))
                cooldown = min(sec_to_next_min, 5.0)
                self._weight_pause_until = max(self._weight_pause_until, now + cooldown)
            elif ratio >= 0.80:
                # 80%~95% 区间按比例线性降速（0.2s ~ 1.5s）
                extra = 0.2 + ((ratio - 0.80) / 0.15) * 1.3
                self._weight_pause_until = max(self._weight_pause_until, now + extra)

    def acquire(self):
        while True:
            with self._lock:
                now = time.monotonic()
                if now < self._weight_pause_until:
                    wait = self._weight_pause_until - now
                else:
                    while self._hits and now - self._hits[0] > 1.0:
                        self._hits.popleft()
                    if len(self._hits) < self.per_second:
                        self._hits.append(now)
                        return
                    wait = 1.0 - (now - self._hits[0]) + 0.01
            time.sleep(min(max(wait, 0.01), 5.0))


class TTL:
    """线程安全的 OrderedDict LRU + 过期清理缓存，读写深拷贝防调用方污染。"""

    def __init__(self, maxsize=DEFAULT_CACHE_MAXSIZE):
        self._maxsize = max(1, int(maxsize))
        self._data = OrderedDict()
        self._lock = threading.Lock()

    def _purge_expired_locked(self, now):
        expired = [k for k, (exp, _) in self._data.items() if now >= exp]
        for k in expired:
            self._data.pop(k, None)

    def get(self, key):
        now = time.monotonic()
        with self._lock:
            item = self._data.get(key)
            if not item:
                return None
            expires_at, value = item
            if now >= expires_at:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return copy.deepcopy(value)

    def set(self, key, value, ttl):
        if ttl <= 0:
            return
        now = time.monotonic()
        stored = copy.deepcopy(value)
        with self._lock:
            if key in self._data:
                self._data[key] = (now + ttl, stored)
                self._data.move_to_end(key)
                return
            if len(self._data) >= self._maxsize:
                self._purge_expired_locked(now)
            while len(self._data) >= self._maxsize:
                self._data.popitem(last=False)
            self._data[key] = (now + ttl, stored)

    def clear(self):
        with self._lock:
            self._data.clear()

    def __len__(self):
        with self._lock:
            return len(self._data)


class _InFlight:
    """Single-flight 协调对象：同一缓存键并发穿透时仅领航线程发请求。"""

    def __init__(self):
        self.event = threading.Event()
        self.result = None
        self.error = None


# 每个 host 的限频：按官方权重留足余量（币安 futures 2400/min，OKX 20次/2s 量级）
_LIMITERS = {
    "fapi.binance.com": RateLimiter(20, weight_limit=_HOST_WEIGHT_LIMIT["fapi.binance.com"]),
    "dapi.binance.com": RateLimiter(20, weight_limit=_HOST_WEIGHT_LIMIT["dapi.binance.com"]),
    "api.binance.com": RateLimiter(20, weight_limit=_HOST_WEIGHT_LIMIT["api.binance.com"]),
    "www.binance.com": RateLimiter(5),
    "www.okx.com": RateLimiter(10),
}
_LIMITERS_LOCK = threading.Lock()

_CACHE = TTL(maxsize=DEFAULT_CACHE_MAXSIZE)
_INFLIGHT = {}
_INFLIGHT_LOCK = threading.Lock()

_SESSION_LOCAL = threading.local()


def _session():
    """每线程独立 requests.Session，扩大连接池上限至 POOL_MAXSIZE=32。"""
    s = getattr(_SESSION_LOCAL, "session", None)
    if s is None:
        s = requests.Session()
        adapter = HTTPAdapter(pool_connections=POOL_MAXSIZE, pool_maxsize=POOL_MAXSIZE)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        _SESSION_LOCAL.session = s
    return s


def clear_cache():
    _CACHE.clear()


def _limiter(host):
    with _LIMITERS_LOCK:
        lim = _LIMITERS.get(host)
        if lim is None:
            lim = _LIMITERS[host] = RateLimiter(10, weight_limit=_HOST_WEIGHT_LIMIT.get(host))
        return lim


def _parse_retry_after(header_val):
    """解析 Retry-After 头，同时兼容秒数（整数/浮点）与 HTTP-date 格式。"""
    if header_val is None:
        return None
    text = str(header_val).strip()
    if not text:
        return None
    try:
        secs = float(text)
        if math.isfinite(secs) and secs >= 0:
            return secs
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return None


def _backoff_with_jitter(base, attempt, cap=10.0):
    delay = min(base * (2 ** attempt), cap)
    jitter = random.uniform(0.0, delay * 0.25)
    return min(delay + jitter, cap)


def _make_cache_key(method, url, params, json_body):
    """缓存键同时纳入 method、url、params 与 json_body（支持嵌套结构）。"""
    p_key = json.dumps(params, sort_keys=True, default=str) if params is not None else ""
    b_key = json.dumps(json_body, sort_keys=True, default=str) if json_body is not None else ""
    return (str(method).upper(), url, p_key, b_key)


def _observe_binance_weight(exchange, host, resp, limiter):
    if exchange != "binance":
        return
    headers = getattr(resp, "headers", None)
    if not headers:
        return
    used = headers.get("X-MBX-USED-WEIGHT-1M") or headers.get("x-mbx-used-weight-1m")
    if used is not None:
        limiter.observe_weight(used, limit=_HOST_WEIGHT_LIMIT.get(host, 2400))


def _do_request_json(exchange, host, url, params, json_body, timeout, method):
    limiter = _limiter(host)
    last_status = None
    last_text = ""
    max_attempts = 4
    for attempt in range(max_attempts):
        limiter.acquire()
        try:
            if method == "POST":
                resp = _session().post(url, json=json_body, params=params, timeout=timeout)
            else:
                resp = _session().get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            if attempt == max_attempts - 1:
                raise errors.upstream(exchange, "网络请求失败: %s" % (str(exc)[:160],),
                                      hint="检查本机网络/代理；当前环境实测直连可用。")
            time.sleep(_backoff_with_jitter(0.4, attempt, cap=5.0))
            continue

        last_status = resp.status_code
        _observe_binance_weight(exchange, host, resp, limiter)

        # Binance HTTP 418（IP 临时封禁）与 429 限频均触发带 jitter 退避重试
        if resp.status_code in (429, 418):
            if attempt == max_attempts - 1:
                raise errors.rate_limited(
                    exchange,
                    "上游 %d 限频，重试 %d 次仍失败" % (resp.status_code, max_attempts),
                    http_status=resp.status_code,
                )
            ra = _parse_retry_after(resp.headers.get("Retry-After"))
            if ra is not None:
                delay = min(ra + random.uniform(0.0, 0.25), 10.0)
            else:
                base = 1.5 if resp.status_code == 418 else 0.8
                delay = _backoff_with_jitter(base, attempt, cap=10.0)
            time.sleep(delay)
            continue

        if 500 <= resp.status_code < 600:
            last_text = resp.text[:200]
            if attempt == max_attempts - 1:
                raise errors.upstream(exchange, "上游 5xx: %s" % (last_text,), status=resp.status_code)
            time.sleep(_backoff_with_jitter(0.5, attempt, cap=6.0))
            continue

        try:
            payload = resp.json()
        except ValueError:
            raise errors.upstream(
                exchange,
                "上游返回非 JSON（HTTP %s）" % (resp.status_code,),
                status=resp.status_code,
                body=resp.text[:200],
                hint="端点可能已变更；请确认 exchange/market_type 组合。",
            )

        if resp.status_code >= 400:
            raise errors.upstream(
                exchange,
                "上游拒绝（HTTP %s）" % (resp.status_code,),
                status=resp.status_code,
                body=(resp.text or "")[:300],
                hint="多为参数不被该端点接受；核对标的代码与周期枚举。",
            )

        # OKX HTTP 200 + code="50011"（限频）触发带 jitter 指数退避重试
        if exchange == "okx" and isinstance(payload, dict) and str(payload.get("code", "")) == "50011":
            if attempt == max_attempts - 1:
                raise errors.rate_limited(
                    exchange,
                    "OKX 上游 50011 限频，重试 %d 次仍失败" % (max_attempts,),
                    okx_code="50011",
                )
            time.sleep(_backoff_with_jitter(0.8, attempt, cap=8.0))
            continue

        return payload

    raise errors.upstream(exchange, "上游不可用", status=last_status, body=last_text)


def request_json(exchange, url, params=None, json_body=None, ttl=0.0, timeout=DEFAULT_TIMEOUT,
                 method="GET"):
    """发一次请求。ttl>0 时走 LRU 缓存 + Single-flight。418/429/50011/5xx 退避重试，最终失败抛 ExDataError。"""
    host = urlparse(url).netloc
    if ttl <= 0:
        return _do_request_json(exchange, host, url, params, json_body, timeout, method)

    key = _make_cache_key(method, url, params, json_body)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    # Single-flight：同一 key 并发 miss 时仅领航线程请求上游
    with _INFLIGHT_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        flight = _INFLIGHT.get(key)
        if flight is None:
            flight = _InFlight()
            _INFLIGHT[key] = flight
            is_leader = True
        else:
            is_leader = False

    if not is_leader:
        flight.event.wait()
        if flight.error is not None:
            raise flight.error
        return copy.deepcopy(flight.result)

    try:
        payload = _do_request_json(exchange, host, url, params, json_body, timeout, method)
        _CACHE.set(key, payload, ttl)
        flight.result = payload
        return copy.deepcopy(payload)
    except BaseException as exc:
        flight.error = exc
        raise
    finally:
        with _INFLIGHT_LOCK:
            _INFLIGHT.pop(key, None)
            flight.event.set()


def request_text(source, url, timeout=DEFAULT_TIMEOUT, headers=None, max_bytes=5 * 1024 * 1024):
    """通用文本/XML 拉取：复用 host 限频、带 jitter 重试、并强制响应体大小上限。"""
    host = urlparse(url).netloc
    limiter = _limiter(host)
    max_attempts = 3
    last_status = None
    for attempt in range(max_attempts):
        limiter.acquire()
        try:
            with _session().get(url, headers=headers, timeout=timeout, stream=True) as resp:
                last_status = resp.status_code
                if resp.status_code in (429, 418):
                    if attempt == max_attempts - 1:
                        raise errors.rate_limited(source, "上游 %d 限频" % (resp.status_code,),
                                                  http_status=resp.status_code)
                    ra = _parse_retry_after(resp.headers.get("Retry-After"))
                    delay = min(ra + random.uniform(0.0, 0.25), 8.0) if ra is not None else _backoff_with_jitter(0.8, attempt, cap=8.0)
                    time.sleep(delay)
                    continue
                if 500 <= resp.status_code < 600:
                    if attempt == max_attempts - 1:
                        raise errors.upstream(source, "上游 5xx（HTTP %d）" % (resp.status_code,),
                                              status=resp.status_code)
                    time.sleep(_backoff_with_jitter(0.5, attempt, cap=5.0))
                    continue
                if resp.status_code >= 400:
                    raise errors.upstream(source, "上游拒绝（HTTP %d）" % (resp.status_code,),
                                          status=resp.status_code)

                chunks = []
                total = 0
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise errors.upstream(
                            source,
                            "响应体超过大小上限 (%d bytes)" % (max_bytes,),
                            max_bytes=max_bytes,
                        )
                    chunks.append(chunk)
                raw = b"".join(chunks)
                for enc in ("utf-8", "windows-1252", "gb18030"):
                    try:
                        return raw.decode(enc)
                    except UnicodeDecodeError:
                        continue
                return raw.decode("utf-8", "replace")
        except errors.ExDataError:
            raise
        except requests.RequestException as exc:
            if attempt == max_attempts - 1:
                raise errors.upstream(source, "网络请求失败: %s" % (str(exc)[:160],))
            time.sleep(_backoff_with_jitter(0.4, attempt, cap=5.0))
    raise errors.upstream(source, "上游不可用", status=last_status)
