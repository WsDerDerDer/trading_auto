# -*- coding: utf-8 -*-
"""HTTP 传输层：令牌桶限频 + TTL 缓存 + 429/5xx 退避重试。

为什么不用 ccxt：
- ccxt 的 parse 会把各家单位抹平，也偶尔抹错（OKX 合约盘口的 sz 是"张"，ccxt 原样返回）。
  本工具的目标是给出**可直接下单的精确规格**，所以直连原生 REST，自己控制单位口径。
- ccxt 每次 load_markets 要 1.5–2s，且会预取全部标的；这里按需取。
"""
import threading
import time
from collections import deque

import requests

from . import errors

DEFAULT_TIMEOUT = 15.0
USER_AGENT = "trading-auto-exdata/1.0 (+mcp)"


class RateLimiter:
    """每 host 的滑动窗口限频。

    实测过的坑：OKX rubik 系列在密集连发时会直接 429（我探测时撞到两次），
    所以缓存和令牌桶都要有，不能靠"调用方会注意"。
    """

    def __init__(self, per_second):
        self.per_second = max(1, int(per_second))
        self._hits = deque()
        self._lock = threading.Lock()

    def acquire(self):
        while True:
            with self._lock:
                now = time.monotonic()
                while self._hits and now - self._hits[0] > 1.0:
                    self._hits.popleft()
                if len(self._hits) < self.per_second:
                    self._hits.append(now)
                    return
                wait = 1.0 - (now - self._hits[0]) + 0.01
            time.sleep(min(wait, 1.0))


class TTL:
    def __init__(self):
        self._data = {}
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            item = self._data.get(key)
            if not item:
                return None
            expires_at, value = item
            if time.monotonic() >= expires_at:
                self._data.pop(key, None)
                return None
            return value

    def set(self, key, value, ttl):
        if ttl <= 0:
            return
        with self._lock:
            if len(self._data) > 512:
                self._data.clear()
            self._data[key] = (time.monotonic() + ttl, value)


# 每个 host 的限频：按官方权重留足余量（币安 futures 2400/min，OKX 20次/2s 量级）
_LIMITERS = {
    "fapi.binance.com": RateLimiter(20),
    "dapi.binance.com": RateLimiter(20),
    "api.binance.com": RateLimiter(20),
    "www.binance.com": RateLimiter(5),
    "www.okx.com": RateLimiter(10),
}

_CACHE = TTL()
_SESSION = None
_SESSION_LOCK = threading.Lock()


def _session():
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            s = requests.Session()
            s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
            _SESSION = s
        return _SESSION


def clear_cache():
    global _CACHE
    _CACHE = TTL()


def _limiter(host):
    lim = _LIMITERS.get(host)
    if lim is None:
        lim = _LIMITERS[host] = RateLimiter(10)
    return lim


def request_json(exchange, url, params=None, json_body=None, ttl=0.0, timeout=DEFAULT_TIMEOUT,
                 method="GET"):
    """发一次请求。ttl>0 时走缓存。429/5xx 退避重试，最终失败抛 ExDataError。"""
    from urllib.parse import urlparse

    host = urlparse(url).netloc
    key = None
    if ttl > 0:
        key = (method, url, tuple(sorted((params or json_body or {}).items())))
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

    limiter = _limiter(host)
    last_status = None
    last_text = ""
    for attempt in range(4):
        limiter.acquire()
        try:
            if method == "POST":
                resp = _session().post(url, json=json_body, params=params, timeout=timeout)
            else:
                resp = _session().get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            if attempt == 3:
                raise errors.upstream(exchange, "网络请求失败: %s" % (str(exc)[:160],),
                                      hint="检查本机网络/代理；当前环境实测直连可用。")
            time.sleep(0.4 * (2 ** attempt))
            continue

        last_status = resp.status_code
        if resp.status_code == 429:
            if attempt == 3:
                raise errors.rate_limited(exchange, "上游 429 限频，重试 4 次仍失败")
            retry_after = resp.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else 0.8 * (2 ** attempt)
            time.sleep(min(delay, 5.0))
            continue
        if 500 <= resp.status_code < 600:
            last_text = resp.text[:200]
            if attempt == 3:
                raise errors.upstream(exchange, "上游 5xx: %s" % (last_text,), status=resp.status_code)
            time.sleep(0.5 * (2 ** attempt))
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

        if key is not None:
            _CACHE.set(key, payload, ttl)
        return payload

    raise errors.upstream(exchange, "上游不可用", status=last_status, body=last_text)
