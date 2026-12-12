# -*- coding: utf-8 -*-
"""交易所适配器包：导出适配器、工厂 :func:`build_adapter`、双层限流器与多账号 :class:`AdapterPool`。"""

from __future__ import annotations

import asyncio
from dataclasses import is_dataclass, replace
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

from . import common
from .base import (
    ExchangeAdapter,
    GridAuthError,
    GridDuplicateOrderError,
    GridExchangeError,
    GridNetworkTimeoutError,
    GridNotSupported,
    GridOrderNotFoundError,
    GridOrderRejected,
    GridRateLimitError,
    GridTemporaryNetworkError,
    Secrets,
)
from .binance import BinanceAdapter
from .common import (
    CLIENT_ID_MAX_LEN,
    BoundedOrderCache,
    CcxtSecretLogScrubber,
    attach_secret_log_guard,
    calc_notional_quote,
    ceil_to_step,
    check_min_amount,
    check_min_notional,
    derive_fallback_client_id,
    floor_to_step,
    make_client_id,
    quantize_to_step,
    resolve_exchange_name,
    scrub_secrets,
    translate_error,
    validate_client_id,
)
from .okx import OkxAdapter

if TYPE_CHECKING:
    from ..accounts import AccountProfile, AccountRegistry, SecretProvider
    from ..config import ExchangeConfig

__all__ = [
    "ExchangeAdapter",
    "Secrets",
    "GridExchangeError",
    "GridAuthError",
    "GridNotSupported",
    "GridOrderRejected",
    "GridRateLimitError",
    "GridNetworkTimeoutError",
    "GridTemporaryNetworkError",
    "GridOrderNotFoundError",
    "GridDuplicateOrderError",
    "OkxAdapter",
    "BinanceAdapter",
    "ADAPTERS",
    "build_adapter",
    "TokenBucketLimiter",
    "DualLayerRateLimiter",
    "AdapterPool",
    "common",
    # common.py 纯函数与工具重导出
    "CLIENT_ID_MAX_LEN",
    "BoundedOrderCache",
    "CcxtSecretLogScrubber",
    "attach_secret_log_guard",
    "calc_notional_quote",
    "quantize_to_step",
    "floor_to_step",
    "ceil_to_step",
    "check_min_notional",
    "check_min_amount",
    "make_client_id",
    "derive_fallback_client_id",
    "scrub_secrets",
    "translate_error",
    "validate_client_id",
]

#: 交易所名 -> 适配器类。键是小写，与 ``exchange.name`` 一致。
ADAPTERS = {
    "okx": OkxAdapter,
    "binance": BinanceAdapter,
}


def build_adapter(exchange_cfg: "ExchangeConfig", secrets: Secrets,
                  sandbox: bool = False) -> ExchangeAdapter:
    """按 ``exchange_cfg.name`` 构造适配器（纯构造、不联网）。"""
    name = resolve_exchange_name(exchange_cfg, "")
    adapter_cls = ADAPTERS.get(name)
    if adapter_cls is None:
        raise ValueError(
            f"不支持的交易所 {name!r}，可选: {', '.join(sorted(ADAPTERS))}"
        )
    return adapter_cls(exchange_cfg, secrets, sandbox)


# --------------------------------------------------------------------------- #
# 双层限流器（P2-03：IP 共享权重桶 + 账号独立下单桶）
# --------------------------------------------------------------------------- #

class TokenBucketLimiter:
    """异步令牌桶限流器，支持按交易所已用权重动态降速。"""

    def __init__(
        self,
        capacity: float,
        refill_per_sec: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0 or refill_per_sec <= 0:
            raise ValueError("capacity 与 refill_per_sec 必须 > 0")
        self._capacity = float(capacity)
        self._base_refill = float(refill_per_sec)
        self._refill_per_sec = float(refill_per_sec)
        self._tokens = float(capacity)
        self._clock = clock
        self._last_ts = float(clock())
        self._lock = asyncio.Lock()

    @property
    def capacity(self) -> float:
        return self._capacity

    @property
    def refill_per_sec(self) -> float:
        return self._refill_per_sec

    @property
    def available_tokens(self) -> float:
        now = float(self._clock())
        elapsed = max(0.0, now - self._last_ts)
        return min(self._capacity, self._tokens + elapsed * self._refill_per_sec)

    def _refill_locked(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_ts)
        if elapsed > 0:
            self._tokens = min(self._capacity, self._tokens + elapsed * self._refill_per_sec)
            self._last_ts = now

    def update_used_weight(self, used: int, limit: int = 1200) -> None:
        """根据交易所回报的权重（如 ``X-MBX-USED-WEIGHT-1M``）动态调节补充速率。"""
        if limit <= 0:
            return
        ratio = max(0.0, float(used) / float(limit))
        if ratio >= 0.9:
            self._refill_per_sec = max(self._base_refill * 0.1, 0.1)
            self._tokens = min(self._tokens, self._capacity * 0.1)
        elif ratio >= 0.75:
            self._refill_per_sec = max(self._base_refill * 0.4, 0.2)
            self._tokens = min(self._tokens, self._capacity * 0.3)
        else:
            self._refill_per_sec = self._base_refill

    async def acquire(self, weight: float = 1.0, *, sleep: bool = True) -> float:
        """申请 ``weight`` 个令牌；返回实际等待秒数。"""
        need = max(0.0, float(weight))
        if need <= 0:
            return 0.0
        total_waited = 0.0
        while True:
            async with self._lock:
                now = float(self._clock())
                self._refill_locked(now)
                if self._tokens >= need:
                    self._tokens -= need
                    return total_waited
                deficit = need - self._tokens
                wait_sec = deficit / self._refill_per_sec
                if not sleep:
                    # 非阻塞模式：记账等待时长并直接扣减，便于测试确定性验证
                    self._tokens = max(0.0, self._tokens - need)
                    return wait_sec
            await asyncio.sleep(wait_sec)
            total_waited += wait_sec


class DualLayerRateLimiter:
    """双层限流器（P2-03）：

    1. **出口 IP 共享权重桶**：按 ``(exchange, egress_ip)`` 共享，防止同 IP 下多账号叠加触发交易所 429/418 封禁；
    2. **账号独立下单桶**：按 ``account_id`` 隔离，确保单个高频/异常账号不拖垮其它账号的下单配额。
    """

    def __init__(
        self,
        *,
        ip_capacity: float = 1200.0,
        ip_refill_per_sec: float = 20.0,
        account_order_capacity: float = 20.0,
        account_order_refill_per_sec: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ip_capacity = float(ip_capacity)
        self._ip_refill = float(ip_refill_per_sec)
        self._acc_capacity = float(account_order_capacity)
        self._acc_refill = float(account_order_refill_per_sec)
        self._clock = clock
        self._ip_buckets: Dict[Tuple[str, str], TokenBucketLimiter] = {}
        self._account_buckets: Dict[str, TokenBucketLimiter] = {}

    def get_ip_bucket(self, exchange: str, egress_ip: str = "default") -> TokenBucketLimiter:
        key = (str(exchange).strip().lower(), str(egress_ip or "default").strip() or "default")
        bucket = self._ip_buckets.get(key)
        if bucket is None:
            bucket = TokenBucketLimiter(
                self._ip_capacity, self._ip_refill, clock=self._clock
            )
            self._ip_buckets[key] = bucket
        return bucket

    def get_account_bucket(self, account_id: str) -> TokenBucketLimiter:
        key = str(account_id or "default").strip() or "default"
        bucket = self._account_buckets.get(key)
        if bucket is None:
            bucket = TokenBucketLimiter(
                self._acc_capacity, self._acc_refill, clock=self._clock
            )
            self._account_buckets[key] = bucket
        return bucket

    async def acquire_weight(
        self,
        exchange: str,
        *,
        egress_ip: str = "default",
        weight: float = 1.0,
        sleep: bool = True,
    ) -> float:
        bucket = self.get_ip_bucket(exchange, egress_ip)
        return await bucket.acquire(weight, sleep=sleep)

    async def acquire_order(
        self,
        account_id: str,
        exchange: str,
        *,
        egress_ip: str = "default",
        weight: float = 1.0,
        sleep: bool = True,
    ) -> float:
        ip_wait = await self.get_ip_bucket(exchange, egress_ip).acquire(weight, sleep=sleep)
        acc_wait = await self.get_account_bucket(account_id).acquire(1.0, sleep=sleep)
        return ip_wait + acc_wait

    def report_used_weight(
        self,
        exchange: str,
        used_weight: int,
        *,
        limit: int = 1200,
        egress_ip: str = "default",
    ) -> None:
        self.get_ip_bucket(exchange, egress_ip).update_used_weight(used_weight, limit)


# --------------------------------------------------------------------------- #
# 多账号适配器连接池（P2-03）
# --------------------------------------------------------------------------- #

class AdapterPool:
    """按 ``(account_id, default_type)`` 缓存的多账号适配器池。

    * 不同 ``account_id`` 完全隔离；
    * 同一 ``(account_id, default_type)`` 复用连接与 ``load_markets`` 缓存；
    * **环境强校验防串台**：``get_adapter(..., expect_sandbox=...)`` 强制断言
      ``profile.sandbox == expect_sandbox``，不匹配直接抛 ``ConfigError`` 拒启；
    * 挂载共享的 :class:`DualLayerRateLimiter`。
    """

    def __init__(
        self,
        registry: "AccountRegistry",
        secret_provider: Optional["SecretProvider"] = None,
        *,
        adapter_factory: Optional[Callable[[Any, Secrets, bool], ExchangeAdapter]] = None,
        rate_limiter: Optional[DualLayerRateLimiter] = None,
    ) -> None:
        from ..accounts import SecretProvider as _SecretProvider

        self._registry = registry
        self._secret_provider = secret_provider or _SecretProvider()
        self._adapter_factory = adapter_factory or build_adapter
        self._rate_limiter = rate_limiter or DualLayerRateLimiter()
        self._cache: Dict[Tuple[str, str], ExchangeAdapter] = {}

    @property
    def rate_limiter(self) -> DualLayerRateLimiter:
        return self._rate_limiter

    @staticmethod
    def resolve_default_type(
        profile: "AccountProfile",
        default_type: Optional[str] = None,
    ) -> str:
        if default_type and str(default_type).strip():
            return str(default_type).strip().lower()
        profile_default_type = getattr(profile, "default_type", None)
        if profile_default_type and str(profile_default_type).strip():
            return str(profile_default_type).strip().lower()
        if profile.default_symbol and common.is_contract_symbol(profile.default_symbol):
            if profile.exchange == "binance":
                return "delivery" if common.is_inverse_contract_symbol(profile.default_symbol) else "future"
            return "swap"
        if profile.margin_mode.is_margin:
            return "margin"
        return "spot"

    # 向后兼容别名
    _resolve_default_type = resolve_default_type

    def get_adapter(
        self,
        account_id: str,
        *,
        expect_sandbox: bool,
        default_type: Optional[str] = None,
    ) -> ExchangeAdapter:
        """获取或创建指定账号的适配器实例。"""
        from ..config import ConfigError

        profile = self._registry.get(account_id)
        if profile.sandbox != bool(expect_sandbox):
            raise ConfigError(
                f"账号 {profile.account_id!r} 环境不匹配（防串台拒启）："
                f"账号配置为 {profile.environment!r} (sandbox={profile.sandbox})，"
                f"但调用方要求 expect_sandbox={bool(expect_sandbox)}",
                key=f"accounts.{profile.account_id}.environment",
            )
        resolved_type = self.resolve_default_type(profile, default_type)
        cache_key = (profile.account_id, resolved_type)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        secrets = self._secret_provider.get_secrets(profile)
        effective_profile = (
            replace(profile, default_type=resolved_type)
            if is_dataclass(profile) and hasattr(profile, "default_type")
            else profile
        )
        adapter = self._adapter_factory(effective_profile, secrets, profile.sandbox)
        # 挂载双层限流器与账号元数据
        setattr(adapter, "_rate_limiter", self._rate_limiter)
        setattr(adapter, "account_id", profile.account_id)
        setattr(adapter, "egress_ip", profile.egress_ip)
        self._cache[cache_key] = adapter
        return adapter

    def cached_keys(self) -> list[Tuple[str, str]]:
        return list(self._cache.keys())

    async def close_all(self) -> None:
        adapters = list(self._cache.values())
        self._cache.clear()
        for adapter in adapters:
            try:
                await adapter.close()
            except Exception:  # noqa: BLE001
                pass
