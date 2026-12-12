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
    AccountMarginGovernanceSnapshot,
    CLIENT_ID_MAX_LEN,
    DEFAULT_BINANCE_LEVERAGE_TIERS,
    LeverageBracketTier,
    compute_account_margin_governance,
    compute_tiered_maint_margin,
    normalize_leverage_tiers,
    select_leverage_tier,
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
    "LeverageBracketTier",
    "AccountMarginGovernanceSnapshot",
    "DEFAULT_BINANCE_LEVERAGE_TIERS",
    "normalize_leverage_tiers",
    "select_leverage_tier",
    "compute_tiered_maint_margin",
    "compute_account_margin_governance",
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
    """双层限流器与全局 429/418/50011 断路器（P2-03 / P1-06）：

    1. **出口 IP 共享权重桶**：按 ``(exchange, egress_ip, market_type)`` 共享，支持按市场类型配置权重上限
       （如 Binance USDT-M 合约默认 ``2400/min``，现货 ``1200/min``）；
    2. **账号独立下单桶**：按 ``account_id`` 隔离，跟踪 ``x-mbx-order-count-10s`` / ``1m`` 动态降速；
    3. **全局共享断路器**：收到 429/418/OKX 50011 时设置 ``pause_until``，普通请求暂停等待，
       ``priority_reduce_only=True`` 优先放行减仓与撤单。
    """

    DEFAULT_MARKET_WEIGHT_LIMITS: Dict[Tuple[str, str], int] = {
        ("binance", "future"): 2400,
        ("binance", "swap"): 2400,
        ("binance", "linear"): 2400,
        ("binance", "usdtm"): 2400,
        ("binance", "delivery"): 2400,
        ("binance", "coinm"): 2400,
        ("binance", "spot"): 1200,
        ("binance", "margin"): 1200,
        ("okx", "swap"): 1200,
        ("okx", "future"): 1200,
        ("okx", "spot"): 1200,
    }

    def __init__(
        self,
        *,
        ip_capacity: Optional[float] = None,
        ip_refill_per_sec: Optional[float] = None,
        account_order_capacity: float = 20.0,
        account_order_refill_per_sec: float = 5.0,
        market_weight_limits: Optional[Dict[Tuple[str, str], int]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._custom_ip_capacity = ip_capacity is not None
        self._ip_capacity = float(ip_capacity) if ip_capacity is not None else 1200.0
        self._ip_refill = float(ip_refill_per_sec) if ip_refill_per_sec is not None else 20.0
        self._acc_capacity = float(account_order_capacity)
        self._acc_refill = float(account_order_refill_per_sec)
        self._market_weight_limits: Dict[Tuple[str, str], int] = dict(
            self.DEFAULT_MARKET_WEIGHT_LIMITS
        )
        if market_weight_limits:
            for (ex_k, mt_k), lim in market_weight_limits.items():
                self._market_weight_limits[(str(ex_k).strip().lower(), str(mt_k).strip().lower())] = int(lim)
        self._clock = clock
        self._ip_buckets: Dict[Tuple[str, str], TokenBucketLimiter] = {}
        self._account_buckets: Dict[str, TokenBucketLimiter] = {}
        self._pause_until: Dict[Tuple[str, str], float] = {}
        self._order_counts: Dict[str, Dict[str, int]] = {}

    @staticmethod
    def _norm_ip_key(exchange: str, egress_ip: str = "default") -> Tuple[str, str]:
        return (str(exchange).strip().lower(), str(egress_ip or "default").strip() or "default")

    def get_weight_limit(self, exchange: str, market_type: Optional[str] = None) -> int:
        ex_norm = str(exchange).strip().lower()
        mt_norm = str(market_type or "").strip().lower()
        if mt_norm and (ex_norm, mt_norm) in self._market_weight_limits:
            return self._market_weight_limits[(ex_norm, mt_norm)]
        return int(self._ip_capacity)

    def get_ip_bucket(
        self,
        exchange: str,
        egress_ip: str = "default",
        *,
        market_type: Optional[str] = None,
    ) -> TokenBucketLimiter:
        ex_norm, ip_norm = self._norm_ip_key(exchange, egress_ip)
        mt_norm = str(market_type or "").strip().lower()
        key = (ex_norm, ip_norm)
        bucket = self._ip_buckets.get(key)
        if bucket is None:
            if not self._custom_ip_capacity and mt_norm and (ex_norm, mt_norm) in self._market_weight_limits:
                lim = float(self._market_weight_limits[(ex_norm, mt_norm)])
                cap = lim
                refill = max(1.0, lim / 60.0)
            else:
                cap = self._ip_capacity
                refill = self._ip_refill
            bucket = TokenBucketLimiter(cap, refill, clock=self._clock)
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

    def trigger_circuit_breaker(
        self,
        exchange: str,
        *,
        cooldown_sec: float = 30.0,
        egress_ip: str = "default",
        reason: str = "",
    ) -> float:
        """P1-06: 收到 429/418/OKX 50011 时拉起同出口 IP 共享断路器。"""
        key = self._norm_ip_key(exchange, egress_ip)
        now = float(self._clock())
        target = now + max(0.1, float(cooldown_sec))
        prev = self._pause_until.get(key, 0.0)
        new_until = max(prev, target)
        self._pause_until[key] = new_until
        return new_until

    def get_pause_remaining(self, exchange: str, *, egress_ip: str = "default") -> float:
        key = self._norm_ip_key(exchange, egress_ip)
        until = self._pause_until.get(key, 0.0)
        now = float(self._clock())
        return max(0.0, until - now)

    def is_paused(self, exchange: str, *, egress_ip: str = "default") -> bool:
        return self.get_pause_remaining(exchange, egress_ip=egress_ip) > 0.0

    async def _wait_circuit_breaker(
        self,
        exchange: str,
        *,
        egress_ip: str = "default",
        priority_reduce_only: bool = False,
        sleep: bool = True,
    ) -> float:
        if priority_reduce_only:
            return 0.0
        remaining = self.get_pause_remaining(exchange, egress_ip=egress_ip)
        if remaining <= 0.0:
            return 0.0
        if sleep:
            await asyncio.sleep(remaining)
        return remaining

    async def acquire_weight(
        self,
        exchange: str,
        *,
        egress_ip: str = "default",
        weight: float = 1.0,
        market_type: Optional[str] = None,
        priority_reduce_only: bool = False,
        sleep: bool = True,
    ) -> float:
        pause_wait = await self._wait_circuit_breaker(
            exchange,
            egress_ip=egress_ip,
            priority_reduce_only=priority_reduce_only,
            sleep=sleep,
        )
        bucket = self.get_ip_bucket(exchange, egress_ip, market_type=market_type)
        bucket_wait = await bucket.acquire(weight, sleep=sleep)
        return pause_wait + bucket_wait

    async def acquire_order(
        self,
        account_id: str,
        exchange: str,
        *,
        egress_ip: str = "default",
        weight: float = 1.0,
        market_type: Optional[str] = None,
        priority_reduce_only: bool = False,
        sleep: bool = True,
    ) -> float:
        pause_wait = await self._wait_circuit_breaker(
            exchange,
            egress_ip=egress_ip,
            priority_reduce_only=priority_reduce_only,
            sleep=sleep,
        )
        ip_wait = await self.get_ip_bucket(
            exchange, egress_ip, market_type=market_type
        ).acquire(weight, sleep=sleep)
        acc_wait = await self.get_account_bucket(account_id).acquire(1.0, sleep=sleep)
        return pause_wait + ip_wait + acc_wait

    def report_used_weight(
        self,
        exchange: str,
        used_weight: int,
        *,
        limit: Optional[int] = None,
        egress_ip: str = "default",
        market_type: Optional[str] = None,
    ) -> None:
        eff_limit = int(limit) if limit is not None else self.get_weight_limit(exchange, market_type)
        self.get_ip_bucket(
            exchange, egress_ip, market_type=market_type
        ).update_used_weight(used_weight, eff_limit)

    def report_order_counts(
        self,
        account_id: str,
        *,
        count_10s: Optional[int] = None,
        count_1m: Optional[int] = None,
        limit_10s: int = 300,
        limit_1m: int = 1200,
    ) -> None:
        """P1-06: 跟踪 Binance ``x-mbx-order-count-10s`` / ``1m`` 并动态调节账号下单桶速率。"""
        acc_key = str(account_id or "default").strip() or "default"
        rec = self._order_counts.setdefault(acc_key, {})
        ratios: list[float] = []
        if count_10s is not None and limit_10s > 0:
            rec["10s"] = int(count_10s)
            ratios.append(float(count_10s) / float(limit_10s))
        if count_1m is not None and limit_1m > 0:
            rec["1m"] = int(count_1m)
            ratios.append(float(count_1m) / float(limit_1m))
        if ratios:
            max_ratio = max(ratios)
            scaled_used = int(round(max_ratio * 1000.0))
            self.get_account_bucket(acc_key).update_used_weight(scaled_used, 1000)

    def get_order_counts(self, account_id: str) -> Dict[str, int]:
        acc_key = str(account_id or "default").strip() or "default"
        return dict(self._order_counts.get(acc_key, {}))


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
