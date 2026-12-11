# -*- coding: utf-8 -*-
"""Unified AssetProfile & AssetProfileRegistry for multi-asset trading (v4.0).

Centralizes asset-class, calendar, risk, execution-guard, cold-start, and self-audit
parameters so TradFi 252d leveraged ETFs (e.g. SOXL), TradFi 1x equities, and 24/7
crypto perpetuals can run side by side without hardcoded SOXL assumptions.

4-layer configuration precedence (lowest -> highest):
    1. BUILTIN_PRESETS[preset]
    2. routing_v32 global defaults
    3. asset_profiles[symbol]
    4. routing_v32.by_symbol[symbol] (and optional per-strategy overrides)
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from decimal import Decimal
from enum import Enum
import math
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .audit_monitor import SelfAuditConfig


class AssetClass(str, Enum):
    CRYPTO = "crypto"
    TRADFI = "tradfi"


class SessionMode(str, Enum):
    CONTINUOUS_24X7 = "24x7"
    US_EQUITY_RTH = "us_equity_rth"


class ColdStartPolicy(str, Enum):
    FAIL_CLOSED = "fail_closed"
    FALLBACK_FIXED_WEIGHTS = "fallback_fixed_weights"
    PROXY_SYMBOL = "proxy_symbol"


def symbol_to_slug(symbol: str) -> str:
    """Convert any exchange symbol (e.g. 'BTC/USDT:USDT') to a safe filename slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(symbol or "").strip().lower()).strip("_")
    return cleaned or "unknown"


def parse_symbol_currencies(symbol: str) -> Tuple[str, str, str]:
    """Extract (base, quote, settle) uppercase tokens from a CCXT or exchange symbol."""
    raw = str(symbol or "").strip().upper()
    if not raw:
        return ("", "USDT", "USDT")
    settle = "USDT"
    main = raw
    if ":" in raw:
        main, settle = raw.split(":", 1)
        settle = settle.strip() or "USDT"
    if "/" in main:
        base, quote = main.split("/", 1)
        base = base.strip()
        quote = quote.strip() or "USDT"
        if ":" not in raw:
            settle = quote
        return (base, quote, settle)
    for suffix in ("USDT", "USDC", "USD", "BUSD", "FDUSD"):
        if main.endswith(suffix) and len(main) > len(suffix):
            base = main[: -len(suffix)].rstrip("-_")
            return (base, suffix, settle if ":" in raw else suffix)
    return (main, "USDT", settle)


def _is_soxl_symbol(symbol: str) -> bool:
    base, _, _ = parse_symbol_currencies(symbol)
    return base == "SOXL"


def _to_decimal(val: Any, default: Decimal) -> Decimal:
    if val is None or val == "":
        return default
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


def _to_asset_class(val: Any, default: AssetClass = AssetClass.CRYPTO) -> AssetClass:
    if isinstance(val, AssetClass):
        return val
    s = str(val or "").strip().lower()
    if s == AssetClass.TRADFI.value:
        return AssetClass.TRADFI
    if s == AssetClass.CRYPTO.value:
        return AssetClass.CRYPTO
    return default


def _to_session_mode(val: Any, default: SessionMode = SessionMode.CONTINUOUS_24X7) -> SessionMode:
    if isinstance(val, SessionMode):
        return val
    s = str(val or "").strip().lower()
    if s in ("us_equity_rth", "rth", "us_equity"):
        return SessionMode.US_EQUITY_RTH
    if s in ("24x7", "24/7", "continuous", "continuous_24x7"):
        return SessionMode.CONTINUOUS_24X7
    return default


def _to_cold_start_policy(
    val: Any,
    default: ColdStartPolicy = ColdStartPolicy.FAIL_CLOSED,
) -> ColdStartPolicy:
    if isinstance(val, ColdStartPolicy):
        return val
    s = str(val or "").strip().lower()
    for member in ColdStartPolicy:
        if s == member.value:
            return member
    return default


@dataclass(frozen=True)
class AssetProfile:
    """Per-symbol market structure, risk, calendar, cold-start, and audit profile."""

    symbol: str
    asset_class: AssetClass = AssetClass.CRYPTO
    trading_days_per_year: int = 365
    session_mode: SessionMode = SessionMode.CONTINUOUS_24X7

    # ExecutionGuard rules
    us_open_cap_enabled: bool = False
    us_open_max_leverage: Decimal = Decimal("1.00")
    event_blackouts: Tuple[str, ...] = ()
    macro_blackout_enabled: bool = True

    # DynamicLeverage / Margin survival physics
    single_day_shock_pct: float = 0.20
    mmr: float = 0.005
    liq_fee_rate: float = 0.005
    target_annual_vol: float = 0.60
    correlation_group: Optional[str] = None
    capital_weight: float = 1.0

    # HMM / Daily history cold-start policy
    daily_seed_path: Optional[str] = None
    min_history_bars: int = 260
    cold_start_policy: ColdStartPolicy = ColdStartPolicy.FAIL_CLOSED
    fallback_weights: Mapping[str, float] = field(default_factory=dict)
    proxy_symbol: Optional[str] = None

    # Data feeds
    enable_funding_feed: bool = False
    enable_derivatives_feed: bool = False

    # Self-audit threshold overrides (partial dict merged over SelfAuditConfig)
    audit_profile: Mapping[str, Any] = field(default_factory=dict)

    # Contract & precision metadata
    base_currency: str = ""
    quote_currency: str = "USDT"
    settle_currency: str = "USDT"
    funding_interval_hours: Decimal = Decimal("8")
    precision_fallback: Optional[Mapping[str, Any]] = None
    preset: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.symbol or not str(self.symbol).strip():
            raise ValueError("AssetProfile.symbol must be non-empty")
        if int(self.trading_days_per_year) <= 0:
            raise ValueError("trading_days_per_year must be > 0")
        if not (0.0 < float(self.capital_weight) <= 1.0):
            raise ValueError(f"capital_weight must be in (0, 1], got {self.capital_weight}")
        if not (0.0 < float(self.single_day_shock_pct) < 1.0):
            raise ValueError("single_day_shock_pct must be in (0, 1)")
        if float(self.target_annual_vol) <= 0.0:
            raise ValueError("target_annual_vol must be > 0")
        # AUD-SC-P2-06: 补齐 mmr / liq_fee_rate 合法性校验
        mmr_f = float(self.mmr)
        if not (math.isfinite(mmr_f) and 0.0 <= mmr_f < 1.0):
            raise ValueError(f"mmr must be in [0, 1), got {self.mmr}")
        liq_f = float(self.liq_fee_rate)
        if not (math.isfinite(liq_f) and 0.0 <= liq_f < 1.0):
            raise ValueError(f"liq_fee_rate must be in [0, 1), got {self.liq_fee_rate}")
        if int(self.min_history_bars) < 0:
            raise ValueError("min_history_bars must be >= 0")

        base, quote, settle = parse_symbol_currencies(self.symbol)
        if not self.base_currency:
            object.__setattr__(self, "base_currency", base)
        if not self.quote_currency:
            object.__setattr__(self, "quote_currency", quote)
        if not self.settle_currency:
            object.__setattr__(self, "settle_currency", settle)

        # AUD-SC-P2-06: 补齐 us_open_max_leverage 合法性校验（非 None 时必须在 (0, 100] 且有限）
        if self.us_open_max_leverage is not None:
            if not isinstance(self.us_open_max_leverage, Decimal):
                try:
                    object.__setattr__(
                        self, "us_open_max_leverage", Decimal(str(self.us_open_max_leverage))
                    )
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(
                        f"us_open_max_leverage must be a valid number in (0, 100], got {self.us_open_max_leverage!r}"
                    ) from exc
            if (
                not self.us_open_max_leverage.is_finite()
                or self.us_open_max_leverage <= Decimal("0")
                or self.us_open_max_leverage > Decimal("100")
            ):
                raise ValueError(
                    f"us_open_max_leverage must be in (0, 100], got {self.us_open_max_leverage}"
                )
        if not isinstance(self.funding_interval_hours, Decimal):
            object.__setattr__(
                self, "funding_interval_hours", Decimal(str(self.funding_interval_hours))
            )
        if isinstance(self.event_blackouts, (list, set)):
            object.__setattr__(
                self,
                "event_blackouts",
                tuple(str(x).strip().upper() for x in self.event_blackouts if str(x).strip()),
            )
        if isinstance(self.fallback_weights, dict):
            object.__setattr__(
                self,
                "fallback_weights",
                {str(k).strip().upper(): float(v) for k, v in self.fallback_weights.items()},
            )

    @property
    def slug(self) -> str:
        return symbol_to_slug(self.symbol)

    @property
    def is_24x7(self) -> bool:
        return self.session_mode == SessionMode.CONTINUOUS_24X7

    @property
    def is_tradfi(self) -> bool:
        return self.asset_class == AssetClass.TRADFI


BUILTIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "tradfi_leveraged_etf_3x": {
        "asset_class": AssetClass.TRADFI,
        "trading_days_per_year": 252,
        "session_mode": SessionMode.US_EQUITY_RTH,
        "us_open_cap_enabled": True,
        "us_open_max_leverage": Decimal("1.00"),
        "macro_blackout_enabled": True,
        "single_day_shock_pct": 0.25,
        "mmr": 0.025,
        "liq_fee_rate": 0.005,
        "target_annual_vol": 0.90,
        "enable_funding_feed": False,
        "enable_derivatives_feed": False,
        "audit_profile": {},
    },
    "tradfi_equity_1x": {
        "asset_class": AssetClass.TRADFI,
        "trading_days_per_year": 252,
        "session_mode": SessionMode.US_EQUITY_RTH,
        "us_open_cap_enabled": True,
        "us_open_max_leverage": Decimal("1.00"),
        "macro_blackout_enabled": True,
        "single_day_shock_pct": 0.15,
        "mmr": 0.020,
        "liq_fee_rate": 0.005,
        "target_annual_vol": 0.45,
        "enable_funding_feed": False,
        "enable_derivatives_feed": False,
        "audit_profile": {
            "daily_shock_warn_pct": 10.0,
            "daily_shock_protect_pct": 15.0,
            "rv20_high_warn_pct": 90.0,
            "rv20_low_warn_pct": 12.0,
            "rv20_extreme_protect_pct": 130.0,
            "baseline_daily_std": 0.018,
        },
    },
    "crypto_major": {
        "asset_class": AssetClass.CRYPTO,
        "trading_days_per_year": 365,
        "session_mode": SessionMode.CONTINUOUS_24X7,
        "us_open_cap_enabled": False,
        "us_open_max_leverage": Decimal("1.00"),
        "event_blackouts": (),
        "macro_blackout_enabled": True,
        "single_day_shock_pct": 0.15,
        "mmr": 0.005,
        "liq_fee_rate": 0.005,
        "target_annual_vol": 0.55,
        "correlation_group": "crypto_major",
        "enable_funding_feed": True,
        "enable_derivatives_feed": True,
        "audit_profile": {
            "daily_shock_warn_pct": 10.0,
            "daily_shock_protect_pct": 15.0,
            "rv20_high_warn_pct": 110.0,
            "rv20_low_warn_pct": 20.0,
            "rv20_extreme_protect_pct": 150.0,
            "baseline_daily_std": 0.028,
        },
    },
    "crypto_alt": {
        "asset_class": AssetClass.CRYPTO,
        "trading_days_per_year": 365,
        "session_mode": SessionMode.CONTINUOUS_24X7,
        "us_open_cap_enabled": False,
        "us_open_max_leverage": Decimal("1.00"),
        "event_blackouts": (),
        "macro_blackout_enabled": True,
        "single_day_shock_pct": 0.25,
        "mmr": 0.010,
        "liq_fee_rate": 0.005,
        "target_annual_vol": 0.85,
        "correlation_group": "crypto_alt",
        "enable_funding_feed": True,
        "enable_derivatives_feed": True,
        "audit_profile": {
            "daily_shock_warn_pct": 18.0,
            "daily_shock_protect_pct": 25.0,
            "rv20_high_warn_pct": 180.0,
            "rv20_low_warn_pct": 35.0,
            "rv20_extreme_protect_pct": 240.0,
            "baseline_daily_std": 0.042,
        },
    },
}


def soxl_default_profile(
    symbol: str = "SOXL/USDT:USDT",
    *,
    daily_seed_path: Optional[str] = None,
) -> AssetProfile:
    """Backward-compatible default AssetProfile strictly for SOXL."""
    p = BUILTIN_PRESETS["tradfi_leveraged_etf_3x"]
    return AssetProfile(
        symbol=symbol,
        asset_class=p["asset_class"],
        trading_days_per_year=p["trading_days_per_year"],
        session_mode=p["session_mode"],
        us_open_cap_enabled=True,
        us_open_max_leverage=Decimal("1.00"),
        event_blackouts=("NVDA_EARNINGS",),
        macro_blackout_enabled=True,
        single_day_shock_pct=0.25,
        mmr=0.025,
        liq_fee_rate=0.005,
        target_annual_vol=0.90,
        correlation_group="us_semis",
        capital_weight=1.0,
        daily_seed_path=daily_seed_path,
        min_history_bars=260,
        cold_start_policy=ColdStartPolicy.FAIL_CLOSED,
        fallback_weights={},
        enable_funding_feed=False,
        enable_derivatives_feed=False,
        audit_profile={},
        preset="tradfi_leveraged_etf_3x",
    )


_ROUTING_GLOBAL_PROFILE_KEYS = {
    "trading_days_per_year",
    "single_day_shock_pct",
    "mmr",
    "liq_fee_rate",
    "target_annual_vol",
    "min_history_bars",
    "cold_start_policy",
    "fallback_weights",
    "proxy_symbol",
    "capital_weight",
    "enable_funding_feed",
    "enable_derivatives_feed",
}

_ALL_PROFILE_KEYS = {f.name for f in fields(AssetProfile)} - {"symbol"}


def _merge_profile_layer(merged: Dict[str, Any], layer: Optional[Mapping[str, Any]], allowed_keys: set) -> None:
    if not isinstance(layer, Mapping):
        return
    for key, val in layer.items():
        if key not in allowed_keys or val is None:
            continue
        if key == "audit_profile" and isinstance(val, Mapping):
            existing = dict(merged.get("audit_profile") or {})
            existing.update(dict(val))
            merged["audit_profile"] = existing
        elif key == "fallback_weights" and isinstance(val, Mapping):
            merged["fallback_weights"] = {str(k).strip().upper(): float(v) for k, v in val.items()}
        elif key == "precision_fallback" and isinstance(val, Mapping):
            merged["precision_fallback"] = dict(val)
        else:
            merged[key] = val


def build_asset_profile(
    symbol: str,
    *,
    raw_profile: Optional[Mapping[str, Any]] = None,
    routing_global: Optional[Mapping[str, Any]] = None,
    routing_by_symbol: Optional[Mapping[str, Any]] = None,
    strategy_override: Optional[Mapping[str, Any]] = None,
) -> AssetProfile:
    """Resolve an AssetProfile using the 4-layer precedence hierarchy.

    Layer 1: BUILTIN_PRESETS[preset] (SOXL defaults to tradfi_leveraged_etf_3x; others to crypto_major)
    Layer 2: routing_v32 global settings (never propagates SOXL daily_seed_path to non-SOXL)
    Layer 3: asset_profiles[symbol]
    Layer 4: routing_v32.by_symbol[symbol] + strategy_override
    """
    is_soxl = _is_soxl_symbol(symbol)
    preset_name: Optional[str] = None
    for layer in (strategy_override, routing_by_symbol, raw_profile):
        if isinstance(layer, Mapping) and layer.get("preset"):
            preset_name = str(layer["preset"]).strip()
            break
    if not preset_name:
        preset_name = "tradfi_leveraged_etf_3x" if is_soxl else "crypto_major"

    if preset_name not in BUILTIN_PRESETS:
        raise ValueError(
            f"Unknown AssetProfile preset '{preset_name}'. Valid presets: {sorted(BUILTIN_PRESETS)}"
        )

    merged: Dict[str, Any] = dict(BUILTIN_PRESETS[preset_name])
    merged["audit_profile"] = dict(merged.get("audit_profile") or {})
    merged["preset"] = preset_name
    if is_soxl and preset_name == "tradfi_leveraged_etf_3x":
        merged.setdefault("event_blackouts", ("NVDA_EARNINGS",))
        merged.setdefault("correlation_group", "us_semis")
    else:
        # Strict non-SOXL isolation: never inherit SOXL seed or NVDA earnings
        merged["daily_seed_path"] = None
        merged.setdefault("event_blackouts", ())

    # Layer 2: routing_v32 global defaults (subset of profile fields)
    _merge_profile_layer(merged, routing_global, _ROUTING_GLOBAL_PROFILE_KEYS)
    if is_soxl and isinstance(routing_global, Mapping) and routing_global.get("daily_seed_path"):
        merged["daily_seed_path"] = str(routing_global["daily_seed_path"])

    # Layer 3: asset_profiles[symbol]
    _merge_profile_layer(merged, raw_profile, _ALL_PROFILE_KEYS)

    # Layer 4: routing_v32.by_symbol[symbol] then strategy-level override
    _merge_profile_layer(merged, routing_by_symbol, _ALL_PROFILE_KEYS)
    _merge_profile_layer(merged, strategy_override, _ALL_PROFILE_KEYS)

    # Normalize enums and types
    asset_class = _to_asset_class(merged.get("asset_class"), AssetClass.TRADFI if is_soxl else AssetClass.CRYPTO)
    session_mode = _to_session_mode(
        merged.get("session_mode"),
        SessionMode.US_EQUITY_RTH if asset_class == AssetClass.TRADFI else SessionMode.CONTINUOUS_24X7,
    )
    cold_start_policy = _to_cold_start_policy(
        merged.get("cold_start_policy"),
        ColdStartPolicy.FAIL_CLOSED,
    )
    ev_raw = merged.get("event_blackouts", ())
    if isinstance(ev_raw, str):
        ev_tuple = tuple(x.strip().upper() for x in ev_raw.split(",") if x.strip())
    elif isinstance(ev_raw, Sequence):
        ev_tuple = tuple(str(x).strip().upper() for x in ev_raw if str(x).strip())
    else:
        ev_tuple = ()

    return AssetProfile(
        symbol=symbol,
        asset_class=asset_class,
        trading_days_per_year=int(merged.get("trading_days_per_year", 252 if is_soxl else 365)),
        session_mode=session_mode,
        us_open_cap_enabled=bool(merged.get("us_open_cap_enabled", False)),
        us_open_max_leverage=_to_decimal(merged.get("us_open_max_leverage"), Decimal("1.00")),
        event_blackouts=ev_tuple,
        macro_blackout_enabled=bool(merged.get("macro_blackout_enabled", True)),
        single_day_shock_pct=float(merged.get("single_day_shock_pct", 0.25 if is_soxl else 0.15)),
        mmr=float(merged.get("mmr", 0.025 if is_soxl else 0.005)),
        liq_fee_rate=float(merged.get("liq_fee_rate", 0.005)),
        target_annual_vol=float(merged.get("target_annual_vol", 0.90 if is_soxl else 0.55)),
        correlation_group=(
            str(merged["correlation_group"]).strip()
            if merged.get("correlation_group") not in (None, "")
            else None
        ),
        capital_weight=float(merged.get("capital_weight", 1.0)),
        daily_seed_path=(
            str(merged["daily_seed_path"]).strip()
            if merged.get("daily_seed_path") not in (None, "")
            else None
        ),
        min_history_bars=int(merged.get("min_history_bars", 260)),
        cold_start_policy=cold_start_policy,
        fallback_weights=dict(merged.get("fallback_weights") or {}),
        proxy_symbol=(
            str(merged["proxy_symbol"]).strip()
            if merged.get("proxy_symbol") not in (None, "")
            else None
        ),
        enable_funding_feed=bool(merged.get("enable_funding_feed", not is_soxl)),
        enable_derivatives_feed=bool(merged.get("enable_derivatives_feed", not is_soxl)),
        audit_profile=dict(merged.get("audit_profile") or {}),
        base_currency=str(merged.get("base_currency") or ""),
        quote_currency=str(merged.get("quote_currency") or "USDT"),
        settle_currency=str(merged.get("settle_currency") or "USDT"),
        funding_interval_hours=_to_decimal(merged.get("funding_interval_hours"), Decimal("8")),
        precision_fallback=(
            dict(merged["precision_fallback"])
            if isinstance(merged.get("precision_fallback"), Mapping)
            else None
        ),
        preset=preset_name,
    )


class AssetProfileRegistry:
    """Registry holding per-symbol AssetProfiles with 4-layer config resolution."""

    def __init__(
        self,
        profiles: Optional[Mapping[str, AssetProfile]] = None,
        *,
        raw_profiles: Optional[Mapping[str, Mapping[str, Any]]] = None,
        routing_global: Optional[Mapping[str, Any]] = None,
        routing_by_symbol: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        self._profiles: Dict[str, AssetProfile] = {}
        self._raw_profiles: Dict[str, Dict[str, Any]] = {
            str(k): dict(v) for k, v in (raw_profiles or {}).items() if isinstance(v, Mapping)
        }
        self._routing_global: Dict[str, Any] = dict(routing_global or {})
        self._routing_by_symbol: Dict[str, Dict[str, Any]] = {
            str(k): dict(v) for k, v in (routing_by_symbol or {}).items() if isinstance(v, Mapping)
        }
        if profiles:
            for sym, prof in profiles.items():
                self._profiles[str(sym)] = prof

    @classmethod
    def from_config(
        cls,
        raw_profiles: Optional[Mapping[str, Mapping[str, Any]]] = None,
        *,
        routing_global: Optional[Mapping[str, Any]] = None,
        routing_by_symbol: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> "AssetProfileRegistry":
        reg = cls(
            raw_profiles=raw_profiles,
            routing_global=routing_global,
            routing_by_symbol=routing_by_symbol,
        )
        known_symbols = set(reg._raw_profiles.keys()) | set(reg._routing_by_symbol.keys())
        for sym in sorted(known_symbols):
            reg._profiles[sym] = reg.resolve(sym)
        return reg

    def register(self, profile: AssetProfile) -> None:
        self._profiles[profile.symbol] = profile

    def get(self, symbol: str) -> Optional[AssetProfile]:
        return self._profiles.get(symbol)

    def resolve(
        self,
        symbol: str,
        *,
        strategy_override: Optional[Mapping[str, Any]] = None,
    ) -> AssetProfile:
        if not strategy_override and symbol in self._profiles:
            return self._profiles[symbol]
        prof = build_asset_profile(
            symbol,
            raw_profile=self._raw_profiles.get(symbol),
            routing_global=self._routing_global,
            routing_by_symbol=self._routing_by_symbol.get(symbol),
            strategy_override=strategy_override,
        )
        if not strategy_override:
            self._profiles[symbol] = prof
        return prof

    def all_profiles(self) -> Dict[str, AssetProfile]:
        return dict(self._profiles)


def build_audit_config_from_mapping(
    audit_profile: Optional[Mapping[str, Any]],
    base_cfg: Optional["SelfAuditConfig"] = None,
) -> "SelfAuditConfig":
    """Construct a SelfAuditConfig by applying a raw audit_profile mapping onto base_cfg."""
    from .audit_monitor import SelfAuditConfig

    cfg = base_cfg if base_cfg is not None else SelfAuditConfig()
    if not isinstance(audit_profile, Mapping) or not audit_profile:
        return cfg
    valid_fields = {f.name for f in fields(SelfAuditConfig)}
    overrides: Dict[str, Any] = {}
    for k, v in audit_profile.items():
        if k in valid_fields and v is not None:
            overrides[k] = v
    if not overrides:
        return cfg
    return replace(cfg, **overrides)


def build_audit_config(
    profile: AssetProfile,
    base_cfg: Optional["SelfAuditConfig"] = None,
) -> "SelfAuditConfig":
    """Construct a per-symbol SelfAuditConfig by applying AssetProfile.audit_profile overrides."""
    from .audit_monitor import SelfAuditConfig

    cfg = build_audit_config_from_mapping(profile.audit_profile, base_cfg)
    raw_ap = profile.audit_profile or {}
    if "daily_shock_protect_pct" not in raw_ap and profile.single_day_shock_pct > 0:
        shock_pct = round(float(profile.single_day_shock_pct) * 100.0, 4)
        if abs(shock_pct - cfg.daily_shock_protect_pct) > 1e-6 and not _is_soxl_symbol(profile.symbol):
            return replace(cfg, daily_shock_protect_pct=shock_pct)
    return cfg


__all__ = [
    "AssetClass",
    "SessionMode",
    "ColdStartPolicy",
    "AssetProfile",
    "AssetProfileRegistry",
    "BUILTIN_PRESETS",
    "symbol_to_slug",
    "parse_symbol_currencies",
    "soxl_default_profile",
    "build_asset_profile",
    "build_audit_config",
    "build_audit_config_from_mapping",
]
