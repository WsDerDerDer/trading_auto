# -*- coding: utf-8 -*-
"""v3.2 Causal Dynamic Leverage Controller & Small-Cap Sizing Engine.

Strict Design Compliance (v3.2 Frozen Priors):
- Volatility Targeting: 20-day causal realized annualized volatility from strictly
  closed daily bars (``observable_ts <= as_of_ts``), target_annual_vol=0.90,
  multiplier clamped to [0.50, 1.00].
- Drawdown Brake with Hysteresis (5-tier monotonic with SelfAudit L1=25% / L2=46%):
    * NORMAL:    1.00x
    * CAUTION:   enter >= 28%, exit <= 22% -> 0.75x
    * DEFENSIVE: enter >= 35%, exit <= 29% -> 0.50x
    * SOFT_HALT: enter >= 42%, exit <= 36% -> 0.25x (deep risk-off throttle; hard L2 DRAINING at 46%)
- Hard Survival & Exposure Caps:
    * max_strategy_leverage = 3.00x
    * max_gross_leverage = 3.00x (further capped by 25% single-day shock survival bound)
    * max_alloc_stop_risk_pct = 0.12 (single-trade stop loss <= 12% of allocated equity)
    * min_effective_leverage = 0.0
- Small-Cap Dust & TP Split Protection:
    * small_cap_min_notional = 10.00 USDT
    * tp_split_min_leg_buffer = 1.20x exchange min_notional per TP leg; collapses to
      single-leg TP automatically when splitting would violate exchange minimums.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
import math
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from exexec.exchanges.common import floor_to_step, quantize_to_step
from exexec.models import ZERO, MarketPrecision, Side
from strategies.macro_regime_gate import DailyBar

ONE = Decimal("1")


class DrawdownBrakeTier(str, Enum):
    """Drawdown brake tiers with hysteresis."""

    NORMAL = "NORMAL"
    CAUTION = "CAUTION"
    DEFENSIVE = "DEFENSIVE"
    SOFT_HALT = "SOFT_HALT"


@dataclass(frozen=True)
class DynamicLeverageConfig:
    """Frozen v3.2 prior configuration for dynamic leverage and small-cap protection."""

    enable_vol_targeting: bool = False
    vol_lookback_days: int = 20
    vol_slow_lookback_days: Optional[int] = None
    trading_days_per_year: int = 252
    target_annual_vol: float = 0.90
    vol_mult_min: float = 0.50
    vol_mult_max: float = 1.00
    regime_vol_mult_max: Optional[Mapping[str, float]] = None

    dd_caution_enter_pct: float = 28.0
    dd_caution_exit_pct: float = 22.0
    dd_caution_mult: float = 0.75

    dd_defensive_enter_pct: float = 35.0
    dd_defensive_exit_pct: float = 29.0
    dd_defensive_mult: float = 0.50

    dd_soft_halt_enter_pct: float = 42.0
    dd_soft_halt_exit_pct: float = 36.0
    dd_soft_halt_mult: float = 0.25

    max_strategy_leverage: float = 3.00
    max_gross_leverage: float = 3.00
    max_same_dir_net_leverage: Optional[float] = None
    min_effective_leverage: float = 0.0

    single_day_shock_pct: float = 0.25
    mmr: float = 0.025
    liq_fee_rate: float = 0.005
    survival_equity_buffer: float = 0.15
    max_alloc_stop_risk_pct: float = 0.12

    small_cap_min_notional: float = 10.00
    tp_split_min_leg_buffer: float = 1.20

    def __post_init__(self) -> None:
        if self.vol_lookback_days < 2:
            raise ValueError("vol_lookback_days must be >= 2")
        if self.vol_slow_lookback_days is not None:
            slow_lb = int(self.vol_slow_lookback_days)
            if slow_lb < self.vol_lookback_days:
                raise ValueError("vol_slow_lookback_days must be >= vol_lookback_days")
            object.__setattr__(self, "vol_slow_lookback_days", slow_lb)
        if int(self.trading_days_per_year) <= 0:
            raise ValueError("trading_days_per_year must be > 0")
        if self.target_annual_vol <= 0.0:
            raise ValueError("target_annual_vol must be > 0")
        if not (0.0 < self.vol_mult_min <= self.vol_mult_max):
            raise ValueError("vol_mult_min/max invalid")
        if self.regime_vol_mult_max is not None:
            if not isinstance(self.regime_vol_mult_max, Mapping):
                raise ValueError("regime_vol_mult_max must be a mapping")
            norm_caps: Dict[str, float] = {}
            for rk, rv in self.regime_vol_mult_max.items():
                key = str(rk).strip().upper()
                if not key:
                    raise ValueError("regime_vol_mult_max keys must be non-empty")
                val = float(rv)
                if not (self.vol_mult_min <= val <= self.vol_mult_max):
                    raise ValueError(
                        f"regime_vol_mult_max[{key!r}]={val} must be in "
                        f"[{self.vol_mult_min}, {self.vol_mult_max}]"
                    )
                norm_caps[key] = val
            object.__setattr__(self, "regime_vol_mult_max", MappingProxyType(norm_caps))
        if not (self.dd_caution_exit_pct < self.dd_caution_enter_pct):
            raise ValueError("dd_caution_exit_pct must be < dd_caution_enter_pct")
        if not (self.dd_defensive_exit_pct < self.dd_defensive_enter_pct):
            raise ValueError("dd_defensive_exit_pct must be < dd_defensive_enter_pct")
        if not (self.dd_soft_halt_exit_pct < self.dd_soft_halt_enter_pct):
            raise ValueError("dd_soft_halt_exit_pct must be < dd_soft_halt_enter_pct")
        if not (
            self.dd_caution_enter_pct
            < self.dd_defensive_enter_pct
            < self.dd_soft_halt_enter_pct
        ):
            raise ValueError("DD enter thresholds must be strictly increasing")
        if self.max_strategy_leverage <= 0.0 or self.max_gross_leverage <= 0.0:
            raise ValueError("leverage caps must be > 0")
        if self.max_same_dir_net_leverage is not None:
            sd_cap = float(self.max_same_dir_net_leverage)
            if sd_cap <= 0.0:
                raise ValueError("max_same_dir_net_leverage must be > 0")
            object.__setattr__(self, "max_same_dir_net_leverage", sd_cap)
        if float(self.min_effective_leverage) < 0.0:
            raise ValueError("min_effective_leverage must be >= 0")
        if not (0.0 < self.single_day_shock_pct < 1.0):
            raise ValueError("single_day_shock_pct must be in (0, 1)")
        if not (0.0 <= self.survival_equity_buffer < 1.0):
            raise ValueError("survival_equity_buffer must be in [0, 1)")
        if self.max_alloc_stop_risk_pct <= 0.0:
            raise ValueError("max_alloc_stop_risk_pct must be > 0")
        if self.small_cap_min_notional <= 0.0:
            raise ValueError("small_cap_min_notional must be > 0")
        if self.tp_split_min_leg_buffer < 1.0:
            raise ValueError("tp_split_min_leg_buffer must be >= 1.0")

    def survival_leverage_cap(self) -> float:
        """Closed-form gross leverage bound surviving ``single_day_shock_pct`` with buffer."""
        denom = self.single_day_shock_pct + self.mmr + self.liq_fee_rate
        if denom <= 1e-9:
            return self.max_gross_leverage
        return max(0.0, (1.0 - self.survival_equity_buffer) / denom)


@dataclass(frozen=True)
class DynamicLeverageDecision:
    """Immutable point-in-time dynamic leverage & drawdown brake evaluation."""

    as_of_ts: int
    realized_annual_vol: Optional[float]
    vol_multiplier: float
    peak_equity: float
    current_equity: float
    drawdown_pct: float
    dd_tier: DrawdownBrakeTier
    dd_multiplier: float
    leverage_multiplier: float
    soft_halt: bool
    max_strategy_leverage: float
    max_gross_leverage: float
    gross_notional_open: float
    remaining_gross_notional: float
    survival_leverage_cap: float
    reason: str = ""
    gross_equity_base: Optional[float] = None
    external_l2_locked: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "as_of_ts": self.as_of_ts,
            "realized_annual_vol": (
                round(self.realized_annual_vol, 6)
                if self.realized_annual_vol is not None
                else None
            ),
            "vol_multiplier": round(self.vol_multiplier, 6),
            "peak_equity": round(self.peak_equity, 4),
            "current_equity": round(self.current_equity, 4),
            "drawdown_pct": round(self.drawdown_pct, 4),
            "dd_tier": self.dd_tier.value,
            "dd_multiplier": round(self.dd_multiplier, 6),
            "leverage_multiplier": round(self.leverage_multiplier, 6),
            "soft_halt": self.soft_halt,
            "external_l2_locked": self.external_l2_locked,
            "max_strategy_leverage": round(self.max_strategy_leverage, 6),
            "max_gross_leverage": round(self.max_gross_leverage, 6),
            "gross_notional_open": round(self.gross_notional_open, 4),
            "remaining_gross_notional": round(self.remaining_gross_notional, 4),
            "survival_leverage_cap": round(self.survival_leverage_cap, 6),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class AdjustedSizingPlan:
    """Result of capping a strategy entry sizing plan under dynamic leverage & small-cap rules."""

    accepted: bool
    reject_reason: str
    requested_leverage: float
    effective_leverage: float
    qty: Decimal
    notional: Decimal
    collapse_tp_to_single_leg: bool
    tp1_price: Optional[Decimal]
    tp2_price: Optional[Decimal]
    tp1_frac: Decimal
    cap_reasons: Tuple[str, ...] = ()


def _daily_observable_ts(bar_date: date) -> int:
    next_day = bar_date + timedelta(days=1)
    dt = datetime(next_day.year, next_day.month, next_day.day, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def resolve_small_cap_tp_legs(
    *,
    qty: Decimal,
    entry_price: Decimal,
    side: Side,
    tp1_price: Optional[Decimal],
    tp2_price: Optional[Decimal],
    tp1_frac: Decimal,
    precision: MarketPrecision,
    config: Optional[DynamicLeverageConfig] = None,
) -> Tuple[bool, Optional[Decimal], Optional[Decimal], Decimal]:
    """Determine whether TP1/TP2 must collapse to a single TP leg to avoid exchange dust rejections.

    Returns ``(collapse_to_single, resolved_tp1, resolved_tp2, resolved_tp1_frac)``.
    """
    cfg = config or DynamicLeverageConfig()
    if tp1_price is None or tp2_price is None or not (ZERO < tp1_frac < ONE):
        return False, tp1_price, tp2_price, tp1_frac

    step = precision.amount_step
    min_amt = precision.min_amount or step
    contract_size = precision.contract_size or ONE
    exch_min_notional = precision.min_notional or Decimal("5")
    min_leg_notional = exch_min_notional * Decimal(str(cfg.tp_split_min_leg_buffer))

    q_total = floor_to_step(qty, step)
    leg1_qty = floor_to_step(q_total * tp1_frac, step)
    leg2_qty = q_total - leg1_qty

    tp1_ref = min(entry_price, tp1_price) if side is Side.SELL else entry_price
    tp2_ref = min(entry_price, tp2_price) if side is Side.SELL else entry_price

    leg1_notional = leg1_qty * tp1_ref * contract_size
    leg2_notional = leg2_qty * tp2_ref * contract_size

    if (
        leg1_qty < min_amt
        or leg2_qty < min_amt
        or leg1_notional < min_leg_notional
        or leg2_notional < min_leg_notional
    ):
        single_tp = tp2_price if tp2_price is not None else tp1_price
        return True, None, single_tp, ZERO

    return False, tp1_price, tp2_price, tp1_frac


class DynamicLeverageController:
    """Strictly causal v3.2 dynamic leverage controller with hysteresis drawdown brake."""

    def __init__(
        self,
        daily_bars: Sequence[DailyBar],
        *,
        config: Optional[DynamicLeverageConfig] = None,
        initial_peak_equity: Optional[float] = None,
    ) -> None:
        self.config = config or DynamicLeverageConfig()
        self._obs_ts: List[int] = []
        self._closes: List[float] = []
        self._load_daily_bars(daily_bars)

        self._peak_equity: float = (
            float(initial_peak_equity)
            if (initial_peak_equity is not None and initial_peak_equity > 0.0)
            else 0.0
        )
        self._dd_tier: DrawdownBrakeTier = DrawdownBrakeTier.NORMAL
        self._last_decision: Optional[DynamicLeverageDecision] = None

    def _load_daily_bars(self, daily_bars: Sequence[DailyBar]) -> None:
        by_date = {b.bar_date: b for b in daily_bars if float(b.close) > 0.0}
        ordered = [by_date[d] for d in sorted(by_date.keys())]
        self._obs_ts = [_daily_observable_ts(b.bar_date) for b in ordered]
        self._closes = [float(b.close) for b in ordered]

    def update_daily_bars(self, daily_bars: Sequence[DailyBar]) -> None:
        """Refresh the closed daily bar history (live daily UTC 00:00 updates)."""
        self._load_daily_bars(daily_bars)

    def reset(self, *, initial_peak_equity: Optional[float] = None) -> None:
        """Reset stateful peak equity and drawdown tier for a fresh run."""
        self._peak_equity = (
            float(initial_peak_equity)
            if (initial_peak_equity is not None and initial_peak_equity > 0.0)
            else 0.0
        )
        self._dd_tier = DrawdownBrakeTier.NORMAL
        self._last_decision = None

    @property
    def last_decision(self) -> Optional[DynamicLeverageDecision]:
        return self._last_decision

    @property
    def dd_tier(self) -> DrawdownBrakeTier:
        return self._dd_tier

    @property
    def peak_equity(self) -> float:
        return self._peak_equity

    def sync_peak_equity(self, peak_equity: float) -> float:
        """Synchronize peak equity with an account-wide shared peak equity (P1-1)."""
        val = float(peak_equity)
        if val > self._peak_equity:
            self._peak_equity = val
        return self._peak_equity

    def _causal_annualized_vol_window(self, as_of_ts: int, lookback: int) -> Optional[float]:
        """Compute strictly causal realized annualized volatility over ``lookback`` closed daily bars."""
        end_idx = bisect_right(self._obs_ts, int(as_of_ts))
        if end_idx < lookback + 1:
            return None

        closes = self._closes[end_idx - (lookback + 1) : end_idx]
        rets: List[float] = []
        for i in range(1, len(closes)):
            if closes[i - 1] > 0.0 and closes[i] > 0.0:
                rets.append(math.log(closes[i] / closes[i - 1]))
        if len(rets) < lookback:
            return None
        mean_r = sum(rets) / len(rets)
        var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
        return math.sqrt(max(var_r, 0.0)) * math.sqrt(float(self.config.trading_days_per_year))

    def _causal_annualized_vol(self, as_of_ts: int) -> Optional[float]:
        """Compute strictly causal annualized volatility (conservative dual-window max when slow window configured)."""
        rv_fast = self._causal_annualized_vol_window(as_of_ts, self.config.vol_lookback_days)
        if rv_fast is None:
            return None
        if self.config.vol_slow_lookback_days is not None:
            rv_slow = self._causal_annualized_vol_window(
                as_of_ts, int(self.config.vol_slow_lookback_days)
            )
            if rv_slow is not None:
                return max(rv_fast, rv_slow)
        return rv_fast

    def _update_dd_tier(self, dd_pct: float) -> DrawdownBrakeTier:
        cfg = self.config
        tier = self._dd_tier

        # Immediate escalation on drawdown breach
        if dd_pct >= cfg.dd_soft_halt_enter_pct:
            tier = DrawdownBrakeTier.SOFT_HALT
        elif dd_pct >= cfg.dd_defensive_enter_pct:
            if tier != DrawdownBrakeTier.SOFT_HALT:
                tier = DrawdownBrakeTier.DEFENSIVE
        elif dd_pct >= cfg.dd_caution_enter_pct:
            if tier == DrawdownBrakeTier.NORMAL:
                tier = DrawdownBrakeTier.CAUTION

        # Stepwise hysteresis recovery
        if tier == DrawdownBrakeTier.SOFT_HALT and dd_pct <= cfg.dd_soft_halt_exit_pct:
            tier = DrawdownBrakeTier.DEFENSIVE
        if tier == DrawdownBrakeTier.DEFENSIVE and dd_pct <= cfg.dd_defensive_exit_pct:
            tier = DrawdownBrakeTier.CAUTION
        if tier == DrawdownBrakeTier.CAUTION and dd_pct <= cfg.dd_caution_exit_pct:
            tier = DrawdownBrakeTier.NORMAL

        self._dd_tier = tier
        return tier

    def _dd_mult_for_tier(self, tier: DrawdownBrakeTier) -> float:
        cfg = self.config
        if tier == DrawdownBrakeTier.NORMAL:
            return 1.0
        if tier == DrawdownBrakeTier.CAUTION:
            return cfg.dd_caution_mult
        if tier == DrawdownBrakeTier.DEFENSIVE:
            return cfg.dd_defensive_mult
        return cfg.dd_soft_halt_mult

    def evaluate(
        self,
        as_of_ts: int,
        *,
        total_equity: float,
        gross_notional_open: float = 0.0,
        regime: Optional[str] = None,
        gross_equity_base: Optional[float] = None,
        external_l2_locked: bool = False,
    ) -> DynamicLeverageDecision:
        """Evaluate causal volatility target, drawdown hysteresis brake, and gross headroom."""
        cfg = self.config
        eq = max(0.0, float(total_equity))
        gross_open = max(0.0, float(gross_notional_open))

        if eq > self._peak_equity:
            self._peak_equity = eq

        if self._peak_equity > 1e-9:
            dd_pct = max(0.0, (self._peak_equity - eq) / self._peak_equity * 100.0)
        else:
            dd_pct = 0.0

        tier = self._update_dd_tier(dd_pct)
        dd_mult = self._dd_mult_for_tier(tier)

        realized_vol = self._causal_annualized_vol(int(as_of_ts))
        reg_cap_tag: Optional[str] = None
        if cfg.enable_vol_targeting and realized_vol is not None and realized_vol > 1e-9:
            raw_vol_mult = cfg.target_annual_vol / realized_vol
            vol_mult = max(cfg.vol_mult_min, min(cfg.vol_mult_max, raw_vol_mult))
            if regime is not None and cfg.regime_vol_mult_max:
                reg_key = str(regime).strip().upper()
                reg_cap = cfg.regime_vol_mult_max.get(reg_key)
                if reg_cap is not None and float(reg_cap) < vol_mult:
                    vol_mult = float(reg_cap)
                    reg_cap_tag = f"reg_cap={reg_key}:{vol_mult:.2f}"
        else:
            vol_mult = 1.0

        soft_halt = (tier == DrawdownBrakeTier.SOFT_HALT) and (cfg.dd_soft_halt_mult <= 0.0)
        lev_mult = 0.0 if soft_halt else (vol_mult * dd_mult)

        surv_cap = cfg.survival_leverage_cap()
        eff_gross_cap = min(cfg.max_gross_leverage, surv_cap)
        eff_strat_cap = min(cfg.max_strategy_leverage, eff_gross_cap)
        cap_eq = eq if gross_equity_base is None else max(0.0, float(gross_equity_base))
        rem_gross = max(0.0, cap_eq * eff_gross_cap - gross_open)

        reason_parts = [f"dd_tier={tier.value}({dd_pct:.2f}%)"]
        if realized_vol is not None:
            reason_parts.append(f"rv20={realized_vol:.2f}")
        else:
            reason_parts.append("rv20=warmup")
        if reg_cap_tag is not None:
            reason_parts.append(reg_cap_tag)
        reason_parts.append(f"mult={lev_mult:.3f}")

        dec = DynamicLeverageDecision(
            as_of_ts=int(as_of_ts),
            realized_annual_vol=realized_vol,
            vol_multiplier=vol_mult,
            peak_equity=self._peak_equity,
            current_equity=eq,
            drawdown_pct=dd_pct,
            dd_tier=tier,
            dd_multiplier=dd_mult,
            leverage_multiplier=lev_mult,
            soft_halt=soft_halt,
            max_strategy_leverage=eff_strat_cap,
            max_gross_leverage=eff_gross_cap,
            gross_notional_open=gross_open,
            remaining_gross_notional=rem_gross,
            survival_leverage_cap=surv_cap,
            reason=";".join(reason_parts),
            gross_equity_base=cap_eq if gross_equity_base is not None else None,
            external_l2_locked=bool(external_l2_locked),
        )
        self._last_decision = dec
        return dec

    def cap_entry_sizing(
        self,
        *,
        decision: DynamicLeverageDecision,
        side: Side,
        entry_price: Decimal,
        hard_sl: Decimal,
        allocated_equity: Decimal,
        requested_leverage: Decimal,
        precision: MarketPrecision,
        tp1_price: Optional[Decimal] = None,
        tp2_price: Optional[Decimal] = None,
        tp1_frac: Decimal = Decimal("0.5"),
        fee_buffer: Decimal = Decimal("0.995"),
        same_dir_notional_open: Optional[float] = None,
    ) -> AdjustedSizingPlan:
        """Apply dynamic leverage scaling, stop-risk cap, gross exposure cap, and small-cap TP collapse."""
        cfg = self.config
        req_lev = float(requested_leverage)

        if decision.soft_halt or decision.leverage_multiplier <= 0.0:
            return AdjustedSizingPlan(
                accepted=False,
                reject_reason="soft_halt",
                requested_leverage=req_lev,
                effective_leverage=0.0,
                qty=ZERO,
                notional=ZERO,
                collapse_tp_to_single_leg=False,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp1_frac=tp1_frac,
                cap_reasons=("soft_halt",),
            )

        if allocated_equity <= ZERO or entry_price <= ZERO or hard_sl <= ZERO:
            return AdjustedSizingPlan(
                accepted=False,
                reject_reason="invalid_sizing_inputs",
                requested_leverage=req_lev,
                effective_leverage=0.0,
                qty=ZERO,
                notional=ZERO,
                collapse_tp_to_single_leg=False,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp1_frac=tp1_frac,
            )

        if (side is Side.BUY and hard_sl >= entry_price) or (
            side is Side.SELL and hard_sl <= entry_price
        ):
            return AdjustedSizingPlan(
                accepted=False,
                reject_reason="invalid_stop_geometry",
                requested_leverage=req_lev,
                effective_leverage=0.0,
                qty=ZERO,
                notional=ZERO,
                collapse_tp_to_single_leg=False,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp1_frac=tp1_frac,
            )

        stop_dist_pct = float(abs(entry_price - hard_sl) / entry_price)
        if stop_dist_pct <= 1e-9:
            return AdjustedSizingPlan(
                accepted=False,
                reject_reason="zero_stop_distance",
                requested_leverage=req_lev,
                effective_leverage=0.0,
                qty=ZERO,
                notional=ZERO,
                collapse_tp_to_single_leg=False,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp1_frac=tp1_frac,
            )

        cap_reasons: List[str] = []
        eff_lev = req_lev * decision.leverage_multiplier
        if decision.leverage_multiplier < 0.999999:
            cap_reasons.append(f"dyn_mult:{decision.leverage_multiplier:.3f}")
        elif decision.leverage_multiplier > 1.000001:
            cap_reasons.append(f"dyn_boost:{decision.leverage_multiplier:.3f}")

        if eff_lev > decision.max_strategy_leverage:
            eff_lev = decision.max_strategy_leverage
            cap_reasons.append(f"max_strat_lev:{decision.max_strategy_leverage:.2f}")

        stop_risk_cap = cfg.max_alloc_stop_risk_pct / stop_dist_pct
        if eff_lev > stop_risk_cap:
            eff_lev = stop_risk_cap
            cap_reasons.append(f"stop_risk_cap:{stop_risk_cap:.2f}")

        alloc_f = float(allocated_equity)
        target_notional = alloc_f * eff_lev * float(fee_buffer)
        if target_notional > decision.remaining_gross_notional:
            target_notional = decision.remaining_gross_notional
            cap_reasons.append("gross_leverage_cap")

        same_dir_exhausted = False
        if cfg.max_same_dir_net_leverage is not None and same_dir_notional_open is not None:
            _cap_eq_for_sd = (
                decision.gross_equity_base
                if decision.gross_equity_base is not None
                else decision.current_equity
            )
            same_dir_cap_notional = max(0.0, float(_cap_eq_for_sd) * float(cfg.max_same_dir_net_leverage))
            remaining_same_dir = max(0.0, same_dir_cap_notional - max(0.0, float(same_dir_notional_open)))
            if target_notional > remaining_same_dir:
                target_notional = remaining_same_dir
                cap_reasons.append(f"same_dir_net_lev_cap:{cfg.max_same_dir_net_leverage:.2f}")
                if remaining_same_dir <= 0.0:
                    same_dir_exhausted = True

        if target_notional <= 0.0:
            return AdjustedSizingPlan(
                accepted=False,
                reject_reason="same_dir_headroom_exhausted" if same_dir_exhausted else "gross_headroom_exhausted",
                requested_leverage=req_lev,
                effective_leverage=0.0,
                qty=ZERO,
                notional=ZERO,
                collapse_tp_to_single_leg=False,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp1_frac=tp1_frac,
                cap_reasons=tuple(cap_reasons),
            )

        step = precision.amount_step
        contract_size = precision.contract_size or ONE
        raw_qty = Decimal(f"{target_notional:.8f}") / (entry_price * contract_size)
        q_qty = floor_to_step(raw_qty, step)
        notional = q_qty * entry_price * contract_size
        actual_lev = float(notional / allocated_equity) if allocated_equity > ZERO else 0.0

        min_amt = precision.min_amount or step
        min_notional = max(
            precision.min_notional or Decimal("5"),
            Decimal(str(cfg.small_cap_min_notional)),
        )

        if q_qty < min_amt:
            return AdjustedSizingPlan(
                accepted=False,
                reject_reason="below_min_amount",
                requested_leverage=req_lev,
                effective_leverage=actual_lev,
                qty=q_qty,
                notional=notional,
                collapse_tp_to_single_leg=False,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp1_frac=tp1_frac,
                cap_reasons=tuple(cap_reasons),
            )

        if notional < min_notional:
            return AdjustedSizingPlan(
                accepted=False,
                reject_reason="below_small_cap_min_notional",
                requested_leverage=req_lev,
                effective_leverage=actual_lev,
                qty=q_qty,
                notional=notional,
                collapse_tp_to_single_leg=False,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp1_frac=tp1_frac,
                cap_reasons=tuple(cap_reasons),
            )

        min_eff_lev = float(cfg.min_effective_leverage)
        if min_eff_lev > 0.0 and actual_lev < min_eff_lev:
            return AdjustedSizingPlan(
                accepted=False,
                reject_reason="below_min_effective_leverage",
                requested_leverage=req_lev,
                effective_leverage=actual_lev,
                qty=q_qty,
                notional=notional,
                collapse_tp_to_single_leg=False,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp1_frac=tp1_frac,
                cap_reasons=tuple(cap_reasons),
            )

        collapse, res_tp1, res_tp2, res_tp1_frac = resolve_small_cap_tp_legs(
            qty=q_qty,
            entry_price=entry_price,
            side=side,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            tp1_frac=tp1_frac,
            precision=precision,
            config=cfg,
        )
        if collapse:
            cap_reasons.append("collapse_tp_to_single_leg")

        return AdjustedSizingPlan(
            accepted=True,
            reject_reason="",
            requested_leverage=req_lev,
            effective_leverage=actual_lev,
            qty=q_qty,
            notional=notional,
            collapse_tp_to_single_leg=collapse,
            tp1_price=res_tp1,
            tp2_price=res_tp2,
            tp1_frac=res_tp1_frac,
            cap_reasons=tuple(cap_reasons),
        )

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "peak_equity": self._peak_equity,
            "dd_tier": self._dd_tier.value,
            "last_decision": (
                self._last_decision.to_dict() if self._last_decision is not None else None
            ),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "peak_equity" in state and state["peak_equity"] is not None:
            self._peak_equity = max(0.0, float(state["peak_equity"]))
        if "dd_tier" in state and state["dd_tier"] is not None:
            raw_tier = str(state["dd_tier"]).strip().upper()
            self._dd_tier = DrawdownBrakeTier(raw_tier)


__all__ = [
    "DrawdownBrakeTier",
    "DynamicLeverageConfig",
    "DynamicLeverageDecision",
    "AdjustedSizingPlan",
    "resolve_small_cap_tp_legs",
    "DynamicLeverageController",
]
