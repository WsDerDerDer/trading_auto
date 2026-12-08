# -*- coding: utf-8 -*-
"""Bear_BounceShort_30m — Audited Bear-Market / Crash Short-Only 30m Specialist (V2).

Strictly short-only (``Side.SELL``) 30m specialist inheriting ``SOXLBaseStrategy``
with zero lookahead via ``CausalMarketFeed``. Designed to be enabled during
macro bear / recession / valuation-compression regimes, or paired at 20%–33%
weight alongside ``Regime_Breakout_OI_Trend`` and ``Dual_Mode_Regime_Router``.

Key Design & Two-Round Adversarial Audit Hardening:
  - Dedicated ``BEAR_SHORT_RISK_BUDGET`` (``min_leverage=0.80``,
    ``max_leverage=2.30``) with volatility-coupled ``max_trade_risk=0.05``
    and a true ``0.50x`` dynamic de-leveraging floor during volatility spikes.
  - Primary Pillar 1 (``sweep_low_deadcat_trap``): Fades weak green dead-cat
    bounces trapped below 30m EMA20 right after sweeping a 24-bar swing low.
  - Auxiliary Pillar 2 (``htf_supply_bounce_short``): US cash-session
    (10:00–17:59 ET) 4h supply zone overextension rejection with 0.60x scaled
    risk budget (disabled automatically if ``not enable_pillar2`` or
    ``p2_risk_scale <= 0``).
  - Small-capital safe exits: ``sl_atr=2.8``, ``tp1_atr=2.4`` (``tp1_frac=0.50``
    so 50–100 USDT accounts preserve split TP1+TP2 orders), ``tp2_atr=6.5``,
    and non-inverted trailing stop (``trail_act_atr=2.6 >= trail_dist_atr=2.4``)
    explicitly injected into ``plan.meta``.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from typing import Any, List, Optional, Tuple

from exbacktest.engine import BacktestContext
from exbacktest.models import Bar
from exbot.guards import to_et_datetime
from exexec.exchanges.common import quantize_to_step
from exexec.models import ZERO, Side

from strategies.soxl_common import (
    RiskBudget,
    SMALL_CAP_AGGRESSIVE_BUDGET,
    SOXLBaseStrategy,
    _EntryPlan,
    compute_dynamic_sizing,
)
from strategies.soxl_data import SYMBOL, TF_MS, CausalMarketFeed, CausalSnapshot

BEAR_SHORT_RISK_BUDGET = replace(
    SMALL_CAP_AGGRESSIVE_BUDGET,
    min_leverage=Decimal("0.80"),
    tier2_leverage=Decimal("1.65"),
    tier3_leverage=Decimal("2.10"),
    max_leverage=Decimal("2.30"),
)


def _q(val: Decimal, tick: Decimal) -> Decimal:
    return quantize_to_step(val, tick)


def _is_weekend_et(ts_ms: int) -> bool:
    """Block thin weekend liquidity (Saturday all day & Sunday before 20:00 ET)."""
    dt_et = to_et_datetime(ts_ms)
    if dt_et.weekday() == 5:
        return True
    if dt_et.weekday() == 6 and dt_et.hour < 20:
        return True
    return False


def _bb_z_from_tech(tech: dict) -> Optional[float]:
    """Convert causal Bollinger(20, 2) pct_b into standard-deviation z-score."""
    bb = (tech.get("volatility") or {}).get("bollinger20") or {}
    pct_b = bb.get("pct_b")
    if pct_b is None:
        return None
    return (float(pct_b) - 0.5) * 4.0


class Bear_BounceShort_30m(SOXLBaseStrategy):
    """Hardened bear-market / crash specialist short-only 30m strategy (V2)."""

    exec_timeframe: str = "30m"

    sweep_lo_lookback: int = 24
    max_body_atr: float = 1.4
    sl_atr: float = 2.8
    tp1_atr: float = 2.4
    tp2_atr: float = 6.5
    tp1_frac_val: Decimal = Decimal("0.50")
    trail_act_atr: float = 2.6
    trail_dist_atr: float = 2.4
    max_trade_risk: float = 0.05
    cooldown_bars: int = 2

    enable_pillar2: bool = True
    overext_z: float = 1.35
    p2_risk_scale: float = 0.60

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = SYMBOL,
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        pessimistic_sl_first: bool = True,
        risk_budget: RiskBudget = BEAR_SHORT_RISK_BUDGET,
        execution_guard: Optional[Any] = None,
        exchange_stop_loss: bool = True,
        sweep_lo_lookback: int = 24,
        max_body_atr: float = 1.4,
        overext_z: float = 1.35,
        sl_atr: float = 2.8,
        tp1_atr: float = 2.4,
        tp2_atr: float = 6.5,
        tp1_frac: Decimal = Decimal("0.50"),
        trail_act_atr: float = 2.6,
        trail_dist_atr: float = 2.4,
        max_trade_risk: float = 0.05,
        cooldown_bars: int = 2,
        enable_pillar2: bool = True,
        p2_risk_scale: float = 0.60,
        macro_regime: Optional[str] = None,
    ) -> None:
        super().__init__(
            feed,
            symbol=symbol,
            eval_start_ts=eval_start_ts,
            eval_end_decision_ts=eval_end_decision_ts,
            pessimistic_sl_first=pessimistic_sl_first,
            risk_budget=risk_budget,
            execution_guard=execution_guard,
            exchange_stop_loss=exchange_stop_loss,
        )
        self.sweep_lo_lookback = int(sweep_lo_lookback)
        self.max_body_atr = float(max_body_atr)
        self.overext_z = float(overext_z)
        self.sl_atr = float(sl_atr)
        self.tp1_atr = float(tp1_atr)
        self.tp2_atr = float(tp2_atr)
        self.tp1_frac_val = Decimal(str(tp1_frac))
        self.trail_act_atr = float(trail_act_atr)
        self.trail_dist_atr = float(trail_dist_atr)
        self.max_trade_risk = float(max_trade_risk)
        self.cooldown_bars = int(cooldown_bars)
        self.enable_pillar2 = bool(enable_pillar2)
        self.p2_risk_scale = float(p2_risk_scale)
        self.macro_regime = macro_regime.lower().strip() if macro_regime else None
        self._best_favorable: Optional[Decimal] = None

    def _reset_position_state(self) -> None:
        super()._reset_position_state()
        self._best_favorable = None

    def _in_cooldown(self, bar: Bar) -> bool:
        if self._last_exit_bar_ts is None:
            return False
        elapsed_bars = (bar.ts - self._last_exit_bar_ts) // TF_MS[self.exec_timeframe]
        return elapsed_bars < self.cooldown_bars

    def _calc_target_leverage(
        self,
        conviction_score: float,
        stop_dist_pct: float,
        *,
        risk_scale: float = 1.0,
    ) -> Optional[Decimal]:
        max_lev = float(self.risk_budget.max_leverage)
        if max_lev <= 1.05:
            if risk_scale < 0.99:
                eff_1x = max(0.50, min(1.00, risk_scale))
                return Decimal(f"{eff_1x:.2f}")
            return None
        min_lev = float(self.risk_budget.min_leverage)
        t_conv = max(0.0, min(1.0, (conviction_score - 1.0) / 1.5))
        conv_lev = min_lev + (max_lev - min_lev) * t_conv
        eff_risk = self.max_trade_risk * max(0.0, risk_scale)
        risk_cap_lev = eff_risk / max(stop_dist_pct, 1e-4)
        # Allow true 0.50x de-leveraging floor on high-volatility bars & auxiliary Pillar 2
        eff = max(0.50, min(max_lev, min(conv_lev, risk_cap_lev)))
        if self.macro_regime == "risk_on":
            eff = min(eff, 1.00)
        return Decimal(f"{eff:.2f}")

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        if _is_weekend_et(bar.ts) or self._in_cooldown(bar):
            return None

        t30 = snap.technicals("30m", groups=("trend", "momentum", "volatility"))
        t1 = snap.technicals("1h", groups=("trend",))
        t4 = snap.technicals("4h", groups=("trend",))
        if not t30 or not t1 or not t4:
            return None

        atr30 = (t30.get("volatility") or {}).get("atr14")
        rsi30 = (t30.get("momentum") or {}).get("rsi14")
        ema20_30 = (t30.get("trend") or {}).get("ema20")
        bbz30 = _bb_z_from_tech(t30)
        e20_1 = (t1.get("trend") or {}).get("ema20")
        e50_1 = (t1.get("trend") or {}).get("ema50")
        e20_4 = (t4.get("trend") or {}).get("ema20")
        e50_4 = (t4.get("trend") or {}).get("ema50")

        if (
            atr30 is None
            or atr30 <= 0
            or rsi30 is None
            or ema20_30 is None
            or bbz30 is None
            or e20_1 is None
            or e50_1 is None
            or e20_4 is None
            or e50_4 is None
        ):
            return None

        close_f = float(bar.close)
        open_f = float(bar.open)
        high_f = float(bar.high)
        low_f = float(bar.low)
        atr_f = float(atr30)
        if close_f <= 0:
            return None

        # Strict 4h bear macro regime gate (short-only specialist)
        if not (float(e20_4) < float(e50_4)):
            return None
        is_1h_bear = float(e20_1) < float(e50_1)

        bars30 = snap.bars("30m", limit=self.sweep_lo_lookback + 2)
        if len(bars30) < self.sweep_lo_lookback + 1:
            return None
        prev_lo = min(
            float(b.low) for b in bars30[-(self.sweep_lo_lookback + 1) : -1]
        )

        rng = max(high_f - low_f, 1e-9)
        up_wick = (high_f - max(open_f, close_f)) / rng
        kcz30 = (close_f - float(ema20_30)) / atr_f
        et_hr = to_et_datetime(bar.ts).hour

        triggers: List[str] = []
        score = 1.0
        has_p1 = False

        # Pillar 1 (Primary): Sweep-Low Dead-Cat Trap
        if (
            low_f < prev_lo
            and close_f > prev_lo
            and close_f > open_f
            and (close_f - open_f) <= self.max_body_atr * atr_f
            and close_f < float(ema20_30)
        ):
            triggers.append("sweep_low_deadcat_trap")
            score += 0.85
            has_p1 = True

        # Pillar 2 (Auxiliary US-session only, scaled risk; disabled if p2_risk_scale <= 0)
        if (
            self.enable_pillar2
            and self.p2_risk_scale > 0.0
            and (10 <= et_hr < 18)
            and (float(e20_4) <= close_f < float(e50_4))
            and (bbz30 > self.overext_z or kcz30 > self.overext_z or float(rsi30) > 62.0)
            and (close_f < open_f or up_wick >= 0.30)
        ):
            triggers.append("htf_supply_bounce_short")
            score += 0.75

        if not triggers:
            return None

        if is_1h_bear:
            score += 0.55
            triggers.append("htf_1h_4h_bear")

        prec = self._precision(ctx)
        tick = prec.price_tick
        eq = ctx.equity()
        atr_dec = Decimal(str(atr_f))

        hard_sl = _q(bar.close + Decimal(str(self.sl_atr)) * atr_dec, tick)
        tp1 = _q(bar.close - Decimal(str(self.tp1_atr)) * atr_dec, tick)
        tp2 = _q(bar.close - Decimal(str(self.tp2_atr)) * atr_dec, tick)
        if tp1 <= ZERO or tp2 <= ZERO or tp2 >= tp1:
            return None

        stop_dist_pct = float(hard_sl - bar.close) / close_f
        risk_scale = 1.0 if has_p1 else self.p2_risk_scale
        target_lev = self._calc_target_leverage(score, stop_dist_pct, risk_scale=risk_scale)

        eff_budget = self.risk_budget
        if target_lev is not None and target_lev < eff_budget.min_leverage:
            eff_budget = replace(eff_budget, min_leverage=target_lev)

        sizing = compute_dynamic_sizing(
            side=Side.SELL,
            ref_entry=bar.close,
            hard_sl=hard_sl,
            equity=eq,
            precision=prec,
            target_leverage=target_lev,
            conviction_score=score,
            conviction_reasons=triggers,
            global_account_ratio=None,
            budget=eff_budget,
        )
        if not sizing.accepted:
            return None

        return _EntryPlan(
            side=Side.SELL,
            hard_sl=hard_sl,
            tp1_price=tp1,
            tp2_price=tp2,
            tp1_frac=self.tp1_frac_val,
            sizing=sizing,
            equity_before=eq,
            meta={
                "entry_atr": atr_f,
                "mode": "bear_bounce_short_v2",
                "trail_act_atr_mult": str(self.trail_act_atr),
                "trail_dist_atr_mult": str(self.trail_dist_atr),
            },
        )

    def manage_position(
        self,
        ctx: BacktestContext,
        bar: Bar,
        snap: CausalSnapshot,
        side: Side,
        qty: Decimal,
    ) -> Optional[Tuple[str, str, Optional[_EntryPlan]]]:
        if self.entry_price is None or self.hard_sl is None:
            return None

        entry_atr = Decimal(str(self.pos_meta.get("entry_atr") or 0.0))
        if entry_atr <= ZERO:
            return None

        tick = self._precision(ctx).price_tick
        if self._best_favorable is None or bar.low < self._best_favorable:
            self._best_favorable = bar.low
        if (
            self.entry_price - self._best_favorable
            >= Decimal(str(self.trail_act_atr)) * entry_atr
        ):
            new_sl = _q(
                self._best_favorable + Decimal(str(self.trail_dist_atr)) * entry_atr,
                tick,
            )
            if new_sl < self.hard_sl and new_sl > bar.close:
                self.hard_sl = new_sl

        return None


__all__ = ["BEAR_SHORT_RISK_BUDGET", "Bear_BounceShort_30m"]
