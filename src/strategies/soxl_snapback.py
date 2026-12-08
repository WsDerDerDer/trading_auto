# -*- coding: utf-8 -*-
"""Track C (V2 - Audited & De-Overfitted): 30m Intraday Overextension Snapback & Sweep Reversal.

Strictly causal 30m strategy inheriting SOXLBaseStrategy (zero lookahead via
CausalMarketFeed). Streamlined from V1 after independent adversarial audit:
  - Removed negative/redundant S3 (volume climax) pillar, max_hold time stops,
    and zero-contribution derivatives scoring (>55% fewer magic numbers).
  - Centered short trailing stop on the smooth plateau (2.2 / 2.4 ATR) with
    ECS-aligned ``trail_act_atr_mult`` / ``trail_dist_atr_mult`` metadata keys.
  - Capped L1 anti-waterfall dip-snapback long leverage at 1.15x and set
    volatility-coupled per-trade equity risk cap to 10% (max_leverage=2.30x)
    to slash Monte Carlo P95 drawdown while keeping all 5 rolling 30d slices
    strongly positive.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from exbacktest.engine import BacktestContext
from exbacktest.models import Bar
from exbot.guards import to_et_datetime
from exexec.exchanges.common import quantize_to_step
from exexec.models import ZERO, Side

from strategies.soxl_common import (
    RiskBudget,
    SOXLBaseStrategy,
    _EntryPlan,
    compute_dynamic_sizing,
)
from strategies.soxl_data import SYMBOL, TF_MS, CausalMarketFeed, CausalSnapshot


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


def _bb_z_from_tech(tech: Dict[str, Any]) -> Optional[float]:
    """Convert causal Bollinger(20, 2) pct_b into standard-deviation z-score."""
    bb = (tech.get("volatility") or {}).get("bollinger20") or {}
    pct_b = bb.get("pct_b")
    if pct_b is None:
        return None
    return (float(pct_b) - 0.5) * 4.0


DEFAULT_TRACK_C_BUDGET = RiskBudget(
    min_leverage=Decimal("1.00"),
    tier2_leverage=Decimal("1.75"),
    tier3_leverage=Decimal("2.30"),
    max_leverage=Decimal("2.30"),
    tier1_max_stop_pct=Decimal("0.14"),
    tier2_max_stop_pct=Decimal("0.10"),
    tier3_max_stop_pct=Decimal("0.085"),
    crowding_brake_ratio=5.0,
    crowding_brake_cap=Decimal("1.75"),
    smooth_leverage=True,
    floor_buffer=Decimal("1.015"),
)


class TrackC_SnapbackRev_30m(SOXLBaseStrategy):
    """30m Intraday Overextension Snapback & Sweep Reversal (V2 - Audited)."""

    exec_timeframe: str = "30m"
    max_trade_risk: float = 0.10
    long_lev_cap: Decimal = Decimal("1.15")
    short_sl_atr: float = 2.8
    short_tp1_atr: float = 2.4
    short_tp2_atr: float = 6.5
    short_tp1_frac: Decimal = Decimal("0.30")
    short_trail_act_atr: float = 2.2
    short_trail_dist_atr: float = 2.4
    long_sl_atr: float = 2.4
    long_tp1_atr: float = 1.6
    long_tp2_atr: float = 3.6
    long_tp1_frac: Decimal = Decimal("0.35")
    long_trail_act_atr: float = 1.6
    long_trail_dist_atr: float = 1.8
    cooldown_bars: int = 2

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = SYMBOL,
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        pessimistic_sl_first: bool = False,
        risk_budget: RiskBudget = DEFAULT_TRACK_C_BUDGET,
        execution_guard: Optional[Any] = None,
        exchange_stop_loss: bool = True,
        max_trade_risk: float = 0.10,
        long_lev_cap: Decimal = Decimal("1.15"),
        short_sl_atr: float = 2.8,
        short_tp1_atr: float = 2.4,
        short_tp2_atr: float = 6.5,
        short_tp1_frac: Decimal = Decimal("0.30"),
        short_trail_act_atr: float = 2.2,
        short_trail_dist_atr: float = 2.4,
        long_sl_atr: float = 2.4,
        long_tp1_atr: float = 1.6,
        long_tp2_atr: float = 3.6,
        long_tp1_frac: Decimal = Decimal("0.35"),
        long_trail_act_atr: float = 1.6,
        long_trail_dist_atr: float = 1.8,
        cooldown_bars: int = 2,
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
        self.max_trade_risk = float(max_trade_risk)
        self.long_lev_cap = long_lev_cap
        self.short_sl_atr = float(short_sl_atr)
        self.short_tp1_atr = float(short_tp1_atr)
        self.short_tp2_atr = float(short_tp2_atr)
        self.short_tp1_frac = short_tp1_frac
        self.short_trail_act_atr = float(short_trail_act_atr)
        self.short_trail_dist_atr = float(short_trail_dist_atr)
        self.long_sl_atr = float(long_sl_atr)
        self.long_tp1_atr = float(long_tp1_atr)
        self.long_tp2_atr = float(long_tp2_atr)
        self.long_tp1_frac = long_tp1_frac
        self.long_trail_act_atr = float(long_trail_act_atr)
        self.long_trail_dist_atr = float(long_trail_dist_atr)
        self.cooldown_bars = int(cooldown_bars)
        self._best_favorable: Optional[Decimal] = None

    def _in_cooldown(self, bar: Bar) -> bool:
        if self._last_exit_bar_ts is None or self.cooldown_bars <= 0:
            return False
        elapsed_bars = (bar.ts - self._last_exit_bar_ts) // TF_MS[self.exec_timeframe]
        return elapsed_bars < self.cooldown_bars

    def _reset_position_state(self) -> None:
        super()._reset_position_state()
        self._best_favorable = None

    def _calc_target_leverage(
        self,
        conviction_score: float,
        stop_dist_pct: float,
        cap_override: Optional[Decimal] = None,
    ) -> Decimal:
        max_lev = float(self.risk_budget.max_leverage)
        if cap_override is not None:
            max_lev = min(max_lev, float(cap_override))
        if max_lev <= 1.05:
            return self.risk_budget.min_leverage
        min_lev = float(self.risk_budget.min_leverage)
        t_conv = max(0.0, min(1.0, (conviction_score - 1.0) / 1.5))
        conv_lev = min_lev + (max_lev - min_lev) * t_conv
        risk_cap_lev = self.max_trade_risk / max(stop_dist_pct, 1e-4)
        eff = max(min_lev, min(max_lev, min(conv_lev, risk_cap_lev)))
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
        e20_4 = (t4.get("trend") or {}).get("ema20")
        e50_4 = (t4.get("trend") or {}).get("ema50")
        e20_1 = (t1.get("trend") or {}).get("ema20")
        e50_1 = (t1.get("trend") or {}).get("ema50")

        if (
            atr30 is None
            or atr30 <= 0
            or rsi30 is None
            or ema20_30 is None
            or bbz30 is None
            or e20_4 is None
            or e50_4 is None
        ):
            return None

        close_f = float(bar.close)
        open_f = float(bar.open)
        high_f = float(bar.high)
        low_f = float(bar.low)
        if close_f <= 0:
            return None

        atr_f = float(atr30)
        rng = max(high_f - low_f, 1e-9)
        up_wick = (high_f - max(open_f, close_f)) / rng
        kcz30 = (close_f - float(ema20_30)) / atr_f
        et_hr = to_et_datetime(bar.ts).hour

        bars30 = snap.bars("30m", limit=26)
        if len(bars30) < 25:
            return None
        prev_lo24 = min(float(b.low) for b in bars30[-25:-1])

        is_4h_bear = float(e20_4) < float(e50_4)
        is_4h_bull = float(e20_4) > float(e50_4)
        is_1h_bear = e20_1 is not None and e50_1 is not None and float(e20_1) < float(e50_1)

        # --- SHORT: S1 (US Overextension Snapback) + S2 (Failed Sweep-Low Dead-Cat Trap) ---
        short_triggers: List[str] = []
        short_score = 1.0

        if (
            (10 <= et_hr < 18)
            and (bbz30 > 1.35 or kcz30 > 1.35 or rsi30 > 62.0)
            and (close_f < open_f or up_wick >= 0.30)
        ):
            short_triggers.append("us_overext_snapback_short")
            short_score += 0.50

        if (
            is_4h_bear
            and low_f < prev_lo24
            and close_f > prev_lo24
            and close_f > open_f
            and (close_f - open_f) <= 1.4 * atr_f
            and close_f < float(ema20_30)
        ):
            short_triggers.append("sweep_low_deadcat_trap")
            short_score += 0.75

        if short_triggers:
            if is_4h_bear and is_1h_bear:
                short_score += 0.50
                short_triggers.append("htf_bear_aligned")

            prec = self._precision(ctx)
            tick = prec.price_tick
            eq = ctx.equity()
            atr_dec = Decimal(str(atr_f))

            hard_sl = _q(bar.close + Decimal(str(self.short_sl_atr)) * atr_dec, tick)
            stop_dist_pct = float(hard_sl - bar.close) / close_f
            target_lev = self._calc_target_leverage(short_score, stop_dist_pct)

            tp1 = _q(bar.close - Decimal(str(self.short_tp1_atr)) * atr_dec, tick)
            tp2 = _q(bar.close - Decimal(str(self.short_tp2_atr)) * atr_dec, tick)
            if tp1 > ZERO and tp2 > ZERO:
                sizing = compute_dynamic_sizing(
                    side=Side.SELL,
                    ref_entry=bar.close,
                    hard_sl=hard_sl,
                    equity=eq,
                    precision=prec,
                    target_leverage=target_lev,
                    conviction_score=short_score,
                    conviction_reasons=short_triggers,
                    global_account_ratio=None,
                    budget=self.risk_budget,
                )
                if sizing.accepted:
                    return _EntryPlan(
                        side=Side.SELL,
                        hard_sl=hard_sl,
                        tp1_price=tp1,
                        tp2_price=tp2,
                        tp1_frac=self.short_tp1_frac,
                        sizing=sizing,
                        equity_before=eq,
                        meta={
                            "entry_atr": atr_f,
                            "mode": "short_snapback",
                            "trail_act_atr_mult": self.short_trail_act_atr,
                            "trail_dist_atr_mult": self.short_trail_dist_atr,
                        },
                    )

        # --- LONG: Capped Anti-Waterfall Oversold Dip Snapback ---
        if is_4h_bull and rsi30 < 40.0 and close_f > open_f:
            long_triggers = ["4h_bull_oversold_snapback"]
            long_score = 1.0 + (0.50 if (rsi30 < 34.0 or bbz30 < -1.2) else 0.0)

            prec = self._precision(ctx)
            tick = prec.price_tick
            eq = ctx.equity()
            atr_dec = Decimal(str(atr_f))

            hard_sl = _q(bar.close - Decimal(str(self.long_sl_atr)) * atr_dec, tick)
            if hard_sl > ZERO:
                stop_dist_pct = float(bar.close - hard_sl) / close_f
                target_lev = self._calc_target_leverage(
                    long_score, stop_dist_pct, cap_override=self.long_lev_cap
                )
                tp1 = _q(bar.close + Decimal(str(self.long_tp1_atr)) * atr_dec, tick)
                tp2 = _q(bar.close + Decimal(str(self.long_tp2_atr)) * atr_dec, tick)

                sizing = compute_dynamic_sizing(
                    side=Side.BUY,
                    ref_entry=bar.close,
                    hard_sl=hard_sl,
                    equity=eq,
                    precision=prec,
                    target_leverage=target_lev,
                    conviction_score=long_score,
                    conviction_reasons=long_triggers,
                    global_account_ratio=None,
                    budget=self.risk_budget,
                )
                if sizing.accepted:
                    return _EntryPlan(
                        side=Side.BUY,
                        hard_sl=hard_sl,
                        tp1_price=tp1,
                        tp2_price=tp2,
                        tp1_frac=self.long_tp1_frac,
                        sizing=sizing,
                        equity_before=eq,
                        meta={
                            "entry_atr": atr_f,
                            "mode": "long_fast_mr",
                            "trail_act_atr_mult": self.long_trail_act_atr,
                            "trail_dist_atr_mult": self.long_trail_dist_atr,
                        },
                    )

        return None

    def manage_position(
        self,
        ctx: BacktestContext,
        bar: Bar,
        snap: CausalSnapshot,
        side: Side,
        qty: Decimal,
    ) -> Optional[Tuple[str, str, Optional[_EntryPlan]]]:
        if self.entry_price is None or self.entry_ts is None or self.hard_sl is None:
            return None

        entry_atr = Decimal(str(self.pos_meta.get("entry_atr") or 0.0))
        if entry_atr <= ZERO:
            return None

        trail_act = Decimal(str(self.pos_meta.get("trail_act_atr_mult") or self.short_trail_act_atr))
        trail_dist = Decimal(str(self.pos_meta.get("trail_dist_atr_mult") or self.short_trail_dist_atr))
        tick = self._precision(ctx).price_tick

        if side is Side.BUY:
            if self._best_favorable is None or bar.high > self._best_favorable:
                self._best_favorable = bar.high
            if self._best_favorable - self.entry_price >= trail_act * entry_atr:
                new_sl = _q(self._best_favorable - trail_dist * entry_atr, tick)
                if new_sl > self.hard_sl and new_sl < bar.close:
                    self.hard_sl = new_sl
        else:
            if self._best_favorable is None or bar.low < self._best_favorable:
                self._best_favorable = bar.low
            if self.entry_price - self._best_favorable >= trail_act * entry_atr:
                new_sl = _q(self._best_favorable + trail_dist * entry_atr, tick)
                if new_sl < self.hard_sl and new_sl > bar.close:
                    self.hard_sl = new_sl

        return None


__all__ = ["TrackC_SnapbackRev_30m", "DEFAULT_TRACK_C_BUDGET"]
