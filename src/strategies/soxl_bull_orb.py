# -*- coding: utf-8 -*-
"""v4.3 SOXL Bull US Cash Session Opening Range Breakout Strategy (BMOM_B2).

Strictly long-only (``Side.BUY``) 1h execution strategy with built-in US Cash
Session gate and P0-1 24x7 perpetual timestamp alignment:
- On TwelveData US-cash-aligned 1h bars (opening at ``:30`` ET), uses the
  closed ``09:30-10:30 ET`` 1h opening range bar (bit-exact parity with
  2021-2026 Validation & Holdout).
- On Binance 24x7 perpetuals (1h bars opening at ``:00`` ET), assembles the
  exact ``09:30-10:30 ET`` Opening Range from the two closed ``30m`` bars
  (``09:30-10:00 ET`` and ``10:00-10:30 ET``) so pre-market ``09:00-09:30 ET``
  price action NEVER contaminates the Opening Range.
- Frozen ``FastFund`` parameters (``max_hold_bars=12``, ``tp1_r_mult=1.10``,
  ``tp2_atr_mult=3.60``, ``trail_act_atr_mult=1.40``, ``trail_dist_atr_mult=1.30``)
  to minimize overnight 8h perpetual funding drag while maintaining high win rate
  and near-zero return correlation with ``RBOT``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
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
from strategies.btc_perp_strategies import PositionAction
from strategies.soxl_data import SYMBOL, TF_MS, CausalMarketFeed, CausalSnapshot

__all__ = [
    "MarketSessionGate",
    "BMOM_B2_BUDGET",
    "BMOM_B2_Session_ORB_1h",
]


def _q(val: Decimal, tick: Decimal) -> Decimal:
    return quantize_to_step(val, tick)


@dataclass(frozen=True)
class MarketSessionGate:
    """Causal US-equity & 24/7-perp aware market session gate.

    Modes:
      - ``standard``: blocks thin weekend liquidity (Sat all day, Sun < 20:00 ET)
        and US after-hours lag window (16:00-20:00 ET).
      - ``us_cash_only``: strictly permits new entries ONLY during US Cash Session
        (Mon-Fri, 09:30-16:00 ET; entry sub-window default 10:00-15:00 ET).
        Pre-market, post-market, and weekends are strictly forbidden.
    """

    mode: str = "us_cash_only"  # "standard" | "us_cash_only"
    cash_entry_start_min: int = 10 * 60       # 10:00 ET (10:30 on TwelveData; 10:00..14:00 on Binance)
    cash_entry_end_min: int = 15 * 60         # 15:00 ET (before final-hour chop)

    def is_weekend_et(self, ts_ms: int) -> bool:
        dt_et = to_et_datetime(ts_ms)
        if dt_et.weekday() == 5:  # Saturday
            return True
        if dt_et.weekday() == 6 and dt_et.hour < 20:  # Sunday before 20:00 ET
            return True
        return False

    def is_us_after_hours(self, ts_ms: int) -> bool:
        dt_et = to_et_datetime(ts_ms)
        hm = dt_et.hour * 60 + dt_et.minute
        return 16 * 60 <= hm < 20 * 60

    def allow_entry(
        self,
        ts_ms: int,
        *,
        tf_ms: int = 3_600_000,
        asset_profile: Optional[Any] = None,
    ) -> bool:
        if self.mode == "us_cash_only":
            dt_open = to_et_datetime(ts_ms)
            if dt_open.weekday() >= 5:
                return False
            hm_open = dt_open.hour * 60 + dt_open.minute
            return self.cash_entry_start_min <= hm_open < self.cash_entry_end_min

        if asset_profile is not None and getattr(asset_profile, "is_24x7", False):
            return True
        if self.is_weekend_et(ts_ms):
            return False
        if self.is_us_after_hours(ts_ms):
            return False
        return True


BMOM_B2_BUDGET = replace(
    SMALL_CAP_AGGRESSIVE_BUDGET,
    min_leverage=Decimal("0.80"),
    tier2_leverage=Decimal("1.20"),
    tier3_leverage=Decimal("1.45"),
    max_leverage=Decimal("1.60"),
)


class BMOM_B2_Session_ORB_1h(SOXLBaseStrategy):
    """US Cash Session Opening Range Breakout / Hold Long (1h, FastFund v4.3).

    Strictly trades during US Cash Session (09:30-16:00 ET); pre-market, post-market,
    and weekends are strictly forbidden. Captures institutional cash-session continuation
    above the exact ``09:30-10:30 ET`` Opening Range High with tight time-based exit to
    minimize overnight 8h perpetual funding drag.
    """

    exec_timeframe: str = "1h"
    _last_orb_date: Optional[date] = None

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = SYMBOL,
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        pessimistic_sl_first: bool = True,
        risk_budget: RiskBudget = BMOM_B2_BUDGET,
        execution_guard: Optional[Any] = None,
        exchange_stop_loss: bool = False,
        asset_profile: Optional[Any] = None,
        # Frozen FastFund v4.3 parameters
        min_or_atr: float = 0.25,
        max_or_atr: float = 2.40,
        sl_atr_min: float = 1.35,
        sl_atr_max: float = 2.15,
        tp1_r_mult: float = 1.10,
        tp1_frac: Decimal = Decimal("0.50"),
        tp2_atr_mult: float = 3.60,
        trail_act_atr_mult: float = 1.40,
        trail_dist_atr_mult: float = 1.30,
        max_hold_bars: int = 12,
        rsi4_min: float = 44.0,
        rsi4_max: float = 82.0,
        max_trade_risk: float = 0.035,
        require_4h_ema_bull: bool = True,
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
            asset_profile=asset_profile,
        )
        self.session_gate = MarketSessionGate(
            mode="us_cash_only",
            cash_entry_start_min=10 * 60,
            cash_entry_end_min=15 * 60,
        )
        self.min_or_atr = float(min_or_atr)
        self.max_or_atr = float(max_or_atr)
        self.sl_atr_min = float(sl_atr_min)
        self.sl_atr_max = float(sl_atr_max)
        self.tp1_r_mult = float(tp1_r_mult)
        self.tp1_frac_val = Decimal(str(tp1_frac))
        self.tp2_atr_mult = float(tp2_atr_mult)
        self.trail_act_atr_mult = float(trail_act_atr_mult)
        self.trail_dist_atr_mult = float(trail_dist_atr_mult)
        self.max_hold_bars = int(max_hold_bars)
        self.rsi4_min = float(rsi4_min)
        self.rsi4_max = float(rsi4_max)
        self.max_trade_risk = float(max_trade_risk)
        self.require_4h_ema_bull = bool(require_4h_ema_bull)
        self._peak_price: Optional[Decimal] = None
        self._bars_in_pos: int = 0
        self._last_orb_date: Optional[date] = None

    def _reset_position_state(self) -> None:
        super()._reset_position_state()
        self._peak_price = None
        self._bars_in_pos = 0

    def _calc_target_leverage(self, score: float, stop_dist_pct: float) -> Decimal:
        min_lev = float(self.risk_budget.min_leverage)
        max_lev = float(self.risk_budget.max_leverage)
        t_conv = max(0.0, min(1.0, (score - 1.0) / 1.5))
        conv_lev = min_lev + (max_lev - min_lev) * t_conv
        risk_cap_lev = self.max_trade_risk / max(stop_dist_pct, 1e-4)
        eff = max(0.50, min(max_lev, min(conv_lev, risk_cap_lev)))
        return Decimal(f"{eff:.2f}")

    @staticmethod
    def _extract_opening_range(
        bar: Bar,
        bars1: List[Bar],
        snap: CausalSnapshot,
        today_et: date,
    ) -> Optional[Tuple[float, float, str]]:
        """Extract exact causal 09:30-10:30 ET Opening Range ``(or_high, or_low, source)``.

        P0-1 alignment:
        - When 1h bars are ``:30``-aligned (TwelveData US cash session), uses the
          closed ``09:30 ET`` 1h bar strictly before ``bar``.
        - When 1h bars are ``:00``-aligned (Binance 24x7 perpetuals), assembles the
          exact ``09:30-10:30 ET`` range from the two closed ``30m`` bars opening
          at ``09:30 ET`` and ``10:00 ET`` (strictly closed at or before ``bar.ts + 1h``).
          Falls back to ``09:00 ET`` 1h bar only if ``30m`` bars are unavailable in ``snap``.
        """
        dt_bar = to_et_datetime(bar.ts)
        decision_ts = bar.ts + TF_MS["1h"]

        # Case A: TwelveData / US-cash-aligned 1h bars (open at :30 ET)
        if dt_bar.minute == 30:
            open_1h: List[Bar] = []
            for b in bars1[:-1]:
                b_et = to_et_datetime(b.ts)
                if b_et.date() == today_et and b_et.hour == 9 and b_et.minute == 30:
                    open_1h.append(b)
            if open_1h:
                return (
                    max(float(b.high) for b in open_1h),
                    min(float(b.low) for b in open_1h),
                    "1h_0930_et",
                )
            return None

        # Case B: Binance 24x7 :00-aligned 1h bars -> assemble exact 09:30-10:30 ET from 30m bars
        try:
            bars30 = snap.bars("30m", limit=32)
        except Exception:
            bars30 = []
        if bars30:
            or_30m: List[Bar] = []
            for b in bars30:
                if b.ts + TF_MS["30m"] > decision_ts:
                    continue
                b_et = to_et_datetime(b.ts)
                if b_et.date() != today_et:
                    continue
                hm = b_et.hour * 60 + b_et.minute
                if hm in (9 * 60 + 30, 10 * 60):
                    or_30m.append(b)
            if len(or_30m) == 2:
                return (
                    max(float(b.high) for b in or_30m),
                    min(float(b.low) for b in or_30m),
                    "30m_0930_1030_et",
                )
            # If 30m feed is present for today, fail closed rather than mixing 09:00-09:30 pre-market
            has_today_30m = any(to_et_datetime(b.ts).date() == today_et for b in bars30)
            if has_today_30m:
                return None

        # Fallback only if 30m timeframe is completely absent from feed
        open_1h_fb: List[Bar] = []
        for b in bars1[:-1]:
            b_et = to_et_datetime(b.ts)
            if b_et.date() == today_et and b_et.hour == 9:
                open_1h_fb.append(b)
        if open_1h_fb:
            return (
                max(float(b.high) for b in open_1h_fb),
                min(float(b.low) for b in open_1h_fb),
                "1h_0900_fallback",
            )
        return None

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        if not self.session_gate.allow_entry(
            bar.ts, tf_ms=TF_MS[self.exec_timeframe], asset_profile=self.asset_profile
        ):
            return None

        dt_et = to_et_datetime(bar.ts)
        today_et = dt_et.date()
        if self._last_orb_date == today_et:
            return None  # Max 1 ORB trade per US cash session

        t1 = snap.technicals("1h", groups=["trend", "momentum", "volatility", "volume"])
        t4 = snap.technicals("4h", groups=["trend", "momentum"])
        bars1 = snap.bars("1h", limit=16)
        if not t1 or not t4 or len(bars1) < 6:
            return None

        atr_1h = (t1.get("volatility") or {}).get("atr14")
        e20_1 = (t1.get("trend") or {}).get("ema20")
        e50_1 = (t1.get("trend") or {}).get("ema50")
        vol_ratio = ((t1.get("volume") or {}).get("vol20") or {}).get("ratio") or 1.0

        tr4 = t4.get("trend") or {}
        mom4 = t4.get("momentum") or {}
        e20_4 = tr4.get("ema20")
        e50_4 = tr4.get("ema50")
        rsi4 = mom4.get("rsi14")
        macd4_hist = (mom4.get("macd") or {}).get("hist")

        if (
            atr_1h is None
            or atr_1h <= 0
            or e20_1 is None
            or e50_1 is None
            or e20_4 is None
            or e50_4 is None
            or rsi4 is None
        ):
            return None

        close_f = float(bar.close)
        open_f = float(bar.open)
        high_f = float(bar.high)
        low_f = float(bar.low)
        atr_f = float(atr_1h)
        if close_f <= 0 or abs(close_f - open_f) > 2.4 * atr_f:
            return None

        if self.require_4h_ema_bull and not (float(e20_4) > float(e50_4)):
            return None
        if not (self.rsi4_min <= float(rsi4) <= self.rsi4_max):
            return None
        if close_f < float(e20_1):
            return None

        or_res = self._extract_opening_range(bar, bars1, snap, today_et)
        if or_res is None:
            return None
        or_high, or_low, or_source = or_res
        or_width = or_high - or_low
        if not (self.min_or_atr * atr_f <= or_width <= self.max_or_atr * atr_f):
            return None

        # Prior bar must not have already broken far above OR high (fresh ORB or first hold)
        prev_bar = bars1[-2]
        if float(prev_bar.close) > or_high + 0.65 * atr_f:
            return None

        # Breakout & hold confirmation
        rng = max(high_f - low_f, 1e-9)
        close_pos = (close_f - low_f) / rng
        if not (
            close_f > or_high
            and close_f > open_f
            and close_pos >= 0.52
            and (close_f - or_high) <= 1.35 * atr_f
        ):
            return None

        # Structural SL anchored near OR low, clamped to [sl_atr_min, sl_atr_max] * atr_1h
        raw_sl_dist = max(close_f - (or_low - 0.15 * atr_f), self.sl_atr_min * atr_f)
        sl_dist = min(raw_sl_dist, self.sl_atr_max * atr_f)
        if (sl_dist / close_f) > 0.085:
            return None

        score = 1.20
        reasons = ["bmom_b2_session_orb", "us_cash_session", f"or_src:{or_source}"]
        if float(e20_1) > float(e50_1):
            score += 0.25
            reasons.append("1h_ema_bull")
        if macd4_hist is not None and float(macd4_hist) > 0:
            score += 0.25
            reasons.append("4h_macd_bull")
        if vol_ratio >= 1.10:
            score += 0.20
            reasons.append("session_vol_confirm")

        prec = self._precision(ctx)
        tick = prec.price_tick
        eq = ctx.equity()
        sl_dist_dec = Decimal(str(sl_dist))
        atr_dec = Decimal(str(atr_f))

        hard_sl = _q(bar.close - sl_dist_dec, tick)
        risk_dec = bar.close - hard_sl
        if risk_dec <= ZERO:
            return None
        tp1 = _q(bar.close + Decimal(str(self.tp1_r_mult)) * risk_dec, tick)
        tp2 = _q(bar.close + Decimal(str(self.tp2_atr_mult)) * atr_dec, tick)

        stop_dist_pct = float(risk_dec) / close_f
        target_lev = self._calc_target_leverage(score, stop_dist_pct)
        eff_budget = self.risk_budget
        if target_lev < eff_budget.min_leverage:
            eff_budget = replace(eff_budget, min_leverage=target_lev)

        sizing = compute_dynamic_sizing(
            side=Side.BUY,
            ref_entry=bar.close,
            hard_sl=hard_sl,
            equity=eq,
            precision=prec,
            target_leverage=target_lev,
            conviction_score=score,
            conviction_reasons=reasons,
            global_account_ratio=None,
            budget=eff_budget,
        )
        if not sizing.accepted:
            return None

        self._last_orb_date = today_et
        return _EntryPlan(
            side=Side.BUY,
            hard_sl=hard_sl,
            tp1_price=tp1,
            tp2_price=tp2,
            tp1_frac=self.tp1_frac_val,
            sizing=sizing,
            equity_before=eq,
            meta={
                "entry_atr": atr_f,
                "or_high": or_high,
                "or_low": or_low,
                "or_source": or_source,
                "mode": "bmom_b2_session_orb_1h",
                "trail_act_atr_mult": str(self.trail_act_atr_mult),
                "trail_dist_atr_mult": str(self.trail_dist_atr_mult),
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
        self._bars_in_pos += 1
        tick = self._precision(ctx).price_tick

        if self._peak_price is None or bar.high > self._peak_price:
            self._peak_price = bar.high

        entry_atr = Decimal(str(self.pos_meta.get("entry_atr") or 0.0))
        if entry_atr > ZERO:
            if self._peak_price - self.entry_price >= Decimal(str(self.trail_act_atr_mult)) * entry_atr:
                new_sl = _q(
                    self._peak_price - Decimal(str(self.trail_dist_atr_mult)) * entry_atr,
                    tick,
                )
                if new_sl > self.hard_sl and new_sl < bar.close:
                    self.hard_sl = new_sl

            # Low overnight funding drag: cap hold duration when trade hasn't broken out to runner
            if self._bars_in_pos >= self.max_hold_bars:
                if not self.tp1_done or (bar.close - self.entry_price) < Decimal("1.2") * entry_atr:
                    return ("close", "orb_time_exit_funding_cap", None)

        return None

    def evaluate_open_position(
        self,
        ctx: Any,
        bar: Bar,
        snap: CausalSnapshot,
        pos: Any,
    ) -> PositionAction:
        """Stateless live/shadow open-position lifecycle evaluator (P0-2 parity).

        Mirrors ``manage_position()``'s ``orb_time_exit_funding_cap`` (12h funding
        time-exit when TP1 has not been achieved or unrealized gain < 1.2 * ATR)
        while preserving native exchange/runner ATR trailing stops for runners.
        """
        side_raw = str(getattr(pos, "side", "") or "").strip().lower()
        qty_raw = getattr(pos, "qty", None)
        if side_raw != "long" and not (qty_raw is not None and Decimal(str(qty_raw)) > ZERO):
            return PositionAction(action="HOLD", reason="flat_or_non_long")

        entry_px = Decimal(str(getattr(pos, "entry_price", ZERO) or ZERO))
        if entry_px <= ZERO:
            return PositionAction(action="HOLD", reason="missing_entry_price")

        opened_ts = int(
            getattr(pos, "opened_ts_ms", 0)
            or getattr(pos, "entry_ts_ms", 0)
            or getattr(pos, "updated_ts_ms", 0)
            or 0
        )
        if opened_ts <= 0:
            return PositionAction(action="HOLD", reason="missing_opened_ts")

        tf_ms = TF_MS[self.exec_timeframe]
        bars_1h = snap.bars("1h", limit=max(self.max_hold_bars + 8, 32)) or []
        bars_since_entry = [
            b for b in bars_1h if (b.ts + tf_ms) > opened_ts and b.ts <= bar.ts
        ]
        if bars_since_entry:
            bars_in_pos = len(bars_since_entry)
        else:
            elapsed_ms = (bar.ts + tf_ms) - opened_ts
            bars_in_pos = max(0, int((elapsed_ms + 300_000) // tf_ms))

        if bars_in_pos < self.max_hold_bars:
            return PositionAction(
                action="HOLD",
                reason="hold_within_funding_cap",
                meta={"bars_in_pos": bars_in_pos, "max_hold_bars": self.max_hold_bars},
            )

        # P1-07: Prefer persisted entry_atr (restart-safe) before falling back to live 1h ATR14
        atr_dec: Optional[Decimal] = None
        persisted_atr_raw = getattr(pos, "entry_atr", None)
        if persisted_atr_raw is not None:
            try:
                _cand_atr = Decimal(str(persisted_atr_raw))
                if _cand_atr > ZERO:
                    atr_dec = _cand_atr
            except (ValueError, TypeError, ArithmeticError):
                atr_dec = None
        if atr_dec is None:
            try:
                t1 = snap.technicals("1h", groups=["volatility"])
                atr_1h = (t1.get("volatility") or {}).get("atr14") if t1 else None
                if atr_1h is not None and float(atr_1h) > 0:
                    atr_dec = Decimal(str(float(atr_1h)))
            except (ValueError, TypeError, ArithmeticError):
                atr_dec = None

        hard_sl_raw = getattr(pos, "hard_sl", None)
        hard_sl = Decimal(str(hard_sl_raw)) if hard_sl_raw is not None else None
        if atr_dec is None and hard_sl is not None and entry_px > hard_sl:
            atr_dec = (entry_px - hard_sl) / Decimal(str(max(self.sl_atr_min, 1e-6)))
        if atr_dec is None or atr_dec <= ZERO:
            return PositionAction(action="HOLD", reason="missing_atr_1h")

        # Determine whether TP1 was reached since entry
        explicit_tp1_done = getattr(pos, "tp1_done", None)
        if explicit_tp1_done is not None:
            tp1_done = bool(explicit_tp1_done)
        else:
            tp1_raw = getattr(pos, "tp1_price", None)
            tp1_price = Decimal(str(tp1_raw)) if tp1_raw is not None else None
            if (tp1_price is None or tp1_price <= ZERO) and hard_sl is not None and entry_px > hard_sl:
                tp1_price = entry_px + Decimal(str(self.tp1_r_mult)) * (entry_px - hard_sl)
            peak_candidates = [entry_px, bar.high] + [b.high for b in bars_since_entry]
            persisted_peak_raw = getattr(pos, "peak_favorable_price", None)
            if persisted_peak_raw is not None:
                try:
                    _p = Decimal(str(persisted_peak_raw))
                    if _p > ZERO:
                        peak_candidates.append(_p)
                except (ValueError, TypeError, ArithmeticError):
                    _p = None
            peak_px = max(peak_candidates)
            tp1_done = bool(tp1_price is not None and tp1_price > ZERO and peak_px >= tp1_price)

        if (not tp1_done) or (bar.close - entry_px) < Decimal("1.2") * atr_dec:
            return PositionAction(
                action="EXIT",
                reason="orb_time_exit_funding_cap",
                meta={
                    "bars_in_pos": bars_in_pos,
                    "tp1_done": tp1_done,
                    "atr_1h": str(atr_dec),
                },
            )
        return PositionAction(
            action="HOLD",
            reason="hold_orb_runner_above_tp1",
            meta={"bars_in_pos": bars_in_pos, "tp1_done": tp1_done},
        )
