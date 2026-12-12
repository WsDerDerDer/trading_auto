# -*- coding: utf-8 -*-
"""M2: Three distinct two-way SOXL/USDT:USDT strategy paradigms."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence, Tuple

from exbacktest.engine import BacktestContext
from exbacktest.models import Bar
from exexec.exchanges.common import quantize_to_step
from exexec.models import ZERO, Side

from .soxl_common import (
    SMALL_CAP_AGGRESSIVE_BUDGET,
    RangeStrategy,
    RiskBudget,
    SOXLBaseStrategy,
    PositionAction,
    _EntryPlan,
    compute_dynamic_sizing,
)
from .soxl_data import SYMBOL, CausalMarketFeed, CausalSnapshot


def _safe_short_tp_floor(entry_price: Decimal, price_tick: Decimal) -> Decimal:
    """Relative short TP floor compatible with micro-priced coins and non-10^k ticks (P1-3)."""
    tick = price_tick if price_tick > ZERO else Decimal("0.01")
    rel = quantize_to_step(entry_price * Decimal("0.01"), tick)
    return max(tick, rel)


def _q(val: Decimal, tick: Decimal) -> Decimal:
    return quantize_to_step(val, tick)


def _is_weekend_utc(ts_ms: int) -> bool:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).weekday() >= 5


def _is_blocked_session(ts_ms: int, *, asset_profile: Optional[Any] = None) -> bool:
    """Block weekend thin-liquidity drift and us_after (16:00-20:00 ET) high-volatility lag.

    For 24/7 continuous assets (AssetProfile.is_24x7), session blocking is bypassed.
    """
    if asset_profile is not None and getattr(asset_profile, "is_24x7", False):
        return False
    if _is_weekend_utc(ts_ms):
        return True
    from exbot.guards import to_et_datetime

    dt_et = to_et_datetime(ts_ms)
    hm = dt_et.hour * 60 + dt_et.minute
    if dt_et.weekday() == 5:
        return True
    if dt_et.weekday() == 6 and hm < 20 * 60:
        return True
    return 16 * 60 <= hm < 20 * 60


def _macro_constraints(
    macro_regime: Optional[str],
) -> Tuple[bool, bool, Optional[Decimal], Optional[Decimal]]:
    """Map macro_regime to (allow_long, allow_short, long_lev_cap, short_lev_cap)."""
    mr = macro_regime.lower().strip() if macro_regime else None
    if mr in ("risk_off_systemic", "liquidity_squeeze"):
        return False, True, Decimal("1.00"), Decimal("1.75")
    if mr in ("rate_shock", "risk_off_broad", "risk_off_mild"):
        return True, True, Decimal("1.00"), None
    if mr == "risk_on":
        return True, True, None, Decimal("1.00")
    return True, True, None, None


def _collect_sr_levels(
    tech_4h: Optional[Dict[str, Any]],
    tech_1h: Optional[Dict[str, Any]],
) -> Tuple[List[float], List[float], Optional[float], Optional[float], Optional[float]]:
    """Extract causal support levels, resistance levels, POC, VAH, VAL."""
    supports: List[float] = []
    resistances: List[float] = []
    poc: Optional[float] = None
    vah: Optional[float] = None
    val: Optional[float] = None

    for t in (tech_4h, tech_1h):
        if not t:
            continue
        lvl = t.get("levels") or {}
        sr = lvl.get("sr_zones") or {}
        for item in sr.get("support") or []:
            p = item.get("price")
            if p is not None:
                supports.append(float(p))
        for item in sr.get("resistance") or []:
            p = item.get("price")
            if p is not None:
                resistances.append(float(p))
        pd_lvl = lvl.get("prev_day") or {}
        if pd_lvl.get("low") is not None:
            supports.append(float(pd_lvl["low"]))
        if pd_lvl.get("high") is not None:
            resistances.append(float(pd_lvl["high"]))
        sw = lvl.get("swing50") or {}
        if sw.get("low") is not None:
            supports.append(float(sw["low"]))
        if sw.get("high") is not None:
            resistances.append(float(sw["high"]))

    for t in (tech_4h, tech_1h):
        if not t:
            continue
        prof = (t.get("volume") or {}).get("profile") or {}
        if poc is None and prof.get("poc_price") is not None:
            poc = float(prof["poc_price"])
        if vah is None and prof.get("vah") is not None:
            vah = float(prof["vah"])
            resistances.append(vah)
        if val is None and prof.get("val") is not None:
            val = float(prof["val"])
            supports.append(val)

    return supports, resistances, poc, vah, val


def _nearest_below(levels: Sequence[float], price: float, max_dist: float) -> Optional[float]:
    cands = [lv for lv in levels if lv <= price and (price - lv) <= max_dist]
    return max(cands) if cands else None


def _nearest_above(levels: Sequence[float], price: float, max_dist: float) -> Optional[float]:
    cands = [lv for lv in levels if lv >= price and (lv - price) <= max_dist]
    return min(cands) if cands else None


@dataclass(frozen=True)
class SRZone:
    """Clustered multi-timeframe support/resistance zone with confluence weight."""

    price: float
    score: float
    is_htf: bool
    sources: Tuple[str, ...]


def _cluster_weighted_levels(
    raw_items: Sequence[Tuple[float, float, bool, str]],
    cluster_tol: float,
) -> List[SRZone]:
    """Cluster nearby S/R candidates within ``cluster_tol`` into weighted SRZones."""
    if not raw_items:
        return []
    sorted_items = sorted(raw_items, key=lambda x: x[0])
    clusters: List[List[Tuple[float, float, bool, str]]] = []
    for item in sorted_items:
        if not clusters or (item[0] - clusters[-1][-1][0]) > cluster_tol:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    zones: List[SRZone] = []
    for grp in clusters:
        total_w = sum(x[1] for x in grp)
        if total_w <= 0:
            continue
        w_price = sum(x[0] * x[1] for x in grp) / total_w
        is_htf = any(x[2] for x in grp)
        sources = tuple(dict.fromkeys(x[3] for x in grp))
        zones.append(SRZone(price=w_price, score=total_w, is_htf=is_htf, sources=sources))
    return zones


def collect_sr_zones(
    tech_4h: Optional[Dict[str, Any]],
    tech_1h: Optional[Dict[str, Any]],
    *,
    cluster_tol: float,
) -> Tuple[List[SRZone], List[SRZone], Optional[float], Optional[float], Optional[float]]:
    """Extract and cluster weighted 4h/1h S/R zones, POC, VAH, VAL."""
    raw_sup: List[Tuple[float, float, bool, str]] = []
    raw_res: List[Tuple[float, float, bool, str]] = []
    poc: Optional[float] = None
    vah: Optional[float] = None
    val: Optional[float] = None

    for tf_tag, is_htf, t in (("4h", True, tech_4h), ("1h", False, tech_1h)):
        if not t:
            continue
        w_sr = 2.0 if is_htf else 1.0
        w_pd = 1.8 if is_htf else 1.2
        w_sw = 2.0 if is_htf else 1.0
        w_vp = 2.2 if is_htf else 1.0

        lvl = t.get("levels") or {}
        sr = lvl.get("sr_zones") or {}
        for item in sr.get("support") or []:
            p = item.get("price")
            if p is not None:
                raw_sup.append((float(p), w_sr, is_htf, f"{tf_tag}_sr"))
        for item in sr.get("resistance") or []:
            p = item.get("price")
            if p is not None:
                raw_res.append((float(p), w_sr, is_htf, f"{tf_tag}_sr"))

        pd_lvl = lvl.get("prev_day") or {}
        if pd_lvl.get("low") is not None:
            raw_sup.append((float(pd_lvl["low"]), w_pd, is_htf, f"{tf_tag}_prev_day_low"))
        if pd_lvl.get("high") is not None:
            raw_res.append((float(pd_lvl["high"]), w_pd, is_htf, f"{tf_tag}_prev_day_high"))

        sw = lvl.get("swing50") or {}
        if sw.get("low") is not None:
            raw_sup.append((float(sw["low"]), w_sw, is_htf, f"{tf_tag}_swing50_low"))
        if sw.get("high") is not None:
            raw_res.append((float(sw["high"]), w_sw, is_htf, f"{tf_tag}_swing50_high"))

        prof = (t.get("volume") or {}).get("profile") or {}
        if poc is None and prof.get("poc_price") is not None:
            poc = float(prof["poc_price"])
        if vah is None and prof.get("vah") is not None:
            vah = float(prof["vah"])
            raw_res.append((vah, w_vp, is_htf, f"{tf_tag}_vah"))
        if val is None and prof.get("val") is not None:
            val = float(prof["val"])
            raw_sup.append((val, w_vp, is_htf, f"{tf_tag}_val"))

    tol = max(cluster_tol, 1e-6)
    sup_zones = _cluster_weighted_levels(raw_sup, tol)
    res_zones = _cluster_weighted_levels(raw_res, tol)
    return sup_zones, res_zones, poc, vah, val


def select_best_sr_zone(
    zones: Sequence[SRZone],
    price: float,
    *,
    direction: str,  # "below" | "above"
    max_dist: float,
    min_score: float = 1.0,
    recent_bars: Sequence[Bar] = (),
    atr: float = 0.0,
    filter_broken: bool = True,
) -> Optional[SRZone]:
    """Select the strongest non-broken S/R zone within ``max_dist`` of ``price``."""
    cands: List[SRZone] = []
    for z in zones:
        if z.score < min_score:
            continue
        if direction == "below":
            if not (z.price <= price and (price - z.price) <= max_dist):
                continue
            if filter_broken and len(recent_bars) >= 2 and atr > 0:
                # Broken if the prior 2 bars both closed decisively below the zone
                if all(float(b.close) < z.price - 0.45 * atr for b in recent_bars[-2:]):
                    continue
        else:
            if not (z.price >= price and (z.price - price) <= max_dist):
                continue
            if filter_broken and len(recent_bars) >= 2 and atr > 0:
                if all(float(b.close) > z.price + 0.45 * atr for b in recent_bars[-2:]):
                    continue
        cands.append(z)

    if not cands:
        return None
    # Pick nearest valid zone to price, breaking ties by confluence score & HTF priority
    return min(
        cands,
        key=lambda z: (abs(price - z.price), -z.score, not z.is_htf),
    )


def confirm_sr_rejection(
    bar: Bar,
    prev_bar: Bar,
    zone_price: float,
    side: Side,
    atr: float,
    *,
    touch_atr_mult: float = 0.55,
) -> Tuple[bool, bool]:
    """Verify touch + candle rejection/reclaim at an S/R zone.

    Returns ``(confirmed, strong_wick)``.
    """
    close_f = float(bar.close)
    open_f = float(bar.open)
    high_f = float(bar.high)
    low_f = float(bar.low)
    prev_low_f = float(prev_bar.low)
    prev_high_f = float(prev_bar.high)
    rng = max(high_f - low_f, 1e-9)

    if side is Side.BUY:
        touched = min(low_f, prev_low_f) <= zone_price + touch_atr_mult * atr
        if not touched or close_f <= zone_price:
            return False, False
        close_pos = (close_f - low_f) / rng
        lower_wick = (min(open_f, close_f) - low_f) / rng
        strong_wick = lower_wick >= 0.35 and close_pos >= 0.55
        bull_reclaim = (close_f > open_f and close_pos >= 0.48) or strong_wick
        return bull_reclaim, strong_wick

    touched = max(high_f, prev_high_f) >= zone_price - touch_atr_mult * atr
    if not touched or close_f >= zone_price:
        return False, False
    close_pos = (high_f - close_f) / rng
    upper_wick = (high_f - max(open_f, close_f)) / rng
    strong_wick = upper_wick >= 0.35 and close_pos >= 0.55
    bear_reject = (close_f < open_f and close_pos >= 0.48) or strong_wick
    return bear_reject, strong_wick


def _derivatives_confluence(
    snap: CausalSnapshot,
    side: Side,
    *,
    tf: str = "1h",
) -> Tuple[float, List[str], Optional[float]]:
    """Compute causal derivatives & funding confluence score bonus and reasons.

    Gracefully degrades when L/S+OI data is unavailable (pre-Nov-7 portion of W4
    or ``enable_derivatives=False``). Per ``docs/lessons.md`` H3,
    ``global_account_ratio`` is used strictly for crowding-brake & capitulation
    diagnostics, never as a standalone directional signal.
    """
    bonus = 0.0
    reasons: List[str] = []

    g_stats = snap.global_account_ratio_stats(tf, lookback=48, min_samples=12)
    g_ratio = g_stats.get("latest") if g_stats else None

    f_stats = snap.funding_stats(lookback=24)
    if f_stats:
        bias = f_stats.get("bias")
        neg_rec = bool(f_stats.get("nonzero_neg_recent"))
        high_pos = bool(f_stats.get("high_pos_recent"))
        if side is Side.BUY and (bias == "bear_crowded" or neg_rec):
            bonus += 0.45
            reasons.append("funding_bear_crowded")
        elif side is Side.SELL and (bias == "bull_crowded" or high_pos):
            bonus += 0.40
            reasons.append("funding_bull_crowded")

    tp_stats = snap.top_position_ratio_stats(tf, lookback=48, min_samples=12)
    if tp_stats and (tp_stats.get("count") or 0) >= 12:
        d1 = tp_stats.get("delta_1")
        d4 = tp_stats.get("delta_4")
        pct = tp_stats.get("pctile")
        if side is Side.BUY and ((d1 is not None and d1 > 0) or (d4 is not None and d4 > 0)):
            bonus += 0.45
            reasons.append("top_pos_rising")
        elif side is Side.SELL and (
            (d1 is not None and d1 < 0)
            or (d4 is not None and d4 < 0)
            or (pct is not None and pct < 35.0)
        ):
            bonus += 0.40
            reasons.append("top_pos_bearish")

    tk_stats = snap.taker_buy_sell_stats(tf, ma_n=4, lookback=48, min_samples=12)
    if tk_stats and (tk_stats.get("count") or 0) >= 12:
        tk_latest = tk_stats.get("latest")
        tk_ma = tk_stats.get("ma")
        if side is Side.BUY and (
            (tk_latest is not None and tk_latest > 1.03)
            or (tk_ma is not None and tk_ma > 1.01)
        ):
            bonus += 0.45
            reasons.append("taker_buy_dominant")
        elif side is Side.SELL and (
            (tk_latest is not None and tk_latest < 0.97)
            or (tk_ma is not None and tk_ma < 0.99)
        ):
            bonus += 0.40
            reasons.append("taker_sell_dominant")

    oi_stats = snap.oi_quote_stats(tf, lookback=48, min_samples=12)
    if oi_stats and (oi_stats.get("count") or 0) >= 12:
        chg4 = oi_stats.get("chg_4_pct")
        if chg4 is not None and chg4 > 0.8:
            bonus += 0.35
            reasons.append("oi_quote_expanding")

    if g_stats and (g_stats.get("count") or 0) >= 12:
        dd_peak = g_stats.get("drawdown_from_peak_pct")
        if side is Side.BUY and dd_peak is not None and dd_peak >= 18.0:
            bonus += 0.30
            reasons.append("retail_capitulation")

    return bonus, reasons, g_ratio


# ---------------------------------------------------------------------------
# Paradigm 1: MTF_SR_Flow_Reversal (1h exec + 4h S/R, Volume Profile, L/S+Funding)
# ---------------------------------------------------------------------------


class MTF_SR_Flow_Reversal(SOXLBaseStrategy):
    """Multi-timeframe structural S/R & Volume Profile two-way fade strategy.

    Executes on ``1h`` bars using clustered ``4h``/``1h`` S/R zones (broken-level
    filtered), Volume Profile POC/VAH/VAL, wick/reclaim confirmation, symmetric
    HTF exhaustion/trend guards, and causal L/S + funding confluence.
    """

    exec_timeframe = "1h"
    macro_regime: Optional[str] = None

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = SYMBOL,
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        pessimistic_sl_first: bool = False,
        risk_budget: RiskBudget = RiskBudget(),
        cooldown_bars: int = 6,
        execution_guard: Optional[Any] = None,
        exchange_stop_loss: bool = False,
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
        self.cooldown_bars = cooldown_bars
        self._prev_rsi_1h: Optional[float] = None
        self._prev_rsi_4h: Optional[float] = None
        self._last_4h_ts: Optional[int] = None
        self._peak_price: Optional[Decimal] = None
        self._trough_price: Optional[Decimal] = None
        self._cached_htf_key: Optional[Tuple[Optional[int], Optional[int], float]] = None
        self._cached_sr_tuple: Optional[
            Tuple[List[SRZone], List[SRZone], Optional[float], Optional[float], Optional[float]]
        ] = None

    def _get_sr_cached(
        self, t4: Dict[str, Any], t1: Dict[str, Any], cluster_tol: float
    ) -> Tuple[List[SRZone], List[SRZone], Optional[float], Optional[float], Optional[float]]:
        key = (t4.get("last_ts"), t1.get("last_ts"), round(cluster_tol, 4))
        if key != self._cached_htf_key or self._cached_sr_tuple is None:
            self._cached_htf_key = key
            self._cached_sr_tuple = collect_sr_zones(t4, t1, cluster_tol=cluster_tol)
        return self._cached_sr_tuple

    def _eval_signal(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        if _is_blocked_session(bar.ts, asset_profile=getattr(self, "asset_profile", None)):
            return None

        t1 = snap.technicals("1h")
        t4 = snap.technicals("4h")
        bars1 = snap.bars("1h", limit=3)
        bars4 = snap.bars("4h", limit=3)
        if not t1 or not t4 or len(bars1) < 2:
            return None

        atr_1h = (t1.get("volatility") or {}).get("atr14")
        tr1 = t1.get("trend") or {}
        e20_1 = tr1.get("ema20")
        mom1 = t1.get("momentum") or {}
        rsi_1h = mom1.get("rsi14")
        macd1_hist = (mom1.get("macd") or {}).get("hist")
        vol20_1h = (t1.get("volume") or {}).get("vol20") or {}

        tr4 = t4.get("trend") or {}
        mom4 = t4.get("momentum") or {}
        vol4 = t4.get("volatility") or {}
        rsi_4h = mom4.get("rsi14")
        macd4_hist = (mom4.get("macd") or {}).get("hist")
        bb4 = vol4.get("bollinger20") or {}
        pct_b4 = bb4.get("pct_b")
        atr_4h = vol4.get("atr14") or 0.0
        e20_4 = tr4.get("ema20")
        e50_4 = tr4.get("ema50")
        adx4_d = tr4.get("adx14") or {}
        adx4 = adx4_d.get("adx")
        dip4 = adx4_d.get("di_plus")
        dim4 = adx4_d.get("di_minus")

        if atr_1h is None or atr_1h <= 0 or rsi_1h is None or rsi_4h is None:
            return None

        close_f = float(bar.close)
        open_f = float(bar.open)
        if close_f <= 0 or abs(close_f - open_f) > 2.5 * atr_1h:
            return None

        eff_atr = float(atr_1h)
        if (2.1 * eff_atr / close_f) > 0.085:
            return None

        cluster_tol = (0.05 * float(atr_4h)) if atr_4h > 0 else (0.25 * float(atr_1h))
        sup_zones, res_zones, poc, vah, val = self._get_sr_cached(t4, t1, cluster_tol)
        prev_bar = bars1[-2]
        vol_ratio = vol20_1h.get("ratio") or 1.0

        prec = self._precision(ctx)
        tick = prec.price_tick
        eq = ctx.equity()
        eff_atr_dec = Decimal(str(eff_atr))

        bw_pct4 = vol4.get("bandwidth_pctile")
        if bw_pct4 is not None and bw_pct4 >= 82.0 and (adx4 is None or adx4 < 22.0):
            return None

        adx1_d = tr1.get("adx14") or {}
        adx1 = adx1_d.get("adx")
        dip1 = adx1_d.get("di_plus")
        dim1 = adx1_d.get("di_minus")
        e50_1 = tr1.get("ema50")
        vwap_1 = (t1.get("volume") or {}).get("vwap50")

        # --- Path A: Trend S/R-Flip & VP Pullback (aligned 4h+1h EMA & 4h MACD) ---
        trend_long_ok = (
            e20_1 is not None
            and e50_1 is not None
            and e20_1 > e50_1
            and e20_4 is not None
            and e50_4 is not None
            and e20_4 > e50_4
            and (macd4_hist is None or macd4_hist > 0)
            and rsi_4h < 62.0
            and rsi_1h > 40.0
        )
        if trend_long_ok:
            cand_items: List[Tuple[float, float, bool, str]] = [
                (z.price, z.score, z.is_htf, "+".join(z.sources)) for z in sup_zones
            ]
            for name, zv in (("1h_ema20", e20_1), ("1h_vwap50", vwap_1), ("4h_vah", vah), ("4h_poc", poc)):
                if zv is not None and zv <= close_f + 0.45 * atr_1h:
                    cand_items.append((float(zv), 1.5, False, name))
            cand_zones = _cluster_weighted_levels(cand_items, max(cluster_tol, 1e-6))
            sup_zone = select_best_sr_zone(
                cand_zones,
                close_f,
                direction="below",
                max_dist=2.2 * atr_1h,
                min_score=1.4,
                recent_bars=bars4,
                atr=float(atr_4h),
                filter_broken=False,
            )
            if sup_zone is not None:
                touched = min(float(bar.low), float(prev_bar.low)) <= sup_zone.price + 0.45 * atr_1h
                if touched and close_f > sup_zone.price and close_f > open_f and vol_ratio >= 0.85:
                    d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.BUY, tf="1h")
                    score = 1.15 + d_bonus + 0.40 + 0.30
                    reasons = ["sr_flow_trend_long", "4h_ema_bull", "1h_ema_bull"] + d_reasons
                    if vol_ratio >= 1.25:
                        score += 0.25
                        reasons.append("vol_absorption")

                    hard_sl = _q(bar.close - Decimal("2.1") * eff_atr_dec, tick)
                    risk_f = float(bar.close - hard_sl)
                    tp1_f = close_f + 1.0 * risk_f
                    tp2_f = close_f + 3.0 * risk_f

                    sizing = compute_dynamic_sizing(
                        side=Side.BUY,
                        ref_entry=bar.close,
                        hard_sl=hard_sl,
                        equity=eq,
                        precision=prec,
                        conviction_score=score,
                        conviction_reasons=reasons,
                        global_account_ratio=g_ratio,
                        budget=self.risk_budget,
                    )
                    if sizing.accepted:
                        return _EntryPlan(
                            side=Side.BUY,
                            hard_sl=hard_sl,
                            tp1_price=_q(Decimal(str(tp1_f)), tick),
                            tp2_price=_q(Decimal(str(tp2_f)), tick),
                            tp1_frac=Decimal("0.5"),
                            sizing=sizing,
                            equity_before=eq,
                            meta={"ref_level": sup_zone.price, "eff_atr": eff_atr},
                        )

        trend_short_ok = (
            e20_1 is not None
            and e50_1 is not None
            and e20_1 < e50_1
            and e20_4 is not None
            and e50_4 is not None
            and e20_4 < e50_4
            and (macd4_hist is None or macd4_hist < 0)
            and rsi_4h > 40.0
            and rsi_1h < 60.0
        )
        if trend_short_ok:
            cand_items = [
                (z.price, z.score, z.is_htf, "+".join(z.sources)) for z in res_zones
            ]
            for name, zv in (("1h_ema20", e20_1), ("1h_vwap50", vwap_1), ("4h_val", val), ("4h_poc", poc)):
                if zv is not None and zv >= close_f - 0.45 * atr_1h:
                    cand_items.append((float(zv), 1.5, False, name))
            cand_zones = _cluster_weighted_levels(cand_items, max(cluster_tol, 1e-6))
            res_zone = select_best_sr_zone(
                cand_zones,
                close_f,
                direction="above",
                max_dist=2.2 * atr_1h,
                min_score=1.4,
                recent_bars=bars4,
                atr=float(atr_4h),
                filter_broken=False,
            )
            if res_zone is not None:
                touched = max(float(bar.high), float(prev_bar.high)) >= res_zone.price - 0.45 * atr_1h
                if touched and close_f < res_zone.price and close_f < open_f and vol_ratio >= 0.85:
                    d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.SELL, tf="1h")
                    score = 1.15 + d_bonus + 0.40 + 0.30
                    reasons = ["sr_flow_trend_short", "4h_ema_bear", "1h_ema_bear"] + d_reasons
                    if vol_ratio >= 1.25:
                        score += 0.25
                        reasons.append("vol_rejection")

                    hard_sl = _q(bar.close + Decimal("2.1") * eff_atr_dec, tick)
                    risk_f = float(hard_sl - bar.close)
                    floor_f = float(_safe_short_tp_floor(bar.close, tick))
                    tp1_f = max(close_f - 1.0 * risk_f, floor_f)
                    tp2_f = max(close_f - 3.0 * risk_f, floor_f)

                    sizing = compute_dynamic_sizing(
                        side=Side.SELL,
                        ref_entry=bar.close,
                        hard_sl=hard_sl,
                        equity=eq,
                        precision=prec,
                        conviction_score=score,
                        conviction_reasons=reasons,
                        global_account_ratio=g_ratio,
                        budget=self.risk_budget,
                    )
                    if sizing.accepted:
                        return _EntryPlan(
                            side=Side.SELL,
                            hard_sl=hard_sl,
                            tp1_price=_q(Decimal(str(tp1_f)), tick),
                            tp2_price=_q(Decimal(str(tp2_f)), tick),
                            tp1_frac=Decimal("0.5"),
                            sizing=sizing,
                            equity_before=eq,
                            meta={"ref_level": res_zone.price, "eff_atr": eff_atr},
                        )

        # --- Path B: HTF S/R & Volume Profile (VAH/VAL) Breakout ---
        prev_c = float(prev_bar.close)
        if (
            e20_1 is not None
            and e50_1 is not None
            and e20_1 > e50_1
            and adx1 is not None
            and adx1 >= 18.0
            and dip1 is not None
            and dim1 is not None
            and dip1 > dim1
            and ((e20_4 is not None and e50_4 is not None and e20_4 > e50_4) or (macd4_hist is not None and macd4_hist > 0))
            and rsi_4h < 62.0
            and rsi_1h < 72.0
            and vol_ratio >= 1.15
            and close_f > open_f
        ):
            crossed = any(prev_c <= z.price < close_f for z in res_zones if z.is_htf) or (
                vah is not None and prev_c <= vah < close_f
            )
            if crossed:
                d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.BUY, tf="1h")
                score = 1.15 + d_bonus + (0.45 if (e20_4 is not None and e50_4 is not None and e20_4 > e50_4) else 0.0) + 0.30
                reasons = ["sr_vp_breakout_long", "1h_ema_bull"] + d_reasons
                hard_sl = _q(bar.close - Decimal("2.1") * eff_atr_dec, tick)
                tp2_f = close_f + 5.5 * eff_atr
                sizing = compute_dynamic_sizing(
                    side=Side.BUY,
                    ref_entry=bar.close,
                    hard_sl=hard_sl,
                    equity=eq,
                    precision=prec,
                    conviction_score=score,
                    conviction_reasons=reasons,
                    global_account_ratio=g_ratio,
                    budget=self.risk_budget,
                )
                if sizing.accepted:
                    return _EntryPlan(
                        side=Side.BUY,
                        hard_sl=hard_sl,
                        tp1_price=None,
                        tp2_price=_q(Decimal(str(tp2_f)), tick),
                        tp1_frac=ZERO,
                        sizing=sizing,
                        equity_before=eq,
                        meta={"eff_atr": eff_atr},
                    )

        if (
            e20_1 is not None
            and e50_1 is not None
            and e20_1 < e50_1
            and ((e20_4 is not None and e50_4 is not None and e20_4 < e50_4) or (macd4_hist is not None and macd4_hist < 0))
            and not (macd4_hist is not None and macd4_hist > 0 and rsi_4h > 40.0)
            and rsi_4h > 35.0
            and vol_ratio >= 1.10
            and close_f < open_f
        ):
            crossed = any(prev_c >= z.price > close_f for z in sup_zones if z.is_htf) or (
                val is not None and prev_c >= val > close_f
            )
            if crossed:
                d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.SELL, tf="1h")
                score = 1.15 + d_bonus + (0.45 if (e20_4 is not None and e50_4 is not None and e20_4 < e50_4) else 0.0) + 0.30
                reasons = ["sr_vp_breakout_short", "1h_ema_bear"] + d_reasons
                hard_sl = _q(bar.close + Decimal("2.1") * eff_atr_dec, tick)
                tp2_f = max(close_f - 5.5 * eff_atr, float(_safe_short_tp_floor(bar.close, tick)))
                sizing = compute_dynamic_sizing(
                    side=Side.SELL,
                    ref_entry=bar.close,
                    hard_sl=hard_sl,
                    equity=eq,
                    precision=prec,
                    conviction_score=score,
                    conviction_reasons=reasons,
                    global_account_ratio=g_ratio,
                    budget=self.risk_budget,
                )
                if sizing.accepted:
                    return _EntryPlan(
                        side=Side.SELL,
                        hard_sl=hard_sl,
                        tp1_price=None,
                        tp2_price=_q(Decimal(str(tp2_f)), tick),
                        tp1_frac=ZERO,
                        sizing=sizing,
                        equity_before=eq,
                        meta={"eff_atr": eff_atr},
                    )
        return None

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
        super().on_bar(ctx, bar)
        if bar.ts < self.eval_start_ts:
            return
        snap = self.feed.snapshot_for_bar(bar, self.exec_timeframe)
        t1 = snap.technicals("1h", groups=["momentum"])
        if t1:
            self._prev_rsi_1h = (t1.get("momentum") or {}).get("rsi14")
        t4 = snap.technicals("4h", groups=["momentum"])
        if t4 and t4.get("last_ts") != self._last_4h_ts:
            self._last_4h_ts = t4.get("last_ts")
            self._prev_rsi_4h = (t4.get("momentum") or {}).get("rsi14")

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        self._peak_price = None
        self._trough_price = None
        if self._last_exit_bar_ts is not None:
            if (bar.ts - self._last_exit_bar_ts) < self.cooldown_bars * 3_600_000:
                return None
        return self._eval_signal(ctx, bar, snap)

    def manage_position(
        self,
        ctx: BacktestContext,
        bar: Bar,
        snap: CausalSnapshot,
        side: Side,
        qty: Decimal,
    ) -> Optional[Tuple[str, str, Optional[_EntryPlan]]]:
        tick = self._precision(ctx).price_tick
        if self._peak_price is None:
            self._peak_price = bar.high
        else:
            self._peak_price = max(self._peak_price, bar.high)
        if self._trough_price is None:
            self._trough_price = bar.low
        else:
            self._trough_price = min(self._trough_price, bar.low)

        if not self.pessimistic_sl_first and self.hard_sl is not None:
            hit = (bar.close <= self.hard_sl) if side is Side.BUY else (bar.close >= self.hard_sl)
            if hit:
                reason = "trailing_or_be_sl" if self.tp1_done else "hard_sl"
                return ("close", reason, None)

        if self.entry_price is not None and self.hard_sl is not None:
            eff_atr = float(self.pos_meta.get("eff_atr") or 0.0)
            if eff_atr <= 0:
                t1 = snap.technicals("1h", groups=["volatility"])
                eff_atr = float(((t1 or {}).get("volatility") or {}).get("atr14") or 0.0)
            if eff_atr > 0:
                atr_dec = Decimal(str(eff_atr))
                if side is Side.BUY and self._peak_price - self.entry_price >= Decimal("1.4") * atr_dec:
                    trail = _q(self._peak_price - Decimal("2.2") * atr_dec, tick)
                    if trail > self.hard_sl:
                        self.hard_sl = trail
                elif side is Side.SELL and self.entry_price - self._trough_price >= Decimal("1.4") * atr_dec:
                    trail = _q(self._trough_price + Decimal("2.2") * atr_dec, tick)
                    if trail < self.hard_sl:
                        self.hard_sl = trail

        return None


# ---------------------------------------------------------------------------
# Paradigm 2: Regime_Breakout_OI_Trend (1h exec + 4h trend + OI & Taker Momentum)
# ---------------------------------------------------------------------------


class Regime_Breakout_OI_Trend(SOXLBaseStrategy):
    """Two-way causal S/R breakout/breakdown + OI & Taker momentum trend-follower.

    Filters out weekend thin-liquidity drift (``docs/lessons.md`` H1) and
    single-bar overextended spikes, requires ``1h`` + ``4h`` directional alignment
    with non-exhaustion guards, and trails profits with a Chandelier ATR stop.
    """

    exec_timeframe = "1h"
    macro_regime: Optional[str] = None
    sl_atr_mult: Decimal = Decimal("1.80")
    tp2_atr_mult: Decimal = Decimal("6.00")

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = SYMBOL,
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        pessimistic_sl_first: bool = False,
        risk_budget: RiskBudget = SMALL_CAP_AGGRESSIVE_BUDGET,
        channel_bars: int = 8,
        cooldown_bars: int = 4,
        sl_atr_mult: Decimal = Decimal("1.80"),
        tp2_atr_mult: Decimal = Decimal("6.00"),
        macro_regime: Optional[str] = None,
        execution_guard: Optional[Any] = None,
        exchange_stop_loss: bool = False,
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
        self.channel_bars = channel_bars
        self.cooldown_bars = cooldown_bars
        self.sl_atr_mult = sl_atr_mult
        self.tp2_atr_mult = tp2_atr_mult
        self.macro_regime = macro_regime.lower().strip() if macro_regime else None
        self._peak_price: Optional[Decimal] = None
        self._trough_price: Optional[Decimal] = None

    def _eval_breakout(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        if _is_blocked_session(bar.ts, asset_profile=getattr(self, "asset_profile", None)):
            return None

        t1 = snap.technicals("1h", groups=["trend", "momentum", "volatility", "volume"])
        t4 = snap.technicals("4h", groups=["trend", "momentum"])
        bars1 = snap.bars("1h", limit=self.channel_bars + 2)
        if not t1 or not t4 or len(bars1) < self.channel_bars + 1:
            return None

        prior = bars1[-(self.channel_bars + 1) : -1]
        chan_hi = max(b.high for b in prior)
        chan_lo = min(b.low for b in prior)

        atr_1h = (t1.get("volatility") or {}).get("atr14")
        vol20_1h = (t1.get("volume") or {}).get("vol20") or {}
        tr1 = t1.get("trend") or {}
        mom1 = t1.get("momentum") or {}
        rsi1 = mom1.get("rsi14")
        adx1_d = tr1.get("adx14") or {}
        adx1 = adx1_d.get("adx")
        dip1 = adx1_d.get("di_plus")
        dim1 = adx1_d.get("di_minus")

        tr4 = t4.get("trend") or {}
        mom4 = t4.get("momentum") or {}
        rsi4 = mom4.get("rsi14")
        macd4_hist = (mom4.get("macd") or {}).get("hist")

        if atr_1h is None or atr_1h <= 0 or rsi1 is None or rsi4 is None:
            return None

        e20_1 = tr1.get("ema20")
        e50_1 = tr1.get("ema50")
        e20_4 = tr4.get("ema20")
        e50_4 = tr4.get("ema50")
        adx4_d = tr4.get("adx14") or {}
        adx4 = adx4_d.get("adx")
        dip4 = adx4_d.get("di_plus")
        dim4 = adx4_d.get("di_minus")

        if abs(float(bar.close) - float(bar.open)) > 2.6 * atr_1h:
            return None
        close_f = float(bar.close)
        if close_f <= 0 or (2.1 * atr_1h / close_f) > 0.085:
            return None

        vol_ratio = vol20_1h.get("ratio") or 1.0
        atr_pctile_1h = (t1.get("volatility") or {}).get("atr_pctile")
        ema_stack_1h = tr1.get("ema_stack")
        atr_dec = Decimal(str(atr_1h))
        prec = self._precision(ctx)
        tick = prec.price_tick
        eq = ctx.equity()

        # --- Short Breakdown ---
        bear_1h = e20_1 is not None and e50_1 is not None and e20_1 < e50_1
        bear_4h = (
            (e20_4 is not None and e50_4 is not None and e20_4 < e50_4)
            or (adx4 is not None and adx4 >= 20.0 and dim4 is not None and dip4 is not None and dim4 > dip4)
            or (macd4_hist is not None and macd4_hist < 0)
        )
        allow_long, allow_short, macro_long_cap, macro_short_cap = _macro_constraints(
            self.macro_regime
        )
        not_bull_surge = not (macd4_hist is not None and macd4_hist > 0 and rsi4 > 40.0)
        if (
            allow_short
            and bar.close < chan_lo
            and bar.close < bar.open
            and vol_ratio >= 1.10
            and bear_1h
            and bear_4h
            and not_bull_surge
            and rsi4 > 35.0
        ):
            tk = snap.taker_buy_sell_stats("1h", ma_n=4, lookback=48, min_samples=12)
            if tk and (tk.get("count") or 0) >= 12 and (tk.get("ma") or 1.0) > 1.08:
                return None
            d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.SELL, tf="1h")
            score = 1.15 + d_bonus
            reasons = ["channel_breakdown", "1h_ema_bear"] + d_reasons
            if e20_4 is not None and e50_4 is not None and e20_4 < e50_4:
                score += 0.45
                reasons.append("4h_ema_bear")
            if macd4_hist is not None and macd4_hist < 0:
                score += 0.25
                reasons.append("4h_macd_bear")
            if vol_ratio >= 1.35:
                score += 0.30
                reasons.append("volume_expansion")
            if atr_pctile_1h is not None:
                if atr_pctile_1h <= 45.0:
                    score += 0.35
                    reasons.append("low_atr_pctile")
                elif atr_pctile_1h >= 75.0:
                    score -= 0.45
                    reasons.append("high_atr_pctile_brake")
            if ema_stack_1h == "bear_stack":
                score += 0.30
                reasons.append("1h_bear_stack")
            if adx4 is not None and adx4 >= 25.0:
                score += 0.25
                reasons.append("4h_adx_strong")

            hard_sl = _q(bar.close + self.sl_atr_mult * atr_dec, tick)
            tp2 = _q(max(bar.close - self.tp2_atr_mult * atr_dec, _safe_short_tp_floor(bar.close, tick)), tick)
            sizing = compute_dynamic_sizing(
                side=Side.SELL,
                ref_entry=bar.close,
                hard_sl=hard_sl,
                equity=eq,
                precision=prec,
                target_leverage=macro_short_cap,
                conviction_score=score,
                conviction_reasons=reasons,
                global_account_ratio=g_ratio,
                budget=self.risk_budget,
            )
            if sizing.accepted:
                return _EntryPlan(
                    side=Side.SELL,
                    hard_sl=hard_sl,
                    tp1_price=None,
                    tp2_price=tp2,
                    tp1_frac=ZERO,
                    sizing=sizing,
                    equity_before=eq,
                )

        # --- Long Breakout (symmetric 1h EMA alignment with bear_1h) ---
        bull_1h = e20_1 is not None and e50_1 is not None and e20_1 > e50_1
        bull_4h = (
            (e20_4 is not None and e50_4 is not None and e20_4 > e50_4)
            or (macd4_hist is not None and macd4_hist > 0)
        )
        if (
            allow_long
            and bar.close > chan_hi
            and bar.close > bar.open
            and vol_ratio >= 1.15
            and bull_1h
            and bull_4h
            and rsi4 < 62.0
            and rsi1 < 72.0
        ):
            tk = snap.taker_buy_sell_stats("1h", ma_n=4, lookback=48, min_samples=12)
            if tk and (tk.get("count") or 0) >= 12 and (tk.get("ma") or 1.0) < 0.92:
                return None
            d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.BUY, tf="1h")
            score = 1.15 + d_bonus
            reasons = ["channel_breakout", "1h_ema_bull"] + d_reasons
            if e20_4 is not None and e50_4 is not None and e20_4 > e50_4:
                score += 0.45
                reasons.append("4h_ema_bull")
            if macd4_hist is not None and macd4_hist > 0:
                score += 0.25
                reasons.append("4h_macd_bull")
            if vol_ratio >= 1.35:
                score += 0.30
                reasons.append("volume_expansion")
            if atr_pctile_1h is not None:
                if atr_pctile_1h <= 45.0:
                    score += 0.35
                    reasons.append("low_atr_pctile")
                elif atr_pctile_1h >= 75.0:
                    score -= 0.45
                    reasons.append("high_atr_pctile_brake")
            if ema_stack_1h == "bull_stack":
                score += 0.30
                reasons.append("1h_bull_stack")
            if adx4 is not None and adx4 >= 25.0:
                score += 0.25
                reasons.append("4h_adx_strong")

            hard_sl = _q(bar.close - self.sl_atr_mult * atr_dec, tick)
            tp2 = _q(bar.close + self.tp2_atr_mult * atr_dec, tick)
            sizing = compute_dynamic_sizing(
                side=Side.BUY,
                ref_entry=bar.close,
                hard_sl=hard_sl,
                equity=eq,
                precision=prec,
                target_leverage=macro_long_cap,
                conviction_score=score,
                conviction_reasons=reasons,
                global_account_ratio=g_ratio,
                budget=self.risk_budget,
            )
            if sizing.accepted:
                return _EntryPlan(
                    side=Side.BUY,
                    hard_sl=hard_sl,
                    tp1_price=None,
                    tp2_price=tp2,
                    tp1_frac=ZERO,
                    sizing=sizing,
                    equity_before=eq,
                )

        return None

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        self._peak_price = None
        self._trough_price = None
        if self._last_exit_bar_ts is not None:
            if (bar.ts - self._last_exit_bar_ts) < self.cooldown_bars * 3_600_000:
                return None
        return self._eval_breakout(ctx, bar, snap)

    def manage_position(
        self,
        ctx: BacktestContext,
        bar: Bar,
        snap: CausalSnapshot,
        side: Side,
        qty: Decimal,
    ) -> Optional[Tuple[str, str, Optional[_EntryPlan]]]:
        t1 = snap.technicals("1h", groups=["trend", "volatility"])
        atr_1h = ((t1 or {}).get("volatility") or {}).get("atr14")
        tick = self._precision(ctx).price_tick

        if self._peak_price is None:
            self._peak_price = bar.high
        else:
            self._peak_price = max(self._peak_price, bar.high)
        if self._trough_price is None:
            self._trough_price = bar.low
        else:
            self._trough_price = min(self._trough_price, bar.low)

        if not self.pessimistic_sl_first and self.hard_sl is not None:
            hit = (bar.close <= self.hard_sl) if side is Side.BUY else (bar.close >= self.hard_sl)
            if hit:
                reason = "trailing_sl" if self.tp1_done else "hard_sl"
                return ("close", reason, None)

        if atr_1h is not None and atr_1h > 0 and self.entry_price is not None and self.hard_sl is not None:
            atr_dec = Decimal(str(atr_1h))
            if side is Side.BUY:
                if self._peak_price - self.entry_price >= Decimal("1.2") * atr_dec:
                    self.tp1_done = True
                    trail = _q(self._peak_price - Decimal("2.0") * atr_dec, tick)
                    if trail > self.hard_sl:
                        self.hard_sl = trail
            else:
                if self.entry_price - self._trough_price >= Decimal("1.2") * atr_dec:
                    self.tp1_done = True
                    trail = _q(self._trough_price + Decimal("2.0") * atr_dec, tick)
                    if trail < self.hard_sl:
                        self.hard_sl = trail

        if self.entry_ts is not None and (bar.ts - self.entry_ts) >= 4 * 3_600_000:
            rev = self._eval_breakout(ctx, bar, snap)
            if rev is not None and rev.side is not side:
                return ("reverse", "opposite_breakout", rev)
        return None

    def evaluate_open_position(
        self,
        ctx: Any,
        bar: Bar,
        snap: CausalSnapshot,
        pos: Any,
    ) -> PositionAction:
        """Stateless live/shadow open-position lifecycle evaluator for RBOT (P1-07).

        Ports ``manage_position()``'s 4h opposite-breakout ``REVERSE`` and 1h ATR
        Chandelier trailing stop (``UPDATE_SL``) without relying on in-memory
        ``self._peak_price`` / ``self._trough_price``.
        """
        side_raw = str(getattr(pos, "side", "") or "").strip().lower()
        qty_raw = getattr(pos, "qty", None)
        if side_raw in ("long", "buy"):
            side_str = "long"
            side_enum = Side.BUY
        elif side_raw in ("short", "sell"):
            side_str = "short"
            side_enum = Side.SELL
        elif qty_raw is not None:
            q_dec = Decimal(str(qty_raw))
            if q_dec > ZERO:
                side_str = "long"
                side_enum = Side.BUY
            elif q_dec < ZERO:
                side_str = "short"
                side_enum = Side.SELL
            else:
                return PositionAction(action="HOLD", reason="flat_position")
        else:
            return PositionAction(action="HOLD", reason="flat_position")

        entry_px = Decimal(str(getattr(pos, "entry_price", ZERO) or ZERO))
        cur_sl_raw = getattr(pos, "hard_sl", None)
        if cur_sl_raw is None:
            cur_sl_raw = getattr(pos, "stop_loss", None)
        cur_sl: Optional[Decimal] = Decimal(str(cur_sl_raw)) if cur_sl_raw is not None else None

        opened_ts = int(
            getattr(pos, "opened_ts_ms", 0)
            or getattr(pos, "entry_ts_ms", 0)
            or getattr(pos, "updated_ts_ms", 0)
            or 0
        )

        # 1. 4h opposite breakout reversal (matches manage_position >= 4h gate)
        if opened_ts > 0 and (int(bar.ts) - opened_ts) >= 4 * 3_600_000:
            rev = self._eval_breakout(ctx, bar, snap)
            if rev is not None and rev.side is not side_enum:
                return PositionAction(
                    action="REVERSE",
                    reverse_plan=rev,
                    reason="opposite_breakout",
                )

        # 2. Hard SL check on close
        if not self.pessimistic_sl_first and cur_sl is not None:
            hit = (bar.close <= cur_sl) if side_str == "long" else (bar.close >= cur_sl)
            if hit:
                return PositionAction(action="EXIT", reason="hard_sl")

        # 3. Stateless 1h ATR Chandelier trailing stop (activate at 1.2x ATR, trail 2.0x ATR)
        t1 = snap.technicals("1h", groups=["trend", "volatility"])
        atr_1h = ((t1 or {}).get("volatility") or {}).get("atr14")
        if atr_1h is not None and atr_1h > 0 and entry_px > ZERO:
            atr_dec = Decimal(str(atr_1h))
            tick = self._precision(ctx).price_tick
            bars_1h = snap.bars("1h", limit=168) or []
            persisted_peak_raw = getattr(pos, "peak_favorable_price", None)
            persisted_peak: Optional[Decimal] = None
            if persisted_peak_raw is not None:
                try:
                    _p = Decimal(str(persisted_peak_raw))
                    if _p > ZERO:
                        persisted_peak = _p
                except (ValueError, TypeError, ArithmeticError):
                    persisted_peak = None

            if side_str == "long":
                peak_px = max(entry_px, bar.high)
                if persisted_peak is not None:
                    peak_px = max(peak_px, persisted_peak)
                for b1 in bars_1h:
                    if opened_ts <= 0 or int(b1.ts) >= opened_ts:
                        if b1.high > peak_px:
                            peak_px = b1.high
                if peak_px - entry_px >= Decimal("1.2") * atr_dec:
                    trail = _q(peak_px - Decimal("2.0") * atr_dec, tick)
                    if (cur_sl is None or trail > cur_sl) and trail < bar.close:
                        return PositionAction(
                            action="UPDATE_SL",
                            new_stop_loss=trail,
                            reason="trailing_sl",
                            meta={"peak_favorable_price": str(peak_px)},
                        )
            else:
                trough_px = min(entry_px, bar.low)
                if persisted_peak is not None:
                    trough_px = min(trough_px, persisted_peak)
                for b1 in bars_1h:
                    if opened_ts <= 0 or int(b1.ts) >= opened_ts:
                        if b1.low < trough_px:
                            trough_px = b1.low
                if entry_px - trough_px >= Decimal("1.2") * atr_dec:
                    trail = _q(trough_px + Decimal("2.0") * atr_dec, tick)
                    if (cur_sl is None or trail < cur_sl) and trail > bar.close:
                        return PositionAction(
                            action="UPDATE_SL",
                            new_stop_loss=trail,
                            reason="trailing_sl",
                            meta={"peak_favorable_price": str(trough_px)},
                        )

        return PositionAction(action="HOLD", reason=f"hold_{side_str}")


# ---------------------------------------------------------------------------
# Paradigm 3: Dual_Mode_Regime_Router (30m exec + 1h momentum + 4h ADX/BB router)
# ---------------------------------------------------------------------------


class Dual_Mode_Regime_Router(SOXLBaseStrategy):
    """Precision 30m regime-switching strategy (Range fade vs Trend S/R-flip pullback).

    Uses ``4h`` ADX + Bollinger bandwidth percentile + EMA20/50 + MACD to switch:
      - Range Mode: two-way fades at ``4h``/``1h`` VAH/VAL & S/R zones
      - Trend Mode: two-way S/R-flip pullbacks into broken S/R & ``1h`` EMA20/VWAP
    """

    exec_timeframe = "30m"
    macro_regime: Optional[str] = None
    external_regime_override: bool = False
    atr_sl_mult: Decimal = Decimal("2.20")
    tp1_frac_trend: Decimal = Decimal("0.30")
    enable_trend_bo: bool = True
    enable_bo30_long: bool = False
    bo_channel_bars: int = 32

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = SYMBOL,
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        pessimistic_sl_first: bool = False,
        risk_budget: RiskBudget = SMALL_CAP_AGGRESSIVE_BUDGET,
        cooldown_bars: int = 9,
        atr_sl_mult: Decimal = Decimal("2.20"),
        tp1_frac: Decimal = Decimal("0.30"),
        enable_trend_bo: bool = True,
        enable_bo30_long: bool = False,
        bo_channel_bars: int = 32,
        enable_range_fade: bool = False,
        enable_enhanced_factors: bool = False,
        execution_guard: Optional[Any] = None,
        exchange_stop_loss: bool = False,
        macro_regime: Optional[str] = None,
        external_regime_override: bool = False,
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
        self.cooldown_bars = cooldown_bars
        self.atr_sl_mult = atr_sl_mult
        self.tp1_frac_trend = tp1_frac
        self.enable_trend_bo = enable_trend_bo
        self.enable_bo30_long = enable_bo30_long
        self.bo_channel_bars = int(bo_channel_bars)
        self.enable_range_fade = enable_range_fade
        self.enable_enhanced_factors = enable_enhanced_factors
        self.macro_regime = macro_regime.lower().strip() if macro_regime else None
        self.external_regime_override = bool(external_regime_override)
        self._peak_price: Optional[Decimal] = None
        self._trough_price: Optional[Decimal] = None
        self._prev_rsi_30m: Optional[float] = None
        self._regime_state: str = "range"
        self._cached_htf_key: Optional[Tuple[Optional[int], Optional[int], float]] = None
        self._cached_sr_tuple: Optional[
            Tuple[List[SRZone], List[SRZone], Optional[float], Optional[float], Optional[float]]
        ] = None

    def _get_sr_cached(
        self, t4: Dict[str, Any], t1: Dict[str, Any], cluster_tol: float
    ) -> Tuple[List[SRZone], List[SRZone], Optional[float], Optional[float], Optional[float]]:
        key = (t4.get("last_ts"), t1.get("last_ts"), round(cluster_tol, 4))
        if key != self._cached_htf_key or self._cached_sr_tuple is None:
            self._cached_htf_key = key
            self._cached_sr_tuple = collect_sr_zones(t4, t1, cluster_tol=cluster_tol)
        return self._cached_sr_tuple

    def _macro_constraints(self) -> Tuple[bool, bool, Optional[Decimal], Optional[Decimal]]:
        """Map agent-judged macro_regime to directional & leverage constraints."""
        return _macro_constraints(self.macro_regime)

    def _eval_router(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        if _is_blocked_session(bar.ts, asset_profile=getattr(self, "asset_profile", None)):
            return None
        bars30 = snap.bars("30m", limit=max(34, self.bo_channel_bars + 2))
        if len(bars30) < 2:
            return None
        t30 = snap.technicals("30m", groups=["trend", "volatility", "momentum", "volume"])
        if not t30:
            return None
        atr_30 = (t30.get("volatility") or {}).get("atr14")
        rsi_30 = (t30.get("momentum") or {}).get("rsi14")
        if atr_30 is None or atr_30 <= 0 or rsi_30 is None:
            return None
        tr30 = t30.get("trend") or {}
        e20_30 = tr30.get("ema20")
        e50_30 = tr30.get("ema50")
        vol_ratio_30 = ((t30.get("volume") or {}).get("vol20") or {}).get("ratio") or 1.0

        t1 = snap.technicals("1h", groups=["trend", "momentum", "volatility", "volume", "levels"])
        t4 = snap.technicals("4h")
        if not t1 or not t4:
            return None

        mom1 = t1.get("momentum") or {}
        rsi_1h = mom1.get("rsi14")
        macd1_hist = (mom1.get("macd") or {}).get("hist")
        if rsi_1h is None:
            return None

        tr4 = t4.get("trend") or {}
        vol4 = t4.get("volatility") or {}
        mom4 = t4.get("momentum") or {}
        rsi_4h = mom4.get("rsi14")
        macd4_hist = (mom4.get("macd") or {}).get("hist")
        adx4_d = tr4.get("adx14") or {}
        adx4 = adx4_d.get("adx")
        dip4 = adx4_d.get("di_plus")
        dim4 = adx4_d.get("di_minus")
        e20_4 = tr4.get("ema20")
        e50_4 = tr4.get("ema50")
        bw_pct4 = vol4.get("bandwidth_pctile")
        atr_4h = vol4.get("atr14") or 0.0
        if rsi_4h is None or macd4_hist is None:
            return None

        tr1 = t1.get("trend") or {}
        e20_1 = tr1.get("ema20")
        e50_1 = tr1.get("ema50")
        vwap_1 = (t1.get("volume") or {}).get("vwap50")
        atr_pctile_1h = (t1.get("volatility") or {}).get("atr_pctile")

        close_f = float(bar.close)
        cluster_tol = (0.04 * atr_4h) if atr_4h > 0 else (0.15 * atr_30)
        sup_zones, res_zones, poc, vah, val = self._get_sr_cached(t4, t1, cluster_tol)
        bars4 = snap.bars("4h", limit=3)
        prev_bar = bars30[-2]
        prev_rsi30 = self._prev_rsi_30m

        prec = self._precision(ctx)
        tick = prec.price_tick
        eq = ctx.equity()
        eff_atr_30 = max(atr_30, 0.35 * atr_4h) if atr_4h > 0 else atr_30
        atr_dec = Decimal(str(eff_atr_30))
        sl_m = self.atr_sl_mult
        if close_f <= 0 or (float(sl_m) * eff_atr_30 / close_f) > 0.085:
            return None
        if abs(close_f - float(bar.open)) > 2.6 * atr_30:
            return None

        allow_long, allow_short, macro_long_cap, macro_short_cap = self._macro_constraints()

        ema_spread_atr_4 = (
            abs(e20_4 - e50_4) / atr_4h
            if (e20_4 is not None and e50_4 is not None and atr_4h > 0)
            else 0.0
        )

        # 3-State Market Mode: range | chop_defensive | trend (or external_override)
        if self.external_regime_override:
            is_chop = False
            is_range_regime = False
            self._regime_state = "external_override"
        else:
            is_chop = bw_pct4 is not None and bw_pct4 >= 80.0 and (adx4 is None or adx4 < 23.0)
            is_range_regime = (
                not is_chop
                and adx4 is not None
                and adx4 < 24.0
                and ema_spread_atr_4 < 1.2
            )
            self._regime_state = "chop_defensive" if is_chop else ("range" if is_range_regime else "trend")

        if is_chop:
            return None

        if is_range_regime:
            if not self.enable_range_fade:
                return None
            # --- RANGE MODE: Clustered 4h/1h S-R & VAH/VAL Fades ---
            if allow_long:
                sup_zone = select_best_sr_zone(
                    sup_zones,
                    close_f,
                    direction="below",
                    max_dist=2.2 * atr_30,
                    min_score=1.8,
                    recent_bars=bars4,
                    atr=atr_4h,
                    filter_broken=True,
                )
                if sup_zone is not None:
                    touched = min(float(bar.low), float(prev_bar.low)) <= sup_zone.price + 0.55 * atr_30
                    bull = close_f > sup_zone.price and close_f > float(bar.open)
                    rsi_turn = rsi_30 <= 36.0 or (
                        prev_rsi30 is not None and prev_rsi30 <= 35.0 and rsi_30 > prev_rsi30 + 1.0
                    )
                    if touched and bull and rsi_turn and rsi_4h <= 42.0 and (macd1_hist is None or macd1_hist > 0):
                        ok_rej, strong_wick = confirm_sr_rejection(bar, prev_bar, sup_zone.price, Side.BUY, atr_30)
                        if ok_rej:
                            d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.BUY, tf="1h")
                            score = 1.05 + d_bonus
                            reasons = ["range_mode_long_fade"] + d_reasons + (["sr_strong_wick"] if strong_wick else [])
                            if getattr(self, "enable_enhanced_factors", False):
                                if atr_pctile_1h is not None:
                                    if atr_pctile_1h <= 45.0:
                                        score += 0.30
                                        reasons.append("low_atr_pctile")
                                    elif atr_pctile_1h >= 75.0:
                                        score -= 0.45
                                        reasons.append("high_atr_pctile_brake")
                                if strong_wick:
                                    score += 0.25

                            hard_sl = _q(bar.close - sl_m * atr_dec, tick)
                            risk_f = float(bar.close - hard_sl)
                            tp1_f = poc if (poc and poc > close_f + 0.9 * risk_f) else (close_f + 1.0 * risk_f)
                            tp2_f = vah if (vah and vah > tp1_f) else (close_f + 2.4 * risk_f)

                            target_lev: Optional[Decimal] = Decimal("1.85")
                            if macro_long_cap is not None:
                                target_lev = min(target_lev, macro_long_cap)

                            sizing = compute_dynamic_sizing(
                                side=Side.BUY,
                                ref_entry=bar.close,
                                hard_sl=hard_sl,
                                equity=eq,
                                precision=prec,
                                target_leverage=target_lev,
                                conviction_score=score,
                                conviction_reasons=reasons,
                                global_account_ratio=g_ratio,
                                budget=self.risk_budget,
                            )
                            if sizing.accepted:
                                return _EntryPlan(
                                    side=Side.BUY,
                                    hard_sl=hard_sl,
                                    tp1_price=_q(Decimal(str(tp1_f)), tick),
                                    tp2_price=_q(Decimal(str(tp2_f)), tick),
                                    tp1_frac=Decimal("0.5"),
                                    sizing=sizing,
                                    equity_before=eq,
                                    meta={
                                        "regime": self._regime_state,
                                        "sr_score": sup_zone.score,
                                        "trail_act_atr_mult": "1.5",
                                        "trail_dist_atr_mult": "2.2",
                                    },
                                )

            if allow_short:
                res_zone = select_best_sr_zone(
                    res_zones,
                    close_f,
                    direction="above",
                    max_dist=2.2 * atr_30,
                    min_score=1.8,
                    recent_bars=bars4,
                    atr=atr_4h,
                    filter_broken=True,
                )
                if res_zone is not None:
                    touched = max(float(bar.high), float(prev_bar.high)) >= res_zone.price - 0.55 * atr_30
                    bear = close_f < res_zone.price and close_f < float(bar.open)
                    rsi_turn = rsi_30 >= 64.0 or (
                        prev_rsi30 is not None and prev_rsi30 >= 65.0 and rsi_30 < prev_rsi30 - 1.0
                    )
                    if touched and bear and rsi_turn and rsi_4h >= 58.0 and (macd1_hist is None or macd1_hist < 0):
                        ok_rej, strong_wick = confirm_sr_rejection(bar, prev_bar, res_zone.price, Side.SELL, atr_30)
                        if ok_rej:
                            d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.SELL, tf="1h")
                            score = 1.05 + d_bonus
                            reasons = ["range_mode_short_fade"] + d_reasons + (["sr_strong_wick"] if strong_wick else [])
                            if getattr(self, "enable_enhanced_factors", False):
                                if atr_pctile_1h is not None:
                                    if atr_pctile_1h <= 45.0:
                                        score += 0.30
                                        reasons.append("low_atr_pctile")
                                    elif atr_pctile_1h >= 75.0:
                                        score -= 0.45
                                        reasons.append("high_atr_pctile_brake")
                                if strong_wick:
                                    score += 0.25

                            hard_sl = _q(bar.close + sl_m * atr_dec, tick)
                            risk_f = float(hard_sl - bar.close)
                            tp1_f = poc if (poc and poc < close_f - 0.9 * risk_f) else (close_f - 1.0 * risk_f)
                            tp2_f = val if (val and val < tp1_f) else (close_f - 2.4 * risk_f)

                            target_lev = Decimal("1.85")
                            if macro_short_cap is not None:
                                target_lev = min(target_lev, macro_short_cap)

                            sizing = compute_dynamic_sizing(
                                side=Side.SELL,
                                ref_entry=bar.close,
                                hard_sl=hard_sl,
                                equity=eq,
                                precision=prec,
                                target_leverage=target_lev,
                                conviction_score=score,
                                conviction_reasons=reasons,
                                global_account_ratio=g_ratio,
                                budget=self.risk_budget,
                            )
                            if sizing.accepted:
                                return _EntryPlan(
                                    side=Side.SELL,
                                    hard_sl=hard_sl,
                                    tp1_price=_q(max(Decimal(str(tp1_f)), _safe_short_tp_floor(bar.close, tick)), tick),
                                    tp2_price=_q(max(Decimal(str(tp2_f)), _safe_short_tp_floor(bar.close, tick)), tick),
                                    tp1_frac=Decimal("0.5"),
                                    sizing=sizing,
                                    equity_before=eq,
                                    meta={
                                        "regime": self._regime_state,
                                        "sr_score": res_zone.score,
                                        "trail_act_atr_mult": "1.5",
                                        "trail_dist_atr_mult": "2.2",
                                    },
                                )
            return None

        # --- TREND MODE: S/R-Flip Pullbacks ---
        strong_bear_macro = (
            e20_4 is not None
            and e50_4 is not None
            and e20_4 < e50_4
            and adx4 is not None
            and adx4 >= 26.0
            and dim4 is not None
            and dip4 is not None
            and dim4 > dip4
        )
        strong_bull_macro = (
            e20_4 is not None
            and e50_4 is not None
            and e20_4 > e50_4
            and adx4 is not None
            and adx4 >= 26.0
            and dip4 is not None
            and dim4 is not None
            and dip4 > dim4
        )

        # Short S/R-Flip Pullback
        if allow_short and macd4_hist < 0 and rsi_4h > 39.0 and (not strong_bull_macro or rsi_4h >= 64.0):
            flip_items: List[Tuple[float, float, bool, str]] = [
                (z.price, z.score, z.is_htf, "+".join(z.sources)) for z in res_zones
            ]
            for name, zv in (("1h_ema20", e20_1), ("1h_vwap50", vwap_1), ("4h_val", val), ("4h_poc", poc)):
                if zv is not None and zv >= close_f - 0.5 * atr_30:
                    flip_items.append((float(zv), 1.4, False, name))

            flip_zones = _cluster_weighted_levels(flip_items, cluster_tol)
            zone = select_best_sr_zone(
                flip_zones,
                close_f,
                direction="above",
                max_dist=2.2 * atr_30,
                min_score=1.0,
                filter_broken=False,
            )
            if zone is not None:
                pulled_back = max(float(bar.high), float(prev_bar.high)) >= zone.price - 0.6 * atr_30
                bear_reject = close_f < zone.price and close_f < float(bar.open)
                ema4_bear = e20_4 is not None and e50_4 is not None and e20_4 < e50_4
                ema30_bear = e20_30 is not None and e50_30 is not None and e20_30 < e50_30
                mom_ok = (ema4_bear and ema30_bear) or (
                    (macd1_hist is None or macd1_hist <= 0)
                    and (
                        rsi_30 <= 52.0
                        or (prev_rsi30 is not None and prev_rsi30 >= 55.0 and rsi_30 < prev_rsi30)
                    )
                )
                if pulled_back and bear_reject and mom_ok:
                    _, strong_wick = confirm_sr_rejection(bar, prev_bar, zone.price, Side.SELL, atr_30)
                    d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.SELL, tf="1h")
                    score = 1.2 + d_bonus
                    reasons = ["trend_sr_flip_short", "4h_macd_bear"] + d_reasons + (["sr_strong_wick"] if strong_wick else [])
                    if e20_4 is not None and e50_4 is not None and e20_4 < e50_4:
                        score += 0.45
                        reasons.append("4h_ema_bear")
                    if e20_1 is not None and e50_1 is not None and e20_1 < e50_1:
                        score += 0.35
                        reasons.append("1h_ema_bear")
                    if getattr(self, "enable_enhanced_factors", False):
                        if atr_pctile_1h is not None:
                            if atr_pctile_1h <= 45.0:
                                score += 0.30
                                reasons.append("low_atr_pctile")
                            elif atr_pctile_1h >= 75.0:
                                score -= 0.45
                                reasons.append("high_atr_pctile_brake")
                        if adx4 is not None and adx4 >= 26.0:
                            score += 0.25
                            reasons.append("4h_adx_strong")
                        if strong_wick:
                            score += 0.25

                    target_lev: Optional[Decimal] = macro_short_cap

                    hard_sl = _q(bar.close + sl_m * atr_dec, tick)
                    risk_f = float(hard_sl - bar.close)
                    floor_f = float(_safe_short_tp_floor(bar.close, tick))
                    tp1_f = max(close_f - 1.0 * risk_f, floor_f)
                    tp2_f = max(close_f - 3.6 * risk_f, floor_f)
                    sizing = compute_dynamic_sizing(
                        side=Side.SELL,
                        ref_entry=bar.close,
                        hard_sl=hard_sl,
                        equity=eq,
                        precision=prec,
                        target_leverage=target_lev,
                        conviction_score=score,
                        conviction_reasons=reasons,
                        global_account_ratio=g_ratio,
                        budget=self.risk_budget,
                    )
                    if sizing.accepted:
                        return _EntryPlan(
                            side=Side.SELL,
                            hard_sl=hard_sl,
                            tp1_price=_q(Decimal(str(tp1_f)), tick) if self.tp1_frac_trend > ZERO else None,
                            tp2_price=_q(Decimal(str(tp2_f)), tick),
                            tp1_frac=self.tp1_frac_trend,
                            sizing=sizing,
                            equity_before=eq,
                            meta={
                                "regime": self._regime_state,
                                "sr_score": zone.score,
                                "trail_act_atr_mult": "1.5",
                                "trail_dist_atr_mult": "2.2",
                            },
                        )

        # Long S/R-Flip Pullback
        long_bear_ok = (not strong_bear_macro) or (
            rsi_4h <= 36.0 or (e20_1 is not None and e50_1 is not None and e20_1 > e50_1)
        )
        if allow_long and macd4_hist > 0 and rsi_4h < 59.0 and long_bear_ok:
            flip_items = [
                (z.price, z.score, z.is_htf, "+".join(z.sources)) for z in sup_zones
            ]
            for name, zv in (("1h_ema20", e20_1), ("1h_vwap50", vwap_1), ("4h_vah", vah), ("4h_poc", poc)):
                if zv is not None and zv <= close_f + 0.5 * atr_30:
                    flip_items.append((float(zv), 1.4, False, name))

            flip_zones = _cluster_weighted_levels(flip_items, cluster_tol)
            zone = select_best_sr_zone(
                flip_zones,
                close_f,
                direction="below",
                max_dist=2.2 * atr_30,
                min_score=1.0,
                filter_broken=False,
            )
            if zone is not None:
                pulled_back = min(float(bar.low), float(prev_bar.low)) <= zone.price + 0.6 * atr_30
                bull_bounce = close_f > zone.price and close_f > float(bar.open)
                ema4_bull = e20_4 is not None and e50_4 is not None and e20_4 > e50_4
                ema30_bull = e20_30 is not None and e50_30 is not None and e20_30 > e50_30
                mom_ok = (ema4_bull and ema30_bull) or (
                    (macd1_hist is None or macd1_hist >= 0)
                    and (
                        rsi_30 >= 48.0
                        or (prev_rsi30 is not None and prev_rsi30 <= 45.0 and rsi_30 > prev_rsi30)
                    )
                )
                if pulled_back and bull_bounce and mom_ok:
                    _, strong_wick = confirm_sr_rejection(bar, prev_bar, zone.price, Side.BUY, atr_30)
                    d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, Side.BUY, tf="1h")
                    score = 1.2 + d_bonus
                    reasons = ["trend_sr_flip_long", "4h_macd_bull"] + d_reasons + (["sr_strong_wick"] if strong_wick else [])
                    if e20_4 is not None and e50_4 is not None and e20_4 > e50_4:
                        score += 0.45
                        reasons.append("4h_ema_bull")
                    if e20_1 is not None and e50_1 is not None and e20_1 > e50_1:
                        score += 0.35
                        reasons.append("1h_ema_bull")
                    if getattr(self, "enable_enhanced_factors", False):
                        if atr_pctile_1h is not None:
                            if atr_pctile_1h <= 45.0:
                                score += 0.30
                                reasons.append("low_atr_pctile")
                            elif atr_pctile_1h >= 75.0:
                                score -= 0.45
                                reasons.append("high_atr_pctile_brake")
                        if adx4 is not None and adx4 >= 26.0:
                            score += 0.25
                            reasons.append("4h_adx_strong")
                        if strong_wick:
                            score += 0.25

                    target_lev = macro_long_cap

                    hard_sl = _q(bar.close - sl_m * atr_dec, tick)
                    risk_f = float(bar.close - hard_sl)
                    tp1_f = close_f + 1.0 * risk_f
                    tp2_f = close_f + 3.6 * risk_f
                    sizing = compute_dynamic_sizing(
                        side=Side.BUY,
                        ref_entry=bar.close,
                        hard_sl=hard_sl,
                        equity=eq,
                        precision=prec,
                        target_leverage=target_lev,
                        conviction_score=score,
                        conviction_reasons=reasons,
                        global_account_ratio=g_ratio,
                        budget=self.risk_budget,
                    )
                    if sizing.accepted:
                        return _EntryPlan(
                            side=Side.BUY,
                            hard_sl=hard_sl,
                            tp1_price=_q(Decimal(str(tp1_f)), tick) if self.tp1_frac_trend > ZERO else None,
                            tp2_price=_q(Decimal(str(tp2_f)), tick),
                            tp1_frac=self.tp1_frac_trend,
                            sizing=sizing,
                            equity_before=eq,
                            meta={
                                "regime": self._regime_state,
                                "sr_score": zone.score,
                                "trail_act_atr_mult": "1.5",
                                "trail_dist_atr_mult": "2.2",
                            },
                        )

        # --- TREND MODE FALLBACK: 30m Channel Breakout (when no S/R-Flip triggered) ---
        if (
            self.enable_trend_bo
            and self._regime_state == "trend"
            and len(bars30) >= self.bo_channel_bars + 1
            and e20_30 is not None
            and e50_30 is not None
            and e20_1 is not None
            and e50_1 is not None
        ):
            prior_bo = bars30[-(self.bo_channel_bars + 1) : -1]
            chan_hi = max(b.high for b in prior_bo)
            chan_lo = min(b.low for b in prior_bo)
            bo_side: Optional[Side] = None
            if (
                self.enable_bo30_long
                and allow_long
                and e20_30 > e50_30
                and e20_1 > e50_1
                and ((e20_4 is not None and e50_4 is not None and e20_4 > e50_4) or macd4_hist > 0)
                and bar.close > chan_hi
                and bar.close > bar.open
                and vol_ratio_30 >= 1.15
                and rsi_4h < 59.0
            ):
                bo_side = Side.BUY
            elif (
                allow_short
                and e20_30 < e50_30
                and e20_1 < e50_1
                and ((e20_4 is not None and e50_4 is not None and e20_4 < e50_4) or macd4_hist < 0)
                and bar.close < chan_lo
                and bar.close < bar.open
                and vol_ratio_30 >= 1.15
                and rsi_4h > 35.0
            ):
                bo_side = Side.SELL

            if bo_side is not None:
                d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, bo_side, tf="1h")
                score = 1.2 + d_bonus
                reasons = [
                    "trend_bo30_long" if bo_side is Side.BUY else "trend_bo30_short",
                    "30m_ema_align",
                    "1h_ema_align",
                ] + d_reasons
                if bo_side is Side.BUY:
                    if e20_4 is not None and e50_4 is not None and e20_4 > e50_4:
                        score += 0.45
                        reasons.append("4h_ema_bull")
                    if macd4_hist > 0:
                        score += 0.25
                        reasons.append("4h_macd_bull")
                    bo_cap = macro_long_cap
                else:
                    if e20_4 is not None and e50_4 is not None and e20_4 < e50_4:
                        score += 0.45
                        reasons.append("4h_ema_bear")
                    if macd4_hist < 0:
                        score += 0.25
                        reasons.append("4h_macd_bear")
                    bo_cap = macro_short_cap
                if vol_ratio_30 >= 1.35:
                    score += 0.30
                    reasons.append("volume_expansion")

                target_lev = bo_cap

                if bo_side is Side.BUY:
                    hard_sl = _q(bar.close - sl_m * atr_dec, tick)
                    risk_f = float(bar.close - hard_sl)
                    tp1_p = _q(Decimal(str(close_f + 1.0 * risk_f)), tick) if self.tp1_frac_trend > ZERO else None
                    tp2_p = _q(Decimal(str(close_f + 3.6 * risk_f)), tick)
                else:
                    hard_sl = _q(bar.close + sl_m * atr_dec, tick)
                    risk_f = float(hard_sl - bar.close)
                    floor_f = float(_safe_short_tp_floor(bar.close, tick))
                    tp1_p = _q(Decimal(str(max(close_f - 1.0 * risk_f, floor_f))), tick) if self.tp1_frac_trend > ZERO else None
                    tp2_p = _q(Decimal(str(max(close_f - 3.6 * risk_f, floor_f))), tick)

                sizing = compute_dynamic_sizing(
                    side=bo_side,
                    ref_entry=bar.close,
                    hard_sl=hard_sl,
                    equity=eq,
                    precision=prec,
                    target_leverage=target_lev,
                    conviction_score=score,
                    conviction_reasons=reasons,
                    global_account_ratio=g_ratio,
                    budget=self.risk_budget,
                )
                if sizing.accepted:
                    return _EntryPlan(
                        side=bo_side,
                        hard_sl=hard_sl,
                        tp1_price=tp1_p,
                        tp2_price=tp2_p,
                        tp1_frac=self.tp1_frac_trend,
                        sizing=sizing,
                        equity_before=eq,
                        meta={
                            "regime": self._regime_state,
                            "engine": "trend_bo30",
                            "trail_act_atr_mult": "1.5",
                            "trail_dist_atr_mult": "2.2",
                        },
                    )

        return None

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
        super().on_bar(ctx, bar)
        if bar.ts < self.eval_start_ts:
            return
        snap = self.feed.snapshot_for_bar(bar, self.exec_timeframe)
        t30 = snap.technicals("30m", groups=["volatility", "momentum"])
        if t30:
            self._prev_rsi_30m = (t30.get("momentum") or {}).get("rsi14")

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        self._peak_price = None
        self._trough_price = None
        if self._last_exit_bar_ts is not None:
            if (bar.ts - self._last_exit_bar_ts) < self.cooldown_bars * 1_800_000:
                return None
        return self._eval_router(ctx, bar, snap)

    def manage_position(
        self,
        ctx: BacktestContext,
        bar: Bar,
        snap: CausalSnapshot,
        side: Side,
        qty: Decimal,
    ) -> Optional[Tuple[str, str, Optional[_EntryPlan]]]:
        tick = self._precision(ctx).price_tick

        if self._peak_price is None:
            self._peak_price = bar.high
        else:
            self._peak_price = max(self._peak_price, bar.high)
        if self._trough_price is None:
            self._trough_price = bar.low
        else:
            self._trough_price = min(self._trough_price, bar.low)

        if not self.pessimistic_sl_first and self.hard_sl is not None:
            hit = (bar.close <= self.hard_sl) if side is Side.BUY else (bar.close >= self.hard_sl)
            if hit:
                reason = "trailing_or_be_sl" if self.tp1_done else "hard_sl"
                return ("close", reason, None)

        if (
            self.pos_meta.get("regime") in ("trend", "chop_defensive")
            and self.entry_price is not None
            and self.hard_sl is not None
        ):
            t30 = snap.technicals("30m", groups=["volatility", "momentum"])
            t4 = snap.technicals("4h", groups=["volatility"])
            atr_30 = ((t30 or {}).get("volatility") or {}).get("atr14")
            atr_4h = ((t4 or {}).get("volatility") or {}).get("atr14") or 0.0
            if atr_30 is not None and atr_30 > 0:
                eff_atr_30 = max(atr_30, 0.35 * atr_4h) if atr_4h > 0 else atr_30
                atr_dec = Decimal(str(eff_atr_30))
                if side is Side.BUY and self._peak_price - self.entry_price >= Decimal("1.5") * atr_dec:
                    trail = _q(self._peak_price - Decimal("2.2") * atr_dec, tick)
                    if trail > self.hard_sl:
                        self.hard_sl = trail
                elif side is Side.SELL and self.entry_price - self._trough_price >= Decimal("1.5") * atr_dec:
                    trail = _q(self._trough_price + Decimal("2.2") * atr_dec, tick)
                    if trail < self.hard_sl:
                        self.hard_sl = trail

        if self.entry_ts is not None and (bar.ts - self.entry_ts) >= 6 * 1_800_000:
            rev = self._eval_router(ctx, bar, snap)
            if rev is not None and rev.side is not side:
                return ("reverse", "regime_router_reverse", rev)

        return None


# ---------------------------------------------------------------------------
# Paradigm 4: Dual30mV3 (30m dual-engine bo30 breakout + pb30 1h-EMA20 pullback)
# ---------------------------------------------------------------------------


class Dual30mV3(SOXLBaseStrategy):
    """30m dual-engine trend strategy: 32-bar breakout (bo30) + 1h-EMA20 pullback (pb30).

    Uses ``eff_atr = max(atr_30, 0.65 * atr_1h)`` for volatility gating, SL/TP2
    geometry, and trailing stop updates, with TP1 = 1.0R (50% partial) and
    1.4 / 2.2 * eff_atr trailing stop.
    """

    exec_timeframe = "30m"
    macro_regime: Optional[str] = None

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = SYMBOL,
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        pessimistic_sl_first: bool = False,
        risk_budget: RiskBudget = RiskBudget(),
        cooldown_bars: int = 6,
        channel_bars: int = 32,
        sl_atr_mult: float = 2.4,
        tp1_r_mult: float = 1.0,
        tp1_frac: Decimal = Decimal("0.5"),
        tp2_atr_mult: float = 6.0,
        trail_act_atr_mult: float = 1.4,
        trail_dist_atr_mult: float = 2.2,
        bo_vol_ratio_long: float = 1.15,
        bo_vol_ratio_short: float = 1.20,
        pb_vol_ratio: float = 0.85,
        pb_zone_atr_mult: float = 0.35,
        rsi4_bo_long_max: float = 59.0,
        rsi4_bo_short_min: float = 35.0,
        rsi4_pb_long_max: float = 62.0,
        rsi4_pb_short_min: float = 36.0,
        enable_bo30: bool = True,
        enable_pb30: bool = True,
        enable_derivatives: bool = True,
        adaptive_4h_tp_trail: bool = False,
        execution_guard: Optional[Any] = None,
        exchange_stop_loss: bool = False,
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
        self.cooldown_bars = int(cooldown_bars)
        self.channel_bars = int(channel_bars)
        self.sl_atr_mult = float(sl_atr_mult)
        self.tp1_r_mult = float(tp1_r_mult)
        self.tp1_frac_cfg = Decimal(tp1_frac)
        self.tp2_atr_mult = float(tp2_atr_mult)
        self.trail_act_atr_mult = float(trail_act_atr_mult)
        self.trail_dist_atr_mult = float(trail_dist_atr_mult)
        self.bo_vol_ratio_long = float(bo_vol_ratio_long)
        self.bo_vol_ratio_short = float(bo_vol_ratio_short)
        self.pb_vol_ratio = float(pb_vol_ratio)
        self.pb_zone_atr_mult = float(pb_zone_atr_mult)
        self.rsi4_bo_long_max = float(rsi4_bo_long_max)
        self.rsi4_bo_short_min = float(rsi4_bo_short_min)
        self.rsi4_pb_long_max = float(rsi4_pb_long_max)
        self.rsi4_pb_short_min = float(rsi4_pb_short_min)
        self.enable_bo30 = bool(enable_bo30)
        self.enable_pb30 = bool(enable_pb30)
        self.enable_derivatives = bool(enable_derivatives)
        self.adaptive_4h_tp_trail = bool(adaptive_4h_tp_trail)
        self.macro_regime = macro_regime.lower().strip() if macro_regime else None
        self._peak_price: Optional[Decimal] = None
        self._trough_price: Optional[Decimal] = None

    def _macro_constraints(self) -> Tuple[bool, bool, Optional[Decimal], Optional[Decimal]]:
        """Map macro_regime to directional & leverage constraints."""
        mr = self.macro_regime
        if mr in ("risk_off_systemic", "liquidity_squeeze"):
            return False, True, Decimal("1.00"), Decimal("1.75")
        if mr in ("rate_shock", "risk_off_broad", "risk_off_mild"):
            return True, True, Decimal("1.00"), None
        if mr == "risk_on":
            return True, True, None, Decimal("1.00")
        return True, True, None, None

    @staticmethod
    def _effective_atr(atr_30: float, atr_1h: Optional[float]) -> float:
        if atr_1h is not None and atr_1h > 0:
            return max(atr_30, 0.65 * atr_1h)
        return atr_30

    def _adaptive_multipliers(self, atr_pctile_4h: Optional[float]) -> Tuple[float, float, float]:
        """Return (tp2_mult, trail_act_mult, trail_dist_mult), optionally adapted by 4h atr_pctile."""
        if not self.adaptive_4h_tp_trail or atr_pctile_4h is None:
            return self.tp2_atr_mult, self.trail_act_atr_mult, self.trail_dist_atr_mult
        if atr_pctile_4h >= 75.0:
            # High-volatility regime: widen trailing slightly to avoid premature shakeout, capture runners
            return self.tp2_atr_mult * 1.15, self.trail_act_atr_mult * 1.15, self.trail_dist_atr_mult * 1.15
        if atr_pctile_4h <= 30.0:
            # Low-volatility regime: lock profits earlier
            return self.tp2_atr_mult * 0.85, self.trail_act_atr_mult * 0.90, self.trail_dist_atr_mult * 0.90
        return self.tp2_atr_mult, self.trail_act_atr_mult, self.trail_dist_atr_mult

    def _eval_dual(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        if _is_blocked_session(bar.ts, asset_profile=getattr(self, "asset_profile", None)):
            return None

        bars30 = snap.bars("30m", limit=self.channel_bars + 2)
        if len(bars30) < self.channel_bars + 1:
            return None

        t30 = snap.technicals("30m", groups=["trend", "momentum", "volatility", "volume"])
        t1 = snap.technicals("1h", groups=["trend", "momentum", "volatility"])
        t4 = snap.technicals("4h", groups=["trend", "momentum", "volatility"])
        if not t30 or not t1 or not t4:
            return None

        atr_30 = (t30.get("volatility") or {}).get("atr14")
        atr_1h = (t1.get("volatility") or {}).get("atr14")
        if atr_30 is None or atr_30 <= 0:
            return None

        eff_atr = self._effective_atr(float(atr_30), float(atr_1h) if atr_1h is not None else None)
        close_f = float(bar.close)
        if close_f <= 0:
            return None
        if (self.sl_atr_mult * eff_atr / close_f) > 0.085:
            return None
        if abs(close_f - float(bar.open)) > 2.6 * float(atr_30):
            return None

        tr30 = t30.get("trend") or {}
        e20_30 = tr30.get("ema20")
        e50_30 = tr30.get("ema50")
        vol_ratio = ((t30.get("volume") or {}).get("vol20") or {}).get("ratio") or 1.0

        tr1 = t1.get("trend") or {}
        e20_1 = tr1.get("ema20")
        e50_1 = tr1.get("ema50")

        tr4 = t4.get("trend") or {}
        mom4 = t4.get("momentum") or {}
        e20_4 = tr4.get("ema20")
        e50_4 = tr4.get("ema50")
        rsi4 = mom4.get("rsi14")
        macd4_hist = (mom4.get("macd") or {}).get("hist")
        atr_pctile_4h = (t4.get("volatility") or {}).get("atr_pctile")

        if (
            e20_30 is None
            or e50_30 is None
            or e20_1 is None
            or e50_1 is None
            or rsi4 is None
        ):
            return None

        bull_30 = e20_30 > e50_30
        bear_30 = e20_30 < e50_30
        bull_1h = e20_1 > e50_1
        bear_1h = e20_1 < e50_1
        bull_4h = (
            (e20_4 is not None and e50_4 is not None and e20_4 > e50_4)
            or (macd4_hist is not None and macd4_hist > 0)
        )
        bear_4h = (
            (e20_4 is not None and e50_4 is not None and e20_4 < e50_4)
            or (macd4_hist is not None and macd4_hist < 0)
        )

        allow_long, allow_short, macro_long_cap, macro_short_cap = self._macro_constraints()
        prior = bars30[-(self.channel_bars + 1) : -1]
        chan_hi = max(b.high for b in prior)
        chan_lo = min(b.low for b in prior)
        prev_bar = bars30[-2]

        chosen_side: Optional[Side] = None
        engine_tag: str = ""

        # Engine 1: bo30 (32-bar breakout)
        if self.enable_bo30:
            if (
                allow_long
                and bull_30
                and bull_1h
                and bull_4h
                and bar.close > chan_hi
                and bar.close > bar.open
                and vol_ratio >= self.bo_vol_ratio_long
                and rsi4 < self.rsi4_bo_long_max
            ):
                chosen_side = Side.BUY
                engine_tag = "bo30"
            elif (
                allow_short
                and bear_30
                and bear_1h
                and bear_4h
                and bar.close < chan_lo
                and bar.close < bar.open
                and vol_ratio >= self.bo_vol_ratio_short
                and rsi4 > self.rsi4_bo_short_min
            ):
                chosen_side = Side.SELL
                engine_tag = "bo30"

        # Engine 2: pb30 (pullback to 1h EMA20 ± 0.35 * atr_30 + rejection/reclaim)
        if chosen_side is None and self.enable_pb30:
            zone_tol = self.pb_zone_atr_mult * float(atr_30)
            if (
                allow_long
                and bull_30
                and bull_1h
                and bull_4h
                and min(float(bar.low), float(prev_bar.low)) <= e20_1 + zone_tol
                and close_f > e20_1
                and close_f > float(bar.open)
                and vol_ratio >= self.pb_vol_ratio
                and self.rsi4_pb_short_min < rsi4 < self.rsi4_pb_long_max
            ):
                chosen_side = Side.BUY
                engine_tag = "pb30"
            elif (
                allow_short
                and bear_30
                and bear_1h
                and bear_4h
                and max(float(bar.high), float(prev_bar.high)) >= e20_1 - zone_tol
                and close_f < e20_1
                and close_f < float(bar.open)
                and vol_ratio >= self.pb_vol_ratio
                and self.rsi4_pb_short_min < rsi4 < self.rsi4_pb_long_max
            ):
                chosen_side = Side.SELL
                engine_tag = "pb30"

        if chosen_side is None:
            return None

        if self.enable_derivatives:
            d_bonus, d_reasons, g_ratio = _derivatives_confluence(snap, chosen_side, tf="1h")
        else:
            d_bonus, d_reasons, g_ratio = 0.0, [], None

        score = 1.2 + d_bonus
        reasons = [f"dual30m_{engine_tag}", "30m_ema_align", "1h_ema_align"] + d_reasons
        if chosen_side is Side.BUY:
            if e20_4 is not None and e50_4 is not None and e20_4 > e50_4:
                score += 0.45
                reasons.append("4h_ema_bull")
            if macd4_hist is not None and macd4_hist > 0:
                score += 0.25
                reasons.append("4h_macd_bull")
            target_lev = macro_long_cap
        else:
            if e20_4 is not None and e50_4 is not None and e20_4 < e50_4:
                score += 0.45
                reasons.append("4h_ema_bear")
            if macd4_hist is not None and macd4_hist < 0:
                score += 0.25
                reasons.append("4h_macd_bear")
            target_lev = macro_short_cap

        if vol_ratio >= 1.35:
            score += 0.30
            reasons.append("volume_expansion")

        prec = self._precision(ctx)
        tick = prec.price_tick
        eq = ctx.equity()
        eff_atr_dec = Decimal(str(eff_atr))
        tp2_mult, _, _ = self._adaptive_multipliers(atr_pctile_4h)

        if chosen_side is Side.BUY:
            hard_sl = _q(bar.close - Decimal(str(self.sl_atr_mult)) * eff_atr_dec, tick)
            risk_dec = bar.close - hard_sl
            tp1 = _q(bar.close + Decimal(str(self.tp1_r_mult)) * risk_dec, tick)
            tp2 = _q(bar.close + Decimal(str(tp2_mult)) * eff_atr_dec, tick)
        else:
            hard_sl = _q(bar.close + Decimal(str(self.sl_atr_mult)) * eff_atr_dec, tick)
            risk_dec = hard_sl - bar.close
            tp_floor = _safe_short_tp_floor(bar.close, tick)
            tp1 = _q(max(bar.close - Decimal(str(self.tp1_r_mult)) * risk_dec, tp_floor), tick)
            tp2 = _q(max(bar.close - Decimal(str(tp2_mult)) * eff_atr_dec, tp_floor), tick)

        sizing = compute_dynamic_sizing(
            side=chosen_side,
            ref_entry=bar.close,
            hard_sl=hard_sl,
            equity=eq,
            precision=prec,
            target_leverage=target_lev,
            conviction_score=score,
            conviction_reasons=reasons,
            global_account_ratio=g_ratio,
            budget=self.risk_budget,
        )
        if not sizing.accepted:
            return None

        return _EntryPlan(
            side=chosen_side,
            hard_sl=hard_sl,
            tp1_price=tp1,
            tp2_price=tp2,
            tp1_frac=self.tp1_frac_cfg,
            sizing=sizing,
            equity_before=eq,
            meta={
                "engine": engine_tag,
                "eff_atr": eff_atr,
                "atr_pctile_4h": atr_pctile_4h,
            },
        )

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        self._peak_price = None
        self._trough_price = None
        if self._last_exit_bar_ts is not None:
            if (bar.ts - self._last_exit_bar_ts) < self.cooldown_bars * 1_800_000:
                return None
        return self._eval_dual(ctx, bar, snap)

    def manage_position(
        self,
        ctx: BacktestContext,
        bar: Bar,
        snap: CausalSnapshot,
        side: Side,
        qty: Decimal,
    ) -> Optional[Tuple[str, str, Optional[_EntryPlan]]]:
        tick = self._precision(ctx).price_tick

        if self._peak_price is None:
            self._peak_price = bar.high
        else:
            self._peak_price = max(self._peak_price, bar.high)
        if self._trough_price is None:
            self._trough_price = bar.low
        else:
            self._trough_price = min(self._trough_price, bar.low)

        if not self.pessimistic_sl_first and self.hard_sl is not None:
            hit = (bar.close <= self.hard_sl) if side is Side.BUY else (bar.close >= self.hard_sl)
            if hit:
                reason = "trailing_or_be_sl" if self.tp1_done else "hard_sl"
                return ("close", reason, None)

        if self.entry_price is not None and self.hard_sl is not None:
            t30 = snap.technicals("30m", groups=["volatility"])
            t1 = snap.technicals("1h", groups=["volatility"])
            t4 = snap.technicals("4h", groups=["volatility"]) if self.adaptive_4h_tp_trail else None
            atr_30 = ((t30 or {}).get("volatility") or {}).get("atr14")
            atr_1h = ((t1 or {}).get("volatility") or {}).get("atr14")
            atr_pctile_4h = ((t4 or {}).get("volatility") or {}).get("atr_pctile")
            if atr_30 is not None and atr_30 > 0:
                eff_atr = self._effective_atr(
                    float(atr_30), float(atr_1h) if atr_1h is not None else None
                )
                _, trail_act_mult, trail_dist_mult = self._adaptive_multipliers(atr_pctile_4h)
                atr_dec = Decimal(str(eff_atr))
                act_dist = Decimal(str(trail_act_mult)) * atr_dec
                trail_dist = Decimal(str(trail_dist_mult)) * atr_dec
                if side is Side.BUY and self._peak_price - self.entry_price >= act_dist:
                    trail = _q(self._peak_price - trail_dist, tick)
                    if trail > self.hard_sl:
                        self.hard_sl = trail
                elif side is Side.SELL and self.entry_price - self._trough_price >= act_dist:
                    trail = _q(self._trough_price + trail_dist, tick)
                    if trail < self.hard_sl:
                        self.hard_sl = trail

        if self.entry_ts is not None and (bar.ts - self.entry_ts) >= self.cooldown_bars * 1_800_000:
            rev = self._eval_dual(ctx, bar, snap)
            if rev is not None and rev.side is not side:
                self._peak_price = None
                self._trough_price = None
                return ("reverse", "dual30m_reverse", rev)

        return None


class Dual30mV3_BO(Dual30mV3):
    """30m breakout-only variant of Dual30mV3 (``enable_pb30=False``)."""

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = SYMBOL,
        eval_start_ts: int = 0,
        eval_end_decision_ts: Optional[int] = None,
        pessimistic_sl_first: bool = False,
        risk_budget: RiskBudget = RiskBudget(),
        cooldown_bars: int = 6,
        channel_bars: int = 32,
        sl_atr_mult: float = 2.4,
        tp1_r_mult: float = 1.0,
        tp1_frac: Decimal = Decimal("0.5"),
        tp2_atr_mult: float = 6.0,
        trail_act_atr_mult: float = 1.4,
        trail_dist_atr_mult: float = 2.2,
        bo_vol_ratio_long: float = 1.15,
        bo_vol_ratio_short: float = 1.20,
        pb_vol_ratio: float = 0.85,
        pb_zone_atr_mult: float = 0.35,
        rsi4_bo_long_max: float = 59.0,
        rsi4_bo_short_min: float = 35.0,
        rsi4_pb_long_max: float = 62.0,
        rsi4_pb_short_min: float = 36.0,
        enable_bo30: bool = True,
        enable_pb30: bool = False,
        enable_derivatives: bool = True,
        adaptive_4h_tp_trail: bool = False,
        execution_guard: Optional[Any] = None,
        exchange_stop_loss: bool = False,
        macro_regime: Optional[str] = None,
    ) -> None:
        super().__init__(
            feed,
            symbol=symbol,
            eval_start_ts=eval_start_ts,
            eval_end_decision_ts=eval_end_decision_ts,
            pessimistic_sl_first=pessimistic_sl_first,
            risk_budget=risk_budget,
            cooldown_bars=cooldown_bars,
            channel_bars=channel_bars,
            sl_atr_mult=sl_atr_mult,
            tp1_r_mult=tp1_r_mult,
            tp1_frac=tp1_frac,
            tp2_atr_mult=tp2_atr_mult,
            trail_act_atr_mult=trail_act_atr_mult,
            trail_dist_atr_mult=trail_dist_atr_mult,
            bo_vol_ratio_long=bo_vol_ratio_long,
            bo_vol_ratio_short=bo_vol_ratio_short,
            pb_vol_ratio=pb_vol_ratio,
            pb_zone_atr_mult=pb_zone_atr_mult,
            rsi4_bo_long_max=rsi4_bo_long_max,
            rsi4_bo_short_min=rsi4_bo_short_min,
            rsi4_pb_long_max=rsi4_pb_long_max,
            rsi4_pb_short_min=rsi4_pb_short_min,
            enable_bo30=enable_bo30,
            enable_pb30=enable_pb30,
            enable_derivatives=enable_derivatives,
            adaptive_4h_tp_trail=adaptive_4h_tp_trail,
            execution_guard=execution_guard,
            exchange_stop_loss=exchange_stop_loss,
            macro_regime=macro_regime,
        )


from .soxl_bear_short import BEAR_SHORT_RISK_BUDGET, Bear_BounceShort_30m
from .soxl_bear_short_c1 import BBSS_C1_4hEMA50_Gate
from .soxl_bull_orb import BMOM_B2_BUDGET, BMOM_B2_Session_ORB_1h

STRATEGY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "Regime_Breakout_OI_Trend": {
        "factory": Regime_Breakout_OI_Trend,
        "exec_timeframe": "1h",
        "description": "1h exec + 4h trend filter + causal channel breakout/breakdown + OI/Taker momentum",
    },
    "Dual_Mode_Regime_Router": {
        "factory": Dual_Mode_Regime_Router,
        "exec_timeframe": "30m",
        "description": "30m exec + 1h momentum + 4h ADX/BB regime router (Trend S/R-flip pullback + range/chop avoidance)",
    },
    "Bear_BounceShort_30m": {
        "factory": Bear_BounceShort_30m,
        "exec_timeframe": "30m",
        "description": "30m bear-market / crash short-only specialist (sweep-low dead-cat trap + US-session 4h supply rejection, V2 audited)",
    },
    "BMOM_B2_Session_ORB_1h": {
        "factory": BMOM_B2_Session_ORB_1h,
        "exec_timeframe": "1h",
        "timeframes": ("30m", "1h", "4h"),
        "description": "1h US Cash Session ORB long (09:30-10:30 ET 30m-aligned on 24x7 perps, FastFund v4.3)",
    },
    "BBSS_C1_4hEMA50_Gate": {
        "factory": BBSS_C1_4hEMA50_Gate,
        "exec_timeframe": "30m",
        "timeframes": ("30m", "1h", "4h"),
        "description": "30m bear-market short with time-scale-invariant 4h EMA50 bear-to-bull structural gate (v4.3)",
    },
}

__all__ = [
    "Regime_Breakout_OI_Trend",
    "Dual_Mode_Regime_Router",
    "Bear_BounceShort_30m",
    "BEAR_SHORT_RISK_BUDGET",
    "BBSS_C1_4hEMA50_Gate",
    "BMOM_B2_BUDGET",
    "BMOM_B2_Session_ORB_1h",
    "STRATEGY_REGISTRY",
]
