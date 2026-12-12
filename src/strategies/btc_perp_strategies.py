# -*- coding: utf-8 -*-
"""Production BTC/USDT Perpetual Orthogonal Champion Strategies (v4.1).

Physically isolated from ``soxl_paradigms.py`` to guarantee 100% zero regression
on existing SOXL strategies. Implements the 3 Stage-2 horse-race champions with
full Stage-3 Must-Fix compliance (P0-1, P0-4, P0-5, P1-3, P1-4):

  1. ``BTCTrendABreakoutStrategy`` (``BTC_TREND_A``, ``BTC_Asym_Macro_Breakout``, 1d)
     - Daily macro-gated Keltner long breakout + selective macro-bear breakdown short.
     - Asymmetric Chandelier stop: 2.6x Daily ATR14 (long) / 1.8x Daily ATR14 (short),
       active immediately on entry (no profit activation gate).
     - Pure OHLCV + 8h funding rate (no ``taker_buy_volume`` dependency).

  2. ``BTCCrisisCVolShortStrategy`` (``BTC_CRISIS_C``, ``BTC_Crisis_VolExpansion_Short``, 4h)
     - Daily macro bull veto + 4h vol-expansion Donchian breakdown short.
     - Gracefully skips ``tbr < 0.49`` sub-condition when ``taker_buy_volume`` is
       unavailable (never approximates via CLV).
     - Panic-exhaustion stop tightening (2.6x -> 1.6x 4h ATR14) via ``UPDATE_SL``
       and structural reclaim exit via ``EXIT``.

  3. ``BTCFlowDPerpCarryStrategy`` (``BTC_FLOW_D``, ``Perp_Flow_Carry_Adaptive``, 4h)
     - Multi-horizon net taker buy imbalance (3d/7d/14d) + 8h funding carry tilt
       (aligned minimum funding history >= 21 settlements, P0-5).
     - Strict Fail-Closed when ``taker_buy_volume`` is missing/invalid (never
       substitutes OHLCV CLV proxy).
     - Fixed initial ``3.5 * ATR18`` hard stop only (``disable_trailing_stop=True``,
       P1-4); exits and reversals handled via ``evaluate_open_position()`` (P0-1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from exbacktest.models import Bar
from exexec.models import ZERO, Side

from .soxl_common import PositionAction, SizingDecision, _EntryPlan, validate_stop_geometry
from .soxl_data import CausalMarketFeed, TF_MS

ONE = Decimal("1")


# PositionAction is defined in .soxl_common and re-exported here for compatibility.


# ---------------------------------------------------------------------------
# Strictly Causal Technical Primitives (Pure NumPy)
# ---------------------------------------------------------------------------


def _ema_last(arr: np.ndarray, span: int) -> float:
    n = len(arr)
    if n == 0:
        return 0.0
    alpha = 2.0 / (span + 1.0)
    val = float(arr[0])
    for i in range(1, n):
        val = alpha * float(arr[i]) + (1.0 - alpha) * val
    return val


def _ema_series(arr: np.ndarray, span: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = float(arr[0])
    for i in range(1, n):
        out[i] = alpha * float(arr[i]) + (1.0 - alpha) * out[i - 1]
    return out


def _atr_sma(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    n = len(closes)
    if n < 2:
        return 0.0
    m = min(n - 1, period)
    h = highs[-m:]
    l = lows[-m:]
    pc = closes[-m - 1 : -1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return float(np.mean(tr))


def _atr_wilder(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    n = len(closes)
    if n < 2:
        return 0.0
    h = highs[1:]
    l = lows[1:]
    pc = closes[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    if len(tr) < period:
        return float(np.mean(tr))
    atr = float(np.mean(tr[:period]))
    alpha = 1.0 / period
    for x in tr[period:]:
        atr = alpha * float(x) + (1.0 - alpha) * atr
    return atr


def _atr_ema(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> float:
    if len(closes) < 2:
        return 0.0
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    if len(tr) == 0:
        return 0.0
    return _ema_last(tr[-max(period * 3, period) :], period)


def _ann_vol(closes: np.ndarray, period: int = 20, periods_per_year: float = 365.0) -> float:
    if len(closes) <= period:
        return 0.60
    seg = closes[-(period + 1) :]
    rets = seg[1:] / np.maximum(seg[:-1], 1e-9) - 1.0
    std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    return max(std * math.sqrt(periods_per_year), 0.10)


def _adx(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    n = len(closes)
    if n < period * 2 + 2:
        return 0.0
    k = min(n, period * 4 + 2)
    h = highs[-k:]
    l = lows[-k:]
    c = closes[-k:]
    up = np.diff(h)
    dn = -np.diff(l)
    plus_dm = np.where((up > dn) & (up > 0.0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0.0), dn, 0.0)
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))

    alpha = 1.0 / period
    atr_v = float(np.mean(tr[:period]))
    pdm = float(np.mean(plus_dm[:period]))
    mdm = float(np.mean(minus_dm[:period]))
    dx_vals: List[float] = []
    for i in range(period, len(tr)):
        atr_v = (1.0 - alpha) * atr_v + alpha * float(tr[i])
        pdm = (1.0 - alpha) * pdm + alpha * float(plus_dm[i])
        mdm = (1.0 - alpha) * mdm + alpha * float(minus_dm[i])
        if atr_v > 1e-12:
            pdi = 100.0 * pdm / atr_v
            mdi = 100.0 * mdm / atr_v
            s = pdi + mdi
            dx_vals.append(100.0 * abs(pdi - mdi) / s if s > 1e-12 else 0.0)
    if len(dx_vals) < period:
        return float(np.mean(dx_vals)) if dx_vals else 0.0
    adx_v = float(np.mean(dx_vals[:period]))
    for v in dx_vals[period:]:
        adx_v = (1.0 - alpha) * adx_v + alpha * v
    return adx_v


def _rsi(closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes[-(period * 3 + 1) :])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_g = float(np.mean(gains[:period]))
    avg_l = float(np.mean(losses[:period]))
    for g, l in zip(gains[period:], losses[period:]):
        avg_g = (avg_g * (period - 1) + float(g)) / period
        avg_l = (avg_l * (period - 1) + float(l)) / period
    if avg_l <= 1e-12:
        return 100.0
    rs = avg_g / avg_l
    return 100.0 - 100.0 / (1.0 + rs)


def _net_tbi(volumes: np.ndarray, taker_buy_volumes: np.ndarray, window: int) -> float:
    v = volumes[-window:]
    tb = taker_buy_volumes[-window:]
    tot_v = float(np.sum(v))
    if tot_v <= 1e-12:
        return 0.0
    return float((2.0 * np.sum(tb) - tot_v) / tot_v)


def _extract_funding_rates(snap: Any, limit: int = 90) -> np.ndarray:
    fn = getattr(snap, "funding_history", None)
    if not callable(fn):
        return np.empty(0, dtype=np.float64)
    rows = fn(limit=limit) or []
    vals: List[float] = []
    for r in rows:
        if isinstance(r, dict):
            v = r.get("funding_rate")
        else:
            v = getattr(r, "funding_rate", None)
        if v is not None:
            vals.append(float(v))
    return np.array(vals, dtype=np.float64)


def _make_entry_plan(
    *,
    ctx: Any,
    side: Side,
    entry_px: float,
    hard_sl: float,
    target_leverage: float,
    reason: str,
    conviction_score: float = 1.0,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[_EntryPlan]:
    ref_dec = Decimal(f"{entry_px:.8f}")
    sl_dec = Decimal(f"{hard_sl:.8f}")
    ok, stop_dist_pct, _reject = validate_stop_geometry(side, ref_dec, sl_dec)
    if not ok or stop_dist_pct is None or stop_dist_pct <= ZERO:
        return None
    eq = Decimal(str(ctx.equity())) if hasattr(ctx, "equity") and callable(ctx.equity) else Decimal("1000")
    lev_dec = Decimal(f"{max(0.05, float(target_leverage)):.4f}")
    notional = eq * lev_dec
    qty = notional / ref_dec if ref_dec > ZERO else ZERO
    sizing = SizingDecision(
        accepted=True,
        reject_reason="",
        side=side,
        ref_entry=ref_dec,
        hard_sl=sl_dec,
        stop_dist_pct=stop_dist_pct,
        requested_leverage=lev_dec,
        target_leverage=lev_dec,
        actual_entry_leverage=lev_dec,
        qty=qty,
        notional=notional,
        conviction_score=float(conviction_score),
        conviction_reasons=(reason,),
        brake_applied=False,
    )
    return _EntryPlan(
        side=side,
        hard_sl=sl_dec,
        tp1_price=None,
        tp2_price=None,
        tp1_frac=ZERO,
        sizing=sizing,
        equity_before=eq,
        meta=dict(meta or {}),
    )


def _bars_to_arrays(bars: Sequence[Bar]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    opens = np.array([float(b.open) for b in bars], dtype=np.float64)
    highs = np.array([float(b.high) for b in bars], dtype=np.float64)
    lows = np.array([float(b.low) for b in bars], dtype=np.float64)
    closes = np.array([float(b.close) for b in bars], dtype=np.float64)
    vols = np.array([float(b.volume) for b in bars], dtype=np.float64)
    return opens, highs, lows, closes, vols


def _pos_side_str(pos: Any) -> Optional[str]:
    if pos is None:
        return None
    side = getattr(pos, "side", None)
    if isinstance(side, str):
        s = side.strip().lower()
        if s in ("long", "buy", "+1", "1"):
            return "long"
        if s in ("short", "sell", "-1"):
            return "short"
    qty = getattr(pos, "qty", None)
    if qty is not None:
        qd = Decimal(str(qty))
        if qd > ZERO:
            return "long"
        if qd < ZERO:
            return "short"
    return None


# ---------------------------------------------------------------------------
# Strategy 1: BTCTrendABreakoutStrategy (BTC_TREND_A)
# ---------------------------------------------------------------------------


class BTCTrendABreakoutStrategy:
    """Champion A: Daily Macro-Gated Keltner Breakout + Selective Crisis Short."""

    canonical_id: str = "BTC_TREND_A"
    strategy_name: str = "BTC_Asym_Macro_Breakout"
    exec_timeframe: str = "1d"
    timeframes: Tuple[str, ...] = ("1h", "1d")
    requires_taker_buy_volume: bool = False
    fail_closed_without_taker_buy_volume: bool = False

    def __init__(
        self,
        feed: Optional[CausalMarketFeed] = None,
        *,
        symbol: str = "BTC/USDT:USDT",
        eval_start_ts: int = 0,
        ema_fast: int = 20,
        ema_macro: int = 80,
        band_long: float = 0.8,
        exit_long: float = 0.4,
        trail_atr_long: float = 2.6,
        short_dc: int = 20,
        short_adx_min: float = 25.0,
        short_scale: float = 0.50,
        trail_atr_short: float = 1.8,
        target_vol: float = 0.75,
        max_risk_per_trade: float = 0.12,
        funding_cap_bps: float = 4.0,
        max_leverage: float = 3.0,
        asset_profile: Optional[Any] = None,
        **_kwargs: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = eval_start_ts
        self.ema_fast = ema_fast
        self.ema_macro = ema_macro
        self.band_long = band_long
        self.exit_long = exit_long
        self.trail_atr_long = trail_atr_long
        self.short_dc = short_dc
        self.short_adx_min = short_adx_min
        self.short_scale = short_scale
        self.trail_atr_short = trail_atr_short
        self.target_vol = target_vol
        self.max_risk_per_trade = max_risk_per_trade
        self.funding_cap_bps = funding_cap_bps
        self.max_leverage = max_leverage
        self.asset_profile = asset_profile
        self._last_exit_bar_ts: Optional[int] = None

    def _compute_indicators(self, snap: Any) -> Optional[Dict[str, float]]:
        bars_1d = snap.bars("1d", limit=max(self.ema_macro * 4, 120))
        if len(bars_1d) < max(self.ema_macro, 40):
            return None
        _, h1d, l1d, c1d, _ = _bars_to_arrays(bars_1d)
        px = float(c1d[-1])
        ef = _ema_last(c1d, self.ema_fast)
        em = _ema_last(c1d, self.ema_macro)
        n_hl = min(len(c1d), 60)
        atr = _atr_sma(h1d[-n_hl:], l1d[-n_hl:], c1d[-n_hl:], 14)
        if atr <= 0.0:
            return None
        rv = _ann_vol(c1d, 20, 365.0)
        adx = _adx(h1d[-n_hl:], l1d[-n_hl:], c1d[-n_hl:], 14)
        dc_lo = float(np.min(l1d[-(self.short_dc + 1) : -1]))
        dc_ex_hi = float(np.max(h1d[-(10 + 1) : -1]))
        fr_arr = _extract_funding_rates(snap, limit=90)
        fr9 = fr_arr[-9:] if len(fr_arr) > 0 else fr_arr
        avg_fr_bps = float(np.mean(fr9)) * 10000.0 if len(fr9) > 0 else 0.0

        vol_lev = self.target_vol / rv
        stop_pct_l = max((self.trail_atr_long * atr) / px, 0.02)
        long_lev = max(0.30, min(self.max_leverage, vol_lev, self.max_risk_per_trade / stop_pct_l))
        if avg_fr_bps > self.funding_cap_bps:
            long_lev *= 0.65

        stop_pct_s = max((self.trail_atr_short * atr) / px, 0.02)
        short_lev = min(
            self.max_leverage * self.short_scale,
            vol_lev * self.short_scale,
            (self.max_risk_per_trade * 0.60) / stop_pct_s,
        )
        return {
            "px": px,
            "ef": ef,
            "em": em,
            "atr": atr,
            "rv": rv,
            "adx": adx,
            "dc_lo": dc_lo,
            "dc_ex_hi": dc_ex_hi,
            "avg_fr_bps": avg_fr_bps,
            "long_lev": long_lev,
            "short_lev": max(0.10, short_lev),
        }

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        ind = self._compute_indicators(snap)
        if ind is None:
            return None
        px = ind["px"]
        ef = ind["ef"]
        em = ind["em"]
        atr = ind["atr"]

        # Long Entry: Macro Bull Gate + Keltner Breakout
        if px > em and px > ef + self.band_long * atr:
            sl = px - self.trail_atr_long * atr
            return _make_entry_plan(
                ctx=ctx,
                side=Side.BUY,
                entry_px=px,
                hard_sl=sl,
                target_leverage=ind["long_lev"],
                reason="ENTER_LONG",
                conviction_score=1.0,
                meta={
                    "trail_dist_atr_mult": str(self.trail_atr_long),
                    "disable_trail_activation": True,
                    "ema20": ef,
                    "ema80": em,
                    "atr14": atr,
                },
            )

        # Ultra-Selective Macro Bear Breakdown Short
        if ef < em * 0.96 and px < ind["dc_lo"] and ind["adx"] >= self.short_adx_min:
            sl = px + self.trail_atr_short * atr
            return _make_entry_plan(
                ctx=ctx,
                side=Side.SELL,
                entry_px=px,
                hard_sl=sl,
                target_leverage=ind["short_lev"],
                reason="ENTER_SHORT",
                conviction_score=1.0,
                meta={
                    "trail_dist_atr_mult": str(self.trail_atr_short),
                    "disable_trail_activation": True,
                    "ema20": ef,
                    "ema80": em,
                    "atr14": atr,
                    "adx14": ind["adx"],
                },
            )
        return None

    def evaluate_open_position(
        self,
        ctx: Any,
        bar: Bar,
        snap: Any,
        pos: Any,
    ) -> PositionAction:
        side = _pos_side_str(pos)
        if side is None:
            return PositionAction(action="HOLD", reason="flat_position")
        ind = self._compute_indicators(snap)
        if ind is None:
            return PositionAction(action="HOLD", reason="insufficient_bars")

        px = ind["px"]
        ef = ind["ef"]
        atr = ind["atr"]
        entry_px = float(getattr(pos, "entry_price", ZERO) or ZERO)
        cur_sl = float(pos.hard_sl) if getattr(pos, "hard_sl", None) is not None else None
        since_ts = int(
            getattr(pos, "opened_ts_ms", 0)
            or getattr(pos, "entry_ts_ms", 0)
            or getattr(pos, "updated_ts_ms", 0)
            or 0
        )

        bars_1h = snap.bars("1h", limit=168) or []
        bars_1d = snap.bars("1d", limit=120) or []
        persisted_peak_raw = getattr(pos, "peak_favorable_price", None)
        persisted_peak: Optional[float] = None
        if persisted_peak_raw is not None:
            try:
                _pf = float(persisted_peak_raw)
                if math.isfinite(_pf) and _pf > 0.0:
                    persisted_peak = _pf
            except (TypeError, ValueError):
                persisted_peak = None

        if side == "long":
            excursion_hi = max(entry_px, float(bar.high), px)
            if persisted_peak is not None:
                excursion_hi = max(excursion_hi, persisted_peak)
            for b1d in bars_1d:
                if b1d.ts >= since_ts:
                    excursion_hi = max(excursion_hi, float(b1d.high))
            for b1h in bars_1h:
                if b1h.ts >= since_ts:
                    excursion_hi = max(excursion_hi, float(b1h.high))
            new_sl = excursion_hi - self.trail_atr_long * atr
            eff_sl = max(cur_sl, new_sl) if cur_sl is not None else new_sl
            if px < ef - self.exit_long * atr or px < eff_sl:
                return PositionAction(action="EXIT", reason="EXIT_LONG")
            if cur_sl is None or (eff_sl - cur_sl) / max(cur_sl, 1e-9) > 0.001:
                if eff_sl < px:
                    return PositionAction(
                        action="UPDATE_SL",
                        new_stop_loss=Decimal(f"{eff_sl:.8f}"),
                        reason="TRAIL_LONG",
                        meta={"peak_favorable_price": f"{excursion_hi:.8f}"},
                    )
            return PositionAction(
                action="HOLD",
                reason="HOLD_LONG",
                meta={"peak_favorable_price": f"{excursion_hi:.8f}"},
            )

        # Short position management
        excursion_lo = min(entry_px if entry_px > 0 else px, float(bar.low), px)
        if persisted_peak is not None:
            excursion_lo = min(excursion_lo, persisted_peak)
        for b1d in bars_1d:
            if b1d.ts >= since_ts:
                excursion_lo = min(excursion_lo, float(b1d.low))
        for b1h in bars_1h:
            if b1h.ts >= since_ts:
                excursion_lo = min(excursion_lo, float(b1h.low))
        new_sl = excursion_lo + self.trail_atr_short * atr
        eff_sl = min(cur_sl, new_sl) if cur_sl is not None else new_sl
        if px > ind["dc_ex_hi"] or px > ef or px > eff_sl:
            return PositionAction(action="EXIT", reason="EXIT_SHORT")
        if cur_sl is None or (cur_sl - eff_sl) / max(cur_sl, 1e-9) > 0.001:
            if eff_sl > px:
                return PositionAction(
                    action="UPDATE_SL",
                    new_stop_loss=Decimal(f"{eff_sl:.8f}"),
                    reason="TRAIL_SHORT",
                    meta={"peak_favorable_price": f"{excursion_lo:.8f}"},
                )
        return PositionAction(
            action="HOLD",
            reason="HOLD_SHORT",
            meta={"peak_favorable_price": f"{excursion_lo:.8f}"},
        )


# ---------------------------------------------------------------------------
# Strategy 2: BTCCrisisCVolShortStrategy (BTC_CRISIS_C)
# ---------------------------------------------------------------------------


class BTCCrisisCVolShortStrategy:
    """Champion C: Macro-Filtered 4h Volatility-Expansion Breakdown Short."""

    canonical_id: str = "BTC_CRISIS_C"
    strategy_name: str = "BTC_Crisis_VolExpansion_Short"
    exec_timeframe: str = "4h"
    timeframes: Tuple[str, ...] = ("4h", "1d")
    requires_taker_buy_volume: bool = True
    fail_closed_without_taker_buy_volume: bool = False

    def __init__(
        self,
        feed: Optional[CausalMarketFeed] = None,
        *,
        symbol: str = "BTC/USDT:USDT",
        eval_start_ts: int = 0,
        donchian_n: int = 30,
        vol_exp_ratio: float = 1.25,
        atr_sl_mult: float = 2.6,
        tight_sl_mult: float = 1.6,
        min_fr_entry: float = -0.0002,
        panic_fr_thresh: float = -0.00025,
        tbr_max: float = 0.49,
        ret7d_max: float = -0.02,
        target_ann_vol: float = 0.75,
        min_lev: float = 0.80,
        max_leverage: float = 3.0,
        cooldown_bars: int = 4,
        asset_profile: Optional[Any] = None,
        **_kwargs: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = eval_start_ts
        self.donchian_n = donchian_n
        self.vol_exp_ratio = vol_exp_ratio
        self.atr_sl_mult = float(atr_sl_mult)
        self.tight_sl_mult = float(tight_sl_mult)
        self.min_fr_entry = min_fr_entry
        self.panic_fr_thresh = panic_fr_thresh
        self.tbr_max = tbr_max
        self.ret7d_max = ret7d_max
        self.target_ann_vol = target_ann_vol
        self.min_lev = min_lev
        self.max_leverage = max_leverage
        self.cooldown_4h = int(cooldown_bars)
        self.asset_profile = asset_profile
        self._last_exit_bar_ts: Optional[int] = None

    def _compute_features(self, snap: Any) -> Optional[Dict[str, Any]]:
        bars_4h = snap.bars("4h", limit=120)
        bars_1d = snap.bars("1d", limit=80)
        if len(bars_4h) < 120 or len(bars_1d) < 65:
            return None

        o4, h4, l4, c4, v4 = _bars_to_arrays(bars_4h)
        _, _, _, c1d, _ = _bars_to_arrays(bars_1d)

        ema_d20_ser = _ema_series(c1d, 20)
        ema_d50_ser = _ema_series(c1d, 50)
        ema_d20 = float(ema_d20_ser[-1])
        ema_d20_prev5 = float(ema_d20_ser[-6])
        ema_d50 = float(ema_d50_ser[-1])

        cur_close = float(c4[-1])
        cur_low = float(l4[-1])
        cur_open = float(o4[-1])

        atr_fast = _atr_wilder(h4[-30:], l4[-30:], c4[-30:], 7)
        atr_slow = _atr_wilder(h4[-90:], l4[-90:], c4[-90:], 42)
        atr14 = _atr_wilder(h4[-50:], l4[-50:], c4[-50:], 14)
        if atr14 <= 0.0:
            return None

        ema4_20 = _ema_last(c4[-80:], 20)
        ema4_60 = _ema_last(c4[-120:], 60)
        rets4 = np.diff(c4[-31:]) / np.maximum(c4[-31:-1], 1e-12)
        rv_ann = max(float(np.std(rets4, ddof=1)) * math.sqrt(6.0 * 365.0), 0.30)

        fr_arr = _extract_funding_rates(snap, limit=90)
        last_fr = float(fr_arr[-1]) if len(fr_arr) > 0 else 0.0

        latest_4h = bars_4h[-1]
        tbv_raw = getattr(latest_4h, "taker_buy_volume", None)
        tbr: Optional[float] = None
        if tbv_raw is not None and float(tbv_raw) > 0.0 and float(v4[-1]) > 0.0:
            tbr = float(tbv_raw) / float(v4[-1])

        return {
            "bars_4h": bars_4h,
            "c4": c4,
            "l4": l4,
            "cur_close": cur_close,
            "cur_low": cur_low,
            "cur_open": cur_open,
            "ema_d20": ema_d20,
            "ema_d20_prev5": ema_d20_prev5,
            "ema_d50": ema_d50,
            "atr_fast": atr_fast,
            "atr_slow": atr_slow,
            "atr14": atr14,
            "ema4_20": ema4_20,
            "ema4_60": ema4_60,
            "rv_ann": rv_ann,
            "last_fr": last_fr,
            "tbr": tbr,
            "ret_7d": cur_close / max(float(c1d[-7]), 1e-12) - 1.0,
            "prior_low": float(np.min(l4[-(self.donchian_n + 1) : -1])),
        }

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        if self._last_exit_bar_ts is not None and self.cooldown_4h > 0:
            if (int(bar.ts) - int(self._last_exit_bar_ts)) < self.cooldown_4h * TF_MS["4h"]:
                return None

        feat = self._compute_features(snap)
        if feat is None:
            return None

        if feat["last_fr"] < self.min_fr_entry:
            return None
        if feat["cur_close"] >= feat["ema_d50"] or feat["ema_d20"] >= feat["ema_d20_prev5"]:
            return None

        vol_ratio = feat["atr_fast"] / max(feat["atr_slow"], 1e-9)
        tbr = feat["tbr"]
        # P1-3: gracefully skip tbr sub-condition when taker_buy_volume is missing
        tbr_ok = True if tbr is None else (tbr < self.tbr_max)

        if (
            feat["cur_close"] < feat["prior_low"]
            and feat["cur_close"] < feat["ema4_60"]
            and vol_ratio >= self.vol_exp_ratio
            and feat["cur_close"] < feat["cur_open"]
            and tbr_ok
            and feat["ret_7d"] < self.ret7d_max
        ):
            carry_mult = 1.10 if feat["last_fr"] >= 0.0001 else 1.0
            lev = min(
                self.max_leverage,
                max(self.min_lev, (self.target_ann_vol / feat["rv_ann"]) * carry_mult),
            )
            init_stop = feat["cur_close"] + self.atr_sl_mult * feat["atr14"]
            return _make_entry_plan(
                ctx=ctx,
                side=Side.SELL,
                entry_px=feat["cur_close"],
                hard_sl=init_stop,
                target_leverage=lev,
                reason="VOL_CRASH_BREAK",
                conviction_score=1.0,
                meta={
                    "trail_dist_atr_mult": str(self.atr_sl_mult),
                    "disable_trail_activation": True,
                    "tbv_degraded": tbr is None,
                    "vol_ratio": round(vol_ratio, 4),
                },
            )
        return None

    def evaluate_open_position(
        self,
        ctx: Any,
        bar: Bar,
        snap: Any,
        pos: Any,
    ) -> PositionAction:
        side = _pos_side_str(pos)
        if side != "short":
            return PositionAction(action="HOLD", reason="not_short")
        feat = self._compute_features(snap)
        if feat is None:
            return PositionAction(action="HOLD", reason="insufficient_bars")

        cur_close = feat["cur_close"]
        if cur_close > feat["ema4_20"] * 1.015 and cur_close > feat["ema4_60"]:
            return PositionAction(action="EXIT", reason="STRUCT_RECLAIM")

        entry_px = float(getattr(pos, "entry_price", ZERO) or ZERO)
        since_ts = int(
            getattr(pos, "opened_ts_ms", 0)
            or getattr(pos, "entry_ts_ms", 0)
            or getattr(pos, "updated_ts_ms", 0)
            or 0
        )
        lowest_since = feat["cur_low"]
        if entry_px > 0:
            lowest_since = min(lowest_since, entry_px)
        for b4 in feat["bars_4h"]:
            if b4.ts >= since_ts:
                lowest_since = min(lowest_since, float(b4.low))

        rsi4 = _rsi(feat["c4"], 14)
        mult = self.atr_sl_mult
        in_profit = entry_px > 0 and (cur_close < entry_px * 0.96)
        tightened = False
        if in_profit and (feat["last_fr"] < self.panic_fr_thresh or rsi4 < 20.0):
            mult = self.tight_sl_mult
            tightened = True

        cand_stop = lowest_since + mult * feat["atr14"]
        cur_sl = float(pos.hard_sl) if getattr(pos, "hard_sl", None) is not None else None
        if cur_sl is None:
            if cand_stop > cur_close:
                return PositionAction(
                    action="UPDATE_SL",
                    new_stop_loss=Decimal(f"{cand_stop:.8f}"),
                    reason="PANIC_TIGHTEN_SL" if tightened else "TRAIL_UPDATE",
                )
        else:
            new_sl = min(cur_sl, cand_stop)
            if (cur_sl - new_sl) / max(cur_sl, 1e-9) > 0.001 and new_sl > cur_close:
                return PositionAction(
                    action="UPDATE_SL",
                    new_stop_loss=Decimal(f"{new_sl:.8f}"),
                    reason="PANIC_TIGHTEN_SL" if tightened else "TRAIL_UPDATE",
                )
        return PositionAction(action="HOLD", reason="HOLD_SHORT")


# ---------------------------------------------------------------------------
# Strategy 3: BTCFlowDPerpCarryStrategy (BTC_FLOW_D)
# ---------------------------------------------------------------------------


class BTCFlowDPerpCarryStrategy:
    """Champion D: Perpetual Orderflow Imbalance + 8h Funding Carry + Vol-Squeeze."""

    canonical_id: str = "BTC_FLOW_D"
    strategy_name: str = "Perp_Flow_Carry_Adaptive"
    exec_timeframe: str = "4h"
    timeframes: Tuple[str, ...] = ("4h",)
    requires_taker_buy_volume: bool = True
    fail_closed_without_taker_buy_volume: bool = True
    min_funding_history: int = 21  # P0-5: aligned to fr_7d = mean(fr_arr[-21:])

    def __init__(
        self,
        feed: Optional[CausalMarketFeed] = None,
        *,
        symbol: str = "BTC/USDT:USDT",
        eval_start_ts: int = 0,
        enter_th: float = 0.60,
        exit_th: float = 0.05,
        target_vol: float = 0.38,
        sl_atr: float = 3.5,
        fr_high_th: float = 0.00025,
        fr_neg_weight: float = 0.45,
        fr_high_weight: float = 0.45,
        max_leverage: float = 3.0,
        asset_profile: Optional[Any] = None,
        **_kwargs: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = eval_start_ts
        self.enter_th = enter_th
        self.exit_th = exit_th
        self.target_vol = target_vol
        self.sl_atr = float(sl_atr)
        self.fr_high_th = fr_high_th
        self.fr_neg_weight = fr_neg_weight
        self.fr_high_weight = fr_high_weight
        self.max_leverage = max_leverage
        self.asset_profile = asset_profile
        self._last_exit_bar_ts: Optional[int] = None
        self.last_data_degraded: bool = False

    def _compute_state(self, snap: Any) -> Optional[Dict[str, Any]]:
        self.last_data_degraded = False
        bars_4h = snap.bars("4h", limit=100)
        if len(bars_4h) < 100:
            return None

        # P0-5 + P1-07: strict real-time Fail-Closed on last 3 bars; historical single-point gaps
        # (missing ratio <= 2% and outside the latest 3 bars) are skipped neutrally instead of poisoning
        # the entire 14-day lookback window (NEVER CLV proxy).
        def _tbv_is_valid(bar_obj: Any) -> bool:
            raw_tbv = getattr(bar_obj, "taker_buy_volume", None)
            if raw_tbv is None:
                return False
            try:
                val = float(raw_tbv)
            except (TypeError, ValueError):
                return False
            return math.isfinite(val) and val > 0.0

        recent_tbv_bars = bars_4h[-84:]
        last3_has_missing = any(not _tbv_is_valid(b) for b in bars_4h[-3:])
        missing_recent = sum(1 for b in recent_tbv_bars if not _tbv_is_valid(b))
        missing_ratio = missing_recent / float(len(recent_tbv_bars)) if recent_tbv_bars else 1.0
        if last3_has_missing or missing_ratio > 0.02:
            self.last_data_degraded = True
            return None

        fr_arr = _extract_funding_rates(snap, limit=90)
        if len(fr_arr) < self.min_funding_history:
            return None

        _, h, l, c, v = _bars_to_arrays(bars_4h)
        tb_valid_mask = np.array([_tbv_is_valid(b) for b in bars_4h], dtype=bool)
        tb = np.array(
            [
                float(getattr(b, "taker_buy_volume", ZERO) or ZERO) if ok else 0.0
                for b, ok in zip(bars_4h, tb_valid_mask)
            ],
            dtype=np.float64,
        )
        v_eff = np.where(tb_valid_mask, v, 0.0)
        px = float(c[-1])

        tbi_3d = _net_tbi(v_eff, tb, 18)
        tbi_7d = _net_tbi(v_eff, tb, 42)
        tbi_14d = _net_tbi(v_eff, tb, 84)
        score = (
            0.45 * (tbi_3d / 0.025)
            + 0.35 * (tbi_7d / 0.020)
            + 0.20 * (tbi_14d / 0.018)
        )

        fr_3d = float(np.mean(fr_arr[-9:]))
        fr_7d = float(np.mean(fr_arr[-21:]))
        if fr_3d < 0.0:
            score += min(1.0, abs(fr_3d) / 0.00010) * self.fr_neg_weight
        elif fr_7d > self.fr_high_th:
            score -= min(1.0, (fr_7d - self.fr_high_th) / 0.00025) * self.fr_high_weight

        std20 = float(np.std(c[-20:]))
        atr18 = _atr_ema(h, l, c, 18)
        atr72 = _atr_ema(h, l, c, 72)
        if atr18 <= 0.0:
            return None
        vol_ratio = atr18 / max(atr72, 1e-9)

        # Deterministic squeeze count over last 3 bars (stateless/restart-safe)
        prev_sq = 0
        for offset in (2, 1):
            c_sub = c[:-offset]
            h_sub = h[:-offset]
            l_sub = l[:-offset]
            if len(c_sub) >= 75:
                s20 = float(np.std(c_sub[-20:]))
                a18 = _atr_ema(h_sub, l_sub, c_sub, 18)
                a72 = _atr_ema(h_sub, l_sub, c_sub, 72)
                vr = a18 / max(a72, 1e-9)
                if (2.0 * s20 < 1.55 * a18) or (vr < 0.88):
                    prev_sq += 1
                else:
                    prev_sq = 0

        rets = np.diff(c[-37:]) / np.maximum(c[-37:-1], 1e-12)
        ann_vol = float(np.std(rets, ddof=1) * math.sqrt(6.0 * 365.0))
        base_lev = self.target_vol / max(ann_vol, 0.18)

        if vol_ratio > 1.30:
            regime_mult = 0.85
        elif prev_sq >= 2 or vol_ratio < 0.92:
            regime_mult = 1.05
        else:
            regime_mult = 1.00
        lev = min(self.max_leverage, max(0.35, base_lev * regime_mult))

        return {
            "px": px,
            "score": score,
            "atr18": atr18,
            "lev": lev,
            "vol_ratio": vol_ratio,
            "fr_3d": fr_3d,
            "fr_7d": fr_7d,
        }

    def _build_plan(self, ctx: Any, side: Side, state: Dict[str, Any], reason: str) -> Optional[_EntryPlan]:
        px = state["px"]
        atr18 = state["atr18"]
        sl = (px - self.sl_atr * atr18) if side is Side.BUY else (px + self.sl_atr * atr18)
        return _make_entry_plan(
            ctx=ctx,
            side=side,
            entry_px=px,
            hard_sl=sl,
            target_leverage=state["lev"],
            reason=reason,
            conviction_score=abs(state["score"]),
            meta={
                # P1-4: BTC_FLOW_D uses fixed initial 3.5*ATR18 hard SL only (no trailing stop)
                "disable_trailing_stop": True,
                "trail_dist_atr_mult": None,
                "score": round(state["score"], 4),
            },
        )

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        st = self._compute_state(snap)
        if st is None:
            return None
        score = st["score"]
        if score > self.enter_th:
            return self._build_plan(ctx, Side.BUY, st, "PFCA_LONG")
        if score < -self.enter_th:
            return self._build_plan(ctx, Side.SELL, st, "PFCA_SHORT")
        return None

    def evaluate_open_position(
        self,
        ctx: Any,
        bar: Bar,
        snap: Any,
        pos: Any,
    ) -> PositionAction:
        side = _pos_side_str(pos)
        if side is None:
            return PositionAction(action="HOLD", reason="flat_position")
        st = self._compute_state(snap)
        if st is None:
            if self.last_data_degraded:
                return PositionAction(
                    action="HOLD",
                    reason="data_degraded_hold_hard_sl",
                    meta={"data_degraded": True},
                )
            return PositionAction(action="HOLD", reason="insufficient_data")

        score = st["score"]
        if side == "long":
            if score < -self.enter_th * 0.90:
                rev_plan = self._build_plan(ctx, Side.SELL, st, "PFCA_REVERSE_SHORT")
                if rev_plan is not None:
                    return PositionAction(
                        action="REVERSE",
                        reverse_plan=rev_plan,
                        reason="PFCA_REVERSE_SHORT",
                    )
                return PositionAction(action="EXIT", reason="FLOW_CARRY_EXIT")
            if score < self.exit_th:
                return PositionAction(action="EXIT", reason="FLOW_CARRY_EXIT")
            return PositionAction(action="HOLD", reason="HOLD_LONG")

        # Short position
        if score > self.enter_th * 0.90:
            rev_plan = self._build_plan(ctx, Side.BUY, st, "PFCA_REVERSE_LONG")
            if rev_plan is not None:
                return PositionAction(
                    action="REVERSE",
                    reverse_plan=rev_plan,
                    reason="PFCA_REVERSE_LONG",
                )
            return PositionAction(action="EXIT", reason="FLOW_CARRY_EXIT")
        if score > -self.exit_th:
            return PositionAction(action="EXIT", reason="FLOW_CARRY_EXIT")
        return PositionAction(action="HOLD", reason="HOLD_SHORT")


# ---------------------------------------------------------------------------
# Production Strategy Registry Export (P0-4)
# ---------------------------------------------------------------------------

BTC_STRATEGY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "BTC_Asym_Macro_Breakout": {
        "factory": BTCTrendABreakoutStrategy,
        "exec_timeframe": "1d",
        "timeframes": ("1h", "1d"),
        "slug": "btctrend",
        "canonical_id": "BTC_TREND_A",
        "trailing_atr_mult": Decimal("2.6"),
        "trailing_activation_atr_mult": None,
        "requires_taker_buy_volume": False,
        "fail_closed_without_taker_buy_volume": False,
        "description": "BTC 1d Macro-Gated Keltner Breakout + Selective Crisis Short",
    },
    "BTC_Crisis_VolExpansion_Short": {
        "factory": BTCCrisisCVolShortStrategy,
        "exec_timeframe": "4h",
        "timeframes": ("4h", "1d"),
        "slug": "btccris",
        "canonical_id": "BTC_CRISIS_C",
        "trailing_atr_mult": Decimal("2.6"),
        "trailing_activation_atr_mult": None,
        "requires_taker_buy_volume": True,
        "fail_closed_without_taker_buy_volume": False,
        "description": "BTC 4h Macro-Filtered Volatility-Expansion Breakdown Short",
    },
    "Perp_Flow_Carry_Adaptive": {
        "factory": BTCFlowDPerpCarryStrategy,
        "exec_timeframe": "4h",
        "timeframes": ("4h",),
        "slug": "btcflow",
        "canonical_id": "BTC_FLOW_D",
        "trailing_atr_mult": None,
        "trailing_activation_atr_mult": None,
        "requires_taker_buy_volume": True,
        "fail_closed_without_taker_buy_volume": True,
        "description": "BTC 4h Perpetual Taker Flow Imbalance + 8h Funding Carry Adaptive",
    },
}

__all__ = [
    "PositionAction",
    "BTCTrendABreakoutStrategy",
    "BTCCrisisCVolShortStrategy",
    "BTCFlowDPerpCarryStrategy",
    "BTC_STRATEGY_REGISTRY",
]
