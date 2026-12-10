# -*- coding: utf-8 -*-
"""Production ETH/USDT Perpetual 7-Strategy Orthogonal Suite (v4.2).

Physically isolated from ``soxl_paradigms.py`` and ``btc_perp_strategies.py`` to
guarantee 100% zero regression on existing SOXL and BTC strategies. Implements
all 7 locked Stage-4B strategies (``locked_params_final.json``) with full P0/P1
compliance:

  1. ``ETHTrendA1KeltnerStrategy`` (``ETH_TREND_A1``, ``ETH_MTF_Keltner_Asym``, 1h)
  2. ``ETHCrisisC1BreakdownShortStrategy`` (``ETH_CRISIS_C1``, ``ETH_Crisis_Breakdown_Short``, 1h)
  3. ``ETHBearC2MainwaveShortStrategy`` (``ETH_BEAR_C2``, ``ETH_Bear_Mainwave_Short``, 1h)
  4. ``ETHFlowD1OFIFundingStrategy`` (``ETH_FLOW_D1``, ``ETH_OFI_Funding_Momentum``, 1h)
  5. ``ETHFundingD2SqueezeStrategy`` (``ETH_FUND_D2``, ``ETH_Funding_Crowding_Squeeze``, 1h)
  6. ``ETHCrossAssetE1EMARSStrategy`` (``ETH_XASSET_E1``, ``ETH_CrossAsset_EMA_RS``, 1d)
  7. ``ETHVolSqueezeF1BBKCStrategy`` (``ETH_SQUEEZE_F1``, ``ETH_BBKC_Squeeze_MTF``, 4h)
"""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from exbacktest.models import Bar
from exexec.models import ZERO, Side

from .btc_perp_strategies import (
    PositionAction,
    _bars_to_arrays,
    _ema_last,
    _ema_series,
    _make_entry_plan,
    _pos_side_str,
)
from .soxl_common import _EntryPlan
from .soxl_data import CausalMarketFeed, TF_MS

ONE = Decimal("1")
HOUR_MS = 3_600_000


# ---------------------------------------------------------------------------
# Strictly Causal ETH Technical Primitives (Pure NumPy, Pandas-Parity)
# ---------------------------------------------------------------------------


def _true_range_series(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> np.ndarray:
    n = len(closes)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = float(highs[0] - lows[0])
    if n > 1:
        pc = closes[:-1]
        tr[1:] = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(np.abs(highs[1:] - pc), np.abs(lows[1:] - pc)),
        )
    return tr


def _atr_wilder_ewm(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int
) -> float:
    """Wilder ATR matching ``tr.ewm(alpha=1/period, adjust=False).mean()``."""
    tr = _true_range_series(highs, lows, closes)
    if len(tr) == 0:
        return 0.0
    alpha = 1.0 / float(max(1, period))
    val = float(tr[0])
    for x in tr[1:]:
        val = alpha * float(x) + (1.0 - alpha) * val
    return val


def _atr_ema_last(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, span: int
) -> float:
    """EMA ATR matching ``tr.ewm(span=span, adjust=False).mean()``."""
    tr = _true_range_series(highs, lows, closes)
    if len(tr) == 0:
        return 0.0
    return _ema_last(tr, span)


def _atr_sma_last(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, window: int
) -> float:
    tr = _true_range_series(highs, lows, closes)
    if len(tr) == 0:
        return 0.0
    w = min(len(tr), max(1, window))
    return float(np.mean(tr[-w:]))


def _rolling_log_rv(
    closes: np.ndarray, window: int, min_periods: int, ann_factor: float, fallback: float
) -> float:
    if len(closes) < min_periods + 1:
        return fallback
    seg = closes[-(window + 1) :]
    log_rets = np.diff(np.log(np.maximum(seg, 1e-12)))
    if len(log_rets) < min_periods:
        return fallback
    val = float(np.std(log_rets, ddof=1) * math.sqrt(ann_factor))
    return val if math.isfinite(val) else fallback


def _rolling_pct_rv(
    closes: np.ndarray, window: int, ann_factor: float, fallback: float
) -> float:
    if len(closes) < window + 1:
        return fallback
    seg = closes[-(window + 1) :]
    rets = seg[1:] / np.maximum(seg[:-1], 1e-12) - 1.0
    val = float(np.std(rets, ddof=1) * math.sqrt(ann_factor))
    return val if math.isfinite(val) else fallback


def _extract_funding_rows(snap: Any, limit: int = 200) -> List[Tuple[int, float]]:
    fn = getattr(snap, "funding_history", None)
    if not callable(fn):
        return []
    rows = fn(limit=limit) or []
    out: List[Tuple[int, float]] = []
    for r in rows:
        if isinstance(r, dict):
            ts = r.get("ts")
            if ts is None:
                ts = r.get("funding_timestamp")
            val = r.get("funding_rate")
        else:
            ts = getattr(r, "ts", None)
            if ts is None:
                ts = getattr(r, "funding_timestamp", None)
            val = getattr(r, "funding_rate", None)
        if ts is not None and val is not None:
            v_f = float(val)
            if math.isfinite(v_f):
                out.append((int(ts), v_f))
    out.sort(key=lambda x: x[0])
    return out


def _align_funding_ffill_1h(
    bars_1h: Sequence[Bar], funding_rows: Sequence[Tuple[int, float]]
) -> np.ndarray:
    """Strictly causal forward-fill of 8h funding settlements onto 1h bars."""
    n = len(bars_1h)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or not funding_rows:
        return out
    f_ts = [r[0] for r in funding_rows]
    f_val = [r[1] for r in funding_rows]
    j = 0
    m = len(f_ts)
    last_val = np.nan
    for i, b in enumerate(bars_1h):
        bar_close_ts = int(b.ts) + HOUR_MS
        while j < m and f_ts[j] <= bar_close_ts:
            last_val = f_val[j]
            j += 1
        out[i] = last_val
    return out


def _compute_funding_zscore_series(
    bars_1h: Sequence[Bar],
    funding_rows: Sequence[Tuple[int, float]],
    ma_window: int,
    z_window: int,
) -> Optional[float]:
    """Causal rolling funding Z-score aligned to 1h bars (matches Track D)."""
    ff = _align_funding_ffill_1h(bars_1h, funding_rows)
    n = len(ff)
    need = ma_window + z_window - 1
    if n < need:
        return None
    # Compute rolling mean of length ma_window over the tail z_window points
    tail_start = n - need
    seg = ff[tail_start:]
    if np.any(np.isnan(seg)):
        return None
    csum = np.concatenate(([0.0], np.cumsum(seg)))
    fr_ma = (csum[ma_window:] - csum[:-ma_window]) / float(ma_window)
    if len(fr_ma) < z_window:
        return None
    w = fr_ma[-z_window:]
    sd = float(np.std(w, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        return None
    mu = float(np.mean(w))
    return float((w[-1] - mu) / sd)


def _pos_entry_price(pos: Any) -> Optional[float]:
    for attr in ("entry_price", "avg_entry_price", "open_price"):
        v = getattr(pos, attr, None)
        if v is not None:
            try:
                f = float(v)
                if math.isfinite(f) and f > 0.0:
                    return f
            except (TypeError, ValueError):
                pass
    return None


def _pos_stop_loss(pos: Any) -> Optional[float]:
    for attr in ("stop_loss", "hard_sl", "sl_price"):
        v = getattr(pos, attr, None)
        if v is not None:
            try:
                f = float(v)
                if math.isfinite(f) and f > 0.0:
                    return f
            except (TypeError, ValueError):
                pass
    return None


def _pos_open_ts(pos: Any) -> Optional[int]:
    for attr in ("opened_ts", "open_ts", "entry_ts", "created_ts_ms", "opened_at_ms"):
        v = getattr(pos, attr, None)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return None


def _extract_valid_tbv(bars: Sequence[Bar]) -> Optional[np.ndarray]:
    """Return float64 array of taker_buy_volume if valid on recent bars, else None."""
    if not bars:
        return None
    vals = np.empty(len(bars), dtype=np.float64)
    for i, b in enumerate(bars):
        tbv = getattr(b, "taker_buy_volume", None)
        if tbv is None:
            return None
        f = float(tbv)
        if not math.isfinite(f) or f < 0.0:
            return None
        vals[i] = f
    if np.all(vals[-3:] <= 0.0):
        return None
    return vals


# ---------------------------------------------------------------------------
# Strategy 1: ETHTrendA1KeltnerStrategy (ETH_TREND_A1)
# ---------------------------------------------------------------------------


class ETHTrendA1KeltnerStrategy:
    """ETH_TREND_A1: 4h Asymmetric Keltner + 1d Bear Macro Filter + Stepped Vol Target."""

    canonical_id: str = "ETH_TREND_A1"
    strategy_name: str = "ETH_MTF_Keltner_Asym"
    exec_timeframe: str = "1h"
    timeframes: Tuple[str, ...] = ("1h", "4h", "1d")
    requires_taker_buy_volume: bool = False
    fail_closed_without_taker_buy_volume: bool = False
    requires_funding_rate: bool = True
    fail_closed_without_funding_rate: bool = False

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = "ETH/USDT:USDT",
        eval_start_ts: int = 0,
        long_ema_span_4h: int = 120,
        long_atr_period_4h: int = 120,
        long_band_mult: float = 0.5,
        short_ema_span_4h: int = 60,
        short_atr_period_4h: int = 60,
        short_band_mult: float = 0.5,
        short_ratio: float = 0.75,
        bear_macro_ema_fast_1d: int = 20,
        bear_macro_ema_slow_1d: int = 60,
        bear_macro_warmup_days: int = 60,
        atr_1d_period: int = 14,
        m_long: float = 4.0,
        m_short: float = 1.5,
        target_vol: float = 1.0,
        vol_floor: float = 0.35,
        vol_min_mult: float = 0.25,
        vol_max_mult: float = 2.0,
        vol_step: float = 0.25,
        extreme_rv2_thresh: float = 1.80,
        extreme_rv2_cap: float = 0.25,
        long_fr_thresh: float = 0.0008,
        funding_trim_mult: float = 0.50,
        max_leverage: float = 2.50,
        **_: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = int(eval_start_ts)
        self.long_ema_span_4h = int(long_ema_span_4h)
        self.long_atr_period_4h = int(long_atr_period_4h)
        self.long_band_mult = float(long_band_mult)
        self.short_ema_span_4h = int(short_ema_span_4h)
        self.short_atr_period_4h = int(short_atr_period_4h)
        self.short_band_mult = float(short_band_mult)
        self.short_ratio = float(short_ratio)
        self.bear_macro_ema_fast_1d = int(bear_macro_ema_fast_1d)
        self.bear_macro_ema_slow_1d = int(bear_macro_ema_slow_1d)
        self.bear_macro_warmup_days = int(bear_macro_warmup_days)
        self.atr_1d_period = int(atr_1d_period)
        self.m_long = float(m_long)
        self.m_short = float(m_short)
        self.target_vol = float(target_vol)
        self.vol_floor = float(vol_floor)
        self.vol_min_mult = float(vol_min_mult)
        self.vol_max_mult = float(vol_max_mult)
        self.vol_step = float(vol_step)
        self.extreme_rv2_thresh = float(extreme_rv2_thresh)
        self.extreme_rv2_cap = float(extreme_rv2_cap)
        self.long_fr_thresh = float(long_fr_thresh)
        self.funding_trim_mult = float(funding_trim_mult)
        self.max_leverage = float(max_leverage)
        self._last_exit_bar_ts: Optional[int] = None

    def _compute_state(self, snap: Any) -> Optional[Dict[str, Any]]:
        bars_1h = snap.bars("1h")
        bars_4h = snap.bars("4h")
        bars_1d = snap.bars("1d")
        if (
            len(bars_1h) < 48
            or len(bars_4h) < max(self.long_ema_span_4h, self.long_atr_period_4h)
            or len(bars_1d) < max(self.bear_macro_ema_slow_1d, self.atr_1d_period + 2)
        ):
            return None

        _, _, _, c1h, _ = _bars_to_arrays(bars_1h)
        _, h4, l4, c4, _ = _bars_to_arrays(bars_4h)
        _, hd, ld, cd, _ = _bars_to_arrays(bars_1d)

        close_1h = float(c1h[-1])
        close_4h = float(c4[-1])
        close_1d = float(cd[-1])

        ema_l = _ema_last(c4, self.long_ema_span_4h)
        atr_l = _atr_wilder_ewm(h4, l4, c4, self.long_atr_period_4h)
        upper_l = ema_l + self.long_band_mult * atr_l
        lower_l = ema_l - self.long_band_mult * atr_l

        ema_s = _ema_last(c4, self.short_ema_span_4h)
        atr_s = _atr_wilder_ewm(h4, l4, c4, self.short_atr_period_4h)
        lower_s = ema_s - self.short_band_mult * atr_s

        ema20_1d = _ema_last(cd, self.bear_macro_ema_fast_1d)
        ema60_1d = _ema_last(cd, self.bear_macro_ema_slow_1d)
        bear_macro = (
            len(cd) > self.bear_macro_warmup_days
            and ema20_1d < ema60_1d
            and close_1d < ema20_1d
        )
        atr14_1d = _atr_wilder_ewm(hd, ld, cd, self.atr_1d_period)

        # P0-3: Stepped volatility targeting (rv20=480h, rv2=48h)
        rv20 = _rolling_log_rv(c1h, window=480, min_periods=48, ann_factor=8760.0, fallback=0.80)
        rv2 = _rolling_log_rv(c1h, window=48, min_periods=12, ann_factor=8760.0, fallback=0.80)
        raw_mult = float(
            np.clip(self.target_vol / max(rv20, self.vol_floor), self.vol_min_mult, self.vol_max_mult)
        )
        inv_step = 1.0 / max(self.vol_step, 1e-6)
        stepped = round(raw_mult * inv_step) / inv_step
        if rv2 > self.extreme_rv2_thresh:
            stepped = min(stepped, self.extreme_rv2_cap)

        # Funding crowding trim (3d = 9 8h settlements; gracefully skipped if missing)
        fr_rows = _extract_funding_rows(snap, limit=18)
        fr_trim = 1.0
        if len(fr_rows) >= 3:
            recent_fr = [v for _, v in fr_rows[-9:]]
            if float(np.mean(recent_fr)) > self.long_fr_thresh:
                fr_trim = self.funding_trim_mult

        long_lev = float(np.clip(stepped * fr_trim, 0.10, self.max_leverage))
        short_lev = float(np.clip(stepped * self.short_ratio, 0.10, self.max_leverage))

        return {
            "close_1h": close_1h,
            "close_4h": close_4h,
            "upper_l": upper_l,
            "lower_l": lower_l,
            "ema_s": ema_s,
            "lower_s": lower_s,
            "bear_macro": bear_macro,
            "atr14_1d": atr14_1d,
            "rv20": rv20,
            "rv2": rv2,
            "stepped_mult": stepped,
            "fr_trim": fr_trim,
            "long_lev": long_lev,
            "short_lev": short_lev,
        }

    def _build_plan(self, ctx: Any, side: Side, st: Dict[str, Any], reason: str) -> Optional[_EntryPlan]:
        px = st["close_1h"]
        atr14 = max(st["atr14_1d"], px * 0.01)
        if side == Side.BUY:
            sl = max(px * 0.50, px - self.m_long * atr14)
            lev = st["long_lev"]
        else:
            sl = px + self.m_short * atr14
            lev = st["short_lev"]
        return _make_entry_plan(
            ctx=ctx,
            side=side,
            entry_px=px,
            hard_sl=sl,
            target_leverage=lev,
            reason=reason,
            meta={
                "strategy_id": self.canonical_id,
                "rv20": round(st["rv20"], 4),
                "rv2": round(st["rv2"], 4),
                "stepped_mult": st["stepped_mult"],
                "fr_trim": st["fr_trim"],
                "bear_macro": st["bear_macro"],
            },
        )

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        if bar.ts < self.eval_start_ts:
            return None
        st = self._compute_state(snap)
        if st is None:
            return None
        if st["close_4h"] > st["upper_l"]:
            return self._build_plan(ctx, Side.BUY, st, "A1_KELTNER_LONG")
        if st["bear_macro"] and st["close_4h"] < st["lower_s"]:
            return self._build_plan(ctx, Side.SELL, st, "A1_KELTNER_BEAR_SHORT")
        return None

    def evaluate_open_position(
        self, ctx: Any, bar: Bar, snap: Any, pos: Any
    ) -> PositionAction:
        side = _pos_side_str(pos)
        if side is None:
            return PositionAction(action="HOLD", reason="flat_position")
        st = self._compute_state(snap)
        if st is None:
            return PositionAction(action="HOLD", reason="insufficient_data")

        px = st["close_1h"]
        atr14 = max(st["atr14_1d"], px * 0.01)
        cur_sl = _pos_stop_loss(pos)

        if side == "long":
            if st["bear_macro"] and st["close_4h"] < st["lower_s"]:
                rev = self._build_plan(ctx, Side.SELL, st, "A1_REVERSE_SHORT")
                if rev is not None:
                    return PositionAction(action="REVERSE", reverse_plan=rev, reason="A1_REVERSE_SHORT")
                return PositionAction(action="EXIT", reason="A1_KELTNER_LONG_EXIT")
            if st["close_4h"] < st["lower_l"]:
                return PositionAction(action="EXIT", reason="A1_KELTNER_LONG_EXIT")
            cand_sl = max(px * 0.50, px - self.m_long * atr14)
            if cur_sl is not None and cand_sl > cur_sl * 1.002 and cand_sl < px:
                return PositionAction(
                    action="UPDATE_SL",
                    new_stop_loss=Decimal(f"{cand_sl:.8f}"),
                    reason="A1_TRAIL_LONG_SL",
                )
            return PositionAction(action="HOLD", reason="A1_HOLD_LONG")

        # Short position
        if st["close_4h"] > st["upper_l"]:
            rev = self._build_plan(ctx, Side.BUY, st, "A1_REVERSE_LONG")
            if rev is not None:
                return PositionAction(action="REVERSE", reverse_plan=rev, reason="A1_REVERSE_LONG")
            return PositionAction(action="EXIT", reason="A1_KELTNER_SHORT_EXIT")
        if st["close_4h"] > st["ema_s"]:
            return PositionAction(action="EXIT", reason="A1_KELTNER_SHORT_EXIT")
        cand_sl = px + self.m_short * atr14
        if cur_sl is not None and cand_sl < cur_sl * 0.998 and cand_sl > px:
            return PositionAction(
                action="UPDATE_SL",
                new_stop_loss=Decimal(f"{cand_sl:.8f}"),
                reason="A1_TRAIL_SHORT_SL",
            )
        return PositionAction(action="HOLD", reason="A1_HOLD_SHORT")


# ---------------------------------------------------------------------------
# Strategy 2: ETHCrisisC1BreakdownShortStrategy (ETH_CRISIS_C1)
# ---------------------------------------------------------------------------


class ETHCrisisC1BreakdownShortStrategy:
    """ETH_CRISIS_C1: 1h Vol-Expansion Breakdown Short with 4h Bear Gate."""

    canonical_id: str = "ETH_CRISIS_C1"
    strategy_name: str = "ETH_Crisis_Breakdown_Short"
    exec_timeframe: str = "1h"
    timeframes: Tuple[str, ...] = ("1h", "4h")
    requires_taker_buy_volume: bool = True
    fail_closed_without_taker_buy_volume: bool = False
    requires_funding_rate: bool = True
    fail_closed_without_funding_rate: bool = False

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = "ETH/USDT:USDT",
        eval_start_ts: int = 0,
        low_win: int = 48,
        vol_th: float = 1.15,
        atr_fast_span_1h: int = 24,
        atr_slow_span_1h: int = 168,
        h4_ema_fast: int = 20,
        h4_ema_slow: int = 50,
        h4_atr_span: int = 14,
        exit_ema: int = 72,
        max_hold: int = 96,
        hard_sl: float = 0.07,
        tbr_window: int = 48,
        tbr_th: float = 0.488,
        trail_k: float = 2.5,
        trail_act: float = 0.04,
        fr_th: float = -0.0001,
        base_lev: float = 1.0,
        min_lev: float = 0.30,
        target_atr_pct: float = 0.025,
        cooldown_bars: int = 6,
        start_bar: int = 200,
        **_: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = int(eval_start_ts)
        self.low_win = int(low_win)
        self.vol_th = float(vol_th)
        self.atr_fast_span_1h = int(atr_fast_span_1h)
        self.atr_slow_span_1h = int(atr_slow_span_1h)
        self.h4_ema_fast = int(h4_ema_fast)
        self.h4_ema_slow = int(h4_ema_slow)
        self.h4_atr_span = int(h4_atr_span)
        self.exit_ema = int(exit_ema)
        self.max_hold = int(max_hold)
        self.hard_sl = float(hard_sl)
        self.tbr_window = int(tbr_window)
        self.tbr_th = float(tbr_th)
        self.trail_k = float(trail_k)
        self.trail_act = float(trail_act)
        self.fr_th = float(fr_th)
        self.base_lev = float(base_lev)
        self.min_lev = float(min_lev)
        self.target_atr_pct = float(target_atr_pct)
        self.cooldown_bars = int(cooldown_bars)
        self.start_bar = int(start_bar)
        self._last_exit_bar_ts: Optional[int] = None

    def _compute_state(self, snap: Any) -> Optional[Dict[str, Any]]:
        bars_1h = snap.bars("1h")
        bars_4h = snap.bars("4h")
        if len(bars_1h) < self.start_bar or len(bars_4h) < self.h4_ema_slow:
            return None

        _, h1, l1, c1, v1 = _bars_to_arrays(bars_1h)
        _, h4, l4, c4, _ = _bars_to_arrays(bars_4h)

        close_1h = float(c1[-1])
        prior_low = float(np.min(l1[-(self.low_win + 1) : -1]))
        atr_fast = _atr_ema_last(h1, l1, c1, self.atr_fast_span_1h)
        atr_slow = _atr_ema_last(h1, l1, c1, self.atr_slow_span_1h)
        vol_ratio = atr_fast / max(atr_slow, 1e-12)
        exit_ema_val = _ema_last(c1, self.exit_ema)

        ema20_4h = _ema_last(c4, self.h4_ema_fast)
        ema50_4h = _ema_last(c4, self.h4_ema_slow)
        atr14_4h = _atr_ema_last(h4, l4, c4, self.h4_atr_span)

        # TBR sub-condition (gracefully skipped when unavailable)
        tbv_arr = _extract_valid_tbv(bars_1h[-self.tbr_window :])
        tbr_ok = True
        tbr_val: Optional[float] = None
        if tbv_arr is not None:
            tot_v = float(np.sum(v1[-self.tbr_window :]))
            if tot_v > 1e-12:
                tbr_val = float(np.sum(tbv_arr) / tot_v)
                tbr_ok = tbr_val < self.tbr_th

        # Funding filter (gracefully skipped when unavailable)
        fr_rows = _extract_funding_rows(snap, limit=10)
        fr_ok = True
        if fr_rows:
            fr_ok = fr_rows[-1][1] >= self.fr_th

        atr_pct_4h = atr14_4h / max(close_1h, 1e-12)
        lev = float(
            np.clip(
                self.base_lev * (self.target_atr_pct / max(atr_pct_4h, 1e-6)),
                self.min_lev,
                self.base_lev,
            )
        )

        return {
            "close_1h": close_1h,
            "prior_low": prior_low,
            "vol_ratio": vol_ratio,
            "exit_ema": exit_ema_val,
            "h4_bear": ema20_4h < ema50_4h,
            "atr14_4h": atr14_4h,
            "tbr_ok": tbr_ok,
            "tbr_val": tbr_val,
            "fr_ok": fr_ok,
            "lev": lev,
        }

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        if bar.ts < self.eval_start_ts:
            return None
        if (
            self._last_exit_bar_ts is not None
            and (bar.ts - self._last_exit_bar_ts) < self.cooldown_bars * HOUR_MS
        ):
            return None
        st = self._compute_state(snap)
        if st is None:
            return None
        if (
            st["h4_bear"]
            and st["close_1h"] < st["prior_low"]
            and st["vol_ratio"] > self.vol_th
            and st["tbr_ok"]
            and st["fr_ok"]
        ):
            px = st["close_1h"]
            sl = px * (1.0 + self.hard_sl)
            return _make_entry_plan(
                ctx=ctx,
                side=Side.SELL,
                entry_px=px,
                hard_sl=sl,
                target_leverage=st["lev"],
                reason="C1_CRISIS_BREAKDOWN_SHORT",
                meta={
                    "strategy_id": self.canonical_id,
                    "vol_ratio": round(st["vol_ratio"], 4),
                    "tbr": round(st["tbr_val"], 4) if st["tbr_val"] is not None else None,
                },
            )
        return None

    def evaluate_open_position(
        self, ctx: Any, bar: Bar, snap: Any, pos: Any
    ) -> PositionAction:
        side = _pos_side_str(pos)
        if side != "short":
            return PositionAction(action="HOLD", reason="flat_or_non_short")

        open_ts = _pos_open_ts(pos)
        if open_ts is not None and (bar.ts - open_ts) >= self.max_hold * HOUR_MS:
            return PositionAction(action="EXIT", reason="C1_TIME_STOP")

        st = self._compute_state(snap)
        if st is None:
            return PositionAction(action="HOLD", reason="insufficient_data")

        px = st["close_1h"]
        if px > st["exit_ema"]:
            return PositionAction(action="EXIT", reason="C1_EMA72_RECLAIM")

        entry_px = _pos_entry_price(pos)
        cur_sl = _pos_stop_loss(pos)
        if entry_px is not None and (entry_px - px) / entry_px >= self.trail_act:
            cand_sl = px + self.trail_k * st["atr14_4h"]
            if cur_sl is not None and cand_sl < cur_sl * 0.998 and cand_sl > px:
                return PositionAction(
                    action="UPDATE_SL",
                    new_stop_loss=Decimal(f"{cand_sl:.8f}"),
                    reason="C1_TRAIL_SHORT_SL",
                )
        return PositionAction(action="HOLD", reason="C1_HOLD_SHORT")


# ---------------------------------------------------------------------------
# Strategy 3: ETHBearC2MainwaveShortStrategy (ETH_BEAR_C2)
# ---------------------------------------------------------------------------


class ETHBearC2MainwaveShortStrategy:
    """ETH_BEAR_C2: 1d+4h Bear Mainwave Donchian Breakdown Short."""

    canonical_id: str = "ETH_BEAR_C2"
    strategy_name: str = "ETH_Bear_Mainwave_Short"
    exec_timeframe: str = "1h"
    timeframes: Tuple[str, ...] = ("1h", "4h", "1d")
    requires_taker_buy_volume: bool = True
    fail_closed_without_taker_buy_volume: bool = False
    requires_funding_rate: bool = True
    fail_closed_without_funding_rate: bool = False

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = "ETH/USDT:USDT",
        eval_start_ts: int = 0,
        d1_ema_fast: int = 20,
        d1_ema_slow: int = 50,
        h4_ema_fast: int = 20,
        h4_ema_slow: int = 50,
        h4_don_low_win: int = 10,
        h4_atr_span: int = 14,
        tbr_window: int = 48,
        tbr_th: float = 0.494,
        trail_k: float = 2.5,
        max_hold: int = 168,
        hard_sl: float = 0.08,
        fr_th: float = -0.0001,
        base_lev: float = 1.0,
        cooldown_bars: int = 6,
        start_bar: int = 300,
        **_: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = int(eval_start_ts)
        self.d1_ema_fast = int(d1_ema_fast)
        self.d1_ema_slow = int(d1_ema_slow)
        self.h4_ema_fast = int(h4_ema_fast)
        self.h4_ema_slow = int(h4_ema_slow)
        self.h4_don_low_win = int(h4_don_low_win)
        self.h4_atr_span = int(h4_atr_span)
        self.tbr_window = int(tbr_window)
        self.tbr_th = float(tbr_th)
        self.trail_k = float(trail_k)
        self.max_hold = int(max_hold)
        self.hard_sl = float(hard_sl)
        self.fr_th = float(fr_th)
        self.base_lev = float(base_lev)
        self.cooldown_bars = int(cooldown_bars)
        self.start_bar = int(start_bar)
        self._last_exit_bar_ts: Optional[int] = None

    def _compute_state(self, snap: Any) -> Optional[Dict[str, Any]]:
        bars_1h = snap.bars("1h")
        bars_4h = snap.bars("4h")
        bars_1d = snap.bars("1d")
        if (
            len(bars_1h) < self.start_bar
            or len(bars_4h) < max(self.h4_ema_slow, self.h4_don_low_win + 2)
            or len(bars_1d) < self.d1_ema_slow
        ):
            return None

        _, _, _, c1, v1 = _bars_to_arrays(bars_1h)
        _, h4, l4, c4, _ = _bars_to_arrays(bars_4h)
        _, _, _, cd, _ = _bars_to_arrays(bars_1d)

        close_1h = float(c1[-1])
        close_4h = float(c4[-1])
        close_1d = float(cd[-1])

        ema20_1d = _ema_last(cd, self.d1_ema_fast)
        ema50_1d = _ema_last(cd, self.d1_ema_slow)
        d1_bear = ema20_1d < ema50_1d and close_1d < ema20_1d

        ema20_4h = _ema_last(c4, self.h4_ema_fast)
        ema50_4h = _ema_last(c4, self.h4_ema_slow)
        h4_bear = ema20_4h < ema50_4h
        h4_prior_low = float(np.min(l4[-(self.h4_don_low_win + 1) : -1]))
        atr14_4h = _atr_ema_last(h4, l4, c4, self.h4_atr_span)

        tbv_arr = _extract_valid_tbv(bars_1h[-self.tbr_window :])
        tbr_ok = True
        if tbv_arr is not None:
            tot_v = float(np.sum(v1[-self.tbr_window :]))
            if tot_v > 1e-12:
                tbr_ok = float(np.sum(tbv_arr) / tot_v) < self.tbr_th

        fr_rows = _extract_funding_rows(snap, limit=10)
        fr_ok = True
        if fr_rows:
            fr_ok = fr_rows[-1][1] >= self.fr_th

        return {
            "close_1h": close_1h,
            "close_4h": close_4h,
            "d1_bear": d1_bear,
            "h4_bear": h4_bear,
            "ema20_4h": ema20_4h,
            "h4_prior_low": h4_prior_low,
            "atr14_4h": atr14_4h,
            "tbr_ok": tbr_ok,
            "fr_ok": fr_ok,
        }

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        if bar.ts < self.eval_start_ts:
            return None
        if (
            self._last_exit_bar_ts is not None
            and (bar.ts - self._last_exit_bar_ts) < self.cooldown_bars * HOUR_MS
        ):
            return None
        st = self._compute_state(snap)
        if st is None:
            return None
        if (
            st["d1_bear"]
            and st["h4_bear"]
            and st["close_4h"] < st["h4_prior_low"]
            and st["tbr_ok"]
            and st["fr_ok"]
        ):
            px = st["close_1h"]
            sl = px * (1.0 + self.hard_sl)
            return _make_entry_plan(
                ctx=ctx,
                side=Side.SELL,
                entry_px=px,
                hard_sl=sl,
                target_leverage=self.base_lev,
                reason="C2_BEAR_MAINWAVE_SHORT",
                meta={"strategy_id": self.canonical_id},
            )
        return None

    def evaluate_open_position(
        self, ctx: Any, bar: Bar, snap: Any, pos: Any
    ) -> PositionAction:
        side = _pos_side_str(pos)
        if side != "short":
            return PositionAction(action="HOLD", reason="flat_or_non_short")

        open_ts = _pos_open_ts(pos)
        if open_ts is not None and (bar.ts - open_ts) >= self.max_hold * HOUR_MS:
            return PositionAction(action="EXIT", reason="C2_TIME_STOP")

        st = self._compute_state(snap)
        if st is None:
            return PositionAction(action="HOLD", reason="insufficient_data")

        if (not st["h4_bear"]) or st["close_4h"] > st["ema20_4h"]:
            return PositionAction(action="EXIT", reason="C2_STRUCT_RECLAIM")

        px = st["close_1h"]
        cur_sl = _pos_stop_loss(pos)
        cand_sl = px + self.trail_k * st["atr14_4h"]
        if cur_sl is not None and cand_sl < cur_sl * 0.998 and cand_sl > px:
            return PositionAction(
                action="UPDATE_SL",
                new_stop_loss=Decimal(f"{cand_sl:.8f}"),
                reason="C2_TRAIL_SHORT_SL",
            )
        return PositionAction(action="HOLD", reason="C2_HOLD_SHORT")


# ---------------------------------------------------------------------------
# Strategy 4: ETHFlowD1OFIFundingStrategy (ETH_FLOW_D1)
# ---------------------------------------------------------------------------


class ETHFlowD1OFIFundingStrategy:
    """ETH_FLOW_D1: OFI_Z(72h/336h) - 0.4*FR_Z(24h/168h) + EMA504 + EntryVolTarget."""

    canonical_id: str = "ETH_FLOW_D1"
    strategy_name: str = "ETH_OFI_Funding_Momentum"
    exec_timeframe: str = "1h"
    timeframes: Tuple[str, ...] = ("1h",)
    requires_taker_buy_volume: bool = True
    fail_closed_without_taker_buy_volume: bool = True
    requires_funding_rate: bool = True
    fail_closed_without_funding_rate: bool = False

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = "ETH/USDT:USDT",
        eval_start_ts: int = 0,
        ofi_window: int = 72,
        ofi_z_window: int = 336,
        fr_ma_window: int = 24,
        fr_z_window: int = 168,
        fr_alpha: float = 0.40,
        trend_ema_span: int = 504,
        enter_th: float = 1.0,
        exit_th: float = 0.0,
        rv_window: int = 168,
        target_vol: float = 0.45,
        min_lev: float = 0.40,
        max_lev: float = 1.50,
        default_rv: float = 0.70,
        min_rv_floor: float = 0.10,
        sl_atr_window: int = 24,
        sl_atr_mult: float = 6.0,
        sl_min_pct: float = 0.04,
        sl_max_pct: float = 0.12,
        **_: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = int(eval_start_ts)
        self.ofi_window = int(ofi_window)
        self.ofi_z_window = int(ofi_z_window)
        self.fr_ma_window = int(fr_ma_window)
        self.fr_z_window = int(fr_z_window)
        self.fr_alpha = float(fr_alpha)
        self.trend_ema_span = int(trend_ema_span)
        self.enter_th = float(enter_th)
        self.exit_th = float(exit_th)
        self.rv_window = int(rv_window)
        self.target_vol = float(target_vol)
        self.min_lev = float(min_lev)
        self.max_lev = float(max_lev)
        self.default_rv = float(default_rv)
        self.min_rv_floor = float(min_rv_floor)
        self.sl_atr_window = int(sl_atr_window)
        self.sl_atr_mult = float(sl_atr_mult)
        self.sl_min_pct = float(sl_min_pct)
        self.sl_max_pct = float(sl_max_pct)
        self.last_data_degraded: bool = False

    def _compute_state(self, snap: Any) -> Optional[Dict[str, Any]]:
        self.last_data_degraded = False
        bars = snap.bars("1h")
        need = max(self.ofi_window + self.ofi_z_window, self.trend_ema_span)
        if len(bars) < need:
            return None

        tbv_tail = _extract_valid_tbv(bars[-(self.ofi_window + self.ofi_z_window) :])
        if tbv_tail is None:
            self.last_data_degraded = True
            return None

        _, highs, lows, closes, vols = _bars_to_arrays(bars)
        vol_tail = vols[-(self.ofi_window + self.ofi_z_window) :]
        net_buy = 2.0 * tbv_tail - vol_tail

        # Rolling sum over ofi_window for the last ofi_z_window points
        c_nb = np.concatenate(([0.0], np.cumsum(net_buy)))
        c_v = np.concatenate(([0.0], np.cumsum(vol_tail)))
        nb_sum = c_nb[self.ofi_window :] - c_nb[: -self.ofi_window]
        v_sum = c_v[self.ofi_window :] - c_v[: -self.ofi_window]
        if len(v_sum) < self.ofi_z_window or np.any(v_sum[-self.ofi_z_window :] <= 1e-12):
            return None
        ofi_series = nb_sum[-self.ofi_z_window :] / v_sum[-self.ofi_z_window :]
        ofi_sd = float(np.std(ofi_series, ddof=1))
        if not math.isfinite(ofi_sd) or ofi_sd <= 1e-12:
            return None
        ofi_z = float((ofi_series[-1] - float(np.mean(ofi_series))) / ofi_sd)

        # Optional funding tilt (non-fail-closed for D1 -> 0.0 when absent)
        fr_rows = _extract_funding_rows(snap, limit=120)
        fr_z = _compute_funding_zscore_series(
            bars, fr_rows, self.fr_ma_window, self.fr_z_window
        )
        fr_z_val = float(fr_z) if fr_z is not None and math.isfinite(fr_z) else 0.0
        score = ofi_z - self.fr_alpha * fr_z_val

        close_px = float(closes[-1])
        ema_trend = _ema_last(closes, self.trend_ema_span)
        long_ok = close_px > ema_trend
        short_ok = close_px < ema_trend

        rv = _rolling_pct_rv(closes, self.rv_window, 8760.0, self.default_rv)
        eff_rv = rv if (math.isfinite(rv) and rv > self.min_rv_floor) else self.default_rv
        lev = float(np.clip(self.target_vol / eff_rv, self.min_lev, self.max_lev))

        atr24 = _atr_sma_last(highs, lows, closes, self.sl_atr_window)
        sl_pct = float(np.clip(self.sl_atr_mult * (atr24 / max(close_px, 1e-12)), self.sl_min_pct, self.sl_max_pct))

        return {
            "close": close_px,
            "score": score,
            "ofi_z": ofi_z,
            "fr_z": fr_z_val,
            "long_ok": long_ok,
            "short_ok": short_ok,
            "lev": lev,
            "sl_pct": sl_pct,
        }

    def _build_plan(self, ctx: Any, side: Side, st: Dict[str, Any], reason: str) -> Optional[_EntryPlan]:
        px = st["close"]
        sl = px * (1.0 - st["sl_pct"]) if side == Side.BUY else px * (1.0 + st["sl_pct"])
        return _make_entry_plan(
            ctx=ctx,
            side=side,
            entry_px=px,
            hard_sl=sl,
            target_leverage=st["lev"],
            reason=reason,
            meta={
                "strategy_id": self.canonical_id,
                "score": round(st["score"], 4),
                "ofi_z": round(st["ofi_z"], 4),
                "fr_z": round(st["fr_z"], 4),
            },
        )

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        if bar.ts < self.eval_start_ts:
            return None
        st = self._compute_state(snap)
        if st is None:
            return None
        if st["score"] > self.enter_th and st["long_ok"]:
            return self._build_plan(ctx, Side.BUY, st, "D1_OFI_LONG")
        if st["score"] < -self.enter_th and st["short_ok"]:
            return self._build_plan(ctx, Side.SELL, st, "D1_OFI_SHORT")
        return None

    def evaluate_open_position(
        self, ctx: Any, bar: Bar, snap: Any, pos: Any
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
            if score < -self.enter_th and st["short_ok"]:
                rev = self._build_plan(ctx, Side.SELL, st, "D1_REVERSE_SHORT")
                if rev is not None:
                    return PositionAction(action="REVERSE", reverse_plan=rev, reason="D1_REVERSE_SHORT")
                return PositionAction(action="EXIT", reason="D1_OFI_EXIT")
            if score < self.exit_th:
                return PositionAction(action="EXIT", reason="D1_OFI_EXIT")
            return PositionAction(action="HOLD", reason="D1_HOLD_LONG")

        if score > self.enter_th and st["long_ok"]:
            rev = self._build_plan(ctx, Side.BUY, st, "D1_REVERSE_LONG")
            if rev is not None:
                return PositionAction(action="REVERSE", reverse_plan=rev, reason="D1_REVERSE_LONG")
            return PositionAction(action="EXIT", reason="D1_OFI_EXIT")
        if score > -self.exit_th:
            return PositionAction(action="EXIT", reason="D1_OFI_EXIT")
        return PositionAction(action="HOLD", reason="D1_HOLD_SHORT")


# ---------------------------------------------------------------------------
# Strategy 5: ETHFundingD2SqueezeStrategy (ETH_FUND_D2)
# ---------------------------------------------------------------------------


class ETHFundingD2SqueezeStrategy:
    """ETH_FUND_D2: Contrarian -FR_Z(24h/336h) + EMA504 Trend + EntryVolTarget."""

    canonical_id: str = "ETH_FUND_D2"
    strategy_name: str = "ETH_Funding_Crowding_Squeeze"
    exec_timeframe: str = "1h"
    timeframes: Tuple[str, ...] = ("1h",)
    requires_taker_buy_volume: bool = False
    fail_closed_without_taker_buy_volume: bool = False
    requires_funding_rate: bool = True
    fail_closed_without_funding_rate: bool = True

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = "ETH/USDT:USDT",
        eval_start_ts: int = 0,
        fr_ma_window: int = 24,
        fr_z_window: int = 336,
        min_funding_history: int = 45,
        funding_stale_max_hours: int = 16,
        trend_ema_span: int = 504,
        enter_th: float = 1.0,
        exit_th: float = 0.0,
        rv_window: int = 168,
        target_vol: float = 0.45,
        min_lev: float = 0.40,
        max_lev: float = 1.50,
        default_rv: float = 0.70,
        min_rv_floor: float = 0.10,
        sl_atr_window: int = 24,
        sl_atr_mult: float = 6.0,
        sl_min_pct: float = 0.04,
        sl_max_pct: float = 0.12,
        **_: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = int(eval_start_ts)
        self.fr_ma_window = int(fr_ma_window)
        self.fr_z_window = int(fr_z_window)
        self.min_funding_history = int(min_funding_history)
        self.funding_stale_max_hours = int(funding_stale_max_hours)
        self.trend_ema_span = int(trend_ema_span)
        self.enter_th = float(enter_th)
        self.exit_th = float(exit_th)
        self.rv_window = int(rv_window)
        self.target_vol = float(target_vol)
        self.min_lev = float(min_lev)
        self.max_lev = float(max_lev)
        self.default_rv = float(default_rv)
        self.min_rv_floor = float(min_rv_floor)
        self.sl_atr_window = int(sl_atr_window)
        self.sl_atr_mult = float(sl_atr_mult)
        self.sl_min_pct = float(sl_min_pct)
        self.sl_max_pct = float(sl_max_pct)
        self.last_data_degraded: bool = False

    def _compute_state(self, bar: Bar, snap: Any) -> Optional[Dict[str, Any]]:
        self.last_data_degraded = False
        bars = snap.bars("1h")
        need = max(self.fr_ma_window + self.fr_z_window, self.trend_ema_span)
        if len(bars) < need:
            return None

        fr_rows = _extract_funding_rows(snap, limit=200)
        if len(fr_rows) < self.min_funding_history:
            self.last_data_degraded = True
            return None
        latest_fr_ts = fr_rows[-1][0]
        bar_close_ts = int(bar.ts) + HOUR_MS
        if (bar_close_ts - latest_fr_ts) > self.funding_stale_max_hours * HOUR_MS:
            self.last_data_degraded = True
            return None

        fr_z = _compute_funding_zscore_series(
            bars, fr_rows, self.fr_ma_window, self.fr_z_window
        )
        if fr_z is None or not math.isfinite(fr_z):
            return None
        signal_z = -float(fr_z)

        _, highs, lows, closes, _ = _bars_to_arrays(bars)
        close_px = float(closes[-1])
        ema_trend = _ema_last(closes, self.trend_ema_span)
        long_ok = close_px > ema_trend
        short_ok = close_px < ema_trend

        rv = _rolling_pct_rv(closes, self.rv_window, 8760.0, self.default_rv)
        eff_rv = rv if (math.isfinite(rv) and rv > self.min_rv_floor) else self.default_rv
        lev = float(np.clip(self.target_vol / eff_rv, self.min_lev, self.max_lev))

        atr24 = _atr_sma_last(highs, lows, closes, self.sl_atr_window)
        sl_pct = float(np.clip(self.sl_atr_mult * (atr24 / max(close_px, 1e-12)), self.sl_min_pct, self.sl_max_pct))

        return {
            "close": close_px,
            "signal_z": signal_z,
            "fr_z": float(fr_z),
            "long_ok": long_ok,
            "short_ok": short_ok,
            "lev": lev,
            "sl_pct": sl_pct,
        }

    def _build_plan(self, ctx: Any, side: Side, st: Dict[str, Any], reason: str) -> Optional[_EntryPlan]:
        px = st["close"]
        sl = px * (1.0 - st["sl_pct"]) if side == Side.BUY else px * (1.0 + st["sl_pct"])
        return _make_entry_plan(
            ctx=ctx,
            side=side,
            entry_px=px,
            hard_sl=sl,
            target_leverage=st["lev"],
            reason=reason,
            meta={
                "strategy_id": self.canonical_id,
                "signal_z": round(st["signal_z"], 4),
                "fr_z": round(st["fr_z"], 4),
            },
        )

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        if bar.ts < self.eval_start_ts:
            return None
        st = self._compute_state(bar, snap)
        if st is None:
            return None
        if st["signal_z"] > self.enter_th and st["long_ok"]:
            return self._build_plan(ctx, Side.BUY, st, "D2_FUND_SQUEEZE_LONG")
        if st["signal_z"] < -self.enter_th and st["short_ok"]:
            return self._build_plan(ctx, Side.SELL, st, "D2_FUND_CROWD_SHORT")
        return None

    def evaluate_open_position(
        self, ctx: Any, bar: Bar, snap: Any, pos: Any
    ) -> PositionAction:
        side = _pos_side_str(pos)
        if side is None:
            return PositionAction(action="HOLD", reason="flat_position")
        st = self._compute_state(bar, snap)
        if st is None:
            if self.last_data_degraded:
                return PositionAction(
                    action="HOLD",
                    reason="data_degraded_hold_hard_sl",
                    meta={"data_degraded": True},
                )
            return PositionAction(action="HOLD", reason="insufficient_data")

        sz = st["signal_z"]
        if side == "long":
            if sz < -self.enter_th and st["short_ok"]:
                rev = self._build_plan(ctx, Side.SELL, st, "D2_REVERSE_SHORT")
                if rev is not None:
                    return PositionAction(action="REVERSE", reverse_plan=rev, reason="D2_REVERSE_SHORT")
                return PositionAction(action="EXIT", reason="D2_FUND_EXIT")
            if sz < self.exit_th:
                return PositionAction(action="EXIT", reason="D2_FUND_EXIT")
            return PositionAction(action="HOLD", reason="D2_HOLD_LONG")

        if sz > self.enter_th and st["long_ok"]:
            rev = self._build_plan(ctx, Side.BUY, st, "D2_REVERSE_LONG")
            if rev is not None:
                return PositionAction(action="REVERSE", reverse_plan=rev, reason="D2_REVERSE_LONG")
            return PositionAction(action="EXIT", reason="D2_FUND_EXIT")
        if sz > -self.exit_th:
            return PositionAction(action="EXIT", reason="D2_FUND_EXIT")
        return PositionAction(action="HOLD", reason="D2_HOLD_SHORT")


# ---------------------------------------------------------------------------
# Strategy 6: ETHCrossAssetE1EMARSStrategy (ETH_XASSET_E1)
# ---------------------------------------------------------------------------


class ETHCrossAssetE1EMARSStrategy:
    """ETH_XASSET_E1: Cross-Asset Dual-EMA Trend + ETH/BTC Lead-Lag RS Tilt."""

    canonical_id: str = "ETH_XASSET_E1"
    strategy_name: str = "ETH_CrossAsset_EMA_RS"
    exec_timeframe: str = "1d"
    timeframes: Tuple[str, ...] = ("1h", "1d")
    reference_symbols: Tuple[str, ...] = ("BTC/USDT:USDT",)
    requires_taker_buy_volume: bool = False
    fail_closed_without_taker_buy_volume: bool = False
    requires_funding_rate: bool = False
    fail_closed_without_funding_rate: bool = False
    fail_closed_without_reference_bars: bool = True

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = "ETH/USDT:USDT",
        reference_symbol: str = "BTC/USDT:USDT",
        eval_start_ts: int = 0,
        ema_fast1: int = 10,
        ema_slow1: int = 30,
        ema_fast2: int = 20,
        ema_slow2: int = 60,
        w_btc: float = 0.70,
        rs_long_catchup_mult: float = 1.15,
        rs_long_extended_mult: float = 0.95,
        rs_short_catchdown_mult: float = 1.25,
        rs_short_extended_mult: float = 0.85,
        target_vol: float = 0.45,
        rv_window_days: int = 20,
        rv_floor: float = 0.25,
        rv_fillna: float = 0.80,
        vol_scale_step: float = 0.25,
        vol_scale_min: float = 0.50,
        vol_scale_max: float = 1.50,
        warmup_days: int = 60,
        ref_bars_stale_max_hours: int = 48,
        sl_atr_span_1d: int = 14,
        sl_atr_mult_1d: float = 2.0,
        sl_min_pct: float = 0.06,
        sl_max_pct: float = 0.12,
        **_: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.reference_symbol = reference_symbol
        self.eval_start_ts = int(eval_start_ts)
        self.ema_fast1 = int(ema_fast1)
        self.ema_slow1 = int(ema_slow1)
        self.ema_fast2 = int(ema_fast2)
        self.ema_slow2 = int(ema_slow2)
        self.w_btc = float(w_btc)
        self.rs_long_catchup_mult = float(rs_long_catchup_mult)
        self.rs_long_extended_mult = float(rs_long_extended_mult)
        self.rs_short_catchdown_mult = float(rs_short_catchdown_mult)
        self.rs_short_extended_mult = float(rs_short_extended_mult)
        self.target_vol = float(target_vol)
        self.rv_window_days = int(rv_window_days)
        self.rv_floor = float(rv_floor)
        self.rv_fillna = float(rv_fillna)
        self.vol_scale_step = float(vol_scale_step)
        self.vol_scale_min = float(vol_scale_min)
        self.vol_scale_max = float(vol_scale_max)
        self.warmup_days = int(warmup_days)
        self.ref_bars_stale_max_hours = int(ref_bars_stale_max_hours)
        self.sl_atr_span_1d = int(sl_atr_span_1d)
        self.sl_atr_mult_1d = float(sl_atr_mult_1d)
        self.sl_min_pct = float(sl_min_pct)
        self.sl_max_pct = float(sl_max_pct)
        self.last_data_degraded: bool = False

    def _dual_ema_score(self, closes: np.ndarray) -> float:
        e_f1 = _ema_last(closes, self.ema_fast1)
        e_s1 = _ema_last(closes, self.ema_slow1)
        e_f2 = _ema_last(closes, self.ema_fast2)
        e_s2 = _ema_last(closes, self.ema_slow2)
        t_fast = 1.0 if e_f1 > e_s1 else -1.0
        t_slow = 1.0 if e_f2 > e_s2 else -1.0
        return 0.5 * t_fast + 0.5 * t_slow

    def _compute_state(self, snap: Any) -> Optional[Dict[str, Any]]:
        self.last_data_degraded = False
        eth_1d = snap.bars("1d")
        if len(eth_1d) < self.warmup_days:
            return None

        ref_fn = getattr(snap, "reference_bars", None)
        btc_1d = ref_fn(self.reference_symbol, "1d") if callable(ref_fn) else []
        if not btc_1d:
            self.last_data_degraded = True
            return None

        # P1-2: Strict timestamp intersection alignment & freshness check
        latest_eth_ts = int(eth_1d[-1].ts)
        latest_btc_ts = int(btc_1d[-1].ts)
        if (latest_eth_ts - latest_btc_ts) > self.ref_bars_stale_max_hours * HOUR_MS:
            self.last_data_degraded = True
            return None

        btc_by_ts = {int(b.ts): b for b in btc_1d}
        aligned_eth: List[Bar] = []
        aligned_btc: List[Bar] = []
        for eb in eth_1d:
            bb = btc_by_ts.get(int(eb.ts))
            if bb is not None:
                aligned_eth.append(eb)
                aligned_btc.append(bb)

        if len(aligned_eth) < self.warmup_days:
            self.last_data_degraded = True
            return None

        _, h_eth, l_eth, c_eth, _ = _bars_to_arrays(aligned_eth)
        _, _, _, c_btc, _ = _bars_to_arrays(aligned_btc)
        c_rat = c_eth / np.maximum(c_btc, 1e-12)

        e_sig = self._dual_ema_score(c_eth)
        b_sig = self._dual_ema_score(c_btc)
        r_sig = self._dual_ema_score(c_rat)

        base_dir = (1.0 - self.w_btc) * e_sig + self.w_btc * b_sig
        if base_dir > 0.0:
            rs_dir = base_dir * (
                self.rs_long_catchup_mult if r_sig < 0.0 else self.rs_long_extended_mult
            )
        elif base_dir < 0.0:
            rs_dir = base_dir * (
                self.rs_short_catchdown_mult if r_sig > 0.0 else self.rs_short_extended_mult
            )
        else:
            rs_dir = 0.0

        rv20 = _rolling_pct_rv(c_eth, self.rv_window_days, 365.0, self.rv_fillna)
        raw_scale = float(
            np.clip(
                self.target_vol / max(rv20, self.rv_floor),
                self.vol_scale_min,
                self.vol_scale_max,
            )
        )
        inv_step = 1.0 / max(self.vol_scale_step, 1e-6)
        vscale = round(raw_scale * inv_step) / inv_step
        signed_lev = rs_dir * vscale

        close_px = float(c_eth[-1])
        atr14_1d = _atr_ema_last(h_eth, l_eth, c_eth, self.sl_atr_span_1d)
        sl_pct = float(
            np.clip(
                self.sl_atr_mult_1d * (atr14_1d / max(close_px, 1e-12)),
                self.sl_min_pct,
                self.sl_max_pct,
            )
        )

        return {
            "close": close_px,
            "signed_lev": signed_lev,
            "base_dir": base_dir,
            "e_sig": e_sig,
            "b_sig": b_sig,
            "r_sig": r_sig,
            "vscale": vscale,
            "sl_pct": sl_pct,
        }

    def _build_plan(self, ctx: Any, side: Side, st: Dict[str, Any], reason: str) -> Optional[_EntryPlan]:
        px = st["close"]
        sl = px * (1.0 - st["sl_pct"]) if side == Side.BUY else px * (1.0 + st["sl_pct"])
        lev = max(0.10, abs(float(st["signed_lev"])))
        return _make_entry_plan(
            ctx=ctx,
            side=side,
            entry_px=px,
            hard_sl=sl,
            target_leverage=lev,
            reason=reason,
            meta={
                "strategy_id": self.canonical_id,
                "e_sig": st["e_sig"],
                "b_sig": st["b_sig"],
                "r_sig": st["r_sig"],
                "vscale": st["vscale"],
            },
        )

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        if bar.ts < self.eval_start_ts:
            return None
        st = self._compute_state(snap)
        if st is None:
            return None
        if st["signed_lev"] > 0.05:
            return self._build_plan(ctx, Side.BUY, st, "E1_XASSET_LONG")
        if st["signed_lev"] < -0.05:
            return self._build_plan(ctx, Side.SELL, st, "E1_XASSET_SHORT")
        return None

    def evaluate_open_position(
        self, ctx: Any, bar: Bar, snap: Any, pos: Any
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

        slev = st["signed_lev"]
        if side == "long":
            if slev < -0.05:
                rev = self._build_plan(ctx, Side.SELL, st, "E1_REVERSE_SHORT")
                if rev is not None:
                    return PositionAction(action="REVERSE", reverse_plan=rev, reason="E1_REVERSE_SHORT")
                return PositionAction(action="EXIT", reason="E1_XASSET_EXIT")
            if slev <= 0.05:
                return PositionAction(action="EXIT", reason="E1_XASSET_EXIT")
            return PositionAction(action="HOLD", reason="E1_HOLD_LONG")

        if slev > 0.05:
            rev = self._build_plan(ctx, Side.BUY, st, "E1_REVERSE_LONG")
            if rev is not None:
                return PositionAction(action="REVERSE", reverse_plan=rev, reason="E1_REVERSE_LONG")
            return PositionAction(action="EXIT", reason="E1_XASSET_EXIT")
        if slev >= -0.05:
            return PositionAction(action="EXIT", reason="E1_XASSET_EXIT")
        return PositionAction(action="HOLD", reason="E1_HOLD_SHORT")


# ---------------------------------------------------------------------------
# Strategy 7: ETHVolSqueezeF1BBKCStrategy (ETH_SQUEEZE_F1)
# ---------------------------------------------------------------------------


class ETHVolSqueezeF1BBKCStrategy:
    """ETH_SQUEEZE_F1: 1d BB/KC Squeeze + 4h Volume-Confirmed BB(90,2) Breakout."""

    canonical_id: str = "ETH_SQUEEZE_F1"
    strategy_name: str = "ETH_BBKC_Squeeze_MTF"
    exec_timeframe: str = "4h"
    timeframes: Tuple[str, ...] = ("1h", "4h", "1d")
    requires_taker_buy_volume: bool = False
    fail_closed_without_taker_buy_volume: bool = False
    requires_funding_rate: bool = False
    fail_closed_without_funding_rate: bool = False

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        symbol: str = "ETH/USDT:USDT",
        eval_start_ts: int = 0,
        kc_mult: float = 2.0,
        bb_1d_std: float = 2.0,
        sq_1d_window: int = 20,
        sq_lookback_4h: int = 24,
        bb_window_4h: int = 90,
        bb_std_4h: float = 2.0,
        vol_window_4h: int = 60,
        vol_mult: float = 1.5,
        exit_don_window_4h: int = 60,
        hard_sl_pct: float = 0.10,
        rv_fast_bars_4h: int = 120,
        rv_slow_bars_4h: int = 360,
        rv_ann_factor_4h: float = 2190.0,
        rv_floor: float = 0.05,
        target_vol: float = 0.45,
        min_leverage: float = 0.30,
        max_leverage: float = 1.50,
        **_: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = int(eval_start_ts)
        self.kc_mult = float(kc_mult)
        self.bb_1d_std = float(bb_1d_std)
        self.sq_1d_window = int(sq_1d_window)
        self.sq_lookback_4h = int(sq_lookback_4h)
        self.bb_window_4h = int(bb_window_4h)
        self.bb_std_4h = float(bb_std_4h)
        self.vol_window_4h = int(vol_window_4h)
        self.vol_mult = float(vol_mult)
        self.exit_don_window_4h = int(exit_don_window_4h)
        self.hard_sl_pct = float(hard_sl_pct)
        self.rv_fast_bars_4h = int(rv_fast_bars_4h)
        self.rv_slow_bars_4h = int(rv_slow_bars_4h)
        self.rv_ann_factor_4h = float(rv_ann_factor_4h)
        self.rv_floor = float(rv_floor)
        self.target_vol = float(target_vol)
        self.min_leverage = float(min_leverage)
        self.max_leverage = float(max_leverage)

    def _compute_state(self, snap: Any) -> Optional[Dict[str, Any]]:
        bars_4h = snap.bars("4h")
        bars_1d = snap.bars("1d")
        min_4h = max(self.bb_window_4h, self.vol_window_4h, self.exit_don_window_4h + 1, self.sq_lookback_4h + 2)
        if len(bars_4h) < min_4h or len(bars_1d) < self.sq_1d_window + 2:
            return None

        _, h4, l4, c4, v4 = _bars_to_arrays(bars_4h)
        _, hd, ld, cd, _ = _bars_to_arrays(bars_1d)

        # 1. Macro 1d BB/KC Squeeze flag per 1d bar
        tr_1d = _true_range_series(hd, ld, cd)
        n1d = len(cd)
        sq_1d = np.zeros(n1d, dtype=np.float64)
        w1 = self.sq_1d_window
        for i in range(w1 - 1, n1d):
            atr1 = float(np.mean(tr_1d[i - w1 + 1 : i + 1]))
            std1 = float(np.std(cd[i - w1 + 1 : i + 1], ddof=1))
            if (self.bb_1d_std * std1) < (self.kc_mult * atr1):
                sq_1d[i] = 1.0

        # Strictly causal alignment of 1d squeeze onto prior sq_lookback_4h bars (shifted by 1)
        d1_close_ts = np.array([int(b.ts) + TF_MS["1d"] for b in bars_1d], dtype=np.int64)
        prior_4h_bars = bars_4h[-(self.sq_lookback_4h + 1) : -1]
        sq_recent = False
        for b4 in prior_4h_bars:
            b4_close_ts = int(b4.ts) + TF_MS["4h"]
            idx = int(np.searchsorted(d1_close_ts, b4_close_ts, side="right")) - 1
            if idx >= 0 and sq_1d[idx] > 0.5:
                sq_recent = True
                break

        # 2. 4h BB(90, 2.0)
        bb_seg = c4[-self.bb_window_4h :]
        sma_4h = float(np.mean(bb_seg))
        std_4h = float(np.std(bb_seg, ddof=1))
        bb_up = sma_4h + self.bb_std_4h * std_4h
        bb_dn = sma_4h - self.bb_std_4h * std_4h

        # 3. Volume expansion (quote volume = volume * close)
        qvol = v4 * c4
        qvol_ma = float(np.mean(qvol[-self.vol_window_4h :]))
        vol_ratio = float(qvol[-1] / (qvol_ma + 1e-12))

        # 4. 60-bar shifted 4h Donchian exit channel
        don_hi = float(np.max(h4[-(self.exit_don_window_4h + 1) : -1]))
        don_lo = float(np.min(l4[-(self.exit_don_window_4h + 1) : -1]))

        # 5. Dynamic inverse-volatility sizing: max(RV_120, RV_360)
        rv_fast = _rolling_log_rv(
            c4,
            window=self.rv_fast_bars_4h,
            min_periods=min(self.rv_fast_bars_4h, len(c4) - 1),
            ann_factor=self.rv_ann_factor_4h,
            fallback=float("nan"),
        )
        rv_slow = _rolling_log_rv(
            c4,
            window=self.rv_slow_bars_4h,
            min_periods=min(self.rv_slow_bars_4h, len(c4) - 1),
            ann_factor=self.rv_ann_factor_4h,
            fallback=float("nan"),
        )
        if math.isfinite(rv_fast) and math.isfinite(rv_slow):
            rv_max = max(rv_fast, rv_slow)
        elif math.isfinite(rv_fast):
            rv_max = rv_fast
        else:
            rv_max = float("nan")

        if math.isfinite(rv_max) and rv_max > self.rv_floor:
            lev = float(np.clip(self.target_vol / rv_max, self.min_leverage, self.max_leverage))
        else:
            lev = 1.0

        return {
            "close": float(c4[-1]),
            "sq_recent": sq_recent,
            "bb_up": bb_up,
            "bb_dn": bb_dn,
            "vol_ratio": vol_ratio,
            "don_hi": don_hi,
            "don_lo": don_lo,
            "lev": lev,
        }

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        if bar.ts < self.eval_start_ts:
            return None
        st = self._compute_state(snap)
        if st is None:
            return None
        if st["sq_recent"] and st["vol_ratio"] >= self.vol_mult:
            px = st["close"]
            if px > st["bb_up"]:
                return _make_entry_plan(
                    ctx=ctx,
                    side=Side.BUY,
                    entry_px=px,
                    hard_sl=px * (1.0 - self.hard_sl_pct),
                    target_leverage=st["lev"],
                    reason="F1_BBKC_SQUEEZE_LONG",
                    meta={
                        "strategy_id": self.canonical_id,
                        "vol_ratio": round(st["vol_ratio"], 4),
                    },
                )
            if px < st["bb_dn"]:
                return _make_entry_plan(
                    ctx=ctx,
                    side=Side.SELL,
                    entry_px=px,
                    hard_sl=px * (1.0 + self.hard_sl_pct),
                    target_leverage=st["lev"],
                    reason="F1_BBKC_SQUEEZE_SHORT",
                    meta={
                        "strategy_id": self.canonical_id,
                        "vol_ratio": round(st["vol_ratio"], 4),
                    },
                )
        return None

    def evaluate_open_position(
        self, ctx: Any, bar: Bar, snap: Any, pos: Any
    ) -> PositionAction:
        side = _pos_side_str(pos)
        if side is None:
            return PositionAction(action="HOLD", reason="flat_position")
        st = self._compute_state(snap)
        if st is None:
            return PositionAction(action="HOLD", reason="insufficient_data")

        px = st["close"]
        if side == "long":
            if px < st["don_lo"]:
                return PositionAction(action="EXIT", reason="F1_DONCHIAN_LONG_EXIT")
            return PositionAction(action="HOLD", reason="F1_HOLD_LONG")

        if px > st["don_hi"]:
            return PositionAction(action="EXIT", reason="F1_DONCHIAN_SHORT_EXIT")
        return PositionAction(action="HOLD", reason="F1_HOLD_SHORT")


# ---------------------------------------------------------------------------
# Production Strategy Registry Export (Stage 4B P1-3)
# ---------------------------------------------------------------------------

ETH_STRATEGY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "ETH_MTF_Keltner_Asym": {
        "factory": ETHTrendA1KeltnerStrategy,
        "exec_timeframe": "1h",
        "timeframes": ("1h", "4h", "1d"),
        "slug": "ethklt",
        "canonical_id": "ETH_TREND_A1",
        "kline_limit": 500,
        "trailing_atr_mult": Decimal("4.0"),
        "trailing_activation_atr_mult": None,
        "requires_taker_buy_volume": False,
        "fail_closed_without_taker_buy_volume": False,
        "requires_funding_rate": True,
        "fail_closed_without_funding_rate": False,
        "reference_symbols": (),
        "fail_closed_without_reference_bars": False,
        "description": "ETH 4h Asymmetric Keltner + 1d Bear Macro Filter + Stepped Vol Target",
    },
    "ETH_Crisis_Breakdown_Short": {
        "factory": ETHCrisisC1BreakdownShortStrategy,
        "exec_timeframe": "1h",
        "timeframes": ("1h", "4h"),
        "slug": "ethc1s",
        "canonical_id": "ETH_CRISIS_C1",
        "kline_limit": 500,
        "trailing_atr_mult": Decimal("2.5"),
        "trailing_activation_atr_mult": None,
        "requires_taker_buy_volume": True,
        "fail_closed_without_taker_buy_volume": False,
        "requires_funding_rate": True,
        "fail_closed_without_funding_rate": False,
        "reference_symbols": (),
        "fail_closed_without_reference_bars": False,
        "description": "ETH 1h Vol-Expansion Breakdown Short with 4h Bear Gate",
    },
    "ETH_Bear_Mainwave_Short": {
        "factory": ETHBearC2MainwaveShortStrategy,
        "exec_timeframe": "1h",
        "timeframes": ("1h", "4h", "1d"),
        "slug": "ethc2s",
        "canonical_id": "ETH_BEAR_C2",
        "kline_limit": 500,
        "trailing_atr_mult": Decimal("2.5"),
        "trailing_activation_atr_mult": None,
        "requires_taker_buy_volume": True,
        "fail_closed_without_taker_buy_volume": False,
        "requires_funding_rate": True,
        "fail_closed_without_funding_rate": False,
        "reference_symbols": (),
        "fail_closed_without_reference_bars": False,
        "description": "ETH 1d+4h Bear Mainwave Donchian Breakdown Short",
    },
    "ETH_OFI_Funding_Momentum": {
        "factory": ETHFlowD1OFIFundingStrategy,
        "exec_timeframe": "1h",
        "timeframes": ("1h",),
        "slug": "ethd1f",
        "canonical_id": "ETH_FLOW_D1",
        "kline_limit": 1000,
        "trailing_atr_mult": None,
        "trailing_activation_atr_mult": None,
        "disable_trailing_stop": True,
        "requires_taker_buy_volume": True,
        "fail_closed_without_taker_buy_volume": True,
        "requires_funding_rate": True,
        "fail_closed_without_funding_rate": False,
        "reference_symbols": (),
        "fail_closed_without_reference_bars": False,
        "description": "ETH 1h OFI Momentum + Funding Crowding Composite + EMA504",
    },
    "ETH_Funding_Crowding_Squeeze": {
        "factory": ETHFundingD2SqueezeStrategy,
        "exec_timeframe": "1h",
        "timeframes": ("1h",),
        "slug": "ethd2s",
        "canonical_id": "ETH_FUND_D2",
        "kline_limit": 1000,
        "trailing_atr_mult": None,
        "trailing_activation_atr_mult": None,
        "disable_trailing_stop": True,
        "requires_taker_buy_volume": False,
        "fail_closed_without_taker_buy_volume": False,
        "requires_funding_rate": True,
        "fail_closed_without_funding_rate": True,
        "min_funding_history": 45,
        "funding_stale_max_hours": 16,
        "reference_symbols": (),
        "fail_closed_without_reference_bars": False,
        "description": "ETH 1h Contrarian Funding Crowding & Short-Squeeze + EMA504",
    },
    "ETH_CrossAsset_EMA_RS": {
        "factory": ETHCrossAssetE1EMARSStrategy,
        "exec_timeframe": "1d",
        "timeframes": ("1h", "1d"),
        "slug": "ethe1x",
        "canonical_id": "ETH_XASSET_E1",
        "kline_limit": 500,
        "trailing_atr_mult": None,
        "trailing_activation_atr_mult": None,
        "disable_trailing_stop": True,
        "requires_taker_buy_volume": False,
        "fail_closed_without_taker_buy_volume": False,
        "requires_funding_rate": False,
        "fail_closed_without_funding_rate": False,
        "reference_symbols": ("BTC/USDT:USDT",),
        "fail_closed_without_reference_bars": True,
        "ref_bars_stale_max_hours": 48,
        "description": "ETH 1d Cross-Asset Dual-EMA Trend + ETH/BTC Lead-Lag RS Tilt",
    },
    "ETH_BBKC_Squeeze_MTF": {
        "factory": ETHVolSqueezeF1BBKCStrategy,
        "exec_timeframe": "4h",
        "timeframes": ("1h", "4h", "1d"),
        "slug": "ethf1q",
        "canonical_id": "ETH_SQUEEZE_F1",
        "kline_limit": 500,
        "trailing_atr_mult": None,
        "trailing_activation_atr_mult": None,
        "disable_trailing_stop": True,
        "requires_taker_buy_volume": False,
        "fail_closed_without_taker_buy_volume": False,
        "requires_funding_rate": False,
        "fail_closed_without_funding_rate": False,
        "reference_symbols": (),
        "fail_closed_without_reference_bars": False,
        "description": "ETH 1d BB/KC Squeeze + 4h Volume-Confirmed BB(90,2) Breakout",
    },
}

__all__ = [
    "PositionAction",
    "ETHTrendA1KeltnerStrategy",
    "ETHCrisisC1BreakdownShortStrategy",
    "ETHBearC2MainwaveShortStrategy",
    "ETHFlowD1OFIFundingStrategy",
    "ETHFundingD2SqueezeStrategy",
    "ETHCrossAssetE1EMARSStrategy",
    "ETHVolSqueezeF1BBKCStrategy",
    "ETH_STRATEGY_REGISTRY",
]
