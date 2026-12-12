# -*- coding: utf-8 -*-
"""Production ETH/USDT Perpetual Orthogonal Champion Strategies (v4.5 / ETH_2.5X).

Physically isolated from ``soxl_paradigms.py`` and ``btc_perp_strategies.py`` to
guarantee 100% zero regression on SOXL v4.3 and BTC TIER_3.0X. Implements the
3 Stage-1/3B ETH horserace champions as restart-safe, stateless causal-replay
adapters compatible with ``StrategyScanner``:

  1. ``ETHA1KeltAsymStrategy`` (``ETH_A1_KELT_ASYM``, 4h)
     - 4h Asymmetric Keltner breakout (EMA84 / Wilder ATR24, kL=1.5, kS=1.2).
     - Causal ETH/BTC relative-strength soft tilt (EMA120 on 4h aligned ratio).
     - One-sided high-vol tail cap (RV20 > 95% -> down-scale, floor 0.50, cap 1.60x).
     - 4h-close EMA84 exit + 18% catastrophe hard stop (no trailing stop).

  2. ``ETHTrackCCrashShortStrategy`` (``ETH_TRACK_C_CRASH_SHORT``, 4h)
     - Daily EMA20 bull-market shield + causal ETH/BTC 1d relative weakness gate.
     - 4h 24-bar breakdown + ATR14/ATR60 > 1.10 vol expansion + bearish candle.
     - Strict Binance native ``taker_buy_volume / volume < 0.485`` confirmation.
     - Pure-OHLCV open-position management (EMA20_4h exit, 168h max hold, climax
       bounce TP, and 3.0x ATR breakeven stop lock).

  3. ``TrackDEthOfiFundStrategy`` (``TRACK_D_ETH_OFI_FUND``, 4h)
     - Quote-volume normalized 4h Orderflow Imbalance (EMA42 norm, EMA24 smooth,
       90-bar Z-score) + 8h funding crowding Z-score (45-settlement window).
     - Strict Fail-Closed when ``taker_buy_volume`` is missing/invalid (never CLV).
     - 45% target annual vol with 115% RV20 crash governor (<= 0.55x), 4.0x ATR
       initial stop, and 4.2x ATR trailing stop.
"""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from exbacktest.models import Bar
from exexec.models import ZERO, Side

from .btc_perp_strategies import (
    _bars_to_arrays,
    _ema_last,
    _ema_series,
    _extract_funding_rates,
    _make_entry_plan,
    _pos_side_str,
    _rsi,
)
from .soxl_common import PositionAction, _EntryPlan
from .soxl_data import CausalMarketFeed, TF_MS


def _atr_series_ema(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    span: int,
) -> np.ndarray:
    """Strictly causal EMA-smoothed ATR series matching Track C research math."""
    n = len(closes)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    atr = float(highs[0] - lows[0])
    out[0] = atr
    for i in range(1, n):
        h = float(highs[i])
        l = float(lows[i])
        pc = float(closes[i - 1])
        tr = max(h - l, abs(h - pc), abs(l - pc))
        atr = alpha * tr + (1.0 - alpha) * atr
        out[i] = atr
    return out


def _align_bars_by_ts(
    primary_bars: Sequence[Bar],
    ref_bars: Sequence[Bar],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align primary and reference bars by exact timestamp intersection."""
    if not primary_bars or not ref_bars:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    ref_map: Dict[int, float] = {int(b.ts): float(b.close) for b in ref_bars if float(b.close) > 0.0}
    ts_list: List[int] = []
    p_closes: List[float] = []
    r_closes: List[float] = []
    for b in primary_bars:
        t = int(b.ts)
        rc = ref_map.get(t)
        pc = float(b.close)
        if rc is not None and pc > 0.0:
            ts_list.append(t)
            p_closes.append(pc)
            r_closes.append(rc)
    return (
        np.array(ts_list, dtype=np.int64),
        np.array(p_closes, dtype=np.float64),
        np.array(r_closes, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Strategy 1: ETH_A1_KELT_ASYM (4h Asymmetric Keltner + ETH/BTC Soft Tilt)
# ---------------------------------------------------------------------------


class ETHA1KeltAsymStrategy:
    """ETH-Native 4h Asymmetric Keltner Trend Strategy (``ETH_A1_KELT_ASYM``)."""

    canonical_id: str = "ETH_A1_KELT_ASYM"
    strategy_name: str = "ETH_4h_Asym_Keltner_EthBtcTilt_TailCap"
    exec_timeframe: str = "4h"
    timeframes: Tuple[str, ...] = ("4h",)
    requires_taker_buy_volume: bool = False
    fail_closed_without_taker_buy_volume: bool = False
    requires_reference_symbols: Tuple[str, ...] = ("BTC/USDT:USDT",)
    reference_timeframes: Tuple[str, ...] = ("4h",)
    trailing_atr_mult: float = 0.0

    def __init__(
        self,
        feed: Optional[CausalMarketFeed] = None,
        *,
        symbol: str = "ETH/USDT:USDT",
        eval_start_ts: int = 0,
        ema_n: int = 84,
        atr_n: int = 24,
        k_long_in: float = 1.5,
        k_short_in: float = 1.2,
        k_long_out: float = 0.0,
        k_short_out: float = 0.0,
        long_mult: float = 1.0,
        short_mult: float = 0.75,
        cat_stop_pct: Optional[float] = 0.18,
        use_ethbtc_tilt: bool = True,
        ethbtc_ema_4h: int = 120,
        ethbtc_weak_long_mult: float = 0.60,
        ethbtc_weak_short_mult: float = 1.20,
        ethbtc_strong_long_mult: float = 1.10,
        ethbtc_strong_short_mult: float = 0.50,
        use_tail_vol_cap: bool = True,
        base_leverage: float = 1.35,
        tail_rv_thresh: float = 0.95,
        tail_floor: float = 0.50,
        max_lev: float = 1.60,
        max_leverage: Optional[float] = None,
        asset_profile: Optional[Any] = None,
        **_kwargs: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = eval_start_ts
        self.ema_n = int(ema_n)
        self.atr_n = int(atr_n)
        self.k_long_in = float(k_long_in)
        self.k_short_in = float(k_short_in)
        self.k_long_out = float(k_long_out)
        self.k_short_out = float(k_short_out)
        self.long_mult = float(long_mult)
        self.short_mult = float(short_mult)
        self.cat_stop_pct = float(cat_stop_pct) if cat_stop_pct is not None else None
        self.use_ethbtc_tilt = bool(use_ethbtc_tilt)
        self.ethbtc_ema_4h = int(ethbtc_ema_4h)
        self.ethbtc_weak_long_mult = float(ethbtc_weak_long_mult)
        self.ethbtc_weak_short_mult = float(ethbtc_weak_short_mult)
        self.ethbtc_strong_long_mult = float(ethbtc_strong_long_mult)
        self.ethbtc_strong_short_mult = float(ethbtc_strong_short_mult)
        self.use_tail_vol_cap = bool(use_tail_vol_cap)
        self.base_leverage = float(base_leverage)
        self.tail_rv_thresh = float(tail_rv_thresh)
        self.tail_floor = float(tail_floor)
        eff_max_lev = float(max_lev)
        if max_leverage is not None:
            eff_max_lev = min(float(max_lev), float(max_leverage)) if float(max_leverage) < eff_max_lev else float(max_lev)
        self.max_lev = eff_max_lev
        self.max_leverage = eff_max_lev
        self.asset_profile = asset_profile
        self._last_exit_bar_ts: Optional[int] = None

    @staticmethod
    def _compute_rv20(closes: np.ndarray) -> float:
        n4 = len(closes)
        win = min(121, n4)
        if win < 20:
            return 0.75
        cs = closes[-win:]
        rets = np.diff(cs) / np.maximum(cs[:-1], 1e-9)
        sd = float(np.std(rets, ddof=1))
        return max(0.15, sd * math.sqrt(6.0 * 365.0))

    def _compute_ratio_strong(self, snap: Any, bars_4h: Sequence[Bar]) -> Optional[bool]:
        if not self.use_ethbtc_tilt:
            return None
        ref_fn = getattr(snap, "reference_bars", None)
        if not callable(ref_fn):
            return None
        btc_4h = ref_fn("BTC/USDT:USDT", "4h", limit=400) or []
        if not btc_4h or not bars_4h:
            return None
        if abs(int(bars_4h[-1].ts) - int(btc_4h[-1].ts)) > 2 * TF_MS["4h"]:
            return None
        _ts, eth_c, btc_c = _align_bars_by_ts(bars_4h, btc_4h)
        if len(eth_c) < self.ethbtc_ema_4h:
            return None
        ratios = eth_c / np.maximum(btc_c, 1e-9)
        ar = 2.0 / (self.ethbtc_ema_4h + 1.0)
        ratio_ema = float(ratios[0])
        for r in ratios[1:]:
            ratio_ema = ar * float(r) + (1.0 - ar) * ratio_ema
        return bool(float(ratios[-1]) > ratio_ema)

    def _compute_keltner_series(
        self, bars_4h: Sequence[Bar]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Causal replay of EMA84 and Wilder ATR24 matching Track A research loop."""
        n = len(bars_4h)
        emas = np.empty(n, dtype=np.float64)
        atrs = np.empty(n, dtype=np.float64)
        uppers = np.empty(n, dtype=np.float64)
        lowers = np.empty(n, dtype=np.float64)
        ae = 2.0 / (self.ema_n + 1.0)
        aa = 1.0 / float(self.atr_n)
        ema_v: Optional[float] = None
        atr_v: Optional[float] = None
        prev_c: Optional[float] = None
        for i, b in enumerate(bars_4h):
            h = float(b.high)
            l = float(b.low)
            c = float(b.close)
            tr = (h - l) if prev_c is None else max(h - l, abs(h - prev_c), abs(l - prev_c))
            prev_c = c
            if ema_v is None:
                ema_v = c
                atr_v = tr
            else:
                ema_v = ae * c + (1.0 - ae) * ema_v
                atr_v = aa * tr + (1.0 - aa) * atr_v  # type: ignore[operator]
            emas[i] = ema_v
            atrs[i] = atr_v
            uppers[i] = ema_v + self.k_long_in * atr_v
            lowers[i] = ema_v - self.k_short_in * atr_v
        return emas, atrs, uppers, lowers

    def _size_for_side(
        self, side_sign: int, closes: np.ndarray, ratio_strong: Optional[bool]
    ) -> float:
        base_dir = self.long_mult if side_sign > 0 else self.short_mult
        if base_dir <= 0.0:
            return 0.0
        eb_mult = 1.0
        if self.use_ethbtc_tilt and ratio_strong is not None:
            if side_sign > 0:
                eb_mult = self.ethbtc_strong_long_mult if ratio_strong else self.ethbtc_weak_long_mult
            else:
                eb_mult = self.ethbtc_strong_short_mult if ratio_strong else self.ethbtc_weak_short_mult

        tail_scalar = 1.0
        if self.use_tail_vol_cap:
            rv = self._compute_rv20(closes)
            tail_scalar = max(self.tail_floor, min(1.0, self.tail_rv_thresh / rv))

        return min(self.max_lev, max(0.0, self.base_leverage * base_dir * eb_mult * tail_scalar))

    def _is_waiting_rearm(
        self,
        bars_4h: Sequence[Bar],
        uppers: np.ndarray,
        lowers: np.ndarray,
        side_sign: int,
    ) -> bool:
        """Stateless equivalence of ``_wait_rearm`` after a recent stop-out."""
        if self._last_exit_bar_ts is None:
            return False
        exit_ts = int(self._last_exit_bar_ts)
        n = len(bars_4h)
        exit_idx: Optional[int] = None
        for idx in range(max(0, n - 84), n):
            if int(bars_4h[idx].ts) == exit_ts:
                exit_idx = idx
                break
        if exit_idx is None:
            return False
        if exit_idx >= n - 1:
            # Stopped out on or at the current bar: require reset on subsequent bar
            cur_c = float(bars_4h[-1].close)
            if side_sign > 0:
                return cur_c > float(uppers[-1])
            return cur_c < float(lowers[-1])

        # Check if any bar after exit_idx reset inside the band
        for j in range(exit_idx + 1, n):
            cj = float(bars_4h[j].close)
            if side_sign > 0 and cj <= float(uppers[j]):
                return False
            if side_sign < 0 and cj >= float(lowers[j]):
                return False
        return True

    def _compute_state(self, snap: Any) -> Optional[Dict[str, Any]]:
        bars_4h = snap.bars("4h", limit=400)
        if len(bars_4h) < max(self.ema_n, self.atr_n):
            return None
        emas, atrs, uppers, lowers = self._compute_keltner_series(bars_4h)
        closes = np.array([float(b.close) for b in bars_4h], dtype=np.float64)
        ratio_strong = self._compute_ratio_strong(snap, bars_4h)
        return {
            "bars_4h": bars_4h,
            "closes": closes,
            "cur_c": float(closes[-1]),
            "ema84": float(emas[-1]),
            "atr24": float(atrs[-1]),
            "upper": float(uppers[-1]),
            "lower": float(lowers[-1]),
            "uppers": uppers,
            "lowers": lowers,
            "ratio_strong": ratio_strong,
        }

    def _build_plan(
        self,
        ctx: Any,
        side: Side,
        st: Dict[str, Any],
        reason: str,
    ) -> Optional[_EntryPlan]:
        side_sign = 1 if side is Side.BUY else -1
        lev = self._size_for_side(side_sign, st["closes"], st["ratio_strong"])
        if lev <= 1e-6:
            return None
        px = st["cur_c"]
        cat_pct = self.cat_stop_pct if self.cat_stop_pct is not None else 0.18
        sl = px * (1.0 - cat_pct) if side is Side.BUY else px * (1.0 + cat_pct)
        return _make_entry_plan(
            ctx=ctx,
            side=side,
            entry_px=px,
            hard_sl=sl,
            target_leverage=lev,
            reason=reason,
            conviction_score=1.0,
            meta={
                "disable_trailing_stop": True,
                "trail_dist_atr_mult": None,
                "ratio_strong": st["ratio_strong"],
            },
        )

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        st = self._compute_state(snap)
        if st is None:
            return None
        cur_c = st["cur_c"]
        if cur_c > st["upper"]:
            if self._is_waiting_rearm(st["bars_4h"], st["uppers"], st["lowers"], 1):
                return None
            return self._build_plan(ctx, Side.BUY, st, "KELT_LONG")
        if cur_c < st["lower"]:
            if self._is_waiting_rearm(st["bars_4h"], st["uppers"], st["lowers"], -1):
                return None
            return self._build_plan(ctx, Side.SELL, st, "KELT_SHORT")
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
            return PositionAction(action="HOLD", reason="insufficient_bars")

        cur_c = st["cur_c"]
        ema = st["ema84"]
        atr = st["atr24"]

        if side == "long":
            if cur_c < st["lower"]:
                rev_plan = self._build_plan(ctx, Side.SELL, st, "KELT_SHORT")
                if rev_plan is not None:
                    return PositionAction(action="REVERSE", reverse_plan=rev_plan, reason="KELT_SHORT")
                return PositionAction(action="EXIT", reason="KELT_EXIT_L")
            if cur_c < ema - self.k_long_out * atr:
                return PositionAction(action="EXIT", reason="KELT_EXIT_L")
            return PositionAction(action="HOLD", reason="KELT_HOLD_L")

        if cur_c > st["upper"]:
            rev_plan = self._build_plan(ctx, Side.BUY, st, "KELT_LONG")
            if rev_plan is not None:
                return PositionAction(action="REVERSE", reverse_plan=rev_plan, reason="KELT_LONG")
            return PositionAction(action="EXIT", reason="KELT_EXIT_S")
        if cur_c > ema + self.k_short_out * atr:
            return PositionAction(action="EXIT", reason="KELT_EXIT_S")
        return PositionAction(action="HOLD", reason="KELT_HOLD_S")


# ---------------------------------------------------------------------------
# Strategy 2: ETH_TRACK_C_CRASH_SHORT (4h Crash Cascade Short)
# ---------------------------------------------------------------------------


class ETHTrackCCrashShortStrategy:
    """ETH High-Vol Breakdown & Liquidation Cascade Short (``ETH_TRACK_C_CRASH_SHORT``)."""

    canonical_id: str = "ETH_TRACK_C_CRASH_SHORT"
    strategy_name: str = "ETH_Crash_Cascade_Short"
    exec_timeframe: str = "4h"
    timeframes: Tuple[str, ...] = ("4h", "1d")
    requires_taker_buy_volume: bool = True
    fail_closed_without_taker_buy_volume: bool = True
    requires_reference_symbols: Tuple[str, ...] = ("BTC/USDT:USDT",)
    reference_timeframes: Tuple[str, ...] = ("1d",)
    trailing_atr_mult: Optional[float] = None

    def __init__(
        self,
        feed: Optional[CausalMarketFeed] = None,
        *,
        symbol: str = "ETH/USDT:USDT",
        eval_start_ts: int = 0,
        bd_lookback_4h: int = 24,
        vol_exp_ratio: float = 1.10,
        base_sl_atr: float = 2.8,
        exit_ema_4h: int = 20,
        crash_leverage: float = 1.35,
        target_ann_vol: float = 0.70,
        cooldown_bars: int = 3,
        tbr_max_thresh: float = 0.485,
        eb_ema_span_1d: int = 14,
        eb_mom5_thresh: float = -0.01,
        be_activate_atr: float = 3.0,
        climax_profit_atr: float = 2.5,
        climax_rsi_4h: float = 22.0,
        climax_lower_wick: float = 0.030,
        max_hold_hours_crash: int = 168,
        use_slow_bear: bool = False,
        max_leverage: float = 1.60,
        asset_profile: Optional[Any] = None,
        **_kwargs: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = eval_start_ts
        self.bd_lookback_4h = int(bd_lookback_4h)
        self.vol_exp_ratio = float(vol_exp_ratio)
        self.base_sl_atr = float(base_sl_atr)
        self.exit_ema_4h = int(exit_ema_4h)
        self.crash_leverage = float(crash_leverage)
        self.target_ann_vol = float(target_ann_vol)
        self.cooldown_bars = int(cooldown_bars)
        self.tbr_max_thresh = float(tbr_max_thresh)
        self.eb_ema_span_1d = int(eb_ema_span_1d)
        self.eb_mom5_thresh = float(eb_mom5_thresh)
        self.be_activate_atr = float(be_activate_atr)
        self.climax_profit_atr = float(climax_profit_atr)
        self.climax_rsi_4h = float(climax_rsi_4h)
        self.climax_lower_wick = float(climax_lower_wick)
        self.max_hold_hours_crash = int(max_hold_hours_crash)
        self.use_slow_bear = bool(use_slow_bear)
        self.max_leverage = float(max_leverage)
        self.trailing_atr_mult = None
        self.asset_profile = asset_profile
        self._last_exit_bar_ts: Optional[int] = None

    def _compute_leverage(self, closes_1d: np.ndarray) -> float:
        c1d = closes_1d[-21:] if len(closes_1d) >= 21 else closes_1d
        rets = c1d[1:] / np.maximum(c1d[:-1], 1e-9) - 1.0
        rv20 = float(np.std(rets, ddof=1)) * math.sqrt(365.0) if len(rets) > 1 else 0.70
        scale = min(1.15, max(0.40, self.target_ann_vol / max(rv20, 1e-6)))
        return round(min(self.max_leverage, self.crash_leverage * scale), 4)

    def _is_eth_btc_weak(self, snap: Any, bars_1d: Sequence[Bar]) -> bool:
        ref_fn = getattr(snap, "reference_bars", None)
        if not callable(ref_fn):
            return False
        btc_1d = ref_fn("BTC/USDT:USDT", "1d", limit=60) or []
        if not btc_1d or not bars_1d:
            return False
        if abs(int(bars_1d[-1].ts) - int(btc_1d[-1].ts)) > 2 * TF_MS["1d"]:
            return False
        _ts, eth_c, btc_c = _align_bars_by_ts(bars_1d, btc_1d)
        span = self.eb_ema_span_1d
        if len(eth_c) < span * 2:
            return False
        n_w = min(len(eth_c), span * 3)
        r1d = eth_c[-n_w:] / np.maximum(btc_c[-n_w:], 1e-9)
        cur_r = float(r1d[-1])
        below_ema = cur_r < _ema_last(r1d, span)
        mom5_weak = (len(r1d) >= 5) and (cur_r < float(r1d[-5]) * (1.0 + self.eb_mom5_thresh))
        return bool(below_ema or mom5_weak)

    def _is_taker_sell_4h(self, latest_bar: Bar) -> bool:
        tbv = getattr(latest_bar, "taker_buy_volume", None)
        vol = float(latest_bar.volume)
        if tbv is None or vol <= 1e-12:
            return False
        return (float(tbv) / vol) < self.tbr_max_thresh

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        if self._last_exit_bar_ts is not None and self.cooldown_bars > 0:
            if (int(bar.ts) - int(self._last_exit_bar_ts)) < self.cooldown_bars * TF_MS["4h"]:
                return None

        bars_4h = snap.bars("4h", limit=120)
        bars_1d = snap.bars("1d", limit=120)
        if len(bars_4h) < 120 or len(bars_1d) < 65:
            return None

        o4, h4, l4, c4, _v4 = _bars_to_arrays(bars_4h)
        _o1d, _h1d, _l1d, c1d, _v1d = _bars_to_arrays(bars_1d)

        ema20_1d = _ema_last(c1d, 20)
        cur_c = float(c4[-1])
        cur_o = float(o4[-1])

        # Daily bull-market shield
        if cur_c >= ema20_1d:
            return None

        # Causal ETH/BTC relative weakness confirmation
        if not self._is_eth_btc_weak(snap, bars_1d):
            return None

        atr14_series = _atr_series_ema(h4, l4, c4, 14)
        atr60_series = _atr_series_ema(h4, l4, c4, 60)
        atr14 = float(atr14_series[-1])
        atr60 = float(atr60_series[-1])

        prev_low = float(np.min(l4[-(self.bd_lookback_4h + 1) : -1]))
        if not (
            cur_c < prev_low
            and cur_c < cur_o
            and atr60 > 1e-9
            and atr14 > self.vol_exp_ratio * atr60
        ):
            return None

        # Strict Binance native taker_buy_volume confirmation (no CLV fallback)
        if not self._is_taker_sell_4h(bars_4h[-1]):
            return None

        lev = self._compute_leverage(c1d)
        sl = cur_c + self.base_sl_atr * max(atr14, cur_c * 0.008)
        return _make_entry_plan(
            ctx=ctx,
            side=Side.SELL,
            entry_px=cur_c,
            hard_sl=sl,
            target_leverage=lev,
            reason="CRASH_BD_SHORT",
            conviction_score=1.0,
            meta={
                "disable_trailing_stop": True,
                "trail_dist_atr_mult": None,
                "entry_atr_4h": atr14,
            },
        )

    def evaluate_open_position(
        self,
        ctx: Any,
        bar: Bar,
        snap: Any,
        pos: Any,
    ) -> PositionAction:
        """Pure OHLCV position management (continues working even when TBV/BTC ref degraded)."""
        side = _pos_side_str(pos)
        if side != "short":
            return PositionAction(action="HOLD", reason="not_short")

        bars_4h = snap.bars("4h", limit=180)
        if len(bars_4h) < 25:
            return PositionAction(action="HOLD", reason="insufficient_bars")

        o4, h4, l4, c4, _v4 = _bars_to_arrays(bars_4h)
        atr14_series = _atr_series_ema(h4, l4, c4, 14)
        atr14 = float(atr14_series[-1])
        ema20_4h = _ema_last(c4, self.exit_ema_4h)
        cur_c, cur_o, cur_l = float(c4[-1]), float(o4[-1]), float(l4[-1])

        if cur_c > ema20_4h:
            return PositionAction(action="EXIT", reason="CRASH_EMA_EXIT")

        since_ts = int(
            getattr(pos, "opened_ts_ms", 0)
            or getattr(pos, "entry_ts_ms", 0)
            or getattr(pos, "updated_ts_ms", 0)
            or 0
        )
        if self.max_hold_hours_crash > 0 and since_ts > 0:
            held_ms = int(bar.ts) - since_ts
            if held_ms >= self.max_hold_hours_crash * 3_600_000:
                return PositionAction(action="EXIT", reason="CRASH_MAX_HOLD")

        entry_atr_4h = 0.0
        if since_ts > 0:
            for idx, b4 in enumerate(bars_4h):
                if int(b4.ts) >= since_ts:
                    entry_atr_4h = float(atr14_series[idx])
                    break
        eff_atr = max(atr14, entry_atr_4h, cur_c * 0.008)

        entry_px = float(getattr(pos, "entry_price", ZERO) or ZERO)
        if entry_px <= 0.0:
            return PositionAction(action="HOLD", reason="HOLD_SHORT")

        profit_px = entry_px - cur_c

        if profit_px >= self.climax_profit_atr * eff_atr:
            rsi14 = _rsi(c4, 14)
            lower_wick = (min(cur_o, cur_c) - cur_l) / max(cur_c, 1e-9)
            if (rsi14 <= self.climax_rsi_4h and cur_c > cur_o) or (
                lower_wick >= self.climax_lower_wick and cur_c > cur_o
            ):
                return PositionAction(action="EXIT", reason="CRASH_CLIMAX_TP")

        if self.be_activate_atr > 0 and profit_px >= self.be_activate_atr * eff_atr:
            be_sl = entry_px * 0.996
            cur_sl_raw = getattr(pos, "hard_sl", None)
            if cur_sl_raw is None:
                cur_sl_raw = getattr(pos, "stop_loss", None)
            cur_sl = float(cur_sl_raw) if cur_sl_raw is not None else None
            if be_sl > cur_c and (cur_sl is None or be_sl < cur_sl * 0.998):
                return PositionAction(
                    action="UPDATE_SL",
                    new_stop_loss=Decimal(f"{be_sl:.8f}"),
                    reason="CRASH_BE_LOCK",
                )

        return PositionAction(action="HOLD", reason="HOLD_SHORT")


# ---------------------------------------------------------------------------
# Strategy 3: TRACK_D_ETH_OFI_FUND (4h Orderflow + 8h Funding Crowding)
# ---------------------------------------------------------------------------


class TrackDEthOfiFundStrategy:
    """Native ETH/USDT Perpetual Orderflow + 8h Funding Crowding Strategy."""

    canonical_id: str = "TRACK_D_ETH_OFI_FUND"
    strategy_name: str = "ETH_Orderflow_Funding_Crowding"
    exec_timeframe: str = "4h"
    timeframes: Tuple[str, ...] = ("4h",)
    requires_taker_buy_volume: bool = True
    fail_closed_without_taker_buy_volume: bool = True
    min_funding_history: int = 45
    requires_reference_symbols: Tuple[str, ...] = ()
    reference_timeframes: Tuple[str, ...] = ()
    trailing_atr_mult: float = 4.2

    def __init__(
        self,
        feed: Optional[CausalMarketFeed] = None,
        *,
        symbol: str = "ETH/USDT:USDT",
        eval_start_ts: int = 0,
        ofi_smooth_span: int = 24,
        ofi_z_window: int = 90,
        use_funding: bool = True,
        fr_z_window: int = 45,
        fr_weight: float = 0.65,
        fr_crowd_long_cap_z: float = 1.25,
        fr_crowd_short_cap_z: float = -1.50,
        entry_th: float = 0.80,
        exit_th: float = 0.20,
        min_hold_4h: int = 4,
        use_vol_target: bool = True,
        target_ann_vol: float = 0.45,
        fixed_leverage: float = 1.0,
        max_leverage: float = 1.80,
        rebal_deadband: float = 0.35,
        stop_atr_mult: float = 4.0,
        trail_atr_mult: float = 4.2,
        use_trailing: bool = True,
        asset_profile: Optional[Any] = None,
        **_kwargs: Any,
    ) -> None:
        self.feed = feed
        self.symbol = symbol
        self.eval_start_ts = eval_start_ts
        self.ofi_smooth_span = int(ofi_smooth_span)
        self.ofi_z_window = int(ofi_z_window)
        self.use_funding = bool(use_funding)
        self.fr_z_window = int(fr_z_window)
        self.fr_weight = float(fr_weight)
        self.fr_crowd_long_cap_z = float(fr_crowd_long_cap_z)
        self.fr_crowd_short_cap_z = float(fr_crowd_short_cap_z)
        self.entry_th = float(entry_th)
        self.exit_th = float(exit_th)
        self.min_hold_4h = int(min_hold_4h)
        self.use_vol_target = bool(use_vol_target)
        self.target_ann_vol = float(target_ann_vol)
        self.fixed_leverage = float(fixed_leverage)
        # P1-07: Lock Track D strategy leverage cap to 1.80x so account-level 2.5x cannot elevate it
        self.max_leverage = min(1.80, float(max_leverage))
        self.rebal_deadband = float(rebal_deadband)
        self.stop_atr_mult = float(stop_atr_mult)
        self.trail_atr_mult = float(trail_atr_mult)
        self.use_trailing = bool(use_trailing)
        self.trailing_atr_mult = float(trail_atr_mult)
        self.asset_profile = asset_profile
        self._last_exit_bar_ts: Optional[int] = None
        self.last_data_degraded: bool = False

    def _compute_state(self, snap: Any) -> Optional[Dict[str, Any]]:
        self.last_data_degraded = False
        min_bars = max(self.ofi_z_window + 50, 120)
        look = max(self.ofi_z_window + 80, 200)
        bars_4h = snap.bars("4h", limit=look)
        if len(bars_4h) < min_bars:
            return None

        # P1-07: Strict real-time Fail-Closed on last 3 bars; historical single-point gaps
        # (missing ratio <= 2% and outside the latest 3 bars) are skipped neutrally instead of
        # poisoning the entire 23-day lookback window (NEVER CLV proxy).
        def _tbv_is_valid(bar_obj: Any) -> bool:
            raw_tbv = getattr(bar_obj, "taker_buy_volume", None)
            if raw_tbv is None:
                return False
            try:
                val = float(raw_tbv)
            except (TypeError, ValueError):
                return False
            return math.isfinite(val) and val > 0.0

        check_window = bars_4h[-min_bars:]
        last3_has_missing = any(not _tbv_is_valid(b) for b in bars_4h[-3:])
        missing_count = sum(1 for b in check_window if not _tbv_is_valid(b))
        missing_ratio = missing_count / float(len(check_window)) if check_window else 1.0
        if last3_has_missing or missing_ratio > 0.02:
            self.last_data_degraded = True
            return None

        fr_arr = _extract_funding_rates(snap, limit=90)
        if self.use_funding and len(fr_arr) < self.min_funding_history:
            return None

        _o, h4, l4, c4, v4 = _bars_to_arrays(bars_4h)
        # P1-07: Unify numerator/denominator price basis for delta_qv:
        # prefer native taker_buy_quote_volume paired with quote_volume; otherwise use volume * close for both.
        qv_vals: List[float] = []
        delta_qv_vals: List[float] = []
        for b in bars_4h:
            vol_close = float(b.volume) * float(b.close)
            raw_qv = getattr(b, "quote_volume", None)
            raw_tbqv = getattr(b, "taker_buy_quote_volume", None)
            has_native_pair = False
            if raw_qv is not None and raw_tbqv is not None:
                try:
                    qv_native = float(raw_qv)
                    tbqv_native = float(raw_tbqv)
                    if math.isfinite(qv_native) and qv_native > 0.0 and math.isfinite(tbqv_native) and tbqv_native > 0.0:
                        has_native_pair = True
                except (TypeError, ValueError):
                    has_native_pair = False
            if has_native_pair:
                qv_bar = qv_native
                delta_bar = 2.0 * tbqv_native - qv_native
            else:
                qv_bar = vol_close
                if _tbv_is_valid(b):
                    tbqv_bar = float(getattr(b, "taker_buy_volume", ZERO) or ZERO) * float(b.close)
                    delta_bar = 2.0 * tbqv_bar - qv_bar
                else:
                    # Neutral skip for occasional historical missing TBV bar
                    delta_bar = 0.0
            qv_vals.append(qv_bar)
            delta_qv_vals.append(delta_bar)

        qv4 = np.array(qv_vals, dtype=np.float64)
        delta_qv = np.array(delta_qv_vals, dtype=np.float64)
        ema_qv = _ema_series(qv4, 42)
        norm_ofi = delta_qv / np.maximum(ema_qv, 1.0)
        ofi_sm = _ema_series(norm_ofi, self.ofi_smooth_span)

        w_ofi = ofi_sm[-self.ofi_z_window :]
        sd_ofi = float(np.std(w_ofi))
        z_ofi = float((ofi_sm[-1] - np.mean(w_ofi)) / sd_ofi) if sd_ofi > 1e-9 else 0.0
        z_ofi = max(-3.0, min(3.0, z_ofi))

        fr_z = 0.0
        if self.use_funding and len(fr_arr) >= self.fr_z_window:
            fr_win = fr_arr[-self.fr_z_window :]
            fr_m3 = float(np.mean(fr_win[-3:]))
            fr_mean = float(np.mean(fr_win))
            fr_sd = float(np.std(fr_win))
            if fr_sd > 1e-9:
                fr_z = (fr_m3 - fr_mean) / fr_sd
            fr_z = max(-3.5, min(3.5, fr_z))

        score = (1.0 - self.fr_weight) * z_ofi - self.fr_weight * fr_z if self.use_funding else z_ofi

        rets4 = c4[1:] / np.maximum(c4[:-1], 1e-9) - 1.0
        rv_win = rets4[-120:] if len(rets4) >= 120 else rets4
        ann_vol = float(np.std(rv_win, ddof=1)) * math.sqrt(365.0 * 6.0) if len(rv_win) > 2 else 0.80
        ann_vol = max(ann_vol, 0.20)

        tr = np.maximum(
            h4[1:] - l4[1:],
            np.maximum(np.abs(h4[1:] - c4[:-1]), np.abs(l4[1:] - c4[:-1])),
        )
        atr4 = float(np.mean(tr[-14:])) if len(tr) >= 14 else float(np.mean(tr))
        cur_close = float(c4[-1])

        if self.use_vol_target:
            base_lev = self.target_ann_vol / ann_vol
            if ann_vol >= 1.15:
                base_lev = min(base_lev, 0.55)
            base_lev = max(0.25, min(self.max_leverage, base_lev))
        else:
            base_lev = min(self.fixed_leverage, self.max_leverage)

        return {
            "bars_4h": bars_4h,
            "cur_close": cur_close,
            "atr4": atr4,
            "base_lev": base_lev,
            "score": score,
            "z_ofi": z_ofi,
            "fr_z": fr_z,
            "ann_vol": ann_vol,
        }

    def _build_plan(
        self,
        ctx: Any,
        side: Side,
        st: Dict[str, Any],
        reason: str,
    ) -> Optional[_EntryPlan]:
        px = st["cur_close"]
        atr4 = st["atr4"]
        if side is Side.BUY:
            sl = max(px - self.stop_atr_mult * atr4, px * 0.78)
        else:
            sl = min(px + self.stop_atr_mult * atr4, px * 1.22)
        return _make_entry_plan(
            ctx=ctx,
            side=side,
            entry_px=px,
            hard_sl=sl,
            target_leverage=st["base_lev"],
            reason=reason,
            conviction_score=abs(st["score"]),
            meta={
                "disable_trailing_stop": not self.use_trailing,
                "trail_dist_atr_mult": str(self.trail_atr_mult) if self.use_trailing else None,
                "score": round(st["score"], 4),
                "z_ofi": round(st["z_ofi"], 4),
                "fr_z": round(st["fr_z"], 4),
            },
        )

    def generate_entry(self, ctx: Any, bar: Bar, snap: Any) -> Optional[_EntryPlan]:
        st = self._compute_state(snap)
        if st is None:
            return None
        score = st["score"]
        fr_z = st["fr_z"]
        if score >= self.entry_th:
            if (not self.use_funding) or (fr_z < self.fr_crowd_long_cap_z):
                return self._build_plan(ctx, Side.BUY, st, "LONG_SIG")
        elif score <= -self.entry_th:
            if (not self.use_funding) or (fr_z > self.fr_crowd_short_cap_z):
                return self._build_plan(ctx, Side.SELL, st, "SHORT_SIG")
        return None

    def _evaluate_ohlcv_trailing(
        self,
        *,
        bars_4h: Sequence[Bar],
        pos: Any,
        side: str,
        cur_close: float,
        atr4: float,
        since_ts: int,
        data_degraded: bool = False,
    ) -> Optional[PositionAction]:
        if not (self.use_trailing and atr4 > 0.0):
            return None
        cur_sl_raw = getattr(pos, "hard_sl", None)
        if cur_sl_raw is None:
            cur_sl_raw = getattr(pos, "stop_loss", None)
        cur_sl = float(cur_sl_raw) if cur_sl_raw is not None else None
        persisted_peak_raw = getattr(pos, "peak_favorable_price", None)
        persisted_peak: Optional[float] = None
        if persisted_peak_raw is not None:
            try:
                _pf = float(persisted_peak_raw)
                if math.isfinite(_pf) and _pf > 0.0:
                    persisted_peak = _pf
            except (TypeError, ValueError):
                persisted_peak = None

        meta: Dict[str, Any] = {"data_degraded": True} if data_degraded else {}
        if side == "long":
            ref_hi = cur_close
            if persisted_peak is not None:
                ref_hi = max(ref_hi, persisted_peak)
            for b4 in bars_4h:
                if since_ts <= 0 or int(b4.ts) >= since_ts:
                    ref_hi = max(ref_hi, float(b4.high))
            cand_sl = max(ref_hi - self.trail_atr_mult * atr4, cur_close * 0.78)
            new_sl = max(cur_sl, cand_sl) if cur_sl is not None else cand_sl
            if new_sl < cur_close and (
                cur_sl is None or (new_sl - cur_sl) / max(cur_sl, 1e-9) > 0.001
            ):
                return PositionAction(
                    action="UPDATE_SL",
                    new_stop_loss=Decimal(f"{new_sl:.8f}"),
                    reason="TRAIL_UPDATE_DEGRADED" if data_degraded else "TRAIL_UPDATE",
                    meta=meta,
                )
        else:
            ref_lo = cur_close
            if persisted_peak is not None:
                ref_lo = min(ref_lo, persisted_peak)
            for b4 in bars_4h:
                if since_ts <= 0 or int(b4.ts) >= since_ts:
                    ref_lo = min(ref_lo, float(b4.low))
            cand_sl = min(ref_lo + self.trail_atr_mult * atr4, cur_close * 1.22)
            new_sl = min(cur_sl, cand_sl) if cur_sl is not None else cand_sl
            if new_sl > cur_close and (
                cur_sl is None or (cur_sl - new_sl) / max(cur_sl, 1e-9) > 0.001
            ):
                return PositionAction(
                    action="UPDATE_SL",
                    new_stop_loss=Decimal(f"{new_sl:.8f}"),
                    reason="TRAIL_UPDATE_DEGRADED" if data_degraded else "TRAIL_UPDATE",
                    meta=meta,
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

        since_ts = int(
            getattr(pos, "opened_ts_ms", 0)
            or getattr(pos, "entry_ts_ms", 0)
            or getattr(pos, "updated_ts_ms", 0)
            or 0
        )

        st = self._compute_state(snap)
        if st is None:
            if self.last_data_degraded:
                # P1-07: During TBV degradation, still advance pure-OHLCV 4.2x ATR trailing stop
                look = max(self.ofi_z_window + 80, 200)
                bars_4h = snap.bars("4h", limit=look) or []
                if len(bars_4h) >= 15:
                    _o, h4, l4, c4, _v4 = _bars_to_arrays(bars_4h)
                    tr = np.maximum(
                        h4[1:] - l4[1:],
                        np.maximum(np.abs(h4[1:] - c4[:-1]), np.abs(l4[1:] - c4[:-1])),
                    )
                    atr4 = float(np.mean(tr[-14:])) if len(tr) >= 14 else float(np.mean(tr))
                    cur_close = float(c4[-1])
                    trail_act = self._evaluate_ohlcv_trailing(
                        bars_4h=bars_4h,
                        pos=pos,
                        side=side,
                        cur_close=cur_close,
                        atr4=atr4,
                        since_ts=since_ts,
                        data_degraded=True,
                    )
                    if trail_act is not None:
                        return trail_act
                return PositionAction(
                    action="HOLD",
                    reason="data_degraded_hold_hard_sl",
                    meta={"data_degraded": True},
                )
            return PositionAction(action="HOLD", reason="insufficient_data")

        score = st["score"]
        fr_z = st["fr_z"]
        cur_close = st["cur_close"]
        atr4 = st["atr4"]
        bars_held_4h = max(0, (int(bar.ts) - since_ts) // TF_MS["4h"]) if since_ts > 0 else self.min_hold_4h

        if bars_held_4h >= self.min_hold_4h:
            if side == "long":
                if score <= -self.entry_th and ((not self.use_funding) or (fr_z > self.fr_crowd_short_cap_z)):
                    rev_plan = self._build_plan(ctx, Side.SELL, st, "SHORT_SIG")
                    if rev_plan is not None:
                        return PositionAction(action="REVERSE", reverse_plan=rev_plan, reason="SHORT_SIG")
                    return PositionAction(action="EXIT", reason="SIGNAL_EXIT")
                if score <= -self.exit_th or (self.use_funding and fr_z >= self.fr_crowd_long_cap_z + 0.6):
                    return PositionAction(action="EXIT", reason="SIGNAL_EXIT")
            else:
                if score >= self.entry_th and ((not self.use_funding) or (fr_z < self.fr_crowd_long_cap_z)):
                    rev_plan = self._build_plan(ctx, Side.BUY, st, "LONG_SIG")
                    if rev_plan is not None:
                        return PositionAction(action="REVERSE", reverse_plan=rev_plan, reason="LONG_SIG")
                    return PositionAction(action="EXIT", reason="SIGNAL_EXIT")
                if score >= self.exit_th or (self.use_funding and fr_z <= self.fr_crowd_short_cap_z - 0.6):
                    return PositionAction(action="EXIT", reason="SIGNAL_EXIT")

        trail_act = self._evaluate_ohlcv_trailing(
            bars_4h=st["bars_4h"],
            pos=pos,
            side=side,
            cur_close=cur_close,
            atr4=atr4,
            since_ts=since_ts,
            data_degraded=False,
        )
        if trail_act is not None:
            return trail_act

        return PositionAction(action="HOLD", reason="HOLD_LONG" if side == "long" else "HOLD_SHORT")


# ---------------------------------------------------------------------------
# Production Strategy Registry Export
# ---------------------------------------------------------------------------

ETH_STRATEGY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "ETH_4h_Asym_Keltner_EthBtcTilt_TailCap": {
        "factory": ETHA1KeltAsymStrategy,
        "exec_timeframe": "4h",
        "timeframes": ("4h",),
        "slug": "etha1",
        "canonical_id": "ETH_A1_KELT_ASYM",
        "kline_limit": 400,
        "trailing_atr_mult": None,
        "trailing_activation_atr_mult": None,
        "requires_taker_buy_volume": False,
        "fail_closed_without_taker_buy_volume": False,
        "requires_funding_rate": False,
        "fail_closed_without_funding_rate": False,
        "reference_symbols": ("BTC/USDT:USDT",),
        "requires_reference_symbols": ("BTC/USDT:USDT",),
        "reference_timeframes": ("4h",),
        "fail_closed_without_reference_bars": False,
        "description": "ETH 4h Asymmetric Keltner Breakout + Causal ETH/BTC Tilt + Tail Vol Cap",
    },
    "ETH_Crash_Cascade_Short": {
        "factory": ETHTrackCCrashShortStrategy,
        "exec_timeframe": "4h",
        "timeframes": ("4h", "1d"),
        "slug": "ethc",
        "canonical_id": "ETH_TRACK_C_CRASH_SHORT",
        "kline_limit": 200,
        "trailing_atr_mult": None,
        "trailing_activation_atr_mult": None,
        "requires_taker_buy_volume": True,
        "fail_closed_without_taker_buy_volume": True,
        "requires_funding_rate": False,
        "fail_closed_without_funding_rate": False,
        "reference_symbols": ("BTC/USDT:USDT",),
        "requires_reference_symbols": ("BTC/USDT:USDT",),
        "reference_timeframes": ("1d",),
        "fail_closed_without_reference_bars": False,
        "description": "ETH 4h Crash Cascade Short with Taker Sell & ETH/BTC Weakness Confirmation",
    },
    "ETH_Orderflow_Funding_Crowding": {
        "factory": TrackDEthOfiFundStrategy,
        "exec_timeframe": "4h",
        "timeframes": ("4h",),
        "slug": "ethd",
        "canonical_id": "TRACK_D_ETH_OFI_FUND",
        "kline_limit": 250,
        "trailing_atr_mult": Decimal("4.2"),
        "trailing_activation_atr_mult": None,
        "requires_taker_buy_volume": True,
        "fail_closed_without_taker_buy_volume": True,
        "requires_funding_rate": True,
        "fail_closed_without_funding_rate": True,
        "min_funding_history": 45,
        "funding_stale_max_hours": 16,
        "reference_symbols": (),
        "requires_reference_symbols": (),
        "reference_timeframes": (),
        "fail_closed_without_reference_bars": False,
        "description": "ETH 4h Quote-Volume Normalized Orderflow Imbalance + 8h Funding Crowding",
    },
}

__all__ = [
    "PositionAction",
    "ETHA1KeltAsymStrategy",
    "ETHTrackCCrashShortStrategy",
    "TrackDEthOfiFundStrategy",
    "ETH_STRATEGY_REGISTRY",
]
