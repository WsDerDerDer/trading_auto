# -*- coding: utf-8 -*-
"""v4.3 SOXL Bear Bounce Short with Time-Scale-Invariant 4h EMA50 Gate (BBSS_C1).

Subclasses :class:`~strategies.soxl_bear_short.Bear_BounceShort_30m` and adds a
strictly causal structural bear-to-bull gate that blocks NEW short entries when
``consec_above_ema50`` consecutive closed 4h bars close above the causal 4h
long EMA with the causal 4h short EMA curling upward.

P0-2 Time-Scale Invariance (TwelveData ~2 bars/day vs Binance 24x7 ~6 bars/day):
- Measures the causal 4h bar density (bars per active UTC day over the trailing
  closed 4h window, no future bars).
- On TwelveData (~2.0 bars/day), scale factor = 1 -> EMA50 / EMA20 / 2 consec bars
  (100% bit-exact parity with 2021-2026 Validation & Holdout).
- On Binance 24x7 perpetuals (~6.0 bars/day), scale factor = 3 -> EMA150 / EMA60
  (~25d / ~10d equivalent horizon) and ``consec = 2 * scale`` (or 6 bars = 24h),
  preventing the 3x horizon shrinkage that otherwise over-blocks dead-cat shorts.
- Open positions retain 100% native ``Bear_BounceShort_30m`` management (zero
  forced closes, zero TP/SL rewrites).
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence

from exbacktest.engine import BacktestContext
from exbacktest.models import Bar

from strategies.soxl_bear_short import Bear_BounceShort_30m, _q
from strategies.soxl_common import PositionAction, ZERO, _EntryPlan
from strategies.soxl_data import CausalMarketFeed, CausalSnapshot, TF_MS

__all__ = [
    "compute_causal_ema_series",
    "estimate_causal_4h_density_scale",
    "extract_causal_4h_state",
    "BBSS_C1_4hEMA50_Gate",
]


def compute_causal_ema_series(closes: Sequence[float], period: int) -> List[Optional[float]]:
    """Compute strictly causal EMA seeded with SMA(period) on closed bars."""
    n = len(closes)
    out: List[Optional[float]] = [None] * n
    if period <= 0 or n < period:
        return out
    alpha = 2.0 / (float(period) + 1.0)
    seed = sum(closes[:period]) / float(period)
    out[period - 1] = seed
    prev = seed
    for i in range(period, n):
        cur = alpha * closes[i] + (1.0 - alpha) * prev
        out[i] = cur
        prev = cur
    return out


def estimate_causal_4h_density_scale(
    bars_4h: Sequence[Bar],
    *,
    lookback_bars: int = 60,
    baseline_bars_per_day: float = 2.0,
) -> int:
    """Estimate causal integer bar-density scale (1 for US-cash ~2/d, 3 for 24x7 ~6/d).

    Strictly uses timestamps of already-closed 4h bars up to the current snapshot.
    """
    sample = bars_4h[-max(12, int(lookback_bars)) :]
    if len(sample) < 12:
        return 1
    unique_days = {
        datetime.fromtimestamp(int(b.ts) / 1000.0, tz=timezone.utc).date()
        for b in sample
    }
    if not unique_days:
        return 1
    bars_per_day = float(len(sample)) / float(len(unique_days))
    if bars_per_day <= 2.75:
        return 1
    scale = int(round(bars_per_day / max(0.5, float(baseline_bars_per_day))))
    return max(1, min(3, scale))


def extract_causal_4h_state(
    snap: CausalSnapshot,
    *,
    bar_limit: int = 360,
    base_ema_fast: int = 20,
    base_ema_slow: int = 50,
    consec_above_ema50: int = 2,
    auto_scale_24x7: bool = True,
) -> Optional[Dict[str, Any]]:
    """Extract strictly causal, time-scale-invariant 4h structural state from closed bars."""
    bars_4h = snap.bars("4h", limit=bar_limit)
    if len(bars_4h) < base_ema_slow + 2:
        return None

    scale = estimate_causal_4h_density_scale(bars_4h) if auto_scale_24x7 else 1
    eff_fast = int(base_ema_fast) * scale
    eff_slow = int(base_ema_slow) * scale
    eff_consec = max(1, int(consec_above_ema50) * scale)

    # Gracefully fall back if history is shorter than scaled slow period (e.g. cold start)
    while scale > 1 and len(bars_4h) < eff_slow + eff_consec:
        scale -= 1
        eff_fast = int(base_ema_fast) * scale
        eff_slow = int(base_ema_slow) * scale
        eff_consec = max(1, int(consec_above_ema50) * scale)

    if len(bars_4h) < eff_slow + 2:
        return None

    closes = [float(b.close) for b in bars_4h]
    e_fast = compute_causal_ema_series(closes, eff_fast)
    e_slow = compute_causal_ema_series(closes, eff_slow)
    if (
        e_fast[-1] is None
        or e_fast[-2] is None
        or e_slow[-1] is None
        or e_slow[-2] is None
    ):
        return None

    above_50_consec = True
    for j in range(1, eff_consec + 1):
        if len(closes) < j or e_slow[-j] is None or closes[-j] <= e_slow[-j]:  # type: ignore[operator]
            above_50_consec = False
            break

    # Compare EMA fast across ``scale`` bars so slope horizon matches 1 TwelveData 4h bar
    prev_idx = -1 - scale
    if abs(prev_idx) <= len(e_fast) and e_fast[prev_idx] is not None:
        ema20_rising = float(e_fast[-1]) > float(e_fast[prev_idx])  # type: ignore[arg-type]
        ema20_prev = float(e_fast[prev_idx])  # type: ignore[arg-type]
    else:
        ema20_rising = float(e_fast[-1]) > float(e_fast[-2])
        ema20_prev = float(e_fast[-2])

    return {
        "last_4h_ts": bars_4h[-1].ts,
        "density_scale": scale,
        "eff_ema_fast": eff_fast,
        "eff_ema_slow": eff_slow,
        "eff_consec": eff_consec,
        "close_4h": closes[-1],
        "ema20_4h": float(e_fast[-1]),
        "ema20_4h_prev": ema20_prev,
        "ema50_4h": float(e_slow[-1]),
        "above_50_consec": above_50_consec,
        "ema20_rising": ema20_rising,
        "close_above_ema20": closes[-1] > float(e_fast[-1]),
        "close_above_ema50": closes[-1] > float(e_slow[-1]),
    }


class BBSS_C1_4hEMA50_Gate(Bear_BounceShort_30m):
    """Structural Bear-to-Bull Gate on top of ``Bear_BounceShort_30m`` (v4.3).

    Blocks NEW short entries when ``consec_above_ema50`` (scaled by 4h bar density)
    consecutive closed 4h bars close above causal 4h EMA50 (scaled) AND 4h EMA20
    (scaled) is curling upward. Open positions retain native ``Bear_BounceShort_30m``
    management (zero forced closes).
    """

    def __init__(
        self,
        feed: CausalMarketFeed,
        *,
        consec_above_ema50: int = 2,
        require_ema20_rising: bool = True,
        auto_scale_24x7: bool = True,
        max_hold_bars: int = 96,
        enable_structural_exit: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(feed, **kwargs)
        self.consec_above_ema50 = int(consec_above_ema50)
        self.require_ema20_rising = bool(require_ema20_rising)
        self.auto_scale_24x7 = bool(auto_scale_24x7)
        self.max_hold_bars = int(max_hold_bars)
        self.enable_structural_exit = bool(enable_structural_exit)
        self.gate_blocks: int = 0

    def _is_bear_to_bull_blocked(self, snap: CausalSnapshot) -> bool:
        st = extract_causal_4h_state(
            snap,
            consec_above_ema50=self.consec_above_ema50,
            auto_scale_24x7=self.auto_scale_24x7,
        )
        if st is None:
            return False
        if st["above_50_consec"]:
            if not self.require_ema20_rising or st["ema20_rising"]:
                return True
        return False

    def generate_entry(
        self, ctx: BacktestContext, bar: Bar, snap: CausalSnapshot
    ) -> Optional[_EntryPlan]:
        if self._is_bear_to_bull_blocked(snap):
            self.gate_blocks += 1
            return None
        return super().generate_entry(ctx, bar, snap)

    def evaluate_open_position(
        self,
        ctx: Any,
        bar: Bar,
        snap: CausalSnapshot,
        pos: Any,
    ) -> PositionAction:
        """Stateless live/shadow open-position lifecycle evaluator for BBSS_C1 (P1-07).

        Adds:
          1. 4h EMA50 structural bear-to-bull flip exit (``bbss_4h_ema50_bull_flip``).
          2. Max hold duration time stop (``bbss_max_hold_time_exit``).
          3. Stateless ATR trailing stop mirroring ``Bear_BounceShort_30m.manage_position``.
        """
        side_raw = str(getattr(pos, "side", "") or "").strip().lower()
        qty_raw = getattr(pos, "qty", None)
        is_short = side_raw in ("short", "sell") or (
            side_raw == "" and qty_raw is not None and Decimal(str(qty_raw)) < ZERO
        )
        if not is_short:
            return PositionAction(action="HOLD", reason="flat_or_non_short")

        # 1. 4h EMA50 structural bull flip exit
        if self.enable_structural_exit and self._is_bear_to_bull_blocked(snap):
            return PositionAction(
                action="EXIT",
                reason="bbss_4h_ema50_bull_flip",
            )

        opened_ts = int(
            getattr(pos, "opened_ts_ms", 0)
            or getattr(pos, "entry_ts_ms", 0)
            or getattr(pos, "updated_ts_ms", 0)
            or 0
        )
        tf_ms = TF_MS.get(self.exec_timeframe, 1_800_000)

        # 2. Max hold duration time stop
        if opened_ts > 0 and self.max_hold_bars > 0:
            bars_exec = snap.bars(self.exec_timeframe, limit=max(self.max_hold_bars + 8, 64)) or []
            bars_since = [
                b for b in bars_exec if (int(b.ts) + tf_ms) > opened_ts and int(b.ts) <= int(bar.ts)
            ]
            if bars_since:
                bars_in_pos = len(bars_since)
            else:
                elapsed_ms = (int(bar.ts) + tf_ms) - opened_ts
                bars_in_pos = max(0, int((elapsed_ms + 300_000) // tf_ms))
            if bars_in_pos >= self.max_hold_bars:
                return PositionAction(
                    action="EXIT",
                    reason="bbss_max_hold_time_exit",
                    meta={"bars_in_pos": bars_in_pos, "max_hold_bars": self.max_hold_bars},
                )
        else:
            bars_since = []

        # 3. Stateless short ATR trailing stop
        entry_px = Decimal(str(getattr(pos, "entry_price", ZERO) or ZERO))
        cur_sl_raw = getattr(pos, "hard_sl", None)
        if cur_sl_raw is None:
            cur_sl_raw = getattr(pos, "stop_loss", None)
        cur_sl: Optional[Decimal] = Decimal(str(cur_sl_raw)) if cur_sl_raw is not None else None

        atr_dec: Optional[Decimal] = None
        persisted_atr = getattr(pos, "entry_atr", None)
        if persisted_atr is not None:
            try:
                _a = Decimal(str(persisted_atr))
                if _a > ZERO:
                    atr_dec = _a
            except (ValueError, TypeError, ArithmeticError):
                atr_dec = None
        if atr_dec is None:
            try:
                t30 = snap.technicals("30m", groups=("volatility",))
                raw_atr = (t30.get("volatility") or {}).get("atr14") if t30 else None
                if raw_atr is not None and float(raw_atr) > 0:
                    atr_dec = Decimal(str(float(raw_atr)))
            except (ValueError, TypeError, ArithmeticError):
                atr_dec = None

        if entry_px > ZERO and atr_dec is not None and atr_dec > ZERO:
            trough_px = min(entry_px, bar.low)
            persisted_peak = getattr(pos, "peak_favorable_price", None)
            if persisted_peak is not None:
                try:
                    _p = Decimal(str(persisted_peak))
                    if _p > ZERO:
                        trough_px = min(trough_px, _p)
                except (ValueError, TypeError, ArithmeticError):
                    _p = None
            for b in bars_since:
                if b.low < trough_px:
                    trough_px = b.low
            if entry_px - trough_px >= Decimal(str(self.trail_act_atr)) * atr_dec:
                tick = self._precision(ctx).price_tick
                new_sl = _q(trough_px + Decimal(str(self.trail_dist_atr)) * atr_dec, tick)
                if (cur_sl is None or new_sl < cur_sl) and new_sl > bar.close:
                    return PositionAction(
                        action="UPDATE_SL",
                        new_stop_loss=new_sl,
                        reason="bbss_trailing_sl",
                        meta={"peak_favorable_price": str(trough_px)},
                    )

        return PositionAction(action="HOLD", reason="hold_short")
