# -*- coding: utf-8 -*-
"""回测绩效与风险统计模块。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence

from exexec.models import ZERO, Fill

from .models import EquityPoint, LiquidationEvent, RoundTrip, StrategyAttribution

__all__ = [
    "BacktestMetrics",
    "BacktestResult",
    "compute_metrics",
    "infer_periods_per_year",
]

MS_PER_DAY = 24 * 3600 * 1000
MS_PER_YEAR = 365 * MS_PER_DAY

_TF_BARS_PER_DAY: Dict[str, float] = {
    "1m": 1440.0,
    "3m": 480.0,
    "5m": 288.0,
    "15m": 96.0,
    "30m": 48.0,
    "1h": 24.0,
    "2h": 12.0,
    "4h": 6.0,
    "6h": 4.0,
    "12h": 2.0,
    "1d": 1.0,
}

_TF_PERIODS: Dict[str, int] = {
    "1m": 525_600,
    "3m": 175_200,
    "5m": 105_120,
    "15m": 35_040,
    "30m": 17_520,
    "1h": 8_760,
    "2h": 4_380,
    "4h": 2_190,
    "6h": 1_460,
    "12h": 730,
    "1d": 365,
    "1w": 52,
}


def infer_periods_per_year(
    equity_curve: Sequence[EquityPoint],
    timeframe: str = "",
    *,
    trading_days_per_year: int = 365,
) -> int:
    """按时间周期或净值曲线中位间隔推算每年 bar 数。

    默认按加密 7x24（365 天/年）；传入 ``trading_days_per_year=252`` 时按美股等
    交易日历口径换算（例如 ``1d`` 返回 252）。
    """
    days = max(1, int(trading_days_per_year))
    tf = (timeframe or "").strip().lower()
    if tf == "1w":
        return 52
    if tf in _TF_BARS_PER_DAY:
        if days == 365 and tf in _TF_PERIODS:
            return _TF_PERIODS[tf]
        return max(1, int(round(_TF_BARS_PER_DAY[tf] * days)))
    if len(equity_curve) >= 2:
        diffs = sorted(
            equity_curve[i].ts - equity_curve[i - 1].ts
            for i in range(1, len(equity_curve))
            if equity_curve[i].ts > equity_curve[i - 1].ts
        )
        if diffs:
            median_ms = diffs[len(diffs) // 2]
            if median_ms > 0:
                ms_year = days * MS_PER_DAY
                return max(1, int(round(ms_year / median_ms)))
    return days


@dataclass(frozen=True)
class BacktestMetrics:
    """核心绩效与风险指标。"""

    initial_equity: Decimal
    final_equity: Decimal
    total_return: Decimal
    total_return_pct: Decimal
    annualized_return_pct: Optional[Decimal]
    max_drawdown: Decimal
    max_drawdown_pct: Decimal
    max_drawdown_duration_bars: int
    max_drawdown_duration_ms: int
    sharpe_ratio: Optional[float]
    sortino_ratio: Optional[float]
    calmar_ratio: Optional[float]
    total_fills: int
    total_round_trips: int
    win_rate: Optional[Decimal]
    profit_factor: Optional[Decimal]
    avg_win: Optional[Decimal]
    avg_loss: Optional[Decimal]
    expectancy: Optional[Decimal]
    max_consecutive_wins: int
    max_consecutive_losses: int
    total_fees_quote: Decimal
    total_funding_quote: Decimal
    total_slippage_quote: Decimal
    turnover_quote: Decimal
    liquidation_count: int
    bars_processed: int
    periods_per_year: int
    bankruptcy_deficit: Decimal = ZERO
    total_fees_base: Decimal = ZERO
    total_funding_base: Decimal = ZERO

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_equity": str(self.initial_equity),
            "final_equity": str(self.final_equity),
            "total_return": str(self.total_return),
            "total_return_pct": str(self.total_return_pct),
            "annualized_return_pct": (
                str(self.annualized_return_pct) if self.annualized_return_pct is not None else None
            ),
            "max_drawdown": str(self.max_drawdown),
            "max_drawdown_pct": str(self.max_drawdown_pct),
            "max_drawdown_duration_bars": self.max_drawdown_duration_bars,
            "max_drawdown_duration_ms": self.max_drawdown_duration_ms,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "total_fills": self.total_fills,
            "total_round_trips": self.total_round_trips,
            "win_rate": str(self.win_rate) if self.win_rate is not None else None,
            "profit_factor": str(self.profit_factor) if self.profit_factor is not None else None,
            "avg_win": str(self.avg_win) if self.avg_win is not None else None,
            "avg_loss": str(self.avg_loss) if self.avg_loss is not None else None,
            "expectancy": str(self.expectancy) if self.expectancy is not None else None,
            "max_consecutive_wins": self.max_consecutive_wins,
            "max_consecutive_losses": self.max_consecutive_losses,
            "total_fees_quote": str(self.total_fees_quote),
            "total_funding_quote": str(self.total_funding_quote),
            "total_fees_base": str(self.total_fees_base),
            "total_funding_base": str(self.total_funding_base),
            "total_slippage_quote": str(self.total_slippage_quote),
            "turnover_quote": str(self.turnover_quote),
            "liquidation_count": self.liquidation_count,
            "bankruptcy_deficit": str(self.bankruptcy_deficit),
            "bars_processed": self.bars_processed,
            "periods_per_year": self.periods_per_year,
        }


@dataclass
class BacktestResult:
    """完整回测结果包。"""

    metrics: BacktestMetrics
    equity_curve: List[EquityPoint] = field(default_factory=list)
    fills: List[Fill] = field(default_factory=list)
    round_trips: List[RoundTrip] = field(default_factory=list)
    liquidations: List[LiquidationEvent] = field(default_factory=list)
    strategy_attributions: Dict[str, StrategyAttribution] = field(default_factory=dict)
    total_fees_by_currency: Dict[str, Decimal] = field(default_factory=dict)
    total_funding_by_currency: Dict[str, Decimal] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return self.metrics.to_dict()


def compute_metrics(
    *,
    initial_equity: Decimal,
    final_equity: Decimal,
    equity_curve: Sequence[EquityPoint],
    fills: Sequence[Fill],
    round_trips: Sequence[RoundTrip],
    liquidations: Sequence[LiquidationEvent],
    total_fees_quote: Decimal,
    total_funding_quote: Decimal,
    total_slippage_quote: Decimal,
    turnover_quote: Decimal,
    timeframe: str = "",
    periods_per_year: Optional[int] = None,
    trading_days_per_year: Optional[int] = None,
    bars_processed: Optional[int] = None,
    max_drawdown: Optional[Decimal] = None,
    max_drawdown_pct: Optional[Decimal] = None,
    max_drawdown_duration_bars: Optional[int] = None,
    max_drawdown_duration_ms: Optional[int] = None,
    bankruptcy_deficit: Decimal = ZERO,
    total_fees_base: Decimal = ZERO,
    total_funding_base: Decimal = ZERO,
) -> BacktestMetrics:
    total_return = final_equity - initial_equity
    total_return_pct = (
        (total_return / initial_equity * Decimal("100"))
        if initial_equity > ZERO
        else ZERO
    )

    tdpy = trading_days_per_year if trading_days_per_year is not None else 365
    ppy = periods_per_year or infer_periods_per_year(
        equity_curve,
        timeframe=timeframe,
        trading_days_per_year=tdpy,
    )

    # 回撤统计（record_equity_curve=False 时复用引擎增量维护的回撤统计）
    if equity_curve:
        peak = initial_equity
        peak_idx = -1
        peak_ts = equity_curve[0].ts
        max_dd = ZERO
        max_dd_pct = ZERO
        max_dd_bars = 0
        max_dd_ms = 0
        cur_dd_bars = 0

        for idx, pt in enumerate(equity_curve):
            if pt.equity >= peak:
                peak = pt.equity
                peak_idx = idx
                peak_ts = pt.ts
                cur_dd_bars = 0
            else:
                dd = peak - pt.equity
                dd_pct = (dd / peak * Decimal("100")) if peak > ZERO else ZERO
                cur_dd_bars = idx - peak_idx if peak_idx >= 0 else idx + 1
                cur_dd_ms = max(0, pt.ts - peak_ts)
                if dd > max_dd:
                    max_dd = dd
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct
                if cur_dd_bars > max_dd_bars:
                    max_dd_bars = cur_dd_bars
                if cur_dd_ms > max_dd_ms:
                    max_dd_ms = cur_dd_ms
        eff_bars_processed = bars_processed if bars_processed is not None else len(equity_curve)
    else:
        max_dd = max_drawdown if max_drawdown is not None else ZERO
        max_dd_pct = max_drawdown_pct if max_drawdown_pct is not None else ZERO
        max_dd_bars = max_drawdown_duration_bars if max_drawdown_duration_bars is not None else 0
        max_dd_ms = max_drawdown_duration_ms if max_drawdown_duration_ms is not None else 0
        eff_bars_processed = bars_processed if bars_processed is not None else 0

    # 年化收益
    ann_ret_pct: Optional[Decimal] = None
    if len(equity_curve) >= 2 and initial_equity > ZERO and final_equity > ZERO:
        elapsed_ms = equity_curve[-1].ts - equity_curve[0].ts
        if elapsed_ms > 0:
            years = elapsed_ms / MS_PER_YEAR
            ratio = float(final_equity / initial_equity)
            if ratio > 0 and years > 0:
                try:
                    ann = (ratio ** (1.0 / years) - 1.0) * 100.0
                    if math.isfinite(ann):
                        ann_ret_pct = Decimal(f"{ann:.6f}")
                except OverflowError:
                    ann_ret_pct = None

    # Sharpe & Sortino
    sharpe: Optional[float] = None
    sortino: Optional[float] = None
    if len(equity_curve) >= 2:
        rets: List[float] = []
        prev = float(initial_equity)
        for pt in equity_curve:
            cur = float(pt.equity)
            if prev > 0:
                rets.append((cur - prev) / prev)
            prev = cur
        if len(rets) >= 2:
            mean_r = sum(rets) / len(rets)
            var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
            std_r = math.sqrt(var_r)
            if std_r > 0:
                sharpe = round((mean_r / std_r) * math.sqrt(ppy), 4)
            downside = [min(0.0, r) ** 2 for r in rets]
            down_dev = math.sqrt(sum(downside) / len(rets))
            if down_dev > 0:
                sortino = round((mean_r / down_dev) * math.sqrt(ppy), 4)

    calmar: Optional[float] = None
    if ann_ret_pct is not None and max_dd_pct > ZERO:
        calmar = round(float(ann_ret_pct / max_dd_pct), 4)

    # Round-trip 交易统计
    wins: List[Decimal] = []
    losses: List[Decimal] = []
    consec_w = 0
    consec_l = 0
    max_consec_w = 0
    max_consec_l = 0

    for rt in round_trips:
        if rt.net_pnl > ZERO:
            wins.append(rt.net_pnl)
            consec_w += 1
            consec_l = 0
            if consec_w > max_consec_w:
                max_consec_w = consec_w
        elif rt.net_pnl < ZERO:
            losses.append(rt.net_pnl)
            consec_l += 1
            consec_w = 0
            if consec_l > max_consec_l:
                max_consec_l = consec_l
        else:
            consec_w = 0
            consec_l = 0

    n_rt = len(round_trips)
    win_rate: Optional[Decimal] = None
    profit_factor: Optional[Decimal] = None
    avg_win: Optional[Decimal] = None
    avg_loss: Optional[Decimal] = None
    expectancy: Optional[Decimal] = None

    if n_rt > 0:
        win_rate = Decimal(len(wins)) / Decimal(n_rt)
        total_win = sum(wins, ZERO)
        total_loss_abs = abs(sum(losses, ZERO))
        if wins:
            avg_win = total_win / Decimal(len(wins))
        if losses:
            avg_loss = sum(losses, ZERO) / Decimal(len(losses))
        if total_loss_abs > ZERO:
            profit_factor = total_win / total_loss_abs
        expectancy = sum((rt.net_pnl for rt in round_trips), ZERO) / Decimal(n_rt)

    return BacktestMetrics(
        initial_equity=initial_equity,
        final_equity=final_equity,
        total_return=total_return,
        total_return_pct=total_return_pct,
        annualized_return_pct=ann_ret_pct,
        max_drawdown=max_dd,
        max_drawdown_pct=max_dd_pct,
        max_drawdown_duration_bars=max_dd_bars,
        max_drawdown_duration_ms=max_dd_ms,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        total_fills=len(fills),
        total_round_trips=n_rt,
        win_rate=win_rate,
        profit_factor=profit_factor,
        avg_win=avg_win,
        avg_loss=avg_loss,
        expectancy=expectancy,
        max_consecutive_wins=max_consec_w,
        max_consecutive_losses=max_consec_l,
        total_fees_quote=total_fees_quote,
        total_funding_quote=total_funding_quote,
        total_slippage_quote=total_slippage_quote,
        turnover_quote=turnover_quote,
        liquidation_count=len(liquidations),
        bars_processed=eff_bars_processed,
        periods_per_year=ppy,
        bankruptcy_deficit=bankruptcy_deficit,
        total_fees_base=total_fees_base,
        total_funding_base=total_funding_base,
    )
