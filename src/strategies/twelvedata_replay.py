# -*- coding: utf-8 -*-
"""TwelveData Multi-Year Loader & Dual-Mode (Continuous-Perp vs Equity-Gap) Replay Adapter."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from exbacktest.engine import (
    AccountBacktestSpec,
    BacktestContext,
    BacktestStrategy,
    MultiAccountBacktestEngine,
)
from exbacktest.models import (
    BacktestConfig,
    Bar,
    FeeSchedule,
    FillConfig,
    InstrumentConfig,
    IntraBarPath,
    MarketFillTiming,
)
from exexec.models import ZERO, MarginMode, MarketPrecision, Side

from .macro_regime_gate import DailyBar, MacroGateConfig, MacroRegimeGate
from .portfolio_replay import (
    PortfolioReplaySummary,
    StrategyAllocationSpec,
    _LockedOrderBlockingContext,
    compute_calmar_ratio,
)
from .soxl_data import (
    SYMBOL,
    TF_MS,
    CausalMarketFeed,
    EvalWindow,
    SOXLSnapshot,
)
from .soxl_paradigms import STRATEGY_REGISTRY

ONE = Decimal("1")
_REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLED_TWELVEDATA_JSON = (
    _REPO_ROOT
    / "data"
    / "datasets"
    / "twelvedata_bundle"
    / "soxl_twelvedata_multiyear_snapshot.json"
)


def _default_twelvedata_json() -> Path:
    """解析 TwelveData 多年快照路径。

    优先级：``TWELVEDATA_BUNDLE_JSON`` 环境变量 > 仓库内置 ``data/datasets`` > ``/tmp`` 旧路径。
    """
    override = os.environ.get("TWELVEDATA_BUNDLE_JSON")
    if override:
        return Path(override).expanduser()
    if BUNDLED_TWELVEDATA_JSON.is_file():
        return BUNDLED_TWELVEDATA_JSON
    return Path("/tmp/twelvedata_bundle/soxl_twelvedata_multiyear_snapshot.json")


DEFAULT_TWELVEDATA_JSON = _default_twelvedata_json()


def _to_bars(rows: Sequence[Mapping[str, Any]], timeframe: str) -> List[Bar]:
    out: List[Bar] = []
    for r in rows:
        o = Decimal(str(r["open"]))
        h = Decimal(str(r["high"]))
        l = Decimal(str(r["low"]))
        c = Decimal(str(r["close"]))
        v = Decimal(str(r.get("volume") or 1.0))
        if o <= ZERO or h <= ZERO or l <= ZERO or c <= ZERO:
            continue
        # Ensure strict OHLC consistency
        h = max(h, o, c)
        l = min(l, o, c)
        if v <= ZERO:
            v = Decimal("1")
        out.append(
            Bar(
                ts=int(r["ts"]),
                open=o,
                high=h,
                low=l,
                close=c,
                volume=v,
                symbol=SYMBOL,
                timeframe=timeframe,
                closed=True,
                quote_volume=v * c,
            )
        )
    out.sort(key=lambda b: b.ts)
    return out


def _to_daily_bars(rows: Sequence[Mapping[str, Any]]) -> List[DailyBar]:
    out: List[DailyBar] = []
    for r in rows:
        dt_s = str(r["datetime"])[:10]
        out.append(
            DailyBar(
                bar_date=date.fromisoformat(dt_s),
                open=float(r["open"]),
                high=float(r["high"]),
                low=float(r["low"]),
                close=float(r["close"]),
                volume=float(r.get("volume") or 0.0),
            )
        )
    out.sort(key=lambda b: b.bar_date)
    return out


def load_twelvedata_multiyear(
    json_path: Path = DEFAULT_TWELVEDATA_JSON,
) -> Tuple[SOXLSnapshot, Dict[str, List[DailyBar]]]:
    """Load TwelveData multi-year JSON into a standard ``SOXLSnapshot`` + daily macro bars."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    klines = payload["klines"]
    macro_raw = payload.get("macro_daily") or {}

    bars_by_tf: Dict[str, List[Bar]] = {
        "4h": _to_bars(klines["4h"], "4h"),
        "1h": _to_bars(klines["1h"], "1h"),
        "30m": _to_bars(klines["30m"], "30m"),
    }
    # 15m 为可选序列（2020-02-10 起，44457 根）；旧 bundle 不含时自动跳过，
    # 因此本函数对历史数据包保持向后兼容。
    klines_raw: Dict[str, Any] = {
        "4h": klines["4h"],
        "1h": klines["1h"],
        "30m": klines["30m"],
    }
    if klines.get("15m"):
        bars_by_tf["15m"] = _to_bars(klines["15m"], "15m")
        klines_raw["15m"] = klines["15m"]

    inst_spec = {
        "exchange": "binance",
        "market_type": "futures",
        "symbol": SYMBOL,
        "native_symbol": "SOXLUSDT",
        "base": "SOXL",
        "quote": "USDT",
        "settle": "USDT",
        "is_inverse": False,
        "price_tick": "0.01",
        "amount_step": "0.01",
        "min_notional": "5",
        "min_amount": "0.01",
        "contract_size": "1",
    }
    snap = SOXLSnapshot(
        metadata=payload.get("metadata") or {},
        instrument_spec=inst_spec,
        leverage_tiers={"tiers": [{"max_leverage": 5, "mmr": 0.01}]},
        funding_info={"funding_interval_hours": 8},
        klines_raw=klines_raw,
        bars_by_tf=bars_by_tf,
        funding_raw=[],
        funding_events=[],
        open_interest={},
        long_short={},
    )
    daily_map: Dict[str, List[DailyBar]] = {
        "SOXL": _to_daily_bars(klines["1d"]),
        "SOXX": _to_daily_bars(macro_raw.get("SOXX") or []),
        "QQQ": _to_daily_bars(macro_raw.get("QQQ") or []),
        "SPY": _to_daily_bars(macro_raw.get("SPY") or []),
    }
    return snap, daily_map


def _build_synthetic_inst_and_cfg(
    *,
    initial_cash: Decimal,
    fill_config: Optional[FillConfig],
) -> Tuple[InstrumentConfig, BacktestConfig]:
    inst = InstrumentConfig(
        symbol=SYMBOL,
        exchange="binance",
        market_type="futures",
        precision=MarketPrecision(
            amount_step=Decimal("0.01"),
            price_tick=Decimal("0.01"),
            min_notional=Decimal("5"),
            contract_size=Decimal("1"),
            min_amount=Decimal("0.01"),
        ),
        is_inverse=False,
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
        maintenance_margin_rate=Decimal("0.01"),
        funding_interval_hours=Decimal("8"),
        base_currency="SOXL",
        quote_currency="USDT",
        settle_currency="USDT",
    )
    cfg = BacktestConfig(
        initial_cash=initial_cash,
        quote_currency="USDT",
        fee_schedule=FeeSchedule(maker_rate=Decimal("0.0002"), taker_rate=Decimal("0.0005")),
        fill_config=fill_config or FillConfig(),
    )
    return inst, cfg


class _ContinuousPerpGapProxy(BacktestStrategy):
    """Dual-mode execution wrapper + optional Slow Daily MacroGate injection.

    1. When ``continuous_perp_approx=True``: if an overnight/weekend gap bar opens
       strictly past an active position's ``hard_sl``, simulates continuous 24/7
       perpetual stop execution by clamping the exit execution price to
       ``hard_sl +/- 10bp`` via a temporary broker mark override on close (instead of
       suffering an artificial 15%–45% US-market-closed overnight gap blow-through).
    2. When ``macro_gate`` is provided:
       - Injects ``decision.dmrr_macro_regime`` into ``Dual_Mode_Regime_Router`` without
         disabling its internal 4h ADX/BB filter;
       - Turns ``Bear_BounceShort_30m`` ON/OFF strictly on new entries (weight 1.0 vs 0.0,
         zero double-shrinkage, never force-closing open positions).
    """

    def __init__(
        self,
        inner: BacktestStrategy,
        *,
        strategy_name: str,
        exec_timeframe: str,
        macro_gate: Optional[MacroRegimeGate] = None,
        continuous_perp_approx: bool = True,
        gap_slippage_bp: Decimal = Decimal("10"),
    ) -> None:
        self.inner = inner
        self.strategy_name = strategy_name
        self.exec_timeframe = exec_timeframe
        self.macro_gate = macro_gate
        self.continuous_perp_approx = continuous_perp_approx
        self.gap_slippage_frac = gap_slippage_bp / Decimal("10000")
        self.gap_clamped_exits: int = 0
        self.gate_blocked_entries: int = 0
        self.regime_days: Dict[str, int] = {}

    @property
    def audit_log(self) -> List[Any]:
        return list(getattr(self.inner, "audit_log", []))

    def on_start(self, ctx: BacktestContext) -> None:
        self.inner.on_start(ctx)

    def on_fill(self, ctx: BacktestContext, fill: Any) -> None:
        self.inner.on_fill(ctx, fill)

    def on_stop(self, ctx: BacktestContext) -> None:
        self.inner.on_stop(ctx)

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> None:
        decision_ts = bar.ts + TF_MS[self.exec_timeframe]

        # 1. Apply slow daily MacroRegimeGate if configured
        gate_allow_new_entry = True
        if self.macro_gate is not None:
            dec = self.macro_gate.evaluate(decision_ts)
            self.regime_days[dec.regime.value] = self.regime_days.get(dec.regime.value, 0) + 1
            if self.strategy_name == "Dual_Mode_Regime_Router":
                self.inner.macro_regime = dec.dmrr_macro_regime
            elif self.strategy_name == "Bear_BounceShort_30m":
                gate_allow_new_entry = dec.bbss_weight > 0.0

        # 2. Continuous-Perp Gap-SL Clamping (Mode A) when an open position gaps overnight past hard_sl
        pos = ctx.position(SYMBOL)
        has_pos = pos is not None and abs(pos.contracts) > ZERO
        has_orders = bool(ctx.open_orders(SYMBOL))

        if self.continuous_perp_approx and has_pos and pos is not None:
            hard_sl: Optional[Decimal] = getattr(self.inner, "hard_sl", None)
            if hard_sl is not None and hard_sl > ZERO:
                is_long = (str(pos.side).lower() in ("long", "buy") or pos.side == Side.BUY)
                gapped_sl = (bar.open < hard_sl) if is_long else (bar.open > hard_sl)
                if gapped_sl:
                    # Clamp execution price to trigger_price +/- 10bp (linear 24/7 perp approximation)
                    clamped_px = (
                        hard_sl * (ONE - self.gap_slippage_frac)
                        if is_long
                        else hard_sl * (ONE + self.gap_slippage_frac)
                    ).quantize(Decimal("0.01"))
                    clamped_bar = Bar(
                        ts=bar.ts,
                        open=clamped_px,
                        high=max(clamped_px, bar.high) if not is_long else max(clamped_px, hard_sl),
                        low=min(clamped_px, bar.low) if is_long else min(clamped_px, hard_sl),
                        close=clamped_px,
                        volume=bar.volume,
                        symbol=bar.symbol,
                        timeframe=bar.timeframe,
                        closed=True,
                        quote_volume=bar.quote_volume,
                    )
                    # Temporarily align broker last_prices so CURRENT_CLOSE/market close settles at clamped_px
                    orig_px = ctx.broker.last_prices.get(SYMBOL)
                    ctx.broker.last_prices[SYMBOL] = clamped_px
                    try:
                        self.inner.on_bar(ctx, clamped_bar)
                    finally:
                        if orig_px is not None:
                            ctx.broker.last_prices[SYMBOL] = orig_px
                    self.gap_clamped_exits += 1
                    return

        # 3. Never touch existing open positions or pending orders when gate turns OFF
        if has_pos or has_orders:
            self.inner.on_bar(ctx, bar)
            return

        # 4. Flat: block new entries when MacroRegimeGate disables this strategy leg
        if not gate_allow_new_entry:
            blocking = _LockedOrderBlockingContext(ctx)
            self.inner.on_bar(blocking, bar)
            if blocking.blocked_order_calls > 0:
                self.gate_blocked_entries += 1
                if getattr(self.inner, "_pending_entry_plan", None) is not None:
                    self.inner._pending_entry_plan = None
            return

        self.inner.on_bar(ctx, bar)


def run_multiyear_portfolio(
    *,
    snapshot: SOXLSnapshot,
    feed: CausalMarketFeed,
    window: EvalWindow,
    allocations: Sequence[StrategyAllocationSpec],
    macro_gate: Optional[MacroRegimeGate] = None,
    continuous_perp_approx: bool = True,
    total_capital: Decimal = Decimal("10000"),
    label: str = "multiyear_portfolio",
) -> Tuple[PortfolioReplaySummary, Dict[str, Any]]:
    """Run multi-year portfolio replay under Continuous-Perp Approx or Strict Equity Gap-Open."""
    # For Continuous-Perp Approx, use CURRENT_CLOSE + PESSIMISTIC + 5bp + SL-First with gap clamping
    # so overnight gaps past SL settle at trigger_price +/- 10bp;
    # For Strict Equity Gap-Open, use NEXT_OPEN + PESSIMISTIC + 5bp + SL-First raw bar fills.
    fill_cfg = FillConfig(
        intra_bar_path=IntraBarPath.PESSIMISTIC,
        market_fill_timing=(
            MarketFillTiming.CURRENT_CLOSE
            if continuous_perp_approx
            else MarketFillTiming.NEXT_OPEN
        ),
        spread_bp=Decimal("2"),
        taker_slippage_bp=Decimal("3"),
    )

    active = [a for a in allocations if a.weight > ZERO]
    total_w = sum((a.weight for a in active), ZERO)
    accounts: List[AccountBacktestSpec] = []
    proxies: Dict[str, _ContinuousPerpGapProxy] = {}
    eff_w: Dict[str, float] = {}

    for idx, alloc in enumerate(active):
        norm_w = alloc.weight / total_w
        eff_w[alloc.strategy_id] = float(norm_w)
        if idx == len(active) - 1:
            used = sum((a.config.initial_cash for a in accounts), ZERO)
            sub_cash = max(Decimal("0.01"), total_capital - used)
        else:
            sub_cash = (total_capital * norm_w).quantize(Decimal("0.01"))

        info = STRATEGY_REGISTRY[alloc.strategy_name]
        exec_tf = str(info["exec_timeframe"])
        inner = info["factory"](
            feed,
            symbol=SYMBOL,
            eval_start_ts=window.eval_start_ts,
            eval_end_decision_ts=window.eval_end_decision_ts,
            pessimistic_sl_first=True,
            **dict(alloc.strategy_kwargs),
        )
        proxy = _ContinuousPerpGapProxy(
            inner,
            strategy_name=alloc.strategy_name,
            exec_timeframe=exec_tf,
            macro_gate=macro_gate,
            continuous_perp_approx=continuous_perp_approx,
        )
        proxies[alloc.strategy_id] = proxy
        win_bars, _ = window.filter_bars(snapshot.bars_by_tf[exec_tf], exec_tf)
        inst, cfg = _build_synthetic_inst_and_cfg(initial_cash=sub_cash, fill_config=fill_cfg)
        accounts.append(
            AccountBacktestSpec(
                account_id=f"acc_{alloc.strategy_id}",
                instruments={SYMBOL: inst},
                strategies=[proxy],
                config=cfg,
                funding_events={},
                bars_by_symbol={SYMBOL: win_bars},
            )
        )

    eng = MultiAccountBacktestEngine(
        accounts,
        quote_currency="USDT",
        record_equity_curve=True,
        align_by_close_ts=True,
    )
    res = eng.run({})
    m = res.combined_metrics
    dur_days = max(1.0, (window.eval_end_decision_ts - window.eval_start_ts) / 86_400_000.0)
    ret_pct = float(m.total_return_pct)
    dd_pct = float(m.max_drawdown_pct)
    log_ret_dd = (
        math.log(max(1e-9, 1.0 + ret_pct / 100.0)) / (dd_pct / 100.0)
        if dd_pct > 1e-6
        else 0.0
    )
    cagr_pct = (
        ((max(1e-9, 1.0 + ret_pct / 100.0) ** (365.0 / dur_days)) - 1.0) * 100.0
        if dur_days > 0
        else ret_pct
    )
    cagr_dd = (cagr_pct / dd_pct) if dd_pct > 1e-6 else 0.0

    summ = PortfolioReplaySummary(
        mode="continuous_perp" if continuous_perp_approx else "equity_gap_open",
        label=label,
        initial_equity=m.initial_equity,
        final_equity=m.final_equity,
        total_return_pct=ret_pct,
        max_drawdown_pct=dd_pct,
        calmar_ratio=compute_calmar_ratio(ret_pct, dd_pct, duration_days=dur_days),
        profit_factor=float(m.profit_factor) if m.profit_factor is not None else 0.0,
        total_round_trips=m.total_round_trips,
        liquidation_count=m.liquidation_count,
        total_fees_quote=m.total_fees_quote,
        total_funding_quote=m.total_funding_quote,
        effective_weights=eff_w,
        per_strategy_trades={sid: len(prx.audit_log) for sid, prx in proxies.items()},
    )
    diag = {
        "log_ret_over_dd": round(log_ret_dd, 3),
        "cagr_pct": round(cagr_pct, 2),
        "cagr_over_dd": round(cagr_dd, 2),
        "gap_clamped_exits": {sid: prx.gap_clamped_exits for sid, prx in proxies.items()},
        "gate_blocked_entries": {sid: prx.gate_blocked_entries for sid, prx in proxies.items()},
    }
    return summ, diag


__all__ = [
    "DEFAULT_TWELVEDATA_JSON",
    "load_twelvedata_multiyear",
    "run_multiyear_portfolio",
]
