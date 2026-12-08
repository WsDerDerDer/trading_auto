# -*- coding: utf-8 -*-
"""Phase 0: Lightweight Multi-Strategy Portfolio Replay Adapter.

Supports strictly causal, mixed-timeframe (1h + 30m) portfolio backtesting on
top of ``exbacktest`` with two execution-isolation modes:

1. ``multi_account``: Uses :class:`MultiAccountBacktestEngine` with
   ``align_by_close_ts=True`` so each strategy runs on its native timeframe
   with an independent ``SimulatedBroker`` margin pool (Blueprint P2-03/P2-08).
2. ``single_account_mutex``: Runs multiple mixed-timeframe strategies against a
   single shared ``SimulatedBroker`` in strict ``close_ts`` wall-clock order,
   enforcing an account-level mutual-exclusion position lock (zero cross-strategy
   offsetting, zero naked stop-loss cancellation — Blueprint P0-03 / lessons C3)
   and deterministic tie-break priority on aligned hour closes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from exbacktest.adapter import BacktestExchangeAdapter
from exbacktest.broker import SimulatedBroker
from exbacktest.engine import (
    AccountBacktestSpec,
    BacktestContext,
    BacktestStrategy,
    MultiAccountBacktestEngine,
    MultiAccountBacktestResult,
    _clean_bars_map,
    _timeframe_to_ms,
)
from exbacktest.metrics import BacktestMetrics, BacktestResult, compute_metrics
from exbacktest.models import (
    BacktestConfig,
    Bar,
    EquityPoint,
    FillConfig,
    FundingEvent,
    InstrumentConfig,
)
from exexec.models import ZERO, MarginMode

from .soxl_common import build_soxl_instrument_and_config
from .soxl_data import (
    SYMBOL,
    TF_MS,
    CausalMarketFeed,
    EvalWindow,
    SOXLSnapshot,
)
from .soxl_paradigms import STRATEGY_REGISTRY

ONE = Decimal("1")

# Fixed deterministic tie-break order when weights are equal (v2.1 spec):
# BBSS (0) > RBOT (1) > DMRR (2) > others (99)
DEFAULT_TIEBREAK_PRIORITY: Dict[str, int] = {
    "Bear_BounceShort_30m": 0,
    "Regime_Breakout_OI_Trend": 1,
    "Dual_Mode_Regime_Router": 2,
}


@dataclass(frozen=True)
class StrategyAllocationSpec:
    """One strategy leg inside a multi-strategy portfolio replay."""

    strategy_id: str
    strategy_name: str
    weight: Decimal
    strategy_kwargs: Mapping[str, Any] = field(default_factory=dict)
    min_lock_weight: Decimal = Decimal("0")

    def tiebreak_rank(self) -> int:
        return DEFAULT_TIEBREAK_PRIORITY.get(self.strategy_name, 99)


@dataclass(frozen=True)
class PortfolioReplaySummary:
    """Standardized portfolio backtest metrics for Phase 0/1 comparison."""

    mode: str  # "multi_account" | "single_account_mutex"
    label: str
    initial_equity: Decimal
    final_equity: Decimal
    total_return_pct: float
    max_drawdown_pct: float
    calmar_ratio: float
    profit_factor: float
    total_round_trips: int
    liquidation_count: int
    total_fees_quote: Decimal
    total_funding_quote: Decimal
    effective_weights: Dict[str, float]
    micro_concentrated: bool = False
    mutex_blocked_entries: int = 0
    per_strategy_trades: Dict[str, int] = field(default_factory=dict)


def compute_calmar_ratio(
    total_return_pct: float,
    max_drawdown_pct: float,
    *,
    duration_days: float,
) -> float:
    """Compute annualized Calmar Ratio = Annualized Return (%) / Max DD (%)."""
    if max_drawdown_pct <= 1e-9:
        return 0.0 if total_return_pct <= 0 else 999.0
    if duration_days <= 0:
        return total_return_pct / max_drawdown_pct
    ann_factor = 365.0 / duration_days
    # Linear annualization keeps extreme short-window returns comparable without overflow
    ann_return_pct = total_return_pct * ann_factor
    return ann_return_pct / max_drawdown_pct


def compute_causal_inverse_vol_weights(
    returns_by_strategy: Mapping[str, Sequence[float]],
    *,
    floor_vol: float = 1e-4,
) -> Dict[str, Decimal]:
    """Compute normalized inverse-volatility weights from strictly causal return series."""
    inv_vols: Dict[str, float] = {}
    for sid, rets in returns_by_strategy.items():
        if len(rets) < 2:
            inv_vols[sid] = 1.0
            continue
        mean_r = sum(rets) / len(rets)
        var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
        vol = max(math.sqrt(max(var, 0.0)), floor_vol)
        inv_vols[sid] = 1.0 / vol
    total_inv = sum(inv_vols.values())
    if total_inv <= 0:
        n = max(1, len(returns_by_strategy))
        eq_w = (ONE / Decimal(str(n))).quantize(Decimal("0.0001"))
        return {sid: eq_w for sid in returns_by_strategy}
    out: Dict[str, Decimal] = {}
    for sid, iv in inv_vols.items():
        out[sid] = Decimal(f"{iv / total_inv:.6f}")
    return out


def apply_micro_account_concentration(
    specs: Sequence[StrategyAllocationSpec],
    *,
    total_capital: Decimal,
    min_notional: Decimal,
    min_notional_mult: Decimal = Decimal("2"),
    top_k: int = 1,
) -> Tuple[List[StrategyAllocationSpec], bool]:
    """Concentrate small-capital accounts into Top-K legs when soft weights breach minNotional.

    Per v2.1 spec: when ``total_capital * min_nonzero_weight < 2 * min_notional``,
    concentrate capital into the top ``top_k`` legs by ``(weight desc, tiebreak_rank asc)``
    so micro-accounts (50–100 USDT) do not silently lose all low-weight legs.
    """
    nonzero = [s for s in specs if s.weight > ZERO]
    if not nonzero or total_capital <= ZERO or min_notional <= ZERO:
        return list(specs), False
    min_w = min(s.weight for s in nonzero)
    if total_capital * min_w >= min_notional_mult * min_notional:
        return list(specs), False

    ranked = sorted(nonzero, key=lambda s: (-s.weight, s.tiebreak_rank()))
    chosen = ranked[: max(1, min(top_k, len(ranked)))]
    chosen_ids = {s.strategy_id for s in chosen}
    total_chosen_w = sum((s.weight for s in chosen), ZERO)
    result: List[StrategyAllocationSpec] = []
    for s in specs:
        if s.strategy_id in chosen_ids and total_chosen_w > ZERO:
            new_w = (s.weight / total_chosen_w).quantize(Decimal("0.0001"))
            result.append(
                StrategyAllocationSpec(
                    strategy_id=s.strategy_id,
                    strategy_name=s.strategy_name,
                    weight=new_w,
                    strategy_kwargs=s.strategy_kwargs,
                    min_lock_weight=s.min_lock_weight,
                )
            )
        else:
            result.append(
                StrategyAllocationSpec(
                    strategy_id=s.strategy_id,
                    strategy_name=s.strategy_name,
                    weight=ZERO,
                    strategy_kwargs=s.strategy_kwargs,
                    min_lock_weight=s.min_lock_weight,
                )
            )
    return result, True


def _build_strategy_instance(
    spec: StrategyAllocationSpec,
    feed: CausalMarketFeed,
    window: EvalWindow,
    *,
    symbol: str,
    pessimistic_sl_first: bool,
) -> Tuple[BacktestStrategy, str]:
    info = STRATEGY_REGISTRY[spec.strategy_name]
    factory = info["factory"]
    exec_tf = str(info["exec_timeframe"])
    kwargs = dict(spec.strategy_kwargs)
    strat = factory(
        feed,
        symbol=symbol,
        eval_start_ts=window.eval_start_ts,
        eval_end_decision_ts=window.eval_end_decision_ts,
        pessimistic_sl_first=pessimistic_sl_first,
        **kwargs,
    )
    return strat, exec_tf


def run_multi_account_portfolio_replay(
    *,
    snapshot: SOXLSnapshot,
    feed: CausalMarketFeed,
    window: EvalWindow,
    allocations: Sequence[StrategyAllocationSpec],
    total_capital: Decimal = Decimal("10000"),
    fill_config: Optional[FillConfig] = None,
    include_funding: bool = True,
    pessimistic_sl_first: bool = False,
    label: str = "multi_account_portfolio",
    enable_micro_concentration: bool = True,
    micro_top_k: int = 1,
) -> Tuple[MultiAccountBacktestResult, PortfolioReplaySummary]:
    """Run mixed-timeframe multi-strategy replay with isolated sub-account margin pools."""
    inst_probe, _ = build_soxl_instrument_and_config(
        snapshot,
        fill_config=fill_config,
        initial_cash=total_capital,
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
    )
    min_notional = inst_probe.precision.min_notional or Decimal("5")

    eff_allocs = list(allocations)
    micro_concentrated = False
    if enable_micro_concentration:
        eff_allocs, micro_concentrated = apply_micro_account_concentration(
            eff_allocs,
            total_capital=total_capital,
            min_notional=min_notional,
            top_k=micro_top_k,
        )

    active_allocs = [a for a in eff_allocs if a.weight > ZERO]
    if not active_allocs:
        raise ValueError("至少需要一个 weight > 0 的策略配置")

    total_w = sum((a.weight for a in active_allocs), ZERO)
    accounts: List[AccountBacktestSpec] = []
    strategies_by_id: Dict[str, BacktestStrategy] = {}
    eff_weights: Dict[str, float] = {}

    for idx, alloc in enumerate(active_allocs):
        norm_w = alloc.weight / total_w
        eff_weights[alloc.strategy_id] = float(norm_w)
        # Ensure exact sum of initial cash across sub-accounts
        if idx == len(active_allocs) - 1:
            used = sum((a.config.initial_cash for a in accounts), ZERO)
            sub_cash = max(Decimal("0.01"), total_capital - used)
        else:
            sub_cash = (total_capital * norm_w).quantize(Decimal("0.01"))

        strat, exec_tf = _build_strategy_instance(
            alloc,
            feed,
            window,
            symbol=SYMBOL,
            pessimistic_sl_first=pessimistic_sl_first,
        )
        strategies_by_id[alloc.strategy_id] = strat
        window_bars, _ = window.filter_bars(snapshot.bars_by_tf[exec_tf], exec_tf)
        inst, cfg = build_soxl_instrument_and_config(
            snapshot,
            fill_config=fill_config,
            initial_cash=sub_cash,
            leverage=Decimal("5"),
            margin_mode=MarginMode.CROSS,
        )
        funding_map = {SYMBOL: snapshot.funding_events} if include_funding else {}
        accounts.append(
            AccountBacktestSpec(
                account_id=f"acc_{alloc.strategy_id}",
                instruments={SYMBOL: inst},
                strategies=[strat],
                config=cfg,
                funding_events=funding_map,
                bars_by_symbol={SYMBOL: window_bars},
            )
        )

    engine = MultiAccountBacktestEngine(
        accounts,
        quote_currency="USDT",
        record_equity_curve=True,
        align_by_close_ts=True,
    )
    res = engine.run({})
    m = res.combined_metrics
    dur_days = max(
        1.0,
        (window.eval_end_decision_ts - window.eval_start_ts) / 86_400_000.0,
    )
    per_strat_trades = {
        sid: len(list(getattr(strat, "audit_log", [])))
        for sid, strat in strategies_by_id.items()
    }
    summary = PortfolioReplaySummary(
        mode="multi_account",
        label=label,
        initial_equity=m.initial_equity,
        final_equity=m.final_equity,
        total_return_pct=float(m.total_return_pct),
        max_drawdown_pct=float(m.max_drawdown_pct),
        calmar_ratio=compute_calmar_ratio(
            float(m.total_return_pct),
            float(m.max_drawdown_pct),
            duration_days=dur_days,
        ),
        profit_factor=float(m.profit_factor) if m.profit_factor is not None else 0.0,
        total_round_trips=m.total_round_trips,
        liquidation_count=m.liquidation_count,
        total_fees_quote=m.total_fees_quote,
        total_funding_quote=m.total_funding_quote,
        effective_weights=eff_weights,
        micro_concentrated=micro_concentrated,
        mutex_blocked_entries=0,
        per_strategy_trades=per_strat_trades,
    )
    return res, summary


class _AllocatedEquityContext:
    """Read-only proxy scaling ``ctx.equity()`` by ``equity_scale`` (default 1.0x in mutex mode)."""

    def __init__(self, inner: BacktestContext, equity_scale: Decimal = ONE) -> None:
        if equity_scale <= ZERO:
            raise ValueError(f"equity_scale must be positive, got {equity_scale}")
        self._inner = inner
        self._scale = min(ONE, equity_scale)

    def equity(self, currency: Optional[str] = None) -> Decimal:
        return self._inner.equity(currency) * self._scale

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _LockedOrderBlockingContext:
    """Read-only / order-blocking proxy for non-owner strategies during mutex lock (P0-3).

    Allows ``on_bar`` to keep updating internal indicator/state variables (e.g.
    ``_prev_rsi_30m``), presents a clean flat position/orders view so the locked
    strategy never attempts to close another strategy's position, and silently
    intercepts all order/cancel mutations without touching the real broker.
    """

    def __init__(self, inner: BacktestContext) -> None:
        self._inner = inner
        self.blocked_entry_calls: int = 0
        self.blocked_stop_calls: int = 0
        self.blocked_cancel_calls: int = 0

    @property
    def blocked_order_calls(self) -> int:
        return self.blocked_entry_calls + self.blocked_stop_calls

    def equity(self, currency: Optional[str] = None) -> Decimal:
        return self._inner.equity(currency)

    def balance(self, currency: str) -> Any:
        return self._inner.balance(currency)

    def price(self, symbol: str) -> Optional[Decimal]:
        return self._inner.price(symbol)

    def history(self, symbol: str, limit: Optional[int] = None) -> List[Bar]:
        return self._inner.history(symbol, limit=limit)

    def current_bar(self, symbol: str) -> Optional[Bar]:
        return self._inner.current_bar(symbol)

    # Isolate position & open orders view from the active owner
    def position(self, symbol: str, *, position_side: Optional[str] = None) -> None:
        return None

    def positions(self, symbol: Optional[str] = None, *, include_zero: bool = False) -> List[Any]:
        return []

    def open_orders(self, symbol: Optional[str] = None) -> List[Any]:
        return []

    # Silently intercept all broker write methods
    def buy_limit(self, *args: Any, **kwargs: Any) -> None:
        self.blocked_entry_calls += 1
        return None

    def sell_limit(self, *args: Any, **kwargs: Any) -> None:
        self.blocked_entry_calls += 1
        return None

    def buy_market(self, *args: Any, **kwargs: Any) -> None:
        self.blocked_entry_calls += 1
        return None

    def sell_market(self, *args: Any, **kwargs: Any) -> None:
        self.blocked_entry_calls += 1
        return None

    def submit_stop_market(self, *args: Any, **kwargs: Any) -> None:
        self.blocked_stop_calls += 1
        return None

    def cancel_order(self, *args: Any, **kwargs: Any) -> bool:
        self.blocked_cancel_calls += 1
        return False

    def cancel_all(self, *args: Any, **kwargs: Any) -> int:
        self.blocked_cancel_calls += 1
        return 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def run_single_account_mutex_replay(
    *,
    snapshot: SOXLSnapshot,
    feed: CausalMarketFeed,
    window: EvalWindow,
    allocations: Sequence[StrategyAllocationSpec],
    total_capital: Decimal = Decimal("10000"),
    fill_config: Optional[FillConfig] = None,
    include_funding: bool = True,
    pessimistic_sl_first: bool = False,
    label: str = "single_account_mutex_portfolio",
    enable_micro_concentration: bool = True,
    micro_top_k: int = 1,
    mutex_equity_scale: Optional[Decimal] = None,
) -> Tuple[BacktestResult, PortfolioReplaySummary]:
    """Run mixed-timeframe strategies on ONE shared broker with strict mutual-exclusion lock.

    Invariants enforced:
    1. Causal wall-clock ordering by ``close_ts = bar.ts + TF_MS[tf]``.
    2. Broker bar matching steps on the finest granularity (30m) so SL/TP fills
       are evaluated accurately without duplicate stepping.
    3. Strict position ownership lock: while ``active_owner`` holds an open position
       or open order on ``SYMBOL``, all other strategies are blocked from new entries
       (zero cross-strategy offsetting, zero naked SL cancellation — P0-03).
    4. Deterministic priority order on aligned hour closes (descending ``weight``,
       then fixed ``BBSS > RBOT > DMRR``).
    """
    inst, cfg = build_soxl_instrument_and_config(
        snapshot,
        fill_config=fill_config,
        initial_cash=total_capital,
        leverage=Decimal("5"),
        margin_mode=MarginMode.CROSS,
    )
    min_notional = inst.precision.min_notional or Decimal("5")

    eff_allocs = list(allocations)
    micro_concentrated = False
    if enable_micro_concentration:
        eff_allocs, micro_concentrated = apply_micro_account_concentration(
            eff_allocs,
            total_capital=total_capital,
            min_notional=min_notional,
            top_k=micro_top_k,
        )

    active_allocs = [a for a in eff_allocs if a.weight > ZERO]
    if not active_allocs:
        raise ValueError("至少需要一个 weight > 0 的策略配置")

    # Sort deterministically: highest weight first, then BBSS > RBOT > DMRR
    active_allocs.sort(key=lambda a: (-a.weight, a.tiebreak_rank()))
    total_w = sum((a.weight for a in active_allocs), ZERO)
    eff_weights: Dict[str, float] = {
        a.strategy_id: float(a.weight / total_w) for a in active_allocs
    }

    funding_map = {SYMBOL: list(snapshot.funding_events)} if include_funding else {}
    broker = SimulatedBroker(
        instruments={SYMBOL: inst},
        config=cfg,
        funding_events=funding_map,
        account_id="single_mutex_acc",
    )

    # Drive broker price/fill stepping on the finest bar series (30m)
    bars_30m, _ = window.filter_bars(snapshot.bars_by_tf["30m"], "30m")
    clean_30m = _clean_bars_map({SYMBOL: inst}, {SYMBOL: bars_30m})[SYMBOL]
    broker_bar_by_close: Dict[int, Tuple[int, Bar]] = {
        b.ts + TF_MS["30m"]: (idx, b) for idx, b in enumerate(clean_30m)
    }

    strat_entries: List[Dict[str, Any]] = []
    close_ts_set: set[int] = set(broker_bar_by_close.keys())

    for alloc in active_allocs:
        strat, exec_tf = _build_strategy_instance(
            alloc,
            feed,
            window,
            symbol=SYMBOL,
            pessimistic_sl_first=pessimistic_sl_first,
        )
        w_bars, _ = window.filter_bars(snapshot.bars_by_tf[exec_tf], exec_tf)
        clean_tf = _clean_bars_map({SYMBOL: inst}, {SYMBOL: w_bars})[SYMBOL]
        adapter = BacktestExchangeAdapter(broker, strategy_id=alloc.strategy_id)
        ctx = BacktestContext(
            broker,
            adapter,
            {SYMBOL: clean_tf},
            strategy_id=alloc.strategy_id,
            account_id="single_mutex_acc",
        )
        # P0-2: In single-account mutex mode only one strategy holds a position at a time,
        # so the active owner trades with full account equity (default 1.0x) unless overridden.
        eff_scale = ONE if mutex_equity_scale is None else Decimal(str(mutex_equity_scale))
        alloc_ctx = _AllocatedEquityContext(ctx, eff_scale)
        bar_map = {
            b.ts + TF_MS[exec_tf]: (idx, b) for idx, b in enumerate(clean_tf)
        }
        close_ts_set.update(bar_map.keys())
        strat_entries.append(
            {
                "alloc": alloc,
                "sid": alloc.strategy_id,
                "strat": strat,
                "exec_tf": exec_tf,
                "ctx": ctx,
                "alloc_ctx": alloc_ctx,
                "bar_map": bar_map,
            }
        )

    for entry in strat_entries:
        entry["strat"].on_start(entry["alloc_ctx"])

    initial_eq = broker.total_equity()
    peak_eq = initial_eq
    peak_idx = -1
    sorted_close_ts = sorted(close_ts_set)
    peak_ts = sorted_close_ts[0] if sorted_close_ts else 0
    max_dd = ZERO
    max_dd_pct = ZERO
    max_dd_bars = 0
    max_dd_ms = 0
    bars_processed = 0
    equity_curve: List[EquityPoint] = []

    active_owner: Optional[str] = None
    mutex_blocked_entries = 0

    def _has_open_exposure() -> bool:
        pos = broker.get_position(SYMBOL)
        if pos is not None and abs(pos.contracts) > ZERO:
            return True
        if broker.get_open_orders(SYMBOL):
            return True
        return False

    for close_ts in sorted_close_ts:
        # 1. Step broker on finest 30m bar at this close_ts
        step_item = broker_bar_by_close.get(close_ts)
        batch_fills = []
        if step_item is not None:
            _, b30 = step_item
            batch_fills = broker.step_bars([b30])

        # 2. Advance visible history for strategies closing at this close_ts
        closing_entries: List[Tuple[Dict[str, Any], Bar]] = []
        for entry in strat_entries:
            item = entry["bar_map"].get(close_ts)
            if item is not None:
                idx, bar = item
                entry["ctx"]._advance_visible(SYMBOL, idx + 1, bar.ts)
                closing_entries.append((entry, bar))

        # 3. Route fills strictly to their owning strategy
        for f in batch_fills:
            f_meta = broker.fill_metadata.get(f.trade_id) or {}
            f_sid = f_meta.get("strategy_id")
            for entry in strat_entries:
                if f_sid == entry["sid"] or (f_sid is None and active_owner == entry["sid"]):
                    entry["strat"].on_fill(entry["alloc_ctx"], f)

        # 4. Release mutex lock if previous owner is now completely flat
        if active_owner is not None and not _has_open_exposure():
            active_owner = None

        # 5. Execute on_bar: owner manages position; non-owners run with blocking proxy (P0-3)
        for entry, bar in closing_entries:
            sid = entry["sid"]
            alloc: StrategyAllocationSpec = entry["alloc"]
            if active_owner is not None:
                if sid == active_owner:
                    entry["strat"].on_bar(entry["alloc_ctx"], bar)
                    if not _has_open_exposure():
                        active_owner = None
                else:
                    # P0-3: Keep internal state advancing via read-only/order-blocking proxy
                    blocking_ctx = _LockedOrderBlockingContext(entry["alloc_ctx"])
                    entry["strat"].on_bar(blocking_ctx, bar)
                    if blocking_ctx.blocked_order_calls > 0:
                        mutex_blocked_entries += 1
                        if getattr(entry["strat"], "_pending_entry_plan", None) is not None:
                            entry["strat"]._pending_entry_plan = None
                continue

            # Flat: check min_lock_weight guard (still advance internal state without opening)
            if alloc.weight < alloc.min_lock_weight:
                blocking_ctx = _LockedOrderBlockingContext(entry["alloc_ctx"])
                entry["strat"].on_bar(blocking_ctx, bar)
                if blocking_ctx.blocked_order_calls > 0:
                    mutex_blocked_entries += 1
                    if getattr(entry["strat"], "_pending_entry_plan", None) is not None:
                        entry["strat"]._pending_entry_plan = None
                continue

            entry["strat"].on_bar(entry["alloc_ctx"], bar)
            if _has_open_exposure():
                active_owner = sid

        # 6. Record portfolio equity curve on 30m heartbeat
        if step_item is not None:
            eq = broker.total_equity()
            if eq >= peak_eq:
                peak_eq = eq
                peak_idx = bars_processed
                peak_ts = close_ts
                dd_pct = ZERO
            else:
                dd = peak_eq - eq
                dd_pct = (dd / peak_eq * Decimal("100")) if peak_eq > ZERO else ZERO
                cur_dd_bars = bars_processed - peak_idx if peak_idx >= 0 else bars_processed + 1
                cur_dd_ms = max(0, close_ts - peak_ts)
                if dd > max_dd:
                    max_dd = dd
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct
                if cur_dd_bars > max_dd_bars:
                    max_dd_bars = cur_dd_bars
                if cur_dd_ms > max_dd_ms:
                    max_dd_ms = cur_dd_ms
            bars_processed += 1

            q_bal = broker._balance(cfg.quote_currency)
            equity_curve.append(
                EquityPoint(
                    ts=close_ts,
                    equity=eq,
                    cash=q_bal.total,
                    unrealized_pnl=broker.total_unrealized_pnl(),
                    realized_pnl=broker.realized_pnl_total,
                    fees_paid=broker.total_fees_quote,
                    funding_paid=broker.total_funding_quote,
                    drawdown_pct=dd_pct,
                )
            )

    for entry in strat_entries:
        entry["strat"].on_stop(entry["alloc_ctx"])

    final_eq = broker.total_equity()
    metrics = compute_metrics(
        initial_equity=initial_eq,
        final_equity=final_eq,
        equity_curve=equity_curve,
        fills=broker.fills,
        round_trips=broker.round_trips,
        liquidations=broker.liquidations,
        total_fees_quote=broker.total_fees_quote,
        total_funding_quote=broker.total_funding_quote,
        total_slippage_quote=broker.total_slippage_quote,
        turnover_quote=broker.turnover_quote,
        timeframe="30m",
        periods_per_year=cfg.periods_per_year,
        trading_days_per_year=cfg.trading_days_per_year,
        bars_processed=bars_processed,
        max_drawdown=max_dd,
        max_drawdown_pct=max_dd_pct,
        max_drawdown_duration_bars=max_dd_bars,
        max_drawdown_duration_ms=max_dd_ms,
        bankruptcy_deficit=broker.bankruptcy_deficit,
        total_fees_base=broker.total_fees_base,
        total_funding_base=broker.total_funding_base,
    )
    res = BacktestResult(
        metrics=metrics,
        equity_curve=equity_curve,
        fills=list(broker.fills),
        round_trips=list(broker.round_trips),
        liquidations=list(broker.liquidations),
        strategy_attributions=broker.strategy_attribution(),
        total_fees_by_currency=dict(broker.total_fees_by_currency),
        total_funding_by_currency=dict(broker.total_funding_by_currency),
    )

    dur_days = max(
        1.0,
        (window.eval_end_decision_ts - window.eval_start_ts) / 86_400_000.0,
    )
    per_strat_trades = {
        e["sid"]: len(list(getattr(e["strat"], "audit_log", [])))
        for e in strat_entries
    }
    summary = PortfolioReplaySummary(
        mode="single_account_mutex",
        label=label,
        initial_equity=metrics.initial_equity,
        final_equity=metrics.final_equity,
        total_return_pct=float(metrics.total_return_pct),
        max_drawdown_pct=float(metrics.max_drawdown_pct),
        calmar_ratio=compute_calmar_ratio(
            float(metrics.total_return_pct),
            float(metrics.max_drawdown_pct),
            duration_days=dur_days,
        ),
        profit_factor=float(metrics.profit_factor) if metrics.profit_factor is not None else 0.0,
        total_round_trips=metrics.total_round_trips,
        liquidation_count=metrics.liquidation_count,
        total_fees_quote=metrics.total_fees_quote,
        total_funding_quote=metrics.total_funding_quote,
        effective_weights=eff_weights,
        micro_concentrated=micro_concentrated,
        mutex_blocked_entries=mutex_blocked_entries,
        per_strategy_trades=per_strat_trades,
    )
    return res, summary


__all__ = [
    "DEFAULT_TIEBREAK_PRIORITY",
    "StrategyAllocationSpec",
    "PortfolioReplaySummary",
    "compute_calmar_ratio",
    "compute_causal_inverse_vol_weights",
    "apply_micro_account_concentration",
    "run_multi_account_portfolio_replay",
    "run_single_account_mutex_replay",
]
