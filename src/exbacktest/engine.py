# -*- coding: utf-8 -*-
"""事件驱动回测引擎与策略上下文（支持单策略、多策略虚拟账本与多账号独立保证金池）。

核心防前视（No-Lookahead）不变量：
1. 在每根已收盘 K 线 ``bar`` 推进时，先用该 bar 撮合**此前**已挂出的限价单，
   并结算到期的资金费率与子段内强平检查；
2. 然后才将该 bar 纳入策略可见历史 ``ctx.history()``，并调用 ``on_bar``；
3. ``on_bar`` 中新挂出的非立即吃单限价单，最早只能从下一根 bar 开始撮合。
"""

from __future__ import annotations

import asyncio
import inspect
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from exexec.models import ZERO, Balance, Fill, OrderRequest, OrderResult, Position, Side

from .adapter import BacktestExchangeAdapter
from .broker import SimulatedBroker
from .metrics import BacktestMetrics, BacktestResult, compute_metrics
from .models import (
    BacktestConfig,
    Bar,
    EquityPoint,
    FundingEvent,
    InstrumentConfig,
    LiquidationEvent,
    RoundTrip,
    StrategyAttribution,
)

__all__ = [
    "BacktestContext",
    "BacktestStrategy",
    "BacktestEngine",
    "AccountBacktestSpec",
    "MultiAccountBacktestResult",
    "MultiAccountBacktestEngine",
]


async def _maybe_await(res: Any) -> Any:
    if inspect.isawaitable(res):
        return await res
    return res


_TIMEFRAME_PATTERN = re.compile(r"^([1-9]\d*)([smhdw])$")
_TF_UNIT_MS: Dict[str, int] = {
    "s": 1_000,
    "m": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 604_800_000,
}


def _timeframe_to_ms(timeframe: Optional[str]) -> int:
    """将标准 K 线周期字符串转为毫秒；仅 None/空字符串返回 0，非法值抛出 ValueError（P2-2）。"""
    if timeframe is None or timeframe == "":
        return 0
    if not isinstance(timeframe, str):
        raise ValueError(f"Invalid timeframe type: {type(timeframe).__name__}")
    match = _TIMEFRAME_PATTERN.fullmatch(timeframe.strip())
    if match is None:
        raise ValueError(f"Unsupported or invalid timeframe: {timeframe!r}")
    return int(match.group(1)) * _TF_UNIT_MS[match.group(2)]


def _select_min_timeframe(timeframes: Iterable[Optional[str]]) -> str:
    """按最小毫秒周期确定性选取组合周期，消除账号顺序敏感（P1-1）。"""
    candidates: List[Tuple[int, str]] = []
    for tf in timeframes:
        if tf is None or tf == "":
            continue
        ms = _timeframe_to_ms(tf)
        if ms > 0:
            candidates.append((ms, tf.strip()))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][1]


def _compute_mtm_equity_and_upnl(
    broker: SimulatedBroker,
    global_mtm_prices: Mapping[str, Decimal],
    stepped_syms: Set[str],
) -> Tuple[Decimal, Decimal]:
    """纯估值 MTM 重估（P0-1）：仅临时覆写未更新 symbol 的 last_prices，算完立即还原。"""
    if not global_mtm_prices:
        return broker.total_equity(), broker.total_unrealized_pnl()
    saved_existing: Dict[str, Decimal] = {}
    added_keys: List[str] = []
    try:
        for sym, mtm_price in global_mtm_prices.items():
            if sym in stepped_syms:
                continue
            has_pos = any(
                p.symbol == sym and p.contracts != ZERO
                for p in broker.get_positions(sym, include_zero=False)
            )
            if has_pos or sym in broker.last_prices:
                if sym in broker.last_prices:
                    saved_existing[sym] = broker.last_prices[sym]
                else:
                    added_keys.append(sym)
                broker.last_prices[sym] = mtm_price
        return broker.total_equity(), broker.total_unrealized_pnl()
    finally:
        for sym, orig_price in saved_existing.items():
            broker.last_prices[sym] = orig_price
        for sym in added_keys:
            broker.last_prices.pop(sym, None)


def _clean_bars_map(
    instruments: Mapping[str, InstrumentConfig],
    bars_by_symbol: Mapping[str, Sequence[Bar]],
) -> Dict[str, List[Bar]]:
    clean_bars: Dict[str, List[Bar]] = {}
    for sym, seq in bars_by_symbol.items():
        if sym not in instruments:
            raise KeyError(f"bars_by_symbol 中包含未注册标的: {sym!r}")
        ordered = sorted(seq, key=lambda b: b.ts)
        for i in range(1, len(ordered)):
            if ordered[i].ts == ordered[i - 1].ts:
                raise ValueError(f"{sym} 存在重复时间戳 bar: ts={ordered[i].ts}")
        clean_bars[sym] = [
            Bar(
                ts=b.ts,
                open=b.open,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
                closed=b.closed,
                symbol=b.symbol or sym,
                timeframe=b.timeframe,
                quote_volume=b.quote_volume,
                taker_buy_volume=b.taker_buy_volume,
                taker_buy_quote_volume=b.taker_buy_quote_volume,
            )
            for b in ordered
            if b.closed
        ]
    return clean_bars


def _calc_initial_equity(
    broker: SimulatedBroker,
    instruments: Mapping[str, InstrumentConfig],
    clean_bars: Mapping[str, Sequence[Bar]],
    quote_currency: str,
) -> Decimal:
    initial_equity = broker.total_equity()
    for sym, inst in instruments.items():
        if inst.is_futures:
            continue
        if (inst.quote_currency or quote_currency) != quote_currency:
            continue
        sym_bars = clean_bars.get(sym)
        if sym_bars:
            base_ccy = inst.base_currency or ""
            b_bal = broker.balances.get(base_ccy)
            if b_bal is not None and b_bal.net != ZERO:
                initial_equity += b_bal.net * sym_bars[0].open
    return initial_equity


class BacktestContext:
    """传递给策略的只读行情与下单上下文（严格隔离未来数据，支持策略/账号标签与双向持仓）。"""

    def __init__(
        self,
        broker: SimulatedBroker,
        adapter: BacktestExchangeAdapter,
        all_bars: Mapping[str, Sequence[Bar]],
        *,
        strategy_id: Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> None:
        self._broker = broker
        self._adapter = adapter
        self._all_bars = all_bars
        self._visible_end: Dict[str, int] = {sym: 0 for sym in all_bars}
        self.now_ts: int = 0
        self.strategy_id: Optional[str] = strategy_id
        self.account_id: str = account_id or broker.account_id

    @property
    def adapter(self) -> BacktestExchangeAdapter:
        return self._adapter

    @property
    def broker(self) -> SimulatedBroker:
        return self._broker

    def _advance_visible(self, symbol: str, new_end: int, ts: int) -> None:
        self._visible_end[symbol] = new_end
        self.now_ts = ts

    def history(self, symbol: str, limit: Optional[int] = None) -> List[Bar]:
        """返回截至当前 bar（含）的历史已收盘 K 线；绝不泄露未来 K 线。"""
        if limit is not None and limit == 0:
            return []
        end = self._visible_end.get(symbol, 0)
        bars = self._all_bars.get(symbol, ())
        start = 0 if limit is None or limit < 0 else max(0, end - limit)
        return list(bars[start:end])

    def current_bar(self, symbol: str) -> Optional[Bar]:
        end = self._visible_end.get(symbol, 0)
        if end <= 0:
            return None
        return self._all_bars[symbol][end - 1]

    def price(self, symbol: str) -> Optional[Decimal]:
        return self._broker.last_prices.get(symbol)

    def equity(self, currency: Optional[str] = None) -> Decimal:
        return self._broker.total_equity(currency)

    def balance(self, currency: str) -> Balance:
        return self._broker.get_balance_snapshot(currency)

    def position(self, symbol: str, *, position_side: Optional[str] = None) -> Optional[Position]:
        return self._broker.get_position(symbol, position_side=position_side)

    def positions(self, symbol: Optional[str] = None, *, include_zero: bool = False) -> List[Position]:
        return self._broker.get_positions(symbol, include_zero=include_zero)

    def open_orders(self, symbol: Optional[str] = None) -> List[OrderResult]:
        return self._broker.get_open_orders(symbol)

    def buy_limit(
        self,
        symbol: str,
        qty: Decimal,
        price: Decimal,
        *,
        post_only: bool = True,
        reduce_only: bool = False,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
        time_in_force: Optional[str] = None,
        fallback: Optional[str] = None,
    ) -> OrderResult:
        inst = self._broker._inst(symbol)
        return self._broker.submit_order(
            OrderRequest(
                symbol=symbol,
                side=Side.BUY,
                qty=qty,
                price=price,
                post_only=post_only,
                reduce_only=reduce_only,
                client_id=client_id,
                margin=inst.is_futures,
                time_in_force=time_in_force,
                fallback=fallback,
            ),
            position_side=position_side,
            strategy_id=self.strategy_id,
            account_id=self.account_id,
        )

    def sell_limit(
        self,
        symbol: str,
        qty: Decimal,
        price: Decimal,
        *,
        post_only: bool = True,
        reduce_only: bool = False,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
        time_in_force: Optional[str] = None,
        fallback: Optional[str] = None,
    ) -> OrderResult:
        inst = self._broker._inst(symbol)
        return self._broker.submit_order(
            OrderRequest(
                symbol=symbol,
                side=Side.SELL,
                qty=qty,
                price=price,
                post_only=post_only,
                reduce_only=reduce_only,
                client_id=client_id,
                margin=inst.is_futures,
                time_in_force=time_in_force,
                fallback=fallback,
            ),
            position_side=position_side,
            strategy_id=self.strategy_id,
            account_id=self.account_id,
        )

    def buy_market(
        self,
        symbol: str,
        qty: Decimal,
        *,
        reduce_only: bool = False,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_market_order(
            symbol,
            Side.BUY,
            qty,
            reduce_only=reduce_only,
            client_id=client_id,
            position_side=position_side,
            strategy_id=self.strategy_id,
            account_id=self.account_id,
        )

    def sell_market(
        self,
        symbol: str,
        qty: Decimal,
        *,
        reduce_only: bool = False,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_market_order(
            symbol,
            Side.SELL,
            qty,
            reduce_only=reduce_only,
            client_id=client_id,
            position_side=position_side,
            strategy_id=self.strategy_id,
            account_id=self.account_id,
        )

    def buy_stop_market(
        self,
        symbol: str,
        qty: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_stop_market_order(
            symbol,
            Side.BUY,
            qty,
            stop_price,
            reduce_only=reduce_only,
            client_id=client_id,
            position_side=position_side,
            strategy_id=self.strategy_id,
            account_id=self.account_id,
        )

    def sell_stop_market(
        self,
        symbol: str,
        qty: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_stop_market_order(
            symbol,
            Side.SELL,
            qty,
            stop_price,
            reduce_only=reduce_only,
            client_id=client_id,
            position_side=position_side,
            strategy_id=self.strategy_id,
            account_id=self.account_id,
        )

    def buy_stop_limit(
        self,
        symbol: str,
        qty: Decimal,
        price: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_stop_limit_order(
            symbol,
            Side.BUY,
            qty,
            price,
            stop_price,
            reduce_only=reduce_only,
            client_id=client_id,
            position_side=position_side,
            strategy_id=self.strategy_id,
            account_id=self.account_id,
        )

    def sell_stop_limit(
        self,
        symbol: str,
        qty: Decimal,
        price: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_stop_limit_order(
            symbol,
            Side.SELL,
            qty,
            price,
            stop_price,
            reduce_only=reduce_only,
            client_id=client_id,
            position_side=position_side,
            strategy_id=self.strategy_id,
            account_id=self.account_id,
        )

    def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        return self._broker.cancel_order(order_id, symbol)

    def cancel_all(self, symbol: Optional[str] = None, *, position_side: Optional[str] = None) -> List[OrderResult]:
        return self._broker.cancel_all(symbol, position_side=position_side)


class BacktestStrategy:
    """回测策略基类（支持同步或 ``async`` 回调，可指定 ``strategy_id`` 用于多策略归因）。"""

    strategy_id: Optional[str] = None

    def on_start(self, ctx: BacktestContext) -> Any:
        return None

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> Any:
        raise NotImplementedError

    def on_fill(self, ctx: BacktestContext, fill: Fill) -> Any:
        return None

    def on_stop(self, ctx: BacktestContext) -> Any:
        return None


def _normalize_strategies(
    strategy_or_strategies: Union[
        BacktestStrategy,
        Sequence[BacktestStrategy],
        Mapping[str, BacktestStrategy],
    ],
) -> List[Tuple[str, BacktestStrategy]]:
    if isinstance(strategy_or_strategies, BacktestStrategy):
        sid = getattr(strategy_or_strategies, "strategy_id", None) or type(strategy_or_strategies).__name__
        return [(sid, strategy_or_strategies)]
    if isinstance(strategy_or_strategies, Mapping):
        return [(str(k), v) for k, v in strategy_or_strategies.items()]
    out: List[Tuple[str, BacktestStrategy]] = []
    seen: Dict[str, int] = {}
    for idx, strat in enumerate(strategy_or_strategies):
        base_sid = getattr(strat, "strategy_id", None) or f"{type(strat).__name__}_{idx}"
        if base_sid in seen:
            seen[base_sid] += 1
            sid = f"{base_sid}_{seen[base_sid]}"
        else:
            seen[base_sid] = 0
            sid = base_sid
        out.append((sid, strat))
    if not out:
        raise ValueError("strategies 不能为空")
    return out


class BacktestEngine:
    """单/多标的、单/多策略事件驱动回测引擎。"""

    def __init__(
        self,
        instruments: Mapping[str, InstrumentConfig],
        config: Optional[BacktestConfig] = None,
        funding_events: Optional[Mapping[str, List[FundingEvent]]] = None,
    ) -> None:
        self.instruments = dict(instruments)
        self.config = config or BacktestConfig()
        self.funding_events = {
            k: list(v) for k, v in (funding_events or {}).items()
        }

    def run(
        self,
        strategy: Union[BacktestStrategy, Sequence[BacktestStrategy], Mapping[str, BacktestStrategy]],
        bars_by_symbol: Mapping[str, Sequence[Bar]],
    ) -> BacktestResult:
        """同步执行单策略或多策略组合回测。"""
        return asyncio.run(self.arun(strategy, bars_by_symbol))

    def run_multi(
        self,
        strategies: Union[Sequence[BacktestStrategy], Mapping[str, BacktestStrategy]],
        bars_by_symbol: Mapping[str, Sequence[Bar]],
    ) -> BacktestResult:
        """同步执行多策略组合回测（按 ``strategy_id`` 维护虚拟账本归因）。"""
        return asyncio.run(self.arun_multi(strategies, bars_by_symbol))

    async def arun_multi(
        self,
        strategies: Union[Sequence[BacktestStrategy], Mapping[str, BacktestStrategy]],
        bars_by_symbol: Mapping[str, Sequence[Bar]],
    ) -> BacktestResult:
        """异步执行多策略组合回测。"""
        return await self.arun(strategies, bars_by_symbol)

    async def arun(
        self,
        strategy: Union[BacktestStrategy, Sequence[BacktestStrategy], Mapping[str, BacktestStrategy]],
        bars_by_symbol: Mapping[str, Sequence[Bar]],
    ) -> BacktestResult:
        """异步执行回测（适合内部使用 ``async ExchangeAdapter`` 的单策略或多策略）。"""
        clean_bars = _clean_bars_map(self.instruments, bars_by_symbol)
        strat_entries = _normalize_strategies(strategy)
        is_multi = not isinstance(strategy, BacktestStrategy)

        broker = SimulatedBroker(
            instruments=self.instruments,
            config=self.config,
            funding_events=self.funding_events,
        )

        # 为每个策略创建带独立 strategy_id 标签的 adapter 与 context，共享同一 broker
        ctx_entries: List[Tuple[str, BacktestStrategy, BacktestContext, BacktestExchangeAdapter]] = []
        for sid, strat in strat_entries:
            tag_sid = sid if (is_multi or getattr(strat, "strategy_id", None)) else None
            adapter = BacktestExchangeAdapter(broker, strategy_id=tag_sid)
            await adapter.load_markets()
            ctx = BacktestContext(broker, adapter, clean_bars, strategy_id=tag_sid)
            ctx_entries.append((sid, strat, ctx, adapter))

        timeline: List[Tuple[int, str, int, Bar]] = []
        for sym, bars in clean_bars.items():
            for idx, bar in enumerate(bars):
                timeline.append((bar.ts, sym, idx, bar))
        timeline.sort(key=lambda item: (item[0], item[1]))

        initial_equity = _calc_initial_equity(
            broker, self.instruments, clean_bars, self.config.quote_currency
        )
        peak_equity = initial_equity
        peak_idx = -1
        peak_ts = timeline[0][0] if timeline else 0
        inc_max_dd = ZERO
        inc_max_dd_pct = ZERO
        inc_max_dd_bars = 0
        inc_max_dd_ms = 0
        bars_processed = 0
        equity_curve: List[EquityPoint] = []

        for _, strat, ctx, _ in ctx_entries:
            await _maybe_await(strat.on_start(ctx))

        # 按时间戳分组推进（同 ts 下先统一更新 last_prices 并全市场撮合，再逐标的回调 on_bar）
        pos_i = 0
        n_total = len(timeline)
        last_timeframe = ""
        while pos_i < n_total:
            cur_ts = timeline[pos_i][0]
            batch: List[Tuple[str, int, Bar]] = []
            while pos_i < n_total and timeline[pos_i][0] == cur_ts:
                _, sym, idx, bar = timeline[pos_i]
                batch.append((sym, idx, bar))
                if bar.timeframe:
                    last_timeframe = bar.timeframe
                pos_i += 1

            # 1. 同 ts 批次先统一更新所有标的 last_prices 再撮合与强平（消除字典序依赖）
            batch_fills = broker.step_bars([bar for _, _, bar in batch])
            for sym, idx, _ in batch:
                for _, _, ctx, _ in ctx_entries:
                    ctx._advance_visible(sym, idx + 1, cur_ts)

            # 2. 派发成交回调（多策略时精准路由到归属策略；无标签成交广播）
            for f in batch_fills:
                f_meta = broker.fill_metadata.get(f.trade_id) or {}
                f_sid = f_meta.get("strategy_id")
                for sid, strat, ctx, _ in ctx_entries:
                    if not is_multi or f_sid is None or f_sid == sid:
                        await _maybe_await(strat.on_fill(ctx, f))

            # 3. 派发 on_bar 回调
            for sym, _, bar in batch:
                for _, strat, ctx, _ in ctx_entries:
                    await _maybe_await(strat.on_bar(ctx, bar))

            # 4. 增量更新回撤与 bars_processed（即使 record_equity_curve=False 也精确维护）
            eq = broker.total_equity()
            if eq >= peak_equity:
                peak_equity = eq
                peak_idx = bars_processed
                peak_ts = cur_ts
                dd_pct = ZERO
            else:
                dd = peak_equity - eq
                dd_pct = (dd / peak_equity * Decimal("100")) if peak_equity > ZERO else ZERO
                cur_dd_bars = bars_processed - peak_idx if peak_idx >= 0 else bars_processed + 1
                cur_dd_ms = max(0, cur_ts - peak_ts)
                if dd > inc_max_dd:
                    inc_max_dd = dd
                if dd_pct > inc_max_dd_pct:
                    inc_max_dd_pct = dd_pct
                if cur_dd_bars > inc_max_dd_bars:
                    inc_max_dd_bars = cur_dd_bars
                if cur_dd_ms > inc_max_dd_ms:
                    inc_max_dd_ms = cur_dd_ms
            bars_processed += 1

            if self.config.record_equity_curve:
                q_bal = broker._balance(self.config.quote_currency)
                equity_curve.append(
                    EquityPoint(
                        ts=cur_ts,
                        equity=eq,
                        cash=q_bal.total,
                        unrealized_pnl=broker.total_unrealized_pnl(),
                        realized_pnl=broker.realized_pnl_total,
                        fees_paid=broker.total_fees_quote,
                        funding_paid=broker.total_funding_quote,
                        drawdown_pct=dd_pct,
                    )
                )

        for _, strat, ctx, adapter in ctx_entries:
            await _maybe_await(strat.on_stop(ctx))
            await adapter.close()

        final_equity = broker.total_equity()
        metrics = compute_metrics(
            initial_equity=initial_equity,
            final_equity=final_equity,
            equity_curve=equity_curve,
            fills=broker.fills,
            round_trips=broker.round_trips,
            liquidations=broker.liquidations,
            total_fees_quote=broker.total_fees_quote,
            total_funding_quote=broker.total_funding_quote,
            total_slippage_quote=broker.total_slippage_quote,
            turnover_quote=broker.turnover_quote,
            timeframe=last_timeframe,
            periods_per_year=self.config.periods_per_year,
            trading_days_per_year=self.config.trading_days_per_year,
            bars_processed=bars_processed,
            max_drawdown=inc_max_dd,
            max_drawdown_pct=inc_max_dd_pct,
            max_drawdown_duration_bars=inc_max_dd_bars,
            max_drawdown_duration_ms=inc_max_dd_ms,
            bankruptcy_deficit=broker.bankruptcy_deficit,
            total_fees_base=broker.total_fees_base,
            total_funding_base=broker.total_funding_base,
        )
        result = BacktestResult(
            metrics=metrics,
            equity_curve=equity_curve,
            fills=list(broker.fills),
            round_trips=list(broker.round_trips),
            liquidations=list(broker.liquidations),
            strategy_attributions=broker.strategy_attribution(),
            total_fees_by_currency=dict(broker.total_fees_by_currency),
            total_funding_by_currency=dict(broker.total_funding_by_currency),
        )
        result.funding_unverified = broker.funding_unverified  # type: ignore[attr-defined]
        result.metadata = dict(broker.metadata)  # type: ignore[attr-defined]
        return result


@dataclass
class AccountBacktestSpec:
    """多账号回测中单个独立账号的配置与绑定策略（P2-08）。"""

    account_id: str
    instruments: Mapping[str, InstrumentConfig]
    strategies: Sequence[BacktestStrategy]
    config: BacktestConfig = field(default_factory=BacktestConfig)
    funding_events: Optional[Mapping[str, List[FundingEvent]]] = None
    bars_by_symbol: Optional[Mapping[str, Sequence[Bar]]] = None


@dataclass
class MultiAccountBacktestResult:
    """多账号独立保证金池回测汇总结果（P2-08）。"""

    account_results: Dict[str, BacktestResult]
    combined_metrics: BacktestMetrics
    combined_equity_curve: List[EquityPoint] = field(default_factory=list)
    strategy_attributions: Dict[str, StrategyAttribution] = field(default_factory=dict)


class MultiAccountBacktestEngine:
    """多账号编排回测引擎（为每个账号创建独立 :class:`SimulatedBroker` 保证金池，P2-08）。"""

    def __init__(
        self,
        accounts: Sequence[AccountBacktestSpec],
        *,
        quote_currency: str = "USDT",
        periods_per_year: Optional[int] = None,
        trading_days_per_year: Optional[int] = None,
        record_equity_curve: bool = True,
        align_by_close_ts: bool = False,
    ) -> None:
        if not accounts:
            raise ValueError("accounts 不能为空")
        seen_ids: set[str] = set()
        for spec in accounts:
            if spec.account_id in seen_ids:
                raise ValueError(f"重复的 account_id: {spec.account_id!r}")
            seen_ids.add(spec.account_id)
        self.accounts: List[AccountBacktestSpec] = list(accounts)
        self.quote_currency = quote_currency
        self.periods_per_year = periods_per_year
        self.trading_days_per_year = trading_days_per_year
        self.record_equity_curve = record_equity_curve
        self.align_by_close_ts = bool(align_by_close_ts)

    def run(
        self,
        bars_by_symbol: Mapping[str, Sequence[Bar]],
    ) -> MultiAccountBacktestResult:
        """同步执行多账号回测。"""
        return asyncio.run(self.arun(bars_by_symbol))

    async def arun(
        self,
        bars_by_symbol: Mapping[str, Sequence[Bar]],
    ) -> MultiAccountBacktestResult:
        """异步同步推进所有独立账号的 ``SimulatedBroker`` 并汇总组合绩效。"""
        # 为每个账号初始化独立 broker / adapter / context / 增量统计
        acc_states: Dict[str, Dict[str, Any]] = {}
        global_ts_set: set[int] = set()
        all_timeframes: List[str] = []

        for spec in self.accounts:
            src_bars = spec.bars_by_symbol if spec.bars_by_symbol is not None else bars_by_symbol
            acc_bars_input = {
                sym: src_bars[sym]
                for sym in spec.instruments
                if sym in src_bars
            }
            clean_bars = _clean_bars_map(spec.instruments, acc_bars_input)
            broker = SimulatedBroker(
                instruments=dict(spec.instruments),
                config=spec.config,
                funding_events={k: list(v) for k, v in (spec.funding_events or {}).items()},
                account_id=spec.account_id,
            )
            strat_entries = _normalize_strategies(spec.strategies)
            ctx_entries: List[Tuple[str, BacktestStrategy, BacktestContext, BacktestExchangeAdapter]] = []
            for sid, strat in strat_entries:
                adapter = BacktestExchangeAdapter(broker, strategy_id=sid)
                await adapter.load_markets()
                ctx = BacktestContext(
                    broker, adapter, clean_bars, strategy_id=sid, account_id=spec.account_id
                )
                ctx_entries.append((sid, strat, ctx, adapter))

            bars_by_ts: Dict[int, List[Tuple[str, int, Bar]]] = {}
            for sym, bars in clean_bars.items():
                for idx, bar in enumerate(bars):
                    event_ts = (
                        bar.ts + _timeframe_to_ms(bar.timeframe)
                        if self.align_by_close_ts
                        else bar.ts
                    )
                    bars_by_ts.setdefault(event_ts, []).append((sym, idx, bar))
                    global_ts_set.add(event_ts)
                    if bar.timeframe:
                        all_timeframes.append(bar.timeframe)
            for ts_list in bars_by_ts.values():
                ts_list.sort(key=lambda item: item[0])

            init_eq = _calc_initial_equity(
                broker, spec.instruments, clean_bars, spec.config.quote_currency
            )
            acc_states[spec.account_id] = {
                "spec": spec,
                "broker": broker,
                "ctx_entries": ctx_entries,
                "bars_by_ts": bars_by_ts,
                "initial_equity": init_eq,
                "peak_equity": init_eq,
                "peak_idx": -1,
                "peak_ts": min(bars_by_ts.keys()) if bars_by_ts else 0,
                "max_dd": ZERO,
                "max_dd_pct": ZERO,
                "max_dd_bars": 0,
                "max_dd_ms": 0,
                "bars_processed": 0,
                "equity_curve": [],
            }

        for st in acc_states.values():
            for _, strat, ctx, _ in st["ctx_entries"]:
                await _maybe_await(strat.on_start(ctx))

        combined_timeframe = _select_min_timeframe(all_timeframes)
        global_mtm_prices: Dict[str, Decimal] = {}
        sorted_ts = sorted(global_ts_set)
        comb_init_eq = sum((st["initial_equity"] for st in acc_states.values()), ZERO)
        comb_peak_eq = comb_init_eq
        comb_peak_idx = -1
        comb_peak_ts = sorted_ts[0] if sorted_ts else 0
        comb_max_dd = ZERO
        comb_max_dd_pct = ZERO
        comb_max_dd_bars = 0
        comb_max_dd_ms = 0
        comb_bars_processed = 0
        comb_curve: List[EquityPoint] = []

        for cur_ts in sorted_ts:
            ts_mtm_candidates: Dict[str, Tuple[int, str, Decimal]] = {}
            stepped_syms_by_acc: Dict[str, Set[str]] = {}
            for acc_id, st in acc_states.items():
                stepped_syms: Set[str] = set()
                stepped_syms_by_acc[acc_id] = stepped_syms
                batch = st["bars_by_ts"].get(cur_ts)
                if not batch:
                    continue
                broker: SimulatedBroker = st["broker"]
                ctx_entries = st["ctx_entries"]

                for sym, _, bar in batch:
                    stepped_syms.add(sym)
                    tf_ms = _timeframe_to_ms(bar.timeframe)
                    rank_ms = tf_ms if tf_ms > 0 else (1 << 62)
                    tf_key = bar.timeframe or ""
                    prev_cand = ts_mtm_candidates.get(sym)
                    if prev_cand is None or (rank_ms, tf_key) < (prev_cand[0], prev_cand[1]):
                        ts_mtm_candidates[sym] = (rank_ms, tf_key, bar.close)

                batch_fills = broker.step_bars([bar for _, _, bar in batch])
                for sym, idx, bar in batch:
                    for _, _, ctx, _ in ctx_entries:
                        ctx._advance_visible(sym, idx + 1, bar.ts)

                for f in batch_fills:
                    f_meta = broker.fill_metadata.get(f.trade_id) or {}
                    f_sid = f_meta.get("strategy_id")
                    for sid, strat, ctx, _ in ctx_entries:
                        if f_sid is None or f_sid == sid:
                            await _maybe_await(strat.on_fill(ctx, f))

                for _, _, bar in batch:
                    for _, strat, ctx, _ in ctx_entries:
                        await _maybe_await(strat.on_bar(ctx, bar))

                eq = broker.total_equity()
                if eq >= st["peak_equity"]:
                    st["peak_equity"] = eq
                    st["peak_idx"] = st["bars_processed"]
                    st["peak_ts"] = cur_ts
                    dd_pct = ZERO
                else:
                    dd = st["peak_equity"] - eq
                    dd_pct = (dd / st["peak_equity"] * Decimal("100")) if st["peak_equity"] > ZERO else ZERO
                    cur_dd_bars = st["bars_processed"] - st["peak_idx"] if st["peak_idx"] >= 0 else st["bars_processed"] + 1
                    cur_dd_ms = max(0, cur_ts - st["peak_ts"])
                    if dd > st["max_dd"]:
                        st["max_dd"] = dd
                    if dd_pct > st["max_dd_pct"]:
                        st["max_dd_pct"] = dd_pct
                    if cur_dd_bars > st["max_dd_bars"]:
                        st["max_dd_bars"] = cur_dd_bars
                    if cur_dd_ms > st["max_dd_ms"]:
                        st["max_dd_ms"] = cur_dd_ms
                st["bars_processed"] += 1

                if st["spec"].config.record_equity_curve:
                    q_bal = broker._balance(st["spec"].config.quote_currency)
                    st["equity_curve"].append(
                        EquityPoint(
                            ts=cur_ts,
                            equity=eq,
                            cash=q_bal.total,
                            unrealized_pnl=broker.total_unrealized_pnl(),
                            realized_pnl=broker.realized_pnl_total,
                            fees_paid=broker.total_fees_quote,
                            funding_paid=broker.total_funding_quote,
                            drawdown_pct=dd_pct,
                        )
                    )

            # 更新因果跨账号最新 MTM 市价（仅使用 <= cur_ts 已收盘 bar）
            for sym, (_, _, close_px) in ts_mtm_candidates.items():
                global_mtm_prices[sym] = close_px

            # 组合层面净值聚合（P0-1：对本 cur_ts 未更新账号执行无污染临时 MTM 重估）
            comb_eq = ZERO
            comb_upnl_mtm = ZERO
            for acc_id, st in acc_states.items():
                acc_eq_mtm, acc_upnl_mtm = _compute_mtm_equity_and_upnl(
                    st["broker"], global_mtm_prices, stepped_syms_by_acc[acc_id]
                )
                comb_eq += acc_eq_mtm
                comb_upnl_mtm += acc_upnl_mtm
            if comb_eq >= comb_peak_eq:
                comb_peak_eq = comb_eq
                comb_peak_idx = comb_bars_processed
                comb_peak_ts = cur_ts
                comb_dd_pct = ZERO
            else:
                c_dd = comb_peak_eq - comb_eq
                comb_dd_pct = (c_dd / comb_peak_eq * Decimal("100")) if comb_peak_eq > ZERO else ZERO
                c_dd_bars = comb_bars_processed - comb_peak_idx if comb_peak_idx >= 0 else comb_bars_processed + 1
                c_dd_ms = max(0, cur_ts - comb_peak_ts)
                if c_dd > comb_max_dd:
                    comb_max_dd = c_dd
                if comb_dd_pct > comb_max_dd_pct:
                    comb_max_dd_pct = comb_dd_pct
                if c_dd_bars > comb_max_dd_bars:
                    comb_max_dd_bars = c_dd_bars
                if c_dd_ms > comb_max_dd_ms:
                    comb_max_dd_ms = c_dd_ms
            comb_bars_processed += 1

            if self.record_equity_curve:
                comb_cash = sum(
                    (st["broker"]._balance(st["spec"].config.quote_currency).total for st in acc_states.values()),
                    ZERO,
                )
                comb_upnl = comb_upnl_mtm
                comb_rpnl = sum((st["broker"].realized_pnl_total for st in acc_states.values()), ZERO)
                comb_fees = sum((st["broker"].total_fees_quote for st in acc_states.values()), ZERO)
                comb_fund = sum((st["broker"].total_funding_quote for st in acc_states.values()), ZERO)
                comb_curve.append(
                    EquityPoint(
                        ts=cur_ts,
                        equity=comb_eq,
                        cash=comb_cash,
                        unrealized_pnl=comb_upnl,
                        realized_pnl=comb_rpnl,
                        fees_paid=comb_fees,
                        funding_paid=comb_fund,
                        drawdown_pct=comb_dd_pct,
                    )
                )

        account_results: Dict[str, BacktestResult] = {}
        all_fills: List[Fill] = []
        all_rts: List[RoundTrip] = []
        all_liqs: List[LiquidationEvent] = []
        all_attributions: Dict[str, StrategyAttribution] = {}

        for acc_id, st in acc_states.items():
            broker = st["broker"]
            spec = st["spec"]
            for _, strat, ctx, adapter in st["ctx_entries"]:
                await _maybe_await(strat.on_stop(ctx))
                await adapter.close()

            final_eq = broker.total_equity()
            m = compute_metrics(
                initial_equity=st["initial_equity"],
                final_equity=final_eq,
                equity_curve=st["equity_curve"],
                fills=broker.fills,
                round_trips=broker.round_trips,
                liquidations=broker.liquidations,
                total_fees_quote=broker.total_fees_quote,
                total_funding_quote=broker.total_funding_quote,
                total_slippage_quote=broker.total_slippage_quote,
                turnover_quote=broker.turnover_quote,
                timeframe=_select_min_timeframe(b.timeframe for b_list in st["bars_by_ts"].values() for _, _, b in b_list) or combined_timeframe,
                periods_per_year=spec.config.periods_per_year,
                trading_days_per_year=spec.config.trading_days_per_year,
                bars_processed=st["bars_processed"],
                max_drawdown=st["max_dd"],
                max_drawdown_pct=st["max_dd_pct"],
                max_drawdown_duration_bars=st["max_dd_bars"],
                max_drawdown_duration_ms=st["max_dd_ms"],
                bankruptcy_deficit=broker.bankruptcy_deficit,
                total_fees_base=broker.total_fees_base,
                total_funding_base=broker.total_funding_base,
            )
            attrs = broker.strategy_attribution()
            res = BacktestResult(
                metrics=m,
                equity_curve=st["equity_curve"],
                fills=list(broker.fills),
                round_trips=list(broker.round_trips),
                liquidations=list(broker.liquidations),
                strategy_attributions=attrs,
                total_fees_by_currency=dict(broker.total_fees_by_currency),
                total_funding_by_currency=dict(broker.total_funding_by_currency),
            )
            res.funding_unverified = broker.funding_unverified  # type: ignore[attr-defined]
            res.metadata = dict(broker.metadata)  # type: ignore[attr-defined]
            account_results[acc_id] = res
            all_fills.extend(broker.fills)
            all_rts.extend(broker.round_trips)
            all_liqs.extend(broker.liquidations)
            for sid, attr in attrs.items():
                key = sid if sid not in all_attributions else f"{acc_id}:{sid}"
                all_attributions[key] = attr

        comb_final_eq = sum((r.metrics.final_equity for r in account_results.values()), ZERO)
        combined_metrics = compute_metrics(
            initial_equity=comb_init_eq,
            final_equity=comb_final_eq,
            equity_curve=comb_curve,
            fills=all_fills,
            round_trips=all_rts,
            liquidations=all_liqs,
            total_fees_quote=sum((r.metrics.total_fees_quote for r in account_results.values()), ZERO),
            total_funding_quote=sum((r.metrics.total_funding_quote for r in account_results.values()), ZERO),
            total_slippage_quote=sum((r.metrics.total_slippage_quote for r in account_results.values()), ZERO),
            turnover_quote=sum((r.metrics.turnover_quote for r in account_results.values()), ZERO),
            timeframe=combined_timeframe,
            periods_per_year=self.periods_per_year,
            trading_days_per_year=self.trading_days_per_year,
            bars_processed=comb_bars_processed,
            max_drawdown=comb_max_dd,
            max_drawdown_pct=comb_max_dd_pct,
            max_drawdown_duration_bars=comb_max_dd_bars,
            max_drawdown_duration_ms=comb_max_dd_ms,
            bankruptcy_deficit=sum((r.metrics.bankruptcy_deficit for r in account_results.values()), ZERO),
            total_fees_base=sum((r.metrics.total_fees_base for r in account_results.values()), ZERO),
            total_funding_base=sum((r.metrics.total_funding_base for r in account_results.values()), ZERO),
        )
        multi_res = MultiAccountBacktestResult(
            account_results=account_results,
            combined_metrics=combined_metrics,
            combined_equity_curve=comb_curve,
            strategy_attributions=all_attributions,
        )
        unverified_syms = sorted(
            {
                sym
                for r in account_results.values()
                for sym in (getattr(r, "metadata", {}) or {}).get("funding_unverified_symbols", [])
            }
        )
        any_unverified = any(bool(getattr(r, "funding_unverified", False)) for r in account_results.values())
        multi_res.funding_unverified = any_unverified  # type: ignore[attr-defined]
        multi_res.metadata = {  # type: ignore[attr-defined]
            "funding_unverified": any_unverified,
            "funding_unverified_symbols": unverified_syms,
        }
        return multi_res
