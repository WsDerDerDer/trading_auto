# -*- coding: utf-8 -*-
"""事件驱动回测引擎与策略上下文。

核心防前视（No-Lookahead）不变量：
1. 在每根已收盘 K 线 ``bar`` 推进时，先用该 bar 撮合**此前**已挂出的限价单，
   并结算到期的资金费率与强平检查；
2. 然后才将该 bar 纳入策略可见历史 ``ctx.history()``，并调用 ``on_bar``；
3. ``on_bar`` 中新挂出的非立即吃单限价单，最早只能从下一根 bar 开始撮合。
"""

from __future__ import annotations

import asyncio
import inspect
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence

from exexec.models import ZERO, Balance, Fill, OrderRequest, OrderResult, Position, Side

from .adapter import BacktestExchangeAdapter
from .broker import SimulatedBroker
from .metrics import BacktestResult, compute_metrics
from .models import (
    BacktestConfig,
    Bar,
    EquityPoint,
    FundingEvent,
    InstrumentConfig,
)

__all__ = [
    "BacktestContext",
    "BacktestStrategy",
    "BacktestEngine",
]


async def _maybe_await(res: Any) -> Any:
    if inspect.isawaitable(res):
        return await res
    return res


class BacktestContext:
    """传递给策略的只读行情与下单上下文（严格隔离未来数据）。"""

    def __init__(
        self,
        broker: SimulatedBroker,
        adapter: BacktestExchangeAdapter,
        all_bars: Mapping[str, Sequence[Bar]],
    ) -> None:
        self._broker = broker
        self._adapter = adapter
        self._all_bars = all_bars
        self._visible_end: Dict[str, int] = {sym: 0 for sym in all_bars}
        self.now_ts: int = 0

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
        return self._broker._balance(currency)

    def position(self, symbol: str) -> Optional[Position]:
        return self._broker.get_position(symbol)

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
            )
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
            )
        )

    def buy_market(
        self,
        symbol: str,
        qty: Decimal,
        *,
        reduce_only: bool = False,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_market_order(
            symbol, Side.BUY, qty, reduce_only=reduce_only, client_id=client_id
        )

    def sell_market(
        self,
        symbol: str,
        qty: Decimal,
        *,
        reduce_only: bool = False,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_market_order(
            symbol, Side.SELL, qty, reduce_only=reduce_only, client_id=client_id
        )

    def buy_stop_market(
        self,
        symbol: str,
        qty: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_stop_market_order(
            symbol, Side.BUY, qty, stop_price, reduce_only=reduce_only, client_id=client_id
        )

    def sell_stop_market(
        self,
        symbol: str,
        qty: Decimal,
        stop_price: Decimal,
        *,
        reduce_only: bool = True,
        client_id: Optional[str] = None,
    ) -> OrderResult:
        return self._broker.submit_stop_market_order(
            symbol, Side.SELL, qty, stop_price, reduce_only=reduce_only, client_id=client_id
        )

    def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        return self._broker.cancel_order(order_id, symbol)

    def cancel_all(self, symbol: Optional[str] = None) -> List[OrderResult]:
        return self._broker.cancel_all(symbol)


class BacktestStrategy:
    """回测策略基类（支持同步或 ``async`` 回调）。"""

    def on_start(self, ctx: BacktestContext) -> Any:
        return None

    def on_bar(self, ctx: BacktestContext, bar: Bar) -> Any:
        raise NotImplementedError

    def on_fill(self, ctx: BacktestContext, fill: Fill) -> Any:
        return None

    def on_stop(self, ctx: BacktestContext) -> Any:
        return None


class BacktestEngine:
    """单/多标的事件驱动回测引擎。"""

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
        strategy: BacktestStrategy,
        bars_by_symbol: Mapping[str, Sequence[Bar]],
    ) -> BacktestResult:
        """同步执行回测。"""
        return asyncio.run(self.arun(strategy, bars_by_symbol))

    async def arun(
        self,
        strategy: BacktestStrategy,
        bars_by_symbol: Mapping[str, Sequence[Bar]],
    ) -> BacktestResult:
        """异步执行回测（适合内部使用 ``async ExchangeAdapter`` 的策略）。"""
        # 校验所有 K 线均已排序且仅包含已收盘 bar
        clean_bars: Dict[str, List[Bar]] = {}
        for sym, seq in bars_by_symbol.items():
            if sym not in self.instruments:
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
                )
                for b in ordered
                if b.closed
            ]

        broker = SimulatedBroker(
            instruments=self.instruments,
            config=self.config,
            funding_events=self.funding_events,
        )
        adapter = BacktestExchangeAdapter(broker)
        await adapter.load_markets()

        ctx = BacktestContext(broker, adapter, clean_bars)

        # 构建全局按 ts 排序的事件流
        timeline: List[tuple[int, str, int, Bar]] = []
        for sym, bars in clean_bars.items():
            for idx, bar in enumerate(bars):
                timeline.append((bar.ts, sym, idx, bar))
        timeline.sort(key=lambda item: (item[0], item[1]))

        initial_equity = broker.total_equity()
        # 若初始余额包含现货基础币（如 BTC），用首根 K 线开盘价计入初始净值，避免 bar 0 出现虚假跳涨
        for sym, inst in self.instruments.items():
            if inst.is_futures:
                continue
            if (inst.quote_currency or self.config.quote_currency) != self.config.quote_currency:
                continue
            sym_bars = clean_bars.get(sym)
            if sym_bars:
                base_ccy = inst.base_currency or ""
                b_bal = broker.balances.get(base_ccy)
                if b_bal is not None and b_bal.net != ZERO:
                    initial_equity += b_bal.net * sym_bars[0].open
        peak_equity = initial_equity
        equity_curve: List[EquityPoint] = []

        await _maybe_await(strategy.on_start(ctx))

        # 按时间戳分组推进（同 ts 下先全市场撮合，再逐标的回调 on_bar）
        pos_i = 0
        n_total = len(timeline)
        last_timeframe = ""
        while pos_i < n_total:
            cur_ts = timeline[pos_i][0]
            batch: List[tuple[str, int, Bar]] = []
            while pos_i < n_total and timeline[pos_i][0] == cur_ts:
                _, sym, idx, bar = timeline[pos_i]
                batch.append((sym, idx, bar))
                if bar.timeframe:
                    last_timeframe = bar.timeframe
                pos_i += 1

            # 1. 先撮合本根 K 线（只影响此前挂单），再推进可见窗口
            batch_fills: List[Fill] = []
            for sym, idx, bar in batch:
                fills = broker.step_bar(bar)
                batch_fills.extend(fills)
                ctx._advance_visible(sym, idx + 1, cur_ts)

            # 2. 派发成交回调
            for f in batch_fills:
                await _maybe_await(strategy.on_fill(ctx, f))

            # 3. 派发 on_bar 回调
            for sym, idx, bar in batch:
                await _maybe_await(strategy.on_bar(ctx, bar))

            # 4. 记录净值点
            if self.config.record_equity_curve:
                eq = broker.total_equity()
                if eq > peak_equity:
                    peak_equity = eq
                dd_pct = (
                    ((peak_equity - eq) / peak_equity * Decimal("100"))
                    if peak_equity > ZERO and eq < peak_equity
                    else ZERO
                )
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

        await _maybe_await(strategy.on_stop(ctx))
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
        )
        return BacktestResult(
            metrics=metrics,
            equity_curve=equity_curve,
            fills=list(broker.fills),
            round_trips=list(broker.round_trips),
            liquidations=list(broker.liquidations),
        )
