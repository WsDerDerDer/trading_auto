# -*- coding: utf-8 -*-
"""exbot 自动策略信号扫描器（StrategyScanner）。

职责：
1. 在 ``ExecutionRunner.run_loop`` 中定期拉取已收盘多周期 K 线（严格过滤未收盘 bar，
   遵循 ``docs/lessons.md`` D2）；
2. 构造因果市场视图 :class:`~strategies.soxl_data.CausalMarketFeed`，调用
   ``STRATEGY_REGISTRY`` 中已验证的策略（如 ``Dual_Mode_Regime_Router``、
   ``Regime_Breakout_OI_Trend``、``MTF_SR_Flow_Reversal``）评估最新已收盘 bar；
3. 当策略产出 ``_EntryPlan`` 时，按当前账户权益与 :class:`AccountRiskPolicy`
   封装为确定性的 :class:`TradeIntent`（幂等 ``intent_id``），并交由
   ``runner.submit_intent()`` 走完三重实盘门控、风控预检、下单与原生止损挂载。
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from exbacktest.models import Bar
from exexec.exchanges.common import floor_to_step, quantize_to_step, split_symbol
from exexec.models import ZERO, MarginMode, MarketPrecision, Side

from strategies.soxl_data import CausalMarketFeed, TF_MS


def _strategy_registry() -> Dict[str, Dict[str, Any]]:
    from strategies.soxl_paradigms import STRATEGY_REGISTRY

    return STRATEGY_REGISTRY

from .intent import ExecutionMode, TakeProfitTarget, TradeDirection, TradeIntent

__all__ = [
    "StrategyScannerConfig",
    "ScanResult",
    "StrategyScanner",
    "bars_from_ohlcv_rows",
]

logger = logging.getLogger(__name__)

ONE = Decimal("1")

_STRATEGY_SLUGS: Dict[str, str] = {
    "Dual_Mode_Regime_Router": "dmrr",
    "Regime_Breakout_OI_Trend": "rbot",
    "MTF_SR_Flow_Reversal": "msfr",
    "Baseline_Range_4h": "br4h",
}

_STRATEGY_TIMEFRAMES: Dict[str, Tuple[str, ...]] = {
    "Dual_Mode_Regime_Router": ("30m", "1h", "4h"),
    "Regime_Breakout_OI_Trend": ("1h", "4h"),
    "MTF_SR_Flow_Reversal": ("1h", "4h"),
    "Baseline_Range_4h": ("4h",),
}


def bars_from_ohlcv_rows(
    rows: Sequence[Sequence[Any]],
    *,
    symbol: str,
    timeframe: str,
    now_ms: int,
) -> List[Bar]:
    """将 CCXT ``fetch_ohlcv`` 行列表转换为严格已收盘、按 ``ts`` 升序去重的 ``Bar`` 列表。"""
    tf_ms = TF_MS[timeframe]
    by_ts: Dict[int, Bar] = {}
    for row in rows:
        if len(row) < 6:
            continue
        ts = int(row[0])
        if ts + tf_ms > now_ms:
            # 未收盘 bar 仍在变化，严禁用于信号评估（docs/lessons.md D2）
            continue
        o = Decimal(str(row[1]))
        h = Decimal(str(row[2]))
        l = Decimal(str(row[3]))
        c = Decimal(str(row[4]))
        v = Decimal(str(row[5]))
        if o <= ZERO or h <= ZERO or l <= ZERO or c <= ZERO:
            continue
        by_ts[ts] = Bar(
            ts=ts,
            open=o,
            high=h,
            low=l,
            close=c,
            volume=max(ZERO, v),
            symbol=symbol,
            timeframe=timeframe,
            closed=True,
            quote_volume=max(ZERO, v) * c,
        )
    return [by_ts[k] for k in sorted(by_ts.keys())]


@dataclass(frozen=True)
class StrategyScannerConfig:
    """自动策略信号扫描器配置。"""

    strategy_name: str = "Dual_Mode_Regime_Router"
    symbol: str = "SOXL/USDT:USDT"
    exchange: str = "binance"
    market_type: MarginMode = MarginMode.ISOLATED
    live: bool = False
    enabled: bool = True
    scan_interval_sec: float = 60.0
    kline_limit: int = 400
    equity_fallback: Decimal = Decimal("20")
    trailing_atr_mult: Optional[Decimal] = Decimal("2.0")
    entry_ttl_ms: Optional[int] = None
    max_hold_ms: Optional[int] = None
    macro_regime: Optional[str] = None

    def __post_init__(self) -> None:
        registry = _strategy_registry()
        if self.strategy_name not in registry:
            valid = ", ".join(sorted(registry.keys()))
            raise ValueError(f"未知策略 {self.strategy_name!r}，可选: {valid}")
        factory = registry[self.strategy_name]["factory"]
        if not hasattr(factory, "generate_entry"):
            raise ValueError(f"策略 {self.strategy_name!r} 未实现 generate_entry 接口，不支持实时扫盘")
        if not self.symbol.strip():
            raise ValueError("symbol 不能为空")
        if self.scan_interval_sec <= 0:
            raise ValueError("scan_interval_sec 必须 > 0")
        if self.kline_limit < 60:
            raise ValueError("kline_limit 必须 >= 60")
        if self.equity_fallback <= ZERO:
            raise ValueError("equity_fallback 必须 > 0")
        if self.trailing_atr_mult is not None and self.trailing_atr_mult <= ZERO:
            raise ValueError("trailing_atr_mult 必须 > 0")


@dataclass(frozen=True)
class ScanResult:
    """单次扫盘评估结果。"""

    status: str  # "disabled" | "paused" | "throttled" | "max_positions" | "daily_loss_limit" | "kill_switch" | "insufficient_bars" | "already_evaluated" | "already_submitted" | "no_signal" | "invalid_geometry" | "submitted" | "rejected" | "error"
    strategy_name: str
    symbol: str
    exec_timeframe: str
    bar_ts: Optional[int] = None
    intent_id: Optional[str] = None
    direction: Optional[str] = None
    detail: Optional[str] = None


class _LiveStrategyContext:
    """满足 ``SOXLBaseStrategy.generate_entry`` 所需的只读上下文适配器。"""

    def __init__(self, symbol: str, equity: Decimal, precision: MarketPrecision) -> None:
        self._symbol = symbol
        self._equity = equity
        self.instrument = SimpleNamespace(symbol=symbol, precision=precision)
        self.broker = SimpleNamespace(_inst=lambda _sym: self.instrument)

    def equity(self) -> Decimal:
        return self._equity

    def position(self, _symbol: str) -> None:
        return None


class StrategyScanner:
    """周期性扫描策略信号并自动提交 ``TradeIntent`` 到 ``ExecutionRunner``。"""

    def __init__(
        self,
        config: StrategyScannerConfig,
        *,
        ohlcv_fn: Optional[Callable[[str, str, int], Any]] = None,
        balance_fn: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.config = config
        self.enabled: bool = bool(config.enabled)
        self._ohlcv_fn = ohlcv_fn
        self._balance_fn = balance_fn
        self._last_scan_ts_ms: Optional[int] = None
        self._last_eval_bar_ts: Optional[int] = None
        self._last_result: Optional[ScanResult] = None

        entry = _strategy_registry()[config.strategy_name]
        self.exec_timeframe: str = str(entry["exec_timeframe"])
        self._factory = entry["factory"]
        self._timeframes: Tuple[str, ...] = _STRATEGY_TIMEFRAMES.get(
            config.strategy_name, (self.exec_timeframe,)
        )

    @property
    def last_result(self) -> Optional[ScanResult]:
        return self._last_result

    @property
    def last_scan_ts_ms(self) -> Optional[int]:
        return self._last_scan_ts_ms

    @property
    def last_eval_bar_ts(self) -> Optional[int]:
        return self._last_eval_bar_ts

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def status_summary(self) -> Dict[str, Any]:
        last_scan_iso: Optional[str] = None
        if self._last_scan_ts_ms is not None:
            last_scan_iso = datetime.fromtimestamp(
                self._last_scan_ts_ms / 1000.0, tz=timezone.utc
            ).strftime("%Y-%m-%d %H:%M:%S UTC")
        return {
            "enabled": self.enabled,
            "strategy_name": self.config.strategy_name,
            "symbol": self.config.symbol,
            "exec_timeframe": self.exec_timeframe,
            "live": self.config.live,
            "last_scan_iso": last_scan_iso,
            "last_eval_bar_ts": self._last_eval_bar_ts,
            "last_status": self._last_result.status if self._last_result else None,
            "last_intent_id": self._last_result.intent_id if self._last_result else None,
        }

    def _make_intent_id(self, bar_ts: int) -> str:
        slug = _STRATEGY_SLUGS.get(self.config.strategy_name, "strat")
        return f"auto-{slug}-{self.exec_timeframe}-{bar_ts}"

    async def _fetch_ohlcv(self, runner: Any, tf: str) -> List[List[Any]]:
        if self._ohlcv_fn is not None:
            res = self._ohlcv_fn(self.config.symbol, tf, self.config.kline_limit)
            if inspect.isawaitable(res):
                res = await res
            return list(res or [])
        fetch_fn = getattr(runner.backend, "fetch_ohlcv", None)
        if not callable(fetch_fn):
            raise RuntimeError("当前执行后端不支持 fetch_ohlcv，无法运行自动策略扫盘")
        return list(
            await fetch_fn(
                self.config.symbol,
                timeframe=tf,
                limit=self.config.kline_limit,
            )
        )

    async def _resolve_equity(self, runner: Any) -> Decimal:
        _, quote_ccy = split_symbol(self.config.symbol)
        ccy = quote_ccy or "USDT"
        try:
            if self._balance_fn is not None:
                res = self._balance_fn(ccy)
                if inspect.isawaitable(res):
                    res = await res
                if res is not None:
                    val = Decimal(str(res))
                    if val > ZERO:
                        return val
            fetch_bal = getattr(runner.backend, "fetch_balance", None)
            if callable(fetch_bal):
                balances = await fetch_bal(ccy)
                if isinstance(balances, Mapping):
                    bal = balances.get(ccy) or balances.get(ccy.upper())
                    if bal is not None:
                        tot = getattr(bal, "total", None)
                        free = getattr(bal, "free", None)
                        chosen = tot if (tot is not None and tot > ZERO) else free
                        if chosen is not None and chosen > ZERO:
                            return Decimal(str(chosen))
        except Exception as exc:  # noqa: BLE001
            logger.debug("获取实时余额失败，回退默认值: %s", exc)
        return self.config.equity_fallback

    @staticmethod
    def _warm_prev_rsi(strategy: Any, feed: CausalMarketFeed, prev_bar: Bar, exec_tf: str) -> None:
        snap_prev = feed.snapshot_for_bar(prev_bar, exec_tf)
        if hasattr(strategy, "_prev_rsi_30m"):
            t30 = snap_prev.technicals("30m", groups=["momentum"])
            strategy._prev_rsi_30m = ((t30 or {}).get("momentum") or {}).get("rsi14")
        if hasattr(strategy, "_prev_rsi_1h"):
            t1 = snap_prev.technicals("1h", groups=["momentum"])
            strategy._prev_rsi_1h = ((t1 or {}).get("momentum") or {}).get("rsi14")
        if hasattr(strategy, "_prev_rsi_4h"):
            t4 = snap_prev.technicals("4h", groups=["momentum"])
            strategy._prev_rsi_4h = ((t4 or {}).get("momentum") or {}).get("rsi14")

    async def _resolve_maker_entry_price(
        self,
        runner: Any,
        *,
        direction: TradeDirection,
        signal_close: Decimal,
        precision: MarketPrecision,
    ) -> Decimal:
        entry_px = quantize_to_step(signal_close, precision.price_tick)
        fetch_ticker = getattr(getattr(runner, "backend", None), "fetch_ticker", None)
        if not callable(fetch_ticker):
            return entry_px
        try:
            ticker = await fetch_ticker(self.config.symbol)
        except Exception:  # noqa: BLE001
            return entry_px
        tick = precision.price_tick
        if direction == TradeDirection.LONG:
            ask = getattr(ticker, "ask", None)
            if ask is not None and ask > ZERO:
                maker_cap = quantize_to_step(ask - tick, tick)
                if maker_cap > ZERO:
                    entry_px = min(entry_px, maker_cap)
        else:
            bid = getattr(ticker, "bid", None)
            if bid is not None and bid > ZERO:
                maker_floor = quantize_to_step(bid + tick, tick)
                if maker_floor > ZERO:
                    entry_px = max(entry_px, maker_floor)
        return entry_px

    def _build_intent_from_plan(
        self,
        *,
        intent_id: str,
        plan: Any,
        entry_bar: Bar,
        precision: MarketPrecision,
        equity: Decimal,
        runner: Any,
        now_ms: int,
        entry_price_override: Optional[Decimal] = None,
    ) -> Optional[TradeIntent]:
        direction = TradeDirection.LONG if plan.side is Side.BUY else TradeDirection.SHORT
        raw_entry = entry_price_override if entry_price_override is not None else entry_bar.close
        entry_px = quantize_to_step(raw_entry, precision.price_tick)
        sl_px = quantize_to_step(plan.hard_sl, precision.price_tick)
        if entry_px <= ZERO or sl_px <= ZERO:
            return None
        if direction == TradeDirection.LONG and sl_px >= entry_px:
            return None
        if direction == TradeDirection.SHORT and sl_px <= entry_px:
            return None

        plan_lev = getattr(plan.sizing, "target_leverage", Decimal("1")) or Decimal("1")
        eff_lev = min(max(plan_lev, Decimal("1")), runner.policy.max_leverage)
        max_notional = quantize_to_step(equity * eff_lev, Decimal("0.01"))
        if max_notional <= ZERO:
            max_notional = Decimal("30.00")

        stop_dist_pct = abs(entry_px - sl_px) / entry_px
        risk_notional = (
            runner.policy.max_single_risk_quote / stop_dist_pct
            if stop_dist_pct > ZERO
            else max_notional
        )
        est_notional = min(max_notional, risk_notional)

        tps: List[TakeProfitTarget] = []
        tp1_frac = getattr(plan, "tp1_frac", ZERO) or ZERO
        tp1_raw = getattr(plan, "tp1_price", None)
        tp2_raw = getattr(plan, "tp2_price", None)

        def _valid_tp(px: Decimal) -> bool:
            if px <= ZERO:
                return False
            return px > entry_px if direction == TradeDirection.LONG else px < entry_px

        disable_split = equity < Decimal("50")
        if not disable_split and ZERO < tp1_frac < ONE:
            min_leg = precision.min_notional or Decimal("5")
            est_qty = floor_to_step(est_notional / entry_px, precision.amount_step)
            leg1_qty = floor_to_step(est_qty * tp1_frac, precision.amount_step)
            leg2_qty = est_qty - leg1_qty
            if (
                est_notional * tp1_frac < min_leg
                or est_notional * (ONE - tp1_frac) < min_leg
                or leg1_qty * entry_px < min_leg
                or leg2_qty * entry_px < min_leg
                or leg1_qty < precision.min_amount
                or leg2_qty < precision.min_amount
            ):
                disable_split = True

        if disable_split:
            single_raw = tp2_raw if tp2_raw is not None else tp1_raw
            if single_raw is not None:
                q_single = quantize_to_step(single_raw, precision.price_tick)
                if _valid_tp(q_single):
                    tps.append(TakeProfitTarget(price=q_single, ratio=ONE))
                elif tp2_raw is not None and tp1_raw is not None:
                    q_alt = quantize_to_step(tp1_raw, precision.price_tick)
                    if _valid_tp(q_alt):
                        tps.append(TakeProfitTarget(price=q_alt, ratio=ONE))
        elif tp1_raw is not None and ZERO < tp1_frac <= ONE:
            q_tp1 = quantize_to_step(tp1_raw, precision.price_tick)
            if _valid_tp(q_tp1):
                tps.append(TakeProfitTarget(price=q_tp1, ratio=tp1_frac))
                rem = ONE - tp1_frac
                if tp2_raw is not None and rem > ZERO:
                    q_tp2 = quantize_to_step(tp2_raw, precision.price_tick)
                    if _valid_tp(q_tp2):
                        tps.append(TakeProfitTarget(price=q_tp2, ratio=rem))
        elif tp2_raw is not None:
            q_tp2 = quantize_to_step(tp2_raw, precision.price_tick)
            if _valid_tp(q_tp2):
                tps.append(TakeProfitTarget(price=q_tp2, ratio=ONE))

        ttl_ms = self.config.entry_ttl_ms or TF_MS[self.exec_timeframe]
        reasons = ",".join(getattr(plan.sizing, "conviction_reasons", ()) or ())
        score = float(getattr(plan.sizing, "conviction_score", 0.0) or 0.0)
        thesis = f"[{self.config.strategy_name}] bar={entry_bar.ts} score={score:.2f} {reasons}".strip()

        return TradeIntent(
            intent_id=intent_id,
            exchange=self.config.exchange,
            symbol=self.config.symbol,
            market_type=self.config.market_type,
            direction=direction,
            execution_mode=ExecutionMode.BRACKET,
            entry_price=entry_px,
            stop_loss=sl_px,
            take_profits=tuple(tps),
            risk_budget_quote=runner.policy.max_single_risk_quote,
            max_notional_quote=max_notional,
            leverage=eff_lev,
            trailing_atr_mult=self.config.trailing_atr_mult,
            expires_at_ms=now_ms + ttl_ms,
            max_hold_ms=self.config.max_hold_ms,
            thesis=thesis,
            macro_regime=self.config.macro_regime,
            dry_run=not self.config.live,
        )

    async def scan_and_submit(
        self,
        runner: Any,
        *,
        now_ms: int,
        precision_by_symbol: Optional[Mapping[str, MarketPrecision]] = None,
        default_precision: Optional[MarketPrecision] = None,
    ) -> ScanResult:
        """执行一次节流扫盘，如有新信号则自动提交 ``TradeIntent``。"""
        base_kw = {
            "strategy_name": self.config.strategy_name,
            "symbol": self.config.symbol,
            "exec_timeframe": self.exec_timeframe,
        }

        def _finish(res: ScanResult) -> ScanResult:
            self._last_result = res
            return res

        if not self.enabled:
            return _finish(ScanResult(status="disabled", **base_kw))
        if getattr(runner, "paused", False):
            return _finish(ScanResult(status="paused", **base_kw))
        if getattr(runner.policy, "kill_switch", False):
            return _finish(ScanResult(status="kill_switch", **base_kw))

        if (
            self._last_scan_ts_ms is not None
            and (now_ms - self._last_scan_ts_ms) < int(self.config.scan_interval_sec * 1000)
        ):
            return ScanResult(status="throttled", **base_kw)

        non_term = runner.store.list_non_terminal_intents()
        if len(non_term) >= runner.policy.max_open_positions:
            self._last_scan_ts_ms = now_ms
            return _finish(ScanResult(status="max_positions", **base_kw))

        if runner.store.total_realized_pnl() <= -runner.policy.max_daily_loss_quote:
            self._last_scan_ts_ms = now_ms
            return _finish(ScanResult(status="daily_loss_limit", **base_kw))

        self._last_scan_ts_ms = now_ms

        bars_by_tf: Dict[str, List[Bar]] = {}
        for tf in self._timeframes:
            raw_rows = await self._fetch_ohlcv(runner, tf)
            bars_by_tf[tf] = bars_from_ohlcv_rows(
                raw_rows,
                symbol=self.config.symbol,
                timeframe=tf,
                now_ms=now_ms,
            )

        exec_bars = bars_by_tf.get(self.exec_timeframe, [])
        if len(exec_bars) < 2:
            return _finish(ScanResult(status="insufficient_bars", **base_kw))

        latest_bar = exec_bars[-1]
        prev_bar = exec_bars[-2]
        if self._last_eval_bar_ts == latest_bar.ts:
            return _finish(ScanResult(status="already_evaluated", bar_ts=latest_bar.ts, **base_kw))

        intent_id = self._make_intent_id(latest_bar.ts)
        if runner.store.get_intent(intent_id) is not None:
            self._last_eval_bar_ts = latest_bar.ts
            return _finish(
                ScanResult(
                    status="already_submitted",
                    bar_ts=latest_bar.ts,
                    intent_id=intent_id,
                    **base_kw,
                )
            )

        prec = (
            (precision_by_symbol or {}).get(self.config.symbol)
            or default_precision
            or MarketPrecision(
                amount_step=Decimal("0.01"),
                price_tick=Decimal("0.01"),
                min_notional=Decimal("5"),
                min_amount=Decimal("0.01"),
            )
        )
        equity = await self._resolve_equity(runner)

        feed = CausalMarketFeed(
            bars_by_tf=bars_by_tf,
            enable_derivatives=False,
            enable_funding=False,
        )
        factory_kwargs: Dict[str, Any] = {
            "symbol": self.config.symbol,
            "eval_start_ts": 0,
        }
        try:
            if "macro_regime" in inspect.signature(self._factory).parameters:
                factory_kwargs["macro_regime"] = self.config.macro_regime
        except (TypeError, ValueError):
            pass
        strategy = self._factory(feed, **factory_kwargs)
        self._warm_prev_rsi(strategy, feed, prev_bar, self.exec_timeframe)

        ctx = _LiveStrategyContext(self.config.symbol, equity, prec)
        snap = feed.snapshot_for_bar(latest_bar, self.exec_timeframe)
        plan = strategy.generate_entry(ctx, latest_bar, snap)
        self._last_eval_bar_ts = latest_bar.ts

        if plan is None:
            return _finish(ScanResult(status="no_signal", bar_ts=latest_bar.ts, **base_kw))

        direction = TradeDirection.LONG if plan.side is Side.BUY else TradeDirection.SHORT
        maker_entry = await self._resolve_maker_entry_price(
            runner,
            direction=direction,
            signal_close=latest_bar.close,
            precision=prec,
        )
        intent = self._build_intent_from_plan(
            intent_id=intent_id,
            plan=plan,
            entry_bar=latest_bar,
            precision=prec,
            equity=equity,
            runner=runner,
            now_ms=now_ms,
            entry_price_override=maker_entry,
        )
        if intent is None:
            return _finish(ScanResult(status="invalid_geometry", bar_ts=latest_bar.ts, **base_kw))

        rec = await runner.submit_intent(
            intent,
            precision=prec,
            reference_price=intent.entry_price,
            ts_ms=now_ms,
        )
        status = "rejected" if str(rec.status) == "rejected" else "submitted"
        return _finish(
            ScanResult(
                status=status,
                bar_ts=latest_bar.ts,
                intent_id=rec.intent_id,
                direction=str(intent.direction),
                detail=rec.reject_reason,
                **base_kw,
            )
        )
