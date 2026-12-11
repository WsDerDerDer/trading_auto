# -*- coding: utf-8 -*-
"""P0 执行层加固综合单测：

1. Binance Hedge Mode（双向持仓）全链路：
   - prepare_margin 校验 dualSidePosition=True 不再报错；
   - limit / stop_limit / stop_market / market 全部透传 positionSide 且禁传 reduceOnly；
   - ExecutionRunner(hedge_mode=True) + AdapterBackend + BinanceAdapter 端到端实测。
2. 轨道 3 滑点越界死挂封堵（连续 OOB 撤单 + 瞬时插针回落清零）与受控 IOC Taker Fallback。
3. StrategyScanner 收盘对齐短窗重试（防交易所整点落盘竞态）与同账号共享 OHLCV 缓存。
"""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from exbot.intent import ExecutionMode, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.live import runner_config_from_profile
from exbot.maker_executor import MakerEntryExecutor
from exbot.planner import PlannedOrder, build_execution_plan
from exbot.risk import AccountRiskPolicy
from exbot.runner import AdapterBackend, DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentStatus, IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exexec.accounts import AccountProfile
from exexec.exchanges.base import GridExchangeError, GridOrderRejected, Secrets
from exexec.exchanges.binance import BinanceAdapter
from exexec.models import (
    MarketPrecision,
    MarginMode,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Side,
)


def _soxl_precision() -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.01"),
        amount_step=Decimal("0.1"),
        min_amount=Decimal("0.1"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )


def _make_long_intent(
    intent_id: str = "intent-soxl-hedge-1",
    *,
    entry_price: Decimal = Decimal("30.00"),
    stop_loss: Decimal = Decimal("28.50"),
    tp_price: Decimal = Decimal("33.00"),
    direction: TradeDirection = TradeDirection.LONG,
    position_side: Optional[str] = None,
    dry_run: bool = False,
) -> TradeIntent:
    if direction == TradeDirection.SHORT:
        stop_loss = Decimal("31.50")
        tp_price = Decimal("27.00")
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol="SOXL/USDT:USDT",
        direction=direction,
        market_type=MarginMode.CROSS,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profits=(TakeProfitTarget(price=tp_price, ratio=Decimal("1")),),
        risk_budget_quote=Decimal("30"),
        max_notional_quote=Decimal("300"),
        leverage=Decimal("2"),
        strategy_id="BMOM_B2" if direction == TradeDirection.LONG else "BBSS_C1",
        position_side=position_side,
        dry_run=dry_run,
    )


class _MockCcxtBinance:
    """轻量 mock ccxt 实例，记录每一笔 create_order 的完整 params。"""

    def __init__(self, *, dual_side_position: bool = True) -> None:
        self.dual_side_position = dual_side_position
        self.markets = {
            "SOXL/USDT:USDT": {
                "symbol": "SOXL/USDT:USDT",
                "type": "swap",
                "linear": True,
                "contract": True,
                "contractSize": 1,
                "precision": {"price": 0.01, "amount": 0.1},
                "limits": {"amount": {"min": 0.1}, "cost": {"min": 5}},
            }
        }
        self.created_orders: List[Dict[str, Any]] = []
        self.margin_mode_calls: List[Any] = []
        self.leverage_calls: List[Any] = []
        self.position_mode_switches: List[Any] = []
        self._seq = 0
        self.logger = SimpleNamespace(handlers=[], filters=[], addFilter=lambda f: None)

    async def load_markets(self) -> Dict[str, Any]:
        return self.markets

    async def fetch_balance(self, params: Any = None) -> Dict[str, Any]:
        return {"USDT": {"free": 1000.0, "used": 0.0, "total": 1000.0}}

    def market(self, symbol: str) -> Dict[str, Any]:
        return self.markets[symbol]

    def price_to_precision(self, symbol: str, price: Any) -> str:
        return f"{Decimal(str(price)):.2f}"

    def amount_to_precision(self, symbol: str, amount: Any) -> str:
        return f"{Decimal(str(amount)):.1f}"

    async def fapiPrivateGetPositionSideDual(self, params: Any = None) -> Dict[str, Any]:
        return {"dualSidePosition": self.dual_side_position}

    async def set_position_mode(self, hedged: bool, symbol: Optional[str] = None) -> None:
        self.position_mode_switches.append((hedged, symbol))
        self.dual_side_position = bool(hedged)

    async def set_margin_mode(self, mode: str, symbol: str) -> None:
        self.margin_mode_calls.append((mode, symbol))

    async def set_leverage(self, leverage: int, symbol: str) -> None:
        self.leverage_calls.append((leverage, symbol))

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: str,
        price: Optional[str],
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        self._seq += 1
        rec = {
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": amount,
            "price": price,
            "params": dict(params),
        }
        self.created_orders.append(rec)
        return {
            "id": f"bn-{self._seq}",
            "clientOrderId": params.get("clientOrderId"),
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "price": float(price) if price is not None else float(params.get("stopPrice", 30.0)),
            "amount": float(amount),
            "filled": 0.0,
            "remaining": float(amount),
            "status": "open",
            "timestamp": 1_700_000_000_000,
        }

    async def close(self) -> None:
        return None


def _build_mock_binance_adapter(
    *, hedge_mode: bool, dual_side_position: bool, allow_switch: bool = False
) -> tuple[BinanceAdapter, _MockCcxtBinance]:
    mock_ccxt = _MockCcxtBinance(dual_side_position=dual_side_position)
    cfg = SimpleNamespace(
        name="binance",
        sandbox=False,
        symbol="SOXL/USDT:USDT",
        margin_mode=MarginMode.CROSS,
        leverage=2,
        hedge_mode=hedge_mode,
        allow_position_mode_switch=allow_switch,
    )
    secrets = Secrets(api_key="test_key_1234", secret="test_secret_5678", sandbox=False)
    adapter = BinanceAdapter(cfg, secrets, sandbox=False)  # type: ignore[arg-type]
    adapter._ex = mock_ccxt
    adapter._markets_loaded = True
    return adapter, mock_ccxt


@pytest.mark.asyncio
async def test_binance_adapter_hedge_mode_prepare_margin_and_all_order_types() -> None:
    """Hedge Mode 下 prepare_margin 放行 dualSidePosition=True，所有订单透传 positionSide 且禁传 reduceOnly。"""
    adapter, mock_ccxt = _build_mock_binance_adapter(
        hedge_mode=True, dual_side_position=True, allow_switch=False
    )
    await adapter.prepare_margin("SOXL/USDT:USDT", MarginMode.CROSS, 2)
    assert mock_ccxt.margin_mode_calls == [("cross", "SOXL/USDT:USDT")]
    assert mock_ccxt.leverage_calls == [(2, "SOXL/USDT:USDT")]

    # 1. Limit entry (LONG)
    await adapter.create_order(
        OrderRequest(
            symbol="SOXL/USDT:USDT",
            side=Side.BUY,
            qty=Decimal("5.0"),
            price=Decimal("30.00"),
            post_only=True,
            reduce_only=False,
            position_side="LONG",
            client_id="cid-entry-1",
        )
    )
    # 2. Limit TP (LONG exit, reduce_only=True must NOT emit reduceOnly in hedge mode)
    await adapter.create_order(
        OrderRequest(
            symbol="SOXL/USDT:USDT",
            side=Side.SELL,
            qty=Decimal("5.0"),
            price=Decimal("33.00"),
            post_only=False,
            reduce_only=True,
            position_side="LONG",
            client_id="cid-tp-1",
        )
    )
    # 3. Stop-Limit SL (LONG exit)
    await adapter.create_stop_limit_order(
        "SOXL/USDT:USDT",
        Side.SELL,
        Decimal("5.0"),
        Decimal("28.40"),
        Decimal("28.50"),
        reduce_only=True,
        client_id="cid-sl-1",
        position_side="LONG",
    )
    # 4. Stop-Market SL (SHORT exit)
    await adapter.create_stop_market_order(
        "SOXL/USDT:USDT",
        Side.BUY,
        Decimal("5.0"),
        Decimal("31.50"),
        reduce_only=True,
        client_id="cid-sm-1",
        position_side="SHORT",
    )
    # 5. Market close (SHORT exit)
    await adapter.create_market_order(
        "SOXL/USDT:USDT",
        Side.BUY,
        Decimal("5.0"),
        reduce_only=True,
        client_id="cid-mkt-1",
        position_side="SHORT",
    )

    assert len(mock_ccxt.created_orders) == 5
    expected_ps = ["LONG", "LONG", "LONG", "SHORT", "SHORT"]
    for rec, exp_ps in zip(mock_ccxt.created_orders, expected_ps):
        assert rec["params"].get("positionSide") == exp_ps
        assert "reduceOnly" not in rec["params"]


@pytest.mark.asyncio
async def test_binance_adapter_hedge_mode_rejects_oneway_when_switch_disallowed() -> None:
    """配置 hedge_mode=True 但交易所为单向持仓且禁止切换时，prepare_margin 明确报错拦截。"""
    adapter, _ = _build_mock_binance_adapter(
        hedge_mode=True, dual_side_position=False, allow_switch=False
    )
    with pytest.raises(GridExchangeError, match="双向持仓"):
        await adapter.prepare_margin("SOXL/USDT:USDT", MarginMode.CROSS, 2)


@pytest.mark.asyncio
async def test_runner_adapter_backend_hedge_mode_e2e_position_side() -> None:
    """ExecutionRunner(hedge_mode=True) + AdapterBackend + BinanceAdapter 端到端下单透传 positionSide。"""
    adapter, mock_ccxt = _build_mock_binance_adapter(
        hedge_mode=True, dual_side_position=True, allow_switch=False
    )
    backend = AdapterBackend(adapter)
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("100"),
        max_daily_loss_quote=Decimal("300"),
        max_open_positions=4,
        max_leverage=Decimal("3"),
        allow_live=True,
    )
    runner = ExecutionRunner(
        policy=policy,
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(confirm_live=True, shadow_mode=False),
        hedge_mode=True,
    )
    intent = _make_long_intent(
        intent_id="e2e-short-hedge",
        direction=TradeDirection.SHORT,
        position_side="SHORT",
    )
    rec = await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        equity_quote=Decimal("1000"),
        ts_ms=1_700_000_000_000,
    )
    assert rec.status == IntentStatus.ENTERING, f"rejected: {rec}"
    assert len(mock_ccxt.created_orders) == 1
    entry_params = mock_ccxt.created_orders[0]["params"]
    assert entry_params["positionSide"] == "SHORT"
    assert "reduceOnly" not in entry_params


@pytest.mark.asyncio
async def test_track3_consecutive_oob_cancels_toxic_ceiling_order_and_resets_on_pullback() -> None:
    """轨道 3 连续 3 轮超滑点自动撤单终结，但中间回落入界会清零计数不误杀。"""
    backend = DryRunBackend(fill_entries_immediately=False)
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("100"),
        max_daily_loss_quote=Decimal("300"),
        max_open_positions=4,
        max_leverage=Decimal("3"),
        allow_live=True,
    )
    runner = ExecutionRunner(
        policy=policy,
        store=IntentStore(":memory:"),
        backend=backend,
        config=RunnerConfig(
            confirm_live=True,
            shadow_mode=False,
            chase_enabled=True,
            chase_interval_sec=1.0,
            chase_max_slippage_pct=Decimal("0.005"),  # 50bp -> ceil=30.15
            chase_max_reprices=10,
            chase_max_oob_checks=3,
            chase_fallback_to_taker=False,
        ),
    )
    intent = _make_long_intent(intent_id="oob-ceiling-test", entry_price=Decimal("30.00"), dry_run=True)
    rec = await runner.submit_intent(
        intent,
        precision=_soxl_precision(),
        reference_price=Decimal("30.00"),
        equity_quote=Decimal("1000"),
        ts_ms=1_000_000,
    )
    assert rec.status == IntentStatus.ENTERING, f"rejected: {rec}"

    # 第 1 轮：盘口飙升至 30.60（超 50bp），单子先被追到天花板 30.15
    backend.set_price("SOXL/USDT:USDT", Decimal("30.60"))
    await runner._chase_entering_intents(
        now_ms=1_002_000,
        precision_by_symbol={"SOXL/USDT:USDT": _soxl_precision()},
    )
    # 第 2 轮（仍 OOB，已钉在 30.15 -> should_chase=False -> oob_seq=1）
    await runner._chase_entering_intents(
        now_ms=1_004_000,
        precision_by_symbol={"SOXL/USDT:USDT": _soxl_precision()},
    )
    assert runner._oob_counts.get(intent.intent_id) == 1
    assert runner.store.get_intent(intent.intent_id).status == IntentStatus.ENTERING

    # 第 3 轮（瞬时插针回落至 30.10，回归边界内 -> _oob_counts 清零，不误杀！）
    backend.set_price("SOXL/USDT:USDT", Decimal("30.10"))
    await runner._chase_entering_intents(
        now_ms=1_006_000,
        precision_by_symbol={"SOXL/USDT:USDT": _soxl_precision()},
    )
    assert runner._oob_counts.get(intent.intent_id, 0) == 0
    assert runner.store.get_intent(intent.intent_id).status == IntentStatus.ENTERING

    # 再次持续飞离至 30.80，连续 3 轮后自动撤单关闭
    backend.set_price("SOXL/USDT:USDT", Decimal("30.80"))
    for step in range(3):
        await runner._chase_entering_intents(
            now_ms=1_008_000 + step * 2_000,
            precision_by_symbol={"SOXL/USDT:USDT": _soxl_precision()},
        )
    final_rec = runner.store.get_intent(intent.intent_id)
    assert final_rec.status == IntentStatus.CLOSED
    assert final_rec.entry_order_ids == []
    assert intent.intent_id not in runner._oob_counts


@pytest.mark.asyncio
async def test_taker_fallback_enforces_ioc_time_in_force() -> None:
    """开启 chase_fallback_to_taker=True 且允许兜底时，兜底单强制使用 time_in_force='IOC'。"""
    placed_reqs: List[PlannedOrder] = []

    class _RejectPostOnlyBackend:
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            placed_reqs.append(order)
            if order.post_only:
                raise GridOrderRejected("binance", "create_order", "Post Only order will be rejected (-5022)", payload={"reason": "post_only"})
            return OrderResult(
                id="ioc-fill-1",
                client_id=order.client_id,
                symbol=order.symbol,
                side=order.side,
                price=order.price or Decimal("30.05"),
                amount=order.qty,
                filled=order.qty,
                remaining=Decimal("0"),
                status=OrderStatus.CLOSED,
                ts_ms=1_700_000_000_000,
            )

        async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
            return {"bid": Decimal("30.04"), "ask": Decimal("30.05"), "last": Decimal("30.05")}

    cfg = RunnerConfig(
        chase_enabled=True,
        chase_max_slippage_pct=Decimal("0.005"),
        chase_fallback_to_taker=True,
    )
    exec_helper = MakerEntryExecutor(_RejectPostOnlyBackend(), cfg)
    intent = _make_long_intent(intent_id="ioc-fb-test")
    plan = build_execution_plan(
        intent,
        SimpleNamespace(approved=True, suggested_qty=Decimal("5.0"), quantized_entry=Decimal("30.00"), quantized_stop_loss=Decimal("28.50"), effective_leverage=Decimal("2"), us_open_capped=False),  # type: ignore[arg-type]
        _soxl_precision(),
        hedge_mode=True,
    )
    outcome = await exec_helper.place_entry_order(
        plan.entry_orders[0],
        intent=intent,
        precision=_soxl_precision(),
        attempt_seq=1,
        allow_immediate_reprice=False,
        allow_taker_fallback=True,
    )
    assert outcome.fallback_taker is True
    assert placed_reqs[-1].post_only is False
    assert placed_reqs[-1].time_in_force == "IOC"
    assert placed_reqs[-1].position_side == "LONG"


@pytest.mark.asyncio
async def test_scanner_bar_close_retry_window_and_shared_ohlcv_cache() -> None:
    """收盘对齐短窗重试：交易所延迟落盘不漏扫；同账号共享 OHLCV 缓存消除重复 REST 请求。"""
    tf_30m = 1_800_000
    tf_1h = 3_600_000
    tf_4h = 14_400_000
    base_bucket = 1_700_002_800_000  # divisible by 30m? Let's align cleanly:
    base_bucket = (1_700_000_000_000 // tf_4h) * tf_4h  # aligned to 4h, 1h, and 30m

    def _gen_rows(tf_ms: int, end_open_ts: int, n: int = 80) -> List[List[Any]]:
        start = end_open_ts - (n - 1) * tf_ms
        return [
            [start + i * tf_ms, 30.0, 30.5, 29.5, 30.1, 1000.0]
            for i in range(n)
        ]

    state = {"has_new_30m": False, "fetch_calls": []}

    class _FakeBackend:
        async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 400) -> List[List[Any]]:
            state["fetch_calls"].append((symbol, timeframe))
            if timeframe == "30m":
                end_ts = base_bucket if state["has_new_30m"] else (base_bucket - tf_30m)
                return _gen_rows(tf_30m, end_ts)
            if timeframe == "1h":
                return _gen_rows(tf_1h, base_bucket - tf_1h)
            return _gen_rows(tf_4h, base_bucket - tf_4h)

        async def fetch_balance(self, ccy: Optional[str] = None) -> Dict[str, Any]:
            return {}

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("100"),
        max_daily_loss_quote=Decimal("300"),
        max_open_positions=4,
        max_leverage=Decimal("3"),
        allow_live=False,
    )
    runner = ExecutionRunner(
        policy=policy,
        store=IntentStore(":memory:"),
        backend=_FakeBackend(),  # type: ignore[arg-type]
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
    )

    shared_cache: Dict[Any, Any] = {}
    sc_bbss = StrategyScanner(
        StrategyScannerConfig(
            strategy_id="BBSS_C1",
            strategy_name="BBSS_C1_4hEMA50_Gate",
            symbol="SOXL/USDT:USDT",
            scan_interval_sec=60.0,
            bar_close_align_enabled=True,
            bar_close_delay_sec=2.0,
            bar_close_retry_sec=2.0,
            bar_close_max_retries=5,
        ),
        ohlcv_cache=shared_cache,
    )

    # 1. 启动首次扫盘（在 base_bucket + 10s，此时最新已收盘 30m 为 base_bucket - 30m）
    r0 = await sc_bbss.scan_and_submit(runner, now_ms=base_bucket + 10_000, default_precision=_soxl_precision())
    assert r0.status in ("no_signal", "submitted", "invalid_geometry", "rejected")
    assert sc_bbss._last_eval_bar_ts == base_bucket - tf_30m

    # 2. 下一个 30m 整点后仅 +0.5s（未到 +2s delay）-> throttled，不打 REST
    next_close = base_bucket + tf_30m
    calls_before = len(state["fetch_calls"])
    r1 = await sc_bbss.scan_and_submit(runner, now_ms=next_close + 500, default_precision=_soxl_precision())
    assert r1.status == "throttled"
    assert len(state["fetch_calls"]) == calls_before

    # 3. 整点后 +2.5s：唤醒重试，但交易所尚未落盘（仍返回旧 bar）-> already_evaluated，但不锁死！
    r2 = await sc_bbss.scan_and_submit(runner, now_ms=next_close + 2_500, default_precision=_soxl_precision())
    assert r2.status == "already_evaluated"
    assert len(state["fetch_calls"]) > calls_before

    # 4. 整点后 +5.0s：交易所新 bar 落盘 -> 自动重试成功并更新 _last_eval_bar_ts
    state["has_new_30m"] = True
    r3 = await sc_bbss.scan_and_submit(runner, now_ms=next_close + 5_000, default_precision=_soxl_precision())
    assert r3.status in ("no_signal", "submitted", "invalid_geometry", "rejected")
    assert sc_bbss._last_eval_bar_ts == base_bucket

    # 5. 同一 30m 周期内 +10s 再次轮询 -> 已评估最新 bar，直接 throttled 零 REST
    calls_after_eval = len(state["fetch_calls"])
    r4 = await sc_bbss.scan_and_submit(runner, now_ms=next_close + 10_000, default_precision=_soxl_precision())
    assert r4.status == "throttled"
    assert len(state["fetch_calls"]) == calls_after_eval

    # 6. 同账号第二个策略（RBOT）在同一窗口扫盘，共享 cache 命中 4h（不重复打 REST）
    sc_rbot = StrategyScanner(
        StrategyScannerConfig(
            strategy_id="RBOT",
            strategy_name="Regime_Breakout_OI_Trend",
            symbol="SOXL/USDT:USDT",
            scan_interval_sec=60.0,
        ),
        ohlcv_cache=shared_cache,
    )
    calls_before_rbot = list(state["fetch_calls"])
    await sc_rbot.scan_and_submit(runner, now_ms=next_close + 10_000, default_precision=_soxl_precision())
    new_calls = state["fetch_calls"][len(calls_before_rbot):]
    # 4h 与 30m 均已命中共享缓存，RBOT 只需补拉 1h（若 1h 也已缓存则 0 次重复）
    assert ("SOXL/USDT:USDT", "4h") not in new_calls


def test_runner_config_from_profile_parses_chase_max_oob_checks() -> None:
    profile = AccountProfile(
        account_id="bn_sub_trackc",
        exchange="binance",
        environment="sandbox",
        runner={
            "shadow_mode": False,
            "chase_max_oob_checks": 4,
            "chase_fallback_to_taker": True,
        },
    )
    cfg = runner_config_from_profile(profile)
    assert cfg.chase_max_oob_checks == 4
    assert cfg.chase_fallback_to_taker is True
