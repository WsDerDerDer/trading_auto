# -*- coding: utf-8 -*-
"""Wave 3 Track 1 单元测试：EX Adapters + Planner 5 项 P2 加固验证。

覆盖：
1. AUD-EX-P2-01: ``format_decimal`` 定点十进制格式化 + Binance/OKX 全路径序列化消除科学计数法；
2. AUD-EX-P2-02: ``BinanceAdapter.fetch_order`` 可配置 ``retry_algo_delay``（撤单短延迟）+ ``fetch_open_orders`` 母子单去重；
3. AUD-EX-P2-03: ``planner._split_qty`` 余数量化、TP 跳档按权重重分配、SL 数量显式 ``floor_to_step``；
4. AUD-EX-P2-04: ``OrderStatus.from_ccxt`` 补齐 ``canceling``/``cancelling``/``ok``/``live``/``active`` + Binance 空仓 ``Position.side`` 禁用 ``both``；
5. AUD-EX-P2-05: 非普通限价开仓路径 ``min_notional`` 预检（``reduce_only``/``closePosition`` 放行）+ OKX ``_ORDER_NOT_FOUND_CODES`` 补齐。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest

from exbot.intent import ExecutionMode, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.planner import _build_sl_order, _build_tp_orders, _split_qty, build_execution_plan
from exbot.risk import RiskCheckResult
from exexec.exchanges.base import GridOrderNotFoundError, GridOrderRejected, Secrets
from exexec.exchanges.binance import BinanceAdapter
from exexec.exchanges.common import format_decimal
from exexec.exchanges.okx import _ORDER_NOT_FOUND_CODES, OkxAdapter
from exexec.models import (
    ZERO,
    MarginMode,
    MarketPrecision,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Side,
)

D = Decimal


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


class OrderNotFound(Exception):
    pass


class _FakeCcxtClient:
    precisionMode = 4  # TICK_SIZE

    def __init__(
        self,
        markets: Dict[str, Dict[str, Any]],
        *,
        ticker_last: Optional[str] = None,
    ) -> None:
        self.markets = dict(markets)
        self.create_calls: List[Dict[str, Any]] = []
        self.fetch_order_calls: List[Dict[str, Any]] = []
        self.cancel_calls: List[Dict[str, Any]] = []
        self.ticker_calls: List[str] = []
        self.open_orders_regular: List[Dict[str, Any]] = []
        self.open_orders_algo: List[Dict[str, Any]] = []
        self.positions_payload: List[Dict[str, Any]] = []
        self.fetch_order_handler: Any = None
        self.cancel_order_handler: Any = None
        self.ticker_last = ticker_last
        self.last_response_headers: Dict[str, str] = {}

    async def load_markets(self) -> Dict[str, Dict[str, Any]]:
        return self.markets

    def market(self, symbol: str) -> Dict[str, Any]:
        return self.markets[symbol]

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        self.ticker_calls.append(symbol)
        return {
            "symbol": symbol,
            "last": self.ticker_last,
            "bid": self.ticker_last,
            "ask": self.ticker_last,
            "timestamp": 1700000000000,
        }

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: Any,
        price: Any = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rec = {
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": amount,
            "price": price,
            "params": dict(params or {}),
        }
        self.create_calls.append(rec)
        return {
            "id": f"ord_{len(self.create_calls)}",
            "clientOrderId": (params or {}).get("clientOrderId"),
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "status": "open",
            "price": price,
            "amount": amount,
            "filled": "0",
            "remaining": amount,
            "timestamp": 1700000000000,
        }

    async def fetch_order(
        self,
        order_id: Optional[str],
        symbol: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.fetch_order_calls.append(
            {"id": order_id, "symbol": symbol, "params": dict(params or {})}
        )
        if callable(self.fetch_order_handler):
            return await self.fetch_order_handler(order_id, symbol, params or {})
        raise OrderNotFound("-2013 Order does not exist")

    async def cancel_order(
        self,
        order_id: str,
        symbol: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.cancel_calls.append(
            {"id": order_id, "symbol": symbol, "params": dict(params or {})}
        )
        if callable(self.cancel_order_handler):
            return await self.cancel_order_handler(order_id, symbol, params or {})
        raise OrderNotFound("-2011 Unknown order sent")

    async def fetch_open_orders(
        self,
        symbol: str,
        since: Any = None,
        limit: Any = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if (params or {}).get("trigger"):
            return list(self.open_orders_algo)
        return list(self.open_orders_regular)

    async def fetch_positions(self, symbols: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        return list(self.positions_payload)

    async def close(self) -> None:
        return None


def _make_binance_adapter(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: _FakeCcxtClient,
    *,
    symbol: str = "BTC/USDT:USDT",
    margin_mode: str = "cross",
    retry_algo_delay: Optional[float] = None,
    cancel_retry_algo_delay: Optional[float] = None,
) -> BinanceAdapter:
    cfg = SimpleNamespace(
        name="binance",
        symbol=symbol,
        margin_mode=margin_mode,
        leverage=5,
        hedge_mode=False,
        strict_precision=True,
        retry_algo_delay=retry_algo_delay,
        cancel_retry_algo_delay=cancel_retry_algo_delay,
    )
    monkeypatch.setattr(
        BinanceAdapter,
        "_new_client",
        staticmethod(lambda _config: (fake_client, False)),
    )
    adapter = BinanceAdapter(cfg, Secrets(api_key="test_api_key", secret="test_secret_key"), sandbox=False)
    _run(adapter.load_markets())
    return adapter


def _make_okx_adapter(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: _FakeCcxtClient,
    *,
    symbol: str = "BTC/USDT:USDT",
    margin_mode: str = "cross",
) -> OkxAdapter:
    cfg = SimpleNamespace(
        name="okx",
        symbol=symbol,
        margin_mode=margin_mode,
        leverage=5,
        hedge_mode=False,
        strict_precision=True,
    )
    monkeypatch.setattr(
        OkxAdapter,
        "_new_client",
        staticmethod(lambda _config: (fake_client, False)),
    )
    adapter = OkxAdapter(cfg, Secrets(api_key="test_api_key", secret="test_secret_key", password="test_password"), sandbox=False)
    _run(adapter.load_markets())
    return adapter


# =========================================================================== #
# 1. AUD-EX-P2-01: format_decimal & Binance/OKX order serialization
# =========================================================================== #

class TestAudExP201FormatDecimal:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            (D("1E-7"), "0.0000001"),
            (D("1e-8"), "0.00000001"),
            (D("2.5E-7"), "0.00000025"),
            (D("0"), "0"),
            (D("-0"), "0"),
            (D("0.0000"), "0"),
            (D("-0.0000000"), "0"),
            (D("0E-8"), "0"),
            (D("1.0000"), "1"),
            (D("100.00"), "100"),
            (D("1E+5"), "100000"),
            (D("123.4500"), "123.45"),
            (D("-0.0000001"), "-0.0000001"),
            (D("-100.00"), "-100"),
        ],
    )
    def test_format_decimal_edge_cases(self, raw: Decimal, expected: str) -> None:
        out = format_decimal(raw)
        assert out == expected
        assert "e" not in out.lower()

    def test_format_decimal_rejects_non_finite(self) -> None:
        with pytest.raises(ValueError):
            format_decimal(D("NaN"))
        with pytest.raises(ValueError):
            format_decimal(D("Infinity"))

    def test_binance_all_order_paths_avoid_scientific_notation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sym = "PEPE/USDT:USDT"
        client = _FakeCcxtClient(
            {
                sym: {
                    "id": "PEPEUSDT",
                    "symbol": sym,
                    "contract": True,
                    "swap": True,
                    "precision": {"amount": "1E-7", "price": "1E-7"},
                    "limits": {"amount": {"min": "1E-7"}, "cost": {"min": None}},
                    "contractSize": "1",
                }
            }
        )
        adapter = _make_binance_adapter(monkeypatch, client, symbol=sym)

        _run(
            adapter.create_order(
                OrderRequest(
                    symbol=sym,
                    side=Side.BUY,
                    qty=D("1E-7"),
                    price=D("1E-7"),
                    post_only=False,
                    client_id="testlimit1e7",
                )
            )
        )
        _run(
            adapter.create_stop_market_order(
                sym, Side.SELL, D("1E-7"), D("1E-7"), reduce_only=True,
                client_id="testsm1e7",
            )
        )
        _run(
            adapter.create_stop_limit_order(
                sym, Side.SELL, D("1E-7"), D("1E-7"), D("2E-7"), reduce_only=True,
                client_id="testsl1e7",
            )
        )
        _run(adapter.create_market_order(sym, Side.SELL, D("1E-7"), reduce_only=True, client_id="testmkt1e7"))

        assert len(client.create_calls) == 4
        # Limit order
        assert client.create_calls[0]["amount"] == "0.0000001"
        assert client.create_calls[0]["price"] == "0.0000001"
        # Stop-Market order
        assert client.create_calls[1]["amount"] == "0.0000001"
        assert client.create_calls[1]["params"]["stopPrice"] == "0.0000001"
        # Stop-Limit order
        assert client.create_calls[2]["amount"] == "0.0000001"
        assert client.create_calls[2]["price"] == "0.0000001"
        assert client.create_calls[2]["params"]["stopPrice"] == "0.0000002"
        # Market order
        assert client.create_calls[3]["amount"] == "0.0000001"

    def test_okx_all_order_paths_avoid_scientific_notation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sym = "PEPE/USDT:USDT"
        client = _FakeCcxtClient(
            {
                sym: {
                    "id": "PEPE-USDT-SWAP",
                    "symbol": sym,
                    "contract": True,
                    "swap": True,
                    "precision": {"amount": "1E-7", "price": "1E-7"},
                    "limits": {"amount": {"min": "1E-7"}, "cost": {"min": None}},
                    "contractSize": "1",
                }
            }
        )
        adapter = _make_okx_adapter(monkeypatch, client, symbol=sym)

        _run(
            adapter.create_order(
                OrderRequest(
                    symbol=sym,
                    side=Side.BUY,
                    qty=D("1E-7"),
                    price=D("1E-7"),
                    post_only=False,
                    client_id="testlimit1e7",
                )
            )
        )
        _run(
            adapter.create_stop_market_order(
                sym, Side.SELL, D("1E-7"), D("1E-7"), reduce_only=True,
                client_id="testsm1e7",
            )
        )
        _run(
            adapter.create_stop_market_order(
                sym, Side.BUY, D("1E-7"), D("2E-7"), reduce_only=False,
                client_id="testsm1e7buy",
            )
        )
        _run(
            adapter.create_stop_limit_order(
                sym, Side.SELL, D("1E-7"), D("1E-7"), D("2E-7"), reduce_only=True,
                client_id="testsl1e7",
            )
        )
        _run(
            adapter.create_stop_limit_order(
                sym, Side.BUY, D("1E-7"), D("1E-7"), D("2E-7"), reduce_only=False,
                client_id="testsl1e7buy",
            )
        )
        _run(adapter.create_market_order(sym, Side.SELL, D("1E-7"), reduce_only=True, client_id="testmkt1e7"))

        assert len(client.create_calls) == 6
        assert client.create_calls[0]["amount"] == "0.0000001"
        assert client.create_calls[0]["price"] == "0.0000001"
        assert client.create_calls[1]["params"]["stopLossPrice"] == "0.0000001"
        assert client.create_calls[1]["amount"] == "0.0000001"
        assert client.create_calls[2]["params"]["triggerPrice"] == "0.0000002"
        assert client.create_calls[3]["params"]["stopLossPrice"] == "0.0000002"
        assert client.create_calls[3]["params"]["slOrdPx"] == "0.0000001"
        assert client.create_calls[3]["price"] == "0.0000001"
        assert client.create_calls[4]["params"]["triggerPrice"] == "0.0000002"
        assert client.create_calls[5]["amount"] == "0.0000001"


# =========================================================================== #
# 2. AUD-EX-P2-02: Binance retry_algo_delay + fetch_open_orders dedup
# =========================================================================== #

class TestAudExP202BinanceRetryAndDedup:
    def test_fetch_order_configurable_retry_algo_delay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sym = "BTC/USDT:USDT"
        client = _FakeCcxtClient(
            {
                sym: {
                    "id": "BTCUSDT",
                    "symbol": sym,
                    "contract": True,
                    "swap": True,
                    "precision": {"amount": "0.001", "price": "0.1"},
                    "limits": {"amount": {"min": "0.001"}, "cost": {"min": "5"}},
                    "contractSize": "1",
                }
            }
        )
        attempts = {"count": 0}

        async def _handler(order_id: str, symbol: str, params: Dict[str, Any]) -> Dict[str, Any]:
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise OrderNotFound("-2013 Order does not exist")
            return {
                "id": order_id,
                "symbol": symbol,
                "side": "sell",
                "status": "open",
                "amount": "0.1",
                "filled": "0",
                "remaining": "0.1",
            }

        client.fetch_order_handler = _handler
        sleep_calls: List[float] = []

        async def _fake_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        monkeypatch.setattr("exexec.exchanges.binance.asyncio.sleep", _fake_sleep)

        adapter = _make_binance_adapter(monkeypatch, client, symbol=sym, retry_algo_delay=0.25)
        assert adapter.retry_algo_delay == pytest.approx(0.25)

        # Uses instance default (0.25)
        res = _run(adapter.fetch_order("algo1", sym))
        assert res.id == "algo1"
        assert sleep_calls == [pytest.approx(0.25)]

        # Explicit override on fetch_order
        attempts["count"] = 0
        sleep_calls.clear()
        _run(adapter.fetch_order("algo2", sym, retry_algo_delay=0.05))
        assert sleep_calls == [pytest.approx(0.05)]

        # Zero delay skips sleep completely
        attempts["count"] = 0
        sleep_calls.clear()
        _run(adapter.fetch_order("algo3", sym, retry_algo_delay=0.0))
        assert sleep_calls == []

    def test_cancel_order_uses_shorter_retry_algo_delay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sym = "BTC/USDT:USDT"
        client = _FakeCcxtClient(
            {
                sym: {
                    "id": "BTCUSDT",
                    "symbol": sym,
                    "contract": True,
                    "swap": True,
                    "precision": {"amount": "0.001", "price": "0.1"},
                    "limits": {"amount": {"min": "0.001"}, "cost": {"min": "5"}},
                    "contractSize": "1",
                }
            }
        )
        sleep_calls: List[float] = []

        async def _fake_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        monkeypatch.setattr("exexec.exchanges.binance.asyncio.sleep", _fake_sleep)

        adapter = _make_binance_adapter(monkeypatch, client, symbol=sym)
        assert adapter.retry_algo_delay == pytest.approx(0.5)

        with pytest.raises(GridOrderNotFoundError):
            _run(adapter.cancel_order("missing_ord", sym))

        # cancel_order internal re-query should use shorter 0.15s delay instead of 0.5s
        assert sleep_calls == [pytest.approx(0.15)]

    def test_fetch_open_orders_dedups_parent_algo_and_child_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sym = "BTC/USDT:USDT"
        client = _FakeCcxtClient(
            {
                sym: {
                    "id": "BTCUSDT",
                    "symbol": sym,
                    "contract": True,
                    "swap": True,
                    "precision": {"amount": "0.001", "price": "0.1"},
                    "limits": {"amount": {"min": "0.001"}, "cost": {"min": "5"}},
                    "contractSize": "1",
                }
            }
        )
        client.open_orders_regular = [
            {
                "id": "99001",
                "clientOrderId": "cid_child_1",
                "symbol": sym,
                "side": "sell",
                "status": "open",
                "price": "50000",
                "amount": "0.1",
                "filled": "0",
                "remaining": "0.1",
            },
            {
                "id": "99002",
                "clientOrderId": "cid_shared_2",
                "symbol": sym,
                "side": "sell",
                "status": "open",
                "price": "51000",
                "amount": "0.2",
                "filled": "0",
                "remaining": "0.2",
            },
        ]
        client.open_orders_algo = [
            # Duplicate of 99001 via actualOrderId
            {
                "id": "algo_555",
                "symbol": sym,
                "side": "sell",
                "status": "open",
                "price": "50000",
                "amount": "0.1",
                "filled": "0",
                "remaining": "0.1",
                "info": {
                    "algoId": "algo_555",
                    "actualOrderId": "99001",
                    "algoStatus": "TRIGGERED",
                },
            },
            # Duplicate of 99002 via clientAlgoId matching clientOrderId
            {
                "id": "algo_666",
                "symbol": sym,
                "side": "sell",
                "status": "open",
                "price": "51000",
                "amount": "0.2",
                "filled": "0",
                "remaining": "0.2",
                "info": {
                    "algoId": "algo_666",
                    "clientAlgoId": "cid_shared_2",
                    "algoStatus": "NEW",
                },
            },
            # Distinct active Algo order (actualOrderId == "0") -> must be kept
            {
                "id": "algo_777",
                "symbol": sym,
                "side": "sell",
                "status": "open",
                "price": "48000",
                "amount": "0.3",
                "filled": "0",
                "remaining": "0.3",
                "info": {
                    "algoId": "algo_777",
                    "clientAlgoId": "cid_unique_3",
                    "actualOrderId": "0",
                    "algoStatus": "NEW",
                },
            },
        ]
        adapter = _make_binance_adapter(monkeypatch, client, symbol=sym)
        orders = _run(adapter.fetch_open_orders(sym))
        ids = [o.id for o in orders]
        assert ids == ["99001", "99002", "algo_777"]


# =========================================================================== #
# 3. AUD-EX-P2-03: planner._split_qty, TP reallocation, SL floor_to_step
# =========================================================================== #

class TestAudExP203PlannerQuantization:
    def test_split_qty_quantizes_remainder_to_step(self) -> None:
        step = D("0.01")
        slices = _split_qty(D("1.0055"), 3, step)
        assert slices == [D("0.33"), D("0.33"), D("0.34")]
        assert all(s % step == ZERO for s in slices)
        assert sum(slices, ZERO) <= D("1.0055")

        # n == 1 also quantizes
        assert _split_qty(D("1.0055"), 1, step) == [D("1.00")]
        # total_qty < step returns empty
        assert _split_qty(D("0.005"), 3, step) == []

    def test_tp_skip_redistributes_proportionally_instead_of_dumping_to_last(self) -> None:
        intent = TradeIntent(
            intent_id="tp_realloc_01",
            exchange="binance",
            symbol="BTC/USDT:USDT",
            market_type=MarginMode.CROSS,
            direction=TradeDirection.LONG,
            execution_mode=ExecutionMode.BRACKET,
            stop_loss=D("48000"),
            risk_budget_quote=D("100"),
            max_notional_quote=D("5000"),
            entry_price=D("50000"),
            take_profits=(
                TakeProfitTarget(price=D("51000"), ratio=D("0.15")),
                TakeProfitTarget(price=D("52000"), ratio=D("0.15")),
                TakeProfitTarget(price=D("53000"), ratio=D("0.50")),
                TakeProfitTarget(price=D("54000"), ratio=D("0.20")),
            ),
        )
        precision = MarketPrecision(
            amount_step=D("0.01"),
            price_tick=D("0.1"),
            min_notional=D("5"),
            min_amount=D("0.01"),
        )
        # total_qty=0.05: tiers 0 & 1 (0.15 each -> 0.0075) are below min_amount=0.01.
        # Remaining feasible tiers 2 (weight 0.50) and 3 (weight 0.20) must split 0.05
        # proportionally (5/7 -> 0.04, 2/7 -> 0.01) instead of dumping 0.03 onto tier 3.
        tps = _build_tp_orders(intent, D("0.05"), precision)
        assert len(tps) == 2
        assert tps[0].price == D("53000.0")
        assert tps[1].price == D("54000.0")
        assert tps[0].qty == D("0.04")
        assert tps[1].qty == D("0.01")
        assert sum((o.qty for o in tps), ZERO) <= D("0.05")
        assert all(o.qty >= precision.min_amount and o.qty % precision.amount_step == ZERO for o in tps)

    def test_tp_all_tiers_below_min_collapses_to_single_compliant_tier(self) -> None:
        intent = TradeIntent(
            intent_id="tp_collapse_01",
            exchange="binance",
            symbol="BTC/USDT:USDT",
            market_type=MarginMode.CROSS,
            direction=TradeDirection.LONG,
            execution_mode=ExecutionMode.BRACKET,
            stop_loss=D("48000"),
            risk_budget_quote=D("100"),
            max_notional_quote=D("5000"),
            entry_price=D("50000"),
            take_profits=(
                TakeProfitTarget(price=D("52000"), ratio=D("0.5")),
                TakeProfitTarget(price=D("54000"), ratio=D("0.5")),
            ),
        )
        precision = MarketPrecision(
            amount_step=D("0.01"),
            price_tick=D("0.1"),
            min_notional=D("5"),
            min_amount=D("0.01"),
        )
        tps = _build_tp_orders(intent, D("0.01"), precision)
        assert len(tps) == 1
        assert tps[0].qty == D("0.01")
        assert sum((o.qty for o in tps), ZERO) <= D("0.01")

    def test_build_execution_plan_sl_and_tp_explicitly_floor_to_step(self) -> None:
        intent = TradeIntent(
            intent_id="plan_sl_floor_01",
            exchange="binance",
            symbol="ETH/USDT:USDT",
            market_type=MarginMode.CROSS,
            direction=TradeDirection.LONG,
            execution_mode=ExecutionMode.BRACKET,
            stop_loss=D("2900"),
            risk_budget_quote=D("100"),
            max_notional_quote=D("5000"),
            entry_price=D("3000"),
            take_profits=(
                TakeProfitTarget(price=D("3100"), ratio=D("0.15")),
                TakeProfitTarget(price=D("3200"), ratio=D("0.55")),
                TakeProfitTarget(price=D("3300"), ratio=D("0.30")),
            ),
        )
        precision = MarketPrecision(
            amount_step=D("0.01"),
            price_tick=D("0.01"),
            min_notional=D("5"),
            min_amount=D("0.01"),
        )
        risk_res = RiskCheckResult(
            approved=True,
            effective_leverage=D("3"),
            suggested_qty=D("0.0599"),  # non-step-multiple
            quantized_entry=D("3000.00"),
            quantized_stop_loss=D("2900.00"),
        )
        plan = build_execution_plan(intent, risk_res, precision)
        # SL qty must be floored to 0.05, NOT 0.0599
        assert plan.stop_loss_order.qty == D("0.05")
        assert plan.stop_loss_order.qty % precision.amount_step == ZERO
        assert plan.stop_loss_order.qty <= risk_res.suggested_qty

        # TP total strictly <= 0.05 and all multiples of step
        tp_sum = sum((o.qty for o in plan.take_profit_orders), ZERO)
        assert tp_sum == D("0.05")
        assert all(o.qty % precision.amount_step == ZERO for o in plan.take_profit_orders)
        # Tier 0 (0.15 * 0.05 = 0.0075 < 0.01) skipped; tier 1 (0.55) > tier 2 (0.30)
        assert len(plan.take_profit_orders) == 2
        assert plan.take_profit_orders[0].qty >= plan.take_profit_orders[1].qty

        # _build_sl_order also floors to step
        sl = _build_sl_order(intent, D("1.2399"), D("2900"), precision)
        assert sl.qty == D("1.23")


# =========================================================================== #
# 4. AUD-EX-P2-04: OrderStatus.from_ccxt + Binance flat Position.side
# =========================================================================== #

class TestAudExP204StatusAndPositionSide:
    @pytest.mark.parametrize(
        "raw_status,expected",
        [
            ("canceling", OrderStatus.OPEN),
            ("cancelling", OrderStatus.OPEN),
            ("CANCELING", OrderStatus.OPEN),
            ("CANCELLING", OrderStatus.OPEN),
            ("pending_cancel", OrderStatus.OPEN),
            ("pending", OrderStatus.OPEN),
            ("ok", OrderStatus.OPEN),
            ("OK", OrderStatus.OPEN),
            ("live", OrderStatus.OPEN),
            ("active", OrderStatus.OPEN),
            ("ACTIVE", OrderStatus.OPEN),
            ("partially_filled", OrderStatus.OPEN),
            ("partially-filled", OrderStatus.OPEN),
            ("canceled", OrderStatus.CANCELED),
            ("cancelled", OrderStatus.CANCELED),
            ("mmp_canceled", OrderStatus.CANCELED),
            ("filled", OrderStatus.CLOSED),
            ("expired_in_match", OrderStatus.EXPIRED),
            (None, OrderStatus.UNKNOWN),
        ],
    )
    def test_order_status_from_ccxt_mappings(
        self, raw_status: Optional[str], expected: OrderStatus
    ) -> None:
        status = OrderStatus.from_ccxt(raw_status)
        assert status is expected
        if raw_status in ("canceling", "cancelling", "pending_cancel", "ok", "live", "active"):
            res = OrderResult(
                id="1",
                client_id=None,
                status=status,
                side=Side.BUY,
                price=D("100"),
                amount=D("1"),
                filled=ZERO,
                remaining=D("1"),
            )
            assert res.is_terminal is False

    def test_binance_fetch_positions_flat_never_returns_both(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sym = "BTC/USDT:USDT"
        client = _FakeCcxtClient(
            {
                sym: {
                    "id": "BTCUSDT",
                    "symbol": sym,
                    "contract": True,
                    "swap": True,
                    "precision": {"amount": "0.001", "price": "0.1"},
                    "limits": {"amount": {"min": "0.001"}, "cost": {"min": "5"}},
                    "contractSize": "1",
                }
            }
        )
        client.positions_payload = [
            # Flat one-way position: side=None, info.positionSide="BOTH", contracts=0 -> "net"
            {
                "symbol": sym,
                "side": None,
                "contracts": "0",
                "contractSize": "1",
                "info": {"positionSide": "BOTH", "positionAmt": "0"},
            },
            # Flat hedge-mode LONG slot -> "long"
            {
                "symbol": sym,
                "side": None,
                "contracts": "0",
                "contractSize": "1",
                "info": {"positionSide": "LONG", "positionAmt": "0"},
            },
            # Non-zero one-way SHORT position with side=None, positionSide="BOTH" -> "short"
            {
                "symbol": sym,
                "side": None,
                "contracts": "0.5",
                "contractSize": "1",
                "info": {"positionSide": "BOTH", "positionAmt": "-0.5"},
            },
        ]
        adapter = _make_binance_adapter(monkeypatch, client, symbol=sym)
        positions = _run(adapter.fetch_positions(sym))
        assert [p.side for p in positions] == ["net", "long", "short"]
        assert all(p.side in ("long", "short", "net") for p in positions)

        # Position model itself also normalizes "BOTH" -> "net"
        p = Position(symbol=sym, side="BOTH", contracts=ZERO)
        assert p.side == "net"


# =========================================================================== #
# 5. AUD-EX-P2-05: min_notional precheck on non-limit open + OKX codes
# =========================================================================== #

class TestAudExP205MinNotionalAndOkxCodes:
    def test_binance_min_notional_precheck_blocks_open_allows_reduce_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sym = "BTC/USDT:USDT"
        client = _FakeCcxtClient(
            {
                sym: {
                    "id": "BTCUSDT",
                    "symbol": sym,
                    "contract": True,
                    "swap": True,
                    "precision": {"amount": "0.001", "price": "0.1"},
                    "limits": {"amount": {"min": "0.001"}, "cost": {"min": "100"}},
                    "contractSize": "1",
                }
            },
            ticker_last="50000",
        )
        adapter = _make_binance_adapter(monkeypatch, client, symbol=sym)

        # Open stop-market: 0.001 * 50000 = 50 < 100 -> rejected
        with pytest.raises(GridOrderRejected):
            _run(
                adapter.create_stop_market_order(
                    sym, Side.BUY, D("0.001"), D("50000"), reduce_only=False,
                    client_id="testmnsmopen",
                )
            )
        # Open stop-limit: 0.001 * 50000 = 50 < 100 -> rejected
        with pytest.raises(GridOrderRejected):
            _run(
                adapter.create_stop_limit_order(
                    sym, Side.BUY, D("0.001"), D("50000"), D("49900"), reduce_only=False,
                    client_id="testmnslopen",
                )
            )
        # Open market with explicit reference_price: 0.001 * 50000 = 50 < 100 -> rejected
        with pytest.raises(GridOrderRejected):
            _run(
                adapter.create_market_order(
                    sym,
                    Side.BUY,
                    D("0.001"),
                    reduce_only=False,
                    reference_price=D("50000"),
                    client_id="testmnmktref",
                )
            )
        assert client.ticker_calls == []
        # Open market via ticker fallback: 0.001 * 50000 = 50 < 100 -> rejected
        with pytest.raises(GridOrderRejected):
            _run(adapter.create_market_order(sym, Side.BUY, D("0.001"), reduce_only=False, client_id="testmnmkttick"))
        assert len(client.ticker_calls) == 1
        assert len(client.create_calls) == 0

        # reduce_only=True MUST NOT be blocked (and must NOT call fetch_ticker)
        _run(
            adapter.create_stop_market_order(
                sym, Side.SELL, D("0.001"), D("50000"), reduce_only=True,
                client_id="testmnrosm",
            )
        )
        _run(
            adapter.create_stop_limit_order(
                sym, Side.SELL, D("0.001"), D("50000"), D("50100"), reduce_only=True,
                client_id="testmnrosl",
            )
        )
        _run(adapter.create_market_order(sym, Side.SELL, D("0.001"), reduce_only=True, client_id="testmnromkt"))
        assert len(client.ticker_calls) == 1
        assert len(client.create_calls) == 3

        # close_position=True bypasses min_notional precheck
        prec = _run(adapter.market_precision(sym))
        _run(
            adapter._check_min_notional_precheck(
                operation="create_stop_market_order",
                symbol=sym,
                side=Side.SELL,
                qty=D("0.001"),
                precision=prec,
                reduce_only=False,
                close_position=True,
                price=D("50000"),
            )
        )

    def test_okx_min_notional_precheck_and_order_not_found_codes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sym = "BTC/USDT:USDT"
        client = _FakeCcxtClient(
            {
                sym: {
                    "id": "BTC-USDT-SWAP",
                    "symbol": sym,
                    "contract": True,
                    "swap": True,
                    "precision": {"amount": "0.001", "price": "0.1"},
                    "limits": {"amount": {"min": "0.001"}, "cost": {"min": "100"}},
                    "contractSize": "1",
                }
            },
            ticker_last="50000",
        )
        adapter = _make_okx_adapter(monkeypatch, client, symbol=sym)

        # Open paths below min_notional=100 are rejected
        with pytest.raises(GridOrderRejected):
            _run(
                adapter.create_stop_market_order(
                    sym, Side.BUY, D("0.001"), D("50000"), reduce_only=False,
                    client_id="testmnsmopen",
                )
            )
        with pytest.raises(GridOrderRejected):
            _run(
                adapter.create_stop_limit_order(
                    sym, Side.BUY, D("0.001"), D("50000"), D("49900"), reduce_only=False,
                    client_id="testmnslopen",
                )
            )
        with pytest.raises(GridOrderRejected):
            _run(adapter.create_market_order(sym, Side.BUY, D("0.001"), reduce_only=False, client_id="testmnmkttick"))
        assert len(client.create_calls) == 0

        # reduce_only=True paths are allowed
        _run(
            adapter.create_stop_market_order(
                sym, Side.SELL, D("0.001"), D("50000"), reduce_only=True,
                client_id="testmnrosm",
            )
        )
        _run(
            adapter.create_stop_limit_order(
                sym, Side.SELL, D("0.001"), D("50000"), D("50100"), reduce_only=True,
                client_id="testmnrosl",
            )
        )
        _run(adapter.create_market_order(sym, Side.SELL, D("0.001"), reduce_only=True, client_id="testmnromkt"))
        assert len(client.create_calls) == 3

        # OKX _ORDER_NOT_FOUND_CODES completeness & deduplication
        assert len(_ORDER_NOT_FOUND_CODES) == len(set(_ORDER_NOT_FOUND_CODES))
        for code in ("51400", "51401", "51402", "51410", "51603"):
            assert code in _ORDER_NOT_FOUND_CODES
            raw_exc = RuntimeError(f"okx error sCode={code}")
            translated = adapter._fail("cancel_order", raw_exc)
            assert adapter._is_order_not_found(raw_exc, translated) is True
