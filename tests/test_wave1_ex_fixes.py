# -*- coding: utf-8 -*-
"""Wave 1 (Domain EX) audit regression tests: AUD-EX-P0-01 and AUD-EX-P0-05."""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from exbot.planner import default_precision_for_symbol, infer_precision_from_price
from exexec.exchanges.base import GridOrderRejected, Secrets
from exexec.exchanges.binance import BinanceAdapter
from exexec.models import MarginMode, OrderRequest, Side


# --------------------------------------------------------------------------- #
# AUD-EX-P0-01: infer_precision_from_price keyword-argument precision
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("price", "exp_step", "exp_tick", "exp_min_notional", "exp_min_amount"),
    [
        # High-price tier (>= 1000): BTC 90000, ETH 3000
        (Decimal("90000"), Decimal("0.001"), Decimal("0.1"), Decimal("5"), Decimal("0.001")),
        (Decimal("3000"), Decimal("0.001"), Decimal("0.1"), Decimal("5"), Decimal("0.001")),
        # Mid-price tier (>= 10)
        (Decimal("150"), Decimal("0.01"), Decimal("0.01"), Decimal("5"), Decimal("0.01")),
        # Single-digit tier (>= 1)
        (Decimal("2.5"), Decimal("0.1"), Decimal("0.001"), Decimal("5"), Decimal("0.1")),
        # Low-price tier (>= 0.05): DOGE 0.15
        (Decimal("0.15"), Decimal("1"), Decimal("0.0001"), Decimal("5"), Decimal("1")),
        # Sub-cent tier (>= 0.001)
        (Decimal("0.005"), Decimal("10"), Decimal("0.00001"), Decimal("5"), Decimal("10")),
        # Micro-price tier (< 0.001)
        (Decimal("0.0005"), Decimal("100"), Decimal("0.0000001"), Decimal("5"), Decimal("100")),
    ],
)
def test_aud_ex_p0_01_infer_precision_from_price_fields_and_contract_size(
    price: Decimal,
    exp_step: Decimal,
    exp_tick: Decimal,
    exp_min_notional: Decimal,
    exp_min_amount: Decimal,
) -> None:
    """Every price tier must keep contract_size=1 and map min_amount to min_amount."""
    prec = infer_precision_from_price(price)
    assert prec.contract_size == Decimal("1")
    assert prec.amount_step == exp_step
    assert prec.price_tick == exp_tick
    assert prec.min_notional == exp_min_notional
    assert prec.min_amount == exp_min_amount


def test_aud_ex_p0_01_infer_precision_from_price_invalid_or_none_fallback() -> None:
    """None or non-positive reference_price falls back cleanly with contract_size=1."""
    for bad_price in (None, Decimal("0"), Decimal("-10")):
        prec = infer_precision_from_price(bad_price)
        assert prec.contract_size == Decimal("1")
        assert prec.min_amount == prec.amount_step


def test_aud_ex_p0_01_default_precision_for_symbol_l4_fallback_no_magnification() -> None:
    """Unknown high-price symbol on L4 fallback must not set contract_size=0.001."""
    prec = default_precision_for_symbol("UNLISTEDHI/USDT:USDT", reference_price=Decimal("90000"))
    assert prec.contract_size == Decimal("1")
    assert prec.amount_step == Decimal("0.001")
    assert prec.min_amount == Decimal("0.001")
    assert prec.price_tick == Decimal("0.1")
    assert prec.min_notional == Decimal("5")


# --------------------------------------------------------------------------- #
# AUD-EX-P0-05: Binance Hedge Mode missing / "" / "BOTH" position_side
# --------------------------------------------------------------------------- #


class _MockCcxtBinanceSwap:
    """Minimal mock ccxt Binance USDT-M swap client for order-param inspection."""

    def __init__(self, symbol: str = "BTC/USDT:USDT") -> None:
        self.markets = {
            symbol: {
                "id": "BTCUSDT",
                "symbol": symbol,
                "base": "BTC",
                "quote": "USDT",
                "settle": "USDT",
                "type": "swap",
                "swap": True,
                "future": False,
                "contract": True,
                "linear": True,
                "inverse": False,
                "contractSize": 1,
                "precision": {"amount": 0.001, "price": 0.1},
                "limits": {
                    "amount": {"min": 0.001},
                    "cost": {"min": 5},
                },
            }
        }
        self.created_orders: List[Dict[str, Any]] = []
        self._seq = 0

    def market(self, symbol: str) -> Dict[str, Any]:
        return self.markets[symbol]

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: str,
        price: Optional[str],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._seq += 1
        captured_params = dict(params or {})
        self.created_orders.append(
            {
                "symbol": symbol,
                "type": order_type,
                "side": side,
                "amount": amount,
                "price": price,
                "params": captured_params,
            }
        )
        return {
            "id": f"ord-{self._seq}",
            "clientOrderId": captured_params.get("clientOrderId"),
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "status": "open",
            "price": float(price) if price is not None else None,
            "amount": float(amount),
            "filled": 0.0,
            "remaining": float(amount),
        }


def _build_binance_adapter(*, hedge_mode: bool = True) -> tuple[BinanceAdapter, _MockCcxtBinanceSwap]:
    symbol = "BTC/USDT:USDT"
    mock_ccxt = _MockCcxtBinanceSwap(symbol=symbol)
    cfg = SimpleNamespace(
        name="binance",
        sandbox=False,
        symbol=symbol,
        margin_mode=MarginMode.CROSS,
        leverage=3,
        hedge_mode=hedge_mode,
        allow_position_mode_switch=False,
    )
    secrets = Secrets(api_key="test_key_1234", secret="test_secret_5678", sandbox=False)
    adapter = BinanceAdapter(cfg, secrets, sandbox=False)  # type: ignore[arg-type]
    adapter._ex = mock_ccxt
    adapter._markets_loaded = True
    return adapter, mock_ccxt


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_ps", [None, "", "BOTH", "both"])
@pytest.mark.parametrize(
    ("side", "reduce_only", "expected_ps"),
    [
        (Side.BUY, False, "LONG"),
        (Side.SELL, False, "SHORT"),
        (Side.SELL, True, "LONG"),
        (Side.BUY, True, "SHORT"),
    ],
)
async def test_aud_ex_p0_05_hedge_mode_derives_position_side_for_limit_orders(
    raw_ps: Optional[str],
    side: Side,
    reduce_only: bool,
    expected_ps: str,
) -> None:
    """Hedge mode must derive LONG/SHORT from (side, reduce_only) and omit reduceOnly."""
    adapter, mock_ccxt = _build_binance_adapter(hedge_mode=True)
    req = OrderRequest(
        symbol="BTC/USDT:USDT",
        side=side,
        qty=Decimal("0.01"),
        price=Decimal("90000"),
        post_only=False,
        reduce_only=reduce_only,
        position_side=raw_ps,
        client_id="testwave1limitcid",
    )
    await adapter.create_order(req)

    assert len(mock_ccxt.created_orders) == 1
    params = mock_ccxt.created_orders[0]["params"]
    assert params.get("positionSide") == expected_ps
    assert "reduceOnly" not in params


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_ps", [None, "", "BOTH"])
@pytest.mark.parametrize(
    ("side", "reduce_only", "expected_ps"),
    [
        (Side.BUY, False, "LONG"),
        (Side.SELL, False, "SHORT"),
        (Side.SELL, True, "LONG"),
        (Side.BUY, True, "SHORT"),
    ],
)
async def test_aud_ex_p0_05_hedge_mode_derives_position_side_for_market_and_stop_orders(
    raw_ps: Optional[str],
    side: Side,
    reduce_only: bool,
    expected_ps: str,
) -> None:
    """Market, Stop-Limit, and Stop-Market orders all derive LONG/SHORT and omit reduceOnly."""
    adapter, mock_ccxt = _build_binance_adapter(hedge_mode=True)

    await adapter.create_market_order(
        "BTC/USDT:USDT",
        side,
        Decimal("0.01"),
        reduce_only=reduce_only,
        position_side=raw_ps,
        client_id="testwave1mktcid",
    )
    await adapter.create_stop_limit_order(
        "BTC/USDT:USDT",
        side,
        Decimal("0.01"),
        Decimal("89500"),
        Decimal("89600"),
        reduce_only=reduce_only,
        position_side=raw_ps,
        client_id="testwave1sltpcid",
    )
    await adapter.create_stop_market_order(
        "BTC/USDT:USDT",
        side,
        Decimal("0.01"),
        Decimal("89600"),
        reduce_only=reduce_only,
        position_side=raw_ps,
        client_id="testwave1smslcid",
    )

    assert len(mock_ccxt.created_orders) == 3
    for rec in mock_ccxt.created_orders:
        params = rec["params"]
        assert params.get("positionSide") == expected_ps
        assert "reduceOnly" not in params


@pytest.mark.parametrize("bad_side", [None, "", "INVALID", "HOLD", 123])
@pytest.mark.parametrize("raw_ps", [None, "", "BOTH"])
def test_aud_ex_p0_05_hedge_mode_invalid_side_raises_grid_order_rejected(
    bad_side: Any,
    raw_ps: Optional[str],
) -> None:
    """When side is missing/unrecognized in hedge mode, reject locally with GridOrderRejected."""
    adapter, _ = _build_binance_adapter(hedge_mode=True)
    params: Dict[str, Any] = {"reduceOnly": True}
    with pytest.raises(GridOrderRejected):
        adapter._apply_position_mode_params(
            params,
            is_contract=True,
            reduce_only=False,
            position_side=raw_ps,
            side=bad_side,
        )


def test_aud_ex_p0_05_hedge_mode_strips_preexisting_reduce_only() -> None:
    """Even if params starts with reduceOnly=True, hedge mode must strip it."""
    adapter, _ = _build_binance_adapter(hedge_mode=True)
    params: Dict[str, Any] = {"reduceOnly": True}
    adapter._apply_position_mode_params(
        params,
        is_contract=True,
        reduce_only=True,
        position_side="BOTH",
        side=Side.SELL,
    )
    assert params["positionSide"] == "LONG"
    assert "reduceOnly" not in params


def test_aud_ex_p0_05_oneway_mode_preserved() -> None:
    """One-way mode continues to emit reduceOnly when closing and omit positionSide."""
    adapter, _ = _build_binance_adapter(hedge_mode=False)
    params: Dict[str, Any] = {}
    adapter._apply_position_mode_params(
        params,
        is_contract=True,
        reduce_only=True,
        position_side="LONG",
        side=Side.SELL,
    )
    assert params.get("reduceOnly") is True
    assert "positionSide" not in params
