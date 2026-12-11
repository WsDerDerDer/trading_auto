# -*- coding: utf-8 -*-
"""Wave 2 Developer 2 (Maker/Chaser/Planner) 单元测试套件。

覆盖审计条目：
1. AUD-EX-P0-03: OKX-safe 纯字母数字 make_strategy_client_id & 双格式兼容 parse_strategy_from_client_id
2. AUD-EX-P0-07: MakerEntryExecutor 3 处 place_order 超时/断连幂等查单恢复（fetch_order_by_client_id）
3. AUD-EX-P1-02: Step 3 Taker Fallback 必刷新行情 + taker_chase_target_price + Fail-Closed + IOC 0成交防误判
4. AUD-EX-P1-03: clamp_chase_price 硬滑点拒单（reject_on_slippage_exceeded）及 MakerEntryExecutor 集成
5. AUD-EX-P1-04: is_silent_post_only_cancel 覆盖 CANCELED 与 EXPIRED（Binance GTX）
6. AUD-EX-P1-05: strategy_id 缺省时哈希 intent_id:suffix 防止截断碰撞；seq=100 vs 1000 base36 零碰撞
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
import re
from typing import Any, List, Optional

import pytest

from exbot.chaser import clamp_chase_price, maker_chase_target_price, taker_chase_target_price
from exbot.intent import ExecutionMode, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.maker_executor import MakerEntryExecutor, MakerPlaceStatus
from exbot.planner import (
    PlannedOrder,
    _resolve_order_client_id,
    make_strategy_client_id,
    parse_strategy_from_client_id,
)
from exbot.runner import RunnerConfig
from exexec.exchanges.base import (
    GridNetworkTimeoutError,
    GridOrderRejected,
    GridTemporaryNetworkError,
)
from exexec.exchanges.common import make_client_id
from exexec.models import (
    ZERO,
    MarginMode,
    MarketPrecision,
    OrderResult,
    OrderStatus,
    Side,
    Ticker,
)
from routing.strategy_registry import StrategyRegistry, StrategySpec

OKX_CLORDID_RE = re.compile(r"^[A-Za-z0-9]{1,32}$")


def _eth_precision() -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.1"),
        amount_step=Decimal("0.01"),
        min_amount=Decimal("0.01"),
        min_notional=Decimal("10"),
        contract_size=Decimal("1"),
    )


def _make_intent(
    intent_id: str = "intent_eth_w2_001",
    *,
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("2000.0"),
    stop_loss: Optional[Decimal] = None,
    take_profits: Optional[List[TakeProfitTarget]] = None,
    strategy_id: Optional[str] = "RBOT",
) -> TradeIntent:
    if stop_loss is None:
        stop_loss = Decimal("1900.0") if direction == TradeDirection.LONG else Decimal("2100.0")
    if take_profits is None:
        tp_px = Decimal("2200.0") if direction == TradeDirection.LONG else Decimal("1800.0")
        take_profits = [TakeProfitTarget(price=tp_px, ratio=Decimal("1"))]
    return TradeIntent(
        intent_id=intent_id,
        exchange="okx",
        symbol="ETH/USDT:USDT",
        direction=direction,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profits=take_profits,
        risk_budget_quote=Decimal("100"),
        max_notional_quote=Decimal("2000"),
        execution_mode=ExecutionMode.BRACKET,
        market_type=MarginMode.ISOLATED,
        dry_run=False,
        strategy_id=strategy_id,
    )


def _make_entry_order(
    *,
    side: Side = Side.BUY,
    price: Decimal = Decimal("2000.0"),
    client_id: str = "sub1SrbotRenH12345678Q1",
    post_only: bool = True,
) -> PlannedOrder:
    return PlannedOrder(
        role="entry",
        symbol="ETH/USDT:USDT",
        side=side,
        order_type="limit",
        qty=Decimal("0.50"),
        price=price,
        post_only=post_only,
        reduce_only=False,
        margin=True,
        client_id=client_id,
    )


def _make_order_result(
    oid: str,
    order: PlannedOrder,
    *,
    status: OrderStatus = OrderStatus.OPEN,
    filled: Decimal = ZERO,
) -> OrderResult:
    return OrderResult(
        id=oid,
        client_id=order.client_id,
        symbol=order.symbol,
        side=order.side,
        order_type=order.order_type,
        status=status,
        price=order.price,
        avg_price=order.price if filled > ZERO else None,
        amount=order.qty,
        filled=filled,
        remaining=max(ZERO, order.qty - filled),
    )


class _Wave2Backend:
    """可编程异步桩后端，支持行情队列、下单回调、按 client_id 查单回调。"""

    def __init__(
        self,
        *,
        tickers: Optional[List[Any]] = None,
        place_fn: Any = None,
        fetch_by_cid_fn: Any = None,
    ) -> None:
        self._tickers = list(tickers) if tickers is not None else [
            Ticker(
                symbol="ETH/USDT:USDT",
                last=Decimal("2000.0"),
                bid=Decimal("1999.9"),
                ask=Decimal("2000.1"),
                timestamp=1_700_000_000_000,
            )
        ]
        self._place_fn = place_fn
        self._fetch_by_cid_fn = fetch_by_cid_fn
        self.placed: List[PlannedOrder] = []
        self.ticker_calls: int = 0
        self.fetch_by_cid_calls: List[tuple[str, str]] = []

    async def fetch_ticker(self, symbol: str) -> Ticker:
        idx = min(self.ticker_calls, len(self._tickers) - 1)
        self.ticker_calls += 1
        item = self._tickers[idx]
        if isinstance(item, BaseException):
            raise item
        return item

    async def place_order(self, order: PlannedOrder) -> OrderResult:
        self.placed.append(order)
        call_no = len(self.placed)
        if self._place_fn is not None:
            res = self._place_fn(order, call_no)
            if isinstance(res, BaseException):
                raise res
            return res
        return _make_order_result(f"ord_{call_no}", order)

    async def fetch_order_by_client_id(self, client_id: str, symbol: str) -> Optional[OrderResult]:
        self.fetch_by_cid_calls.append((client_id, symbol))
        if self._fetch_by_cid_fn is not None:
            res = self._fetch_by_cid_fn(client_id, symbol)
            if isinstance(res, BaseException):
                raise res
            return res
        return None


# =========================================================================== #
# 1. AUD-EX-P0-03: OKX-safe alphanumeric client_id & dual-format parser
# =========================================================================== #


def test_aud_ex_p0_03_okx_safe_alphanumeric_and_round_trip() -> None:
    reg = StrategyRegistry.default()
    reg.register(
        StrategySpec(
            canonical_id="MOM_CRYPTO_1H",
            strategy_name="Momentum_Crypto_1H",
            client_id_tag="mc1h",
        )
    )

    cases = [
        ("sc32", "Dual_Mode_Regime_Router", "stop_loss", "dmrr_2026_12_09_bar", 2, "DMRR", None),
        ("btc1", "BTC_TREND_A", "entry", "auto-btc1-BTC_TREND_A-12345", 0, "BTC_TREND_A", None),
        ("btc1", "BTC_CRISIS_C", "take_profit", "auto-btc1-BTC_CRISIS_C-99", 5, "BTC_CRISIS_C", None),
        ("btc1", "BTC_FLOW_D", "force_exit", "auto-btc1-BTC_FLOW_D-77", 12, "BTC_FLOW_D", None),
        ("exbot", "MOM_CRYPTO_1H", "ent", "intent-btc-001", 0, "MOM_CRYPTO_1H", reg),
        ("a", "RBOT", "x", "short-role-and-acc", 999, "RBOT", None),
        (None, "BBSS", "emergency_close", "intent-bbss-1", 42, "BBSS", None),
    ]
    for acc, sid, role, iid, seq, expected_canon, use_reg in cases:
        cid = make_strategy_client_id(acc, sid, role, iid, seq=seq, registry=use_reg)
        assert OKX_CLORDID_RE.match(cid), f"Violates OKX V5 ^[A-Za-z0-9]{{1,32}}$: {cid!r}"
        assert "_" not in cid
        parsed = parse_strategy_from_client_id(cid, registry=use_reg)
        assert parsed == expected_canon, f"Failed round-trip for {cid!r}: got {parsed!r}"


def test_aud_ex_p0_03_legacy_underscore_parsing_and_non_strategy_ids() -> None:
    assert parse_strategy_from_client_id("sc32_dmrr_sl_a1b2c3d4_2") == "DMRR"
    assert parse_strategy_from_client_id("btc1_btctrend_en_12345678_0") == "BTC_TREND_A"
    assert parse_strategy_from_client_id("ex_rbot_tp_deadbeef_1") == "RBOT"

    # Non-strategy client IDs must return None
    plain_cid = make_client_id("exbot", "ETH/USDT:USDT", 0, extra="abcd1234")
    assert parse_strategy_from_client_id(plain_cid) is None
    assert parse_strategy_from_client_id(None) is None
    assert parse_strategy_from_client_id("") is None


# =========================================================================== #
# 2. AUD-EX-P0-07: Timeout / disconnect idempotency across all 3 call sites
# =========================================================================== #


@pytest.mark.parametrize(
    "net_exc",
    [
        GridNetworkTimeoutError("okx", "create_order", "read timeout"),
        GridTemporaryNetworkError("okx", "create_order", "connection reset"),
    ],
)
def test_aud_ex_p0_07_step1_timeout_recovers_existing_order(net_exc: Exception) -> None:
    req = _make_entry_order(client_id="sub1SrbotRenH11111111Q1")
    recovered_ord = _make_order_result("okx_recovered_1", req, status=OrderStatus.OPEN)

    backend = _Wave2Backend(
        place_fn=lambda order, n: net_exc,
        fetch_by_cid_fn=lambda cid, sym: recovered_ord if cid == req.client_id else None,
    )
    ex = MakerEntryExecutor(backend, RunnerConfig(confirm_live=True), client_id_prefix="sub1")
    outcome = asyncio.run(
        ex.place_entry_order(req, intent=_make_intent(), precision=_eth_precision(), attempt_seq=1)
    )
    assert outcome.status == MakerPlaceStatus.PLACED
    assert outcome.order is recovered_ord
    assert outcome.used_client_id == req.client_id
    assert outcome.reason == "recovered_by_client_id"
    assert backend.fetch_by_cid_calls == [(req.client_id, "ETH/USDT:USDT")]
    assert len(backend.placed) == 1  # Never double-entered!


def test_aud_ex_p0_07_step2_and_step3_timeout_recovery_and_reconciliation_required() -> None:
    po_rej = GridOrderRejected("binance", "create_order", "-5022 post only", payload={"reason": "post_only"})
    timeout_exc = GridNetworkTimeoutError("binance", "create_order", "gateway timeout")

    # Step 2 timeout -> recovered order found -> PLACED (repriced=True)
    def step2_place(order: PlannedOrder, n: int) -> Any:
        if n == 1:
            return po_rej
        return timeout_exc

    backend_s2 = _Wave2Backend(
        place_fn=step2_place,
        fetch_by_cid_fn=lambda cid, sym: _make_order_result(
            "rec_step2",
            _make_entry_order(client_id=cid),
            status=OrderStatus.CLOSED,
            filled=Decimal("0.50"),
        ),
    )
    ex_s2 = MakerEntryExecutor(backend_s2, RunnerConfig(confirm_live=True), client_id_prefix="sub1")
    out_s2 = asyncio.run(
        ex_s2.place_entry_order(
            _make_entry_order(), intent=_make_intent(), precision=_eth_precision(), attempt_seq=2
        )
    )
    assert out_s2.status == MakerPlaceStatus.PLACED
    assert out_s2.repriced is True
    assert out_s2.order is not None and out_s2.order.id == "rec_step2"
    assert len(backend_s2.fetch_by_cid_calls) == 1

    # Step 3 timeout -> lookup returns None -> RECONCILIATION_REQUIRED preserving used_client_id
    def step3_place(order: PlannedOrder, n: int) -> Any:
        if n <= 2:
            return po_rej
        return timeout_exc

    cfg_fb = RunnerConfig(confirm_live=True, chase_fallback_to_taker=True, chase_max_slippage_pct=Decimal("0.01"))
    backend_s3 = _Wave2Backend(place_fn=step3_place, fetch_by_cid_fn=lambda cid, sym: None)
    ex_s3 = MakerEntryExecutor(backend_s3, cfg_fb, client_id_prefix="sub1")
    out_s3 = asyncio.run(
        ex_s3.place_entry_order(
            _make_entry_order(),
            intent=_make_intent(),
            precision=_eth_precision(),
            attempt_seq=3,
            allow_immediate_reprice=True,
            allow_taker_fallback=True,
        )
    )
    assert out_s3.status == MakerPlaceStatus.RECONCILIATION_REQUIRED
    assert out_s3.order is None
    assert out_s3.fallback_taker is True
    assert out_s3.used_client_id == backend_s3.placed[2].client_id
    assert out_s3.error is timeout_exc
    assert backend_s3.fetch_by_cid_calls == [(backend_s3.placed[2].client_id, "ETH/USDT:USDT")]


def test_aud_ex_p0_07_unusable_recovered_order_and_lookup_exception_require_reconciliation() -> None:
    timeout_exc = GridNetworkTimeoutError("okx", "create_order", "timeout")
    req = _make_entry_order(client_id="sub1SrbotRenH22222222Q1")

    # Recovered order is CANCELED with 0 fill -> NOT PLACED -> RECONCILIATION_REQUIRED
    dead_ord = _make_order_result("okx_dead", req, status=OrderStatus.CANCELED, filled=ZERO)
    backend_dead = _Wave2Backend(
        place_fn=lambda o, n: timeout_exc,
        fetch_by_cid_fn=lambda cid, sym: dead_ord,
    )
    ex_dead = MakerEntryExecutor(backend_dead, RunnerConfig(confirm_live=True))
    out_dead = asyncio.run(
        ex_dead.place_entry_order(req, intent=_make_intent(), precision=_eth_precision(), attempt_seq=1)
    )
    assert out_dead.status == MakerPlaceStatus.RECONCILIATION_REQUIRED
    assert out_dead.order is None
    assert out_dead.used_client_id == req.client_id

    # Lookup itself raises -> RECONCILIATION_REQUIRED
    backend_err = _Wave2Backend(
        place_fn=lambda o, n: timeout_exc,
        fetch_by_cid_fn=lambda cid, sym: RuntimeError("exchange 503"),
    )
    ex_err = MakerEntryExecutor(backend_err, RunnerConfig(confirm_live=True))
    out_err = asyncio.run(
        ex_err.place_entry_order(req, intent=_make_intent(), precision=_eth_precision(), attempt_seq=1)
    )
    assert out_err.status == MakerPlaceStatus.RECONCILIATION_REQUIRED
    assert out_err.order is None
    assert out_err.used_client_id == req.client_id
    assert "lookup_failed" in (out_err.reason or "")


# =========================================================================== #
# 3. AUD-EX-P1-02: Step 3 Taker Fallback fixes
# =========================================================================== #


def test_aud_ex_p1_02_step3_always_refreshes_ticker_and_uses_taker_price() -> None:
    po_rej = GridOrderRejected("binance", "create_order", "-5022 post only", payload={"reason": "post_only"})
    t_step2 = Ticker(symbol="ETH/USDT:USDT", last=Decimal("2000.0"), bid=Decimal("1999.0"), ask=Decimal("2001.0"))
    t_step3 = Ticker(symbol="ETH/USDT:USDT", last=Decimal("2004.0"), bid=Decimal("2003.0"), ask=Decimal("2005.0"))

    def place_fn(order: PlannedOrder, n: int) -> Any:
        if order.post_only:
            return po_rej
        return _make_order_result(f"taker_{n}", order, status=OrderStatus.CLOSED, filled=order.qty)

    backend = _Wave2Backend(tickers=[t_step2, t_step3], place_fn=place_fn)
    cfg = RunnerConfig(confirm_live=True, chase_fallback_to_taker=True, chase_max_slippage_pct=Decimal("0.01"))
    ex = MakerEntryExecutor(backend, cfg)

    out = asyncio.run(
        ex.place_entry_order(
            _make_entry_order(),
            intent=_make_intent(),
            precision=_eth_precision(),
            attempt_seq=1,
            allow_immediate_reprice=True,
            allow_taker_fallback=True,
        )
    )
    assert out.status == MakerPlaceStatus.PLACED
    assert out.fallback_taker is True
    # Must have fetched ticker TWICE (Step 2 AND Step 3)
    assert backend.ticker_calls == 2
    # Step 2 used maker price from t_step2 (min(bid+0.1, ask-0.1) = 1999.1)
    assert backend.placed[1].price == Decimal("1999.1")
    # Step 3 used taker_chase_target_price from t_step3 (ask = 2005.0), NOT maker price
    assert backend.placed[2].price == Decimal("2005.0")
    assert backend.placed[2].post_only is False
    assert backend.placed[2].time_in_force == "IOC"


def test_aud_ex_p1_02_step3_fail_closed_on_ticker_error_and_rejects_unfilled_ioc() -> None:
    po_rej = GridOrderRejected("binance", "create_order", "-5022 post only", payload={"reason": "post_only"})
    cfg = RunnerConfig(confirm_live=True, chase_fallback_to_taker=True, chase_max_slippage_pct=Decimal("0.01"))

    # 1) fetch_ticker raises in Step 3 -> Fail-Closed FATAL_ERROR, NO taker order placed
    backend_fail = _Wave2Backend(
        tickers=[RuntimeError("ticker api down")],
        place_fn=lambda order, n: po_rej,
    )
    ex_fail = MakerEntryExecutor(backend_fail, cfg)
    out_fail = asyncio.run(
        ex_fail.place_entry_order(
            _make_entry_order(),
            intent=_make_intent(),
            precision=_eth_precision(),
            attempt_seq=1,
            allow_immediate_reprice=False,
            allow_taker_fallback=True,
        )
    )
    assert out_fail.status == MakerPlaceStatus.FATAL_ERROR
    assert out_fail.fallback_taker is False
    assert len(backend_fail.placed) == 1  # Only Step 1 placed; Step 3 never fired!
    assert "ticker_fetch_failed" in (out_fail.reason or "")

    # 2) IOC taker returns CANCELED or EXPIRED with filled=0 -> must NOT return PLACED
    for dead_status in (OrderStatus.CANCELED, OrderStatus.EXPIRED):
        def place_ioc_dead(order: PlannedOrder, n: int, _st: OrderStatus = dead_status) -> Any:
            if order.post_only:
                return po_rej
            return _make_order_result(f"ioc_dead_{n}", order, status=_st, filled=ZERO)

        backend_ioc = _Wave2Backend(place_fn=place_ioc_dead)
        ex_ioc = MakerEntryExecutor(backend_ioc, cfg)
        out_ioc = asyncio.run(
            ex_ioc.place_entry_order(
                _make_entry_order(),
                intent=_make_intent(),
                precision=_eth_precision(),
                attempt_seq=1,
                allow_immediate_reprice=False,
                allow_taker_fallback=True,
            )
        )
        assert out_ioc.status != MakerPlaceStatus.PLACED
        assert out_ioc.status == MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS
        assert out_ioc.order is None
        assert out_ioc.reason == "taker_ioc_unfilled"


# =========================================================================== #
# 4. AUD-EX-P1-03: Hard slippage rejection in clamp_chase_price
# =========================================================================== #


def test_aud_ex_p1_03_clamp_chase_price_hard_reject_and_backward_compat() -> None:
    intent_long = _make_intent(direction=TradeDirection.LONG, entry_price=Decimal("2000.0"))
    # 1% max slippage -> ceil = 2020.0
    # Backward compatible default (reject_on_slippage_exceeded=False) clamps to 2020.0
    assert clamp_chase_price(
        intent_long, Decimal("2050.0"), Decimal("2000.0"), Decimal("0.1"), max_slippage_pct=Decimal("0.01")
    ) == Decimal("2020.0")
    # Hard rejection (reject_on_slippage_exceeded=True) returns None when exceeded
    assert (
        clamp_chase_price(
            intent_long,
            Decimal("2050.0"),
            Decimal("2000.0"),
            Decimal("0.1"),
            max_slippage_pct=Decimal("0.01"),
            reject_on_slippage_exceeded=True,
        )
        is None
    )
    # Exactly at boundary (2020.0) is still accepted
    assert clamp_chase_price(
        intent_long,
        Decimal("2020.0"),
        Decimal("2000.0"),
        Decimal("0.1"),
        max_slippage_pct=Decimal("0.01"),
        reject_on_slippage_exceeded=True,
    ) == Decimal("2020.0")

    # SHORT direction: 1% max slippage -> floor = 1980.0
    intent_short = _make_intent(direction=TradeDirection.SHORT, entry_price=Decimal("2000.0"))
    assert clamp_chase_price(
        intent_short, Decimal("1950.0"), Decimal("2000.0"), Decimal("0.1"), max_slippage_pct=Decimal("0.01")
    ) == Decimal("1980.0")
    assert (
        clamp_chase_price(
            intent_short,
            Decimal("1950.0"),
            Decimal("2000.0"),
            Decimal("0.1"),
            max_slippage_pct=Decimal("0.01"),
            reject_on_slippage_exceeded=True,
        )
        is None
    )

    # MakerEntryExecutor returns SKIPPED_OUT_OF_BOUNDS without placing Step 2 order when slippage exceeded
    po_rej = GridOrderRejected("binance", "create_order", "-5022 post only", payload={"reason": "post_only"})
    runaway_ticker = Ticker(symbol="ETH/USDT:USDT", last=Decimal("2060.0"), bid=Decimal("2059.9"), ask=Decimal("2060.1"))
    backend = _Wave2Backend(tickers=[runaway_ticker], place_fn=lambda o, n: po_rej)
    cfg = RunnerConfig(confirm_live=True, chase_max_slippage_pct=Decimal("0.01"), chase_fallback_to_taker=True)
    ex = MakerEntryExecutor(backend, cfg)
    out = asyncio.run(
        ex.place_entry_order(
            _make_entry_order(),
            intent=intent_long,
            precision=_eth_precision(),
            attempt_seq=1,
            allow_immediate_reprice=True,
            allow_taker_fallback=True,
        )
    )
    assert out.status == MakerPlaceStatus.SKIPPED_OUT_OF_BOUNDS
    assert len(backend.placed) == 1  # Step 2 never placed a clamped order far from book


# =========================================================================== #
# 5. AUD-EX-P1-04: is_silent_post_only_cancel covers EXPIRED (Binance GTX)
# =========================================================================== #


def test_aud_ex_p1_04_binance_gtx_expired_treated_as_silent_post_only_cancel() -> None:
    req = _make_entry_order(post_only=True)
    res_expired = _make_order_result("bn_gtx_1", req, status=OrderStatus.EXPIRED, filled=ZERO)
    res_canceled = _make_order_result("okx_po_1", req, status=OrderStatus.CANCELED, filled=ZERO)
    res_partial = _make_order_result("bn_gtx_2", req, status=OrderStatus.EXPIRED, filled=Decimal("0.10"))

    assert MakerEntryExecutor.is_silent_post_only_cancel(req, res_expired) is True
    assert MakerEntryExecutor.is_silent_post_only_cancel(req, res_canceled) is True
    assert MakerEntryExecutor.is_silent_post_only_cancel(req, res_partial) is False
    assert MakerEntryExecutor.is_silent_post_only_cancel(_make_entry_order(post_only=False), res_expired) is False

    # End-to-end: Step 1 returns EXPIRED(0 fill) -> triggers Step 2 immediate reprice -> PLACED
    def gtx_then_open(order: PlannedOrder, n: int) -> OrderResult:
        if n == 1:
            return _make_order_result("bn_gtx_dead", order, status=OrderStatus.EXPIRED, filled=ZERO)
        return _make_order_result("bn_gtx_live", order, status=OrderStatus.OPEN, filled=ZERO)

    backend = _Wave2Backend(place_fn=gtx_then_open)
    ex = MakerEntryExecutor(backend, RunnerConfig(confirm_live=True))
    out = asyncio.run(
        ex.place_entry_order(req, intent=_make_intent(), precision=_eth_precision(), attempt_seq=1)
    )
    assert out.status == MakerPlaceStatus.PLACED
    assert out.repriced is True
    assert out.order is not None and out.order.id == "bn_gtx_live"


# =========================================================================== #
# 6. AUD-EX-P1-05: Missing strategy_id hash & seq=100 vs 1000 zero collision
# =========================================================================== #


def test_aud_ex_p1_05_no_strategy_id_hashes_intent_and_suffix_and_seq_no_collision() -> None:
    ex = MakerEntryExecutor(_Wave2Backend(), RunnerConfig(confirm_live=True), client_id_prefix="sub1")
    intent_a = _make_intent("intent_shared_prefix_alpha", strategy_id=None)
    intent_b = _make_intent("intent_shared_prefix_beta", strategy_id=None)

    cid_a_p = ex.derive_entry_client_id(intent_a, 1, "p")
    cid_b_p = ex.derive_entry_client_id(intent_b, 1, "p")
    cid_a_r = ex.derive_entry_client_id(intent_a, 1, "r")
    assert cid_a_p != cid_b_p, "Different intents with same 4-char prefix must not collide"
    assert cid_a_p != cid_a_r, "Different tags/suffixes must not collide when strategy_id is None"
    for cid in (cid_a_p, cid_b_p, cid_a_r):
        assert OKX_CLORDID_RE.match(cid), f"Invalid client_id: {cid!r}"

    # Direct _resolve_order_client_id with strategy_id=None preserves suffix distinction
    r1 = _resolve_order_client_id("exbot", "entry", intent_a, 1, extra="same", suffix="s1", client_id_prefix="sub1")
    r2 = _resolve_order_client_id("exbot", "entry", intent_a, 1, extra="same", suffix="s2", client_id_prefix="sub1")
    assert r1 != r2
    assert OKX_CLORDID_RE.match(r1) and OKX_CLORDID_RE.match(r2)

    # seq=100 vs seq=1000 vs seq=10000 zero collision (fixes str(seq)[:3] bug)
    for sid in ("RBOT", None):
        intent_seq = _make_intent("intent_seq_collision", strategy_id=sid)
        cids = {
            seq: ex.derive_entry_client_id(intent_seq, seq, "p")
            for seq in (0, 1, 10, 100, 1000, 10000)
        }
        assert len(set(cids.values())) == len(cids), f"Collision in seq cids for sid={sid}: {cids}"
        for cid in cids.values():
            assert OKX_CLORDID_RE.match(cid), f"Invalid client_id: {cid!r}"

    # Direct make_strategy_client_id seq=100 vs 1000
    s100 = make_strategy_client_id("sub1", "RBOT", "entry", "iid_same", seq=100)
    s1000 = make_strategy_client_id("sub1", "RBOT", "entry", "iid_same", seq=1000)
    assert s100 != s1000
    assert OKX_CLORDID_RE.match(s100) and OKX_CLORDID_RE.match(s1000)
    assert parse_strategy_from_client_id(s100) == "RBOT"
    assert parse_strategy_from_client_id(s1000) == "RBOT"


def test_aud_ex_p1_02_dict_ticker_supported_in_maker_and_taker_chase_price() -> None:
    dict_ticker = {"bid": Decimal("1999.9"), "ask": Decimal("2000.1"), "last": Decimal("2000.0")}
    assert maker_chase_target_price(TradeDirection.LONG, dict_ticker, Decimal("0.1")) == Decimal("2000.0")
    assert taker_chase_target_price(TradeDirection.LONG, dict_ticker, Decimal("0.1")) == Decimal("2000.1")
    assert maker_chase_target_price(TradeDirection.SHORT, dict_ticker, Decimal("0.1")) == Decimal("2000.0")
    assert taker_chase_target_price(TradeDirection.SHORT, dict_ticker, Decimal("0.1")) == Decimal("1999.9")
